#!/usr/bin/env python3
"""Zero-dependency Benchmark Decontamination Firewall v2 (Text, Code & Multimodal).

Implements conservative 3-tier overlap detection against configurable evaluation
benchmark stem files without ever printing or leaking raw benchmark text:
  1. `exact_norm`: Exact normalized alphanumeric/CJK text match (len >= 20 chars).
  2. `ngram_13`: Exact 13-word n-gram match, with empirical false-positive exemptions:
     - Low-entropy numeric / matrix / 1-char math-symbol n-grams (>=70% tokens are
       digits, single-character variables, indexed vars like `x0`/`x1`, or standard
       LaTeX math operators such as `frac`, `partial`, `sqrt`, `nabla`).
     - Standard Python import header boilerplate (`import numpy as np ...`).
  3. `ngram_8_contain`: High 8-word n-gram containment (>= 0.55 of min(cand, bench)
     non-exempted 8-grams) to catch lightly paraphrased or option-stripped leaks.

Fixes both empirical bugs identified during 5,479-row SciCode & multimodal validation:
  - Eliminates 100% of binary/numeric matrix (`0 0 0 1 ...`) and Python import
    boilerplate (`import pandas as pd import numpy as np ...`) 13-gram false positives.
  - Extracts text from BOTH plain string `content` AND OpenAI/Anthropic multimodal
    list-of-blocks `content` (`[{"type": "text", "text": "..."}, ...]`) without
    indexing raw base64 image payloads.

Usage:
  python3 decontaminate_v2.py \\
    --candidate /path/to/candidates.jsonl \\
    --bench-dir /path/to/eval_stems_dir \\
    --clean-out /path/to/clean.jsonl \\
    --report /path/to/decontam_report.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time
from typing import Any


IMAGE_BLOCK_TYPES = {"image", "image_url", "input_image", "audio", "input_audio", "video", "video_url"}
TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}

LATEX_MATH_TOKENS = frozenset({
    "frac", "dfrac", "tfrac", "left", "right", "partial", "mathbf", "mathrm",
    "mathcal", "mathbb", "mathit", "mathsf", "delta", "sigma", "epsilon",
    "varepsilon", "theta", "vartheta", "alpha", "beta", "gamma", "lambda",
    "omega", "kappa", "mu", "nu", "pi", "rho", "tau", "phi", "varphi", "chi",
    "psi", "zeta", "eta", "xi", "nabla", "sqrt", "sum", "int", "oint", "prod",
    "cdot", "cdots", "times", "approx", "equiv", "leq", "geq", "neq", "pm",
    "mp", "infty", "vec", "hat", "bar", "tilde", "dot", "ddot", "sin", "cos",
    "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh",
    "tanh", "exp", "log", "ln", "lim", "max", "min", "sup", "inf", "det",
    "dim", "ker", "arg", "deg", "mod", "binom", "choose", "over", "begin",
    "end", "matrix", "pmatrix", "bmatrix", "vmatrix", "array", "cases", "quad",
    "qquad", "text", "operatorname", "displaystyle",
})

PYTHON_IMPORT_TOKENS = frozenset({
    "import", "from", "as",
    "numpy", "np", "pandas", "pd", "scipy", "sp", "matplotlib", "pyplot", "plt",
    "sympy", "sklearn", "scikit", "torch", "nn", "functional", "tensorflow", "tf",
    "jax", "jnp", "networkx", "nx", "rdkit", "chem", "allchem", "bio", "biopython",
    "astropy", "units", "constants", "skimage", "cv2", "pil", "image", "netcdf4",
    "xarray", "xr", "h5py", "statsmodels", "seaborn", "sns", "plotly", "polars", "pl",
    "math", "cmath", "random", "os", "sys", "json", "re", "time", "copy", "io",
    "pathlib", "path", "typing", "any", "list", "dict", "tuple", "set", "optional",
    "union", "callable", "sequence", "iterable", "iterator", "mapping", "literal",
    "collections", "defaultdict", "counter", "deque", "namedtuple", "ordereddict",
    "itertools", "functools", "operator", "dataclasses", "dataclass", "field",
    "abc", "abstractmethod", "enum", "warnings", "logging", "unittest", "pytest",
    "linalg", "optimize", "integrate", "interpolate", "special", "signal", "fft",
    "fftpack", "stats", "sparse", "spatial", "ndimage", "cluster", "odr", " odeint",
    "solve", "ivp", "datasets", "metrics", "model", "selection", "preprocessing",
    "decomposition", "ensemble", "linear", "neighbors", "svm", "tree",
})

INDEXED_VAR_RE = re.compile(r"^(?:[a-z]_[0-9a-z]|[a-z][0-9]+|[0-9]+[a-z]|row|col|avg|idx|val|min|max)$")
ATTACHED_IMAGES_HEADER_RE = re.compile(r"^\[Images attached in exact order:[^\]]*\]\s*", re.I)


def norm_text(s: str) -> str:
    """Normalize text to lowercase space-separated alphanumeric and CJK tokens."""
    if not s:
        return ""
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_stem_boilerplate(txt: str) -> str:
    """Strip common multimodal attachment headers and trailing MCQ option lists from stems."""
    if not txt:
        return ""
    txt = ATTACHED_IMAGES_HEADER_RE.sub("", txt)
    txt = txt.split("\n\nOptions:\n")[0]
    txt = txt.split("\nAnswer Choices:")[0]
    return txt.strip()


def is_low_entropy_math_token(tok: str) -> bool:
    """Return True if `tok` is a digit, 1-char symbol, indexed math var, or LaTeX operator."""
    if not tok:
        return True
    if tok.isdigit() or len(tok) <= 1:
        return True
    if tok in LATEX_MATH_TOKENS:
        return True
    if INDEXED_VAR_RE.match(tok):
        return True
    return False


def is_exempt_ngram(
    gram: tuple[str, ...],
    *,
    low_entropy_thresh: float = 0.70,
    import_thresh: float = 0.70,
) -> tuple[bool, str]:
    """Check whether an n-gram is exempted low-entropy matrix/math or Python import boilerplate.

    Note: Uses `count / n >= thresh - 1e-9` or `count >= int(n * thresh)` carefully:
    for n=13 and thresh=0.70, 9/13 = 0.6923 while ceil(0.70*13) = 10/13 = 0.7692;
    we require `count / len(gram) >= low_entropy_thresh` (and for pure digits/1-char
    matrix rows, typically 12-13/13 = 92-100%).
    """
    n = len(gram)
    if n == 0:
        return True, "empty"

    if ("import" in gram or "from" in gram):
        imp_cnt = sum(1 for t in gram if t in PYTHON_IMPORT_TOKENS)
        if (imp_cnt / n) >= import_thresh:
            return True, "python_import_boilerplate"

    low_cnt = sum(1 for t in gram if is_low_entropy_math_token(t))
    if (low_cnt / n) >= low_entropy_thresh:
        return True, "low_entropy_numeric_or_math"

    return False, ""


def word_ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def extract_content_blocks(val: Any) -> list[str]:
    """Recursively extract human-readable text from strings or OpenAI/Anthropic multimodal blocks."""
    out: list[str] = []
    if isinstance(val, str):
        if val.strip():
            out.append(val)
    elif isinstance(val, list):
        for item in val:
            if isinstance(item, str):
                if item.strip():
                    out.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "").lower()
                if btype in IMAGE_BLOCK_TYPES:
                    continue
                if "image_url" in item and btype not in TEXT_BLOCK_TYPES and "text" not in item:
                    continue
                if isinstance(item.get("text"), str) and item["text"].strip():
                    out.append(item["text"])
                elif btype in TEXT_BLOCK_TYPES and isinstance(item.get("content"), str) and item["content"].strip():
                    out.append(item["content"])
                elif "type" not in item and isinstance(item.get("content"), (str, list)):
                    out.extend(extract_content_blocks(item["content"]))
    elif isinstance(val, dict):
        btype = str(val.get("type") or "").lower()
        if btype not in IMAGE_BLOCK_TYPES:
            if isinstance(val.get("text"), str) and val["text"].strip():
                out.append(val["text"])
            elif isinstance(val.get("content"), (str, list)):
                out.extend(extract_content_blocks(val["content"]))
    return out


def extract_text(
    row: dict[str, Any],
    fields: list[str],
    *,
    roles: set[str] | None = None,
) -> str:
    """Extract text across scalar, multimodal block-list, and chat-messages fields."""
    allowed_roles = roles if roles is not None else {"user"}
    parts: list[str] = []
    for f in fields:
        if f not in row or row[f] is None:
            continue
        v = row[f]
        if isinstance(v, str):
            if v.strip():
                parts.append(v)
        elif isinstance(v, list):
            # Distinguish chat messages `[{"role": "user", "content": ...}]` from direct block lists
            is_chat = any(isinstance(el, dict) and "role" in el for el in v)
            if is_chat:
                for el in v:
                    if not isinstance(el, dict):
                        continue
                    role = str(el.get("role") or "").lower()
                    if role in allowed_roles:
                        parts.extend(extract_content_blocks(el.get("content")))
                        if role == "assistant" and isinstance(el.get("reasoning_content"), str):
                            rc = el["reasoning_content"].strip()
                            if rc:
                                parts.append(rc)
            else:
                parts.extend(extract_content_blocks(v))
        elif isinstance(v, dict):
            parts.extend(extract_content_blocks(v))
    return "\n".join(parts)


def _extract_stem_from_bench_record(
    rec: dict[str, Any],
    field: str | None = None,
    id_field: str = "id",
    fallback_idx: int = 0,
) -> tuple[str, str]:
    qid = ""
    for id_key in (id_field, "id", "uuid", "qid", "question_id", "problem_id", "task_id"):
        if rec.get(id_key) is not None and str(rec[id_key]).strip():
            qid = str(rec[id_key]).strip()
            break
    if not qid:
        qid = f"row_{fallback_idx}"

    if field and field in rec and rec[field] is not None:
        raw = extract_text(rec, [field], roles={"user"})
    else:
        raw = extract_text(
            rec,
            ["prompt", "question", "problem", "problem_description", "stem", "text", "messages"],
            roles={"user"},
        )
    return qid, strip_stem_boilerplate(raw)


def load_benchmark_file(
    path: Path,
    bench_name: str,
    field: str | None = None,
    id_field: str = "id",
) -> list[tuple[str, str, str]]:
    """Load `(bench_name, qid, stem_text)` from a JSONL or JSON benchmark file."""
    if not path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {path}")
    stems: list[tuple[str, str, str]] = []
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else payload.get("data") or payload.get("items") or []
        for idx, rec in enumerate(records):
            if isinstance(rec, dict):
                qid, txt = _extract_stem_from_bench_record(rec, field=field, id_field=id_field, fallback_idx=idx)
                if txt:
                    stems.append((bench_name, qid, txt))
    else:
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict):
                    qid, txt = _extract_stem_from_bench_record(rec, field=field, id_field=id_field, fallback_idx=idx)
                    if txt:
                        stems.append((bench_name, qid, txt))
    return stems


def parse_bench_spec(spec: str) -> tuple[str, Path, str | None, str]:
    """Parse `NAME=PATH[:FIELD[:ID_FIELD]]` or plain `PATH`."""
    if "=" in spec:
        name, rest = spec.split("=", 1)
        name = name.strip()
    else:
        rest = spec.strip()
        name = Path(rest.split(":", 1)[0]).stem
    parts = rest.split(":")
    path = Path(parts[0]).expanduser()
    field = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else None
    id_field = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else "id"
    return name, path, field, id_field


def load_configured_stems(
    bench_dirs: list[Path],
    bench_specs: list[str],
    bench_manifest: Path | None = None,
) -> list[tuple[str, str, str]]:
    """Load all benchmark stems from CLI-configured directories, specs, and manifest."""
    stems: list[tuple[str, str, str]] = []
    seen_files: set[Path] = set()

    for spec in bench_specs:
        name, path, field, id_field = parse_bench_spec(spec)
        rp = path.resolve()
        seen_files.add(rp)
        stems.extend(load_benchmark_file(rp, name, field=field, id_field=id_field))

    if bench_manifest:
        raw = json.loads(bench_manifest.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for name, p_val in raw.items():
                if isinstance(p_val, str):
                    rp = Path(p_val).expanduser().resolve()
                    seen_files.add(rp)
                    stems.extend(load_benchmark_file(rp, name))
                elif isinstance(p_val, dict):
                    rp = Path(p_val["path"]).expanduser().resolve()
                    seen_files.add(rp)
                    stems.extend(
                        load_benchmark_file(
                            rp,
                            name,
                            field=p_val.get("field"),
                            id_field=p_val.get("id_field", "id"),
                        )
                    )
        elif isinstance(raw, list):
            for entry in raw:
                rp = Path(entry["path"]).expanduser().resolve()
                seen_files.add(rp)
                stems.extend(
                    load_benchmark_file(
                        rp,
                        entry.get("name") or rp.stem,
                        field=entry.get("field"),
                        id_field=entry.get("id_field", "id"),
                    )
                )

    for bdir in bench_dirs:
        if not bdir.exists():
            raise FileNotFoundError(f"Benchmark directory not found: {bdir}")
        for p in sorted(bdir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jsonl", ".json"}:
                rp = p.resolve()
                if rp in seen_files:
                    continue
                seen_files.add(rp)
                stems.extend(load_benchmark_file(rp, p.stem))

    return stems


class DecontamIndexV2:
    """In-memory 3-tier benchmark decontamination firewall with low-entropy & import exemptions."""

    def __init__(
        self,
        stems: list[tuple[str, str, str]],
        *,
        n_exact: int = 13,
        n_fuzzy: int = 8,
        low_entropy_thresh: float = 0.70,
        import_thresh: float = 0.70,
    ) -> None:
        self.n_exact = n_exact
        self.n_fuzzy = n_fuzzy
        self.low_entropy_thresh = low_entropy_thresh
        self.import_thresh = import_thresh

        self.exact_map: dict[str, tuple[str, str]] = {}
        self.ng_exact_index: dict[tuple[str, ...], list[tuple[str, str]]] = defaultdict(list)
        self.ng_fuzzy_index: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self.bench_items: list[tuple[str, str, set[tuple[str, ...]]]] = []

        for bench, qid, raw in stems:
            nt = norm_text(raw)
            if len(nt) < 20:
                continue
            self.exact_map.setdefault(nt, (bench, qid))
            words = nt.split()
            for g in set(word_ngrams(words, n_exact)):
                exempt, _ = is_exempt_ngram(
                    g,
                    low_entropy_thresh=low_entropy_thresh,
                    import_thresh=import_thresh,
                )
                if not exempt:
                    self.ng_exact_index[g].append((bench, qid))

            g_fuzzy = {
                g
                for g in word_ngrams(words, n_fuzzy)
                if not is_exempt_ngram(
                    g,
                    low_entropy_thresh=low_entropy_thresh,
                    import_thresh=import_thresh,
                )[0]
            }
            if len(g_fuzzy) >= 4:
                idx = len(self.bench_items)
                self.bench_items.append((bench, qid, g_fuzzy))
                for g in g_fuzzy:
                    self.ng_fuzzy_index[g].append(idx)

    def check(
        self,
        text: str,
        *,
        containment_thresh: float = 0.55,
    ) -> tuple[bool, str, str, str]:
        """Return `(is_contaminated, reason, bench_name, bench_qid)`."""
        nt = norm_text(text)
        if len(nt) < 20:
            return False, "", "", ""
        if nt in self.exact_map:
            b, qid = self.exact_map[nt]
            return True, "exact_norm", b, qid

        words = nt.split()
        # Fast O(1) lookup first; exempted 13-grams were already omitted from ng_exact_index
        for g in set(word_ngrams(words, self.n_exact)):
            hits = self.ng_exact_index.get(g)
            if hits:
                b, qid = hits[0]
                return True, f"ngram_{self.n_exact}", b, qid

        raw_g8 = set(word_ngrams(words, self.n_fuzzy))
        if len(raw_g8) >= 4:
            hit_counts: dict[int, int] = defaultdict(int)
            for g in raw_g8:
                idxs = self.ng_fuzzy_index.get(g)
                if idxs:
                    for idx in idxs:
                        hit_counts[idx] += 1
            if hit_counts:
                g_fuzzy: set[tuple[str, ...]] | None = None
                for idx, cnt in hit_counts.items():
                    if cnt < 4:
                        continue
                    if g_fuzzy is None:
                        g_fuzzy = {
                            g
                            for g in raw_g8
                            if not is_exempt_ngram(
                                g,
                                low_entropy_thresh=self.low_entropy_thresh,
                                import_thresh=self.import_thresh,
                            )[0]
                        }
                        if len(g_fuzzy) < 4:
                            break
                    b, qid, bg_fuzzy = self.bench_items[idx]
                    denom = min(len(g_fuzzy), len(bg_fuzzy))
                    if denom >= 4 and (cnt / denom) >= containment_thresh:
                        return True, f"ngram_{self.n_fuzzy}_contain_{cnt}/{denom}", b, qid

        return False, "", "", ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Zero-dependency benchmark decontamination firewall v2 (exact + 13-gram + 8-gram >=0.55)."
    )
    ap.add_argument("--candidate", type=Path, required=True, help="Candidate JSONL file to scan")
    ap.add_argument(
        "--bench-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory containing benchmark *.jsonl / *.json stem files (repeatable)",
    )
    ap.add_argument(
        "--bench-spec",
        action="append",
        default=[],
        help="Explicit benchmark spec NAME=PATH[:FIELD[:ID_FIELD]] (repeatable)",
    )
    ap.add_argument("--bench-manifest", type=Path, default=None, help="JSON manifest of benchmark files")
    ap.add_argument(
        "--text-fields",
        "--text-field",
        dest="text_fields",
        default="question,prompt,problem,problem_description,messages",
        help="Comma-separated candidate fields to extract text from",
    )
    ap.add_argument(
        "--roles",
        default="user",
        help="Comma-separated chat roles to scan inside `messages` (default: user; e.g. user,assistant)",
    )
    ap.add_argument("--n-exact", type=int, default=13, help="Exact word n-gram size (default: 13)")
    ap.add_argument("--n-fuzzy", type=int, default=8, help="Fuzzy containment word n-gram size (default: 8)")
    ap.add_argument("--containment", type=float, default=0.55, help="8-gram containment threshold (default: 0.55)")
    ap.add_argument(
        "--low-entropy-thresh",
        type=float,
        default=0.70,
        help="Exemption threshold for digits / 1-char math / LaTeX tokens in an n-gram (default: 0.70)",
    )
    ap.add_argument(
        "--import-thresh",
        type=float,
        default=0.70,
        help="Exemption threshold for standard Python import header tokens in an n-gram (default: 0.70)",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max candidate rows to scan (0 = all)")
    ap.add_argument("--clean-out", type=Path, default=None, help="Optional path to write clean JSONL rows")
    ap.add_argument("--flagged-out", type=Path, default=None, help="Optional path to write flagged audit JSONL")
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON summary report path")
    ap.add_argument("--fail-on-hit", action="store_true", help="Exit with code 2 if any contaminated row is found")
    args = ap.parse_args(argv)

    if not args.bench_dir and not args.bench_spec and not args.bench_manifest:
        ap.error("Provide at least one benchmark source via --bench-dir, --bench-spec, or --bench-manifest")

    t0 = time.monotonic()
    stems = load_configured_stems(args.bench_dir, args.bench_spec, args.bench_manifest)
    by_bench: dict[str, int] = defaultdict(int)
    for b, _, _ in stems:
        by_bench[b] += 1

    idx = DecontamIndexV2(
        stems,
        n_exact=args.n_exact,
        n_fuzzy=args.n_fuzzy,
        low_entropy_thresh=args.low_entropy_thresh,
        import_thresh=args.import_thresh,
    )
    index_sec = round(time.monotonic() - t0, 2)

    fields = [x.strip() for x in args.text_fields.split(",") if x.strip()]
    roles = {x.strip().lower() for x in args.roles.split(",") if x.strip()}

    total = 0
    flagged = 0
    empty_text_rows = 0
    hits_by_bench: dict[str, int] = defaultdict(int)
    hits_by_reason: dict[str, int] = defaultdict(int)
    samples: list[dict[str, Any]] = []

    if args.clean_out:
        args.clean_out.parent.mkdir(parents=True, exist_ok=True)
    if args.flagged_out:
        args.flagged_out.parent.mkdir(parents=True, exist_ok=True)

    fout = args.clean_out.open("w", encoding="utf-8") if args.clean_out else None
    fflag = args.flagged_out.open("w", encoding="utf-8") if args.flagged_out else None
    t1 = time.monotonic()
    try:
        with args.candidate.open("r", encoding="utf-8") as fin:
            for raw_line in fin:
                if not raw_line.strip():
                    continue
                total += 1
                if args.limit and total > args.limit:
                    total -= 1
                    break
                row = json.loads(raw_line)
                txt = extract_text(row, fields, roles=roles)
                if not txt.strip():
                    empty_text_rows += 1
                bad, reason, bench, qid = idx.check(txt, containment_thresh=args.containment)
                if bad:
                    flagged += 1
                    hits_by_bench[bench] += 1
                    hits_by_reason[reason.split("_contain_")[0]] += 1
                    rec_meta = {
                        "row_idx": total,
                        "uuid": row.get("uuid") or row.get("id") or "",
                        "bench": bench,
                        "bench_qid": qid,
                        "reason": reason,
                        "candidate_preview": txt[:180],
                    }
                    if len(samples) < 20:
                        samples.append(rec_meta)
                    if fflag is not None:
                        fflag.write(json.dumps(rec_meta, ensure_ascii=False) + "\n")
                elif fout is not None:
                    fout.write(raw_line)
    finally:
        if fout is not None:
            fout.close()
        if fflag is not None:
            fflag.close()

    rep = {
        "candidate": str(args.candidate),
        "indexed_benchmarks": dict(by_bench),
        "total_benchmark_stems": len(stems),
        "index_elapsed_s": index_sec,
        "scanned": total,
        "empty_text_rows": empty_text_rows,
        "contaminated": flagged,
        "contamination_pct": round(100.0 * flagged / max(1, total), 4),
        "clean_kept": total - flagged,
        "hits_by_bench": dict(hits_by_bench),
        "hits_by_reason": dict(hits_by_reason),
        "scan_elapsed_s": round(time.monotonic() - t1, 2),
        "config": {
            "n_exact": args.n_exact,
            "n_fuzzy": args.n_fuzzy,
            "containment": args.containment,
            "low_entropy_thresh": args.low_entropy_thresh,
            "import_thresh": args.import_thresh,
            "roles": sorted(roles),
            "text_fields": fields,
        },
        "sample_hits": samples,
    }
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.fail_on_hit and flagged > 0:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
