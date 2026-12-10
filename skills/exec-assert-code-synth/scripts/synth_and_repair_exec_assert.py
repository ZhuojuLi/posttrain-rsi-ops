#!/usr/bin/env python3
"""Track B Scale Engine: Synthesize 1K-10K+ Executable-Assert Scientific Coding Problems,
run isolated sandbox + AST Stub-mutation gating, 2-round no-think Traceback self-repair,
and 13-gram benchmark decontamination.

Modes:
  --mode generate : XML 4-tag no-think generation (50% Evol + 50% Repo-Grounded) with strategy rotation.
  --mode sandbox  : Run inside isolated sandbox verifying reference_code + >=5 asserts + Stub mutation FAIL.
  --mode repair   : Fast no-think Traceback self-repair (T=0.35) feeding exact sandbox stderr back.
  --mode decontam : 13-gram decontamination (exempting pure LaTeX/matrix FPs) + SHA-256 dedup.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse

EVOL_SYSTEM = """You are a world-class scientific-computing benchmark author.
Given a verified seed scientific domain and a target evolution strategy, design a BRAND-NEW, substantially HARDER, 100% self-contained Python 3 scientific programming problem WITHOUT copying the seed text.

Evolution strategies:
1. `multistep_chain`: 2-3 interdependent Python functions with EXACT requested names/signatures (`step1_...` -> `step2_...` -> `solve_...`) where each step feeds the next.
2. `physics_boundary_upgrade`: Elevate physical/mathematical rigor (higher dimension, coupled nonlinear terms, non-trivial boundary conditions, conservation laws, or numerically stable algorithms like log-sum-exp/QR/SVD/symplectic integrators).
3. `vectorization_perf_stress`: Scientific computation where naive Python nested loops miss a strict runtime budget on large N, requiring NumPy/SciPy vectorization or FFT/KDTree/sparse linear algebra.

CRITICAL QUALITY RULES:
1. 2-3 functions, reference solution 40-120 lines. Zero external files, zero stdin, zero `plt.show()`, never use deprecated `np.trapz` (use `np.trapezoid`).
2. `test_suite` assumes `reference_solution` is already defined in namespace (NEVER redefine solution functions in `test_suite`).
3. NEVER guess magic decimal outputs in your head inside `test_suite`! Write >=6 rigorous `assert` tests based on analytical limits, physical conservation/symmetry/invariance laws, small-N cross-checks, exact shape/dtype, and edge cases. Must run in < 4 seconds.

Return ONLY these 4 XML-delimited sections:
<meta>{"title": "Concise title", "domain": "physics_md | math_numerical | chem_materials | bio_med | cs_ml_graph | geo_astro", "required_functions": ["func1", "func2"]}</meta>
<problem>Full self-contained Markdown Problem Description with exact signatures, equations, units/conventions, and return types/shapes.</problem>
<reference_code>
```python
# complete runnable reference implementation
```
</reference_code>
<test_suite>
```python
# >=6 rigorous executable assert statements
```
</test_suite>"""

REPO_SYSTEM = """You are a world-class scientific-computing benchmark author.
Given a target scientific Python library sub-topic installed in Python 3.12 (`numpy`, `scipy`, `sympy`, `networkx`, `pandas`, `sklearn`, `skimage`, `Bio`, `rdkit`, `astropy`, `netCDF4`), author a BRAND-NEW, challenging, 100% self-contained scientific programming problem (2-3 interdependent functions, 40-120 lines reference code).

CRITICAL QUALITY RULES:
1. Zero external pre-existing files, zero stdin, zero `plt.show()`, never use deprecated `np.trapz` (use `np.trapezoid`) or `scipy.misc`.
2. `test_suite` assumes `reference_solution` is already defined in namespace (NEVER redefine solution functions).
3. NEVER guess raw magic floating-point constants in your head inside `test_suite`! Write >=6 rigorous `assert` statements checking exact analytical limits, invariants & symmetries, small-N cross-checks, shapes/dtypes, and edge cases. Must run in < 4 seconds.

Return ONLY these 4 XML-delimited sections:
<meta>{"title": "Concise title", "domain": "physics_md | math_numerical | chem_materials | bio_med | cs_ml_graph | geo_astro", "target_lib": "scipy | rdkit | Bio | astropy | sympy | networkx | skimage | sklearn | pandas | netCDF4", "required_functions": ["func1", "func2"]}</meta>
<problem>Full self-contained Markdown Problem Description with exact signatures, equations, units/conventions, and return types/shapes.</problem>
<reference_code>
```python
# complete runnable reference implementation
```
</reference_code>
<test_suite>
```python
# >=6 rigorous executable assert statements
```
</test_suite>"""

REPAIR_SYSTEM = """You are a senior scientific-computing engineer fixing a benchmark problem whose `reference_solution + test_suite` failed in Python 3.12.
Diagnose the exact bug from the traceback and fix `reference_solution` (and align `problem_description` / `test_suite` if needed) so all 3 are 100% mathematically sound, pass cleanly in < 4s, and preserve >=6 rigorous `assert` statements that FAIL on stub/wrong code.
Return ONLY the complete fixed 4 XML sections (`<meta>`, `<problem>`, `<reference_code>`, `<test_suite>`), with NO nested XML tags inside `<problem>`."""

REPO_TOPICS_30 = [
    ("scipy", "scipy.linalg: generalized symmetric eigenvalue problems (`eigh`), matrix exponential (`expm`), Cholesky/QR/SVD regularized linear systems"),
    ("scipy", "scipy.sparse.linalg: 2D/3D finite-difference PDE operators (Poisson/Helmholtz/Schrodinger) via `spsolve`, `cg`, `gmres`, or `eigsh`"),
    ("scipy", "scipy.integrate: stiff chemical/biological ODE systems via `solve_ivp` (Radau/BDF) with analytical Jacobian and conservation laws"),
    ("scipy", "scipy.integrate: multi-dimensional quadrature (`dblquad`/`simpson`/`trapezoid`) and boundary value problems (`solve_bvp`)"),
    ("scipy", "scipy.optimize: constrained nonlinear least squares (`least_squares`), trust-region (`minimize`), or root finding (`root`/`brentq`)"),
    ("scipy", "scipy.optimize: linear programming (`linprog`) and assignment/transport (`linear_sum_assignment`) in scientific models"),
    ("scipy", "scipy.signal: Butterworth/Chebyshev zero-phase filtering (`sosfiltfilt`), Welch PSD, Hilbert envelope, or Savitzky-Golay derivative"),
    ("scipy", "scipy.fft: 1D/2D/3D spectral differentiation, FFT Poisson solver with periodic BCs, or cross-correlation phase-shift registration"),
    ("scipy", "scipy.spatial: periodic `cKDTree` neighbor lists, radial distribution function g(r), Delaunay/Voronoi geometry, or Kabsch alignment"),
    ("scipy", "scipy.special: spherical Bessel (`spherical_jn`), Legendre polynomials (`eval_legendre`), Laguerre/Hermite wavefunctions, or Airy roots"),
    ("scipy", "scipy.stats: Kolmogorov-Smirnov/Anderson-Darling/MLE inference, circular statistics, KDE, or bootstrap CIs"),
    ("scipy", "scipy.interpolate: cubic spline / PCHIP / RBF / bivariate grid interpolation with exact derivative or integral conservation checks"),
    ("rdkit", "rdkit.Chem: SMARTS substructure matching, molecular formula/exact mass/Lipinski descriptors, aromaticity and ring-system analysis"),
    ("rdkit", "rdkit.Chem.rdFingerprintGenerator & DataStructs: Morgan fingerprints, Tanimoto similarity matrix, greedy MaxMin/Butina clustering"),
    ("rdkit", "rdkit.Chem.Scaffolds & Chem: Bemis-Murcko scaffolds, canonical SMILES deduplication, stereocenter enumeration"),
    ("Bio", "Bio.Align: `PairwiseAligner` global/local alignment with custom affine gap penalties, substitution matrices, and normalized identity"),
    ("Bio", "Bio.Seq & Bio.SeqUtils: multi-frame ORF discovery, reverse-complement translation, GC skew, melting temperature, codon usage bias"),
    ("Bio", "Bio.Phylo: Newick tree parsing (io.StringIO), pairwise patristic distance matrix, Robinson-Foulds or UPGMA/NJ tree construction"),
    ("astropy", "astropy.coordinates & units: SkyCoord ICRS/Galactic/FK5 frame conversions, angular separation catalog cross-matching"),
    ("astropy", "astropy.cosmology: FlatLambdaCDM luminosity/angular-diameter/comoving distance, lookback time, and distance modulus"),
    ("astropy", "astropy.timeseries & stats: Lomb-Scargle periodogram peak frequency recovery on irregularly sampled noisy light curves"),
    ("sympy", "sympy: symbolic differentiation/integration + `lambdify` compiling exact analytical Jacobian/Hessian into fast NumPy Newton solver"),
    ("sympy", "sympy: exact Euler-Lagrange equations of motion derived symbolically and integrated numerically with energy conservation check"),
    ("networkx", "networkx: normalized graph Laplacian Fiedler spectral bipartitioning, algebraic connectivity, and Cheeger cut evaluation"),
    ("networkx", "networkx: DAG critical-path scheduling, topological wave propagation, or max-flow/min-cut capacity networks"),
    ("networkx", "networkx: weighted shortest-path centrality, community modularity Q, or discrete-time SIR/Kuramoto network dynamics"),
    ("skimage", "skimage.filters / morphology / measure: fluorescence cell segmentation, Otsu/watershed + distance transform, `regionprops`"),
    ("skimage", "skimage.transform / feature: Radon/inverse Radon sinogram reconstruction, phase cross-correlation registration, structure tensor"),
    ("sklearn", "sklearn: Gaussian Process / Kernel Ridge regression with anisotropic kernels, PCA/FastICA blind source separation, spectral clustering"),
    ("pandas", "pandas: irregular multi-sensor time-series resampling, causal EWMA filtering, anti-lookahead rolling stats, and netCDF4 spherical means"),
]

BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
XML_LEAK_RE = re.compile(r"</?(?:meta|problem|reference_code|test_suite)>", re.I)
WORD_RE = re.compile(r"[a-z0-9_]+")
LATEX_MATH_TOKENS = {
    "frac", "left", "right", "partial", "mathbf", "mathrm", "mathcal", "delta", "sigma", "epsilon",
    "theta", "alpha", "beta", "gamma", "lambda", "omega", "nabla", "sqrt", "sum", "int", "prod",
    "cdot", "times", "approx", "equiv", "leq", "geq", "infty", "text", "vec", "hat", "bar", "lj",
}


def load_env_key(env_file: Path | None, key_var: str, fallback: str = "EMPTY") -> str:
    if os.environ.get(key_var):
        return os.environ[key_var].strip()
    if env_file is not None and env_file.exists():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if s.startswith(f"{key_var}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return fallback


def _strip_fence(s: str) -> str:
    s = (s or "").strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", s, re.S | re.I)
    return m.group(1).strip() if m else s


def parse_xml_synth(raw_content: str) -> dict[str, Any] | None:
    def grab(tag: str) -> str:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", raw_content or "", re.S | re.I)
        return m.group(1).strip() if m else ""

    prob = grab("problem")
    ref = _strip_fence(grab("reference_code"))
    tst = _strip_fence(grab("test_suite"))
    if not (prob and ref and tst) or XML_LEAK_RE.search(prob):
        return None
    meta: dict[str, Any] = {}
    raw_meta = grab("meta")
    if raw_meta:
        try:
            meta = json.loads(raw_meta[raw_meta.find("{") : raw_meta.rfind("}") + 1])
        except Exception:
            meta = {}
    return {
        "title": meta.get("title") or "Scientific Problem",
        "domain": meta.get("domain") or "other",
        "target_lib": meta.get("target_lib"),
        "required_functions": meta.get("required_functions") or [],
        "problem_description": prob,
        "reference_solution": ref,
        "test_suite": tst,
    }


def call_nothink_xml(base_url: str, api_key: str, model: str, system: str, user: str, temperature: float = 0.85) -> dict[str, Any] | None:
    u = urllib.parse.urlparse(base_url.rstrip("/") + "/chat/completions")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": 8192,
        "temperature": temperature,
        "top_p": 0.95,
        "thinking": {"type": "disabled"},
        "stream": True,
    }
    conn = (
        http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=180)
        if u.scheme == "https"
        else http.client.HTTPConnection(u.hostname, u.port or 80, timeout=180)
    )
    t0 = time.monotonic()
    ct_parts: list[str] = []
    try:
        conn.request(
            "POST",
            u.path,
            body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')[:200]}")
        for raw_ln in resp:
            if time.monotonic() - t0 > 240.0:
                raise TimeoutError("wall_timeout(240s)")
            ln = raw_ln.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            ds = ln[5:].strip()
            if ds == "[DONE]":
                break
            try:
                ch = json.loads(ds)
            except json.JSONDecodeError:
                continue
            d = ((ch.get("choices") or [{}])[0]).get("delta") or {}
            if d.get("content"):
                ct_parts.append(str(d["content"]))
    finally:
        conn.close()
    return parse_xml_synth("".join(ct_parts))


def make_mutated_stub(ref_code: str) -> str:
    try:
        tree = ast.parse(ref_code)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.body = [ast.Return(value=ast.Constant(value=None))]
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    sub.body = [ast.Return(value=ast.Constant(value=None))]
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def count_asserts(test_code: str) -> int:
    try:
        return sum(1 for n in ast.walk(ast.parse(test_code)) if isinstance(n, ast.Assert))
    except SyntaxError:
        return 0


def run_isolated(code_bytes: bytes, timeout: float) -> tuple[int, str, str, bool]:
    with tempfile.TemporaryDirectory(prefix="synth_sb_") as td:
        sp = Path(td) / "run.py"
        sp.write_bytes(code_bytes)
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env.setdefault("MPLCONFIGDIR", td)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run([sys.executable, str(sp)], cwd=td, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            return proc.returncode, proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"), False
        except subprocess.TimeoutExpired:
            return -1, "", "timeout", True


def build_strategy_index(g_idx: int, num_seeds: int, num_strats: int = 3) -> int:
    """Rotate strategy on wrap-around so identical (seed, strategy) pairs never collide even when num_seeds % num_strats == 0."""
    return (g_idx + (g_idx // max(1, num_seeds))) % num_strats


def run_generate(args: argparse.Namespace) -> int:
    api_key = load_env_key(args.env_file, args.key_var)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "scale_raw_generated.jsonl"

    seeds: list[dict[str, Any]] = []
    for sp in args.seeds_jsonl:
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                seeds.append(json.loads(ln))
    if args.n_evol > 0 and not seeds:
        raise SystemExit("--seeds-jsonl is required when --n-evol > 0")
    rng = random.Random(args.rng_seed)
    rng.shuffle(seeds)

    jobs: list[dict[str, Any]] = []
    strats = ["multistep_chain", "physics_boundary_upgrade", "vectorization_perf_stress"]
    for idx in range(args.n_evol):
        g_idx = args.seed_offset + idx
        sd = seeds[g_idx % len(seeds)]
        strat = strats[build_strategy_index(g_idx, len(seeds), len(strats))]
        pdesc = sd["messages"][1]["content"] if "messages" in sd else sd.get("problem_description", "")
        jobs.append({
            "synth_id": f"sevol_{g_idx:04d}_{strat[:5]}",
            "track": "evol_seed",
            "strategy": strat,
            "parent_id": sd.get("id") or sd.get("problem_id"),
            "system": EVOL_SYSTEM,
            "user": (
                f"## Evolution Strategy: `{strat}` (variation #{g_idx+1})\n\n"
                f"## Inspiration Domain Seed (DO NOT copy wording — author a genuinely new harder problem!)\n"
                f"{pdesc[:4500]}\n\nOutput ONLY the 4 XML sections."
            ),
        })

    angles = [
        "2-3 step chained analytical + numerical pipeline with conservation checks",
        "inverse parameter estimation / constrained optimization with sensitivity check",
        "edge-case-rich high-precision scientific computation with symmetry & invariance assertions",
        "vectorized multi-dimensional simulation with small-N exact verification + large-N timing check",
        "ill-conditioned / stiff numerical regime requiring log-space, QR/SVD, or implicit stabilization",
    ]
    for idx in range(args.n_repo):
        g_idx = args.seed_offset + idx
        lib, topic = REPO_TOPICS_30[g_idx % len(REPO_TOPICS_30)]
        ang = angles[(g_idx // len(REPO_TOPICS_30)) % len(angles)]
        jobs.append({
            "synth_id": f"srepo_{g_idx:04d}_{lib}",
            "track": "repo_grounded",
            "strategy": f"{lib}:{ang[:32]}",
            "parent_id": None,
            "system": REPO_SYSTEM,
            "user": (
                f"## Target Scientific Library & Area\n- Library: `{lib}`\n- Topic: {topic}\n"
                f"- Design Angle (seed #{g_idx+1}): {ang}\n\n"
                f"Author a completely original, challenging, self-contained scientific programming problem with >=6 non-guessed executable asserts. "
                f"Output ONLY the 4 XML sections."
            ),
        })

    done_ids = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                if o.get("ok"):
                    done_ids.add(o["synth_id"])
    todo = [j for j in jobs if j["synth_id"] not in done_ids]
    print(f"[scale-gen] total={len(jobs)} todo={len(todo)} already_done={len(done_ids)} workers={args.workers}", flush=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for j in todo:
        q.put(j)
    for _ in range(args.workers):
        q.put(None)
    lock, stats, t0 = threading.Lock(), Counter(), time.monotonic()

    def worker() -> None:
        while True:
            j = q.get()
            if j is None:
                q.task_done()
                return
            parsed, err = None, None
            for att in range(4):
                try:
                    parsed = call_nothink_xml(args.base_url, api_key, args.model, j["system"], j["user"], temperature=0.85)
                    if parsed:
                        err = None
                        break
                except Exception as e:
                    err = str(e)
                    time.sleep(min(20.0, 2.0 * (att + 1)))
            rec = {"synth_id": j["synth_id"], "track": j["track"], "strategy": j["strategy"], "parent_id": j["parent_id"], "ok": parsed is not None, "error": err, **(parsed or {})}
            with lock:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats["ok" if rec["ok"] else "fail"] += 1
                if stats["done"] % 50 == 0 or stats["done"] == len(todo):
                    rate = stats["done"] / max(time.monotonic() - t0, 1e-6)
                    print(f"[scale-gen] {stats['done']}/{len(todo)} ok={stats['ok']} fail={stats['fail']} rate={rate:.2f}/s", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[scale-gen] COMPLETE: {dict(stats)} elapsed={(time.monotonic()-t0)/60:.1f}m", flush=True)
    return 0


def eval_sandbox_record(r: dict[str, Any], min_asserts: int = 5, timeout: float = 12.0) -> dict[str, Any]:
    """Verify reference_solution + >=min_asserts + module isolation + AST return-None Stub mutation failure."""
    if not r.get("ok"):
        return {**r, "verified_usable": False, "fail_reason": "gen_failed"}
    ref, tst = r.get("reference_solution") or "", r.get("test_suite") or ""
    if XML_LEAK_RE.search(r.get("problem_description") or ""):
        return {**r, "verified_usable": False, "fail_reason": "xml_scaffold_leak"}
    n_a = count_asserts(tst)
    if n_a < min_asserts:
        return {**r, "verified_usable": False, "fail_reason": f"too_few_asserts({n_a})"}
    try:
        compile(ref, "ref.py", "exec")
        compile(tst, "tst.py", "exec")
    except SyntaxError as e:
        return {**r, "verified_usable": False, "fail_reason": f"syntax_error:{e}"}
    driver = (
        "__ns = {'__name__': 'candidate_solution'}\n"
        f"exec(compile({ref!r}, 'ref.py', 'exec'), __ns)\n"
        f"exec(compile({tst!r}, 'tst.py', 'exec'), __ns)\n"
    ).encode("utf-8")
    rc, out, err, to = run_isolated(driver, timeout)
    if to:
        return {**r, "verified_usable": False, "fail_reason": "ref_timeout", "stderr": err[-800:]}
    if rc != 0 or BAD_NUM_RE.search(out or ""):
        return {**r, "verified_usable": False, "fail_reason": "ref_test_failed", "stderr": err[-1200:]}
    stub = make_mutated_stub(ref)
    if stub:
        stub_drv = (
            "__ns = {'__name__': 'candidate_solution'}\n"
            f"exec(compile({stub!r}, 'stub.py', 'exec'), __ns)\n"
            f"exec(compile({tst!r}, 'tst.py', 'exec'), __ns)\n"
        ).encode("utf-8")
        s_rc, _, _, s_to = run_isolated(stub_drv, min(6.0, timeout))
        if (not s_to) and s_rc == 0:
            return {**r, "verified_usable": False, "fail_reason": "trivial_tests_passed_on_stub"}
    return {**r, "verified_usable": True, "assert_count": n_a, "fail_reason": None}


def run_sandbox(args: argparse.Namespace) -> int:
    dedup = {}
    for ln in (args.out_dir / "scale_raw_generated.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            dedup[o["synth_id"]] = o
    items = [dedup[k] for k in sorted(dedup)]
    t0 = time.monotonic()

    res = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(eval_sandbox_record, r, args.min_asserts, args.timeout) for r in items]):
            res.append(fut.result())
    res.sort(key=lambda x: x["synth_id"])
    with (args.out_dir / "scale_sandbox_verified.jsonl").open("w", encoding="utf-8") as f:
        for x in res:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    usable = [x for x in res if x["verified_usable"]]
    with (args.out_dir / "scale_usable_problems.jsonl").open("w", encoding="utf-8") as f:
        for x in usable:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"[scale-sandbox] DONE total={len(res)} usable={len(usable)} ({len(usable)/max(len(res),1)*100:.1f}%) elapsed={time.monotonic()-t0:.1f}s", flush=True)
    return 0


def run_repair(args: argparse.Namespace) -> int:
    api_key = load_env_key(args.env_file, args.key_var)
    raw_map = {o["synth_id"]: o for o in (json.loads(l) for l in (args.out_dir / "scale_raw_generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    sb_rows = [json.loads(l) for l in (args.out_dir / "scale_sandbox_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fails = [r for r in sb_rows if not r.get("verified_usable")]
    print(f"[scale-repair] Repairing {len(fails)}/{len(sb_rows)} failed items (workers={args.workers})...", flush=True)

    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    for r in fails:
        q.put(r)
    for _ in range(args.workers):
        q.put(None)
    repaired: dict[str, dict[str, Any]] = {}
    lock, done, t0 = threading.Lock(), 0, time.monotonic()

    def worker() -> None:
        nonlocal done
        while True:
            r = q.get()
            if r is None:
                q.task_done()
                return
            sid = r["synth_id"]
            orig = raw_map[sid]
            user_msg = (
                f"## Failed Sandbox Reason: `{r.get('fail_reason')}`\n"
                f"## Exact Sandbox Traceback\n```\n{(r.get('stderr') or '(timeout/empty)')[-1800:]}\n```\n\n"
                f"## Original Problem\n{orig.get('problem_description','')[:7000]}\n\n"
                f"## Original Reference\n```python\n{orig.get('reference_solution','')[:7000]}\n```\n\n"
                f"## Original Test Suite\n```python\n{orig.get('test_suite','')[:5000]}\n```\n\n"
                f"Fix cleanly and return ONLY the 4 XML sections."
            )
            parsed = None
            for att in range(3):
                try:
                    parsed = call_nothink_xml(args.base_url, api_key, args.model, REPAIR_SYSTEM, user_msg, temperature=0.35)
                    if parsed:
                        break
                except Exception:
                    time.sleep(2.0 * (att + 1))
            with lock:
                done += 1
                if parsed:
                    repaired[sid] = {"synth_id": sid, "track": orig["track"], "strategy": orig["strategy"], "parent_id": orig.get("parent_id"), "ok": True, **parsed}
                if done % 50 == 0 or done == len(fails):
                    print(f"[scale-repair] {done}/{len(fails)} repaired_ok={len(repaired)}", flush=True)
            q.task_done()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    merged = [repaired.get(sid) or raw_map[sid] for sid in sorted(raw_map)]
    with (args.out_dir / "scale_raw_generated.jsonl").open("w", encoding="utf-8") as f:
        for m in merged:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    print(f"[scale-repair] DONE repaired_ok={len(repaired)}/{len(fails)} elapsed={(time.monotonic()-t0)/60:.1f}m", flush=True)
    return 0


def _is_formula_ngram(ng: tuple[str, ...]) -> bool:
    math_like = sum(1 for w in ng if w.isdigit() or len(w) <= 1 or w in LATEX_MATH_TOKENS or re.fullmatch(r"[a-z]_?[0-9a-z]?", w))
    return math_like >= 8


def run_decontam(args: argparse.Namespace) -> int:
    idx: dict[tuple[str, ...], str] = {}
    if args.decontam_dir and args.decontam_dir.exists():
        for p in sorted(args.decontam_dir.glob("*.jsonl")):
            for ln in p.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                row = json.loads(ln)
                txt = row.get("text") or row.get("prompt") or row.get("question") or ""
                ws = WORD_RE.findall(str(txt).lower())
                for i in range(0, max(0, len(ws) - args.ngram + 1)):
                    ng = tuple(ws[i : i + args.ngram])
                    if ng not in idx:
                        idx[ng] = p.stem
    usable = [json.loads(l) for l in (args.out_dir / "scale_usable_problems.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    clean, dropped_dec, dropped_dup, fp_exempt = [], 0, 0, 0
    seen_h = set()
    for r in usable:
        p = r["problem_description"].strip()
        h = hashlib.sha256(p.encode("utf-8")).hexdigest()
        if h in seen_h:
            dropped_dup += 1
            continue
        ws = WORD_RE.findall(p.lower())
        prose_hit, form_hit = False, False
        for i in range(0, max(0, len(ws) - args.ngram + 1)):
            ng = tuple(ws[i : i + args.ngram])
            if ng in idx:
                if _is_formula_ngram(ng):
                    form_hit = True
                else:
                    prose_hit = True
                    break
        if prose_hit:
            dropped_dec += 1
            continue
        if form_hit:
            fp_exempt += 1
        seen_h.add(h)
        clean.append(r)
    with (args.out_dir / "scale_usable_decontam.jsonl").open("w", encoding="utf-8") as f:
        for c in clean:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(
        f"[scale-decontam] index_ngrams={len(idx):,} input={len(usable)} clean={len(clean)} "
        f"dropped_decontam={dropped_dec} dropped_dup={dropped_dup} formula_fp_exempted={fp_exempt}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthesize, sandbox+stub-verify, repair, and decontaminate executable-assert coding tasks.")
    p.add_argument("--mode", required=True, choices=["generate", "sandbox", "repair", "decontam"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--decontam-dir", type=Path, default=None)
    p.add_argument("--n-evol", type=int, default=1000)
    p.add_argument("--n-repo", type=int, default=1000)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--rng-seed", type=int, default=20261210)
    p.add_argument("--base-url", type=str, default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default=os.environ.get("SYNTH_MODEL") or "strong-teacher-model")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--key-var", type=str, default="LLM_API_KEY")
    p.add_argument("--min-asserts", type=int, default=5)
    p.add_argument("--ngram", type=int, default=13)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--timeout", type=float, default=12.0)
    args = p.parse_args(argv)
    if args.mode == "generate":
        return run_generate(args)
    if args.mode == "sandbox":
        return run_sandbox(args)
    if args.mode == "repair":
        return run_repair(args)
    return run_decontam(args)


if __name__ == "__main__":
    sys.exit(main())
