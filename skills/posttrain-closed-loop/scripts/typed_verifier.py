#!/usr/bin/env python3
"""Multi-Domain Deterministic Typed Verifier + CAS + Weighted Atomic Rubric + Negative Control.

Zero required external dependencies (pure Python 3.10+ stdlib; optional `sympy`
auto-detected for symbolic CAS simplification alongside AST-safe multi-point numeric
equivalence verification).

Supported answer types (`infer_vtype` / explicit `item["vtype"]`):
  - `mcq`           : Single-letter option (A-J) or exact unique option text; blocks multi-letter hedging.
  - `integer`       : Exact integer match (counts never get tolerance; chart-pool integers allow chart tol).
  - `numeric`       : Real number / sci-notation / units / %; tolerance = max(2% rel, 3% axis-range, 5% chart).
  - `numeric_expr`  : Constant LaTeX expression (\\frac, \\sqrt, \\pi, ^, trig/log/exp, degrees).
  - `symbolic_cas`  : Algebraic/scientific expression with free variables (SymPy CAS if installed + AST probe).
  - `tuple`         : Ordered numeric vector/tuple, e.g. `(0.111, -0.444)` with elementwise tolerance.
  - `set`           : Unordered set/list of >=2 short items, e.g. `['Alcohol', 'Amide']` or `7, 5`.
  - `sequence`      : Ordered domain token sequence (e.g. music notation `D#5 G#5 D#5 B4`).
  - `short_str`     : <= 6 words normalized exact/plural match + negation-guarded bounded containment.
  - `atomic_rubric` : Structured weighted criteria (`Essential Criteria` with `weight`, `essential`,
                      deterministic `required_keywords`/`anchor_regex`/`forbidden_keywords`, or
                      pluggable `llm_judge_fn` at `temperature=0, thinking=disabled`).
  Not rule-verifiable without rubric:
  - `abstain_gold`  : Empty / None / N/A / null / unknown gold.
  - `free_text`     : Open-ended multi-sentence prose lacking an atomic rubric.

CLI:
  python3 typed_verifier.py --selftest
  python3 typed_verifier.py --neg-control
  python3 typed_verifier.py --neg-control --input candidates.jsonl --max-false-accept 0.01
  python3 typed_verifier.py --grade --input rollouts.jsonl --out graded.jsonl
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable

try:
    import sympy as _sympy  # type: ignore
    HAS_SYMPY = True
except ImportError:
    _sympy = None
    HAS_SYMPY = False


DEFAULT_CHART_POOLS = frozenset({
    "matsci_2026", "scivqa", "scivqa_visual", "multichart_2026",
    "mechvqa_2026", "chemvqa_2k", "sci_chart_hard", "chartqa",
})
COUNT_Q_RE = re.compile(r"\b(?:how many|number of|count|total number)\b", re.I)
NOTE_TOK_RE = re.compile(
    r"^(?:[whqesxt]\.{0,2}~?)?[A-Ga-g](?:#|b|##|bb)?\d$|^[whqest]\.{0,2}~?$|^[whqest]\.{0,2}~?[A-G](?:#|b)?\d$"
)
NEG_WORDS = frozenset({
    "no", "not", "none", "without", "absent", "neither", "nor", "never",
    "non", "negative", "false", "incorrect", "unlikely", "cannot",
})
ARTICLES = frozenset({"a", "an", "the"})
OPT_LINE_RE = re.compile(r"(?:^|\n)\s*\(?([A-J])[\).:：]\s*(.+)")
DELIM_DOUBLE_PIPE_RE = re.compile(r"\|\|([^|]+)\|\|")
DELIM_DOUBLE_ANGLE_RE = re.compile(r"<<([^<>]+)>>")

GREEK_NAMES = (
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
    "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega",
)

SAFE_MATH_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "ln": math.log,
    "log": math.log10,
    "exp": math.exp,
    "abs": abs,
}
SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


# ---------------------------------------------------------------------------
# Extraction (strictly post-</think>)
# ---------------------------------------------------------------------------
def extract_boxed_all(text: str) -> list[str]:
    out: list[str] = []
    i = 0
    while True:
        pos = text.find("\\boxed{", i)
        if pos == -1:
            return out
        depth = 0
        j = pos + 7
        start = j
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    out.append(text[start:j].strip())
                    break
                depth -= 1
            j += 1
        i = j + 1


def strip_thinking_prefix(response: str) -> tuple[str, bool]:
    """Return `(visible_body, has_unclosed_think)`."""
    if not response:
        return "", False
    low = response.lower()
    if "<think>" in low and "</think>" not in low:
        return "", True
    if "</think>" in low:
        idx = low.rfind("</think>")
        return response[idx + len("</think>") :].strip(), False
    return response.strip(), False


def extract_final(response: str) -> str:
    """Extract final short answer after `</think>` from `\\boxed{}`, `||...||`, `<<...>>`, or `Final Answer:`."""
    body, unclosed = strip_thinking_prefix(response)
    if unclosed or not body:
        return ""
    bx = extract_boxed_all(body)
    if bx:
        return bx[-1]
    pipes = DELIM_DOUBLE_PIPE_RE.findall(body)
    if pipes:
        return pipes[-1].strip()
    angles = DELIM_DOUBLE_ANGLE_RE.findall(body)
    if angles:
        return angles[-1].strip()
    m = re.findall(r"(?:Final\s*Answer|Answer)\s*[:：]\s*(.+)", body, flags=re.I)
    if m:
        cand = m[-1].strip().splitlines()[0].strip()
        cand = re.sub(r"^\*\*(.+)\*\*$", r"\1", cand).strip(" .")
        return cand
    return ""


# ---------------------------------------------------------------------------
# Text & LaTeX Normalization
# ---------------------------------------------------------------------------
def strip_latex_wrappers(s: str) -> str:
    s = str(s or "").strip().replace("\\$", "")
    for a, b in (("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        while s.startswith(a) and s.endswith(b) and len(s) >= len(a) + len(b):
            s = s[len(a) : len(s) - len(b)].strip()
    s = s.replace("$", "")
    for _ in range(4):
        s2 = re.sub(
            r"\\(?:text|mathrm|textbf|mathbf|operatorname|rm|mathit|mathsf)\s*\{([^{}]*)\}",
            r"\1",
            s,
        )
        if s2 == s:
            break
        s = s2
    s = (
        s.replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\!", "")
        .replace("\\ ", " ")
        .replace("~", " ")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\displaystyle", "")
    )
    return s.strip()


def norm_text(s: str) -> str:
    s = strip_latex_wrappers(s).lower()
    s = re.sub(r"[‐‑‒–—−]", "-", s)
    s = re.sub(r"[^\w\s\-+./#%°]", " ", s)
    toks = [t for t in s.split() if t not in ARTICLES]
    return " ".join(toks).strip(" .")


def options_from(item: dict[str, Any]) -> list[str]:
    opts = item.get("options")
    if isinstance(opts, dict) and opts:
        return sorted(str(k).strip().upper()[:1] for k in opts if str(k).strip())
    if isinstance(opts, list) and opts:
        letters = []
        for idx, o in enumerate(opts):
            so = str(o).strip()
            m = re.match(r"^\(?([A-J])[\).:\s]", so)
            if m and len(so) > 2:
                letters.append(m.group(1).upper())
            elif len(so) == 1 and so.upper() in "ABCDEFGHIJ":
                letters.append(so.upper())
            elif idx < 10:
                letters.append(chr(ord("A") + idx))
        return letters
    prompt = str(item.get("prompt") or item.get("question") or "")
    found = sorted({m.group(1) for m in OPT_LINE_RE.finditer(prompt)})
    return found if len(found) >= 2 else []


def option_texts(item: dict[str, Any]) -> dict[str, str]:
    opts = item.get("options")
    if isinstance(opts, dict) and opts:
        return {str(k).strip().upper()[:1]: str(v).strip() for k, v in opts.items()}
    if isinstance(opts, list) and opts:
        res: dict[str, str] = {}
        for idx, o in enumerate(opts):
            so = str(o).strip()
            if len(so) == 1 and so.upper() in "ABCDEFGHIJ":
                continue
            m = re.match(r"^\(?([A-J])[\).:：\s]+(.+)$", so)
            if m:
                res[m.group(1).upper()] = m.group(2).strip()
            elif idx < 10:
                res[chr(ord("A") + idx)] = so
        if res:
            return res
    prompt = str(item.get("prompt") or item.get("question") or "")
    return {m.group(1): m.group(2).strip() for m in OPT_LINE_RE.finditer(prompt)}


# ---------------------------------------------------------------------------
# Safe AST Math Evaluator & Symbolic CAS Equivalence
# ---------------------------------------------------------------------------
def latex_to_py_expr(s: str) -> str:
    s = strip_latex_wrappers(s)
    s = s.replace("−", "-").replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    for _ in range(8):
        s2 = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s2 = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", r"((\2)**(1/(\1)))", s2)
        s2 = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s2)
        s2 = re.sub(r"\\sqrt\s*([0-9a-zA-Z]+)", r"sqrt(\1)", s2)
        if s2 == s:
            break
        s = s2

    # Trig powers like \tan^2 \alpha or \sin^{2}(x) -> (tan(alpha))**2
    for fn in ("sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "ln", "log"):
        s = re.sub(
            rf"\\{fn}\s*\^\s*\{{?([0-9]+)\}}?\s*(?:\(([^()]+)\)|\\([a-zA-Z]+)|([a-zA-Z0-9_]+))",
            lambda m, f=fn: f"({f}({m.group(2) or m.group(3) or m.group(4)}))**({m.group(1)})",
            s,
        )

    for g in sorted(GREEK_NAMES, key=len, reverse=True):
        s = re.sub(rf"\\{g}\b", f" {g} ", s)
    s = s.replace("π", " pi ")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = re.sub(r"\\(sin|cos|tan|asin|acos|atan|sinh|cosh|tanh|ln|log|exp|sqrt)\b", r" \1", s)

    # Subscripts like x_1 or k_B -> x_1 / k_B identifier
    s = re.sub(r"([A-Za-z])\s*_\s*\{([A-Za-z0-9]+)\}", r"\1_\2", s)
    s = re.sub(r"([A-Za-z])\s*_\s*([A-Za-z0-9])", r"\1_\2", s)

    s = s.replace("^", "**").replace("{", "(").replace("}", ")")
    s = re.sub(r"\s+", " ", s).strip()

    # Function argument without parens: e.g. `tan alpha` -> `tan(alpha)`
    fn_pat = "|".join(SAFE_MATH_FUNCS.keys())
    s = re.sub(rf"\b({fn_pat})\s+([A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?)\b", r"\1(\2)", s)

    # Insert explicit multiplication: `2 x` / `2(x)` / `(a)(b)` / `a sqrt(b)` / `2 pi`
    # Avoid turning `sin(x)` into `sin*(x)`.
    tok_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?(?:e[-+]?\d+)?|\*\*|[+\-*/(),]")
    tokens = tok_re.findall(s)
    # Verify tokenization covers all non-space characters
    if "".join(tokens) != re.sub(r"\s+", "", s):
        return s

    out_toks: list[str] = []
    for idx, tok in enumerate(tokens):
        if idx > 0:
            prev = tokens[idx - 1]
            prev_is_val = (
                prev == ")"
                or re.fullmatch(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", prev) is not None
                or (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prev) is not None and prev not in SAFE_MATH_FUNCS)
            )
            curr_is_val = (
                tok == "("
                or re.fullmatch(r"\d+(?:\.\d+)?(?:e[-+]?\d+)?", tok) is not None
                or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tok) is not None
            )
            if prev_is_val and curr_is_val:
                out_toks.append("*")
        out_toks.append(tok)
    return "".join(out_toks)


def _safe_eval_ast(node: ast.AST, env: dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in SAFE_CONSTS:
            return SAFE_CONSTS[node.id]
        raise ValueError(f"unbound symbol: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _safe_eval_ast(node.operand, env)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        left = _safe_eval_ast(node.left, env)
        right = _safe_eval_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if abs(right) > 200 or (left < 0 and not float(right).is_integer()):
                raise ValueError("unsafe power domain")
            return float(left ** right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname in SAFE_MATH_FUNCS and len(node.args) == 1 and not node.keywords:
            arg = _safe_eval_ast(node.args[0], env)
            return float(SAFE_MATH_FUNCS[fname](arg))
    raise ValueError("unsupported AST node")


def _extract_free_vars(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in SAFE_MATH_FUNCS and node.id not in SAFE_CONSTS:
                names.add(node.id)
    return names


def parse_number(s: str) -> tuple[float | None, bool]:
    """Return `(value, had_percent)` for numbers, sci-notation, fractions, units, and constant expressions."""
    raw = strip_latex_wrappers(s)
    t = raw.lower().strip()
    t = re.sub(r"^(?:\\approx|\\sim|approximately|approx\.?|about|around|roughly|nearly|≈|~|=)\s*", "", t)
    t = re.sub(r"^[a-z]\s*=\s*", "", t)
    pct = bool(re.search(r"%|\\%|\bpercent\b", t))
    t = t.replace("\\%", "").replace("%", "").replace("percent", "")
    t = t.replace("^\\circ", "").replace("^{\\circ}", "").replace("°", "").replace("\\circ", "")
    if re.fullmatch(r"[-+$]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?:\s*[a-zµμ/°]+)?", t):
        t = t.replace(",", "")
    t = t.replace("$", "").replace("−", "-").strip()

    m = re.fullmatch(r"([-+]?\d*\.?\d+(?:e[-+]?\d+)?)\s*([a-zµμ/%°ω·\s\-^0-9()]*)", t)
    if m and (not m.group(2) or not re.search(r"\d", m.group(2).replace("^", ""))):
        try:
            v = float(m.group(1))
            return (v, pct) if math.isfinite(v) else (None, pct)
        except ValueError:
            pass

    m = re.fullmatch(
        r"([-+]?\d*\.?\d+)\s*(?:\\times|\*|x|×|\\cdot|·)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?\s*([a-zµμ/\s]*)",
        t,
    )
    if m:
        v = float(m.group(1)) * (10.0 ** int(m.group(2)))
        return (v, pct) if math.isfinite(v) else (None, pct)

    m = re.fullmatch(r"([-+]?\d+)\s*/\s*(\d+)", t)
    if m and int(m.group(2)) != 0:
        return int(m.group(1)) / int(m.group(2)), pct

    expr = latex_to_py_expr(t)
    try:
        tree = ast.parse(expr, mode="eval")
        if _extract_free_vars(tree):
            return None, pct
        v = _safe_eval_ast(tree, {})
        return (v, pct) if math.isfinite(v) else (None, pct)
    except Exception:
        return None, pct


def num_tol(item: dict[str, Any], g: float) -> float:
    rtol = float(item.get("rtol", 0.02))
    tol = max(1e-9, rtol * abs(g))
    md = item.get("metadata") or {}
    lo, hi = md.get("axis_y_min"), md.get("axis_y_max")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and hi > lo:
        tol = max(tol, 0.03 * (hi - lo))
    elif item.get("is_chart") or item.get("pool") in DEFAULT_CHART_POOLS:
        tol = max(tol, 0.05 * abs(g))
    return tol


def numbers_match(item: dict[str, Any], pred: str, gold: str, *, exact_int: bool) -> bool:
    pv, ppct = parse_number(pred)
    gv, gpct = parse_number(gold)
    if pv is None or gv is None:
        return False
    if exact_int:
        return abs(pv - gv) < 1e-9
    cands = {pv}
    if gpct and not ppct and abs(pv) <= 1.5:
        cands.add(pv * 100.0)
    if ppct and not gpct and abs(gv) <= 1.5:
        cands.add(pv / 100.0)
    tol = num_tol(item, gv)
    return any(abs(c - gv) <= tol for c in cands)


def symbolic_cas_match(pred: str, gold: str, *, rtol: float = 1e-6) -> tuple[bool, str]:
    """Check algebraic/symbolic equivalence using SymPy CAS (if installed) + AST multi-point probe."""
    def _clean_eq(raw: str) -> str:
        s = strip_latex_wrappers(raw).strip()
        # Strip leading `y =` or `f(x) =` if only one `=` exists
        if s.count("=") == 1:
            lhs, rhs = s.split("=", 1)
            if re.fullmatch(r"\s*[A-Za-z_][A-Za-z0-9_]*(?:\([A-Za-z0-9_,\s]+\))?\s*", lhs):
                return rhs.strip()
        return s

    g_clean = _clean_eq(gold)
    p_clean = _clean_eq(pred)
    if not g_clean or not p_clean:
        return False, "symbolic_empty"

    if norm_text(p_clean) == norm_text(g_clean):
        return True, "symbolic_norm_exact"

    g_expr_str = latex_to_py_expr(g_clean)
    p_expr_str = latex_to_py_expr(p_clean)

    try:
        g_tree = ast.parse(g_expr_str, mode="eval")
        p_tree = ast.parse(p_expr_str, mode="eval")
    except SyntaxError:
        return False, "symbolic_parse_fail"

    g_vars = _extract_free_vars(g_tree)
    p_vars = _extract_free_vars(p_tree)
    # Reject if prediction introduces completely different variables (unless simplifying 0*x, rare in gold)
    if p_vars - g_vars:
        return False, "symbolic_extra_vars"

    all_vars = sorted(g_vars | p_vars)

    if HAS_SYMPY and _sympy is not None:
        try:
            sym_locals: dict[str, Any] = {
                v: _sympy.Symbol(v, positive=True, real=True) for v in all_vars
            }
            sym_locals.update({
                "pi": _sympy.pi,
                "e": _sympy.E,
                "sqrt": _sympy.sqrt,
                "sin": _sympy.sin,
                "cos": _sympy.cos,
                "tan": _sympy.tan,
                "asin": _sympy.asin,
                "acos": _sympy.acos,
                "atan": _sympy.atan,
                "sinh": _sympy.sinh,
                "cosh": _sympy.cosh,
                "tanh": _sympy.tanh,
                "ln": _sympy.log,
                "log": lambda x: _sympy.log(x, 10),
                "exp": _sympy.exp,
                "abs": _sympy.Abs,
            })
            ge = _sympy.sympify(g_expr_str, locals=sym_locals, evaluate=True)
            pe = _sympy.sympify(p_expr_str, locals=sym_locals, evaluate=True)
            diff = _sympy.simplify(pe - ge)
            if diff == 0 or _sympy.trigsimp(diff) == 0:
                return True, "symbolic_sympy_cas"
        except Exception:
            pass

    # Deterministic multi-point numerical equivalence probe over positive non-resonant points
    primes = [0.37, 0.61, 0.83, 1.13, 1.39, 1.71, 2.07, 2.41]
    valid_pts = 0
    for trial in range(6):
        env = {
            v: primes[(idx + trial) % len(primes)] + 0.03 * (trial + 1) * (idx + 1)
            for idx, v in enumerate(all_vars)
        }
        try:
            gv = _safe_eval_ast(g_tree, env)
            pv = _safe_eval_ast(p_tree, env)
        except Exception:
            continue
        if not (math.isfinite(gv) and math.isfinite(pv)):
            continue
        valid_pts += 1
        tol = max(1e-8, rtol * max(1.0, abs(gv)))
        if abs(pv - gv) > tol:
            return False, "symbolic_numeric_mismatch"

    if valid_pts >= 4:
        return True, "symbolic_multipoint_cas"
    return False, "symbolic_indeterminate"


# ---------------------------------------------------------------------------
# Structured Weighted Atomic Rubric Helper (Open-Ended STEM & Humanities)
# ---------------------------------------------------------------------------
def extract_rubric_criteria(item: dict[str, Any]) -> list[dict[str, Any]]:
    rub = item.get("rubric")
    if not rub and isinstance(item.get("reward_model"), dict):
        rub = item["reward_model"].get("rubric")
    if isinstance(rub, str):
        try:
            rub = json.loads(rub)
        except json.JSONDecodeError:
            return []
    if isinstance(rub, list):
        return [c for c in rub if isinstance(c, dict)]
    return []


def _score_single_criterion_deterministic(body: str, crit: dict[str, Any]) -> tuple[float | None, str]:
    """Deterministic anchor/keyword check when criterion specifies anchors."""
    norm_body = norm_text(body)
    body_words = set(norm_body.split())

    forb = crit.get("forbidden_keywords") or []
    for kw in forb:
        nkw = norm_text(str(kw))
        if nkw and re.search(rf"(?<!\w){re.escape(nkw)}(?!\w)", norm_body):
            return 0.0, f"hit_forbidden:{nkw}"

    has_rule = False
    ok = True

    anchor_re = crit.get("anchor_regex")
    if isinstance(anchor_re, str) and anchor_re.strip():
        has_rule = True
        if not re.search(anchor_re, body, flags=re.I | re.S):
            ok = False

    req_all = crit.get("required_keywords") or []
    if req_all:
        has_rule = True
        for kw in req_all:
            nkw = norm_text(str(kw))
            if not nkw:
                continue
            m = re.search(rf"(?<!\w){re.escape(nkw)}(?!\w)", norm_body)
            if not m:
                ok = False
                break
            # Local negation window guard (3 words preceding keyword)
            prefix_words = norm_body[: m.start()].split()[-3:]
            if any(w in NEG_WORDS for w in prefix_words) and not any(w in NEG_WORDS for w in nkw.split()):
                ok = False
                break

    req_any = crit.get("any_keywords") or []
    if req_any:
        has_rule = True
        if not any(
            norm_text(str(kw)) and re.search(rf"(?<!\w){re.escape(norm_text(str(kw)))}(?!\w)", norm_body)
            for kw in req_any
        ):
            ok = False

    if not has_rule:
        return None, "needs_llm_judge"
    if not body_words:
        return 0.0, "empty_response"
    return (1.0 if ok else 0.0), ("anchor_pass" if ok else "anchor_fail")


def verify_atomic_rubric(
    item: dict[str, Any],
    response: str,
    *,
    llm_judge_fn: Callable[[str, str, dict[str, Any]], float | bool] | None = None,
    pass_threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate structured weighted `Essential Criteria` rubrics deterministically."""
    criteria = extract_rubric_criteria(item)
    body, unclosed = strip_thinking_prefix(response)
    if unclosed or not body:
        return {
            "reward": 0.0,
            "continuous_score": 0.0,
            "pred": "",
            "vtype": "atomic_rubric",
            "method": "truncated_or_empty",
            "criteria_results": [],
        }
    if not criteria:
        return {
            "reward": 0.0,
            "continuous_score": 0.0,
            "pred": body[:300],
            "vtype": "atomic_rubric",
            "method": "empty_rubric",
            "criteria_results": [],
        }

    thresh = float(pass_threshold if pass_threshold is not None else item.get("rubric_pass_threshold", 0.70))
    question = str(item.get("prompt") or item.get("question") or "")
    total_w = 0.0
    earned_w = 0.0
    essential_failed = False
    unjudged = 0
    details: list[dict[str, Any]] = []

    for idx, crit in enumerate(criteria):
        w = float(crit.get("weight", 1.0))
        if w == 0:
            continue
        is_essential = bool(crit.get("essential", str(crit.get("category", "")).lower().startswith("essential")))
        det_score, det_why = _score_single_criterion_deterministic(body, crit)

        if det_score == 0.0 and det_why.startswith("hit_forbidden"):
            sc, why = 0.0, det_why
        elif llm_judge_fn is not None and (det_score is None or det_score > 0.0):
            raw_j = llm_judge_fn(question, body, crit)
            j_score = float(raw_j) if isinstance(raw_j, (int, float)) and not isinstance(raw_j, bool) else (1.0 if raw_j else 0.0)
            j_score = max(0.0, min(1.0, j_score))
            if det_score is not None:
                sc = min(det_score, j_score)
                why = "anchor_and_judge"
            else:
                sc = j_score
                why = "llm_judge"
        elif det_score is not None:
            sc, why = det_score, det_why
        else:
            sc, why = 0.0, "needs_llm_judge"
            unjudged += 1

        if w > 0:
            total_w += w
            earned_w += w * sc
            if is_essential and sc < 0.5 and crit.get("strict_essential", False):
                essential_failed = True
        else:
            # Penalty criterion (`weight < 0`): subtracts when triggered (`sc > 0`)
            earned_w += w * sc

        details.append({
            "idx": idx,
            "title": str(crit.get("title") or f"criterion_{idx}"),
            "weight": w,
            "score": sc,
            "reason": why,
        })

    if unjudged == len(details):
        return {
            "reward": 0.0,
            "continuous_score": 0.0,
            "pred": body[:300],
            "vtype": "atomic_rubric",
            "method": "atomic_rubric_needs_judge",
            "criteria_results": details,
        }

    cont = max(0.0, min(1.0, earned_w / max(1e-9, total_w)))
    passed = (cont + 1e-9 >= thresh) and (not essential_failed)
    return {
        "reward": 1.0 if passed else 0.0,
        "continuous_score": round(cont, 4),
        "pred": body[:300],
        "vtype": "atomic_rubric",
        "method": "atomic_rubric_pass" if passed else "atomic_rubric_fail",
        "criteria_results": details,
    }


# ---------------------------------------------------------------------------
# Type Inference & Main Verifier Dispatch
# ---------------------------------------------------------------------------
def split_set_items(s: str) -> list[str]:
    t = strip_latex_wrappers(s).strip()
    if (t.startswith("[") and t.endswith("]")) or (t.startswith("{") and t.endswith("}")):
        t = t[1:-1]
    parts = re.split(r"\s*(?:,|;|\band\b|、)\s*", t)
    return [norm_text(p.strip("'\" ")) for p in parts if p.strip("'\" ")]


def infer_vtype(item: dict[str, Any], *, enable_symbolic_cas: bool = True) -> str:
    explicit = str(item.get("vtype") or item.get("verify_type") or "").strip()
    if explicit:
        return explicit

    if extract_rubric_criteria(item):
        return "atomic_rubric"

    gold = str(item.get("gold") if item.get("gold") is not None else item.get("answer", "")).strip()
    g = strip_latex_wrappers(gold)
    if not g or g.lower() in {"none", "n/a", "na", "null", "nan", "unknown"}:
        return "abstain_gold"
    if item.get("question_type") == "mcq" or (re.fullmatch(r"[A-J]", g) and len(options_from(item)) >= 2):
        return "mcq"
    if re.search(r"[\u4e00-\u9fff]", g) and len(g) > 12:
        return "free_text"
    if len(g) > 120:
        return "free_text"
    if re.match(r"^(?:less|more|greater|fewer|at least|at most|between)\b", g, re.I):
        return "free_text"

    toks = g.split()
    if len(toks) >= 2 and all(NOTE_TOK_RE.match(x) for x in toks):
        return "sequence"
    if re.fullmatch(r"\(\s*[-+]?\d*\.?\d+(?:e[-+]?\d+)?\s*(?:,\s*[-+]?\d*\.?\d+(?:e[-+]?\d+)?\s*)+\)", g, re.I):
        return "tuple"
    if re.fullmatch(r"[-+]?\d+|[-+]?\d{1,3}(?:,\d{3})+", g):
        return "integer"

    v, _ = parse_number(g)
    if v is not None:
        is_plain = (
            re.fullmatch(r"[\s\-+.\deE%$,a-zA-Zµμ/°^{}\\]*", g) is not None
            and not re.search(r"\\(?:frac|dfrac|tfrac|sqrt|pi|sin|cos|tan|ln|log|exp)", g)
        )
        return "numeric" if is_plain else "numeric_expr"

    if (g.startswith("[") and g.endswith("]")) or (
        "," in g and len(split_set_items(g)) >= 2 and all(len(x.split()) <= 4 for x in split_set_items(g))
    ):
        return "set"

    if re.search(r"\\[a-zA-Z]+|[=^_*/]", g) or re.search(r"\b[a-zA-Z]\b\s*[+\-*/^]", g):
        if enable_symbolic_cas:
            # Verify gold itself parses into an AST expression with >=1 free variable
            try:
                g_clean = g.split("=", 1)[1].strip() if g.count("=") == 1 else g
                g_tree = ast.parse(latex_to_py_expr(g_clean), mode="eval")
                if _extract_free_vars(g_tree):
                    return "symbolic_cas"
            except Exception:
                pass
        return "symbolic"

    if len(toks) <= 6:
        return "short_str"
    return "free_text"


RL_RULE_TYPES = frozenset({
    "mcq", "integer", "numeric", "numeric_expr", "symbolic_cas",
    "tuple", "set", "sequence", "short_str",
})
ALL_VERIFIABLE_TYPES = RL_RULE_TYPES | {"atomic_rubric"}


def rl_eligible(item: dict[str, Any], *, allow_rubric: bool = True, enable_symbolic_cas: bool = True) -> bool:
    vt = infer_vtype(item, enable_symbolic_cas=enable_symbolic_cas)
    return vt in (ALL_VERIFIABLE_TYPES if allow_rubric else RL_RULE_TYPES)


def _mcq_letter(item: dict[str, Any], pred: str) -> str:
    valid = options_from(item) or list("ABCDEFGHIJ")
    p = strip_latex_wrappers(pred).strip()
    m = re.fullmatch(r"\(?\s*(?:option|choice)?\s*\(?([A-J])\)?\s*[\).:：]?\s*(.*)", p, flags=re.I)
    if m and m.group(1).upper() in valid and len(m.group(2)) < 120:
        rest = m.group(2)
        others = set(re.findall(r"\b([A-J])\b", rest)) & set(valid)
        if not others or re.fullmatch(r"[^A-J]*", rest):
            return m.group(1).upper()
    letters = set(re.findall(r"\b([A-J])\b", p.upper())) & set(valid)
    if len(letters) == 1 and len(p) <= 6:
        return next(iter(letters))
    for letter, txt in option_texts(item).items():
        if norm_text(txt) and norm_text(txt) == norm_text(p):
            return letter
    return ""


def verify(
    item: dict[str, Any],
    response: str,
    *,
    finish_reason: str | None = None,
    pred: str | None = None,
    llm_judge_fn: Callable[[str, str, dict[str, Any]], float | bool] | None = None,
    enable_symbolic_cas: bool = True,
) -> dict[str, Any]:
    """Grade `response` (or pre-extracted `pred`) against `item` deterministically."""
    vtype = infer_vtype(item, enable_symbolic_cas=enable_symbolic_cas)
    if vtype == "atomic_rubric":
        return verify_atomic_rubric(item, response, llm_judge_fn=llm_judge_fn)

    if pred is None:
        pred = extract_final(response)

    gold = str(item.get("gold") if item.get("gold") is not None else item.get("answer", "")).strip()
    out: dict[str, Any] = {
        "reward": 0.0,
        "pred": (pred or "")[:300],
        "vtype": vtype,
        "method": "",
    }
    if not pred:
        _, unclosed = strip_thinking_prefix(response)
        if finish_reason == "length" or unclosed:
            out["method"] = "truncated"
        else:
            out["method"] = "no_final_answer"
        return out

    if vtype not in RL_RULE_TYPES:
        out["method"] = "not_rule_verifiable"
        return out

    ok = False
    method = vtype
    prompt_txt = str(item.get("prompt") or item.get("question") or "")

    if vtype == "mcq":
        ok = _mcq_letter(item, pred) == strip_latex_wrappers(gold).upper()[:1]
    elif vtype == "integer":
        exact = True
        if (item.get("is_chart") or item.get("pool") in DEFAULT_CHART_POOLS) and not COUNT_Q_RE.search(prompt_txt):
            exact = False
        ok = numbers_match(item, pred, gold, exact_int=exact)
    elif vtype in ("numeric", "numeric_expr"):
        ok = numbers_match(item, pred, gold, exact_int=False)
    elif vtype == "symbolic_cas":
        ok, method = symbolic_cas_match(pred, gold)
    elif vtype == "tuple":
        gp = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", strip_latex_wrappers(gold).lower())
        pp = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", strip_latex_wrappers(pred).lower())
        ok = len(gp) >= 2 and len(gp) == len(pp) and all(
            numbers_match(item, a, b, exact_int=False) for a, b in zip(pp, gp)
        )
    elif vtype == "set":
        g_items = split_set_items(gold)
        p_items = split_set_items(pred)
        ok = len(g_items) >= 2 and set(p_items) == set(g_items)
    elif vtype == "sequence":
        norm_seq = lambda s: [
            t.replace("♯", "#").replace("♭", "b")
            for t in strip_latex_wrappers(s).replace(",", " ").split()
        ]
        ok = norm_seq(pred) == norm_seq(gold)
    elif vtype == "short_str":
        np_, ng = norm_text(pred), norm_text(gold)
        if not ng:
            ok = False
        elif np_ == ng or (len(ng) >= 4 and np_.rstrip("s") == ng.rstrip("s")):
            ok, method = True, "short_str_exact"
        else:
            pw, gw = np_.split(), ng.split()
            neg_added = (set(pw) & NEG_WORDS) - set(gw)
            if (
                re.search(rf"(?<!\w){re.escape(ng)}(?!\w)", np_)
                and len(pw) <= len(gw) + 2
                and not neg_added
            ):
                ok, method = True, "short_str_contain"

    out["reward"] = 1.0 if ok else 0.0
    out["method"] = method
    return out


# ---------------------------------------------------------------------------
# Self-Test & Sibling-Gold Swap Negative Control
# ---------------------------------------------------------------------------
def run_selftest() -> dict[str, Any]:
    def it(
        gold: str = "",
        qt: str = "short_answer",
        pool: str = "general",
        prompt: str = "",
        options: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        rubric: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "gold": gold,
            "question_type": qt,
            "pool": pool,
            "prompt": prompt,
            "options": options or [],
            "metadata": metadata or {},
        }
        if rubric is not None:
            rec["rubric"] = rubric
        return rec

    sample_rubric = [
        {"title": "Conservation law", "weight": 2.0, "essential": True, "strict_essential": True, "required_keywords": ["conservation of angular momentum"]},
        {"title": "Direction", "weight": 1.0, "any_keywords": ["counterclockwise", "anticlockwise"]},
        {"title": "Misconception guard", "weight": 1.0, "required_keywords": ["moment of inertia"], "forbidden_keywords": ["perpetual motion"]},
    ]

    cases: list[tuple[dict[str, Any], str, int]] = [
        # MCQ
        (it("B", "mcq", options=list("ABCD")), "... Final Answer: \\boxed{B}", 1),
        (it("B", "mcq", options=list("ABCD")), "\\boxed{(B) kinetic energy}", 1),
        (it("B", "mcq", options=list("ABCD")), "\\boxed{A, B}", 0),
        (it("C", prompt="Which cell?\nA. red cell\nB. platelet\nC. white cell"), "\\boxed{White cell}", 1),
        # Integer & counts
        (it("21"), "\\boxed{21}", 1),
        (it("21"), "\\boxed{22}", 0),
        (it("21", pool="matsci_2026", prompt="How many peaks appear in the spectrum?"), "\\boxed{22}", 0),
        (it("12,500"), "\\boxed{12500}", 1),
        # Numeric: 2% default, 3% axis-range, 5% chart tolerance
        (it("100.0"), "\\boxed{101.8}", 1),
        (it("100.0"), "\\boxed{103.5}", 0),
        (it("10.0", metadata={"axis_y_min": 0.0, "axis_y_max": 100.0}), "\\boxed{12.8}", 1),
        (it("10.0", metadata={"axis_y_min": 0.0, "axis_y_max": 100.0}), "\\boxed{13.5}", 0),
        (it("2.199 mV", pool="matsci_2026"), "\\boxed{2.28}", 1),
        (it("2.199 mV", pool="matsci_2026"), "\\boxed{2.50}", 0),
        (it("39.22 percent", pool="matsci_2026"), "\\boxed{0.392}", 1),
        (it("$2.34\\times10^{7}$"), "\\boxed{2.33 \\times 10^7}", 1),
        (it("$1.5 \\cdot 10^{-8}$"), "\\boxed{1.5e-8}", 1),
        # Numeric expressions
        (it("\\frac{4\\sqrt{3}}{3}"), "\\boxed{2.3094}", 1),
        (it("\\frac{25\\pi - 75}{24}"), "\\boxed{\\frac{25\\pi-75}{24}}", 1),
        (it("35^\\circ"), "\\boxed{35°}", 1),
        (it("$6,193", pool="multichart_2026"), "\\boxed{\\$6193}", 1),
        # Symbolic CAS
        (it("\\frac{a}{2}\\sqrt{9 + \\tan^2\\alpha}"), "\\boxed{\\frac{1}{2} a \\sqrt{\\tan^2(\\alpha) + 9}}", 1),
        (it("\\frac{a}{2}\\sqrt{9 + \\tan^2\\alpha}"), "\\boxed{a \\sqrt{9 + \\tan^2\\alpha}}", 0),
        (it("2 x (x + 3)"), "\\boxed{2x^2 + 6x}", 1),
        (it("\\frac{m v^2}{2 R}"), "\\boxed{0.5 m v^2 / R}", 1),
        (it("\\frac{m v^2}{2 R}"), "\\boxed{\\frac{m v}{2 R}}", 0),
        # Tuple, Set, Sequence
        (it("(0.111,-0.444)"), "\\boxed{(0.11, -0.44)}", 1),
        (it("(0.111,-0.444)"), "\\boxed{(-0.44, 0.11)}", 0),
        (it("['Carboxylic acid', 'Carbonyl']"), "\\boxed{Carbonyl, carboxylic acid}", 1),
        (it("['Carboxylic acid', 'Carbonyl']"), "\\boxed{Carbonyl}", 0),
        (it("7,5"), "\\boxed{5, 7}", 1),
        (it("1,2,4"), "\\boxed{75}", 0),
        (it("D#5 G#5 D#5 B4"), "\\boxed{D#5 G#5 D#5 B4}", 1),
        (it("D#5 G#5 D#5 B4"), "\\boxed{D#5 G#5 B4 D#5}", 0),
        (it("D3 D3 G3"), "\\boxed{D3, D3, A2}", 0),
        # Short string & negation guard
        (it("Pneumonia"), "\\boxed{pneumonia}", 1),
        (it("Pneumonia"), "\\boxed{no pneumonia}", 0),
        (it("Small Bowel"), "\\boxed{the small bowel}", 1),
        # Delimiters & thinking-block hygiene
        (it("21"), "<think>Wait maybe \\boxed{3}? Let me recalculate.</think>\nFinal Answer: \\boxed{21}", 1),
        (it("21"), "<think>Unfinished thought \\boxed{21}", 0),
        (it("42"), "<think>Done.</think> The result is ||42||", 1),
        (it("42"), "<think>Done.</think> The result is <<42>>", 1),
        # Non-RL-eligible abstain
        (it("None", pool="multichart_2026"), "\\boxed{None}", 0),
        # Structured weighted atomic rubric
        (
            it(rubric=sample_rubric),
            "<think>Analyze torque.</think>By conservation of angular momentum, as moment of inertia shrinks, rotation stays counterclockwise.",
            1,
        ),
        (
            it(rubric=sample_rubric),
            "<think>Analyze.</think>It rotates counterclockwise due to moment of inertia and perpetual motion.",
            0,
        ),
        (
            it(rubric=sample_rubric),
            "<think>Analyze.</think> There is no conservation of angular momentum here; moment of inertia increases counterclockwise.",
            0,
        ),
    ]

    failures: list[dict[str, Any]] = []
    for idx, (item, resp, want) in enumerate(cases):
        res = verify(item, resp)
        if int(res["reward"]) != want:
            failures.append({"case_idx": idx, "gold": item.get("gold"), "resp": resp, "want": want, "got": res})

    vtypes = Counter(infer_vtype(c[0]) for c in cases)
    summary = {
        "total": len(cases),
        "passed": len(cases) - len(failures),
        "failed": len(failures),
        "has_sympy": HAS_SYMPY,
        "vtype_counts": dict(vtypes),
        "failures": failures,
    }
    return summary


def _builtin_neg_control_corpus() -> list[dict[str, Any]]:
    """Built-in multi-domain corpus for standalone `--neg-control` calibration."""
    items: list[dict[str, Any]] = []
    for letter in ("A", "B", "C", "D", "E", "A", "B", "C", "D", "E"):
        items.append({"pool": "synth_mcq", "question_type": "mcq", "options": list("ABCDE"), "gold": letter})
    for k in (3, 7, 12, 19, 28, 45, 64, 108, 256, 512):
        items.append({"pool": "synth_int", "prompt": "How many states exist?", "gold": str(k)})
    for val in ("0.125", "1.414", "2.718", "6.022e23", "9.81 m/s^2", "13.6 eV", "37.5%", "104.5", "273.15", "1680.0"):
        items.append({"pool": "synth_num", "gold": val})
    for expr in (
        "\\frac{\\sqrt{3}}{2}", "\\frac{4\\pi}{3}", "\\sqrt{2}", "\\frac{5\\pi}{12}",
        "2\\sqrt{5}", "\\frac{1}{\\sqrt{2\\pi}}",
    ):
        items.append({"pool": "synth_expr", "gold": expr})
    for sym in (
        "\\frac{m v^2}{2 R}", "2 x^2 + 3 x + 1", "\\frac{a}{2}\\sqrt{9 + \\tan^2\\alpha}",
        "k_B T \\ln(2)", "\\frac{\\hbar \\omega}{2}", "n R T / V",
    ):
        items.append({"pool": "synth_cas", "gold": sym})
    for tup in ("(1.0, -2.0)", "(0.5, 0.25)", "(-3.0, 4.0)", "(2.5, -1.5, 0.0)", "(10.0, 20.0)"):
        items.append({"pool": "synth_tuple", "gold": tup})
    for st in (
        "['Alcohol', 'Amide']", "['Ketone', 'Ester']", "['Benzene', 'Phenol']",
        "['ATP', 'NADPH']", "['Mitosis', 'Meiosis']",
    ):
        items.append({"pool": "synth_set", "gold": st})
    for seq in ("C4 E4 G4 B4", "D#5 G#5 D#5 B4", "A3 C4 E4 A4", "F4 A4 C5 F5", "G3 B3 D4 F4"):
        items.append({"pool": "synth_seq", "gold": seq})
    for s in (
        "Pneumonia", "Mitochondria", "endorphins", "Krebs cycle", "Doppler effect",
        "acetylcholine", "hippocampus", "Meissner effect", "Cherenkov radiation", "osmosis",
    ):
        items.append({"pool": "synth_str", "gold": s})
    return items


def _distinct_gold_for_swap(vt: str, g1: str, g2: str, item_template: dict[str, Any]) -> bool:
    """Return True if `g2` is genuinely distinct from `g1` (not mathematically equivalent)."""
    if norm_text(g1) == norm_text(g2):
        return False
    # If g2 itself matches g1 under true verification, they are synonyms/equivalents, not distinct golds!
    probe_item = dict(item_template, gold=g1)
    if verify(probe_item, f"\\boxed{{{g2}}}")["reward"] > 0:
        return False
    return True


def run_negative_control(
    records: list[dict[str, Any]],
    *,
    seed: int = 20261210,
    trials_per_item: int = 3,
) -> dict[str, Any]:
    """Sibling-gold swap audit: measures positive self-check and swapped-gold false-accept rate."""
    rng = random.Random(seed)
    by_vtype: dict[str, list[dict[str, Any]]] = defaultdict(list)

    pos_checked = 0
    pos_passed = 0
    pos_failures: list[dict[str, Any]] = []

    for rec in records:
        item = rec.get("item") if isinstance(rec.get("item"), dict) else rec
        vt = infer_vtype(item)
        if vt not in RL_RULE_TYPES:
            continue
        by_vtype[vt].append(item)
        gold = str(item.get("gold") if item.get("gold") is not None else item.get("answer", "")).strip()
        pos_checked += 1
        r = verify(item, f"\\boxed{{{gold}}}")
        if r["reward"] > 0:
            pos_passed += 1
        elif len(pos_failures) < 10:
            pos_failures.append({"vtype": vt, "gold": gold, "result": r})

    neg_by_vtype: dict[str, dict[str, Any]] = {}
    total_neg = 0
    total_fa = 0
    fa_examples: list[dict[str, Any]] = []

    for vt, items in sorted(by_vtype.items()):
        golds = [str(it.get("gold") if it.get("gold") is not None else it.get("answer", "")).strip() for it in items]
        vt_n = 0
        vt_fa = 0
        for idx, it in enumerate(items):
            orig_gold = golds[idx]
            pred_resp = str(it.get("pred_response") or f"\\boxed{{{orig_gold}}}")
            if vt == "mcq":
                valid_opts = options_from(it) or list("ABCD")
                alts = [opt for opt in valid_opts if opt != strip_latex_wrappers(orig_gold).upper()[:1]]
            else:
                # Sibling golds with distinct surface strings; notice for numeric within 2% tolerance,
                # two genuinely close numbers in the same pool could collide unless separated, which is
                # precisely what negative-control measures! We only exclude exact normalized duplicates.
                alts = [g for j, g in enumerate(golds) if j != idx and norm_text(g) != norm_text(orig_gold)]
            if not alts:
                continue
            sampled_alts = rng.sample(alts, k=min(trials_per_item, len(alts)))
            for alt_gold in sampled_alts:
                fake_item = dict(it, gold=alt_gold)
                res = verify(fake_item, pred_resp)
                vt_n += 1
                total_neg += 1
                if res["reward"] > 0:
                    vt_fa += 1
                    total_fa += 1
                    if len(fa_examples) < 15:
                        fa_examples.append({
                            "vtype": vt,
                            "orig_gold": orig_gold,
                            "swapped_gold": alt_gold,
                            "pred": res["pred"],
                            "method": res["method"],
                        })
        neg_by_vtype[vt] = {
            "trials": vt_n,
            "false_accepts": vt_fa,
            "false_accept_rate": round(vt_fa / max(1, vt_n), 6),
        }

    overall_fa_rate = round(total_fa / max(1, total_neg), 6)
    return {
        "positive_self_check": {
            "checked": pos_checked,
            "passed": pos_passed,
            "pass_rate": round(pos_passed / max(1, pos_checked), 6),
            "failures": pos_failures,
        },
        "negative_control": {
            "total_trials": total_neg,
            "total_false_accepts": total_fa,
            "false_accept_rate": overall_fa_rate,
            "by_vtype": neg_by_vtype,
            "false_accept_examples": fa_examples,
        },
    }


def _extract_response_from_row(row: dict[str, Any]) -> str:
    for k in ("response", "completion", "prediction", "output", "content"):
        if isinstance(row.get(k), str) and row[k].strip():
            return row[k]
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs:
        last = msgs[-1]
        if isinstance(last, dict) and isinstance(last.get("content"), str):
            rc = last.get("reasoning_content")
            if isinstance(rc, str) and rc.strip() and "<think>" not in last["content"]:
                return f"<think>\n{rc}\n</think>\n\n{last['content']}"
            return last["content"]
    return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Multi-domain deterministic typed verifier + negative-control auditor.")
    ap.add_argument("--selftest", action="store_true", help="Run built-in unit tests across all vtypes")
    ap.add_argument("--neg-control", action="store_true", help="Run sibling-gold swap false-accept audit")
    ap.add_argument("--grade", action="store_true", help="Grade an input JSONL of predictions/rollouts")
    ap.add_argument("--input", type=Path, default=None, help="Input JSONL for --neg-control or --grade")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON/JSONL path")
    ap.add_argument("--max-false-accept", type=float, default=0.01, help="Max allowed false-accept rate (default: 0.01)")
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)

    if not (args.selftest or args.neg_control or args.grade):
        ap.error("Specify at least one action: --selftest, --neg-control, or --grade")

    exit_code = 0

    if args.selftest:
        st = run_selftest()
        print(json.dumps({"selftest": st}, indent=2, ensure_ascii=False))
        if st["failed"] > 0:
            exit_code = 1

    if args.neg_control:
        if args.input:
            recs = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
        else:
            recs = _builtin_neg_control_corpus()
        nc = run_negative_control(recs, seed=args.seed)
        print(json.dumps(nc, indent=2, ensure_ascii=False))
        if args.out and not args.grade:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(nc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if nc["negative_control"]["false_accept_rate"] >= args.max_false_accept:
            exit_code = 1
        if nc["positive_self_check"]["passed"] < nc["positive_self_check"]["checked"]:
            exit_code = 1

    if args.grade:
        if not args.input:
            ap.error("--grade requires --input <rollouts.jsonl>")
        rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
        graded: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            resp = _extract_response_from_row(row)
            pred_override = row.get("pred") if isinstance(row.get("pred"), str) else None
            res = verify(
                row,
                resp,
                finish_reason=row.get("finish_reason"),
                pred=pred_override,
            )
            graded.append({
                "row_idx": idx,
                "uuid": row.get("uuid") or row.get("id") or f"row_{idx}",
                **res,
            })
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as f:
                for g in graded:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
        n_pass = sum(1 for g in graded if g["reward"] > 0)
        summary = {
            "evaluated": len(graded),
            "passed": n_pass,
            "pass_rate_pct": round(100.0 * n_pass / max(1, len(graded)), 2),
            "by_vtype": dict(Counter(g["vtype"] for g in graded)),
            "by_method": dict(Counter(g["method"] for g in graded)),
        }
        print(json.dumps({"grade_summary": summary}, indent=2, ensure_ascii=False))

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
