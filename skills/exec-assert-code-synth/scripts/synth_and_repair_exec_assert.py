#!/usr/bin/env python3
"""Track B Four-Source Scale Engine: Synthesize 1K-10K+ Executable-Assert Scientific Coding Problems,
run isolated sandbox + [MULTI_ASSERT_DIAG] collect-all-asserts diagnostics + AST Stub/Numeric-Perturb gating,
2-round no-think Traceback self-repair, and 13-gram decontamination + topic-cap / normalized-AST dedup.

Modes:
  --mode generate : XML 4-tag no-think generation (Evol / External-STEM / Repo-Introspected / Stock-Assert-Upgrade).
  --mode sandbox  : Verify reference_code + >=min_asserts + Stub mutation FAIL (+ optional numeric perturbation FAIL)
                    with [MULTI_ASSERT_DIAG] reporting all failing top-level assertions in one pass.
  --mode repair   : Fast no-think Traceback self-repair (T=0.35) feeding multi-assert diagnostics back.
  --mode decontam : 13-gram decontamination (exempting pure LaTeX/matrix FPs) + SHA-256 + AST Jaccard + topic cap.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import ipaddress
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
import urllib.error
import urllib.parse
import urllib.request

EVOL_SYSTEM = """You are a world-class scientific-computing benchmark author (SciCode standard).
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

REPO_SYSTEM = """You are a world-class scientific-computing benchmark author (SciCode standard).
Given a target scientific Python library sub-topic installed in Python 3.12 (`numpy`, `scipy`, `sympy`, `networkx`, `pandas`, `sklearn`, `skimage`, `Bio`, `rdkit`, `astropy`, `netCDF4`, `h5py`, `matplotlib`, `statsmodels`, `cv2`, `PIL`, `mpmath`), author a BRAND-NEW, challenging, 100% self-contained scientific programming problem (2-3 interdependent functions, 40-120 lines reference code).

CRITICAL QUALITY RULES:
1. Zero external pre-existing files, zero stdin, zero `plt.show()`, never use deprecated `np.trapz` (use `np.trapezoid`) or `scipy.misc`, and NEVER import `torch` or `numba` unless explicitly verified in target sandbox.
2. `test_suite` assumes `reference_solution` is already defined in namespace (NEVER redefine solution functions).
3. NEVER guess raw magic floating-point constants in your head inside `test_suite`! Write >=6 rigorous `assert` statements checking exact analytical limits, invariants & symmetries, small-N cross-checks, shapes/dtypes, and edge cases. Must run in < 4 seconds.

Return ONLY these 4 XML-delimited sections:
<meta>{"title": "Concise title", "domain": "physics_md | math_numerical | chem_materials | bio_med | cs_ml_graph | geo_astro", "target_lib": "scipy | rdkit | Bio | astropy | sympy | networkx | skimage | sklearn | pandas | netCDF4 | h5py | statsmodels | cv2 | mpmath", "required_functions": ["func1", "func2"]}</meta>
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

STOCK_UPGRADE_SYSTEM = """You are a senior scientific-computing benchmark curator upgrading an existing clean scientific coding problem with a deterministic executable `test_suite`.
Preserve the scientific intent and clean self-contained problem specification (standardizing explicit function signatures and return types if needed), provide a clean runnable Python 3.12 `reference_code`, and author >=6 deterministic `assert` tests checking analytical limits, conservation/symmetry invariants, shapes/dtypes, and small-N exact checks (NEVER hardcode guessed decimals; must run in < 4s).
Return ONLY the 4 XML sections (`<meta>`, `<problem>`, `<reference_code>`, `<test_suite>`), with NO nested XML tags inside `<problem>`."""

REPAIR_SYSTEM = """You are a senior scientific-computing engineer fixing a benchmark problem whose `reference_solution + test_suite` failed in Python 3.12.
Diagnose ALL reported failures (including `[MULTI_ASSERT_DIAG]` multi-assertion diagnostics) and fix `reference_solution` (and align `problem_description` / `test_suite` if needed) so all 3 are 100% mathematically sound, pass cleanly in < 4s, and preserve >=6 rigorous `assert` statements that FAIL on stub/perturbed wrong code.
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

REPO_TOPICS_EXTENDED = REPO_TOPICS_30 + [
    ("mpmath", "mpmath: arbitrary-precision hypergeometric / zeta / polylog / Bessel evaluation and ill-conditioned Hankel/Hilbert quadrature"),
    ("statsmodels", "statsmodels: ARIMA/SARIMAX state-space forecasting, GLS/WLS heteroskedastic regression, and Newey-West HAC covariance"),
    ("cv2", "cv2: subpixel corner/homography registration, optical flow / phaseCorrelate shift recovery, and morphological granulometry"),
    ("h5py", "h5py: in-memory HDF5 (`driver='core', backing_store=False`) chunked scientific dataset hierarchy, attributes, and hyperslab slicing"),
    ("netCDF4", "netCDF4: in-memory (`diskless=True`) CF-convention climate grid construction, area-weighted zonal means, and vertical pressure interpolation"),
    ("matplotlib", "matplotlib.path & tri: `Triangulation` / `LinearTriInterpolator` unstructured finite-element field interpolation and contour flux integrals"),
    ("PIL", "PIL.Image & ImageFilter: 16-bit scientific grayscale radiometric calibration, affine resampling conservation, and PSF convolution"),
]

BAD_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:nan|inf|-inf)(?![A-Za-z0-9_])", re.I)
XML_LEAK_RE = re.compile(r"</?(?:meta|problem|reference_code|test_suite)>", re.I)
WORD_RE = re.compile(r"[a-z0-9_]+")
LATEX_MATH_TOKENS = {
    "frac", "left", "right", "partial", "mathbf", "mathrm", "mathcal", "delta", "sigma", "epsilon",
    "theta", "alpha", "beta", "gamma", "lambda", "omega", "nabla", "sqrt", "sum", "int", "prod",
    "cdot", "times", "approx", "equiv", "leq", "geq", "infty", "text", "vec", "hat", "bar", "lj",
}


def load_env_key(env_file: Path | None, key_var: str, fallback: str = "") -> str:
    if os.environ.get(key_var):
        return os.environ[key_var].strip()
    if env_file is not None and env_file.exists():
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if s.startswith(f"{key_var}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    if fallback:
        return fallback
    raise RuntimeError(f"Missing API key {key_var} (set env {key_var} or pass --env-file)")


def is_direct_intranet_host(hostname: str | None) -> bool:
    h = (hostname or "").strip().lower()
    if not h or h in {"localhost", "ip6-localhost"} or h.endswith(".local") or h.endswith(".internal"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


def build_http_opener(url: str) -> urllib.request.OpenerDirector:
    """Use direct connection for loopback/intranet hosts and inherited env proxy for external WAN endpoints."""
    host = urllib.parse.urlparse(url).hostname
    if is_direct_intranet_host(host):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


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
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": 8192,
        "temperature": temperature,
        "top_p": 0.95,
        "thinking": {"type": "disabled"},
        "stream": True,
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    opener = build_http_opener(endpoint)
    t0 = time.monotonic()
    ct_parts: list[str] = []
    try:
        with opener.open(req, timeout=180) as resp:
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
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:200]
        raise RuntimeError(f"HTTP {e.code}: {body}") from None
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


def make_numeric_perturbed_code(ref_code: str) -> str:
    """Wrap top-level function returns in a deterministic `* 1.15 + 0.05` numeric drift to catch overly loose tolerances."""
    helper = (
        "def __perturb_val(_v):\n"
        "    if isinstance(_v, bool) or _v is None:\n"
        "        return _v\n"
        "    if isinstance(_v, (int, float, complex)):\n"
        "        return _v * 1.15 + 0.05\n"
        "    if isinstance(_v, tuple):\n"
        "        return tuple(__perturb_val(x) for x in _v)\n"
        "    if isinstance(_v, list):\n"
        "        return [__perturb_val(x) for x in _v]\n"
        "    if isinstance(_v, dict):\n"
        "        return {k: __perturb_val(val) for k, val in _v.items()}\n"
        "    if hasattr(_v, 'dtype') and hasattr(_v, 'shape'):\n"
        "        try:\n"
        "            return _v * 1.15 + 0.05\n"
        "        except Exception:\n"
        "            return _v\n"
        "    return _v\n\n"
    )
    try:
        tree = ast.parse(ref_code)
    except SyntaxError:
        return ""

    class _ReturnPerturber(ast.NodeTransformer):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
            # Transform returns inside this function, without double-wrapping nested helper functions
            new_body = [self._transform_stmt(s) for s in node.body]
            node.body = new_body
            return node

        def _transform_stmt(self, stmt: ast.stmt) -> ast.stmt:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return stmt
            if isinstance(stmt, ast.Return) and stmt.value is not None:
                stmt.value = ast.Call(
                    func=ast.Name(id="__perturb_val", ctx=ast.Load()),
                    args=[stmt.value],
                    keywords=[],
                )
                return stmt
            for field, value in ast.iter_fields(stmt):
                if isinstance(value, list):
                    setattr(
                        stmt,
                        field,
                        [self._transform_stmt(x) if isinstance(x, ast.stmt) else x for x in value],
                    )
            return stmt

    changed_tree = _ReturnPerturber().visit(tree)
    ast.fix_missing_locations(changed_tree)
    return helper + ast.unparse(changed_tree)


def rewrite_suite_collect_all_asserts(test_code: str) -> str:
    """Rewrite top-level `assert` statements so a single sandbox run collects ALL failing assertions (`[MULTI_ASSERT_DIAG]`)."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return test_code
    top_asserts = sum(1 for n in tree.body if isinstance(n, ast.Assert))
    if top_asserts <= 1:
        return test_code

    new_body: list[ast.stmt] = [
        ast.parse("import sys as __multi_sys\n__multi_failures = []\n__multi_total = 0").body[0],
        ast.parse("__multi_failures = []").body[0],
        ast.parse(f"__multi_total = {top_asserts}").body[0],
    ]
    for node in tree.body:
        if isinstance(node, ast.Assert):
            lineno = getattr(node, "lineno", 0)
            src_snip = ast.unparse(node)[:220]
            prefix_str = f"line {lineno}: {src_snip} -> "
            append_stmt = ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(
                        value=ast.Name(id="__multi_failures", ctx=ast.Load()),
                        attr="append",
                        ctx=ast.Load(),
                    ),
                    args=[
                        ast.JoinedStr(
                            values=[
                                ast.Constant(value=prefix_str),
                                ast.FormattedValue(
                                    value=ast.parse("type(_multi_exc).__name__", mode="eval").body,
                                    conversion=-1,
                                ),
                                ast.Constant(value=": "),
                                ast.FormattedValue(
                                    value=ast.Name(id="_multi_exc", ctx=ast.Load()),
                                    conversion=-1,
                                ),
                            ]
                        )
                    ],
                    keywords=[],
                )
            )
            try_wrapper = ast.Try(
                body=[node],
                handlers=[
                    ast.ExceptHandler(
                        type=ast.Name(id="Exception", ctx=ast.Load()),
                        name="_multi_exc",
                        body=[append_stmt],
                    )
                ],
                orelse=[],
                finalbody=[],
            )
            ast.copy_location(try_wrapper, node)
            new_body.append(try_wrapper)
        else:
            new_body.append(node)

    epilogue = ast.parse(
        "if __multi_failures:\n"
        "    __msg = f'[MULTI_ASSERT_DIAG] {len(__multi_failures)}/{__multi_total} top-level assertions failed:\\n' + '\\n'.join(__multi_failures)\n"
        "    print(__msg, file=__multi_sys.stderr)\n"
        "    raise AssertionError(__msg)\n"
    ).body
    new_body.extend(epilogue)
    tree.body = new_body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def count_asserts(test_code: str) -> int:
    try:
        return sum(1 for n in ast.walk(ast.parse(test_code)) if isinstance(n, ast.Assert))
    except SyntaxError:
        return 0


def normalized_ast_shingles(code: str, k: int = 4) -> set[tuple[str, ...]]:
    """Variable-name-normalized AST node-type k-shingles for anti-homogeneity structural dedup."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    seq: list[str] = []
    for node in ast.walk(tree):
        tag = type(node).__name__
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            tag = f"CallAttr:{node.func.attr}"
        elif isinstance(node, ast.BinOp):
            tag = f"BinOp:{type(node.op).__name__}"
        seq.append(tag)
    if len(seq) < k:
        return {tuple(seq)} if seq else set()
    return {tuple(seq[i : i + k]) for i in range(len(seq) - k + 1)}


def compute_normalized_ast_jaccard(code_a: str, code_b: str, k: int = 4) -> float:
    sa, sb = normalized_ast_shingles(code_a, k=k), normalized_ast_shingles(code_b, k=k)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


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
    source_tag = getattr(args, "mode_source", "evol_seed") or "evol_seed"
    for idx in range(args.n_evol):
        g_idx = args.seed_offset + idx
        sd = seeds[g_idx % len(seeds)]
        strat = strats[build_strategy_index(g_idx, len(seeds), len(strats))]
        pdesc = sd["messages"][1]["content"] if "messages" in sd else (sd.get("problem_description") or sd.get("prompt") or sd.get("question") or "")
        if source_tag == "stock_assert_upgrade":
            sys_prompt = STOCK_UPGRADE_SYSTEM
            user_prompt = (
                f"## Clean Scientific Problem to Upgrade with Deterministic Executable `assert` Suite\n"
                f"{pdesc[:5500]}\n\nOutput ONLY the 4 XML sections."
            )
            sid_prefix = "supg"
        else:
            sys_prompt = EVOL_SYSTEM
            user_prompt = (
                f"## Evolution Strategy: `{strat}` (variation #{g_idx+1})\n\n"
                f"## Inspiration Domain Seed (DO NOT copy wording — author a genuinely new harder problem!)\n"
                f"{pdesc[:4500]}\n\nOutput ONLY the 4 XML sections."
            )
            sid_prefix = "sext" if source_tag == "ext_stem" else "sevol"
        jobs.append({
            "synth_id": f"{sid_prefix}_{g_idx:04d}_{strat[:5]}",
            "track": source_tag,
            "strategy": strat,
            "parent_id": sd.get("uuid") or sd.get("id") or sd.get("problem_id"),
            "system": sys_prompt,
            "user": user_prompt,
        })

    angles = [
        "2-3 step chained analytical + numerical pipeline with conservation checks",
        "inverse parameter estimation / constrained optimization with sensitivity check",
        "edge-case-rich high-precision scientific computation with symmetry & invariance assertions",
        "vectorized multi-dimensional simulation with small-N exact verification + large-N timing check",
        "ill-conditioned / stiff numerical regime requiring log-space, QR/SVD, or implicit stabilization",
    ]
    topic_pool = REPO_TOPICS_EXTENDED if getattr(args, "extended_topics", False) else REPO_TOPICS_30
    for idx in range(args.n_repo):
        g_idx = args.seed_offset + idx
        lib, topic = topic_pool[g_idx % len(topic_pool)]
        ang = angles[(g_idx // len(topic_pool)) % len(angles)]
        jobs.append({
            "synth_id": f"srepo_{g_idx:04d}_{lib}",
            "track": "repo_grounded",
            "topic_key": f"{lib}:{g_idx % len(topic_pool):02d}",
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
            rec = {
                "synth_id": j["synth_id"],
                "track": j["track"],
                "topic_key": j.get("topic_key"),
                "strategy": j["strategy"],
                "parent_id": j["parent_id"],
                "ok": parsed is not None,
                "error": err,
                **(parsed or {}),
            }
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


def eval_sandbox_record(
    r: dict[str, Any],
    min_asserts: int = 5,
    timeout: float = 12.0,
    collect_all_asserts: bool = True,
    numeric_perturb_check: bool = False,
) -> dict[str, Any]:
    """Verify reference_solution + >=min_asserts + module isolation + Stub mutation failure (+ optional numeric-perturbation failure)."""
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

    diag_tst = rewrite_suite_collect_all_asserts(tst) if collect_all_asserts else tst
    driver = (
        "__ns = {'__name__': 'candidate_solution'}\n"
        f"exec(compile({ref!r}, 'ref.py', 'exec'), __ns)\n"
        f"exec(compile({diag_tst!r}, 'tst.py', 'exec'), __ns)\n"
    ).encode("utf-8")
    rc, out, err, to = run_isolated(driver, timeout)
    if to:
        return {**r, "verified_usable": False, "fail_reason": "ref_timeout", "stderr": err[-800:]}
    if rc != 0 or BAD_NUM_RE.search(out or ""):
        return {**r, "verified_usable": False, "fail_reason": "ref_test_failed", "stderr": err[-1800:]}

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

    if numeric_perturb_check:
        pert = make_numeric_perturbed_code(ref)
        if pert:
            pert_drv = (
                "__ns = {'__name__': 'candidate_solution'}\n"
                f"exec(compile({pert!r}, 'perturbed.py', 'exec'), __ns)\n"
                f"exec(compile({tst!r}, 'tst.py', 'exec'), __ns)\n"
            ).encode("utf-8")
            p_rc, _, _, p_to = run_isolated(pert_drv, min(6.0, timeout))
            if (not p_to) and p_rc == 0:
                return {**r, "verified_usable": False, "fail_reason": "loose_tolerance_passed_on_numeric_perturbation"}

    return {**r, "verified_usable": True, "assert_count": n_a, "fail_reason": None}


def run_sandbox(args: argparse.Namespace) -> int:
    dedup = {}
    for ln in (args.out_dir / "scale_raw_generated.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            dedup[o["synth_id"]] = o
    items = [dedup[k] for k in sorted(dedup)]
    t0 = time.monotonic()

    collect_all = not getattr(args, "no_multi_assert_diag", False)
    num_perturb = bool(getattr(args, "numeric_perturb_check", False))
    res = []
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        for fut in as_completed([ex.submit(eval_sandbox_record, r, args.min_asserts, args.timeout, collect_all, num_perturb) for r in items]):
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
                f"## Exact Sandbox Diagnostics / Traceback\n```\n{(r.get('stderr') or '(timeout/empty)')[-2200:]}\n```\n\n"
                f"## Original Problem\n{orig.get('problem_description','')[:7000]}\n\n"
                f"## Original Reference\n```python\n{orig.get('reference_solution','')[:7000]}\n```\n\n"
                f"## Original Test Suite\n```python\n{orig.get('test_suite','')[:5000]}\n```\n\n"
                f"Fix ALL reported issues cleanly and return ONLY the 4 XML sections."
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
                    repaired[sid] = {
                        "synth_id": sid,
                        "track": orig["track"],
                        "topic_key": orig.get("topic_key"),
                        "strategy": orig["strategy"],
                        "parent_id": orig.get("parent_id"),
                        "ok": True,
                        **parsed,
                    }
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
    clean, dropped_dec, dropped_dup, dropped_topic_cap, dropped_ast_dup, fp_exempt = [], 0, 0, 0, 0, 0
    seen_h: set[str] = set()
    topic_counts: Counter[str] = Counter()
    kept_shingles: list[set[tuple[str, ...]]] = []
    max_per_topic = getattr(args, "max_per_topic", 0) or 0
    max_ast_jaccard = getattr(args, "max_ast_jaccard", 1.0)

    for r in usable:
        p = r["problem_description"].strip()
        h = hashlib.sha256(p.encode("utf-8")).hexdigest()
        if h in seen_h:
            dropped_dup += 1
            continue
        tkey = r.get("topic_key") or r.get("target_lib") or ""
        if max_per_topic > 0 and tkey and topic_counts[tkey] >= max_per_topic:
            dropped_topic_cap += 1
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
        if max_ast_jaccard < 1.0:
            sh = normalized_ast_shingles(r.get("reference_solution") or "")
            if sh and any((len(sh & prev) / len(sh | prev)) > max_ast_jaccard for prev in kept_shingles):
                dropped_ast_dup += 1
                continue
            if sh:
                kept_shingles.append(sh)
        if form_hit:
            fp_exempt += 1
        seen_h.add(h)
        if tkey:
            topic_counts[tkey] += 1
        clean.append(r)

    with (args.out_dir / "scale_usable_decontam.jsonl").open("w", encoding="utf-8") as f:
        for c in clean:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(
        f"[scale-decontam] index_ngrams={len(idx):,} input={len(usable)} clean={len(clean)} "
        f"dropped_decontam={dropped_dec} dropped_dup={dropped_dup} dropped_topic_cap={dropped_topic_cap} "
        f"dropped_ast_dup={dropped_ast_dup} formula_fp_exempted={fp_exempt}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthesize, sandbox+stub-verify, repair, and decontaminate executable-assert coding tasks.")
    p.add_argument("--mode", required=True, choices=["generate", "sandbox", "repair", "decontam"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seeds-jsonl", type=Path, nargs="*", default=[])
    p.add_argument("--mode-source", type=str, default="evol_seed", choices=["evol_seed", "ext_stem", "stock_assert_upgrade"])
    p.add_argument("--extended-topics", action="store_true", help="Include 17 verified scientific libraries (mpmath, statsmodels, cv2, h5py, netCDF4, etc.).")
    p.add_argument("--decontam-dir", type=Path, default=None)
    p.add_argument("--n-evol", type=int, default=1000)
    p.add_argument("--n-repo", type=int, default=1000)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--rng-seed", type=int, default=20261210)
    p.add_argument("--base-url", type=str, default=os.environ.get("LLM_BASE_URL") or "http://127.0.0.1:8000/v1")
    p.add_argument("--model", type=str, default=os.environ.get("SYNTH_MODEL") or "deepseek-v4.1-flash-1017")
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--key-var", type=str, default="LLM_API_KEY")
    p.add_argument("--min-asserts", type=int, default=5)
    p.add_argument("--no-multi-assert-diag", action="store_true", help="Disable [MULTI_ASSERT_DIAG] collect-all-asserts rewriting.")
    p.add_argument("--numeric-perturb-check", action="store_true", help="Require test_suite to fail under *1.15+0.05 numeric return perturbation.")
    p.add_argument("--max-per-topic", type=int, default=0, help="Optional per-topic diversity cap during decontam (e.g. 35).")
    p.add_argument("--max-ast-jaccard", type=float, default=1.0, help="Optional normalized AST shingle Jaccard ceiling during decontam (e.g. 0.80).")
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
