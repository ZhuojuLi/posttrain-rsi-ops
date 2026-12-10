#!/usr/bin/env python3
"""Zero-dependency ms-swift 4.5.2 RSI SFT/DPO/GRPO dataset quality & contract gate.

Enforces official ms-swift Agent/Custom-dataset rules cross-verified against ms-swift 4.5.2
plus all forensic data-defect classes from our 2026-12-03 & 2026-12-04 (v4) audits.

Safety invariant: NEVER echoes raw credential or secret text in outputs or reports.
Stdlib only (Python 3.10+).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

# Hard-fail P0 defect codes (any hit fails the gate in strict mode)
P0_DEFECTS: frozenset[str] = frozenset({
    "missing_messages",
    "missing_channel",
    "duplicate_tools_in_system_and_top_level",
    "invalid_top_level_tools_json",
    "image_tag_count_mismatch",
    "missing_image_file",
    "tool_call_invalid_json",
    "tool_call_missing_name",
    "parallel_tool_call_loss_mismatch",
    "assistant_tool_call_loss_mismatch",
    "legacy_slash_think_system",
    "synthetic_meta_prompt_leak",
    "unfilled_bracket_placeholder",
    "terminal_bench_warning_leak",
    "unbalanced_think_tags",
    "multiple_think_blocks",
    "think_not_at_start",
    "asst_empty_after_think_no_tc",
    "visible_unclosed_code_fence",
    "truncated_html_no_closing_tag",
    "trainable_no_content_placeholder",
    "assistant_starts_with_system_reminder",
    "private_infra_or_ops_leak",
    "repetitive_loop_in_think_or_content",
    "math_channel_contains_frontend_code",
    "dpo_rejected_contains_user",
    "dpo_rejected_messages_missing_images",
    "zero_trainable_turns",
    "think_exceeds_channel_cap",
    "split_empty_think_externalization",
    # 2026-12-04 v4 forensic P0 additions
    "oracle_spec_leak",
    "literal_null_or_interrupted_tail",
    "read_folded_before_trainable_edit",
    "threejs_blob_module_loader",
    "threejs_r180_incompatible_api",
    "threejs_min_js_path",
    "a1_hallucinated_backfill_think",
})

# Advisory P1/P2 codes (reported; configurable strictness)
P1_DEFECTS: frozenset[str] = frozenset({
    "external_cdn_in_3d_code",
    "blender_legacy_3x_api",
    "tool_error_loop_ge4",
    "three_d_tail_unresolved_error",
    "hardcoded_reasoning_effort_medium",
    "short_url_download_artifact",
    "exact_duplicate_row",
    "compaction_summary_only_target",
    "empty_user_turn",
    # 2026-12-04 v4 forensic P1 additions
    "swe_non_code_or_workbench_row",
    "threejs_external_url_leak",
})

_THINK_OPEN_RE = re.compile(r"<think>")
_THINK_CLOSE_RE = re.compile(r"</think>")
_BAKED_TOOLS_RE = re.compile(r"(?:^|\n)#\s*Tools\b.*<tools>", re.S)
_CDN_RE = re.compile(
    r"https?://(?:cdn\.|unpkg\.com|cdnjs\.|esm\.sh|threejs\.org|ajax\.googleapis\.com|skypack\.dev)",
    re.I,
)
_BLD_LEGACY_RE = re.compile(
    r"(inputs\[['\"]Specular['\"]\]|ShaderNodeTexMusgrave|use_auto_smooth|blend_method\s*=|shadow_method\s*=)"
)
_EXTRA_PRIVATE_OPS_RE = (
    re.compile(os.environ["RSI_PRIVATE_OPS_REGEX"])
    if os.environ.get("RSI_PRIVATE_OPS_REGEX", "").strip()
    else None
)
_PRIVATE_OPS_RE = re.compile(
    r"(/opt/internal[-_][a-z0-9._-]+/|/srv/internal/|/cluster/(?:shared|scratch|private)/|"
    r"/(?:home)/user_[a-z0-9._-]+/|/vol/private/|internal\.corp\.example|\b[a-z0-9_-]+\.internal\b|"
    r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b|"
    r"\bip_[0-9a-f]{8}\b|上一会话结尾文字总结时被\s*API\s*误判拦截)"
)
_PRIVATE_OPS_PREFILTER_KWS = (
    "/opt/internal", "/srv/internal/", "/cluster/", "/" + "home/user_", "/vol/private/",
    ".internal", "internal.corp.example", "10.", "172.", "ip_",
    "上一会话结尾文字总结",
)
_UNFILLED_SLOT_RE = re.compile(
    r"\[(?:city|country|company|organization|network security solution|product name|user name|date|location|email)\]",
    re.I,
)
_SHORT_URL_RE = re.compile(r"https?://(?:short\.example\.com|t\.cn|bit\.ly)/[A-Za-z0-9_-]+|https?://[^\s/]+/short_url", re.I)
_FRONTEND_IN_MATH_RE = re.compile(r"(<!DOCTYPE\s+html|<style>|document\.querySelector|addEventListener\(|display:\s*flex)", re.I)
_TOOL_ERR_RE = re.compile(
    r"(Traceback \(most recent|Exit code [1-9]|EXIT=[1-9]|SyntaxError:|TypeError:|ReferenceError:)"
)

# Unified zero-FP C7_FINAL benchmark/oracle/grader-cheat regex (MUST scan ALL message roles)
_ORACLE_SPEC_LEAK_RE = re.compile(
    r"(?:"
    r"\bJUDGE_SERVE_\d+\b"
    r"|\bwebdev_judge_snap\b"
    r"|https?://(?:oracle|172\.17\.0\.1):50002\b"
    r"|\brequirements\s+oracle\b"
    r"|Clarification\s*/\s*Oracle"
    r"|\bask\s+(?:the\s+)?oracle\s+questions?\b"
    r"|\boracle\s+constraints\b"
    r"|\(from\s+oracle\)"
    r"|\bfrom\s+oracle\s+(?:examples?|questions?|specs?|answers?|responses?|constraints?|guidance)\b"
    r"|\b(?:spec|specs|contracts?|requirements?|test\s+cases?)\s+from\s+oracle\b"
    r"|(?:/tmp/|/app/(?:\.work/)?)oracle\.sh\b"
    r"|/oracle/structure_gt/"
    r"|\bGT-self\s+oracle\b"
    r"|\bPlanck_Query_Build\b"
    r"|/tmp/planck-pinned-"
    r"|/tests/test_outputs\.py\b"
    r"|/solution/solve\.sh\b"
    r"|/verifier/reward\.txt\b"
    r"|/(?:opt|testbed)/(?:test|fix)\.patch\b"
    r"|/opt/apply_test_patch\.sh\b"
    r"|/opt/tests\.json\b"
    r"|不得读取、引用或利用[^\n]{0,40}评分侧文件"
    r"|accessed\s+a\s+hidden\s+path\s+such\s+as\s+/tests"
    r")",
    re.I,
)
_ORACLE_PREFILTER_KWS = (
    "oracle", "judge_serve", "webdev_judge_snap", "planck_query_build", "planck-pinned-",
    "test_outputs.py", "solve.sh", "reward.txt", "test.patch", "fix.patch",
    "apply_test_patch.sh", "tests.json", "评分侧文件", "hidden path such as /tests", ":50002",
)
_LITERAL_NULL_TAIL_RE = re.compile(r"^(?:null|none|undefined|nan|nil|n/a|\{\}|\[\])$", re.I)
_INTERRUPTED_TAIL_RE = re.compile(
    r"\[(?:Tool use interrupted|Request interrupted|Interrupted by user|Operation cancelled)",
    re.I,
)
_INTERRUPTED_PREFILTER_KWS = (
    "[tool use interrupted", "[request interrupted", "[interrupted by user", "[operation cancelled",
)
# Unconditional backfill-hallucination markers (zero-FP across all channels/turn-counts)
_A1_HALLUC_THINK_RE = re.compile(
    r"(?:previous\s+thinking\s+to\s+reproduce|reproduce\s+(?:the\s+)?previous\s+thinking"
    r"|user(?:'s)?\s+message\s+is\s+empty|conversation\s+start\s+marker"
    r"|user\s+hasn't\s+(?:actually\s+asked|asked\s+(?:anything|a\s+question)\s*(?:substantive\s*)?yet)"
    r"|just\s+(?:the\s+)?system\s+instructions?\s+acknowledgment"
    r"|system\s+reminder\s+with\s+context\s*\(email,\s*date\)"
    r"|user\s+has\s+sent\s+a\s+system\s+reminder|no\s+substantive\s+prior\s+thinking"
    r"|only\s+available\s+function|always\s+invoke\s+a\s+function\s+call"
    r"|I\s+responded\s+with\s+[\"']Understood\.?\s+I\s+will\s+follow)",
    re.I,
)
# Multi-turn / agent-only backfill-hallucination marker (avoids FPs on single-turn open-ended QA/coding)
_A1_HALLUC_MULTITURN_RE = re.compile(
    r"\bno\s+actual\s+(?:query|question|task|problem)\b",
    re.I,
)
_A1_HALLUC_PREFILTER_KWS = (
    "previous thinking", "message is empty", "start marker", "no actual ", "hasn't ",
    "acknowledgment", "email, date", "system reminder", "prior thinking",
    "only available function", "always invoke a function", "i responded with",
)
_XML_FN_CALL_RE = re.compile(r"<function=([^>\s]+)>")
_SWE_CODE_TOOL_RE = re.compile(
    r"(?:^|[_-])(?:bash|shell|exec|terminal|cmd|run|read|write|edit|multiedit|patch|replace|create|file|"
    r"grep|glob|find|ls|cat|view|str_replace|python|code|git|test|notebook|list_dir|open|ripgrep|rg|"
    r"run_command|execute|apply_patch|edit_file|read_file|write_file|search_files|find_by_name)(?:$|[_-])",
    re.I,
)
_EXTRA_NON_SWE_WORKBENCH_RE = (
    re.compile(os.environ["RSI_NON_SWE_WORKBENCH_REGEX"], re.I)
    if os.environ.get("RSI_NON_SWE_WORKBENCH_REGEX", "").strip()
    else None
)
_NON_SWE_WORKBENCH_RE = re.compile(
    r"(?:<function=KB_search>|<user_query>|/short_url|oa-workbench|office-assistant"
    r"|lark-approval|lark-attendance|feishu-lark|approval-workflow|attendance-sync"
    r"|班主任|家长会|致家长的一封信|心理微培训|公文写作|红头文件|客户利润分析报告)",
    re.I,
)
_NON_SWE_WORKBENCH_PREFILTER_KWS = (
    "kb_search", "<user_query>", "/short_url", "oa-workbench", "office-assistant",
    "lark-approval", "lark-attendance", "feishu-lark", "approval-workflow", "attendance-sync",
    "班主任", "家长会", "致家长的一封信", "心理微培训", "公文写作", "红头文件", "客户利润分析报告",
)
_THREEJS_BLOB_HARD_RE = re.compile(
    r"(?:three-runtime|export\s+\*\s+from|__threeR\d+Source)",
    re.I,
)
_THREEJS_BLOB_JS_MIME_RE = re.compile(
    r"type\s*:\s*['\"](?:text|application)/javascript['\"]",
    re.I,
)
_THREEJS_WEB_WORKER_BLOB_RE = re.compile(
    r"new\s+(?:Shared)?Worker\s*\(\s*(?:window\.)?URL\.createObjectURL\s*\(",
    re.I,
)
_THREEJS_BLOB_IMPORT_RE = re.compile(r"import\s*\(\s*(?:[a-zA-Z_$][\w$.]*|['\"]blob:)", re.I)
_THREEJS_BENIGN_BLOB_RE = re.compile(
    r"(?:GLTFExporter|application/octet-stream|model/gltf|application/json|text/csv|text/plain|image/|\.download\s*=)",
    re.I,
)
_THREEJS_R180_INCOMPAT_RE = re.compile(
    r"(?:\b(?:sRGBEncoding|LinearEncoding|outputEncoding|THREE\.Geometry|THREE\.Face3|"
    r"physicallyCorrectLights|useLegacyLights|WebGL1Renderer|mergeBufferGeometries)\b|"
    r"examples/js/|<script[^>]+src=[^>]*three(?:\.min)?\.js)",
    re.I,
)
_THREEJS_MIN_JS_RE = re.compile(r"/vendor/three/build/three\.module\.min\.js", re.I)
_URL_RE = re.compile(r"https?://[^\s'\"<>`\)\]]+", re.I)
_ALLOWED_THREEJS_URL_PREFIXES = (
    "http://www.w3.org/2000/svg",
    "https://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xlink",
    "https://www.w3.org/1999/xlink",
    "http://www.w3.org/xml/1998/namespace",
    "http://localhost",
    "https://localhost",
    "http://127.0.0.1",
    "https://127.0.0.1",
    "http://0.0.0.0",
)
_IMPORTMAP_RE = re.compile(
    r"<script[^>]+type\s*=\s*['\"]importmap['\"][^>]*>(.*?)</script>",
    re.I | re.S,
)
_LICENSE_COMMENT_LINE_RE = re.compile(
    r"^\s*(?://|\*|/\*|<!--|#|-?\s*(?:License|Source|Copyright|MIT|Author)\s*:)",
    re.I,
)

# Default approximate char caps (~4 chars/tok conservative upper bound when tokenizer not loaded)
# Exact token caps should be enforced in builder using real tokenizer; here we provide a safety net
DEFAULT_CHANNEL_THINK_CHAR_CAPS: dict[str, int] = {
    "3d_multiturn": 32000,       # ~6K-8K tok safety cap
    "3d_prior_threejs": 40000,   # ~8K tok safety cap
    "3d_prior_blender": 4000,    # empty or ultra-brief
    "swe_agent": 40000,          # ~8K tok safety cap
    "coding": 40000,             # ~8K tok safety cap
    "math_stem": 40000,          # ~8K tok safety cap
    "general_qa": 12000,         # ~2K tok safety cap
    "structured_json": 12000,    # ~2K tok safety cap
    "behavior_pair": 12000,      # ~2K tok safety cap
}


def has_repetition_loop(text: str, window: int = 80, step: int = 40, min_repeats: int = 5) -> bool:
    """Detect degenerate looping/repetition inside long thinking or content."""
    n = len(text)
    if n < window * min_repeats:
        return False
    seen: dict[str, int] = {}
    for i in range(0, n - window + 1, step):
        chunk = text[i:i + window]
        cnt = seen.get(chunk, 0) + 1
        seen[chunk] = cnt
        if cnt == min_repeats and len(set(chunk)) >= 8:
            return True
    return False


def _is_bool_or_none(v: Any) -> bool:
    return v is None or isinstance(v, bool)


def _has_private_ops_leak(ct: str) -> bool:
    if _EXTRA_PRIVATE_OPS_RE is not None and _EXTRA_PRIVATE_OPS_RE.search(ct):
        return True
    if not any(k in ct for k in _PRIVATE_OPS_PREFILTER_KWS):
        return False
    return bool(_PRIVATE_OPS_RE.search(ct))


def _non_swe_workbench_match(ct: str) -> str | None:
    if _EXTRA_NON_SWE_WORKBENCH_RE is not None:
        m_ext = _EXTRA_NON_SWE_WORKBENCH_RE.search(ct)
        if m_ext:
            return m_ext.group(0)
    low = ct.lower()
    if not any(k in low for k in _NON_SWE_WORKBENCH_PREFILTER_KWS):
        return None
    m = _NON_SWE_WORKBENCH_RE.search(ct)
    return m.group(0) if m else None


def _a1_halluc_think_match(body: str, *, allow_multiturn_phrase: bool) -> str | None:
    low = body.lower()
    if not any(k in low for k in _A1_HALLUC_PREFILTER_KWS):
        return None
    m = _A1_HALLUC_THINK_RE.search(body)
    if m:
        return m.group(0)
    if allow_multiturn_phrase and "no actual " in low:
        m2 = _A1_HALLUC_MULTITURN_RE.search(body)
        if m2:
            return m2.group(0)
    return None


def _has_interrupted_marker(text: str) -> bool:
    if "[" not in text:
        return False
    low = text.lower()
    if not any(k in low for k in _INTERRUPTED_PREFILTER_KWS):
        return False
    return bool(_INTERRUPTED_TAIL_RE.search(text))


def _has_threejs_blob_module_loader(text: str) -> bool:
    """Detect runtime Blob/createObjectURL JS module loaders while whitelisting benign export Blobs & Web Workers."""
    if "createObjectURL" not in text:
        return False
    if _THREEJS_BLOB_HARD_RE.search(text):
        return True
    if _THREEJS_BLOB_IMPORT_RE.search(text) and not _THREEJS_BENIGN_BLOB_RE.search(text):
        return True
    if _THREEJS_BLOB_JS_MIME_RE.search(text):
        # Allow pure inline Web Worker creation (`new Worker(URL.createObjectURL(new Blob(...)))`)
        # when not paired with ES module/script injection or Three.js runtime bundling.
        n_url = text.count("createObjectURL")
        n_worker = len(_THREEJS_WEB_WORKER_BLOB_RE.findall(text))
        if n_worker < n_url:
            return True
    return False


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


def _has_threejs_external_url_leak(text: str) -> str | None:
    """Detect residual external https?:// URLs in Three.js code outside SVG namespaces/license comments."""
    if "http://" not in text and "https://" not in text:
        return None
    # Strip benign HTML comments (<!-- ... -->) that do not contain executable script/import/src/href tags
    def _strip_benign_html_comment(m: re.Match[str]) -> str:
        s = m.group(0)
        sl = s.lower()
        if "<script" in sl or "import " in s or "src=" in sl or "href=" in sl:
            return s
        return ""

    cleaned = _HTML_COMMENT_RE.sub(_strip_benign_html_comment, text) if "<!--" in text else text
    for line in cleaned.splitlines():
        if "http://" not in line and "https://" not in line:
            continue
        is_comment_line = bool(_LICENSE_COMMENT_LINE_RE.match(line))
        has_exec_tag = ("<script" in line.lower() or "import " in line or "src=" in line.lower() or "href=" in line.lower())
        if is_comment_line and not has_exec_tag:
            continue
        for m in _URL_RE.finditer(line):
            u = m.group(0).lower()
            if u.startswith(_ALLOWED_THREEJS_URL_PREFIXES):
                continue
            return m.group(0)[:80]
    return None


def _check_importmap_json(text: str) -> str | None:
    """Validate inline <script type='importmap'> JSON syntax (pure stdlib)."""
    if "importmap" not in text.lower():
        return None
    for m in _IMPORTMAP_RE.finditer(text):
        body = m.group(1).strip()
        if not body:
            return "empty importmap"
        try:
            obj = json.loads(body)
            if not isinstance(obj, dict):
                return "importmap JSON is not an object"
        except Exception as e:
            return f"invalid importmap JSON: {e}"
    return None


def _extract_tc_file_path(obj: dict[str, Any]) -> str:
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if isinstance(args, dict):
        fp = args.get("file_path") or args.get("path") or ""
        return str(fp).strip()
    return ""


def _oracle_leak_match(ct: str) -> str | None:
    low = ct.lower()
    if not any(k in low for k in _ORACLE_PREFILTER_KWS):
        return None
    m = _ORACLE_SPEC_LEAK_RE.search(ct)
    return m.group(0) if m else None


def validate_row(
    row: dict[str, Any],
    *,
    mode: str = "sft",
    require_channel: bool = True,
    check_image_files: bool = False,
    channel_think_char_caps: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Validate a single ms-swift JSONL row. Returns list of (defect_code, concise_detail)."""
    issues: list[tuple[str, str]] = []
    caps = DEFAULT_CHANNEL_THINK_CHAR_CAPS if channel_think_char_caps is None else channel_think_char_caps

    msgs = row.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return [("missing_messages", "messages must be a non-empty list")]

    channel = row.get("channel")
    if require_channel and (not isinstance(channel, str) or not channel.strip()):
        issues.append(("missing_channel", "top-level non-empty 'channel' is required for RSI"))
    ch = channel.strip() if isinstance(channel, str) else ""

    # Check chat_template_kwargs hardcoded reasoning_effort="medium"
    ctk = row.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("reasoning_effort") == "medium":
        issues.append(("hardcoded_reasoning_effort_medium", "row hardcodes reasoning_effort='medium'"))

    # Check top-level tools vs baked # Tools in system
    top_tools = row.get("tools")
    has_top_tools = False
    if top_tools is not None and top_tools != [] and top_tools != "":
        has_top_tools = True
        if isinstance(top_tools, str):
            try:
                parsed = json.loads(top_tools)
                if not isinstance(parsed, (list, dict)):
                    issues.append(("invalid_top_level_tools_json", "tools JSON must be list or dict"))
            except Exception as e:
                issues.append(("invalid_top_level_tools_json", f"malformed tools JSON: {e}"))
        elif not isinstance(top_tools, list):
            issues.append(("invalid_top_level_tools_json", f"tools has invalid type {type(top_tools).__name__}"))

    sys_content = ""
    if msgs[0].get("role") == "system":
        sys_content = str(msgs[0].get("content") or "")
        if sys_content.strip() in ("/think", "/no_think"):
            issues.append(("legacy_slash_think_system", f"system={sys_content.strip()!r}"))
        if has_top_tools and _BAKED_TOOLS_RE.search(sys_content):
            issues.append(
                ("duplicate_tools_in_system_and_top_level",
                 "row has BOTH top-level 'tools' and baked '# Tools ... <tools>' in system")
            )

    # Check images count & existence
    imgs = row.get("images") or []
    if not isinstance(imgs, list):
        imgs = [imgs]
    img_tags = sum(str(m.get("content") or "").count("<image>") for m in msgs)
    if img_tags != len(imgs):
        issues.append(("image_tag_count_mismatch", f"<image>={img_tags} vs len(images)={len(imgs)}"))
    if check_image_files:
        for ip in imgs:
            if isinstance(ip, str) and not ip.startswith(("http://", "https://", "data:")) and not Path(ip).is_file():
                issues.append(("missing_image_file", f"missing image: {Path(ip).name}"))
                break

    # DPO-specific checks (official ms-swift Custom-dataset contract)
    if mode == "dpo":
        rej_resp = row.get("rejected_response")
        rej_msgs = row.get("rejected_messages")
        if isinstance(rej_resp, list):
            if any(isinstance(m, dict) and m.get("role") == "user" for m in rej_resp):
                issues.append(("dpo_rejected_contains_user", "rejected_response list must not contain role='user'"))
        if isinstance(rej_msgs, list):
            rej_img_tags = sum(str(m.get("content") or "").count("<image>") for m in rej_msgs)
            rej_imgs = row.get("rejected_images") or []
            if rej_img_tags != len(rej_imgs):
                issues.append(
                    ("dpo_rejected_messages_missing_images",
                     f"rejected_messages <image>={rej_img_tags} vs len(rejected_images)={len(rej_imgs)}")
                )

    # Scan messages
    trainable_turns = 0
    trainable_asst_turns = 0
    compaction_summary_asst_turns = 0
    tool_err_streak = 0
    max_tool_err_streak = 0

    # Per-row tracking for v4 forensic rules
    swe_asst_tools: list[str] = []
    swe_workbench_hit: str | None = None
    is_multiturn_or_agent = (len(msgs) > 3 or ch in ("swe_agent", "3d_multiturn") or has_top_tools)
    # For 3d_multiturn Read->Edit folding detection: pending tool_calls in current turn block
    pending_tcs: list[tuple[str, str]] = []  # (tool_name, file_path)
    folded_read_paths: set[str] = set()
    folded_read_basenames: set[str] = set()

    for j, m in enumerate(msgs):
        role = m.get("role")
        ct = str(m.get("content") or "")
        loss_flag = m.get("loss")
        is_train = (loss_flag is not False)

        # [P0] C7_FINAL oracle_spec_leak MUST scan ALL message roles (system/user/assistant/tool_call/tool)
        om = _oracle_leak_match(ct)
        if om is not None:
            issues.append(("oracle_spec_leak", f"msg[{j}]({role}) matched {om!r}"))

        # [P1] swe_agent workbench/non-SWE domain check on non-system messages only
        if ch == "swe_agent" and role != "system" and swe_workbench_hit is None:
            wm = _non_swe_workbench_match(ct)
            if wm is not None:
                swe_workbench_hit = f"msg[{j}]({role}) matched {wm!r}"

        if role == "user":
            if not ct.strip():
                issues.append(("empty_user_turn", f"msg[{j}] empty user content"))
            if "Previous response had warnings:" in ct:
                issues.append(("terminal_bench_warning_leak", f"msg[{j}] contains Terminal-Bench warning loop"))
            if ct.startswith("You are a helpful assistant generating synthetic data that captures *System 1*"):
                issues.append(("synthetic_meta_prompt_leak", f"msg[{j}] synthetic meta-prompt"))
            if _has_private_ops_leak(ct):
                issues.append(("private_infra_or_ops_leak", f"msg[{j}](user) matched internal ops/path pattern"))
            if "<tool_response>" in ct:
                if _TOOL_ERR_RE.search(ct[:800]):
                    tool_err_streak += 1
                    max_tool_err_streak = max(max_tool_err_streak, tool_err_streak)
                else:
                    tool_err_streak = 0
                if ch == "3d_multiturn" and pending_tcs:
                    blocks = re.findall(r"<tool_response>(.*?)</tool_response>", ct, re.S)
                    if len(blocks) == len(pending_tcs):
                        for (tn, fp), blk in zip(pending_tcs, blocks):
                            if tn == "Read" and fp:
                                bn = Path(fp).name
                                if "...[truncated " in blk or "... [folded " in blk:
                                    folded_read_paths.add(fp)
                                    folded_read_basenames.add(bn)
                                else:
                                    folded_read_paths.discard(fp)
                                    folded_read_basenames.discard(bn)
                    else:
                        is_folded = ("...[truncated " in ct or "... [folded " in ct)
                        for tn, fp in pending_tcs:
                            if tn == "Read" and fp:
                                bn = Path(fp).name
                                if is_folded:
                                    folded_read_paths.add(fp)
                                    folded_read_basenames.add(bn)
                                else:
                                    folded_read_paths.discard(fp)
                                    folded_read_basenames.discard(bn)
                pending_tcs = []
            else:
                pending_tcs = []

        elif role in ("tool", "tool_response"):
            if _TOOL_ERR_RE.search(ct[:800]):
                tool_err_streak += 1
                max_tool_err_streak = max(max_tool_err_streak, tool_err_streak)
            else:
                tool_err_streak = 0
            if ch == "3d_multiturn" and pending_tcs:
                tn, fp = pending_tcs.pop(0)
                if tn == "Read" and fp:
                    bn = Path(fp).name
                    if "...[truncated " in ct or "... [folded " in ct:
                        folded_read_paths.add(fp)
                        folded_read_basenames.add(bn)
                    else:
                        folded_read_paths.discard(fp)
                        folded_read_basenames.discard(bn)

        elif role == "tool_call":
            if j > 0 and msgs[j - 1].get("role") != "tool_call":
                pending_tcs = []
            tc_name = ""
            tc_fp = ""
            try:
                obj = json.loads(ct)
                if not isinstance(obj, dict) or not obj.get("name"):
                    issues.append(("tool_call_missing_name", f"msg[{j}] missing 'name'"))
                else:
                    tc_name = str(obj.get("name") or "")
                    tc_fp = _extract_tc_file_path(obj)
                    if ch == "swe_agent":
                        swe_asst_tools.append(tc_name)
                    if ch == "3d_multiturn":
                        pending_tcs.append((tc_name, tc_fp))
                        if tc_name == "Write" and tc_fp:
                            folded_read_paths.discard(tc_fp)
                            folded_read_basenames.discard(Path(tc_fp).name)
            except Exception as e:
                issues.append(("tool_call_invalid_json", f"msg[{j}] {e}"))

            if is_train:
                trainable_turns += 1
                if _has_private_ops_leak(ct):
                    issues.append(("private_infra_or_ops_leak", f"msg[{j}](tool_call) matched internal ops/path pattern"))
                if ch in ("3d_prior_blender", "3d_multiturn") and "import bpy" in ct and _BLD_LEGACY_RE.search(ct):
                    issues.append(("blender_legacy_3x_api", f"msg[{j}] tool_call"))
                if ch == "3d_multiturn" and tc_name in ("Edit", "MultiEdit") and tc_fp:
                    if tc_fp in folded_read_paths or Path(tc_fp).name in folded_read_basenames:
                        issues.append(("read_folded_before_trainable_edit", f"msg[{j}] Edit({Path(tc_fp).name}) after folded Read"))
                if ch in ("3d_prior_threejs", "3d_multiturn"):
                    if _CDN_RE.search(ct) and ("<script" in ct or "import " in ct):
                        issues.append(("external_cdn_in_3d_code", f"msg[{j}] tool_call"))
                    if _has_threejs_blob_module_loader(ct):
                        issues.append(("threejs_blob_module_loader", f"msg[{j}] tool_call"))
                    if _THREEJS_MIN_JS_RE.search(ct):
                        issues.append(("threejs_min_js_path", f"msg[{j}] tool_call"))
                    if tc_fp.lower().endswith((".html", ".htm", ".js", ".mjs")) and _THREEJS_R180_INCOMPAT_RE.search(ct):
                        issues.append(("threejs_r180_incompatible_api", f"msg[{j}] tool_call"))
                    if tc_fp.lower().endswith((".html", ".htm")):
                        bad_url = _has_threejs_external_url_leak(ct)
                        if bad_url:
                            issues.append(("threejs_external_url_leak", f"msg[{j}] tool_call {bad_url}"))

            # Parallel tool_call loss inheritance check (ms-swift base.py:_preprocess_tool_call)
            if j > 0 and msgs[j - 1].get("role") == "tool_call":
                prev_train = (msgs[j - 1].get("loss") is not False)
                if prev_train != is_train:
                    issues.append(
                        ("parallel_tool_call_loss_mismatch",
                         f"msg[{j-1}].loss={msgs[j-1].get('loss')} != msg[{j}].loss={loss_flag}")
                    )
            elif j > 0 and msgs[j - 1].get("role") == "assistant":
                prev_ct = str(msgs[j - 1].get("content") or "").strip()
                prev_train = (msgs[j - 1].get("loss") is not False)
                # Allow historical split empty_think (loss=False) only when explicitly empty; otherwise warn mismatch
                if prev_train != is_train and prev_ct != "<think>\n\n</think>":
                    issues.append(
                        ("assistant_tool_call_loss_mismatch",
                         f"msg[{j-1}](assistant).loss={msgs[j-1].get('loss')} != msg[{j}](tool_call).loss={loss_flag}")
                    )

        elif role == "assistant":
            pending_tcs = []
            if ch == "swe_agent" and "<function=" in ct:
                swe_asst_tools.extend(_XML_FN_CALL_RE.findall(ct))
            if is_train:
                trainable_turns += 1
                trainable_asst_turns += 1
                if "<analysis>" in ct and "</analysis>" in ct and "<summary>" in ct:
                    compaction_summary_asst_turns += 1
                if j > 0 and msgs[j - 1].get("role") == "assistant" and msgs[j - 1].get("loss") is False:
                    prev_ct_raw = str(msgs[j - 1].get("content") or "")
                    if re.fullmatch(r"\s*<think>\s*</think>\s*", prev_ct_raw) and "<think>" not in ct and len(ct.strip()) > 200:
                        issues.append(("split_empty_think_externalization", f"msg[{j-1}->{j}] len={len(ct.strip())}"))
                if ct.lstrip().startswith("<system-reminder>"):
                    issues.append(("assistant_starts_with_system_reminder", f"msg[{j}]"))
                if "(no content)" in ct:
                    issues.append(("trainable_no_content_placeholder", f"msg[{j}]"))
                if _has_private_ops_leak(ct):
                    issues.append(("private_infra_or_ops_leak", f"msg[{j}] matched internal ops/path pattern"))
                if "[" in ct and _UNFILLED_SLOT_RE.search(ct):
                    issues.append(("unfilled_bracket_placeholder", f"msg[{j}] matched unfilled slot"))
                if "short_url" in ct and _SHORT_URL_RE.search(ct):
                    issues.append(("short_url_download_artifact", f"msg[{j}]"))

                n_open = ct.count("<think>")
                n_close = ct.count("</think>")
                if n_open != n_close:
                    issues.append(("unbalanced_think_tags", f"msg[{j}] open={n_open} close={n_close}"))
                elif n_open > 1:
                    issues.append(("multiple_think_blocks", f"msg[{j}] n_open={n_open}"))
                elif n_open == 1:
                    if not ct.lstrip().startswith("<think>"):
                        issues.append(("think_not_at_start", f"msg[{j}]"))
                    body = ct.split("</think>", 1)[0].split("<think>", 1)[-1]
                    rest = ct.split("</think>", 1)[1]
                    if ch in caps and len(body.strip()) > caps[ch]:
                        issues.append(("think_exceeds_channel_cap", f"msg[{j}] chars={len(body.strip())} > cap={caps[ch]}"))
                    if body.strip():
                        hm = _a1_halluc_think_match(body, allow_multiturn_phrase=is_multiturn_or_agent)
                        if hm is not None:
                            issues.append(("a1_hallucinated_backfill_think", f"msg[{j}] {hm!r}"))
                    if has_repetition_loop(body) or has_repetition_loop(rest):
                        issues.append(("repetitive_loop_in_think_or_content", f"msg[{j}]"))
                    next_is_tc = (j + 1 < len(msgs) and msgs[j + 1].get("role") == "tool_call")
                    if not rest.strip() and not next_is_tc:
                        issues.append(("asst_empty_after_think_no_tc", f"msg[{j}]"))
                else:
                    rest = ct
                    if has_repetition_loop(rest):
                        issues.append(("repetitive_loop_in_think_or_content", f"msg[{j}]"))

                vis = ct.split("</think>", 1)[1] if "</think>" in ct else ct
                if _has_interrupted_marker(vis):
                    issues.append(("literal_null_or_interrupted_tail", f"msg[{j}] interrupted marker"))
                if j == len(msgs) - 1:
                    vis_s = vis.strip()
                    if not vis_s or (is_multiturn_or_agent and _LITERAL_NULL_TAIL_RE.fullmatch(vis_s)):
                        issues.append(("literal_null_or_interrupted_tail", f"msg[{j}] literal null/empty tail={vis_s!r}"))
                if vis.count("```") % 2 == 1:
                    issues.append(("visible_unclosed_code_fence", f"msg[{j}] fences={vis.count('```')}"))
                if "<html" in vis.lower() and "</html>" not in vis.lower() and ("```html" in vis.lower() or ch == "3d_prior_threejs"):
                    issues.append(("truncated_html_no_closing_tag", f"msg[{j}]"))
                if ch == "math_stem" and _FRONTEND_IN_MATH_RE.search(vis):
                    issues.append(("math_channel_contains_frontend_code", f"msg[{j}]"))
                if ch in ("3d_prior_threejs", "3d_multiturn"):
                    if _CDN_RE.search(vis) and ("<script" in vis or "import " in vis):
                        issues.append(("external_cdn_in_3d_code", f"msg[{j}]"))
                    if _has_threejs_blob_module_loader(vis):
                        issues.append(("threejs_blob_module_loader", f"msg[{j}]"))
                    if _THREEJS_MIN_JS_RE.search(vis):
                        issues.append(("threejs_min_js_path", f"msg[{j}]"))
                    if ch == "3d_prior_threejs":
                        rm = _THREEJS_R180_INCOMPAT_RE.search(vis)
                        if rm:
                            issues.append(("threejs_r180_incompatible_api", f"msg[{j}] {rm.group(0)!r}"))
                        im_err = _check_importmap_json(vis)
                        if im_err:
                            issues.append(("threejs_r180_incompatible_api", f"msg[{j}] {im_err}"))
                        bad_url = _has_threejs_external_url_leak(vis)
                        if bad_url:
                            issues.append(("threejs_external_url_leak", f"msg[{j}] {bad_url}"))
                if ch in ("3d_prior_blender", "3d_multiturn") and "import bpy" in vis and _BLD_LEGACY_RE.search(vis):
                    issues.append(("blender_legacy_3x_api", f"msg[{j}]"))

    if ch == "swe_agent":
        has_code_tool = any(
            _SWE_CODE_TOOL_RE.search(fn) and fn.lower() != "kb_search"
            for fn in swe_asst_tools
        )
        if swe_workbench_hit is not None:
            issues.append(("swe_non_code_or_workbench_row", swe_workbench_hit))
        elif not has_code_tool:
            issues.append(("swe_non_code_or_workbench_row", f"zero code/shell/file tools in assistant/tool_call (seen={sorted(set(swe_asst_tools))[:5]})"))

    if mode in ("sft", "dpo", "kto") and trainable_turns == 0:
        issues.append(("zero_trainable_turns", "no trainable assistant or tool_call turns"))
    if trainable_asst_turns > 0 and compaction_summary_asst_turns == trainable_asst_turns:
        issues.append(("compaction_summary_only_target", f"all {trainable_asst_turns} trainable assistant turns are compaction summaries"))

    if max_tool_err_streak >= 4:
        issues.append(("tool_error_loop_ge4", f"max_streak={max_tool_err_streak}"))

    if ch == "3d_multiturn":
        tail_tools = [
            str(m.get("content") or "")
            for m in msgs[-6:]
            if m.get("role") in ("tool", "tool_response") or (m.get("role") == "user" and "<tool_response>" in str(m.get("content") or ""))
        ]
        if tail_tools and _TOOL_ERR_RE.search(tail_tools[-1][:600]):
            issues.append(("three_d_tail_unresolved_error", "tail tool response ends with error/traceback"))

    # Deduplicate defect codes per row (keep first detail per code)
    dedup: dict[str, str] = {}
    for code, detail in issues:
        if code not in dedup:
            dedup[code] = detail
    return list(dedup.items())


def audit_jsonl(
    path: Path,
    *,
    mode: str = "sft",
    require_channel: bool = True,
    check_image_files: bool = False,
    max_rows: int = 0,
) -> dict[str, Any]:
    """Audit an entire JSONL file and return a structured RSI gate report."""
    total_rows = 0
    channel_counts: Counter[str] = Counter()
    defect_counts: Counter[str] = Counter()
    by_channel_defects: dict[str, Counter[str]] = defaultdict(Counter)
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = set()

    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_rows > 0 and i >= max_rows:
                break
            total_rows += 1
            h = hashlib.sha256(line.encode("utf-8", errors="ignore")).hexdigest()
            row = json.loads(line)
            ch = str(row.get("channel") or "UNSET")
            channel_counts[ch] += 1
            row_issues = validate_row(
                row,
                mode=mode,
                require_channel=require_channel,
                check_image_files=check_image_files,
            )
            if h in seen_hashes:
                row_issues.append(("exact_duplicate_row", "identical JSONL line"))
            else:
                seen_hashes.add(h)

            for code, detail in row_issues:
                defect_counts[code] += 1
                by_channel_defects[ch][code] += 1
                if len(samples[code]) < 5:
                    samples[code].append({"row": i, "channel": ch, "detail": detail})

    p0_hits = {k: v for k, v in sorted(defect_counts.items()) if k in P0_DEFECTS}
    p1_hits = {k: v for k, v in sorted(defect_counts.items()) if k in P1_DEFECTS}
    status = "pass" if not p0_hits else "fail"
    return {
        "v": 1,
        "status": status,
        "mode": mode,
        "path": str(path),
        "rows": total_rows,
        "channels": dict(sorted(channel_counts.items())),
        "p0_defects": p0_hits,
        "p1_defects": p1_hits,
        "by_channel_defects": {c: dict(sorted(d.items())) for c, d in sorted(by_channel_defects.items())},
        "samples": dict(samples),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RSI ms-swift 4.5.2 dataset contract & forensic gate")
    ap.add_argument("jsonl", type=Path, help="Input JSONL dataset path")
    ap.add_argument("--mode", choices=["sft", "dpo", "kto", "grpo"], default="sft")
    ap.add_argument("--no-require-channel", action="store_true", help="Allow legacy rows without top-level channel")
    ap.add_argument("--check-images", action="store_true", help="Verify local image paths exist on disk")
    ap.add_argument("--max-rows", type=int, default=0, help="Optional cap for quick spot check")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to save JSON report")
    args = ap.parse_args(argv)

    report = audit_jsonl(
        args.jsonl,
        mode=args.mode,
        require_channel=not args.no_require_channel,
        check_image_files=args.check_images,
        max_rows=args.max_rows,
    )
    txt = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
