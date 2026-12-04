#!/usr/bin/env python3
"""Permanent fixed Local Preview Hub manager (configurable bind/port).

Zero external dependencies (Python 3.10+ stdlib only) and zero external CDNs.
Manages symlinked HTML/WebGL/report previews under $PREVIEW_HUB_DIR
(default: ./runtime/local-preview-hub) and audits/cleans zombie preview ports safely.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
HUB_DIR_DEFAULT = Path(
    os.environ.get("PREVIEW_HUB_DIR", str(REPO_ROOT / "runtime" / "local-preview-hub"))
)
HUB_PORT = int(os.environ.get("PREVIEW_HUB_PORT", "8090"))
HUB_HOST = os.environ.get("PREVIEW_HUB_HOST", "127.0.0.1")
HUB_BIND = os.environ.get("PREVIEW_HUB_BIND", "127.0.0.1")
HUB_LOG = Path(os.environ.get("PREVIEW_HUB_LOG", f"/tmp/local_preview_hub_{HUB_PORT}.log"))
SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")

# Protected infrastructure & standing dashboard ports — NEVER touched by audit/cleanup
PROTECTED_PORTS: dict[int, str] = {
    6006: "tensorboard",
    8080: "public-ops-board",
    8081: "private-ops-board",
    HUB_PORT: "local-preview-hub",
}
_extra_ports_env = os.environ.get("PREVIEW_HUB_PROTECTED_PORTS", "").strip()
if _extra_ports_env:
    for _tok in _extra_ports_env.split(","):
        _tok = _tok.strip()
        if ":" in _tok:
            _ps, _lbl = _tok.split(":", 1)
            if _ps.strip().isdigit():
                PROTECTED_PORTS[int(_ps.strip())] = _lbl.strip() or "protected"
        elif _tok.isdigit():
            PROTECTED_PORTS[int(_tok)] = "protected"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _load_registry(hub_dir: Path) -> dict[str, Any]:
    reg_path = hub_dir / "registry.json"
    if reg_path.is_file():
        try:
            data = json.loads(reg_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except Exception:
            pass
    return {"schema": "local-preview-hub-v1", "port": HUB_PORT, "entries": []}


def _save_registry(hub_dir: Path, reg: dict[str, Any]) -> None:
    reg["updated_at"] = datetime.now(timezone.utc).isoformat()
    reg["updated_at_cst"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    _atomic_write_text(hub_dir / "registry.json", json.dumps(reg, ensure_ascii=False, indent=2) + "\n")


def _detect_entry_index(source_dir: Path) -> str:
    if (source_dir / "index.html").is_file():
        return "index.html"
    htmls = sorted(p.name for p in source_dir.glob("*.html") if p.is_file())
    return htmls[0] if htmls else ""


def _render_index_html(hub_dir: Path, reg: dict[str, Any]) -> str:
    entries_out: list[dict[str, Any]] = []
    for e in reg.get("entries", []):
        slug = str(e.get("slug") or "")
        link = hub_dir / slug
        src = Path(str(e.get("source") or ""))
        alive = link.is_symlink() and link.is_dir()
        entry_file = _detect_entry_index(src) if src.is_dir() else ""
        href = f"./{slug}/" + ("" if entry_file in {"", "index.html"} else entry_file)
        entries_out.append({
            "slug": slug,
            "title": str(e.get("title") or slug),
            "tag": str(e.get("tag") or "Preview"),
            "desc": str(e.get("desc") or ""),
            "source": str(src),
            "href": href,
            "alive": alive,
            "mounted_at": str(e.get("mounted_at_cst") or e.get("mounted_at") or ""),
        })

    cards_json = json.dumps(entries_out, ensure_ascii=False)
    updated_cst = html.escape(str(reg.get("updated_at_cst") or datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")))
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<link rel="icon" href="data:," />
<title>Local Preview Hub · :{HUB_PORT}</title>
<style>
  :root {{
    --bg: #080B12;
    --surface: #0F1420;
    --surface-2: #151C2C;
    --border: rgba(148,163,184,0.14);
    --border-strong: rgba(148,163,184,0.28);
    --text: #EEF2F7;
    --text-2: #B6C2D6;
    --muted: #7D8CA3;
    --indigo: #6366F1;
    --emerald: #10B981;
    --cyan: #22D3EE;
    --amber: #F59E0B;
    --rose: #F43F5E;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; color: var(--text); font-size: 13.5px; line-height: 1.5;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif;
    background: var(--bg) radial-gradient(ellipse 80% 340px at 50% -80px, rgba(99,102,241,0.16), rgba(34,211,238,0.05) 48%, transparent 78%) no-repeat;
    min-height: 100vh;
  }}
  .mono {{ font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-variant-numeric: tabular-nums; }}
  header {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(8,11,18,0.84); backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--border);
  }}
  .hdr-in {{
    max-width: 1380px; margin: 0 auto; padding: 13px 24px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .mark {{
    width: 30px; height: 30px; border-radius: 9px;
    background: linear-gradient(135deg, var(--indigo), var(--cyan));
    display: inline-flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 13px; color: #fff;
    box-shadow: 0 2px 12px rgba(99,102,241,0.36);
  }}
  .brand h1 {{ margin: 0; font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }}
  .pill {{
    font-size: 11.5px; padding: 3px 9px; border-radius: 999px;
    background: var(--surface-2); border: 1px solid var(--border); color: var(--text-2);
  }}
  .nav-links {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .nav-btn {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 6px 11px; border-radius: 8px; font-size: 12px; font-weight: 500;
    color: var(--text-2); text-decoration: none;
    background: var(--surface); border: 1px solid var(--border); transition: all 140ms ease;
  }}
  .nav-btn:hover {{ color: var(--text); border-color: var(--border-strong); background: var(--surface-2); }}
  .nav-btn.accent {{ color: var(--cyan); border-color: rgba(34,211,238,0.38); background: rgba(34,211,238,0.09); }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 22px 24px 56px; }}
  .hero {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px;
    margin-bottom: 18px;
  }}
  .search-bar {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  input.search {{
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 9px; padding: 7px 12px; font-size: 12.5px; width: 280px; outline: none;
  }}
  input.search:focus {{ border-color: var(--indigo); }}
  .tag-filter {{
    padding: 5px 10px; border-radius: 999px; font-size: 11.5px; cursor: pointer;
    background: var(--surface); border: 1px solid var(--border); color: var(--muted);
  }}
  .tag-filter.active {{ background: rgba(99,102,241,0.18); border-color: rgba(99,102,241,0.55); color: var(--text); font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 13px;
    padding: 16px 18px; display: flex; flex-direction: column; justify-content: space-between; gap: 12px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.32), inset 0 1px 0 rgba(255,255,255,0.04);
    transition: border-color 140ms ease, transform 140ms ease;
    position: relative; overflow: hidden;
  }}
  .card::before {{
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2.5px;
    background: linear-gradient(90deg, var(--indigo), var(--cyan));
  }}
  .card:hover {{ border-color: rgba(99,102,241,0.55); transform: translateY(-1px); }}
  .card-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .tag-badge {{
    font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 6px;
    background: rgba(99,102,241,0.16); color: #A5B4FC; border: 1px solid rgba(99,102,241,0.35);
  }}
  .status-ok {{ font-size: 11px; color: var(--emerald); }}
  .status-bad {{ font-size: 11px; color: var(--rose); }}
  .card h2 {{ margin: 8px 0 6px; font-size: 15px; font-weight: 650; line-height: 1.35; }}
  .card p {{ margin: 0; font-size: 12.5px; color: var(--text-2); }}
  .card-foot {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding-top: 10px; border-top: 1px solid var(--border); font-size: 11.5px; color: var(--muted);
  }}
  .open-btn {{
    display: inline-flex; align-items: center; gap: 5px;
    padding: 5px 11px; border-radius: 7px; font-size: 12px; font-weight: 600;
    background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.45);
    color: var(--emerald); text-decoration: none;
  }}
  .open-btn:hover {{ background: rgba(16,185,129,0.24); }}
  .empty {{ padding: 48px; text-align: center; color: var(--muted); border: 1px dashed var(--border); border-radius: 12px; }}
  .footer-note {{ margin-top: 26px; font-size: 11.5px; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <div class="hdr-in">
    <div class="brand">
      <div class="mark">PH</div>
      <h1>Local Preview Hub</h1>
      <span class="pill mono">:{HUB_PORT} · Local Disk</span>
      <span class="pill mono">Updated {updated_cst}</span>
    </div>
    <nav class="nav-links" id="crossNav"></nav>
  </div>
</header>
<main>
  <div class="hero">
    <div>
      <div class="mono" style="font-size:12px;color:var(--muted);" id="countLine"></div>
    </div>
    <div class="search-bar">
      <div id="tagFilters" style="display:flex;flex-wrap:wrap;gap:6px;"></div>
      <input id="searchBox" class="search" type="text" placeholder="搜索 slug / 标题 / 描述…" />
    </div>
  </div>
  <div class="grid" id="cardGrid"></div>
  <div class="footer-note mono">
    Fixed Port Governance: :6006 TensorBoard · :8081 Private Ops Board · :8080 Public Board · :{HUB_PORT} Local Preview Hub (mount via <code>dashboard/local_preview_hub.py mount</code>)
  </div>
</main>
<script>
const ENTRIES = {cards_json};
let activeTag = 'ALL';

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}

function portUrl(port) {{
  const host = window.location.hostname || '{HUB_HOST}';
  const proto = window.location.protocol.startsWith('http') ? window.location.protocol : 'http:';
  return `${{proto}}//${{host}}:${{port}}/`;
}}

document.getElementById('crossNav').innerHTML = [
  ['Private Ops Board :8081', 8081, 'accent'],
  ['TensorBoard :6006', 6006, ''],
  ['Public Board :8080', 8080, ''],
].map(([lbl, p, cls]) => `<a class="nav-btn ${{cls}}" href="${{portUrl(p)}}" target="_blank" rel="noopener">${{lbl}} ↗</a>`).join('');

function renderTags() {{
  const tags = ['ALL', ...Array.from(new Set(ENTRIES.map(e => e.tag).filter(Boolean)))];
  const el = document.getElementById('tagFilters');
  el.innerHTML = tags.map(t => `<button class="tag-filter ${{t === activeTag ? 'active' : ''}}" data-tag="${{esc(t)}}">${{esc(t)}}</button>`).join('');
  el.querySelectorAll('.tag-filter').forEach(b => {{
    b.onclick = () => {{ activeTag = b.dataset.tag; renderTags(); renderCards(); }};
  }});
}}

function renderCards() {{
  const kw = (document.getElementById('searchBox').value || '').trim().toLowerCase();
  const list = ENTRIES.filter(e => {{
    if (activeTag !== 'ALL' && e.tag !== activeTag) return false;
    if (!kw) return true;
    return (e.slug + ' ' + e.title + ' ' + e.desc + ' ' + e.tag).toLowerCase().includes(kw);
  }});
  document.getElementById('countLine').textContent = `Mounted Previews: ${{list.length}} / ${{ENTRIES.length}}`;
  const grid = document.getElementById('cardGrid');
  if (!list.length) {{
    grid.innerHTML = '<div class="empty">暂无匹配的本地预览挂载项</div>';
    return;
  }}
  grid.innerHTML = list.map(e => `
    <article class="card">
      <div>
        <div class="card-top">
          <span class="tag-badge">${{esc(e.tag)}}</span>
          <span class="${{e.alive ? 'status-ok' : 'status-bad'}} mono">${{e.alive ? '● READY' : '✕ BROKEN'}}</span>
        </div>
        <h2>${{esc(e.title)}}</h2>
        <p>${{esc(e.desc || e.slug)}}</p>
      </div>
      <div class="card-foot">
        <div>
          <div class="mono" style="color:var(--text-2);">/${{esc(e.slug)}}/</div>
          <div class="mono" style="font-size:10.5px;">${{esc(e.mounted_at)}}</div>
        </div>
        <a class="open-btn" href="${{esc(e.href)}}" target="_blank" rel="noopener">Open ↗</a>
      </div>
    </article>
  `).join('');
}}

document.getElementById('searchBox').oninput = renderCards;
renderTags();
renderCards();
</script>
</body>
</html>
"""


def reindex_hub(hub_dir: Path) -> dict[str, Any]:
    hub_dir.mkdir(parents=True, exist_ok=True)
    reg = _load_registry(hub_dir)
    _save_registry(hub_dir, reg)
    html_text = _render_index_html(hub_dir, reg)
    _atomic_write_text(hub_dir / "index.html", html_text)
    return {"hub_dir": str(hub_dir), "entries": len(reg["entries"]), "index_bytes": len(html_text.encode("utf-8"))}


def cmd_mount(args: argparse.Namespace) -> int:
    hub_dir = args.hub_dir.resolve()
    hub_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug.strip()
    if not SLUG_RE.match(slug):
        raise SystemExit(f"Invalid slug {slug!r}: must match {SLUG_RE.pattern}")
    src = args.source.resolve()
    if not src.is_dir():
        raise SystemExit(f"Source directory does not exist: {src}")

    dst = hub_dir / slug
    if dst.exists() or dst.is_symlink():
        if not dst.is_symlink():
            raise SystemExit(f"Refusing to overwrite non-symlink path: {dst}")
        cur_target = Path(os.readlink(dst)).resolve()
        if cur_target != src and not args.replace:
            raise SystemExit(f"Slug {slug!r} already mounted to {cur_target}; pass --replace to update")

    # Atomic symlink swap
    tmp_link = hub_dir / f".{slug}.{os.getpid()}.lnk"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    os.symlink(str(src), str(tmp_link))
    os.replace(str(tmp_link), str(dst))

    reg = _load_registry(hub_dir)
    now_utc = datetime.now(timezone.utc).isoformat()
    now_cst = datetime.now().strftime("%Y-%m-%d %H:%M:%S CST")
    entry = {
        "slug": slug,
        "source": str(src),
        "title": args.title.strip() or slug,
        "tag": args.tag.strip() or "Preview",
        "desc": args.desc.strip(),
        "mounted_at": now_utc,
        "mounted_at_cst": now_cst,
    }
    entries = [e for e in reg.get("entries", []) if e.get("slug") != slug]
    entries.insert(0, entry)
    reg["entries"] = entries
    _save_registry(hub_dir, reg)
    info = reindex_hub(hub_dir)
    print(json.dumps({"action": "mounted", "slug": slug, "source": str(src), "url": f"http://{HUB_HOST}:{HUB_PORT}/{slug}/", **info}, ensure_ascii=False))
    return 0


def cmd_unmount(args: argparse.Namespace) -> int:
    hub_dir = args.hub_dir.resolve()
    slug = args.slug.strip()
    if not SLUG_RE.match(slug):
        raise SystemExit(f"Invalid slug {slug!r}")
    dst = hub_dir / slug
    if dst.is_symlink():
        dst.unlink()
    elif dst.exists():
        raise SystemExit(f"Refusing to delete non-symlink path: {dst}")

    reg = _load_registry(hub_dir)
    before = len(reg.get("entries", []))
    reg["entries"] = [e for e in reg.get("entries", []) if e.get("slug") != slug]
    _save_registry(hub_dir, reg)
    info = reindex_hub(hub_dir)
    print(json.dumps({"action": "unmounted", "slug": slug, "removed": before - len(reg["entries"]), **info}, ensure_ascii=False))
    return 0


def _http_probe(url: str, timeout: float = 3.0) -> int | None:
    req = urllib.request.Request(url, method="HEAD")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as e:
        return int(e.code)
    except Exception:
        return None


def _scan_user_listeners() -> list[dict[str, Any]]:
    my_uid = os.getuid()
    res = subprocess.run(["ss", "-tlnp"], capture_output=True, text=True)
    by_pid: dict[int, dict[str, Any]] = {}
    for ln in res.stdout.splitlines():
        m_port = re.search(r":(\d+)\s+", ln)
        if not m_port:
            continue
        port = int(m_port.group(1))
        for m in re.finditer(r'\("([^"]+)",pid=(\d+),fd=\d+\)', ln):
            comm, pid = m.group(1), int(m.group(2))
            try:
                st = os.stat(f"/proc/{pid}")
                if st.st_uid != my_uid:
                    continue
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace").strip()
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                continue
            item = by_pid.setdefault(pid, {"pid": pid, "uid": my_uid, "comm": comm, "ports": [], "cwd": cwd, "cmd": cmd})
            if port not in item["ports"]:
                item["ports"].append(port)

    rows = []
    for pid, item in sorted(by_pid.items(), key=lambda kv: (min(kv[1]["ports"]), kv[0])):
        ports = sorted(item["ports"])
        protected_hits = {p: PROTECTED_PORTS[p] for p in ports if p in PROTECTED_PORTS}
        is_web_like = item["comm"] in {"python", "python3", "node", "bun", "tensorboard"} or "http.server" in item["cmd"]
        deleted_cwd = item["cwd"].endswith(" (deleted)")
        is_preview_server = (
            item["comm"] in {"python", "python3", "node"}
            and (
                "http.server" in item["cmd"]
                or "serve" in item["cmd"].lower()
                or "viz-test" in item["cmd"].lower()
                or "createserver" in item["cmd"].lower()
                or "require(\"http\")" in item["cmd"]
                or "require('http')" in item["cmd"]
            )
        )
        is_zombie = bool(deleted_cwd and is_preview_server and not protected_hits)
        rows.append({
            **item,
            "ports": ports,
            "protected": protected_hits,
            "is_web_like": is_web_like,
            "deleted_cwd": deleted_cwd,
            "is_zombie": is_zombie,
        })
    return rows


def cmd_ensure(args: argparse.Namespace) -> int:
    hub_dir = args.hub_dir.resolve()
    reindex_hub(hub_dir)
    listeners = [r for r in _scan_user_listeners() if HUB_PORT in r["ports"]]
    for r in listeners:
        if str(hub_dir) in r["cmd"] and "http.server" in r["cmd"]:
            code = _http_probe(f"http://127.0.0.1:{HUB_PORT}/")
            if code == 200:
                print(json.dumps({"action": "already_running", "pid": r["pid"], "port": HUB_PORT, "http_status": code, "hub_dir": str(hub_dir)}, ensure_ascii=False))
                return 0
    if listeners:
        raise SystemExit(f"Port {HUB_PORT} is already occupied by another process: {listeners}")

    HUB_LOG.parent.mkdir(parents=True, exist_ok=True)
    with HUB_LOG.open("ab") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "http.server", str(HUB_PORT), "--bind", HUB_BIND, "--directory", str(hub_dir)],
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            start_new_session=True,
            close_fds=True,
        )
    _atomic_write_text(hub_dir / ".server.pid", f"{proc.pid}\n")
    status = None
    for _ in range(25):
        status = _http_probe(f"http://127.0.0.1:{HUB_PORT}/", timeout=1.0)
        if status == 200:
            break
        time.sleep(0.2)
    if status != 200:
        raise SystemExit(f"Failed to confirm HTTP 200 on 127.0.0.1:{HUB_PORT} (pid={proc.pid}, status={status})")
    print(json.dumps({
        "action": "started",
        "pid": proc.pid,
        "port": HUB_PORT,
        "http_status": status,
        "hub_dir": str(hub_dir),
        "log": str(HUB_LOG),
        "url": f"http://{HUB_HOST}:{HUB_PORT}/",
    }, ensure_ascii=False))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    rows = _scan_user_listeners()
    web_rows = [r for r in rows if r["is_web_like"] or r["protected"] or r["is_zombie"]]
    cleaned: list[dict[str, Any]] = []
    if args.clean_zombies:
        my_uid = os.getuid()
        for r in web_rows:
            if not r["is_zombie"]:
                continue
            pid = r["pid"]
            # Re-verify uid, cwd, and protected status immediately before SIGTERM
            try:
                if os.stat(f"/proc/{pid}").st_uid != my_uid:
                    continue
                if not os.readlink(f"/proc/{pid}/cwd").endswith(" (deleted)"):
                    continue
                os.kill(pid, signal.SIGTERM)
                cleaned.append({"pid": pid, "ports": r["ports"], "comm": r["comm"], "cwd": r["cwd"]})
            except OSError:
                continue
        if cleaned:
            time.sleep(1.0)
            # Re-scan to confirm ports freed
            rows = _scan_user_listeners()
            web_rows = [r for r in rows if r["is_web_like"] or r["protected"] or r["is_zombie"]]

    report = {
        "uid": os.getuid(),
        "cleaned_count": len(cleaned),
        "cleaned": cleaned,
        "active_web_listeners": [
            {
                "pid": r["pid"],
                "ports": r["ports"],
                "comm": r["comm"],
                "protected": r["protected"],
                "is_zombie": r["is_zombie"],
                "cwd": r["cwd"],
                "cmd": r["cmd"][:140],
            }
            for r in web_rows
        ],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hub-dir", type=Path, default=HUB_DIR_DEFAULT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("mount", help="Mount a preview directory under /<slug>/")
    p_m.add_argument("--slug", required=True)
    p_m.add_argument("--source", type=Path, required=True)
    p_m.add_argument("--title", required=True)
    p_m.add_argument("--tag", default="Preview")
    p_m.add_argument("--desc", default="")
    p_m.add_argument("--replace", action="store_true")

    p_u = sub.add_parser("unmount", help="Remove a mounted slug and rebuild index.html")
    p_u.add_argument("--slug", required=True)

    sub.add_parser("reindex", help="Rebuild index.html from registry.json")
    sub.add_parser("ensure", help=f"Ensure :{HUB_PORT} is serving local-preview-hub")

    p_a = sub.add_parser("audit", help="Audit current user's listening web/preview ports")
    p_a.add_argument("--clean-zombies", action="store_true", help="SIGTERM verified deleted-cwd preview zombies")

    args = ap.parse_args()
    if args.cmd == "mount":
        return cmd_mount(args)
    if args.cmd == "unmount":
        return cmd_unmount(args)
    if args.cmd == "reindex":
        print(json.dumps(reindex_hub(args.hub_dir.resolve()), ensure_ascii=False))
        return 0
    if args.cmd == "ensure":
        return cmd_ensure(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
