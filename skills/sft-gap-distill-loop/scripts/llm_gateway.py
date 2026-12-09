"""
Domain-agnostic zero-proxy OpenAI-compatible LLM gateway for sft-gap-distill-loop.

Battle-tested engineering invariants baked in:
  - Direct connection (ProxyHandler({})) so local/intranet vLLM & direct routers never route through Clash/Mihomo.
  - Content-addressed atomic disk cache for instant resume and zero duplicate API spend.
  - HTTP 429 exponential backoff (up to 5 retries) vs slow socket timeout cap (max 1 retry = 2 attempts total,
    preventing a single dropped connection from stalling a 24-worker pool for 50 minutes).
  - Reasoning normalization across vLLM (`reasoning`) and OpenAI-compatible gateways (`reasoning_content`).
  - Thread-safe CostLedger with hard USD budget circuit-breaker support.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.request


def parse_env_file(path: str | Path) -> dict[str, str]:
    out: dict[str, str] = {}
    p = Path(path).expanduser()
    if not p.is_file():
        return out
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        out[k] = v
    return out


def encode_image_data_url(image_path: str | Path) -> str:
    p = Path(image_path)
    ext = p.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


@dataclass
class ChatResult:
    ok: bool
    model: str
    content: str
    reasoning_content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    latency_s: float
    cached: bool = False
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model": self.model,
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "latency_s": round(self.latency_s, 3),
            "cached": self.cached,
            "error": self.error,
        }


class CostLedger:
    def __init__(self, price_in_per_m: float = 0.0, price_out_per_m: float = 0.0) -> None:
        self._lock = threading.Lock()
        self.price_in_per_m = price_in_per_m
        self.price_out_per_m = price_out_per_m
        self.calls = 0
        self.ok_calls = 0
        self.cached_calls = 0
        self.error_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.total_usd = 0.0

    def record(self, res: ChatResult) -> None:
        with self._lock:
            self.calls += 1
            if res.ok:
                self.ok_calls += 1
            else:
                self.error_calls += 1
            if res.cached:
                self.cached_calls += 1
                return
            self.prompt_tokens += res.prompt_tokens
            self.completion_tokens += res.completion_tokens
            self.reasoning_tokens += res.reasoning_tokens
            self.total_usd += (
                res.prompt_tokens * self.price_in_per_m + res.completion_tokens * self.price_out_per_m
            ) / 1_000_000.0

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "ok_calls": self.ok_calls,
                "cached_calls": self.cached_calls,
                "error_calls": self.error_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_estimated_usd": round(self.total_usd, 4),
            }


class DiskCache:
    def __init__(self, cache_dir: str | Path | None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / key[:2] / f"{key}.json"

    def get(self, key: str) -> ChatResult | None:
        if not self.cache_dir:
            return None
        p = self._path(key)
        if not p.is_file():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if not d.get("ok"):
                return None
            return ChatResult(
                ok=True,
                model=str(d.get("model", "")),
                content=str(d.get("content", "")),
                reasoning_content=str(d.get("reasoning_content", "")),
                finish_reason=str(d.get("finish_reason", "stop")),
                prompt_tokens=int(d.get("prompt_tokens", 0)),
                completion_tokens=int(d.get("completion_tokens", 0)),
                reasoning_tokens=int(d.get("reasoning_tokens", 0)),
                latency_s=float(d.get("latency_s", 0.0)),
                cached=True,
            )
        except Exception:
            return None

    def put(self, key: str, res: ChatResult) -> None:
        if not self.cache_dir or not res.ok:
            return
        p = self._path(key)
        with self._lock:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(res.to_dict(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(p)


class GatewayClient:
    """Direct zero-proxy OpenAI-compatible client configurable from endpoint dict or env file."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        cache_dir: str | Path | None = None,
        price_in_per_m: float = 0.0,
        price_out_per_m: float = 0.0,
        max_concurrency: int = 12,
        max_retries: int = 5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key or "EMPTY"
        self.cache = DiskCache(cache_dir)
        self.ledger = CostLedger(price_in_per_m=price_in_per_m, price_out_per_m=price_out_per_m)
        self._sem = threading.Semaphore(max(1, int(max_concurrency)))
        self.max_retries = max_retries
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def from_endpoint_config(
        cls,
        cfg: dict[str, Any],
        *,
        cache_dir: str | Path | None = None,
        max_concurrency: int | None = None,
    ) -> "GatewayClient":
        env_map: dict[str, str] = {}
        if cfg.get("env_file"):
            env_map = parse_env_file(cfg["env_file"])
        base_url = (
            cfg.get("base_url")
            or env_map.get(cfg.get("base_url_env", ""), "")
            or os.environ.get(cfg.get("base_url_env", ""), "")
        )
        model = (
            cfg.get("model")
            or env_map.get(cfg.get("model_env", ""), "")
            or os.environ.get(cfg.get("model_env", ""), "")
        )
        api_key = (
            cfg.get("api_key")
            or env_map.get(cfg.get("api_key_env", ""), "")
            or os.environ.get(cfg.get("api_key_env", ""), "")
            or "EMPTY"
        )
        if not base_url or not model:
            raise ValueError(f"Endpoint config missing base_url or model: keys={sorted(cfg.keys())}")
        return cls(
            base_url=base_url,
            model=model,
            api_key=api_key,
            cache_dir=cache_dir,
            price_in_per_m=float(cfg.get("price_in_per_m", 0.0)),
            price_out_per_m=float(cfg.get("price_out_per_m", 0.0)),
            max_concurrency=int(max_concurrency or cfg.get("max_concurrency", 12)),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 16384,
        temperature: float = 0.6,
        top_p: float = 0.95,
        timeout: int = 240,
        extra_body: dict[str, Any] | None = None,
        sample_tag: str = "",
        use_cache: bool = True,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        if extra_body:
            payload.update(extra_body)
        ckey = hashlib.sha256(
            json.dumps({"model": self.model, "payload": payload, "tag": sample_tag}, sort_keys=True).encode("utf-8")
        ).hexdigest()

        if use_cache:
            hit = self.cache.get(ckey)
            if hit is not None:
                self.ledger.record(hit)
                return hit

        body_bytes = json.dumps(payload).encode("utf-8")
        url = self.base_url + "/chat/completions"
        last_err = ""
        for attempt in range(self.max_retries):
            t0 = time.monotonic()
            try:
                with self._sem:
                    req = urllib.request.Request(
                        url,
                        data=body_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {self._api_key}",
                        },
                    )
                    with self._opener.open(req, timeout=timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                dt = time.monotonic() - t0
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                comp_det = usage.get("completion_tokens_details") or {}
                reasoning = msg.get("reasoning_content")
                if reasoning is None:
                    reasoning = msg.get("reasoning") or ""
                res = ChatResult(
                    ok=True,
                    model=str(data.get("model") or self.model),
                    content=str(msg.get("content") or ""),
                    reasoning_content=str(reasoning),
                    finish_reason=str(choice.get("finish_reason") or ""),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    reasoning_tokens=int(comp_det.get("reasoning_tokens") or 0),
                    latency_s=dt,
                    cached=False,
                )
                if use_cache:
                    self.cache.put(ckey, res)
                self.ledger.record(res)
                return res
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:300]
                last_err = f"HTTP {exc.code}: {err_txt}"
                if exc.code in (400, 401, 403, 404):
                    break
                if exc.code == 429 and attempt + 1 < self.max_retries:
                    time.sleep(min(5.0 * (2**attempt), 30.0))
                    continue
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if "timeout" in last_err.lower() or "timed out" in last_err.lower():
                    if attempt >= 1:
                        break
            if attempt + 1 < self.max_retries:
                time.sleep(min(2.0 ** (attempt + 1), 15.0))

        fail = ChatResult(
            ok=False,
            model=self.model,
            content="",
            reasoning_content="",
            finish_reason="api_error",
            prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            latency_s=0.0,
            error=last_err,
        )
        self.ledger.record(fail)
        return fail
