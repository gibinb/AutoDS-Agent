"""LLM client for the free tier.

What it does for you:
  * Tiers: ask for "strong", "workhorse" or "overflow"; the router picks a model from that pool.
  * Rate limits: spaces calls to respect RPM and tracks requests per day (RPD) on disk,
    so the counter survives restarts. The day resets at midnight Pacific time.
  * Fallback: if a model is used up (or returns 429), it rotates to the next model,
    then to the next pool (see configs/models.yaml).
  * Cache: identical requests are answered from .cache/llm and cost nothing.
  * Replay: set AUTODS_LLM_MODE=replay to run only from the cache (free tests, no API calls).
  * Call log: every call is appended to .cache/calls.jsonl (model, tokens, latency, cached).

Not handled yet (fine for now): running several agents in parallel threads.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]


class QuotaExhausted(RuntimeError):
    """Every model in every allowed pool is used up (or unavailable) right now."""


class MissingAPIKey(RuntimeError):
    """GEMINI_API_KEY is not set. Never confused with 'model not found'."""


class ReplayMiss(RuntimeError):
    """Replay mode is on, but this request is not in the cache."""


@dataclass
class ModelSpec:
    id: str
    rpm: int
    tpm: int
    rpd: int


@dataclass
class LLMResponse:
    text: str
    model: str
    tier: str
    cached: bool
    latency_s: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class GeminiBackend:
    """Thin wrapper over the google-genai SDK. Tests replace this with a fake."""

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise MissingAPIKey("GEMINI_API_KEY not found. Put it in .env (never commit that file).")
        from google import genai

        self.client = genai.Client(api_key=key)

    def generate(self, model_id: str, system: str, prompt: str, temperature: float, max_output_tokens: int):
        from google.genai import types

        contents = prompt
        sys_arg = system or None
        if model_id.startswith("gemma") and system:
            # Gemma models may reject a separate system instruction, so fold it into the prompt.
            contents = f"{system}\n\n{prompt}"
            sys_arg = None
        cfg = types.GenerateContentConfig(
            system_instruction=sys_arg,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        r = self.client.models.generate_content(model=model_id, contents=contents, config=cfg)
        usage = getattr(r, "usage_metadata", None)
        return (
            r.text or "",
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "candidates_token_count", None),
        )


def _classify_error(exc: Exception) -> str:
    if isinstance(exc, MissingAPIKey):
        return "fatal"
    msg = str(exc).lower()
    if "429" in msg or "resource_exhausted" in msg or "quota" in msg:
        return "quota_day" if ("per day" in msg or "daily" in msg or "perday" in msg) else "quota"
    if "404" in msg or "not_found" in msg or "is not found" in msg:
        return "notfound"
    if any(c in msg for c in ("500", "502", "503", "504", "unavailable", "deadline", "timeout")):
        return "transient"
    return "fatal"


class LLMClient:
    def __init__(
        self,
        config_path: Path | None = None,
        cache_dir: Path | None = None,
        backend=None,
        mode: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], dt.datetime] | None = None,
    ) -> None:
        cfg = yaml.safe_load(Path(config_path or ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))
        self.pools = {name: [ModelSpec(**m) for m in models] for name, models in cfg["pools"].items()}
        self.fallback = cfg["fallback"]
        self.margin = float(cfg.get("safety_margin", 0.9))
        self.max_wait = float(cfg.get("max_wait_s", 90))
        self.tz = ZoneInfo(cfg.get("quota_timezone", "America/Los_Angeles"))
        self.cache_root = Path(cache_dir or ROOT / ".cache")
        (self.cache_root / "llm").mkdir(parents=True, exist_ok=True)
        self.mode = (mode or os.environ.get("AUTODS_LLM_MODE", "live")).lower()
        self._backend = backend
        self._clock, self._sleep = clock, sleep
        self._now = now or (lambda: dt.datetime.now(self.tz))
        self._last_call: dict[str, float] = {}
        self._cooldown_until: dict[str, float] = {}
        self._disabled: set[str] = set()
        self._usage_path = self.cache_root / "usage.json"
        self._log_path = self.cache_root / "calls.jsonl"

    # ---------- public API ----------
    def complete(
        self,
        prompt: str,
        system: str = "",
        tier: str = "workhorse",
        temperature: float = 0.2,
        max_output_tokens: int = 4096,
        use_cache: bool = True,
    ) -> LLMResponse:
        if tier not in self.fallback:
            raise ValueError(f"Unknown tier '{tier}'. Choose from {list(self.fallback)}")
        key = hashlib.sha256(json.dumps([tier, system, prompt, temperature], sort_keys=True).encode()).hexdigest()
        cache_file = self.cache_root / "llm" / f"{key}.json"

        if use_cache and cache_file.exists():
            d = json.loads(cache_file.read_text(encoding="utf-8"))
            resp = LLMResponse(d["text"], d["model"], tier, True, 0.0, d.get("prompt_tokens"), d.get("output_tokens"))
            self._log(resp)
            return resp
        if self.mode == "replay":
            raise ReplayMiss(f"Replay mode: no cached answer for this {tier} request.")

        est_tokens = (len(system) + len(prompt)) // 4 + max_output_tokens
        problems: list[str] = []
        for spec in self._candidates(tier):
            if est_tokens > spec.tpm * self.margin:
                problems.append(f"{spec.id}: request too large for its TPM limit")
                continue
            wait = self._pace_wait(spec)
            if wait > self.max_wait:
                problems.append(f"{spec.id}: would need to wait {wait:.0f}s")
                continue
            if wait > 0:
                self._sleep(wait)
            max_out = max_output_tokens
            for attempt in (1, 2):  # one retry (transient server error, or an empty reply)
                if attempt == 2:
                    extra = self._pace_wait(spec)
                    if extra > 0:
                        self._sleep(extra)
                start = self._clock()
                try:
                    text, pt, ot = self._get_backend().generate(spec.id, system, prompt, temperature, max_out)
                except Exception as exc:  # noqa: BLE001 - classified below
                    kind = _classify_error(exc)
                    if kind == "transient" and attempt == 1:
                        self._sleep(2.0)
                        continue
                    if kind == "quota_day":
                        self._mark_day_used(spec)
                    elif kind in ("quota", "transient"):
                        self._cooldown_until[spec.id] = self._clock() + 60
                    elif kind == "notfound":
                        self._disabled.add(spec.id)
                        print(f"[llm] model '{spec.id}' not found; skipping it. Check the ID in configs/models.yaml")
                    else:
                        raise
                    problems.append(f"{spec.id}: {kind}")
                    break
                self._last_call[spec.id] = self._clock()
                self._bump_usage(spec)  # the call happened, so it counts against the quota
                if not text.strip():
                    # Thinking models can spend the whole token budget on thinking and return nothing.
                    bigger = min(max_out * 2, 16384)
                    fits = est_tokens + (bigger - max_out) <= spec.tpm * self.margin
                    if attempt == 1 and bigger > max_out and fits:
                        max_out = bigger
                        continue
                    problems.append(f"{spec.id}: empty response")
                    break  # never cache an empty answer; try the next model
                resp = LLMResponse(text, spec.id, tier, False, self._clock() - start, pt, ot)
                cache_file.write_text(
                    json.dumps({"text": text, "model": spec.id, "prompt_tokens": pt, "output_tokens": ot}),
                    encoding="utf-8",
                )
                self._log(resp)
                return resp
        raise QuotaExhausted(
            f"No model available for tier '{tier}'. Details: {'; '.join(problems) or 'all models used up today'}. "
            "Quotas reset at midnight Pacific time (about 1:30 PM IST in winter)."
        )

    def usage_today(self) -> dict[str, int]:
        return dict(self._load_usage()["counts"])

    def model_table(self) -> list[tuple[str, str, int, int]]:
        """(pool, model id, used today, daily limit) for the `llm-models` command."""
        counts = self._load_usage()["counts"]
        return [(p, m.id, counts.get(m.id, 0), m.rpd) for p, ms in self.pools.items() for m in ms]

    def health_check(
        self,
        pools: list[str] | None = None,
        prompt: str = "Reply with exactly five words.",
        small_tokens: int = 128,
        large_tokens: int = 1024,
    ) -> list[dict]:
        """Send one tiny request to every configured model and report what happened.

        Costs 1 request per model (2 if a model answers with an empty reply at `small_tokens`).
        Bypasses the cache and the tier routing on purpose. Calls count against the daily quota.
        """
        self._get_backend()          # raises MissingAPIKey once, clearly, instead of failing per model
        rows = []
        for pool, specs in self.pools.items():
            if pools and pool not in pools:
                continue
            for spec in specs:
                rows.append(self._probe(pool, spec, prompt, small_tokens, large_tokens))
        return rows

    def _probe(self, pool: str, spec: ModelSpec, prompt: str, small: int, large: int) -> dict:
        row = {"pool": pool, "model": spec.id, "status": "", "latency_s": None, "note": ""}
        if self._load_usage()["counts"].get(spec.id, 0) >= int(spec.rpd * self.margin):
            row.update(status="skipped", note="daily quota already used")
            return row
        wait = self._pace_wait(spec)
        if wait > 0:
            self._sleep(wait)
        used = 0
        for tokens in (small, large):
            start = self._clock()
            try:
                text, _pt, _ot = self._get_backend().generate(spec.id, "", prompt, 0.0, tokens)
            except Exception as exc:  # noqa: BLE001
                kind = _classify_error(exc)
                status = {"notfound": "not_found", "quota": "quota", "quota_day": "quota", "transient": "server_error"}.get(kind, "error")
                if kind == "quota_day":
                    self._mark_day_used(spec)
                row.update(status=status, note=str(exc).replace("\n", " ")[:140])
                return row
            self._last_call[spec.id] = self._clock()
            self._bump_usage(spec)
            used += 1
            row["latency_s"] = round(self._clock() - start, 2)
            if text.strip():
                row["status"] = "ok" if tokens == small else "ok_needs_more_tokens"
                row["note"] = text.strip().replace("\n", " ")[:60]
                if tokens == large:
                    row["note"] = f"EMPTY at {small} tokens, fine at {large}. Use bigger max_output_tokens. " + row["note"]
                return row
            if tokens == large:
                break
            extra = self._pace_wait(spec)
            if extra > 0:
                self._sleep(extra)
        row.update(status="empty", note=f"empty reply even at {large} tokens")
        return row

    # ---------- internals ----------
    def _get_backend(self):
        if self._backend is None:
            self._backend = GeminiBackend()
        return self._backend

    def _candidates(self, tier: str):
        """Yield models lazily, so state changes (quota hit, 404) apply to later candidates."""
        counts_cache = None
        for pool_name in self.fallback[tier]:
            for spec in self.pools[pool_name]:
                if spec.id in self._disabled:
                    continue
                if self._cooldown_until.get(spec.id, 0) > self._clock():
                    continue
                counts_cache = self._load_usage()["counts"]
                if counts_cache.get(spec.id, 0) >= int(spec.rpd * self.margin):
                    continue
                yield spec

    def _pace_wait(self, spec: ModelSpec) -> float:
        min_gap = 60.0 / max(spec.rpm * self.margin, 0.1)
        last = self._last_call.get(spec.id)
        return 0.0 if last is None else max(0.0, last + min_gap - self._clock())

    def _quota_day(self) -> str:
        return self._now().astimezone(self.tz).date().isoformat()

    def _load_usage(self) -> dict:
        today = self._quota_day()
        if self._usage_path.exists():
            try:
                data = json.loads(self._usage_path.read_text(encoding="utf-8"))
                if data.get("date") == today:
                    return data
            except json.JSONDecodeError:
                pass
        return {"date": today, "counts": {}}

    def _save_usage(self, data: dict) -> None:
        self._usage_path.write_text(json.dumps(data), encoding="utf-8")

    def _bump_usage(self, spec: ModelSpec) -> None:
        data = self._load_usage()
        data["counts"][spec.id] = data["counts"].get(spec.id, 0) + 1
        self._save_usage(data)

    def _mark_day_used(self, spec: ModelSpec) -> None:
        data = self._load_usage()
        data["counts"][spec.id] = max(data["counts"].get(spec.id, 0), spec.rpd)
        self._save_usage(data)

    def _log(self, r: LLMResponse) -> None:
        row = {
            "ts": self._now().isoformat(timespec="seconds"),
            "tier": r.tier,
            "model": r.model,
            "cached": r.cached,
            "latency_s": round(r.latency_s, 2),
            "prompt_tokens": r.prompt_tokens,
            "output_tokens": r.output_tokens,
        }
        with self._log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
