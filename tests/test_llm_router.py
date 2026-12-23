import datetime as dt
from zoneinfo import ZoneInfo

import pytest
import yaml

from agent.llm import LLMClient, QuotaExhausted, ReplayMiss

PT = ZoneInfo("America/Los_Angeles")


class FakeBackend:
    """Stands in for Gemini. `script` maps model id -> list of outcomes (text or Exception)."""

    def __init__(self, script=None):
        self.script = script or {}
        self.calls = []
        self.seen = []          # (model, max_output_tokens, timeout_s) for every call

    def generate(self, model_id, system, prompt, temperature, max_output_tokens, timeout_s=None):
        self.calls.append(model_id)
        self.seen.append((model_id, max_output_tokens, timeout_s))
        outcomes = self.script.get(model_id)
        if outcomes:
            o = outcomes.pop(0)
            if isinstance(o, Exception):
                raise o
            return o, 10, 5
        return f"answer from {model_id}", 10, 5


def make_config(tmp_path, strong_rpd=2, extra=None):
    cfg = {
        "quota_timezone": "America/Los_Angeles",
        "safety_margin": 1.0,
        "max_wait_s": 30,
        "pools": {
            "strong": [{"id": "S1", "rpm": 5, "tpm": 250000, "rpd": strong_rpd},
                       {"id": "S2", "rpm": 5, "tpm": 250000, "rpd": strong_rpd}],
            "workhorse": [{"id": "W1", "rpm": 15, "tpm": 250000, "rpd": 500}],
            "overflow": [{"id": "G1", "rpm": 30, "tpm": 16000, "rpd": 14400}],
        },
        "fallback": {"strong": ["strong", "workhorse"], "workhorse": ["workhorse", "overflow"], "overflow": ["overflow"]},
    }
    cfg.update(extra or {})
    p = tmp_path / "models.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def client(tmp_path, backend, clock=None, now=None, **kw):
    clock = clock or Clock()
    return LLMClient(
        config_path=make_config(tmp_path, **kw), cache_dir=tmp_path / "cache", backend=backend,
        clock=clock, sleep=clock.sleep, now=now,
    ), clock


def test_cache_hit_costs_nothing(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be)
    a = c.complete("hello", tier="workhorse")
    b = c.complete("hello", tier="workhorse")
    assert not a.cached and b.cached
    assert be.calls == ["W1"]
    assert c.usage_today()["W1"] == 1


def test_replay_mode_never_calls_api(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be)
    c.complete("hello", tier="workhorse")
    replay = LLMClient(config_path=make_config(tmp_path), cache_dir=tmp_path / "cache", backend=be, mode="replay")
    assert replay.complete("hello", tier="workhorse").cached
    with pytest.raises(ReplayMiss):
        replay.complete("never asked before", tier="workhorse")
    assert be.calls == ["W1"]


def test_rpm_pacing_sleeps_between_calls(tmp_path):
    c, clock = client(tmp_path, FakeBackend())
    c.complete("one", tier="strong")
    c.complete("two", tier="strong")   # S1 was just used; S1 needs 12s gap at 5 RPM, S2 is free, so rotation is not needed
    # first call used S1; second call still prefers S1 (first in pool) and must wait ~12s
    assert any(abs(s - 12.0) < 0.5 for s in clock.slept)


def test_daily_limit_rotates_then_falls_back_to_next_pool(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be, strong_rpd=1)
    used = [c.complete(f"q{i}", tier="strong").model for i in range(3)]
    assert used == ["S1", "S2", "W1"]          # S1 used up, S2 used up, then the workhorse pool


def test_usage_persists_across_restarts(tmp_path):
    c1, _ = client(tmp_path, FakeBackend(), strong_rpd=1)
    c1.complete("a", tier="strong")
    c2, _ = client(tmp_path, FakeBackend(), strong_rpd=1)
    assert c2.complete("b", tier="strong").model == "S2"


def test_usage_resets_on_new_pacific_day(tmp_path):
    day1 = dt.datetime(2026, 12, 12, 20, 0, tzinfo=PT)
    state = {"now": day1}
    c, _ = client(tmp_path, FakeBackend(), now=lambda: state["now"], strong_rpd=1)
    c.complete("a", tier="strong")
    assert c.usage_today()["S1"] == 1
    state["now"] = dt.datetime(2026, 12, 13, 0, 5, tzinfo=PT)
    assert c.usage_today() == {}


def test_429_moves_to_next_model(tmp_path):
    be = FakeBackend({"S1": [RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")]})
    c, _ = client(tmp_path, be)
    r = c.complete("x", tier="strong")
    assert r.model == "S2"


def test_daily_429_marks_model_used_up(tmp_path):
    be = FakeBackend({"S1": [RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded for requests per day")]})
    c, _ = client(tmp_path, be)
    c.complete("x", tier="strong")
    assert c.usage_today()["S1"] >= 2


def test_unknown_model_id_is_skipped_not_fatal(tmp_path):
    be = FakeBackend({"S1": [RuntimeError("404 NOT_FOUND: model not found")]})
    c, _ = client(tmp_path, be)
    assert c.complete("x", tier="strong").model == "S2"
    assert c.complete("y", tier="strong").model == "S2"   # S1 stays disabled for the session


def test_large_prompt_skips_small_tpm_model(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be)
    big = "word " * 20000   # ~25k tokens, more than G1's 16K TPM
    with pytest.raises(QuotaExhausted):
        c.complete(big, tier="overflow", max_output_tokens=100)
    assert be.calls == []


def test_everything_used_up_raises_clear_error(tmp_path):
    # Strong pool has zero quota; the workhorse model answers "429 per day", so nothing is left.
    be = FakeBackend({"W1": [RuntimeError("429 RESOURCE_EXHAUSTED: requests per day")]})
    c, _ = client(tmp_path, be, strong_rpd=0)
    with pytest.raises(QuotaExhausted) as e:
        c.complete("x", tier="strong")
    assert "midnight Pacific" in str(e.value)


def test_transient_error_retries_once(tmp_path):
    be = FakeBackend({"W1": [RuntimeError("503 UNAVAILABLE")]})
    c, clock = client(tmp_path, be)
    r = c.complete("x", tier="workhorse")
    assert r.model == "W1" and be.calls == ["W1", "W1"]
    assert 2.0 in clock.slept


# ---------- empty replies (thinking models that use up the token budget) ----------
class TokenSensitiveBackend(FakeBackend):
    """Returns an empty reply when max_output_tokens is below `need` for the listed models."""

    def __init__(self, need=None, script=None):
        super().__init__(script)
        self.need = need or {}
        self.tokens_seen = []

    def generate(self, model_id, system, prompt, temperature, max_output_tokens, timeout_s=None):
        self.tokens_seen.append((model_id, max_output_tokens))
        if max_output_tokens < self.need.get(model_id, 0):
            self.calls.append(model_id)
            self.seen.append((model_id, max_output_tokens, timeout_s))
            return "", 10, 0
        return super().generate(model_id, system, prompt, temperature, max_output_tokens, timeout_s)


def test_empty_reply_retries_once_with_double_the_tokens(tmp_path):
    be = TokenSensitiveBackend(need={"W1": 1000})
    c, _ = client(tmp_path, be)
    r = c.complete("x", tier="workhorse", max_output_tokens=512)
    assert r.model == "W1" and r.text.startswith("answer from W1")
    assert [t for m, t in be.tokens_seen if m == "W1"] == [512, 1024]
    assert c.usage_today()["W1"] == 2          # both calls count against the quota


def test_empty_reply_is_never_cached_and_falls_through(tmp_path):
    be = TokenSensitiveBackend(need={"W1": 10**9, "G1": 10**9})
    c, _ = client(tmp_path, be)
    with pytest.raises(QuotaExhausted) as e:
        c.complete("y", tier="workhorse", max_output_tokens=256)
    assert "empty response" in str(e.value)
    assert not list((tmp_path / "cache" / "llm").glob("*.json"))


def test_empty_reply_counts_against_quota(tmp_path):
    be = TokenSensitiveBackend(need={"W1": 10**9, "G1": 10**9})
    c, _ = client(tmp_path, be)
    with pytest.raises(QuotaExhausted):
        c.complete("y", tier="workhorse", max_output_tokens=256)
    assert c.usage_today()["W1"] >= 1   # the call really happened


# ---------- health check ----------
def test_health_check_reports_every_model(tmp_path):
    be = FakeBackend({
        "S1": [RuntimeError("404 NOT_FOUND: model not found")],
        "S2": [RuntimeError("429 RESOURCE_EXHAUSTED: rate limit")],
    })
    c, _ = client(tmp_path, be)
    rows = {r["model"]: r for r in c.health_check()}
    assert rows["S1"]["status"] == "not_found"
    assert rows["S2"]["status"] == "quota"
    assert rows["W1"]["status"] == "ok" and rows["W1"]["latency_s"] is not None
    assert rows["G1"]["status"] == "ok"
    assert len(rows) == 4


def test_health_check_detects_models_that_need_more_tokens(tmp_path):
    be = TokenSensitiveBackend(need={"S1": 500})
    c, _ = client(tmp_path, be)
    rows = {r["model"]: r for r in c.health_check(pools=["strong"], small_tokens=128, large_tokens=1024)}
    assert rows["S1"]["status"] == "ok_needs_more_tokens"
    assert "EMPTY at 128" in rows["S1"]["note"]
    assert rows["S2"]["status"] == "ok"
    assert c.usage_today()["S1"] == 2   # two real calls were spent on S1
    assert c.usage_today()["S2"] == 1


def test_health_check_skips_models_whose_daily_quota_is_used(tmp_path):
    c, _ = client(tmp_path, FakeBackend(), strong_rpd=1)
    c.complete("a", tier="strong")                      # uses S1's single daily request
    rows = {r["model"]: r for r in c.health_check(pools=["strong"])}
    assert rows["S1"]["status"] == "skipped"
    assert rows["S2"]["status"] == "ok"


# ---------- a missing API key must never look like "model not found" ----------
from agent.llm import MissingAPIKey, _classify_error


def test_missing_key_is_not_classified_as_model_not_found():
    assert _classify_error(MissingAPIKey("GEMINI_API_KEY not found. Put it in .env")) == "fatal"
    assert _classify_error(RuntimeError("API key not found")) != "notfound"
    assert _classify_error(RuntimeError("models/x is not found for API version v1beta")) == "notfound"


def test_missing_key_stops_the_router_and_disables_nothing(tmp_path):
    class NoKeyBackend:
        def generate(self, *a, **k):
            raise MissingAPIKey("GEMINI_API_KEY not found")

    c, _ = client(tmp_path, NoKeyBackend())
    with pytest.raises(MissingAPIKey):
        c.complete("x", tier="workhorse")
    assert c._disabled == set()
    assert c.usage_today() == {}


def test_health_check_raises_once_when_the_key_is_missing(tmp_path):
    class Boom(LLMClient):
        def _get_backend(self):
            raise MissingAPIKey("GEMINI_API_KEY not found")

    c = Boom(config_path=make_config(tmp_path), cache_dir=tmp_path / "cache")
    with pytest.raises(MissingAPIKey):
        c.health_check()


# ================= Week 3 router patch: per-call timeout and minimum output tokens =================
import json as _json  # noqa: E402

from agent.llm import summarize_calls  # noqa: E402

TIMEOUT_CFG = {"timeouts_s": {"strong": 90, "workhorse": 45}, "min_output_tokens": {"strong": 1024, "overflow": 1024},
               "timeout_cooldown_s": 120}


def read_log(tmp_path):
    return [_json.loads(x) for x in (tmp_path / "cache" / "calls.jsonl").read_text().splitlines()]


def test_pool_defaults_apply_and_model_level_values_override_them(tmp_path):
    c, _ = client(tmp_path, FakeBackend(), extra=TIMEOUT_CFG)
    s1, w1, g1 = c.pools["strong"][0], c.pools["workhorse"][0], c.pools["overflow"][0]
    assert (s1.timeout_s, s1.min_output_tokens) == (90, 1024)
    assert (w1.timeout_s, w1.min_output_tokens) == (45, 0)
    assert (g1.timeout_s, g1.min_output_tokens) == (None, 1024)               # no timeout configured for overflow
    (tmp_path / "o").mkdir()
    cfg_path = make_config(tmp_path / "o", extra=TIMEOUT_CFG)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["pools"]["strong"][0].update(timeout_s=7, min_output_tokens=2048)      # per-model override
    cfg_path.write_text(yaml.safe_dump(cfg))
    c2 = LLMClient(config_path=cfg_path, cache_dir=tmp_path / "o" / "cache", backend=FakeBackend())
    assert (c2.pools["strong"][0].timeout_s, c2.pools["strong"][0].min_output_tokens) == (7, 2048)
    assert (c2.pools["strong"][1].timeout_s, c2.pools["strong"][1].min_output_tokens) == (90, 1024)


def test_the_timeout_value_reaches_the_backend(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    c.complete("x", tier="strong")
    c.complete("y", tier="workhorse")
    assert be.seen[0][0] == "S1" and be.seen[0][2] == 90
    assert be.seen[1][0] == "W1" and be.seen[1][2] == 45


def test_timeouts_are_recognised_and_other_errors_are_not_mistaken_for_them():
    class ReadTimeout(Exception):
        pass

    assert _classify_error(TimeoutError()) == "timeout"
    assert _classify_error(ReadTimeout("read operation")) == "timeout"
    assert _classify_error(RuntimeError("Request timed out")) == "timeout"
    assert _classify_error(RuntimeError("504 DEADLINE_EXCEEDED")) == "timeout"
    assert _classify_error(RuntimeError("503 UNAVAILABLE: high demand")) == "transient"
    assert _classify_error(RuntimeError("429 RESOURCE_EXHAUSTED")) == "quota"
    assert _classify_error(RuntimeError("404 NOT_FOUND")) == "notfound"


def test_a_timeout_moves_on_without_retrying_counts_as_used_and_gives_a_cooldown(tmp_path):
    be = FakeBackend({"S1": [TimeoutError("timed out")]})
    c, clock = client(tmp_path, be, extra=TIMEOUT_CFG, strong_rpd=3)
    r1 = c.complete("one", tier="strong")
    assert r1.model == "S2" and be.calls == ["S1", "S2"]                       # S1 was not retried
    assert c.usage_today()["S1"] == 1                                           # the timed-out call is counted
    r2 = c.complete("two", tier="strong")
    assert r2.model == "S2" and be.calls == ["S1", "S2", "S2"]                  # S1 is on cooldown
    clock.t += 200                                                               # cooldown (120 s) is over
    r3 = c.complete("three", tier="strong")
    assert r3.model == "S1"
    statuses = [(r["model"], r["status"]) for r in read_log(tmp_path)]
    assert ("S1", "timeout") in statuses and ("S2", "ok") in statuses and ("S1", "ok") in statuses


def test_when_every_model_times_out_the_error_says_so(tmp_path):
    be = FakeBackend({m: [TimeoutError("timed out")] for m in ("S1", "S2", "W1", "G1")})
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    with pytest.raises(QuotaExhausted) as e:
        c.complete("x", tier="strong")
    assert "S1: timeout after 90s" in str(e.value) and "W1: timeout after 45s" in str(e.value)


def test_minimum_tokens_raise_small_requests_but_never_lower_big_ones(tmp_path):
    be = FakeBackend()
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    c.complete("small", tier="strong", max_output_tokens=256)
    c.complete("big", tier="strong", max_output_tokens=4096)
    c.complete("workhorse has no minimum", tier="workhorse", max_output_tokens=256)
    assert [t for _m, t, _to in be.seen] == [1024, 4096, 256]


def test_the_tpm_check_uses_the_raised_minimum(tmp_path):
    prompt = "x" * (4 * 15500)                                                   # about 15,500 prompt tokens; Gemma TPM is 16,000
    be = FakeBackend()
    (tmp_path / "a").mkdir()
    plain, _ = client(tmp_path / "a", be)
    assert plain.complete(prompt, tier="overflow", max_output_tokens=100).model == "G1"      # 15,600 fits
    be2 = FakeBackend()
    (tmp_path / "b").mkdir()
    raised, _ = client(tmp_path / "b", be2, extra=TIMEOUT_CFG)
    with pytest.raises(QuotaExhausted):
        raised.complete(prompt, tier="overflow", max_output_tokens=100)                      # 16,524 does not
    assert be2.calls == []


def test_the_empty_reply_retry_starts_from_the_minimum(tmp_path):
    be = TokenSensitiveBackend(need={"W1": 1500})
    c, _ = client(tmp_path, be, extra={"min_output_tokens": {"workhorse": 1024}})
    r = c.complete("x", tier="workhorse", max_output_tokens=128)
    assert r.model == "W1" and [t for m, t in be.tokens_seen if m == "W1"] == [1024, 2048]


def test_health_check_reports_timeouts_with_the_limit_and_counts_them(tmp_path):
    be = FakeBackend({"S1": [TimeoutError("timed out")]})
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    rows = {r["model"]: r for r in c.health_check(pools=["strong"])}
    assert rows["S1"]["status"] == "timeout" and "limit 90s" in rows["S1"]["note"]
    assert rows["S2"]["status"] == "ok" and c.usage_today()["S1"] == 1
    assert {r["tier"] for r in read_log(tmp_path)} == {"check"}


def test_health_check_says_when_the_minimum_already_covers_an_empty_reply(tmp_path):
    be = TokenSensitiveBackend(need={"S1": 500})
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    row = {r["model"]: r for r in c.health_check(pools=["strong"], small_tokens=128, large_tokens=1024)}["S1"]
    assert row["status"] == "ok_needs_more_tokens" and "covered: min_output_tokens=1024" in row["note"]


def test_stats_summarise_latencies_and_failures_per_model(tmp_path):
    log = tmp_path / "calls.jsonl"
    lines = [{"model": "A", "status": "ok", "latency_s": s, "cached": False} for s in (1, 2, 3, 4, 100)]
    lines += [{"model": "A", "status": "timeout", "latency_s": 90.0, "cached": False},
              {"model": "A", "status": "ok", "latency_s": 0.0, "cached": True},                 # cache hit: ignored
              {"model": "A", "status": "transient_retry", "latency_s": 1.0, "cached": False},   # retry noise: ignored
              {"model": "B", "latency_s": 2.5, "cached": False}]                                # old line without a status
    log.write_text("\n".join(_json.dumps(x) for x in lines) + "\nnot json\n")
    rows = {r["model"]: r for r in summarize_calls(log)}
    assert rows["A"]["calls"] == 6 and rows["A"]["statuses"] == {"ok": 5, "timeout": 1}
    assert rows["A"]["median_s"] == 3 and rows["A"]["p95_s"] == 100 and rows["A"]["max_s"] == 100
    assert rows["B"]["calls"] == 1 and rows["B"]["statuses"] == {"ok": 1}
    assert summarize_calls(tmp_path / "missing.jsonl") == []


def test_failures_and_successes_both_appear_in_the_client_stats(tmp_path):
    be = FakeBackend({"S1": [TimeoutError("timed out")]})
    c, _ = client(tmp_path, be, extra=TIMEOUT_CFG)
    c.complete("x", tier="strong")
    rows = {r["model"]: r for r in c.stats()}
    assert rows["S1"]["statuses"] == {"timeout": 1} and rows["S2"]["statuses"] == {"ok": 1}


def test_dropped_connection_is_transient_not_fatal():
    from agent.llm import _classify_error
    exc = Exception("Server disconnected without sending a response.")
    assert _classify_error(exc) == "transient"
