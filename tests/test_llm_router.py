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

    def generate(self, model_id, system, prompt, temperature, max_output_tokens):
        self.calls.append(model_id)
        outcomes = self.script.get(model_id)
        if outcomes:
            o = outcomes.pop(0)
            if isinstance(o, Exception):
                raise o
            return o, 10, 5
        return f"answer from {model_id}", 10, 5


def make_config(tmp_path, strong_rpd=2):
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

    def generate(self, model_id, system, prompt, temperature, max_output_tokens):
        self.tokens_seen.append((model_id, max_output_tokens))
        if max_output_tokens < self.need.get(model_id, 0):
            self.calls.append(model_id)
            return "", 10, 0
        return super().generate(model_id, system, prompt, temperature, max_output_tokens)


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
