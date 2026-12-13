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
