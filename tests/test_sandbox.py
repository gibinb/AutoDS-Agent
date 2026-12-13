import subprocess

import pytest

from sandbox import runner
from sandbox.runner import docker_available, image_exists, run_code


# ---------- runs anywhere (Docker is faked) ----------
def test_command_has_all_safety_flags(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    data = tmp_path / "data"
    data.mkdir()
    res = run_code("print(1)", output_dir=tmp_path / "out", data_dir=data, memory="1g")
    cmd = " ".join(seen["cmd"])
    assert res.ok
    for flag in ("--network none", "--memory 1g", "--memory-swap 1g", "--read-only", "--cap-drop ALL",
                 "--pids-limit", "no-new-privileges"):
        assert flag in cmd
    assert "target=/data,readonly" in cmd
    assert "target=/work,readonly" in cmd


def test_timeout_kills_container_by_name(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd, 1, output=b"partial", stderr=None)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    res = run_code("while True: pass", output_dir=tmp_path / "out", timeout_s=1)
    assert res.timed_out and not res.ok and "partial" in res.stdout
    assert any(c[:2] == ["docker", "kill"] for c in calls)


def test_long_logs_are_truncated_keeping_the_end():
    text = "a" * 1000 + "THE_REAL_ERROR"
    cut = runner._truncate(text, 300)
    assert len(cut) < 400 and cut.endswith("THE_REAL_ERROR")


# ---------- need Docker + built image (your six manual tests, automated) ----------
needs_docker = pytest.mark.skipif(
    not (docker_available() and image_exists()), reason="Docker not running or autods-sandbox image not built"
)


@pytest.mark.docker
@needs_docker
def test_hello(tmp_path):
    r = run_code("print('sandbox ok')", output_dir=tmp_path / "out")
    assert r.ok and "sandbox ok" in r.stdout


@pytest.mark.docker
@needs_docker
def test_no_network(tmp_path):
    code = "import urllib.request\nurllib.request.urlopen('https://example.com', timeout=3)"
    r = run_code(code, output_dir=tmp_path / "out")
    assert not r.ok and "resolution" in r.stderr.lower() or "unreachable" in r.stderr.lower()


@pytest.mark.docker
@needs_docker
def test_data_is_read_only_and_readable(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "t.csv").write_text("a,b\n1,2\n")
    code = "print(open('/data/t.csv').read())\ntry:\n    open('/data/x','w')\nexcept OSError as e:\n    print('RO', e.errno)"
    r = run_code(code, output_dir=tmp_path / "out", data_dir=data)
    assert "a,b" in r.stdout and "RO" in r.stdout


@pytest.mark.docker
@needs_docker
def test_output_dir_is_writable(tmp_path):
    out = tmp_path / "out"
    r = run_code("open('/output/r.txt','w').write('hi')", output_dir=out)
    assert r.ok and (out / "r.txt").read_text() == "hi"


@pytest.mark.docker
@needs_docker
def test_memory_cap_kills_runaway_code(tmp_path):
    r = run_code("x = 'a' * 10**9", output_dir=tmp_path / "out", memory="200m")
    assert r.killed


@pytest.mark.docker
@needs_docker
def test_timeout_stops_infinite_loop(tmp_path):
    r = run_code("while True: pass", output_dir=tmp_path / "out", timeout_s=5)
    assert r.timed_out
