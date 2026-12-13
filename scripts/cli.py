"""AutoDS Agent command line (Week 1 version).

  python scripts/cli.py profile data.csv --target churn   profile a dataset, save results in runs/
  python scripts/cli.py sandbox-test                      check the Docker sandbox end to end
  python scripts/cli.py llm-models                        show model pools and today's usage
  python scripts/cli.py llm-test --tier workhorse         send ONE tiny request (uses 1 quota unit)

`run data.csv "goal"` arrives in Week 2 (baseline) and Week 3 (agent loop).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.llm import LLMClient, QuotaExhausted  # noqa: E402
from sandbox.runner import DEFAULT_IMAGE, docker_available, image_exists, run_code  # noqa: E402
from tools.profile_dataset import profile_file, summarize_for_llm  # noqa: E402


def new_run_dir(label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in label)
    d = ROOT / "runs" / f"{stamp}_{safe}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_profile(args) -> int:
    path = Path(args.file)
    prof = profile_file(path, args.target)
    run_dir = new_run_dir(path.stem)
    (run_dir / "profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    summary = summarize_for_llm(prof)
    (run_dir / "profile_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"\nSaved to {run_dir}")
    return 0


SANDBOX_CHECK = r'''
import sys, os, socket
print("python", sys.version.split()[0])
import pandas, sklearn, lightgbm, xgboost
print("libraries ok: pandas", pandas.__version__, "sklearn", sklearn.__version__)
try:
    socket.create_connection(("example.com", 443), timeout=3)
    print("NETWORK: reachable (BAD)")
except OSError:
    print("NETWORK: blocked (good)")
try:
    open("/work/x.txt", "w")
    print("WORK DIR: writable (BAD)")
except OSError:
    print("WORK DIR: read-only (good)")
with open("/output/hello.txt", "w") as f:
    f.write("written from inside the sandbox")
print("output folder: writable (good)")
'''


def cmd_sandbox_test(_args) -> int:
    if not docker_available():
        print("Docker is not running. Start Docker Desktop and wait for 'Engine running'.")
        return 1
    if not image_exists():
        print(f"Image '{DEFAULT_IMAGE}' not found. Build it once with:\n  docker build -t {DEFAULT_IMAGE} sandbox")
        return 1
    out = new_run_dir("sandbox-test") / "output"
    res = run_code(SANDBOX_CHECK, output_dir=out, timeout_s=120)
    print(res.stdout)
    if res.stderr.strip():
        print("stderr:", res.stderr)
    wrote = (out / "hello.txt").exists()
    ok = res.ok and "BAD" not in res.stdout and wrote
    print("SANDBOX CHECK:", "PASSED" if ok else "FAILED", f"({res.duration_s:.1f}s)")
    return 0 if ok else 1


def cmd_llm_models(_args) -> int:
    client = LLMClient()
    print(f"{'pool':<10} {'model':<24} {'used today':>10} {'daily limit':>12}")
    for pool, model, used, limit in client.model_table():
        print(f"{pool:<10} {model:<24} {used:>10} {limit:>12}")
    return 0


def cmd_llm_test(args) -> int:
    client = LLMClient()
    try:
        r = client.complete("Reply with exactly five words.", tier=args.tier, max_output_tokens=256)
    except QuotaExhausted as e:
        print("Quota problem:", e)
        return 1
    print(f"model={r.model} cached={r.cached} latency={r.latency_s:.1f}s")
    print(r.text)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="autods")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("file")
    p.add_argument("--target")
    p.set_defaults(fn=cmd_profile)
    sub.add_parser("sandbox-test").set_defaults(fn=cmd_sandbox_test)
    sub.add_parser("llm-models").set_defaults(fn=cmd_llm_models)
    t = sub.add_parser("llm-test")
    t.add_argument("--tier", default="workhorse", choices=["strong", "workhorse", "overflow"])
    t.set_defaults(fn=cmd_llm_test)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
