"""AutoDS Agent command line (Week 1 version).

  python scripts/cli.py profile data.csv --target churn   profile a dataset, save results in runs/
  python scripts/cli.py sandbox-test                      check the Docker sandbox end to end
  python scripts/cli.py llm-models                        show model pools and today's usage
  python scripts/cli.py llm-test --tier workhorse         send ONE tiny request (uses 1 quota unit)
  python scripts/cli.py llm-check [--pool strong]         one tiny request to EVERY model (about 7 quota units)
  python scripts/cli.py sandbox-ml-test data/telco.csv --target Churn [--drop col1,col2]
                                                          run a real ML job (3 models, 5-fold CV) inside the sandbox
  python scripts/cli.py damage data/titanic.csv --target survived [--level medium] [--seed 1]
                                                          plant known problems in a clean file and score the profiler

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

from agent.llm import LLMClient, MissingAPIKey, QuotaExhausted  # noqa: E402
from sandbox.runner import DEFAULT_IMAGE, docker_available, image_exists, run_code  # noqa: E402
from tools.damage_dataset import ALL_OPS, DEFAULT_OPS, LEVELS, damage, score_detection, write_damaged  # noqa: E402
from tools.profile_dataset import load_table, profile_dataframe, profile_file, summarize_for_llm  # noqa: E402
from tools.sandbox_ml_check import run_ml_check, suspicious_scores  # noqa: E402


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
    except MissingAPIKey as e:
        print(e)
        return 1
    print(f"model={r.model} cached={r.cached} latency={r.latency_s:.1f}s")
    print(r.text)
    return 0


def cmd_llm_check(args) -> int:
    client = LLMClient()
    pools = None if args.pool == "all" else [args.pool]
    n = sum(len(m) for p, m in client.pools.items() if not pools or p in pools)
    print(f"Sending one tiny request to each of {n} model(s). This uses about {n} requests of today's quota.\n")
    try:
        rows = client.health_check(pools)
    except MissingAPIKey as e:
        print(e)
        return 1
    print(f"{'pool':<10} {'model':<24} {'status':<22} {'latency':>8}  note")
    for r in rows:
        lat = f"{r['latency_s']}s" if r["latency_s"] is not None else "-"
        print(f"{r['pool']:<10} {r['model']:<24} {r['status']:<22} {lat:>8}  {r['note'][:70]}")
    bad = [r for r in rows if r["status"] not in ("ok", "ok_needs_more_tokens", "skipped")]
    slow = [r for r in rows if r["status"] == "ok_needs_more_tokens"]
    print()
    if slow:
        print("NOTE: these models returned an empty reply with a small token limit (thinking models). "
              "Always give them a generous max_output_tokens:", ", ".join(r["model"] for r in slow))
    if bad:
        print("PROBLEMS:", "; ".join(f"{r['model']} ({r['status']})" for r in bad))
        print("not_found -> fix the ID in configs/models.yaml (see client.models.list()); quota -> try again after the daily reset.")
    else:
        print("All checked models answered.")
    return 1 if bad else 0


def cmd_sandbox_ml_test(args) -> int:
    path = Path(args.file)
    out = new_run_dir(f"mlcheck-{path.stem}") / "output"
    drop = [c.strip() for c in args.drop.split(",")] if args.drop else None
    print(f"Running 3 models with {args.folds}-fold cross-validation inside the sandbox (memory limit {args.memory}) ...")
    r = run_ml_check(path, args.target, out, memory=args.memory, cpus=args.cpus, timeout_s=args.timeout, n_splits=args.folds, drop=drop)
    if r.get("error") and "result" not in r:
        print(r["error"])
        return 1
    res = r["result"]
    if not r["ok"] or not res or "error" in res:
        print("FAILED.", "Killed (out of memory): raise --memory." if r["killed_out_of_memory"] else "",
              "Timed out: raise --timeout." if r["timed_out"] else "")
        if res and "error" in res:
            print(res)
        print(r["stderr_tail"])
        return 1
    print(f"\ntask: {res['task']}   rows: {res['rows_used']}   features: {res['features_numeric']} numeric, {res['features_categorical']} categorical")
    if res.get("classes"):
        print("classes:", res["classes"])
    print("dropped automatically:", res["dropped_columns"] or "none", "  dropped by you:", res["dropped_by_user"] or "none")
    metrics = ["roc_auc", "f1", "recall", "accuracy"] if res["task"] == "classification" and len(res["classes"]) == 2 else (
        ["accuracy", "f1_macro"] if res["task"] == "classification" else ["r2", "rmse", "mae"])
    print(f"\n{'model':<16}" + "".join(f"{m:>10}" for m in metrics) + f"{'seconds':>10}")
    for name, row in res["models"].items():
        print(f"{name:<16}" + "".join(f"{row[m]['mean']:>10}" for m in metrics) + f"{row['seconds']:>10}")
    print(f"\npeak memory: {res['peak_memory_mb']} MB (limit {r['memory_limit']})   job time: {res['total_seconds']}s   wall time incl. container start: {r['wall_seconds']}s")
    print("versions:", res["versions"])
    sus = suspicious_scores(res)
    if sus:
        print("\nSUSPICIOUS: near-perfect score (" + ", ".join(sus) + "). A column probably gives the answer away. "
              "Run `profile` and look for 'possible LEAK', then rerun with --drop <column>.")
    print(f"\nSaved metrics.json in {out}")
    return 0


def _describe_injected(inj: dict) -> list[str]:
    names = {"numeric_as_text": "numbers stored as text", "inconsistent_labels": "inconsistent labels", "typos": "typos",
             "outliers": "extreme values", "mixed_dates": "mixed date formats", "missing": "blank cells",
             "placeholders": "placeholder tokens (N/A, -, ?)", "duplicates": "duplicate rows added"}
    lines = []
    for k, v in inj.items():
        if k in names:
            cols = f" in {v['columns']}" if v.get("columns") and k != "missing" else ""
            amount = v.get("cells", v.get("rows"))
            lines.append(f"{names[k]}: {amount}{cols}")
        elif k == "leaks":
            lines += [f"LEAK column '{x['column']}' ({x['kind']} the target)" for x in v]
        elif k == "constant_column":
            lines.append(f"constant column: {v}")
        elif k == "id_column":
            lines.append(f"ID column: {v}")
    return lines


def cmd_damage(args) -> int:
    path = Path(args.file)
    df, _meta = load_table(path)
    ops = ALL_OPS if args.ops == "all" else (DEFAULT_OPS if not args.ops else [o.strip() for o in args.ops.split(",")])
    dd, log = damage(df, args.target, ops=ops, level=args.level, seed=args.seed)
    out = Path(args.out) if args.out else ROOT / "data" / "damaged" / f"{path.stem}_{args.level}_s{args.seed}.csv"
    write_damaged(dd, log, out)
    print(f"Planted problems ({args.level}, seed {args.seed}); rows {log['rows_before']} -> {log['rows_after']}:")
    for line in _describe_injected(log["injected"]):
        print("  -", line)
    if log["ops_skipped"]:
        print("  skipped:", log["ops_skipped"])
    prof = profile_dataframe(dd, args.target)
    sc = score_detection(prof, log, profile_dataframe(df, args.target))
    print(f"\nProfiler detection: {sc['detected']} of {sc['total']} planted problems found ({sc['rate']})")
    for it in sc["items"]:
        print(f"  [{'x' if it['detected'] else ' '}] {it['problem']:<38} {it['column']}")
    if sc["not_scored"]:
        print("not scored (the profiler cannot see these; the Planner/Coder must):", sc["not_scored"])
    print(f"\nSaved: {out}  and  {out.with_suffix('.damage_log.json')}")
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
    c = sub.add_parser("llm-check")
    c.add_argument("--pool", default="all", choices=["all", "strong", "workhorse", "overflow"])
    c.set_defaults(fn=cmd_llm_check)
    m = sub.add_parser("sandbox-ml-test")
    m.add_argument("file")
    m.add_argument("--target", required=True)
    m.add_argument("--drop", help="comma-separated columns to drop before modelling")
    m.add_argument("--memory", default="2g")
    m.add_argument("--cpus", type=float, default=2.0)
    m.add_argument("--timeout", type=int, default=900)
    m.add_argument("--folds", type=int, default=5)
    m.set_defaults(fn=cmd_sandbox_ml_test)
    dm = sub.add_parser("damage")
    dm.add_argument("file")
    dm.add_argument("--target", required=True)
    dm.add_argument("--level", default="medium", choices=list(LEVELS))
    dm.add_argument("--seed", type=int, default=0)
    dm.add_argument("--ops", help="comma-separated ops, or 'all' (adds id_column). Default: " + ",".join(DEFAULT_OPS))
    dm.add_argument("--out")
    dm.set_defaults(fn=cmd_damage)
    t = sub.add_parser("llm-test")
    t.add_argument("--tier", default="workhorse", choices=["strong", "workhorse", "overflow"])
    t.set_defaults(fn=cmd_llm_test)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
