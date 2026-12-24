"""AutoDS Agent command line (Week 1 version).

  python scripts/cli.py profile data.csv --target churn   profile a dataset, save results in runs/
  python scripts/cli.py sandbox-test                      check the Docker sandbox end to end
  python scripts/cli.py llm-models                        show model pools and today's usage
  python scripts/cli.py llm-test --tier workhorse [--fresh]  send ONE tiny request (uses 1 quota unit; --fresh skips the cache)
  python scripts/cli.py llm-check [--pool strong]         one tiny request to EVERY model (about 7 quota units)
  python scripts/cli.py llm-stats                         latency, timeouts and failures per model, from .cache/calls.jsonl
  python scripts/cli.py sandbox-ml-test data/telco.csv --target Churn [--drop col1,col2]
                                                          run a real ML job (3 models, 5-fold CV) inside the sandbox
  python scripts/cli.py damage data/titanic.csv --target survived [--level medium] [--seed 1]
                                                          plant known problems in a clean file and score the profiler

  python scripts/cli.py run data/telco.csv "predict churn" --target Churn [--final] [--drop-leaks] [--drop a,b]
                                                          WEEK 2: baseline run (split, locked holdout, 3 models in the sandbox, MLflow)

The agent loop that reads the goal and beats the baseline arrives in Weeks 3 and 4.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.graph import run_agent  # noqa: E402
from agent.llm import LLMClient, MissingAPIKey, QuotaExhausted, ReplayMiss  # noqa: E402
from agent.plan import save_plan  # noqa: E402
from agent.planner import PlanFailed, approve_plan, make_plan  # noqa: E402
from agent.state import RunPaths, load_state, save_state  # noqa: E402
from sandbox.runner import DEFAULT_IMAGE, docker_available, image_exists, run_code  # noqa: E402
from tools.baseline import format_results, run_baseline  # noqa: E402
from tools.damage_dataset import ALL_OPS, DEFAULT_OPS, LEVELS, damage, score_detection, write_damaged  # noqa: E402
from tools.profile_dataset import load_table, profile_dataframe, profile_file, summarize_for_llm  # noqa: E402
from tools.sandbox_ml_check import run_ml_check, suspicious_scores  # noqa: E402


def _mb(x) -> str:
    return "n/a" if x is None else f"{x} MB"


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
    used = client.usage_today()
    print(f"{'pool':<10} {'model':<24} {'used today':>10} {'daily limit':>12} {'timeout':>8} {'min tokens':>11}")
    for pool, specs in client.pools.items():
        for sp in specs:
            to = f"{sp.timeout_s:g}s" if sp.timeout_s else "none"
            print(f"{pool:<10} {sp.id:<24} {used.get(sp.id, 0):>10} {sp.rpd:>12} {to:>8} {sp.min_output_tokens:>11}")
    return 0


def cmd_llm_stats(_args) -> int:
    client = LLMClient()
    rows = client.stats()
    if not rows:
        print("No calls logged yet (.cache/calls.jsonl). Run `llm-check` or `llm-test`, or use the agent, then try again.")
        return 0
    limits = {sp.id: sp.timeout_s for specs in client.pools.values() for sp in specs}
    print(f"{'model':<24} {'calls':>5} {'ok':>4} {'median':>8} {'p95':>8} {'max':>8} {'limit':>7} {'suggest':>8}  other outcomes")
    for r in rows:
        st = r["statuses"]
        ok = st.get("ok", 0)
        other = ", ".join(f"{k}={v}" for k, v in sorted(st.items()) if k != "ok") or "-"
        med = f"{r['median_s']}s" if "median_s" in r else "-"
        p95 = f"{r['p95_s']}s" if "p95_s" in r else "-"
        mx = f"{r['max_s']}s" if "max_s" in r else "-"
        lim = limits.get(r["model"])
        sug = f"{max(20, round(1.5 * r['p95_s']))}s" if ("p95_s" in r and ok >= 10) else "-"      # too few calls: the p95 is just the slowest call
        print(f"{r['model']:<24} {r['calls']:>5} {ok:>4} {med:>8} {p95:>8} {mx:>8} {(f'{lim:g}s' if lim else 'none'):>7} {sug:>8}  {other}")
    print("\nsuggest = about 1.5 x the p95 latency of successful calls (at least 20 s), shown only after 10 successful calls. Change `timeouts_s` in configs/models.yaml "
          "only for models with at least 10 successful calls (shown as '-' before that); a few slow outliers are exactly what the limit is for.")
    return 0


def cmd_llm_test(args) -> int:
    client = LLMClient()
    try:
        r = client.complete("Reply with exactly five words.", tier=args.tier, max_output_tokens=256, use_cache=not args.fresh)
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
    print(f"\npeak memory: {_mb(res['peak_memory_mb'])} (limit {r['memory_limit']})   job time: {res['total_seconds']}s   wall time incl. container start: {r['wall_seconds']}s")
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


def cmd_run(args) -> int:
    drop = [c.strip() for c in args.drop.split(",")] if args.drop else None
    print(f"Baseline run on {args.file} (target: {args.target}, {args.folds}-fold CV on the dev rows, holdout {int(args.holdout * 100)}% locked) ...")
    if args.goal:
        print(f"Goal noted: {args.goal!r}  (the Planner will use it from Week 3; the baseline does not need it)")
    s = run_baseline(args.file, args.target, goal=args.goal or "", drop=drop, drop_leaks=args.drop_leaks, final=args.final,
                     seed=args.seed, folds=args.folds, holdout_frac=args.holdout, memory=args.memory, cpus=args.cpus,
                     timeout_s=args.timeout, mlflow_log=not args.no_mlflow)
    if not s.get("ok"):
        print("\nSTOPPED:", s.get("error"))
        if s.get("stderr_tail"):
            print(s["stderr_tail"])
        if s.get("run_dir"):
            print("Run folder (kept for inspection):", s["run_dir"])
        return 1
    res = s["result"]
    print(f"\nrun folder: {s['run_dir']}")
    print(f"task: {s['task']}   rows: {res['rows_total']} -> dev {res['rows_dev']} + holdout {res['rows_holdout']} (locked)"
          + (f"   excluded (missing target): {res['rows_excluded_missing_target']}" if res["rows_excluded_missing_target"] else ""))
    if s["profile_warnings"]:
        print("\nprofile warnings (first 8):")
        for w in s["profile_warnings"][:8]:
            print("  -", w[:170])
    print(f"\nfeatures: {res['features_numeric']} numeric, {res['features_categorical']} categorical"
          + (f" (whole-number codes treated as categories: {res['coded_categorical']})" if res["coded_categorical"] else ""))
    if res["numeric_as_text"]:
        print("numbers stored as text, converted:", res["numeric_as_text"])
    print("dropped automatically:", res["dropped_columns"] or "none", "  dropped by you or --drop-leaks:", res["dropped_by_user"] or "none")
    print(f"\n{res['cv_folds']}-fold cross-validation on the dev rows (mean):")
    for line in format_results(res):
        print(line)
    b = res["baseline"]
    print(f"\nBASELINE TO BEAT: {b['model']}  {b['metric']} = {b['mean']} (+/- {b['std']})")
    if res["holdout"]:
        h = res["holdout"]
        print(f"HOLDOUT (evaluated once, now locked): {h['model']} {h['metrics']}   gap vs CV on {b['metric']}: {h['gap_vs_cv']:+}")
    else:
        print("holdout: not evaluated (it stays locked until the final run; use --final once at the very end)")
    if s["suspicious"]:
        print("\nSUSPICIOUS: near-perfect score (" + ", ".join(s["suspicious"]) + "). A column probably gives the answer away."
              + (f" Profile suspects: {s['possible_leaks']}. Rerun with --drop-leaks or --drop <column>." if s["possible_leaks"] else ""))
    print(f"\npeak memory {_mb(res['peak_memory_mb'])} (limit {s['memory_limit']}), job {res['total_seconds']}s, wall {s['wall_seconds']}s")
    if s.get("mlflow"):
        print("MLflow:", s["mlflow"]["mlflow_run_id"], "   view with:", s["mlflow"]["ui_command"])
    elif s.get("mlflow_error"):
        print("MLflow logging skipped:", s["mlflow_error"], "(install it with: pip install mlflow)")
    return 0


def cmd_plan(args) -> int:
    print("Running the baseline first (no LLM) ...")
    s = run_baseline(args.file, args.target, goal=args.goal, mlflow_log=False, drop_leaks=True)
    if not s.get("ok"):
        print("STOPPED:", s.get("error"))
        return 1
    res, paths = s["result"], RunPaths(Path(s["run_dir"]))
    columns = list(load_table(paths.input_csv, nrows=1)[0].columns)
    n_classes = len(res["classes"] or [])
    b = res["baseline"]
    print(f"Baseline to beat: {b['model']} {b['metric']} = {b['mean']}")
    print("Asking the Planner (strong tier; can take a minute or two) ...\n")
    try:
        plan, model, calls = make_plan(LLMClient(), paths.root, args.goal, columns, args.target, s["task"], n_classes,
                                       paths.profile_txt.read_text(encoding="utf-8"), b, fresh=args.fresh)
    except (PlanFailed, QuotaExhausted, MissingAPIKey, ReplayMiss) as e:
        print("STOPPED:", e)
        return 1
    plan_path = save_plan(paths.root / "plan.json", plan)
    print(f"Plan from {model} ({calls} call(s))\n")
    approved = approve_plan(plan_path, columns, args.target, s["task"], n_classes, auto=args.yes)
    state = load_state(paths)
    state.status = "plan_approved" if approved else "plan_rejected"
    save_state(paths, state)
    print(f"\n{state.status}: {plan_path}")
    return 0 if approved else 1


def cmd_agent(args) -> int:
    run_dir = Path(args.run_dir) if args.run_dir else None
    if run_dir is None:
        approved = [p.parent for p in (ROOT / "runs").glob("*/state.json")
                    if '"plan_approved"' in p.read_text(encoding="utf-8")]
        if not approved:
            print("No approved plan is waiting. Run `plan` first, or give a run folder.")
            return 1
        run_dir = max(approved, key=lambda p: (p / "state.json").stat().st_mtime)
    print(f"Run folder: {run_dir}")
    try:
        s = run_agent(run_dir, LLMClient(), fresh=args.fresh, break_first=args.break_first, mlflow_log=True)
    except (ValueError, FileNotFoundError, QuotaExhausted, MissingAPIKey, ReplayMiss) as e:
        print("STOPPED:", e)
        return 1
    if not s["ok"]:
        print(f"\nThe agent failed after {s['attempts']} attempts. Last error:\n{s['error'][-1000:]}")
        return 1
    print(f"\n{'':<10}{'model':<15}" + "".join(f"{m:>11}" for m in s["metrics"] if m != "seconds"))
    for label, name, row in (("baseline", s["baseline"]["model"], s["baseline_metrics"]),
                             ("agent", s["best"]["model"], s["metrics"])):
        print(f"{label:<10}{name:<15}" + "".join(f"{v['mean']:>11}" for m, v in row.items() if m != "seconds"))
    print(f"\n{s['best']['metric']} change vs baseline: {s['delta']:+}  (attempts: {s['attempts']}, dev rows only)")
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
    r = sub.add_parser("run")
    r.add_argument("file")
    r.add_argument("goal", nargs="?", default="", help="goal in plain English (stored; used by the Planner from Week 3)")
    r.add_argument("--target", required=True)
    r.add_argument("--drop", help="comma-separated columns to drop before modelling")
    r.add_argument("--drop-leaks", action="store_true", help="also drop columns the profile suspects of leaking the target")
    r.add_argument("--final", action="store_true", help="score the locked holdout ONCE (use at the very end)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--folds", type=int, default=5)
    r.add_argument("--holdout", type=float, default=0.2)
    r.add_argument("--memory", default="2g")
    r.add_argument("--cpus", type=float, default=2.0)
    r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--no-mlflow", action="store_true")
    r.set_defaults(fn=cmd_run)
    pl = sub.add_parser("plan")
    pl.add_argument("file")
    pl.add_argument("goal")
    pl.add_argument("--target", required=True)
    pl.add_argument("--yes", action="store_true", help="approve the plan without asking (evaluation runs)")
    pl.add_argument("--fresh", action="store_true", help="ignore the cached answer (uses quota)")
    pl.set_defaults(fn=cmd_plan)
    ag = sub.add_parser("agent")
    ag.add_argument("run_dir", nargs="?", help="run folder with an approved plan (default: the latest one)")
    ag.add_argument("--fresh", action="store_true", help="ignore cached answers (uses quota)")
    ag.add_argument("--break", dest="break_first", action="store_true",
                    help="plant a fault in the first recipe to test the Debugger")
    ag.set_defaults(fn=cmd_agent)
    sub.add_parser("llm-stats").set_defaults(fn=cmd_llm_stats)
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
    t.add_argument("--fresh", action="store_true", help="skip the cache and make a real request (uses quota)")
    t.set_defaults(fn=cmd_llm_test)
    args = ap.parse_args()
    try:
        return args.fn(args)
    except Exception as e:  # noqa: BLE001
        if "getaddrinfo" not in str(e):
            raise
        print("STOPPED: no internet connection (the server name could not be looked up). Reconnect and run again.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
