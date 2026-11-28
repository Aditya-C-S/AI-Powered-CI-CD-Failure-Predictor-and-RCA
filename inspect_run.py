"""
inspect_run.py — CLI Inspector for CI/CD Log Streaming Telemetry & Runs.

Works seamlessly across environments:
1. Live FastAPI Backend API: queries http://127.0.0.1:8000/api/demo/runs
2. Resilient Disk Fallback: scans logpipeline/data/demo_runs/*.json regardless of working directory
3. Supports:
   - inspect_run.py                (shows the latest run)
   - inspect_run.py --list         (lists all available runs)
   - inspect_run.py <run_id>       (by backend run_id or GHA run_id)
   - inspect_run.py <file.json>    (by file path)
"""

import argparse
import glob
import json
import os
from pathlib import Path
import sys
from typing import Optional, Dict, Any, List
import urllib.error
import urllib.request

API_BASE_URL = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = os.environ.get("DEMO_API_KEY", "test_demo_key_123")


def get_disk_runs_dir() -> Optional[Path]:
    """Find the demo_runs directory regardless of invocation CWD."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "logpipeline" / "data" / "demo_runs",
        script_dir / "friend-version" / "logpipeline" / "data" / "demo_runs",
        Path.cwd() / "logpipeline" / "data" / "demo_runs",
        Path.cwd() / "friend-version" / "logpipeline" / "data" / "demo_runs",
        script_dir.parent / "logpipeline" / "data" / "demo_runs",
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c
    return None


def fetch_runs_from_api() -> Optional[list]:
    """Attempt to fetch runs from the live FastAPI backend."""
    url = f"{API_BASE_URL}/api/demo/runs?limit=50"
    headers = {
        "X-API-Key": API_KEY,
        "ngrok-skip-browser-warning": "true",
    }
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


def fetch_run_detail_from_api(run_id: str) -> Optional[dict]:
    """Fetch complete run details from live FastAPI backend."""
    url = f"{API_BASE_URL}/api/demo/runs/{run_id}"
    headers = {
        "X-API-Key": API_KEY,
        "ngrok-skip-browser-warning": "true",
    }
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


def get_all_disk_run_files() -> list:
    """Return all JSON run files from disk sorted newest to oldest."""
    runs_dir = get_disk_runs_dir()
    if not runs_dir:
        return []
    return sorted(runs_dir.glob("*.json"), key=os.path.getmtime, reverse=True)


def list_runs():
    """Print summary table of all known runs (API + disk)."""
    api_runs = fetch_runs_from_api()
    print("=" * 95)
    print(f"{'SOURCE':<10} | {'BACKEND RUN ID':<34} | {'GHA RUN ID':<12} | {'OUTCOME':<8} | {'PROG':<5} | {'CHUNKS':<6}")
    print("=" * 95)

    seen_ids = set()
    if api_runs:
        for r in api_runs:
            rid = r.get("run_id", "")
            seen_ids.add(rid)
            ci_id = str(r.get("ci_execution", {}).get("ci_run_id") or "-")
            outcome = r.get("actual_outcome") or r.get("status") or "-"
            prog = f"{r.get('pipeline_progress')}%" if r.get('pipeline_progress') is not None else "-"
            chunks = str(r.get("log_chunks_count", len(r.get("log_chunks", []))))
            print(f"{'Live API':<10} | {rid:<34} | {ci_id:<12} | {outcome:<8} | {prog:<5} | {chunks:<6}")

    disk_files = get_all_disk_run_files()
    for f in disk_files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            rid = d.get("run_id", f.stem)
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            ci_id = str(d.get("ci_execution", {}).get("ci_run_id") or "-")
            outcome = d.get("actual_outcome") or d.get("status") or "-"
            prog = f"{d.get('pipeline_progress')}%" if d.get('pipeline_progress') is not None else "-"
            chunks = str(d.get("log_chunks_count", len(d.get("log_chunks", []))))
            print(f"{'Disk File':<10} | {rid:<34} | {ci_id:<12} | {outcome:<8} | {prog:<5} | {chunks:<6}")
        except Exception:
            continue
    print("=" * 95)


def display_run(d: dict, source_label: str = ""):
    """Format and display detailed run telemetry."""
    print("=" * 80)
    print(f"RUN ID:         {d.get('run_id')} ({source_label})")
    print(f"CI RUN ID:      {d.get('ci_execution', {}).get('ci_run_id')}")
    print(f"STATUS:         {d.get('status')}")
    print(f"PROGRESS:       {d.get('pipeline_progress')}%")
    print(f"ACTUAL OUTCOME: {d.get('actual_outcome')}")
    print(f"DATA SOURCE:    {d.get('data_source')}")
    print(f"TOTAL CHUNKS:   {len(d.get('log_chunks', []))}")
    print(f"TOTAL PREDICTIONS: {len(d.get('runtime_predictions', []))}")
    curr = d.get('current_runtime_prediction') or {}
    print(f"CURRENT RUNTIME PRED: P(fail)={curr.get('failure_probability')} | Tier={curr.get('risk_tier')} | Type={curr.get('prediction_type')}")
    print("=" * 80)

    print("\n--- CHUNKS STREAMED ---")
    for c in d.get("log_chunks", []):
        ts = c.get("timestamp", "")[11:19]
        print(f"  Chunk #{c.get('chunk_index'):02d} [{ts}] | Len: {c.get('length'):4d}B | Milestone: {str(c.get('is_milestone')):5s} | Target Depth: {str(c.get('target_depth')):4s} | Step: {c.get('step_name')}")

    print("\n--- PREDICTIONS & MILESTONES ---")
    for i, p in enumerate(d.get("runtime_predictions", []), 1):
        ts = p.get("timestamp", "")[11:19]
        ptype = p.get("prediction_type", "UNKNOWN")
        prob = p.get("failure_probability")
        prob_str = f"{prob*100:5.2f}%" if prob is not None else " N/A  "
        cp = str(p.get("checkpoint"))
        tier = p.get("risk_tier", "UNKNOWN")
        print(f"  Pred #{i:02d} [{ts}] | Type: {ptype:12s} | P(fail): {prob_str} | Tier: {tier:12s} | CP: {cp:4s}")

    print("\n--- CHECKPOINT PROJECTIONS ---")
    for cp, proj in d.get("checkpoint_projections", {}).items():
        print(f"  Checkpoint {cp:3s}%: Type={proj.get('type'):9s} | P(fail)={proj.get('failure_probability_pct')}% | Tier={proj.get('risk_tier')}")

    print("\n--- EARLY WARNINGS ---")
    ew = d.get("early_warning")
    if ew:
        print(f"  ACTIVE WARNING: {ew.get('message')}")
        print(f"  Prob: {ew.get('failure_probability_pct')}% | Risk: {ew.get('risk_tier')} | Stage: {ew.get('step_name')}")
    else:
        print("  None (clean run)")

    print("\n--- PARSER V2 ---")
    p2 = d.get("parser_v2_result") or {}
    print(f"  Status:        {p2.get('status')}")
    print(f"  Failed Step:   {p2.get('failed_step')}")
    print(f"  Failure Class: {p2.get('failure_class')}")
    print(f"  Error Type:    {p2.get('error_type')}")
    print(f"  Exit Code:     {p2.get('exit_code')}")

    print("\n--- RCA & REMEDIATION ---")
    rca = d.get("rca_result") or {}
    rem = d.get("remediation_result") or {}
    print(f"  Causal Category: {rca.get('causal_category')}")
    print(f"  Detected Error:  {rca.get('summary')}")
    print(f"  Likely Cause:    {rca.get('likely_cause')}")
    print(f"  RCA Confidence:  {rca.get('rca_confidence')}")
    if rem:
        print(f"  Remediation Action: {rem.get('action') or rem.get('primary_action') or rem.get('summary')}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Inspect CI/CD telemetry, log chunks, and predictions.")
    parser.add_argument("target", nargs="?", default=None, help="Run ID, GHA Run ID, or JSON file path")
    parser.add_argument("--list", action="store_true", help="List all available runs")
    args = parser.parse_args()

    if args.list:
        list_runs()
        return

    # 1. If explicit file path provided
    if args.target and (os.path.exists(args.target) or args.target.endswith(".json")):
        p = Path(args.target)
        if not p.exists():
            runs_dir = get_disk_runs_dir()
            if runs_dir and (runs_dir / args.target).exists():
                p = runs_dir / args.target
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            display_run(d, f"File: {p.name}")
            return

    # 2. If target is a run ID or GHA run ID
    if args.target:
        # Try API first
        detail = fetch_run_detail_from_api(args.target)
        if detail:
            display_run(detail, "Live API")
            return

        # Try disk search by run_id or ci_run_id
        disk_files = get_all_disk_run_files()
        for f in disk_files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                if d.get("run_id") == args.target or str(d.get("ci_execution", {}).get("ci_run_id")) == args.target:
                    display_run(d, f"Disk File: {f.name}")
                    return
            except Exception:
                pass
        print(f"Error: Run '{args.target}' not found in live API or disk records.", file=sys.stderr)
        sys.exit(1)

    # 3. Default: load the most recent run (API or Disk)
    # Check live API runs first
    api_runs = fetch_runs_from_api()
    if api_runs:
        latest_id = api_runs[0].get("run_id")
        if latest_id:
            detail = fetch_run_detail_from_api(latest_id)
            if detail:
                display_run(detail, "Live API (Latest)")
                return

    # Fallback to most recent disk file
    disk_files = get_all_disk_run_files()
    if disk_files:
        latest_file = disk_files[0]
        with open(latest_file, "r", encoding="utf-8") as f:
            d = json.load(f)
        display_run(d, f"Disk File: {latest_file.name} (Latest)")
        return

    print("No runs found in live API or on disk.", file=sys.stderr)
    print("Ensure the backend has processed at least one run, or check logpipeline/data/demo_runs/.", file=sys.stderr)
    sys.exit(0)


if __name__ == "__main__":
    main()
