#!/usr/bin/env python3
"""Daily automation: top-100 × 14-phase → KV (date-only) + R2 ``gammasqueeze``.

Steps:
  1. run_top100_pipeline (sync matrices, rebuild features)
  2. extract_top100_forecasts (+ upload forecast KV keys)
  3. upload_gamma_squeeze_data_kv (pipeline keys)
  4. export_phase14_to_r2 (same date-only keys into R2)
  5. cleanup_timestamped_forecast_kv_keys (drop T061106Z / T153655Z)
  6. redeploy worker bindings (R2 + KV) when ``--redeploy-worker``
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], *, allow_exit_codes: set[int] | None = None) -> int:
    """Run a subprocess; optionally tolerate non-zero exits (e.g. forecast skips)."""
    print("+", " ".join(cmd), flush=True)
    code = subprocess.call(cmd, cwd=str(ROOT))
    allowed = allow_exit_codes or {0}
    if code not in allowed:
        raise subprocess.CalledProcessError(code, cmd)
    if code != 0:
        print(f"warning: command exited {code} (continuing)", flush=True)
    return code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--matrix-lookback-dates", type=int, default=10)
    p.add_argument("--skip-pipeline", action="store_true")
    p.add_argument("--skip-forecasts", action="store_true")
    p.add_argument("--skip-kv", action="store_true")
    p.add_argument("--skip-r2", action="store_true")
    p.add_argument("--skip-cleanup", action="store_true")
    p.add_argument("--redeploy-worker", action="store_true")
    p.add_argument(
        "--no-refresh-universe",
        action="store_true",
        help="Reuse cached top-N market-cap universe (skip Nasdaq screener)",
    )
    args = p.parse_args()

    py = sys.executable
    env_prefix = {
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
    }
    import os

    os.environ["PYTHONPATH"] = env_prefix["PYTHONPATH"]
    forecast_exit = 0

    if not args.skip_pipeline:
        cmd = [
            py,
            "scripts/run_top100_pipeline.py",
            "--top",
            str(args.top),
            "--matrix-lookback-dates",
            str(args.matrix_lookback_dates),
        ]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        if args.no_refresh_universe:
            cmd.append("--no-refresh-universe")
        _run(cmd)

    if not args.skip_forecasts:
        cmd = [
            py,
            "scripts/extract_top100_forecasts.py",
            "--top",
            str(args.top),
            "--upload-kv",
            "--no-sync-matrices",
        ]
        if args.limit:
            cmd.extend(["--limit", str(args.limit)])
        # Exit 2 = partial symbol failures (e.g. ONC/KDP/ZS no_features); KV upload still ran.
        # Exit 1 can occur on transient CF auth blips after local extraction succeeded —
        # remaining steps re-upload / continue from disk artifacts.
        forecast_exit = _run(cmd, allow_exit_codes={0, 1, 2})

    if not args.skip_kv:
        _run([py, "scripts/upload_gamma_squeeze_data_kv.py"])

    if not args.skip_r2:
        _run([py, "scripts/export_phase14_to_r2.py", "--bucket", "gammasqueeze"])

    if not args.skip_cleanup:
        _run([py, "scripts/cleanup_timestamped_forecast_kv_keys.py"])

    if args.redeploy_worker:
        _run([py, "scripts/deploy_gamma_squeeze_data_worker.py"])

    summary = {
        "ok": True,
        "top": args.top,
        "limit": args.limit or None,
        "forecast_exit": forecast_exit,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
