#!/usr/bin/env python3
"""Export phase-14 pipeline findings + forecasts to R2 bucket ``gammasqueeze``.

Uses the Cloudflare R2 HTTP API (Bearer token) — no separate S3 access keys.

Object layout mirrors Worker/KV keys (date-only, no T061106Z / T153655Z,
and no ``.json`` suffix — the Worker reads ``env.GAMMASQUEEZE.get(key)``):
  scans/phase14_pipeline/latest
  scans/phase14_pipeline/{YYYY-MM-DD}
  scans/phase14_pipeline/{YYYY-MM-DD}/findings
  {TICKER}/pipeline/{YYYY-MM-DD}
  {TICKER}/forecast/{YYYY-MM-DD}
  extractions/{YYYY-MM-DD}/index
"""

from __future__ import annotations

import argparse
import json
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gamma_squeeze.cloudflare_kv import (  # noqa: E402
    cloudflare_credentials,
    dumps_kv_json,
    sanitize_for_json,
)
from gamma_squeeze.config import resolve_forecasts_root, resolve_matrix_root  # noqa: E402

_SSL_CTX = ssl.create_default_context(cafile=certifi.where())
DEFAULT_BUCKET = "gammasqueeze"


def _scan_dir() -> Path:
    for path in (
        resolve_matrix_root() / "scans" / "phase14_pipeline",
        ROOT / "data" / "exports" / "Gamma Squeeze Matrix" / "scans" / "phase14_pipeline",
    ):
        if (path / "latest.json").is_file():
            return path
    raise SystemExit("Missing phase14_pipeline/latest.json — run run_top100_pipeline first")


def _day_from_scan(payload: dict[str, Any]) -> str:
    stamp = str(payload.get("scan_id") or "")
    if len(stamp) >= 8 and stamp[:8].isdigit():
        return f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}"
    gen = str(payload.get("generated_at") or "")
    if gen:
        try:
            dt = datetime.fromisoformat(gen.replace("Z", "+00:00"))
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def r2_delete(account_id: str, token: str, bucket: str, key: str) -> None:
    enc = "/".join(urllib.parse.quote(part, safe="") for part in key.split("/"))
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/r2/buckets/{bucket}/objects/{enc}"
    )
    req = urllib.request.Request(
        url,
        method="DELETE",
        headers={"Authorization": f"Bearer {token}"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60, context=_SSL_CTX) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return
            if exc.code in (401, 429, 500, 502, 503) and attempt < 3:
                try:
                    exc.read()
                except Exception:  # noqa: BLE001
                    pass
                if exc.code == 401:
                    try:
                        account_id, token = cloudflare_credentials()
                        url = (
                            f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
                            f"/r2/buckets/{bucket}/objects/{enc}"
                        )
                        req = urllib.request.Request(
                            url,
                            method="DELETE",
                            headers={"Authorization": f"Bearer {token}"},
                        )
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"R2 DELETE {key} -> {exc.code}: {exc.read()[:400]}") from exc


def r2_put(
    account_id: str,
    token: str,
    bucket: str,
    key: str,
    body: bytes,
    *,
    content_type: str = "application/json",
) -> None:
    enc = "/".join(urllib.parse.quote(part, safe="") for part in key.split("/"))
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/r2/buckets/{bucket}/objects/{enc}"
    )
    for attempt in range(6):
        req = urllib.request.Request(
            url,
            data=body,
            method="PUT",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": content_type,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=120, context=_SSL_CTX) as resp:
                resp.read()
            return
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 429, 500, 502, 503) and attempt < 5:
                try:
                    exc.read()
                except Exception:  # noqa: BLE001
                    pass
                if exc.code == 401:
                    try:
                        account_id, token = cloudflare_credentials()
                        enc = "/".join(
                            urllib.parse.quote(part, safe="") for part in key.split("/")
                        )
                        url = (
                            f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
                            f"/r2/buckets/{bucket}/objects/{enc}"
                        )
                    except Exception:  # noqa: BLE001
                        pass
                time.sleep(min(2.0 * (attempt + 1), 12.0))
                continue
            raise RuntimeError(f"R2 PUT {key} -> {exc.code}: {exc.read()[:400]}") from exc
        except urllib.error.URLError:
            if attempt < 5:
                time.sleep(min(2.0 * (attempt + 1), 12.0))
                continue
            raise


def _put_json(
    account_id: str,
    token: str,
    bucket: str,
    key: str,
    obj: Any,
    uploaded: list[str],
) -> None:
    body = dumps_kv_json(obj).encode("utf-8")
    r2_put(account_id, token, bucket, key, body)
    uploaded.append(key)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket", default=DEFAULT_BUCKET)
    p.add_argument("--include-forecasts", action="store_true", default=True)
    p.add_argument("--no-forecasts", action="store_true")
    args = p.parse_args()

    account_id, token = cloudflare_credentials()
    scan_dir = _scan_dir()
    payload = json.loads((scan_dir / "latest.json").read_text(encoding="utf-8"))
    day = _day_from_scan(payload)
    uploaded: list[str] = []

    compact = {
        "success": True,
        "generated_at": payload.get("generated_at"),
        "scan_id": payload.get("scan_id"),
        "universe": payload.get("universe"),
        "top_n": payload.get("top_n"),
        "n_scanned": payload.get("n_scanned"),
        "n_pipeline_ok": payload.get("n_pipeline_ok"),
        "pipeline_steps": payload.get("pipeline_steps"),
        "stage_fail_counts": payload.get("stage_fail_counts"),
        "top_squeeze_candidates": payload.get("top_squeeze_candidates"),
        "ranked_by_squeeze_probability": payload.get("ranked_by_squeeze_probability"),
        "with_alerts": payload.get("with_alerts"),
        "findings": payload.get("findings"),
        "universe_tickers": payload.get("universe_tickers"),
        "matrix_sync": payload.get("matrix_sync"),
        "source": "phase14_pipeline",
        "r2_bucket": args.bucket,
        "pipeline_date": day,
    }
    findings = {
        "success": True,
        "generated_at": compact.get("generated_at"),
        "scan_id": compact.get("scan_id"),
        "pipeline_date": day,
        "n": len(compact.get("findings") or []),
        "findings": compact.get("findings") or [],
        "ranked_by_squeeze_probability": compact.get("ranked_by_squeeze_probability") or [],
        "top_squeeze_candidates": compact.get("top_squeeze_candidates") or [],
    }

    _put_json(account_id, token, args.bucket, "scans/phase14_pipeline/latest", compact, uploaded)
    _put_json(account_id, token, args.bucket, "scans/phase14_pipeline/findings", findings, uploaded)
    _put_json(
        account_id,
        token,
        args.bucket,
        f"scans/phase14_pipeline/{day}",
        compact,
        uploaded,
    )
    _put_json(
        account_id,
        token,
        args.bucket,
        f"scans/phase14_pipeline/{day}/findings",
        findings,
        uploaded,
    )

    symbols_dir = scan_dir / "symbols"
    n_pipeline = 0
    for path in sorted(symbols_dir.glob("*.json")):
        if path.name.startswith("._"):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        sym = str(data.get("symbol") or path.stem).upper()
        slim = {
            "success": True,
            "symbol": sym,
            "rank": data.get("rank"),
            "market_cap": data.get("market_cap"),
            "ok": data.get("ok"),
            "findings": data.get("findings"),
            "stages": data.get("stages"),
            "scan_id": payload.get("scan_id"),
            "pipeline_date": day,
            "source": "phase14_pipeline",
        }
        f = data.get("findings") or {}
        if not isinstance(f, dict):
            f = {}
        summary = {
            "success": True,
            "symbol": sym,
            "as_of": f.get("as_of"),
            "squeeze_probability": f.get("squeeze_probability"),
            "expected_magnitude": f.get("squeeze_magnitude"),
            "expected_duration": f.get("squeeze_duration"),
            "confidence_score": f.get("squeeze_confidence"),
            "risk_rating": f.get("squeeze_risk"),
            "regime": f.get("regime"),
            "ppo_action": f.get("ppo_action"),
            "portfolio_structure": f.get("portfolio_structure"),
            "n_alerts": f.get("n_alerts"),
            "source": "phase14_pipeline",
            "scan_id": payload.get("scan_id"),
            "pipeline_date": day,
        }
        _put_json(
            account_id,
            token,
            args.bucket,
            f"{sym}/pipeline/{day}",
            slim,
            uploaded,
        )
        _put_json(
            account_id,
            token,
            args.bucket,
            f"{sym}/pipeline/latest",
            slim,
            uploaded,
        )
        _put_json(
            account_id,
            token,
            args.bucket,
            f"{sym}/pipeline/summary",
            summary,
            uploaded,
        )
        n_pipeline += 1

    n_forecast = 0
    if args.include_forecasts and not args.no_forecasts:
        froot = resolve_forecasts_root()
        index_rows: list[dict[str, Any]] = []
        # Local layout from export_forecasts.py:
        #   by-extraction-date/{YYYY-MM-DD}/{SYM}.json
        #   by-ticker/{SYM}/latest.json
        #   by-extraction/{stamp}/{SYM}.json
        forecast_files: dict[str, Path] = {}
        # Prefer per-ticker latest (complete universe), then fill from day folders.
        by_ticker = froot / "by-ticker"
        if by_ticker.is_dir():
            for sym_dir in sorted(by_ticker.iterdir()):
                if not sym_dir.is_dir():
                    continue
                dated_file = sym_dir / f"{day}.json"
                latest = sym_dir / "latest.json"
                src = dated_file if dated_file.is_file() else latest
                if src.is_file():
                    forecast_files[sym_dir.name.upper()] = src
        ticker_re = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")
        stamp_stem_re = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{6}Z$")
        skip_names = {
            "index.json",
            "runs.json",
            "manifest.json",
            "latest.json",
        }
        for cand in (
            froot / "by-extraction-date" / day,
            froot / "extractions" / day,
        ):
            if not cand.is_dir():
                continue
            for path in sorted(cand.glob("*.json")):
                if path.name in skip_names or path.name.startswith("._"):
                    continue
                stem = path.stem.upper()
                # Skip extraction-run manifests accidentally named like stamps
                if stamp_stem_re.match(path.stem) or not ticker_re.match(stem):
                    continue
                # Day folders may be incomplete; only fill missing symbols.
                forecast_files.setdefault(stem, path)
        for sym, path in sorted(forecast_files.items()):
            if stamp_stem_re.match(sym) or not ticker_re.match(sym):
                continue
            try:
                forecast = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(forecast, dict):
                continue
            # Require a real SqueezeForecast — never upload run manifests
            if not forecast.get("symbol") or not (
                forecast.get("schema_version") or forecast.get("horizons")
            ):
                continue
            sym = str(forecast.get("symbol") or sym).upper()
            if stamp_stem_re.match(sym) or not ticker_re.match(sym):
                continue
            _put_json(
                account_id,
                token,
                args.bucket,
                f"{sym}/forecast/{day}",
                forecast,
                uploaded,
            )
            _put_json(
                account_id,
                token,
                args.bucket,
                f"{sym}/latest",
                forecast,
                uploaded,
            )
            _put_json(
                account_id,
                token,
                args.bucket,
                f"extractions/{day}/{sym}",
                forecast,
                uploaded,
            )
            index_rows.append(
                {
                    "symbol": sym,
                    "as_of": forecast.get("as_of"),
                    "extracted_at": forecast.get("extracted_at"),
                    "key": f"{sym}/forecast/{day}",
                }
            )
            n_forecast += 1

        if index_rows:
            _put_json(
                account_id,
                token,
                args.bucket,
                f"extractions/{day}/index",
                {
                    "success": True,
                    "date": day,
                    "n": len(index_rows),
                    "symbols": index_rows,
                    "r2_bucket": args.bucket,
                },
                uploaded,
            )
            _put_json(
                account_id,
                token,
                args.bucket,
                "forecasts/index",
                {
                    "success": True,
                    "service": "gamma-squeeze-forecasts",
                    "namespace": "gamma-squeeze-data",
                    "r2_bucket": args.bucket,
                    "latest_extraction_date": day,
                    "n_symbols": len(index_rows),
                    "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "endpoints": [
                        "/v1/{symbol}/forecast/latest",
                        "/v1/{symbol}/forecast/{YYYY-MM-DD}",
                        "/v1/extractions/{YYYY-MM-DD}",
                        "/v1/extractions/{YYYY-MM-DD}/runs",
                    ],
                    "kv_key_example": "AAPL/forecast/2026-08-06",
                },
                uploaded,
            )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    # Keep top-level ``index`` in sync with KV — Worker reads R2 first.
    index = {
        "success": True,
        "service": "gamma-squeeze-data",
        "namespace": "gamma-squeeze-data",
        "r2_bucket": args.bucket,
        "openapi": "3.0.3",
        "generated_at": now_iso,
        "n_keys_this_upload": len(uploaded),
        "n_symbols_pipeline": n_pipeline,
        "n_symbols_forecast": n_forecast,
        "scan": {
            "n_scanned": payload.get("n_scanned"),
            "n_pipeline_ok": payload.get("n_pipeline_ok"),
            "scan_id": payload.get("scan_id"),
            "date": day,
        },
        "retention": "historical — dated scan/pipeline keys are never deleted",
        "keys_sample": uploaded[:40],
        "endpoints": [
            "/health",
            "/openapi.json",
            "/v1/scans/phase14/latest",
            "/v1/scans/phase14/findings",
            "/v1/scans/phase14/{YYYY-MM-DD}",
            "/v1/{symbol}/pipeline/latest",
            "/v1/{symbol}/pipeline/{YYYY-MM-DD}",
            "/v1/{symbol}/forecast/latest",
            "/v1/{symbol}/forecast/{YYYY-MM-DD}",
            "/v1/extractions/{YYYY-MM-DD}",
            "/v1/forecasts/index",
        ],
        "key_conventions": {
            "forecast": "{TICKER}/forecast/{YYYY-MM-DD}",
            "pipeline": "{TICKER}/pipeline/{YYYY-MM-DD}",
            "no_timestamp_suffixes": True,
        },
    }
    _put_json(account_id, token, args.bucket, "index", index, uploaded)

    manifest = {
        "success": True,
        "bucket": args.bucket,
        "pipeline_date": day,
        "scan_id": payload.get("scan_id"),
        "n_objects": len(uploaded),
        "n_pipeline_symbols": n_pipeline,
        "n_forecast_symbols": n_forecast,
        "n_scanned": payload.get("n_scanned"),
        "n_pipeline_ok": payload.get("n_pipeline_ok"),
        "uploaded_at": now_iso,
        "keys_sample": uploaded[:40],
        "key_conventions": {
            "forecast": "{TICKER}/forecast/{YYYY-MM-DD}",
            "pipeline": "{TICKER}/pipeline/{YYYY-MM-DD}",
            "worker_paths": [
                "/v1/{symbol}/forecast/{YYYY-MM-DD}",
                "/v1/{symbol}/pipeline/{YYYY-MM-DD}",
            ],
            "no_timestamp_suffixes": True,
        },
    }
    _put_json(account_id, token, args.bucket, "manifest/latest", manifest, uploaded)
    _put_json(
        account_id,
        token,
        args.bucket,
        f"manifest/{day}",
        sanitize_for_json(manifest),
        uploaded,
    )

    print(
        json.dumps(
            {
                "bucket": args.bucket,
                "pipeline_date": day,
                "scan_id": payload.get("scan_id"),
                "uploaded": len(uploaded),
                "n_pipeline_symbols": n_pipeline,
                "n_forecast_symbols": n_forecast,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
