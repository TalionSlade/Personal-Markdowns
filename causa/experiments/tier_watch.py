"""Poll OpenAI's rate-limit headers until the tier upgrade lands, then launch the run.

The billing dashboard reports a tier change before the enforcement layer applies
it, and a project-level custom limit can pin a key to the old ceiling regardless
of org tier. The response headers are the only authority, so this polls them.

Costs one request per poll (~10 tokens). At a 5-minute interval that is 288
requests/day against a 10,000/day budget — 2.9%, and well below the rate at which
the rolling window refills.

On detecting an upgrade it launches the SWE-bench comparison automatically, so
the results are waiting whenever you next look.

    python experiments/tier_watch.py --interval 300 --n-tasks 250
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from causa.adapters.llm.openai_client import _resolve_api_key  # noqa: E402

TIER1_RPD = 10_000
TIER1_TPM = 200_000
LOG = Path(__file__).parent / "results" / "tier_watch.log"


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def probe() -> dict[str, str] | None:
    """One minimal call; return the rate-limit headers."""
    from openai import OpenAI
    try:
        c = OpenAI(api_key=_resolve_api_key(None), max_retries=0, timeout=30)
        raw = c.chat.completions.with_raw_response.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "."}],
            max_tokens=1,
        )
        return {k: v for k, v in raw.headers.items() if "ratelimit" in k.lower()}
    except Exception as exc:  # noqa: BLE001 — a 429 here is itself informative
        msg = str(exc)
        if "rate_limit" in msg or "429" in msg:
            log(f"  probe rate-limited (expected while exhausted): {type(exc).__name__}")
        else:
            log(f"  probe failed: {type(exc).__name__}: {msg[:140]}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=300, help="seconds between polls")
    ap.add_argument("--n-tasks", type=int, default=250)
    ap.add_argument("--max-hours", type=float, default=26.0)
    ap.add_argument("--dry-run", action="store_true", help="detect only; do not launch")
    args = ap.parse_args()

    log(f"watching for tier upgrade — every {args.interval}s, giving up after {args.max_hours}h")
    log(f"  tier-1 baseline: RPD={TIER1_RPD}, TPM={TIER1_TPM}")

    deadline = time.time() + args.max_hours * 3600
    poll = 0
    while time.time() < deadline:
        poll += 1
        h = probe()
        if h:
            rpd = int(h.get("x-ratelimit-limit-requests", 0))
            tpm = int(h.get("x-ratelimit-limit-tokens", 0))
            rem = h.get("x-ratelimit-remaining-requests", "?")
            reset = h.get("x-ratelimit-reset-requests", "?")
            upgraded = rpd > TIER1_RPD or tpm > TIER1_TPM
            enough = str(rem).isdigit() and int(rem) > 6000
            log(f"poll {poll:>3}: RPD limit={rpd} remaining={rem} reset={reset} | TPM limit={tpm}"
                f"{'  <== UPGRADED' if upgraded else ''}{'  <== BUDGET RECOVERED' if enough else ''}")

            if upgraded or enough:
                if args.dry_run:
                    log("dry-run: would launch now"); return
                log("LAUNCHING SWE-bench comparison")
                par = 8 if upgraded else 3
                cmd = [sys.executable, str(Path(__file__).parent / "run_live_real_swebench.py"),
                       "--n-tasks", str(args.n_tasks), "--provider", "openai",
                       "--arm-concurrency", "1", "--task-parallelism", str(par)]
                log(f"  {' '.join(cmd)}")
                out = LOG.parent / f"swebench_auto_{datetime.now():%Y%m%d_%H%M%S}.log"
                with out.open("w", encoding="utf-8") as fh:
                    rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
                log(f"run finished rc={rc}; output -> {out}")
                return
        time.sleep(args.interval)

    log(f"gave up after {args.max_hours}h without an upgrade")


if __name__ == "__main__":
    main()
