#!/usr/bin/env python3
"""PINS FOR THE 2026-12-28 RECONCILIATION TO THE BROKER.

The broker's transaction history (2026-09-30 → 2026-12-28) is the
authority; its trades are transcribed below and the ledger is checked
AGAINST them, not against itself. Anchored to trades by (ticker,
entry_date), never to the size of the live book.
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from close_position import override_count, validate_ledger  # noqa: E402

DOC = json.load(open(os.path.join(REPO, "framework", "state",
                                  "positions.json")))
FAILS = []

# every purchase and sale in the window, executions summed per day
BOUGHT = [("NVDA", "2026-10-01", 27, 230.76), ("FFIV", "2026-10-01", 14, 449.27),
          ("STX", "2026-10-01", 6, 937.00), ("FTNT", "2026-10-01", 35, 178.38),
          ("PANW", "2026-10-01", 15, 392.20), ("CRL", "2026-10-01", 21, 288.30),
          ("MCHP", "2026-10-01", 81, 78.935), ("APH", "2026-10-01", 75, 86.52),
          ("APA", "2026-10-09", 130, 46.425)]
SOLD = [("AAPL", "2026-10-01", 18, 329.72), ("STX", "2026-10-08", 6, 792.50),
        ("MCHP", "2026-10-09", 81, 74.8438), ("NVDA", "2026-10-14", 27, 224.52),
        ("ANET", "2026-10-14", 31, 203.51), ("TER", "2026-10-14", 15, 365.00),
        ("APH", "2026-10-22", 75, 75.4184), ("HPE", "2026-10-22", 104, 56.205),
        ("FTNT", "2026-10-22", 35, 176.42), ("PANW", "2026-10-22", 15, 362.40),
        ("ZBRA", "2026-10-22", 17, 377.26), ("FFIV", "2026-10-22", 14, 447.8491),
        ("NTAP", "2026-10-30", 31, 200.00), ("APA", "2026-11-05", 130, 45.5301),
        ("CRL", "2026-11-05", 21, 321.96), ("WAT", "2026-11-16", 15, 455.32)]
OUTSIDE = {"MRVL", "ARM", "SGOV"}
#  entry_date, realised, R, trigger close, next open, gap, delay
FOUR = {"NTAP": ("2026-09-28", -136.09, -0.3208, 218.42, 205.57, -398.35, -172.67),
        "APA": ("2026-10-09", -116.34, -0.3603, 47.77, 46.73, -135.20, -155.99),
        "CRL": ("2026-10-01", 706.86, 7.5982, 326.29, 330.14, 80.85, -171.78),
        "WAT": ("2026-09-21", 514.80, 4.1959, 460.25, 455.12, -76.95, 3.00)}


def check(label, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


rows = {(c["ticker"], c["entry_date"]): c for c in DOC["closed"]}
if not any(("NTAP", "2026-09-28") == k for k in rows):
    print("BROKER-RECONCILE PINS: NOT RUN — the reconciliation is not applied")
    raise SystemExit(3)

print("(1) both directions: every broker trade is a row, every row is a trade")
IN = lambda d: "2026-09-30" <= d <= "2026-12-28"                  # noqa: E731
got = sorted((c["ticker"], c["exit_date"], c["shares"], c["exit_fill"])
             for c in DOC["closed"] if IN(c["exit_date"] or "2026-10-14"))
check("the sixteen sales match the ledger on name, date, shares and fill",
      got == sorted(SOLD), str(set(got) ^ set(SOLD)) if got != sorted(SOLD) else "")
allrows = DOC["closed"] + DOC["holdings"]
got = sorted((c["ticker"], c["entry_date"], c["shares"], c["entry_price"])
             for c in allrows if IN(c["entry_date"]))
check("the nine purchases match the ledger the same way",
      got == sorted(BOUGHT), str(set(got) ^ set(BOUGHT)) if got != sorted(BOUGHT) else "")

print("(2) the four exits, recomputed, each leg against its own trigger")
for t, (ed, usd, r, tc, no, gap, delay) in FOUR.items():
    c = rows[(t, ed)]
    sh, f = c["shares"], c["exit_fill"]
    check(f"{t}: {usd:+,.2f} = {r:+.4f}R, gap {gap:+,.2f}, delay {delay:+,.2f}",
          abs(sh * (f - c["entry_price"]) - usd) < 0.0051
          and abs(c["realized_usd"] - usd) < 0.005 and abs(c["realized_r"] - r) < 1e-4
          and abs((no - tc) * sh - gap) < 0.0051 and abs((f - no) * sh - delay) < 0.0051
          and f"{abs(gap):,.2f}" in c["note"] and f"{abs(delay):,.2f}" in c["note"]
          and c["exit_reason"] == "system_stop" and override_count(c["overrides"]) == 0)
n = rows[("NTAP", "2026-09-28")]["note"]
check("NTAP records that its first exit was withdrawn before the second fired",
      all(x in n for x in ("2026-10-16", "HELD on the 10-27 close",
                           "EXIT_FIRED again on the 10-29 close")))

print("(3) names outside the system stay outside it")
check("MRVL, ARM and SGOV are in neither array",
      not (OUTSIDE & {c["ticker"] for c in allrows if c["entry_date"] <= "2026-12-28"}))
check("and are named in schema_notes, with no stop invented for them",
      all(t in DOC["schema_notes"].get("outside_the_system", "") for t in OUTSIDE))

print("(4) the law, with the bug put back")
validate_ledger(DOC)
bad = json.loads(json.dumps(DOC))
for c in bad["closed"]:
    if c["ticker"] == "ZBRA":
        c["exit_reason"] = "system_stop"
try:
    validate_ledger(bad)
    refused = False
except AssertionError:
    refused = True
check("ZBRA re-filed as system_stop with its ONE override is refused", refused)

if FAILS:
    print(f"\n{len(FAILS)} PIN(S) FAILED: {FAILS}")
    raise SystemExit(1)
print("\nAll broker-reconcile pins passed.")
