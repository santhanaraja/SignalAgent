#!/usr/bin/env python3
"""PINS FOR THE RECONCILIATIONS TO THE BROKER, 2026-12-28 AND 12-29.

Sections 1 to 4 cover the last quarter, trade by trade. Section 5 compares
the ledger's total with the broker's result on the same trades, from the
account's first day. Section 6 pins the five dates corrected on 2026-12-29
and section 7 the two operator errors. No account-level figure belongs in
this file: the repository is public (test_no_account_figures.py).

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

print("(5) the ledger's total against the broker's, on the same trades")
sn = DOC["schema_notes"]
rec = sn.get("full_window_reconciliation")
if rec is None:
    check("the full-window reconciliation is recorded", False)
else:
    # the broker's result on the system's names, less ARWR's +31.00 oversell
    BROKER_SYSTEM = -10971.93
    done = [c for c in DOC["closed"] if (c["exit_date"] or "") <= "2026-12-28"]
    gap = round(sum(c["realized_usd"] for c in done) - BROKER_SYSTEM, 2)
    diffs = rec["rows_priced_differently"]
    check("the stated residual is the ledger's total less the broker's",
          gap == rec["residual_usd"], f"{gap} against {rec['residual_usd']}")
    check("and the listed rows account for every cent of it",
          round(sum(d["usd"] for d in diffs), 2) == rec["residual_usd"],
          f"{len(diffs)} rows")
    wrong = []
    for d in diffs:
        c = rows[tuple(d["row"].split("/"))]
        step = d["ledger"] - d["broker"]
        usd = {"exit_fill": step * c["shares"],
               "entry_price": -step * c["shares"] - c["fees_usd"],
               "realized_usd": step}[d["field"]]
        if c[d["field"]] != d["ledger"] or abs(usd - d["usd"]) > 0.0051:
            wrong.append((d["row"], c[d["field"]], round(usd, 3)))
    check("each listed row still says what the list says it says, and each "
          "dollar figure recomputes", not wrong, str(wrong or ""))
    short = [c for c in done if (c["ticker"], c["entry_date"]) != ("IWM", "2026-07-06")]
    check("bug reintroduced: drop IWM again and the residual no longer matches",
          round(sum(c["realized_usd"] for c in short) - BROKER_SYSTEM, 2)
          != rec["residual_usd"])
check("OKE's one-for-one merger is on its row",
      "2026-09-11" in rows[("OKE", "2026-09-02")]["note"]
      and "66 new OKE in" in rows[("OKE", "2026-09-02")]["note"])
check("ARM and MRVL are dated and priced, not 'date unknown'",
      all(x in sn["outside_the_system"] for x in
          ("2026-05-22 @ 306.8499", "2026-06-02 @ 283.11", "2026-06-03 @ 304.75"))
      and "unknown" not in sn["outside_the_system"])

print("(6) the five dates, corrected to the broker")
#  row, field, old, the broker's, exit_reason, overrides
DATES = [(("HPQ", "2026-09-03"), "exit_date", "2026-09-24", "2026-09-23", "system_stop", 0),
         (("HUM", "2026-09-02"), "exit_date", "2026-09-17", "2026-09-16", "system_stop_modified", 1),
         (("OKE", "2026-09-02"), "exit_date", "2026-09-17", "2026-09-16", "system_stop", 0),
         (("HPE", "2026-09-22"), "entry_date", "2026-09-24", "2026-09-22", "system_stop", 0),
         (("WAT", "2026-09-21"), "entry_date", "2026-09-21", "2026-09-21", "system_stop", 0)]
listed = {d["row"]: d for d in (rec or {}).get("dates_corrected", [])}
for k, field, old, new, why, n in DATES:
    c, d = rows.get(k, {}), listed.get("/".join(k), {})
    check(f"{k[0]}: {field} {old} -> {new}, {why} counting {n}",
          c.get(field) == new and c.get("exit_reason") == why
          and override_count(c.get("overrides")) == n
          and (d.get("field"), d.get("old"), d.get("new")) == (field, old, new)
          and "AMENDMENT 2026-12-29" in c["note"])
check("exactly those five are listed", len(listed) == len(DATES))
check("HPE is not also in the ledger under its old key", ("HPE", "2026-09-24") not in rows)
check("WAT names both purchases, since the field can hold only one",
      listed.get("WAT/2026-09-21", {}).get("second_purchase") == "2026-09-23"
      and "7 @ 421.00 on 2026-09-23" in rows[("WAT", "2026-09-21")]["note"])
five = {c["ticker"] for c in DOC["closed"] if override_count(c["overrides"])
        and c["entry_date"] <= "2026-10-09"}
check("the tally is still five and is not the same five: HPQ out, HUM in",
      five == {"DNTH", "HUM", "OXY", "ZBRA", "FFIV"}, str(sorted(five)))

print("(7) operator errors, costed against the intended order")
oe = sn.get("order_entry_errors", {})
#  row, shares intended, its price, every execution (signed cash), net
OVERSOLD = {
    "CRWD/2026-07-20": (24, 189.085, [100 * 189.085, 76 * 186.7688, -152 * 187.26892],
                        0.71 - 0.10, 99.40),
    "ARWR/2026-07-06": (71, 74.00, [100 * 74.00, -29 * 72.9311], 0.05, 30.95)}
errs = {e["row"]: e for e in oe.get("errors", [])}
check("CRWD and ARWR are the only two, both confirmed by the operator",
      set(errs) == set(OVERSOLD))
for k, (sh, px, cash, fee, net) in OVERSOLD.items():
    e, impact = errs.get(k, {}), round(sum(cash) - sh * px, 2)
    check(f"{k}: impact {impact:+.2f}, fees -{fee:.2f}, net {net:+.2f}",
          e.get("impact_usd") == impact and abs(e["extra_fees_usd"] - fee) < 1e-9
          and round(impact - fee, 2) == net == e["net_usd"]
          and e["intended_usd"] == round(sh * px, 2)
          and rows[tuple(k.split("/"))]["shares"] == sh)
check("together +130.35, and called luck rather than a finding",
      oe.get("net_usd") == 130.35 == round(sum(e["net_usd"] for e in errs.values()), 2)
      and "LUCK, NOT A FINDING" in oe.get("reading", ""))
c = rows[("CRWD", "2026-07-20")]
check("CRWD's impact is inside its row and ARWR's is not, as each entry says",
      abs(c["realized_usd"] - (24 * (189.085 - c["entry_price"]) + 100.01)) < 0.0151
      and errs["CRWD/2026-07-20"]["inside_realized_usd"] is True
      and rows[("ARWR", "2026-07-06")]["realized_usd"] == -833.18
      and errs["ARWR/2026-07-06"]["inside_realized_usd"] is False)

if FAILS:
    print(f"\n{len(FAILS)} PIN(S) FAILED: {FAILS}")
    raise SystemExit(1)
print("\nAll broker-reconcile pins passed.")
