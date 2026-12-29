#!/usr/bin/env python3
"""NO ACCOUNT-LEVEL FIGURE IN ANY TRACKED FILE. This repository is public.

Fails on a cash balance, a transfer, a funded total or a net account value
written next to an amount, and on a share count for a holding outside the
system. The one amount allowed is the 97,500 base itself (D-024).

WHAT IT CANNOT SEE: a bare number with no words near it. The real figures
are deliberately not listed here, not even hashed, because an amount of
money has so few possible values that its hash can be reversed. Every
number in the self-checks below is invented.
"""
import os
import re
import subprocess

REPO = os.path.dirname(os.path.abspath(__file__))
AMOUNT = re.compile(r"(?<![\w.,-])[-\u2212]?\$?(?!97,?500\b)(?:\d{1,3}(?:,\d{3})+"
                    r"(?:\.\d+)?|\d{5,}(?:\.\d+)?|\d+\.\d\d)(?![\d%-])")
WORDS = re.compile(
    r"\b(?:(?:total[ _]fund(?:ed|ing)|fund(?:ed|ing)[ _](?:total|usd))"
    r"|(?:opening|starting|closing|settled)[ _]cash|cash[ _]balance"
    r"|(?:net|account)[ _](?:account[ _])?value|net[ _-]?liq\w*"
    r"|(?:bank|wire|ach|cash)[ _](?:transfer|deposit|withdrawal)s?)\b", re.I)
OUTSIDE = re.compile(r"\b(?:SGOV|MRVL|ARM)\b")
SIZE_AFTER = re.compile(r"\W{0,3}\d[\d,]*\s?(?:sh|shares)\b")
SIZE_BEFORE = re.compile(r"(?<![\w.,-])\d[\d,]*\s(?:(?:sh|shares)\s)?(?:of\s)?$")
FAILS = []


def check(label, ok, detail=""):
    print(f"  {'OK  ' if ok else 'FAIL'} {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)


def leaks(text):
    """[(what, line)]. Words first, then the numbers around them: there are
    millions of numbers in the bakes and only a handful of the words."""
    out = []
    for m in WORDS.finditer(text):
        after = text[m.end():m.end() + 75].split("\n")[0]
        before = text[max(0, m.start() - 24):m.start()].split("\n")[-1]
        a = AMOUNT.search(after)
        b = list(AMOUNT.finditer(before))
        if (a and a.start() <= 60) or (b and re.fullmatch(
                r"\W{0,4}(?:of |in |as )?", before[b[-1].end():])):
            out.append(("an amount beside account-level words", m.start()))
    for m in OUTSIDE.finditer(text):
        if (SIZE_AFTER.match(text, m.end())
                or SIZE_BEFORE.search(text[max(0, m.start() - 24):m.start()])):
            out.append(("a share count for an outside holding", m.start()))
    return [(what, text.count("\n", 0, at) + 1) for what, at in out]


print("(1) every tracked file")
names = subprocess.run(["git", "-C", REPO, "ls-files", "-z"], check=True,
                       capture_output=True, text=True).stdout.split("\0")
found, read = [], 0
for n in filter(None, names):
    try:
        with open(os.path.join(REPO, n), encoding="utf-8") as f:
            text = f.read()
    except (UnicodeDecodeError, OSError):
        continue                                   # binary, or deleted
    read += 1
    # the location only: printing the match would copy it into a log
    found += [f"{n}:{line} {name}" for name, line in leaks(text)]
check("no account-level figure in any of them", not found and read > 100,
      "; ".join(found[:12]) or f"{read} text files")

print("(2) the rule, with the leak put back")
N = "12" + "3,456.78"
for bad in (f"Funded total: ${N}", f"against a funded total of ${N}",
            f'"funded_usd": {N.replace(",", "")}', f"cash balance of -${N}",
            f"| Net account value on 2026-07-13 | ${N} |",
            f"an account value on 2026-07-13 of about ${N[:7]}",
            f"bank transfer ${N}", f"${N} net liq",
            "SG" + "OV 70 sh", "MR" + "VL, 70 shares", "holds 70 SG" + "OV"):
    check(f"caught: {re.sub(r'[0-9]', '#', bad)}", bool(leaks(bad)))
for good in ("the account's net value on 2026-07-13, $97,500",
             "account_capital_usd: 97500", "MR" + "VL bought 2026-06-02 @ 283.11",
             "sold 24 @ 189.085 for -$264.36"):
    check(f"allowed: {good[:44]}", not leaks(good))

if FAILS:
    print(f"\n{len(FAILS)} PIN(S) FAILED: {FAILS}")
    raise SystemExit(1)
print("\nAll account-figure pins passed.")
