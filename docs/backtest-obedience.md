# Obedience replay — result

**Run 2026-12-29** under [the pre-registration](backtest-obedience-prereg.md)
and its two amendments, all committed before the run.
Code: `scripts/backtest_obedience.py`. Numbers: `backtest-obedience-results.json`.

**Following every signal would have done worse than what was actually done.**
The mechanical book ends **6.2% of the base behind the real one** with realistic
exit delay (Arm B), and 4.1% behind with none (Arm A). No draw and no ordering
of the signals came out ahead. The loss is all in the new entries: selling the
inherited names on the rule would have **helped**. One warning applies: Arm A is
**FRAGILE** by house rule, with three names (HUM, MRNA, ADI) supplying 60% of
its gap. Arm B is not (42%).

## Result

Value of the system's part of the book on the 2026-12-28 close. Every line
starts at $91,597, a notional figure. None of these is an account balance.

| | End value | Change | Against the real book | % of base |
|---|---|---|---|---|
| **Real book** | $87,882 | −4.1% | | |
| Arm A, exits at the open | $83,926 | −8.4% | −$3,955 | −4.1% |
| **Arm B, exit delay only** (median) | **$81,816** | **−10.7%** | **−$6,066** | **−6.2%** |
| SPY | $88,036 | −3.9% | +$154 | +0.2% |
| SGOV | $92,390 | +0.9% | +$4,509 | +4.6% |

Arm B's 5–95% band is −$7,310 to −$4,924. All 2,000 draws trail the real book.

## Where the gap comes from

| Leg, against the real book | Arm A | Arm B median | Arm B 5–95% |
|---|---|---|---|
| Inherited: the 14 names, sold on the rule | **+$1,788** | **+$1,065** | +$322 to +$1,617 |
| New entries | **−$5,743** | **−$7,087** | −$8,119 to −$6,136 |

- **Exits:** obeying them would have saved money. Three names (STX, NTAP, HPE)
  supply 74% of Arm A's saving, so it is concentrated too.
- **Entries:** Arm A made 38. Of the 31 it sold, 4 made money. Seven were still
  open at the end. The average entry lost $154.
- **Twelve entries at the opens of 11-16 to 11-18 lost $2,790,** nearly half of
  the new-entry loss. The ceiling had just gone to 90% and the regime turned
  Risk-off on 11-19. This split was chosen after seeing the result.

## Does it survive the pre-registered checks?

| Change | Arm A gap | Arm B median gap | Arm B 5–95% |
|---|---|---|---|
| Headline | −$3,955 | −$6,066 | −$7,310 to −$4,924 |
| Size 5% | −$3,975 | −$5,904 | −$6,900 to −$4,948 |
| Size 8% | −$3,717 | −$6,636 | −$7,772 to −$4,931 |
| Late sessions treated as on time | −$3,869 | −$5,883 | −$7,104 to −$4,672 |
| Without 12-23 | −$4,062 | −$6,192 | −$7,474 to −$5,031 |
| Exit verdicts from the tape | −$3,986 | −$6,088 | −$7,347 to −$4,959 |
| Random signal order (1,000), median | −$3,216 | −$5,053 | −$6,754 to −$3,643 |

The sign never changes, so the pre-registered reading applies: **staying out beat
the system in this window.** Of the seven warnings in section 7, only the first
fires, and only for Arm A. Two of Arm B's 2,000 draws beat Arm A.

## Against what was expected

The pre-registration expected Arm A above Arm B above the real book, with most
of the gap in the inherited leg and new entries near zero or negative. **It was
wrong about the real book and about which leg would dominate.** It was right
about new entries, and right that delay costs money.

## What this does not show

- **Not that A+ entries lose in general.** This is one falling quarter, and few
  names decide it. It does agree in direction with Layer A, where A+ names
  returned less than B or C.
- **Not that staying out was skill.** The real book held nothing after 11-16
  while SPY fell. The replay cannot tell judgement from luck.
- **Not a case for changing any rule.** The study adopts nothing.
- **Arm B's entries fill at the open,** by ruling, so late entries are unmeasured.
  Its exit table understates delay (Amendment 1, A4).

## Checks

- A second implementation, sharing no code with the first, reproduces Arm A to
  the cent with the same 38 entries. It also matches all 200 Arm B draws tested.
- The real book's end value matches the ledger computed by cash alone.
- Two full runs are byte-identical.
