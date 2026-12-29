# Obedience replay — pre-registration

*Amended 2026-12-29: Arm B is no longer blocked. See Amendments 1 and 2 at the end.*

**Written 2026-12-29. No result exists.** No fill, exit or profit has been
computed for any signal the operator did not take.

**Status: Arm A is specified. Arm B is BLOCKED (section 4). The study does not
run until the operator rules on Arm B, because Arm B minus reality is the
number the study exists to produce.**

## Question

What would the system's part of the account be worth on the 2026-12-28 close
if every A+ entry and every `EXIT_FIRED` from the 2026-10-01 close onward had
been taken mechanically, inside the gate, with no discretion?

The study adopts nothing. It changes no rule, threshold or size.

## What was read before writing this

- Every commit of `public/framework.json` from `3e56b28` to `821057d`
  (115 bakes), with the `data/signals.json` of the same commit.
- The ledger and `data/position_events.json` at `ea37282`.
- Daily bars for the names in `closed[]`, to price the delay on real exits.

The author already knows how the real trades ended and that the market fell in
November. The decisions below are fixed so that this knowledge cannot steer
them later.

---

## 1. Decisions

### 1.1 Start state

**The book is the 14 names, at their real share counts.** The ledger
reconstructs it exactly (`entry_date <= 2026-10-01 < exit_date`): ANET, APH,
CRL, FFIV, FTNT, HPE, MCHP, NTAP, NVDA, PANW, STX, TER, WAT, ZBRA. They are
marked at the 2026-10-01 close stored in `b20e84a` and are not resized.

**ARM and MRVL are never traded by the replay.** This needs enforcing: ARM
graded A+ on the 10-02, 10-05 and 10-06 closes. Those three are dropped.

**Opening cash is a notional figure, carried from the ledger:** the 97,500
base, plus everything realised after 2026-07-13 up to 2026-10-01 (38 rows),
less the cost of the 14. That is **3.84% of the base**. It is not the
account's cash.

| Reading | Opening cash, % of base | |
|---|---|---|
| Ledger-carried | 3.84% | **Chosen.** Losses since July are spent money |
| R28's own (base less market value) | 9.9% | Rejected: acts as if those losses never happened |

Limits and sizes still divide by 97,500, because the live gate does. The base
also includes the outside positions (D-024), so even 3.84% is generous by an
amount this public repo does not state.

**The start book already breaks the gate.** The eight purchases on 2026-10-01
took it from 45.8% deployed (seven names, AAPL included) to 90.1%, under a 50%
ceiling. The replay inherits that breach and does not cure it by force: R28
derisks through exits only.

### 1.2 Fills

- **Signals** are read on a confirmed close. **Entries and exits fill at the
  next session's open.** At one open, exits go before entries.
- **5 bps per side**, as in every earlier study here.
- **Exit:** first close not above SMA20, sold at the next open. An exit is
  never cancelled by a later return to HELD, because it has already filled.
- **Positions still open** at the end are marked at the 2026-12-28 close.
- **Last fillable signal:** the 12-24 close, filled 12-28. The 12-28 close has
  14 A+ and no open inside the window.
- **Dividends** are left out of both the replay and the real book. Idle cash
  earns zero in both.

### 1.3 Regime series

**Chosen: the published reading on the FRED basis, from the session's settle
bake (1.6). If that bake used the HYG/IEF fallback, carry the last FRED-basis
reading forward.** No later information is used.

| Choice | Effect on the ceiling |
|---|---|
| FRED basis, carried forward (**chosen**) | 61 sessions: Trending 90% on 5, Choppy 50% on 36, Caution 25% on 2, Risk-off 5% on 18 |
| As the settle bake published it | One session differs: 10-21 reads 90%, not 50% |
| Whichever bake is newest before the open | Three differ: 10-21 and 10-22 read 90%, not 50%; 11-19 reads 50%, not 5% |
| Fallback throughout | **Not available.** A bake stores one basis, and only four used the fallback |

The October oscillation is smaller than it looks. Grouped by the close each
bake describes, only 10-20 and 10-21 were published both ways. At most three
eligible signals sit on sessions where the choice matters.

**The larger fact is Risk-off.** From the 11-19 close to the 12-22 close the
ceiling was 5% or 25% except on 12-01, 12-02 and 12-03. A 6.5% position does
not fit under 5%, and condition 3 fails in both states, so no A+ exists.

**One session is fragile: 12-23.** It was published as Choppy before the 12-24
open, then as Caution during that day. Its 12 eligible signals exist only on
the first reading. The rule uses the first, and that session is reported
separately.

### 1.4 Gate and sizing

- **A+ only, in every regime.** The live gate lets B through in Trending; the
  question is about A+.
- **Size: 6.5% of 97,500, whole shares, rounded down, on the signal close.**
  It is the band's midpoint and the constant in every earlier study. The 36
  real entries since 2026-08-20 average 6.35% (5.75% to 6.66%).
- **No partial sizes.** If 6.5% does not fit, the entry is skipped.
- **R28 at market value on the signal close:** the group stays within 20% and
  3 names including the new one, and total deployed stays within the ceiling.
- **Cash cannot go negative.**
- **One position per name.** An A+ on a held name is ignored. A sold name may
  be bought again on a later A+.
- **A ceiling downshift sells nothing.** It blocks entries.
- **R21** (no same-day entry after a related stop-out) is not applied. The
  engine has never computed it.

### 1.5 Choosing among signals

Some closes carry up to 20 A+ for at most seven slots, so this rule matters as
much as sizing.

**Highest stored `quality_score`, then lowest extension in ATR, then ticker.**
This is `backtest_systems.py`'s existing score order. Scores tie often: on
12-02, five of seven shared the top score. So 1,000 seeded random orderings
are reported beside the headline as a band.

### 1.6 Degraded bakes

**Settle bake for session D:** the last bake that (a) grades the board on D's
close, (b) has a regime replay ending on D, and (c) was published before the
next session's 09:30 ET open. The appendix fixes all of them by commit.

| Session | Entries | Exits |
|---|---|---|
| Complete | Taken | Next open |
| **Late:** D was first graded after the next open | **Skipped.** Nobody could have acted at that open | First open after publication |
| **None:** no bake ever graded D | **Skipped** | D's close is stepped from the tape; first open after the next complete bake |

Entries are skipped and exits are caught up because that is what D-018 does
live: a missed close still fires its stop, and a stale grade is never chased.
Nothing aborts the run.

### 1.7 Doctrine

As committed at `ea37282`: 1.8×ATR guard, SMA20 close stop, A+ thresholds,
R28 limits, `score_stock_v2`. No open proposal is included, and the
guard-widening question is a separate study.

---

## 2. Feasibility inventory

### 2.1 Sessions

**61 sessions. 55 complete, 4 late, 2 with none.**

- **Late:** 11-05, 11-11, 11-12, 12-02. They hold 44 of the 226 eligible A+
  signals, so the skip rule is not a detail.
- **None:** 11-20 and 12-15. Both fell in Risk-off, so no entry is lost.

**Ten bakes were unpriced.** Nine priced nothing: `ceed74a`, `0265ef9`,
`eae4a27`, `6d0646c`, `5de181b`, `824afc4`, `0c22e85`, `a7ffb2d`, `1ccd9c3`.
`b94cc1a` graded the board but lost every tracked name. All ten ran between
20:00 and 01:30 ET.

**In all ten the regime also sits one session behind without saying so.** `824afc4` is the dangerous one: published on the night of 11-19, it says
Choppy 50% when that day's close was Risk-off 5%. `d5005cf` (12-23, 14:27 ET)
has the same regime lag with its grades intact.

### 2.2 Grades: stored, no recompute needed

Each bake stores a grade for every scanned name it does not track. Running
`grade_setup` on the same bake's stored inputs reproduces **6,555 of 6,555**
candidate grades and **330 of 330** watch-list grades. Both count as
published signals: MRNA was A+ on the watch list on 10-12 and 10-13 without
being in the scan.

Holdings get no stored grade. Their inputs are stored whenever they are in the
scan, so the same function fills the gap. That matters because the ledger ran
late: the engine believed NTAP, APA, CRL and WAT were held until 12-28, weeks
after they were sold.

**Do not use `data/grade_history.json`.** It is keyed by UTC calendar day, not
by the close graded. It has no row for five sessions with a complete bake, and
for 13 other sessions its row differs from the settle bake.

### 2.3 Ladder states: stored for the real book only

- **The 14 start names: complete.** Every session up to each first
  `EXIT_FIRED` has a stored verdict.
- **Any other name the replay buys: no stored state.** Exits need one test,
  close against SMA20. Both numbers are stored while the name stays in the
  scan, and names leave at the weekly rotation. Of 140 eligible signal spells,
  34 lose their row within five sessions, 66 within ten, and 27 never do.

So **entries replay from the record, and some exits must be recomputed from
prices.** That is weaker than a pure replay but limited: the test needs no
grade, universe, score or regime.

**Parity gate:** wherever a stored close and SMA20 exist, the recomputed
verdict must match. Any mismatch is listed and both readings are carried. A
mismatch on a start-book trigger stops the run.

### 2.4 Universe: historical, confirmed

Each bake carries its own 15 groups and 50 to 79 names. The parity check used
only those, never today's list. Names dropped later, as ARWR was, are still
there in the bakes that had them.

### 2.5 Opening prices: not stored

No bake stores an open. Both arms need an outside price tape. It is fetched
once, before the run, for the eligible names, the start book, SPY and SGOV,
adjusted as of each trade date, and its hash is recorded here first.

---

## 3. Signals fired and signals taken

Closes from 10-01 to 12-24, which are the ones fillable inside the window:

| | Name-days | Spells | Names |
|---|---|---|---|
| A+ published | 238 | 148 | 92 |
| Less ARM, and names the operator already held | −12 | −8 | −7 |
| **Eligible** | **226** | **140** | **85** |
| **Taken** | **1** | **1** | **1** |

A spell is a run of consecutive sessions at A+. The one taken is **APA**, A+
on the 10-08 close and bought 10-09. For contrast, on the 9-30 close nine
names were A+ and the operator bought eight of them the next day.

**One in 226 overstates the disobedience.** The gate would have refused many:

- **43** came on closes through 10-13, while the start book alone left no room
  for a 6.5% position under the 50% ceiling. **APA is one of them. The gate would have refused the only
  entry the operator made.**
- **44** came on late sessions.
- The other **139** compete for at most seven slots in Choppy and 13 in
  Trending.

**Exits.** All 14 start names and APA fired. **Three of the 15 first fires were
sold in the doctrine's session:** MCHP, ANET and CRL.

---

## 4. Arm B: not buildable from the census as it stands

**1. There is no census dataset.** The delays are sentences in ledger notes.
No row has a trigger, open, gap or delay field, and some notes give no figure.

**2. The quoted range is out of date.** Rebuilt from fills, committed triggers
and the tape, the delay on system-stop exits is:

| Rows | n | Delay | Adverse |
|---|---|---|---|
| Sold before 2026-10-01 | 37 | −$1,423.46 | 33 |
| AAPL, sold 2026-10-01 | 1 | −$19.44 | 1 |
| Sold inside the window | 13 | −$2,148.29 | 10 |
| **All** | **51** | **−$3,591.18** | **44** |

CRWD is priced at its intended order, as `order_entry_errors` requires. No
27- or 28-row subset giving −$1,072 to −$1,221 was found.

**3. It has no entry side.** It measures exits only. Arm B needs a delay on
entries too, and nothing in the census supplies one.

**4. Using all of it would be circular.** The window's 13 exits are 60% of the
delay dollars, and they are the same trades Arm B would be compared with.
Applying them would rebuild reality and call it a replay.

### What would unblock it

**Exit leg, buildable now:** the 37 rows sold before 2026-10-01 only, first
committed as a table with its hash. Each replay exit draws one whole row: its
sessions late (32 at zero, 2 at one, 2 at two, 1 at three) and its slippage
against the open of the day it sold. 2,000 seeded draws, reported as a median
and a 5–95% band.

**Entry leg, needs a ruling:**

- **(a) Build an entry table from real entries** made before 2026-10-01, the
  same way. The record supports it: of the 53 entries since 2026-07-20, 46
  were A+ on the last bake before the fill. Entries made before 2026-10-01
  filled at a median of 1 bp above that day's open (46 of the 47 have a usable
  open). **Recommended:** it is measured, not invented.
- **(b) Fill entries at the open, as in Arm A,** and call the arm "exit delay
  only".

**Neither option models participation.** A delay table says how late a trade
was, not whether it was made. Arm B will take every signal the gate allows; the
operator took one. **Arm B minus reality will therefore be mostly about
whether trades were taken, and only slightly about how late.** The report must
say so beside the number.

---

## 5. Baselines

All three start from the same notional equity at the 2026-10-01 close.

1. **The real book.** The 14 names and APA at their recorded fills, from the
   same marks. The account's own net figure also contains ARM, MRVL (including
   a purchase on 11-05), SGOV and any transfers, none of which the replay
   trades. So the comparison is system part against system part. The difference
   can be added to the account's figure outside this repo, never in it.
2. **SPY,** bought at the 10-02 open, total return.
3. **SGOV,** same dates, total return. Nearly all of its return is
   distributions, so it cannot be measured on price alone.

## 6. Reporting

**Headline: Arm B minus the real book.** Arm A minus the real book is a
ceiling, close to a tautology, and is never quoted alone.

Every difference is split into two legs that are never pooled:

- **Inherited:** the 14 start names, sold on the rule instead of when they
  were sold.
- **New entries:** everything bought after 10-01.

Sensitivities, none of which can replace the headline: size at 5% and 8%; the
random-order band; late sessions treated as on time; 12-23 left out.

| Outcome | Reading |
|---|---|
| Arm B beats the real book and passes section 7 | Following the rules would have helped **in this window** |
| The sign changes inside the random-order band | Unresolved |
| Arm B trails the real book | Staying out beat the system in this window |

## 7. What would make this result untrustworthy

Any one of these is reported in the first paragraph, not a footnote:

1. **Three positions supply more than half the gap.** FRAGILE, by house rule.
2. **The sign flips** at 5% or 8% size, or inside the random-order band.
3. **The inherited leg supplies more than half the gap.** Then it re-measures
   late exits already on record and says little about the signals.
4. **The new-entry leg is strongly positive.** Layer A found A+ names returned
   less than B or C over 848,328 ticker-days. A few weeks of the opposite is
   more likely luck than a discovery.
5. **Arm B beats Arm A.** Delay does not help. Suspect a bug or noise.
6. **The gain depends on 12-23 or on late sessions.**
7. **It beats the real book but not SGOV.** Then the real book did badly. That
   does not make the system good.

**Expected, on the record so it can be wrong:** Arm A above Arm B above the
real book, most of the gap in the inherited leg, and the new-entry leg near
zero or negative.

## 8. What it cannot show

- **One path, one window.** There is no distribution over other quarters.
- **Few names decide it.** At most 7 to 13 positions are open at once.
- **The start is not neutral.** It is a 90.1%-deployed book the gate would have
  refused, 12 of 14 names in technology hardware, software, chips or
  electronics.
- **The gate was shut for much of it:** by the inherited book until mid-October
  and by the regime for most of 11-19 to 12-22.
- **No market impact,** and no effect of these trades on later prices.
- **Not a test of any rule change.**
- **Financing is unchecked.** Whether the account's real cash would have
  covered a 90% Trending book needs the broker record, outside this repo.

**A premise corrected.** The request cites a 19-session unexecuted stop. That is
the drift counter for NTAP on 11-25 (`49c2d9c`), read from a ledger that did
not know NTAP had been sold on 10-30, one session after the exit that governed
it. The longest an exit stayed in force and unexecuted was eight sessions:
NTAP's first, due 10-16 and withdrawn by a return to HELD on the 10-27 close.
Among exits that were never withdrawn it was five: HPE, PANW and APH.

---

## Appendix: settle bake for every session

Fixed before any result. "A+" counts eligible signals as defined in section 3.
Late sessions show the first bake that graded them.

| Close | Class | Bake | Published (ET) | Regime and ceiling used | A+ |
|---|---|---|---|---|---|
| 10-01 | complete | `c61c508` | 10-01 18:55 | Choppy 50 | 12 |
| 10-02 | complete | `c6f2618` | 10-02 18:15 | Choppy 50 | 8 |
| 10-05 | complete | `ceeb2fa` | 10-05 21:41 | Choppy 50 | 7 |
| 10-06 | complete | `13d86f9` | 10-06 18:53 | Choppy 50 | 5 |
| 10-07 | complete | `07409cb` | 10-07 19:35 | Choppy 50 | 2 |
| 10-08 | complete | `64ddb07` | 10-08 19:45 | Choppy 50 | 1 |
| 10-09 | complete | `54051b9` | 10-09 18:55 | Choppy 50 | 0 |
| 10-12 | complete | `2ffa615` | 10-12 22:43 | Choppy 50 | 3 |
| 10-13 | complete | `d0669a5` | 10-13 19:27 | Choppy 50 | 5 |
| 10-14 | complete | `ca23097` | 10-14 17:16 | Choppy 50 | 2 |
| 10-15 | complete | `cffe1bc` | 10-15 19:19 | Choppy 50 | 1 |
| 10-16 | complete | `657b3eb` | 10-16 18:38 | Choppy 50 | 0 |
| 10-19 | complete | `eef438d` | 10-19 18:52 | Choppy 50 | 0 |
| 10-20 | complete | `0814720` | 10-20 19:56 | Choppy 50 | 1 |
| 10-21 | complete | `1417557` | 10-21 17:15 | Choppy 50 (published Trending 90, fallback) | 1 |
| 10-22 | complete | `228d339` | 10-22 17:11 | Choppy 50 | 2 |
| 10-23 | complete | `f1b4185` | 10-23 19:31 | Choppy 50 | 1 |
| 10-26 | complete | `df136e4` | 10-26 19:07 | Choppy 50 | 5 |
| 10-27 | complete | `c74add0` | 10-27 18:38 | Choppy 50 | 1 |
| 10-28 | complete | `049bcf7` | 10-28 18:52 | Choppy 50 | 7 |
| 10-29 | complete | `1c4ef4c` | 10-29 19:06 | Trending 90 | 5 |
| 10-30 | complete | `f5e0858` | 10-30 18:34 | Trending 90 | 2 |
| 11-02 | complete | `20b2b55` | 11-02 17:08 | Choppy 50 | 4 |
| 11-03 | complete | `ccef9fb` | 11-03 19:26 | Choppy 50 | 2 |
| 11-04 | complete | `968fd1a` | 11-04 19:59 | Choppy 50 | 6 |
| 11-05 | late | `cd12c76` | 11-06 14:51 | Choppy 50 | 9 |
| 11-06 | complete | `4ac4c64` | 11-06 18:56 | Choppy 50 | 8 |
| 11-09 | complete | `57b685a` | 11-09 17:52 | Choppy 50 | 15 |
| 11-10 | complete | `dcd8567` | 11-10 19:40 | Choppy 50 | 14 |
| 11-11 | late | `2ad95c0` | 11-12 15:39 | Choppy 50 | 20 |
| 11-12 | late | `db82477` | 11-13 15:19 | Choppy 50 | 8 |
| 11-13 | complete | `2b9d857` | 11-13 19:58 | Trending 90 | 10 |
| 11-16 | complete | `2d75f18` | 11-16 17:44 | Trending 90 | 8 |
| 11-17 | complete | `d08caf0` | 11-17 22:06 | Trending 90 | 6 |
| 11-18 | complete | `aa448c0` | 11-18 21:33 | Choppy 50 | 3 |
| 11-19 | complete | `90f666d` | 11-19 16:10 | Risk-off 5 | 0 |
| 11-20 | none | — | — | carried: Risk-off 5 | — |
| 11-23 | complete | `ce900a9` | 11-23 19:35 | Risk-off 5 | 0 |
| 11-24 | complete | `378a8f1` | 11-24 17:54 | Risk-off 5 | 0 |
| 11-25 | complete | `16bcada` | 11-26 17:06 | Risk-off 5 | 0 |
| 11-27 | complete | `d3990d4` | 11-27 16:48 | Risk-off 5 | 0 |
| 11-30 | complete | `e953813` | 11-30 22:32 | Risk-off 5 | 0 |
| 12-01 | complete | `5cc0e1f` | 12-02 06:34 | Choppy 50 | 5 |
| 12-02 | late | `2fcc5a9` | 12-03 10:35 | Choppy 50 | 7 |
| 12-03 | complete | `6555183` | 12-04 03:47 | Choppy 50 | 7 |
| 12-04 | complete | `959f739` | 12-04 22:02 | Caution 25 | 0 |
| 12-07 | complete | `384bd98` | 12-07 21:46 | Risk-off 5 | 0 |
| 12-08 | complete | `8a64eaa` | 12-08 18:54 | Risk-off 5 | 0 |
| 12-09 | complete | `e8b763a` | 12-09 22:55 | Risk-off 5 | 0 |
| 12-10 | complete | `285f26f` | 12-11 01:23 | Risk-off 5 | 0 |
| 12-11 | complete | `71fd109` | 12-12 01:22 | Risk-off 5 | 0 |
| 12-14 | complete | `1f315c5` | 12-15 05:32 | Risk-off 5 | 0 |
| 12-15 | none | — | — | carried: Risk-off 5 | — |
| 12-16 | complete | `5de7ca8` | 12-16 16:31 | Risk-off 5 | 0 |
| 12-17 | complete | `ed7b5d2` | 12-17 17:06 | Risk-off 5 | 0 |
| 12-18 | complete | `b760fbb` | 12-18 19:54 | Risk-off 5 | 0 |
| 12-21 | complete | `3af1925` | 12-21 21:48 | Risk-off 5 | 0 |
| 12-22 | complete | `a82785e` | 12-22 19:09 | Caution 25 | 0 |
| 12-23 | complete | `b40ed38` | 12-23 18:48 | Choppy 50 | 12 |
| 12-24 | complete | `56eca4b` | 12-25 18:26 | Choppy 50 | 11 |
| 12-28 | complete | `821057d` | 12-28 18:11 | Choppy 50 | 14 |

---

# AMENDMENT 1: Arm B's entries fill at the open

**Ruled by the operator 2026-12-29, before any result existed.** No replay fill,
exit or profit had been computed when this was committed. Everything above
stands unedited, except for a pointer added under the title. Where the two
differ, this amendment governs.

**Status: Arm B is specified and no longer blocked. The run is not authorised
by this amendment.** The price tape (2.5) must still be fetched once and its
hash recorded here first.

## A1. The ruling

Section 4 offered (a) an entry table built from real entries, recommended, or
(b) entries at the open. **The operator chose (b).** Arm B's entries fill at the
next session's open plus 5 bps, exactly as in Arm A.

**Arm B is renamed "exit delay only", and every report uses that name.** It
says nothing about late entries.

## A2. The exit leg

- **Source:** the 37 system-stop sales made before 2026-10-01, in the table
  below. The 13 sales inside the window and AAPL's (sold 2026-10-01) are
  excluded.
- **Draw:** each replay exit draws one whole row, with replacement. The
  sessions late and the slippage stay together. The 14 start names draw from
  the table too, never from their own real delay.
- **Sale day:** Arm A's exit session, plus the row's sessions late.
- **Price:** that day's open × (1 + slippage). **The 5 bps is not added,**
  because these are real fills and already contain the cost.
- **Until sold,** the position keeps its cash, its group slot and its share of
  the ceiling, and a new A+ on it is ignored.
- **A drawn exit is final.** A return to HELD while it waits does not cancel it.
- **If the sale day falls after 2026-12-28,** the position is marked at the
  12-28 close.
- **At one open, exits still go before entries,** so proceeds fund that day's
  entries. This is slightly generous, since the slippage implies a sale after
  the open.
- **Draws:** 2,000. Draw *i* uses a generator seeded with 20261229 + *i*,
  consumed in order of the session each exit falls due, then ticker. Reported
  as a median and a 5–95% band.

## A3. What this does to the headline

**Arm B will sit close to Arm A by construction.** 32 of the 37 rows were sold
in the doctrine's own session. The average slippage is -63.3 bps (median
-38.6), about $40 on a 6.5% position. This is arithmetic on the table, not a
replay result.

Two consequences, both to be stated beside the number:

1. Section 6 calls Arm A minus the real book "close to a tautology". **Much of
   that now applies to Arm B as well.** Both arms are always shown together.
2. The window's own exits ran later than the table. Measured the same way,
   from the trigger that governed the sale, 5 of the 13 system-stop sales were
   on time, against 32 of 37 here. So Arm B minus the real book holds
   **trades not taken, plus this window's extra lateness.** The two legs in
   section 6 keep those apart.

Section 7, item 5 is narrowed. Arm B's median beating Arm A by a little can
come from a kept slot changing a later entry. It is still reported first, with
the position that caused it.

## A4. Limits of the table

- **It understates delay.** Each row is measured from the trigger that governed
  the sale. An exit that fired, was ignored and then withdrew leaves no trace.
  The stored bakes show one: BIIB fired on the 2026-08-11 close (`993a132`) and
  returned to HELD on 08-12 (`f0c8b7f`). Its row counts as on time, against its
  September trigger. Twelve rows have no stored `EXIT_FIRED` to check against,
  so there may be others.
- **37 rows, clustered.** They come from about eleven weeks, with several on the
  same days. Two of them (APH and PWR) slipped about 3%.
- **CRWD** is priced at its intended order, 189.085, as `order_entry_errors`
  requires. **APH** is shown at pre-split prices.

## A5. The table

`Late` is sessions after the doctrine's session. `Slip` is the fill against the
open of the day it sold, in bps; negative is worse than the open.

**SHA-256:** `41b7c707dd2d9f98dc68bc0e97238b5e49fa253630fe410e868c9cff2486cbc8`

The hash is taken over the 37 rows in the order shown, joined by newlines with
none at the end, each as `ticker,entered,trigger,sold,late,slip`.

| Ticker | Entered | Trigger close | Sold | Late | Slip | Open | Fill |
|---|---|---|---|---|---|---|---|
| BIIB | 2026-07-06 | 2026-07-08 | 2026-07-09 | 0 | -98.5 | 198.92 | 196.96 |
| IWM | 2026-07-06 | 2026-07-08 | 2026-07-09 | 0 | -7.6 | 295.27 | 295.045 |
| ARWR | 2026-07-06 | 2026-07-10 | 2026-07-13 | 0 | -109.6 | 74.82 | 74.0 |
| CRWD | 2026-07-20 | 2026-07-22 | 2026-07-23 | 0 | -22.4 | 189.51 | 189.085 |
| GEN | 2026-08-12 | 2026-08-17 | 2026-08-18 | 0 | -71.8 | 27.86 | 27.66 |
| APH | 2026-08-13 | 2026-08-18 | 2026-08-19 | 0 | -308.6 | 162.0 | 157.0 |
| MPWR | 2026-08-17 | 2026-08-18 | 2026-08-19 | 0 | -57.5 | 1321.12 | 1313.52 |
| VSAT | 2026-08-12 | 2026-08-18 | 2026-08-19 | 0 | -6.5 | 76.88 | 76.83 |
| CFG | 2026-08-17 | 2026-08-19 | 2026-08-20 | 0 | -66.7 | 70.51 | 70.04 |
| DELL | 2026-08-10 | 2026-08-19 | 2026-08-20 | 0 | -73.8 | 439.24 | 436.0 |
| MET | 2026-08-10 | 2026-08-19 | 2026-08-20 | 0 | -15.8 | 94.94 | 94.79 |
| TSM | 2026-08-14 | 2026-08-19 | 2026-08-20 | 0 | -14.7 | 408.6 | 408.0 |
| NET | 2026-08-10 | 2026-08-20 | 2026-08-21 | 0 | 5.0 | 280.86 | 281.0 |
| PWR | 2026-08-13 | 2026-08-21 | 2026-08-24 | 0 | -294.8 | 637.34 | 618.55 |
| HPQ | 2026-07-20 | 2026-08-24 | 2026-08-25 | 0 | -24.4 | 28.7 | 28.63 |
| FANG | 2026-08-17 | 2026-08-25 | 2026-08-26 | 0 | -10.6 | 197.93 | 197.72 |
| LLY | 2026-08-24 | 2026-08-26 | 2026-08-27 | 0 | -16.3 | 1182.25 | 1180.318 |
| EOG | 2026-08-20 | 2026-08-27 | 2026-08-28 | 0 | -102.4 | 144.75 | 143.267381 |
| AMCR | 2026-08-25 | 2026-08-27 | 2026-08-31 | 1 | -36.7 | 46.34 | 46.17 |
| CGON | 2026-08-10 | 2026-08-28 | 2026-08-31 | 0 | -160.6 | 74.09 | 72.9 |
| ELV | 2026-08-25 | 2026-08-28 | 2026-08-31 | 0 | -51.8 | 393.94 | 391.9 |
| RVMD | 2026-08-21 | 2026-08-31 | 2026-09-01 | 0 | -38.6 | 204.64 | 203.8501 |
| LITE | 2026-08-28 | 2026-09-01 | 2026-09-02 | 0 | -154.2 | 867.714 | 854.33 |
| FTNT | 2026-08-31 | 2026-09-02 | 2026-09-03 | 0 | -21.9 | 157.5 | 157.155 |
| BIIB | 2026-08-10 | 2026-09-08 | 2026-09-09 | 0 | 133.3 | 210.5 | 213.3056522 |
| BMY | 2026-08-24 | 2026-09-08 | 2026-09-09 | 0 | -9.3 | 64.57 | 64.51 |
| CNC | 2026-09-03 | 2026-09-08 | 2026-09-09 | 0 | -2.3 | 64.44 | 64.425 |
| MSI | 2026-08-21 | 2026-09-03 | 2026-09-09 | 2 | -19.2 | 463.85 | 462.96 |
| EQT | 2026-08-26 | 2026-09-11 | 2026-09-14 | 0 | -126.6 | 54.51 | 53.82 |
| JNJ | 2026-08-27 | 2026-09-09 | 2026-09-14 | 2 | -93.5 | 271.0 | 268.465 |
| TRGP | 2026-09-02 | 2026-09-11 | 2026-09-14 | 0 | -105.8 | 292.9 | 289.8 |
| WMB | 2026-09-02 | 2026-09-10 | 2026-09-14 | 1 | -125.7 | 72.51 | 71.5986 |
| SLB | 2026-08-20 | 2026-09-14 | 2026-09-15 | 0 | 41.8 | 53.79 | 54.015 |
| SMCI | 2026-08-28 | 2026-09-14 | 2026-09-15 | 0 | -152.4 | 36.74 | 36.18 |
| OKE | 2026-09-02 | 2026-09-15 | 2026-09-16 | 0 | -7.3 | 93.35 | 93.2822 |
| HPQ | 2026-09-03 | 2026-09-22 | 2026-09-23 | 0 | -84.2 | 32.34 | 32.0677 |
| DVN | 2026-08-17 | 2026-09-21 | 2026-09-25 | 3 | -28.9 | 47.84 | 47.7018 |

---

# AMENDMENT 2: the price tape, and readings fixed before the run

**Written 2026-12-29, after the operator said to run it and before any replay
result was computed.** The engine existed when this was written, but only its
gates had been run. They print no replay value.

## B1. The tape

- **SHA-256:** `07f2e5eb96b24990b3a62f35628c822d034cbd346ab80992bbf4217e0a3c2e42`
- One fetch from Yahoo, 2026-12-29: daily bars from 2026-08-20 to 2026-12-28,
  9,090 rows. It is cached locally and not committed, like every raw pull here.
- It covers 101 of the 102 names wanted: the start book, APA, SPY, SGOV and
  every name graded A+.
- **`TECH` is missing** because it has since been delisted. It was A+ on four
  closes. Its fills use the last stored close before the fill. In the stored
  bakes it never moved more than 24 bps in a day.
- **SNDK split 8-for-1 on 2026-11-20.** Prices before that are converted back
  to what traded, and a share count held across the date is multiplied by 8.

## B2. Gates passed before this was committed

| Gate | Result |
|---|---|
| Stored grades re-derive, settle bakes | 3,644 of 3,644 |
| Eligible A+ match the appendix | every session |
| 10-21 has the same A+ when regraded under Choppy | yes |
| Opening cash | 3.84% of base |
| First exit of all 14 start names matches the stored ladder | 14 of 14 |
| Exit verdict, tape against stored bake | 2,620 of 2,622 |

The two verdict mismatches are **OKE on 11-02** and **AMGN on 12-23**. In both
the stored bake says exit and the tape says hold. As 2.3 requires, both
readings are carried: the headline uses the stored verdict wherever there is
one, and the run is repeated with the tape's verdict throughout.

## B3. Readings the text left open

1. **Room freed at an open counts at that open.** Positions sold at an open are
   removed before the gate is applied to that open's entries. The rest are
   marked at the signal close. An Arm B position still waiting to be sold
   counts in full.
2. **Signals come from the replay's own book.** A name the operator held but the
   replay does not is eligible, using the re-derived grade from 2.2.
3. **Group** is the one in that session's bake, or the last one seen if the name
   has left the scan.
4. **Exit draws** are consumed by trigger session, then ticker. Draws are
   independent, so this cannot change the distribution.
5. **Random-order band:** 1,000 orderings, reshuffled every session, seeded with
   21261229 + *i*. In Arm B, ordering *i* is paired with exit draw *i*. "The
   sign changes" means the 5th and 95th percentiles have different signs.
6. **Legs.** Each position's profit runs from its 10-01 mark, or its entry fill,
   to its sale or the 12-28 close. A leg is the replay's sum less the real
   book's. APA is the real book's only new entry. The two legs add up exactly
   to the gap.
7. **FRAGILE** is judged by name: the three largest contributions in the gap's
   own direction, against half the gap. Arm B uses each name's average over the
   2,000 draws.
8. **SPY and SGOV** are bought at the 10-02 open plus 5 bps, with distributions
   reinvested.
9. **The real book** uses recorded fills with nothing added.
