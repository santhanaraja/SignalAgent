# D-024 — What the 97,500 is: the account's net value on 2026-07-13

| | |
|---|---|
| **ID** | D-024 |
| **Date** | 2026-12-28 |
| **Status** | Ruled — the number is explained, not changed |

## Context

`account_capital_usd: 97500` was typed into `framework/config.yaml` on
2026-07-13 at 14:56 ET (`7b7812a`) as "the account's real capital". Every
percent-of-capital figure in the ledger and every R28 limit divides by it,
and nobody had written down what it was. On 2026-12-28 the broker's full
history arrived, covering the account from before it was funded, and the
number could be tested.

**This repository is public.** The broker record, and every account-level
figure read from it, is held outside the repo. This record states the method
and the result, not the amounts.

## Options considered

| Option | Why (not) |
|---|---|
| The total paid into the account | Rejected: does not match |
| That total less the purchases made outside the system | Rejected: does not match |
| The account's net value on 2026-07-13 | **Ruled** |
| An arbitrary round figure | Rejected: the match below falls on the day the number was typed |

## Evidence

For each of the 37 session closes from 2026-05-26 to 2026-07-17, everything
the account held was priced at the raw market close and its cash added, from
the broker's record.

- **Only 2026-07-13 lands within $51 of 97,500.** The next-nearest session is
  more than twice as far away.
- **It is the day the number was typed.** That is what makes a coincidence
  unlikely, more than the distance does.
- **The 29 ARWR bought back that afternoon are not a holding.** They closed an
  oversell made that morning (`schema_notes.order_entry_errors`). Counting
  them as held breaks the match.

Nobody recorded the screen the number was read from, so this is a strong
inference from prices and not a document.

## Ruling + rationale

97,500 is the account's net value on 2026-07-13, rounded to the nearest
hundred, **outside positions included**. The value stays as it is. The
operator asked for the derivation to be written down, not for a new base.

## Consequences

- **The ledger's total over 97,500 counts three trades twice.** The base is
  already net of the July ARWR, IWM and BIIB losses. On 2026-12-29 `closed[]`
  totals −$11,001.37, which is −11.28% of 97,500. Leaving out those three rows
  it is −$9,618.09, or −9.86%.
- **Not all of the base is the system's to deploy.** ARM (bought 2026-05-22 @
  306.8499) and MRVL (bought 2026-06-02 @ 283.11 and 2026-06-03 @ 304.75) are
  in the account's value and are not system positions. Their weight in it is
  not stated here.
- **R28's limits are looser than they read.** They are percentages of a July
  figure, and the account has lost money since. The config comment says to
  correct the number if the account moves; that is the operator's call and is
  not made here.
- `capital_usd_at_exit` on every closed row stays 97,500, so stored
  percentages still recompute.

## Revisit triggers

- Money moves in or out of the account.
- A decision to re-enter: the first new holding is sized against this number.
- `account_capital_usd` changes. Record the new value's date and method here,
  never its constituents.

## Retest recipe

The base cannot be re-derived from this repository, on purpose. The broker
record is needed for that. What can be checked here is the ledger against the
broker's trades, and that no account figure has been committed:

```
python3 test_broker_reconcile.py
python3 test_no_account_figures.py
```

## Links

- Set by: `7b7812a` (2026-07-13), PER-508 Phase 0
- Ledger: `framework/state/positions.json`, `schema_notes.capital_base`,
  `outside_the_system`, `order_entry_errors` and `full_window_reconciliation`
- Limits that divide by it: [D-007](D-007-theme-layer-retirement.md),
  [D-008](D-008-gauge-b-architecture.md) Q4
