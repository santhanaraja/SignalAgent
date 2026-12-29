#!/usr/bin/env python3
"""Obedience replay — docs/backtest-obedience-prereg.md, Amendments 1 and 2.

What would the system's part of the book be worth on the 2026-12-28 close if
every A+ entry and every EXIT_FIRED had been taken mechanically, inside R28?

  --gates   prove the inputs and the accounting; prints no replay result
  (none)    gates, then the run; writes docs/backtest-obedience-results.json

Inputs, all fixed: the settle bakes and the exit-delay table are read from the
pre-registration itself, bakes and ledger from their commits, prices from a
gitignored tape whose hash is asserted.
"""
import csv, datetime as dt, functools, hashlib, json, math, multiprocessing, os, random, re, statistics as st
import subprocess, sys
from collections import defaultdict
from zoneinfo import ZoneInfo

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import yaml  # noqa: E402
from framework.position_signals import PositionSignalEngine  # noqa: E402

TAPE = os.path.join(REPO, "data/backtest_cache/obedience/tape.csv")
TAPE_SHA = "07f2e5eb96b24990b3a62f35628c822d034cbd346ab80992bbf4217e0a3c2e42"
PREREG = os.path.join(REPO, "docs/backtest-obedience-prereg.md")
LEDGER_COMMIT, START_BAKE = "ea37282", "b20e84a"
BASE, SIZE, COST = 97500.0, 0.065, 0.0005
GROUP_PCT, GROUP_N = 0.20, 3
OUTSIDE = {"ARM", "MRVL"}
DRAWS, ORDERS, SEED, ORDER_SEED = 2000, 1000, 20261229, 21261229
ET = ZoneInfo("America/New_York")
RISK_ON_10_21 = ("2026-10-21", 50.0)


def git_json(commit, path):
    return json.loads(subprocess.run(
        ["git", "-C", REPO, "show", f"{commit}:./{path}"],
        capture_output=True, text=True, check=True, cwd=REPO).stdout)


# ------------------------------------------------------------------ inputs
def load_prereg():
    text = open(PREREG).read()
    app = text.split("## Appendix: settle bake for every session")[1].split("# AMENDMENT 1")[0]
    sessions = []
    for m in re.finditer(r"^\| (\d\d)-(\d\d) \| (complete|late|none) \| (\S+) \| (.+?) \| (.+?) \| (\S+) \|$", app, re.M):
        mo, d, cls, bake, pub, reg, n = m.groups()
        sessions.append(dict(d=f"2026-{mo}-{d}", cls=cls, bake=bake.strip("`") if cls != "none" else None,
                             pub=None if cls == "none" else pub,
                             ceil=float(re.search(r"(?:Choppy|Trending|Caution|Risk-off) (\d+)", reg).group(1)) / 100,
                             n=None if n == "—" else int(n)))
    a5 = text.split("## A5. The table")[1]
    rows = []
    for line in a5.split("\n"):
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 8 and re.match(r"2026-", c[1]):
            rows.append(c[:6])
    sha = re.search(r"\*\*SHA-256:\*\* `(\w+)`", a5).group(1)
    assert hashlib.sha256("\n".join(",".join(r) for r in rows).encode()).hexdigest() == sha, "exit table hash"
    return sessions, [(int(r[4]), float(r[5]) / 1e4) for r in rows]


class Tape:
    def __init__(self):
        raw = open(TAPE).read()
        assert hashlib.sha256(raw.encode()).hexdigest() == TAPE_SHA, "tape moved"
        self.o, self.c, self.div, self.split = {}, {}, {}, defaultdict(list)
        days = set()
        for r in csv.DictReader(raw.splitlines()):
            k = (r["ticker"], r["date"])
            self.o[k], self.c[k] = float(r["open"]), float(r["close"])
            if float(r["dividend"]): self.div[k] = float(r["dividend"])
            if float(r["split"]): self.split[r["ticker"]].append((r["date"], float(r["split"])))
            days.add(r["date"])
        self.days = sorted(days)

    def f(self, t, d):
        """As-traded price = tape price x every split still to come."""
        x = 1.0
        for sd, r in self.split.get(t, ()):
            if d < sd: x *= r
        return x

    def verdict(self, t, d):
        """(close, SMA20) as the engine saw them: prior bars cut by each
        dividend already ex on d."""
        i = self.days.index(d); w = self.days[i - 19:i + 1]
        if any((t, x) not in self.c for x in w) or len(w) < 20: return None
        fac, vals = 1.0, []
        for j in range(19, -1, -1):
            vals.append(self.c[(t, w[j])] * fac)
            dv = self.div.get((t, w[j]))
            if dv: fac *= 1 - dv / self.c[(t, self.days[self.days.index(w[j]) - 1])]
        return self.c[(t, d)] * self.f(t, d), sum(vals) / 20 * self.f(t, d)


def load_bakes(sessions):
    cfg = yaml.safe_load(open(os.path.join(REPO, "framework/config.yaml")))
    eng = PositionSignalEngine(cfg, fetcher=None)
    parity = [0, 0]
    for s in sessions:
        s["aplus"], s["stored"], s["groups"], s["state"] = {}, {}, {}, {}
        if not s["bake"]: continue
        f, sig = git_json(s["bake"], "public/framework.json"), git_json(s["bake"], "data/signals.json")
        today = dt.datetime.fromisoformat(f["generated_at"]).astimezone(ET).date()
        s["generated"] = dt.datetime.fromisoformat(f["generated_at"]).astimezone(ET)
        sel = {g["name"] for g in sig["groups"]}
        brk = {g["name"]: g.get("breaker_status") for g in sig["groups"]}
        grades = eng.grade_candidates(sig, sel, brk, f["regime"]["regime"], set(), today=today)
        stored = f.get("candidate_grades") or {}
        for t, v in stored.items():
            parity[1] += 1; parity[0] += grades.get(t, {}).get("grade") == v["grade"]
        if s["d"] == RISK_ON_10_21[0]:       # published on the fallback basis
            again = eng.grade_candidates(sig, sel, brk, "Risk-on / Choppy", set(), today=today)
            s["regrade_same"] = {t for t, v in again.items() if v["grade"] == "A+"} == \
                                {t for t, v in grades.items() if v["grade"] == "A+"}
        feat = {}
        for g in sig["groups"]:
            for x in g["stocks"]:
                gi = x.get("grade_inputs") or {}
                s["groups"][x["ticker"]] = g["name"]
                if gi.get("close") is not None and gi.get("sma20") is not None:
                    s["stored"][x["ticker"]] = (gi["close"], gi["sma20"])
                    feat[x["ticker"]] = (gi.get("quality_score"), (gi["close"] - gi["sma20"]) / gi["atr14"])
        tracked = f["position_signals"]["tickers"]
        s["state"] = {t: v.get("state") for t, v in tracked.items() if v.get("kind") == "holding"}
        for t, v in tracked.items():
            a = v.get("assess_inputs") or {}
            if a.get("close") is not None and v.get("state") is not None:
                s["stored"][t] = (a["close"], a["sma20"])
            if v.get("group"): s["groups"].setdefault(t, v["group"])
        ap = {t for t, v in grades.items() if v["grade"] == "A+"}
        s["published"] = {t for t, v in stored.items() if v["grade"] == "A+"}
        for t, v in tracked.items():
            if (v.get("grade") or {}).get("grade") == "A+" and v.get("kind") == "watching":
                ap.add(t); s["published"].add(t)
                if t not in feat:
                    feat[t] = (v["grade_inputs"]["quality_score"], v["extension_atr"])
        for t in ap - OUTSIDE: s["aplus"][t] = feat[t]
    return parity


def load_books():
    led = git_json(LEDGER_COMMIT, "framework/state/positions.json")["closed"]
    start = [r for r in led if r["entry_date"] <= "2026-10-01" < r["exit_date"]]
    later = [r for r in led if r["entry_date"] > "2026-10-01"]
    real = [r for r in led if "2026-07-13" < r["exit_date"] <= "2026-10-01"]
    marks = {}
    f, sig = git_json(START_BAKE, "public/framework.json"), git_json(START_BAKE, "data/signals.json")
    for g in sig["groups"]:
        for x in g["stocks"]:
            if (x.get("grade_inputs") or {}).get("close"): marks[x["ticker"]] = x["grade_inputs"]["close"]
    for t, v in f["position_signals"]["tickers"].items():
        if v.get("assess_inputs"): marks.setdefault(t, v["assess_inputs"]["close"])
    cash = BASE + sum(r["realized_usd"] for r in real) - sum(r["entry_price"] * r["shares"] for r in start)
    return start, later, marks, cash, len(real)


# ------------------------------------------------------------------ engine
class World:
    def __init__(self):
        self.sessions, self.delays = load_prereg()
        self.tape = Tape()
        self.parity = load_bakes(self.sessions)
        self.start, self.later, self.marks, self.cash0, self.n_real = load_books()
        self.S = [s["d"] for s in self.sessions]
        self.by = {s["d"]: s for s in self.sessions}
        self.eq0 = self.cash0 + sum(r["shares"] * self.marks[r["ticker"]] for r in self.start)
        self.exit_open = {}
        for i, s in enumerate(self.sessions):
            self.exit_open[s["d"]] = self._first_open(i)
        self.group_last = {}

    def _first_open(self, i, ontime=False):
        """The first session whose open follows publication."""
        s = self.sessions[i]
        if s["cls"] == "none":
            s = next(x for x in self.sessions[i + 1:] if x["cls"] == "complete")
        for d in self.S[i + 1:]:
            if dt.datetime.fromisoformat(d + "T09:30").replace(tzinfo=ET) > s["generated"]: return d
        return None

    @functools.lru_cache(maxsize=None)
    def open_(self, t, d):
        """As-traded open; a name the tape lacks uses its last stored close."""
        k = (t, d)
        if k in self.tape.o: return self.tape.o[k] * self.tape.f(t, d)
        for x in reversed(self.S[:self.S.index(d)]):
            if t in self.by[x]["stored"]: return self.by[x]["stored"][t][0]
        raise KeyError(k)

    @functools.lru_cache(maxsize=None)
    def close_(self, t, d):
        k = (t, d)
        if k in self.tape.c: return self.tape.c[k] * self.tape.f(t, d)
        for x in reversed(self.S[:self.S.index(d) + 1]):
            if t in self.by[x]["stored"]: return self.by[x]["stored"][t][0]
        raise KeyError(k)

    @functools.lru_cache(maxsize=None)
    def above(self, t, d, source):
        a = self.by[d]["stored"].get(t)
        b = self.tape.verdict(t, d)
        v = (a or b) if source == "stored" else (b or a)
        assert v, f"no verdict for {t} {d}"
        return v[0] > v[1]

    @functools.lru_cache(maxsize=None)
    def group(self, t, d):
        for x in reversed(self.S[:self.S.index(d) + 1]):
            if t in self.by[x]["groups"]: return self.by[x]["groups"][t]
        for x in self.S:
            if t in self.by[x]["groups"]: return self.by[x]["groups"][t]
        raise KeyError(t)


def replay(w, arm="A", draw=0, order=None, size=SIZE, source="stored",
           late_ontime=False, skip=(), detail=False):
    rng = random.Random(SEED + draw)
    orng = random.Random(ORDER_SEED + order) if order is not None else None
    cash, pos, trades, log, curve = w.cash0, {}, [], [], []
    for r in w.start:
        pos[r["ticker"]] = dict(t=r["ticker"], sh=r["shares"], cost=r["shares"] * w.marks[r["ticker"]],
                                leg="inherited", inn="2026-10-01", sell=None, d0="2026-10-01")
    split = lambda p, d: p["sh"] * w.tape.f(p["t"], p["d0"]) / w.tape.f(p["t"], d)  # noqa: E731

    def fire(d):
        for t in sorted(pos):
            p = pos[t]
            if p["sell"] or p.get("never") or w.above(t, d, source): continue
            i = w.S.index(d)
            e = (w.S[i + 1] if i + 1 < len(w.S) else None) if late_ontime and w.by[d]["cls"] == "late" \
                else w.exit_open[d]
            p["trig"], p["slip"] = d, -COST
            if arm == "B":
                late, slip = w.delays[rng.randrange(len(w.delays))]
                p["slip"] = slip
                if e: j = w.S.index(e) + late; e = w.S[j] if j < len(w.S) else None
            p["sell"], p["never"] = e, e is None

    fire(w.S[0])
    for i in range(len(w.S) - 1):
        D, N = w.S[i], w.S[i + 1]
        for t in sorted(t for t, p in pos.items() if p["sell"] == N):
            p = pos.pop(t); got = split(p, N) * w.open_(t, N) * (1 + p["slip"]); cash += got
            trades.append(dict(t=t, leg=p["leg"], inn=p["inn"], trig=p["trig"], out=N, pnl=got - p["cost"]))
        s = w.by[D]
        ok = s["cls"] == "complete" or (late_ontime and s["cls"] == "late")
        if ok and D not in skip:
            sig = sorted(s["aplus"])
            if orng: orng.shuffle(sig)
            else: sig.sort(key=lambda t: (-s["aplus"][t][0], s["aplus"][t][1], t))
            val = {t: split(p, D) * w.close_(t, D) for t, p in pos.items()}
            grp = {t: w.group(t, D) for t in pos}
            for t in sig:
                if t in pos: continue
                c = w.close_(t, D); sh = int(size * BASE // c); v = sh * c; g = w.group(t, D)
                if not sh: continue
                peers = [x for x in pos if grp[x] == g]
                o = w.open_(t, N) * (w.tape.f(t, D) / w.tape.f(t, N)); need = sh * o * (1 + COST)
                why = ("ceiling" if sum(val.values()) + v > s["ceil"] * BASE + 1e-9 else
                       "group count" if len(peers) + 1 > GROUP_N else
                       "group pct" if sum(val[x] for x in peers) + v > GROUP_PCT * BASE + 1e-9 else
                       "cash" if need > cash else None)
                log.append((D, t, why or "TAKEN"))
                if why: continue
                cash -= need; val[t], grp[t] = v, g
                pos[t] = dict(t=t, sh=sh, cost=need, leg="new", inn=N, sell=None, d0=D)
        fire(N)
        curve.append(cash + sum(split(p, N) * w.close_(t, N) for t, p in pos.items()))
    end = w.S[-1]
    for t, p in sorted(pos.items()):
        trades.append(dict(t=t, leg=p["leg"], inn=p["inn"], trig=p.get("trig"), out=None,
                           pnl=split(p, end) * w.close_(t, end) - p["cost"]))
    eq = curve[-1]
    assert abs(eq - w.eq0 - sum(x["pnl"] for x in trades)) < 1e-6
    out = dict(equity=eq, inherited=sum(x["pnl"] for x in trades if x["leg"] == "inherited"),
               new=sum(x["pnl"] for x in trades if x["leg"] == "new"), trades=trades)
    if detail: out.update(log=log, curve=curve, cash=cash)
    return out


def real_book(w):
    rows = [dict(t=r["ticker"], leg="inherited", inn="2026-10-01", out=r["exit_date"],
                 pnl=r["shares"] * (r["exit_fill"] - w.marks[r["ticker"]]) - r["fees_usd"]) for r in w.start]
    rows += [dict(t=r["ticker"], leg="new", inn=r["entry_date"], out=r["exit_date"],
                  pnl=r["shares"] * (r["exit_fill"] - r["entry_price"]) - r["fees_usd"]) for r in w.later]
    ev = lambda leg: sum(x["pnl"] for x in rows if x["leg"] == leg)  # noqa: E731
    return dict(equity=w.eq0 + ev("inherited") + ev("new"), inherited=ev("inherited"), new=ev("new"), trades=rows)


# ------------------------------------------------------------------- gates
def gates(w):
    ok = True
    def g(name, cond, note=""):
        nonlocal ok; ok &= bool(cond); print(f"  {'OK  ' if cond else 'FAIL'} {name} {note}")
    g("61 sessions, 55/4/2", (len(w.S), *[sum(s["cls"] == c for s in w.sessions) for c in ("complete", "late", "none")]) == (61, 55, 4, 2))
    g("stored grades re-derive", w.parity[0] == w.parity[1], f"{w.parity[0]}/{w.parity[1]}")
    g("10-21 has the same A+ under Choppy", w.by["2026-10-21"]["regrade_same"])
    held = [(r["ticker"], r["entry_date"], r["exit_date"]) for r in w.start + w.later]
    bad = [(s["d"], s["n"], len(e)) for s in w.sessions if s["n"] is not None and
           len(e := [t for t in s["published"] - OUTSIDE if not any(t == a and b <= s["d"] < c for a, b, c in held)]) != s["n"]]
    g("published A+ match the appendix", not bad, str(bad))
    g("start book is 14 names", len(w.start) == 14); g("38 rows carry the opening cash", w.n_real == 38)
    g("notional start matches section 1.1", f"{w.cash0 / BASE:.2%}" == "3.84%")
    dm = [(t, m, w.close_(t, '2026-10-01')) for t, m in w.marks.items() if (t, '2026-10-01') in w.tape.c and any(r['ticker'] == t for r in w.start) and abs(w.close_(t, '2026-10-01') / m - 1) > 5e-4]
    g("start marks equal the tape", not dm, str(dm))
    n = mm = 0; miss = []
    for s in w.sessions:
        for t, (c, m) in s["stored"].items():
            v = w.tape.verdict(t, s["d"]) if (t, s["d"]) in w.tape.c else None
            if v:
                n += 1
                if (v[0] > v[1]) != (c > m): mm += 1; miss.append((s["d"], t, round(c, 3), round(m, 3), round(v[0], 3), round(v[1], 3)))
    print(f"  ---- exit verdicts, tape against stored: {n - mm}/{n}"); [print("       ", x) for x in miss]
    ladder = {}
    for r in w.start:
        for s in w.sessions:
            if s["state"].get(r["ticker"]) == "EXIT_FIRED": ladder[r["ticker"]] = s["d"]; break
    print("  ---- first fires (stored ladder states):", ladder)
    g("every start name has a stored first fire", len(ladder) == 14, str(sorted({r["ticker"] for r in w.start} - set(ladder))))
    for src in ("stored", "tape"):
        ff = {}
        for r in w.start:
            for d in w.S:
                if not w.above(r["ticker"], d, src): ff[r["ticker"]] = d; break
        g(f"start-book first fires match the ladder ({src})", ff == ladder, str({t: (ladder.get(t), ff[t]) for t in ff if ff[t] != ladder.get(t)}))
    real = [r for r in w.start + w.later]
    g("ledger realised re-derives", all(abs((r["exit_fill"] - r["entry_price"]) * r["shares"] - r["fees_usd"] - r["realized_usd"]) < 0.02 for r in real))
    print("  ---- exit opens for late/none:", {s["d"]: w.exit_open[s["d"]] for s in w.sessions if s["cls"] != "complete"})
    odd = {s["d"]: w.exit_open[s["d"]] for i, s in enumerate(w.sessions[:-1]) if s["cls"] == "complete" and w.exit_open[s["d"]] != w.S[i + 1]}
    g("every complete session exits at the next open", not odd, str(odd))
    lacking = sorted({t for s in w.sessions for t in s["aplus"] if (t, "2026-10-01") not in w.tape.c})
    print("  ---- A+ names the tape lacks:", lacking)
    return ok


# --------------------------------------------------------------------- run
def pct(xs, q):
    xs = sorted(xs); k = (len(xs) - 1) * q; i = int(k)
    return xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i)


def by_name(trades):
    o = defaultdict(float)
    for x in trades: o[x["t"]] += x["pnl"]
    return o


def band(runs, real):
    gap = [r["equity"] - real["equity"] for r in runs]
    return dict(median=st.median(gap), p5=pct(gap, .05), p95=pct(gap, .95), lo=min(gap), hi=max(gap),
                positive=sum(x > 0 for x in gap) / len(gap),
                **{leg + k: f([r[leg] - real[leg] for r in runs]) for leg in ("inherited", "new")
                   for k, f in (("", st.median), ("_p5", lambda x: pct(x, .05)), ("_p95", lambda x: pct(x, .95)))})


def fragile(contrib):
    gap = math.fsum(contrib.values()); sg = 1 if gap > 0 else -1
    top = sorted(contrib.items(), key=lambda kv: (-sg * kv[1], kv[0]))[:3]
    return dict(gap=gap, top3=top, share=math.fsum(v for _, v in top) / gap)


def total_return(w, t):
    eq = w.eq0 / (w.tape.o[(t, "2026-10-02")] * (1 + COST)) * w.tape.c[(t, w.S[-1])]
    for d in w.tape.days:
        if d > "2026-10-02" and (t, d) in w.tape.div:
            eq /= 1 - w.tape.div[(t, d)] / w.tape.c[(t, w.tape.days[w.tape.days.index(d) - 1])]
    return eq


W = None
JOBS = {"B": ("B", DRAWS, False, {}), "orderA": ("A", ORDERS, True, {}), "orderB": ("B", ORDERS, True, {})}
SENS = {"size 5%": dict(size=.05), "size 8%": dict(size=.08), "late on time": dict(late_ontime=True),
        "without 12-23": dict(skip=("2026-12-23",)), "tape verdicts": dict(source="tape")}
JOBS.update({k: ("B", DRAWS, False, v) for k, v in SENS.items()})


def job(name):
    """One independent block of runs. Every run carries its own seed, so the
    split across processes cannot change a number."""
    arm, n, order, kw = JOBS[name]
    return name, [replay(W, arm, i, order=i if order else None, **kw) for i in range(n)]


def main():
    global W
    w = W = World()
    if not gates(w): sys.exit("a gate failed: no replay")
    if "--gates" in sys.argv: return
    real = real_book(w); rn = by_name(real["trades"])

    def diff(r):
        n = by_name(r["trades"])
        return {t: n.get(t, 0) - rn.get(t, 0) for t in sorted(set(n) | set(rn))}

    A = replay(w, detail=True)
    with multiprocessing.get_context("fork").Pool(4) as pool:
        runs = dict(pool.imap_unordered(job, JOBS))
    B = runs["B"]; ds = [diff(b) for b in B]
    mean = {t: math.fsum(d.get(t, 0) for d in ds) / DRAWS for t in sorted(set().union(*ds))}
    out = dict(tape=TAPE_SHA, start_equity=w.eq0, real={k: real[k] for k in ("equity", "inherited", "new")},
               spy=total_return(w, "SPY"), sgov=total_return(w, "SGOV"))
    out["A"] = dict(equity=A["equity"], gap=A["equity"] - real["equity"], inherited=A["inherited"] - real["inherited"],
                    new=A["new"] - real["new"], new_raw=A["new"], inherited_raw=A["inherited"], fragile=fragile(diff(A)),
                    by_name=diff(A), trades=A["trades"], log=A["log"], curve=A["curve"])
    out["B"] = dict(band(B, real), equity=st.median(b["equity"] for b in B), new_raw=st.median(b["new"] for b in B),
                    inherited_raw=st.median(b["inherited"] for b in B), fragile=fragile(mean),
                    beats_A=sum(b["equity"] > A["equity"] for b in B) / DRAWS,
                    trades=st.median(len(b["trades"]) for b in B))
    out["orderA"], out["orderB"] = band(runs["orderA"], real), band(runs["orderB"], real)
    out["sens"] = {}
    for name, kw in SENS.items():
        a = replay(w, **kw)
        out["sens"][name] = dict(A=a["equity"] - real["equity"], A_new=a["new"] - real["new"], B=band(runs[name], real))
    json.dump(out, open(os.path.join(REPO, "docs/backtest-obedience-results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
