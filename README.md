# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`
($500 pool, 1st $151, top 15 paid).

## What it does

`main.py` reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10 ids) of the eligible games — those under 25,000 total
visits — most likely to pass 100,000 visits within the following 30 days.

Run as the grader runs it, once per test case: it reads the single `*.in`
file in `/input` and writes `/output/<id>.out`. For local testing:

```sh
python3 main.py <input.in> <output.out>
python3 test_local.py   # runs all 13 public examples through the kit checker
```

Standard library only. Deterministic (no randomness; ties broken by id).

## Method

A logistic-regression ranker fitted on the kit's 12 public practice
snapshots (2,325 eligible games, 68 breakouts). Three ideas carry the
performance:

1. **Spike-robust summaries.** Daily-visit series are summarised with
   medians, not means or raw slopes, so a one- or two-day spike cannot
   masquerade as sustained growth. The single most important learned
   signal is the spike penalty: a game whose biggest day dwarfs its
   robust recent level is a "spike that fades" and is ranked down hard.
2. **Growth + staying power + level.** The ranker combines the robust
   recent level, the sustained (median) growth rate, favourites share and
   session length (the simulation's "staying power"), age, and a 30-day
   projection of the recent level at the robust growth rate (decaying
   3%/day). New launches (age ≤ 5) get their trend neutralised — a slope
   over five days or fewer is noise — and are scored on level × quality.
3. **Week-level decisions.** The score is DCG-style, so the number of
   picks matters as much as their order. A week-strength gate (platform
   drift + share of games growing) outputs an **empty list** for a week
   that looks like a no-breakout week (worth 5 points per hidden test,
   and the only way to pass one). A viral week (most games growing)
   outputs 10 picks — the DCG denominator is capped at 10 there, so more
   picks can only help — otherwise 5.

## Validation (kit checker, `test_local.py`)

| case | kind | score | bar 0.4 |
|------|------|-------|---------|
| ex1  | example | 1.000 | pass |
| p01  | quiet (2 breakouts) | 0.146 | fail |
| p02  | quiet (2 breakouts) | 0.170 | fail |
| p03  | quiet (3) | 0.553 | pass |
| p04  | normal (5) | 0.723 | pass |
| p05  | quiet (4) | 0.553 | pass |
| p06  | normal (7) | 0.555 | pass |
| p07  | viral (15) | 0.407 | pass |
| p08  | viral (14) | 0.927 | pass |
| p09  | viral (16) | 0.727 | pass |
| p10  | none | 1.000 | pass |
| p11  | none | 1.000 | pass |
| p12  | none | 1.000 | pass |

11/13 in-sample. The honest estimate is leave-one-week-out
cross-validation on the same model: **10/12 practice weeks pass at bar
0.4, mean DCG 0.642** (the two failures are the 2-breakout quiet weeks,
where the breakouts sit at ranks ~6 and ~30 — the simulation itself notes
some breakouts are flat at the snapshot and rise only later, which nothing
in the snapshot shows). Runtime is ~0.05 s per case (cap 2 s); two runs
are byte-identical.

## Files

- `main.py` — the entry (Python 3.13, standard library only).
- `test_local.py` — runs `main.py` on ex1 + p01–p12 and scores each with
  the kit checker; also checks determinism and the time cap.
- `LICENSE` — MIT.
