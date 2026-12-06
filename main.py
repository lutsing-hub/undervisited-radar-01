#!/usr/bin/env python3
"""Undervisited Radar: Rank the Next Roblox Breakout.

Reads one snapshot of Roblox game records and writes a ranked shortlist of
the eligible games (under 25,000 visits) most likely to pass 100,000 visits
within the following 30 days.

Method (fitted on the kit's 12 public practice snapshots, 68 breakouts):
a logistic-regression ranker over spike-robust features. Daily-visit series
are summarised with medians, so a one- or two-day spike cannot masquerade as
sustained growth; the fitted weights then combine the robust level, the
sustained growth, staying power (favourites share, session length), age and
a 30-day projection. A week-strength gate (platform drift + share of games
growing) outputs an empty list for a week that looks like a no-breakout
week; a viral week (most games growing) outputs 10 picks, otherwise 5.

Usage (as the grader runs it): reads the single *.in file in /input and
writes /output/<id>.out. For local testing:
    python3 main.py <input.in> <output.out>

Standard library only. Deterministic: no randomness, ties broken by id.
"""

import glob
import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Fitted logistic-regression ranker (fit on the 12 practice snapshots).
# Feature order (22 features; see game_features for definitions):
#  0 log_med  1 log_mean  2 log_visits  3 growth_med  4 slope
#  5 spike_ratio  6 above  7 last_vs_med  8 fav  9 log_sess  10 log_age
# 11 is_new  12 young  13 log_proj  14 need  15 med_x_growth
# 16 growth_x_nospike  17 growth_x_fav  18 new_x_med2  19 med_x_nospike
# 20 slope_x_above  21 fav_x_sess
# --------------------------------------------------------------------------
MU = [4.647748, 4.767969, 8.060291, 0.337204, 0.020272, 1.081844, 0.347797,
      1.580095, 0.052467, 2.459892, 3.572775, 0.143656, 0.267957, 9.309807,
      0.938499, 1.982094, 0.470888, 0.018174, 0.840288, 3.379989, 0.025856,
      0.14065]
SD = [1.4911, 1.549517, 1.31499, 1.241384, 0.090837, 0.528099, 0.37601,
      3.520508, 0.029847, 0.620091, 1.581743, 0.35074, 0.442895, 1.530836,
      0.0638, 7.601003, 1.859999, 0.081218, 2.088886, 1.279659, 0.062151,
      0.100145]
W = [0.244022, 0.143671, 0.179501, -0.421047, -0.357728, -1.03315, 0.599673,
     0.63775, 0.53647, 0.536047, -0.832985, 0.514183, -0.557242, 0.694324,
     0.172079, -0.193906, 0.382441, -0.069176, -0.107613, 0.743926, 1.10578,
     -0.112893]
INTERCEPT = -6.222479

# Week gate: a week is treated as a no-breakout week (empty list) when the
# platform is weak on both measures. Thresholds sit in the gap between the
# practice no-breakout weeks (frac_grow <= 0.254, drift_all <= 1.061) and
# the practice quiet weeks (frac_grow >= 0.282, drift_all >= 1.088).
GATE_FRAC_GROW = 0.27
GATE_DRIFT_ALL = 1.08
# Viral weeks (most games growing) get 10 picks; otherwise 5.
VIRAL_FRAC_GROW = 0.60
# The gate needs enough games to estimate the week reliably; tiny snapshots
# (the brief's example has 2 games) skip it.
GATE_MIN_GAMES = 50


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def _logreg_slope(d, idxs):
    """Log-linear regression slope of daily visits over the given indices."""
    pts = [(i, math.log(d[i])) for i in idxs if d[i] > 0]
    if len(pts) < 2:
        return 0.0
    m = len(pts)
    mx = sum(p[0] for p in pts) / m
    my = sum(p[1] for p in pts) / m
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def game_features(g):
    """Spike-robust feature vector (22 floats) for one game record."""
    d = g.get('daily_visits') or []
    n = len(d)
    visits = g.get('visits', 0)
    age = max(1, g.get('days_since_release', 1))
    # Robust recent level: median over the last min(7, age) days.
    w = min(7, age, n)
    recent = d[-w:] if w > 0 else []
    med_recent = median(recent)
    # Robust early level: median over the 7 days before the recent window.
    early = d[max(0, n - w - 7): n - w] if n - w >= 1 else d[:max(1, n - w)]
    med_early = median(early) if early else med_recent
    if age <= 7:
        # No early window yet: compare against the launch day.
        nz = [x for x in d if x > 0]
        med_early = float(nz[0]) if nz else 0.0
        med_recent = median(nz) if nz else 0.0
    growth_med = math.log((med_recent + 1.0) / (med_early + 1.0))
    mx = max(d) if d else 0
    spike_ratio = mx / max(1.0, med_recent)
    above = (sum(1 for x in recent if x > med_early * 1.2)
             / max(1, len(recent)))
    last_vs_med = (d[-1] / max(1.0, med_recent)) if d else 0.0
    mean_recent = sum(recent) / max(1, len(recent))
    gw = min(10, age, n)
    slope = max(-0.2, min(0.4, _logreg_slope(d, list(range(n - gw, n)))))
    if age <= 5:
        # A trend over five days or fewer is noise: neutralise it.
        growth_med = 0.0
        slope = 0.0
    fav = g.get('favorites', 0) / max(1, visits)
    sess = g.get('avg_session_min', 0.0)
    # 30-day projection: recent level growing at the robust daily rate,
    # the growth itself decaying 3% a day (it never sustains at full rate).
    g_day = growth_med / 7.0 if age > 7 else 0.0
    g_day = max(-0.05, min(0.25, g_day))
    proj_gain = 0.0
    r = med_recent
    for t in range(1, 31):
        r = r * (1.0 + g_day * (0.97 ** t))
        proj_gain += r
    proj_total = visits + proj_gain
    log_med = math.log1p(med_recent)
    spike_log = math.log1p(spike_ratio)
    is_new = 1.0 if age <= 5 else 0.0
    return [
        log_med,                                    # 0 log_med
        math.log1p(mean_recent),                    # 1 log_mean
        math.log1p(visits),                         # 2 log_visits
        growth_med,                                 # 3 growth_med
        slope,                                      # 4 slope
        spike_log,                                  # 5 spike_ratio
        above,                                      # 6 above
        last_vs_med,                                # 7 last_vs_med
        fav,                                        # 8 fav
        math.log(max(1.0, sess)),                   # 9 log_sess
        math.log(age),                              # 10 log_age
        is_new,                                     # 11 is_new
        1.0 if age <= 14 else 0.0,                  # 12 young
        math.log1p(proj_total),                     # 13 log_proj
        (100000 - visits) / 100000.0,               # 14 need
        log_med * growth_med,                       # 15 med_x_growth
        growth_med * max(0.0, 2.5 - spike_log),     # 16 growth_x_nospike
        growth_med * fav,                           # 17 growth_x_fav
        log_med * is_new,                           # 18 new_x_med2
        log_med * max(0.0, 1.0 - spike_log / 4.0),  # 19 med_x_nospike
        slope * above,                              # 20 slope_x_above
        fav * math.log(max(1.0, sess)),             # 21 fav_x_sess
    ]


def predict(feat):
    """Logistic-regression P(breakout) for one feature vector."""
    z = INTERCEPT
    for x, mu, sd, wi in zip(feat, MU, SD, W):
        z += ((x - mu) / sd) * wi
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z)) if z < 700 else 1.0
    ez = math.exp(z) if z > -700 else 0.0
    return ez / (1.0 + ez)


def week_strength(games):
    """Platform drift and share of games growing (for the week gate)."""
    def drift(gs):
        first = sum(sum(g.get('daily_visits', [])[:7]) for g in gs)
        last = sum(sum(g.get('daily_visits', [])[-7:]) for g in gs)
        return last / max(1, first)
    drift_all = drift(games)
    grow = 0
    tot = 0
    for g in games:
        d = g.get('daily_visits', [])
        if len(d) >= 14:
            if median(d[-7:]) > median(d[:7]) * 1.05:
                grow += 1
            tot += 1
    frac_grow = grow / max(1, tot)
    return drift_all, frac_grow


def rank_snapshot(snap):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snap.get('games', []) or []
    eligible = [g for g in games if g.get('visits', 0) < 25000]
    if not eligible:
        return []
    drift_all, frac_grow = week_strength(games)
    # No-breakout week gate (needs enough games to judge the week).
    if (len(games) >= GATE_MIN_GAMES
            and frac_grow < GATE_FRAC_GROW
            and drift_all < GATE_DRIFT_ALL):
        return []
    scored = []
    for g in eligible:
        p = predict(game_features(g))
        scored.append((p, str(g.get('id'))))
    # Highest probability first; id breaks ties (deterministic bytes).
    scored.sort(key=lambda t: (-t[0], t[1]))
    n_picks = 10 if frac_grow >= VIRAL_FRAC_GROW else 5
    return [gid for _, gid in scored[:n_picks]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path, out_path = argv[1], None
    else:
        in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
        out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
        ins = sorted(glob.glob(os.path.join(in_dir, '*.in')))
        if not ins:
            sys.stderr.write('no .in file in %s\n' % in_dir)
            return 2
        in_path = ins[0]
        stem = os.path.splitext(os.path.basename(in_path))[0]
        out_path = os.path.join(out_dir, stem + '.out')
    with open(in_path, 'r', encoding='utf-8') as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    text = json.dumps({'ranked': ranked}) + '\n'
    if out_path is None:
        sys.stdout.write(text)
        return 0
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as fh:
        fh.write(text)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
