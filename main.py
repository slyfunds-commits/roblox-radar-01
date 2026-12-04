#!/usr/bin/env python3
"""Roblox Radar: rank the eligible games likeliest to pass 100,000 visits
within 30 days after the snapshot.

Method: despiked 21-feature OLS ensemble. Each game's daily visits are
capped at 3x the median of its positive days (one-day spikes fade within
days, so they must not drive the ranking). Two ordinary-least-squares
models predict log 30-day future visits from the 21 features below; the
games are ordered by the rank-average of the two models' predictions.
Growth ratios are saturated: a ratio's denominator is floored at 10% of
the recent level, so a launch from zero cannot claim more than ~10x
growth (beyond that, extra growth adds no more evidence, and a 2-day
launch must beat a steady grower on quality, not on a huge ratio alone).
The list length follows the week kind, read off the established games
(visits >= 25,000) as a clean control group: a platform drifting down
sharply means nothing broke out (empty list); drifting up sharply means
a viral week (10 picks); flat-but-rising means normal (6 picks); anything
else is quiet (2 picks).

Stdlib only. Deterministic: sorted iteration, no randomness, no network,
no clock. Reads MAKEFUN_INPUT_DIR (default /input), writes
MAKEFUN_OUTPUT_DIR (default /output); weights live beside this file
(MAKEFUN_BOT_DIR, default /bot, locally '.').
"""
import json
import math
import os

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
BOT_DIR = os.environ.get("MAKEFUN_BOT_DIR", "/bot")


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    if n % 2:
        return float(xs[n // 2])
    return (xs[n // 2 - 1] + xs[n // 2]) / 2.0


def loglin(d, mask=None):
    """Log-linear slope and R^2 of log(x+1) against t. With a mask, only
    masked positions are used: days before a game's release are zeros,
    not observations, so the slope is fit on nonzero days only."""
    if mask is not None:
        d = [x for x, m in zip(d, mask) if m]
    n = len(d)
    if n < 2:
        return 0.0, 0.0
    ys = [math.log(x + 1.0) for x in d]
    mt = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in range(n))
    if sxx == 0:
        return 0.0, 0.0
    sxy = sum((t - mt) * (y - my) for t, y in enumerate(ys))
    slope = sxy / sxx
    sst = sum((y - my) ** 2 for y in ys)
    if sst == 0:
        return slope, 0.0
    ssr = sum((my + slope * (t - mt) - y) ** 2 for t, y in enumerate(ys))
    return slope, max(0.0, 1.0 - ssr / sst)


def despike(d):
    """Cap each day at 3x the median of the positive days."""
    pos = [x for x in d if x > 0]
    med = median(pos) if pos else 0.0
    cap = 3.0 * med if med > 0 else float("inf")
    return [x if x <= cap else cap for x in d]


def drift_ratio(d2):
    """Last-3 mean / first-3 mean on despiked days."""
    first3 = sum(d2[:3]) / min(3, len(d2))
    last3 = sum(d2[-3:]) / min(3, len(d2))
    if first3 <= 0:
        return 10.0 if last3 > 0 else 1.0
    return last3 / first3


def game_features(g, med_est, med_all):
    """The 21 features, in order. d = raw daily visits, oldest first."""
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    d2 = despike(d)
    last3 = sum(d2[-3:]) / min(3, n)
    first3 = sum(d2[:3]) / min(3, n)
    last7 = sum(d2[-7:]) / min(7, n)
    first7 = sum(d2[:7]) / min(7, n)
    slope7, r2_7 = loglin(d2[-7:], [x > 0 for x in d[-7:]])
    slope14, r2_14 = loglin(d2, [x > 0 for x in d])
    mono = 0.0
    if n >= 2:
        tail = d2[-7:]
        inc = sum(1 for i in range(len(tail) - 1) if tail[i + 1] > tail[i])
        mono = inc / 6.0
    visits = float(g["visits"])
    fav_share = (float(g.get("favorites", 0)) / visits) if visits > 0 else 0.0
    sess = float(g.get("avg_session_min", 0.0))
    age = max(1, int(g.get("days_since_release", 1)))
    nonzero = sum(1 for x in d if x > 0) / float(n)
    pos = [x for x in d if x > 0]
    med = median(pos) if pos else 0.0
    spike_ratio = (max(d) / med) if med > 0 else 1.0
    # Post-spike floor: mean of up to 3 days after the peak vs the mean of
    # the nonzero pre-peak days (pre-release zeros are not a baseline).
    # Peak on the last day means no post-peak days yet: neutral 1.0.
    peak = max(range(n), key=lambda i: d[i])
    pre_nz = [x for x in d[:peak] if x > 0]
    pre_mean = (sum(pre_nz) / len(pre_nz)) if pre_nz else med
    if pre_mean <= 0:
        pre_mean = med if med > 0 else 1.0
    post = d[peak + 1:peak + 4]
    if not post:
        floor_ratio = 1.0
    else:
        floor_ratio = ((sum(post) / len(post)) + 1.0) / (pre_mean + 1.0)
    spike_share = (max(d) / sum(d)) if sum(d) > 0 else 0.0
    # Growth saturation: a growth ratio's denominator is floored at 10% of
    # the recent level, so a launch from zero cannot claim more than ~10x
    # growth. Beyond that, extra growth adds no more evidence: a 2-day
    # launch at 700/day and one at 7,000/day are both "just launched".
    f3 = max(first3, 0.10 * last3)
    f7 = max(first7, 0.10 * last7)
    log_growth = math.log((last3 + 1.0) / (f3 + 1.0))
    detrended = log_growth - (math.log(med_est) if med_est > 0 else 0.0)
    # Decaying projection of the 30-day total from the recent level:
    # daily growth clamped to [-0.05, 0.25], decaying by 0.9^t.
    s = min(0.25, max(-0.05, slope7))
    total = 0.0
    for t in range(30):
        total += last3 * math.exp(s * t) * (0.9 ** t)
    return [
        math.log(last3 + 1.0),                          # 0
        math.log(visits + 1.0),                         # 1
        math.log(first3 + 1.0),                         # 2
        log_growth,                                      # 3
        slope7,                                          # 4
        r2_7,                                            # 5
        slope14,                                         # 6
        r2_14,                                           # 7
        mono,                                            # 8
        fav_share * 10.0,                                # 9
        sess / 10.0,                                     # 10
        math.log(float(age)),                            # 11
        nonzero,                                         # 12
        math.log(spike_ratio) if spike_ratio > 0 else 0.0,  # 13
        med_est,                                         # 14
        med_all,                                         # 15
        math.log((last7 + 1.0) / (f7 + 1.0)),        # 16
        floor_ratio,                                     # 17
        spike_share,                                     # 18
        detrended,                                       # 19
        math.log(total + 1.0),                           # 20
    ]


def snapshot_medians(games):
    """Platform drift: median last-3/first-3 ratio over established games
    (medEst) and over all games (medAll)."""
    est, allg = [], []
    for g in games:
        r = drift_ratio(despike([float(x) for x in g["daily_visits"]]))
        allg.append(r)
        if g["visits"] >= 25000:
            est.append(r)
    return median(est), median(allg)


def predict(model, feats):
    z = [(feats[c] - model["means"][k]) / model["stds"][k]
         for k, c in enumerate(model["cols"])]
    return model["intercept"] + sum(c * v for c, v in zip(model["coef"], z))


def rank_snapshot(snap, weights):
    """Return the ranked list of eligible game ids for one snapshot."""
    games = snap["games"]
    med_est, med_all = snapshot_medians(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    if weights is None:
        # No fitted weights (should not happen: weights.json ships in the
        # repo). Fall back to ranking by recent despiked level.
        scored = sorted(elig, key=lambda g: (
            -sum(despike([float(x) for x in g["daily_visits"]])[-3:]),
            g["id"]))
        ranked = [g["id"] for g in scored]
    else:
        feats = {g["id"]: game_features(g, med_est, med_all) for g in elig}
        models = [weights["v1"], weights["v2"]]
        ranks = {}
        for model in models:
            scored = sorted(elig, key=lambda g: (
                -predict(model, feats[g["id"]]), g["id"]))
            for i, g in enumerate(scored):
                ranks[g["id"]] = ranks.get(g["id"], 0.0) + (i + 1)
        ordered = sorted(elig, key=lambda g: (
            ranks[g["id"]] / len(models), g["id"]))
        ranked = [g["id"] for g in ordered]
    if med_est < 0.85:
        k = 0
    elif med_est > 1.15:
        k = 10
    elif med_all > 1.05:
        k = 6
    else:
        k = 2
    return ranked[:k]


def load_weights():
    path = os.path.join(BOT_DIR, "weights.json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def main():
    weights = load_weights()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    for name in names:
        with open(os.path.join(INPUT_DIR, name)) as f:
            snap = json.load(f)
        ranked = rank_snapshot(snap, weights)
        out_name = name[:-3] + ".out"
        with open(os.path.join(OUTPUT_DIR, out_name), "w") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
