"""Undervisited Radar: rank the next breakout.

Reads each snapshot in the input directory (/input/<id>.in, or $MAKEFUN_INPUT_DIR)
and writes a ranked shortlist of at most 10 game ids to the matching output file
(/output/<id>.out, or $MAKEFUN_OUTPUT_DIR). Only games under 25,000 total visits
may be picked; an empty list is a valid answer.

Method (fitted on the 12 public practice snapshots, whose breakouts and 30-day
outcomes the kit publishes):

1. Per game, features describe current level, robust log-growth (slope with the
   peak day excluded), growth consistency, spike shape (peak ratio, retention,
   post-peak slope), staying power (favorites share, session length), launch
   age, and decayed-growth projections of 30-day visits against the distance
   to 100,000. A week feature measures platform drift from established games
   (median log ratio of last-7 to first-7 daily visits among games with at
   least 25,000 visits), which separates viral, normal, quiet and empty weeks.
2. A blend of gradient-boosted trees and logistic regression (weights in
   weights.json, fitted offline) estimates each eligible game's probability
   of passing 100,000 visits within 30 days.
3. The list length (0-10) maximizes expected hidden-test points under the
   contest score: for each prefix length, the exact distribution of the
   DCG-style score is enumerated over Bernoulli posteriors (Poisson-binomial
   for unpicked games), valuing passes at bars 0.2/0.4/0.6 on breakout weeks
   and the empty-list pass on weeks where nothing broke out. A drift-based
   prior probability that the week is empty mixes into that calculation, so
   the program stays silent in empty-looking weeks instead of spending picks.

The program is deterministic, uses only the Python standard library, and runs
in well under the 2-second per-case cap.
"""

import json
import math
import os
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]  # rank weights 1..10
IDEAL = [0.0]
for _w in W:
    IDEAL.append(IDEAL[-1] + _w)


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def ols_slope(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return b, r2


def game_features(g):
    d = [float(x) for x in (g.get("daily_visits") or [])]
    n = len(d)
    visits = float(g.get("visits") or 0)
    favorites = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 1)
    favr = favorites / visits if visits > 0 else 0.0
    need = 100000.0 - visits
    first = next((i for i, x in enumerate(d) if x > 0), n)
    act = d[first:] if first < n else []
    nact = len(act)
    last = d[-1] if n else 0.0

    def tail_mean(k):
        if not act:
            return 0.0
        return sum(act[-k:]) / min(k, len(act))

    l1 = last
    l3 = tail_mean(3)
    l7 = tail_mean(7)
    level = 0.5 * l1 + 0.5 * l3 if nact >= 3 else (sum(act) / len(act) if act else 0.0)

    xs = [float(i) for i, x in enumerate(act) if x > 0]
    ys = [math.log(max(x, 1.0)) for x in act if x > 0]
    slope, r2 = ols_slope(xs, ys)
    if len(xs) >= 4:
        slope_r, _ = ols_slope(xs[-7:], ys[-7:])
        slope_e, _ = ols_slope(xs[:-3] if len(xs) > 5 else xs, ys[:-3] if len(ys) > 5 else ys)
    else:
        slope_r, slope_e = slope, slope
    accel = slope_r - slope_e

    def seg_mean(a, b):
        seg = act[a:b]
        return sum(seg) / len(seg) if seg else 0.0

    if nact >= 6:
        prev3 = seg_mean(nact - 6, nact - 3)
        ratio33 = seg_mean(nact - 3, nact) / prev3 if prev3 > 0 else 1.0
    else:
        ratio33 = 1.0
    if nact >= 10:
        e7 = seg_mean(0, nact - 7)
        ratio77 = seg_mean(nact - 7, nact) / e7 if e7 > 0 else 1.0
    else:
        ratio77 = 1.0

    peak = max(act) if act else 0.0
    peak_idx = act.index(peak) if act else -1
    others = [x for i, x in enumerate(act) if i != peak_idx]
    base_med = median(others) if others else 0.0
    peak_ratio = peak / (base_med + 1.0) if act else 0.0
    retention = last / peak if peak > 0 else 0.0
    dsp = float(nact - 1 - peak_idx) if act else 0.0
    if act and nact - peak_idx >= 3:
        px = [float(i) for i in range(peak_idx, nact) if act[i] > 0]
        py = [math.log(max(act[i], 1.0)) for i in range(peak_idx, nact) if act[i] > 0]
        post_slope, _ = ols_slope(px, py)
    else:
        post_slope = 0.0
    jump = 1.0
    for i in range(1, nact):
        if act[i - 1] > 0:
            jump = max(jump, act[i] / act[i - 1])
    ups = sum(1 for i in range(1, nact) if act[i] > act[i - 1])
    upfrac = ups / (nact - 1) if nact > 1 else 0.5
    diffs = [
        math.log(max(act[i], 1.0)) - math.log(max(act[i - 1], 1.0))
        for i in range(1, nact)
        if act[i] > 0 and act[i - 1] > 0
    ]
    if len(diffs) >= 2:
        md = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((x - md) ** 2 for x in diffs) / len(diffs))
    else:
        vol = 0.5
    spike_share = peak / sum(act) if act and sum(act) > 0 else 0.0

    xs_xp = [float(i) for i, x in enumerate(act) if x > 0 and i != peak_idx]
    ys_xp = [math.log(max(x, 1.0)) for i, x in enumerate(act) if x > 0 and i != peak_idx]
    slope_xp, _ = ols_slope(xs_xp, ys_xp)
    lmed = median(act[-5:]) if act else 0.0

    def proj(r, q):
        if level <= 0:
            return 0.0
        tot = 0.0
        cum = 0.0
        qq = 1.0
        for _ in range(30):
            cum += r * qq
            qq *= q
            tot += math.exp(min(cum, 12.0))
        return level * tot

    need_pos = max(need, 1.0)
    return {
        "id": g.get("id"),
        "V": visits,
        "favr": favr,
        "sess_log": math.log1p(sess),
        "nact": float(nact),
        "L": level,
        "L1": l1,
        "slope": slope,
        "slope_r": slope_r,
        "slope_xp": slope_xp,
        "accel": accel,
        "r2": r2,
        "log_ratio33": math.log(max(ratio33, 1e-6)),
        "log_ratio77": math.log(max(ratio77, 1e-6)),
        "logL": math.log1p(level),
        "logLmed": math.log1p(lmed),
        "logV": math.log1p(visits),
        "gap80": math.log((proj(slope_xp, 0.80) + 1.0) / need_pos),
        "gap90": math.log((proj(slope_xp, 0.90) + 1.0) / need_pos),
        "gap100": math.log((proj(slope_xp, 1.0) + 1.0) / need_pos),
        "flat_gap": math.log((30.0 * level + 1.0) / need_pos),
        "log_peak_ratio": math.log1p(peak_ratio),
        "retention": retention,
        "dsp": dsp,
        "post_slope": post_slope,
        "log_jump": math.log(max(jump, 1.0)),
        "upfrac": upfrac,
        "vol": vol,
        "spike_share": spike_share,
        "young": 1.0 if nact <= 5 else 0.0,
        "log_age": math.log1p(age),
    }


FEATS = [
    "logL", "logLmed", "slope", "slope_r", "slope_xp", "accel", "r2",
    "log_ratio33", "log_ratio77", "favr", "sess_log", "logV",
    "gap80", "gap90", "gap100", "flat_gap",
    "log_peak_ratio", "retention", "dsp", "post_slope", "log_jump",
    "upfrac", "vol", "spike_share", "nact", "young", "log_age", "wk_drift",
]


def feature_vector(r):
    base = [r[f] for f in FEATS]
    stay = r["favr"] * 10 + r["sess_log"]
    flat = 1.0 if (abs(r["slope_xp"]) < 0.03 and r["nact"] >= 10) else 0.0
    inter = [
        r["slope_xp"] * r["favr"] * 10,
        r["slope_xp"] * r["sess_log"],
        r["slope_xp"] * r["wk_drift"] * 5,
        r["gap90"] * r["favr"] * 10,
        r["gap90"] * r["sess_log"],
        r["logL"] * r["slope_xp"],
        r["young"] * r["logL"],
        r["young"] * r["favr"] * 10,
        r["young"] * r["sess_log"],
        r["log_peak_ratio"] * r["retention"],
        r["gap90"] * r["wk_drift"] * 5,
        flat,
        flat * r["logL"],
        flat * stay,
        flat * r["wk_drift"] * 5,
        math.log1p(r["L1"]),
        r["young"] * r["flat_gap"],
        r["young"] * stay,
        r["slope_xp"] * stay,
        r["gap90"] * stay,
        r["upfrac"] * r["slope_xp"] * 5,
    ]
    return base + inter


def week_drift(games):
    drifts = []
    for g in games:
        d = [float(x) for x in (g.get("daily_visits") or [])]
        if float(g.get("visits") or 0) >= 25000 and len(d) >= 14 and all(x > 0 for x in d):
            drifts.append(math.log((sum(d[-7:]) / 7.0) / (sum(d[:7]) / 7.0)))
    return median(drifts) if drifts else 0.0


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 30.0)))
    e = math.exp(max(z, -30.0))
    return e / (1.0 + e)


def tree_value(node, x):
    while node[0] != "leaf":
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node[1]


def predict_probs(vectors, weights):
    probs = []
    w_gbm = weights["w_gbm"]
    trees = weights["gbm_trees"]
    init = weights["gbm_init"]
    lr = weights["gbm_lr"]
    mu = weights["log_mu"]
    sd = weights["log_sd"]
    lw = weights["log_w"]
    for x in vectors:
        f = init
        for t in trees:
            f += lr * tree_value(t, x)
        p_gbm = sigmoid(f)
        z = lw[0]
        for j in range(len(x)):
            z += lw[j + 1] * (x[j] - mu[j]) / sd[j]
        p_log = sigmoid(z)
        probs.append(w_gbm * p_gbm + (1.0 - w_gbm) * p_log)
    return probs


def pb_dist(ps, cap=11):
    """Poisson-binomial distribution of the breakout count; bucket cap-1 means >= cap-1."""
    dist = [1.0]
    for p in ps:
        nd = [0.0] * min(len(dist) + 1, cap)
        for i, v in enumerate(dist):
            nd[i] += v * (1.0 - p)
            if i + 1 < len(nd):
                nd[i + 1] += v * p
        dist = nd
    return dist


def choose_k(probs_sorted, pi_empty):
    """Prefix length maximizing expected hidden points (see module docstring)."""
    top_all = probs_sorted[:10]
    rest = probs_sorted[10:]
    if pi_empty >= 0.999 or not top_all:
        return 0
    scale = 1.0 / max(1.0 - pi_empty, 1e-9)
    top = [min(p * scale, 0.99) for p in top_all]
    rest_dist = pb_dist([min(p * scale, 0.99) for p in rest])
    p_none = rest_dist[0]
    for p in top:
        p_none *= 1.0 - p
    best_k, best_val = 0, 5.0 * (pi_empty + (1.0 - pi_empty) * p_none)
    for k in range(1, len(top) + 1):
        extra_dist = pb_dist(top[k:])
        exp_bars = 0.0
        for mask in range(1 << k):
            pr = 1.0
            gain = 0.0
            nc = 0
            for i in range(k):
                if mask >> i & 1:
                    pr *= top[i]
                    gain += W[i]
                    nc += 1
                else:
                    pr *= 1.0 - top[i]
            if pr < 1e-12:
                continue
            for ei, ep in enumerate(extra_dist):
                if ep < 1e-12:
                    continue
                for ri, rp in enumerate(rest_dist):
                    if rp < 1e-12:
                        continue
                    t = nc + ei + ri
                    if t == 0:
                        continue
                    sc = gain / IDEAL[max(k, min(t, 10))]
                    bars = (sc >= 0.2 - 1e-9) + (sc >= 0.4 - 1e-9) + (sc >= 0.6 - 1e-9)
                    if bars:
                        exp_bars += pr * ep * rp * bars
        val = (1.0 - pi_empty) * 2.0 * exp_bars
        if val > best_val:
            best_val, best_k = val, k
    return best_k


def pi_empty_from_drift(drift):
    return sigmoid(-55.0 * (drift + 0.11))


def fallback_rank(rows):
    """Used only if the fitted weights cannot be loaded: projection-gap ranking."""
    scored = sorted(rows, key=lambda r: (-(r["gap90"] + 3.0 * r["favr"] + 0.3 * r["sess_log"]), str(r["id"])))
    return [r["id"] for r in scored[:10] if r["gap90"] > -2.0]


def solve_snapshot(snapshot, weights):
    games = snapshot.get("games") or []
    drift = week_drift(games)
    rows = []
    for g in games:
        if float(g.get("visits") or 0) >= 25000:
            continue
        r = game_features(g)
        r["wk_drift"] = drift
        rows.append(r)
    if not rows:
        return []
    if weights is None:
        return fallback_rank(rows)
    vectors = [feature_vector(r) for r in rows]
    probs = predict_probs(vectors, weights)
    order = sorted(range(len(rows)), key=lambda i: (-probs[i], str(rows[i]["id"])))
    sorted_rows = [rows[i] for i in order]
    sorted_p = [probs[i] for i in order]
    k = choose_k(sorted_p, pi_empty_from_drift(drift))
    return [r["id"] for r in sorted_rows[:k]]


def load_weights():
    candidates = []
    try:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.json"))
    except NameError:
        pass
    bot = os.environ.get("MAKEFUN_BOT_DIR")
    if bot:
        candidates.append(os.path.join(bot, "weights.json"))
    candidates.append(os.path.join(os.getcwd(), "weights.json"))
    for path in candidates:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            continue
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    weights = load_weights()
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except Exception:
        names = []
    if not names and len(sys.argv) >= 3:
        pairs = [(sys.argv[1], sys.argv[2])]
    else:
        pairs = [(os.path.join(in_dir, n), os.path.join(out_dir, n[:-3] + ".out")) for n in names]
    for in_path, out_path in pairs:
        picks = []
        try:
            with open(in_path, "r", encoding="utf-8-sig") as fh:
                snapshot = json.load(fh)
            picks = solve_snapshot(snapshot, weights)
        except Exception:
            picks = []
        try:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
        except Exception:
            pass


if __name__ == "__main__":
    main()
