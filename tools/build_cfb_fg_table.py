"""
Rebuild models/fg_prob_cfb.json: how often a college field goal is good from
each spot (yardline_100 1-99; the kick is the spot + 17 yards), for Game
management's field goal line (CollegeLeague.fg_curve()). nflfastR's table
(models/fg_prob_table.csv) is NFL kickers': on FBS tries it does no better
than one flat rate.

    python tools/build_cfb_fg_table.py 2019 2025

The make rate is a logistic curve in the spot with one bend (a hinge), fitted
on every field goal try of those seasons (blocked kicks count as misses, as
nflfastR counts them). The bend's spot is picked by log loss on each season
left out of the fit in turn; it prints that next to a straight logistic curve,
one flat rate and nflfastR's NFL table, then the curve's calibration by 5-yard
band, out of sample. Past the 45 (a 62-yarder) there are almost no tries, so
the curve there is the fit's extrapolation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfb_feed  # noqa: E402
import nflfastr_models as nm  # noqa: E402
import replay_core as core  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "models" / "fg_prob_cfb.json"
KNOTS = (None, 10, 15, 20, 25, 30)  # the bend's spot; None = a straight logistic curve
SPOTS = np.arange(1, 100)


def tries(season: int) -> pd.DataFrame:
    """The season's field goal tries: spot and whether it was good."""
    pbp = cfb_feed.to_pbp(cfb_feed.read_season(season), core.PBP_COLS)
    fg = pbp[(pbp["play_type"] == "field_goal") & pbp["yardline_100"].notna()]
    return pd.DataFrame({"season": season, "yardline_100": fg["yardline_100"].astype(float),
                         "made": (fg["field_goal_result"] == "made").astype(float)})


def features(spot, knot) -> np.ndarray:
    x = np.asarray(spot, dtype=float) / 10
    cols = [np.ones_like(x), x]
    if knot is not None:
        cols.append(np.maximum(x - knot / 10, 0))
    return np.column_stack(cols)


def fit(d: pd.DataFrame, knot) -> np.ndarray:
    return core._logit_fit(features(d["yardline_100"], knot), d["made"].to_numpy())


def predict(w: np.ndarray, spot, knot) -> np.ndarray:
    return core._sigmoid(features(spot, knot) @ w)


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def held_out(d: pd.DataFrame, knot) -> np.ndarray:
    """Each try's make rate from the curve fitted without its season."""
    p = np.empty(len(d))
    for y in d["season"].unique():
        te = (d["season"] == y).to_numpy()
        p[te] = predict(fit(d[~te], knot), d.loc[te, "yardline_100"], knot)
    return p


def main(first: int, last: int) -> None:
    d = pd.concat([tries(y) for y in range(first, last + 1)], ignore_index=True)
    y = d["made"].to_numpy()
    print(f"FBS {first}-{last}: {len(d)} field goal tries, {y.mean():.1%} good")

    scores = {k: log_loss(held_out(d, k), y) for k in KNOTS}
    flat = d["season"].map({s: d.loc[d["season"] != s, "made"].mean() for s in d["season"].unique()})
    nfl = nm.fg_make_prob(d["season"], "outdoors", d["yardline_100"], nm.load_fg_table())
    print("log loss, each season left out of the fit in turn:")
    for k, s in scores.items():
        print(f"  {'straight curve' if k is None else f'bend at the {k}':16s} {s:.4f}")
    print(f"  {'one flat rate':16s} {log_loss(flat, y):.4f}")
    print(f"  {'nflfastR (NFL)':16s} {log_loss(nfl, y):.4f}")

    knot = min(scores, key=scores.get)
    bands = pd.cut(d["yardline_100"], list(range(0, 46, 5)) + [100])
    cal = (pd.DataFrame({"band": bands, "made": y, "curve": held_out(d, knot)})
           .groupby("band", observed=True).agg(tries=("made", "size"), good=("made", "mean"),
                                                curve=("curve", "mean")))
    print("by spot, out of sample:")
    print(cal.round(3).to_string())

    w = fit(d, knot)
    # Never more likely from farther out, whatever the fit does past the data.
    curve = np.minimum.accumulate(predict(w, SPOTS, knot))
    spots = core.fg_spots(curve)
    print("farthest spot at each make rate: "
          + " · ".join(f"{lv:.0%} the {s} ({s + 17} yd)" for lv, s in spots.items() if s is not None))
    out = {
        "seasons": [first, last],
        "tries": int(len(d)),
        "good": round(float(y.mean()), 4),
        "knot": knot,
        "coef": [round(float(c), 6) for c in w],
        "log_loss": {"curve": round(scores[knot], 4), "straight": round(scores[None], 4),
                     "flat": round(log_loss(flat, y), 4), "nflfastr": round(log_loss(nfl, y), 4)},
        "prob": [round(float(p), 4) for p in curve],
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
