"""
How good are the Matchup page's projected spreads (spreads.py: the Season
simulation's game model)? Each season's games are projected from the weeks
before them only, with that week's injury reports and rosters, by a model
fitted on the other seasons, and set against the results and the betting line
(nflverse's closing spread):

* the average miss (MAE), RMSE, winners picked and log loss, next to simpler
  spreads (home field only, EPA/play only) and the model without its parts;
* whether a point projected is a point on the field (the slope of results on
  the projections), and how many games land in the likely range;
* against the spread: how often the model's side covers, by how far it is
  from the line, and whether it adds anything to the line;
* by season, by how far into the season it is, and the playoffs.

Seasons after the model's fit (models/season_sim.json) are a forward test:
nothing about them was used to choose or fit it.

    python tools/validate_spread.py [first=2016] [last=2026]

Writes models/spread_check.json, which the Matchup page quotes. Set
VALIDATE_CACHE to a folder to keep each season's projected games there (the
files tools/build_sim_model.py makes too).
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nflreadpy
import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import season_sim as sim  # noqa: E402
import spreads  # noqa: E402
from build_sim_model import _tables, collect, design, features, fit_model, prior_ratings  # noqa: E402
from validate_injuries import _season_data  # noqa: E402
from validate_matchup import read_season  # noqa: E402

LINE_SD = 13.5    # the line as a win probability: a game's usual distance from it
BREAK_EVEN = 110 / 210  # the share of bets against the spread to win at −110
GAPS = [0, 1, 2, 3, 4, 6]


def playoffs(season: int) -> pd.DataFrame:
    """The season's playoff games as the page projects them: from every
    regular-season week, with the lineups of the game's own week."""
    cache = os.environ.get("VALIDATE_CACHE")
    path = Path(cache) / f"spread_post_{season}.pkl" if cache else None
    if path is not None and path.exists():
        return pd.read_pickle(path)
    sched = nflreadpy.load_schedules([season]).to_pandas()
    g = sched[(sched["game_type"] != "REG") & sched["result"].notna()]
    if g.empty:
        return pd.DataFrame()
    off, def_ = _tables(read_season(season))
    prior = prior_ratings(read_season(season - 1))
    injuries, snaps, roster = _season_data(season)
    reg = sim.regular_season(sched)
    counts = pd.concat([reg["home"], reg["away"]]).value_counts()
    model, out = sim.load_model(), []
    for week, d in g.groupby("week"):
        d = pd.DataFrame({"season": season, "week": int(week), "game_id": d["game_id"], "home": d["home_team"],
                          "away": d["away_team"], "neutral": d["location"].eq("Neutral"),
                          "margin": d["result"].astype(float), "spread": d["spread_line"]}).reset_index(drop=True)
        d[sim.PARTS] = sim.margin_parts(d, off, def_, spreads.playoff_lineups(d, reg, snaps, injuries, roster, int(week)),
                                        prior, model, counts)
        out.append(d)
    out = pd.concat(out, ignore_index=True)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_pickle(path)
    return out


def scores(pred: np.ndarray, sd, margin: np.ndarray) -> dict:
    """A set of spreads against the results: ties count in the misses, not
    in the winners; a pick'em picks nobody."""
    pred, margin = np.asarray(pred, float), np.asarray(margin, float)
    p, decided = np.clip(ndtr(pred / sd), 1e-6, 1 - 1e-6), margin != 0
    won, picked = margin > 0, decided & (pred != 0)
    miss = np.abs(margin - pred)
    return {"games": int(len(margin)), "MAE": float(miss.mean()), "RMSE": float(np.sqrt((miss ** 2).mean())),
            "within 7": float((miss <= 7).mean()), "picked": float(((pred > 0) == won)[picked].mean()),
            "log loss": float(-np.where(won, np.log(p), np.log(1 - p))[decided].mean())}


def out_of_sample(X: np.ndarray, games: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    """Predictions for `rows` (a mask), each season's by least squares on the
    other seasons' games (every as-of week and game ahead, as the fit)."""
    y, season = games["margin"].to_numpy(), games["season"].to_numpy()
    pred = np.full(len(y), np.nan)
    for s in np.unique(season):
        train, test = season != s, (season == s) & rows
        b, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
        pred[test] = X[test] @ b
    return pred[rows]


def main(first: int = 2016, last: int = 2026) -> None:
    seasons = list(range(first, last + 1))
    with ProcessPoolExecutor(max_workers=min(4, len(seasons))) as pool:
        parts = list(pool.map(collect, seasons, [None] * len(seasons)))
        post = pd.concat(list(pool.map(playoffs, seasons)), ignore_index=True)
    games = pd.concat([p[0] for p in parts], ignore_index=True)
    returns = pd.concat([p[1] for p in parts], ignore_index=True)
    games = games[games["margin"].notna()].reset_index(drop=True)
    model = sim.load_model()
    names, g0 = list(model["features"]), model["g0"]
    fitted_to = int(model["fit"]["seasons"].split("-")[1])

    # The page's model, a season at a time from the others; seasons after the
    # fit with the published file itself.
    nxt = (games["week"] == games["k"]).to_numpy() & games["spread"].notna().to_numpy()
    d = games[nxt].reset_index(drop=True)
    d["pred"], d["sd"] = np.nan, np.nan
    full = features(games, names, model["decay"])
    for s in seasons:
        mine = (d["season"] == s).to_numpy()
        m = model if s > fitted_to else fit_model(
            games[(games["season"] != s) & (games["season"] <= fitted_to)].reset_index(drop=True),
            returns[(returns["season"] != s) & (returns["season"] <= fitted_to)], names, g0)[0]
        d.loc[mine, "pred"] = sim.margins(features(d[mine], names, m["decay"]), m)
        d.loc[mine, "sd"] = sim.margin_sd(m, d.loc[mine, "games_home"], d.loc[mine, "games_away"])
    y, pred, sd, line = (d[c].to_numpy(float) for c in ("margin", "pred", "sd", "spread"))
    print(f"{first}–{last}: {len(d)} regular-season games, each from the weeks before it\n")

    # Next to simpler spreads, and the model without its parts.
    def ols(X):
        p = out_of_sample(X, games, nxt)
        return p, np.std(y - p)

    X = design(full, names, g0)
    none = {"report": [0.0], "roster": [0.0]}
    epa = features(games, ["epa"], none)
    home = (1 - games["neutral"].astype(float)).to_numpy()
    table = {"Betting line": scores(line, LINE_SD, y), "Model": scores(pred, sd, y)}
    for label, Xv in {"Model, no injuries": design(features(games, names, none), names, g0),
                      "Model, no last season": np.where(np.arange(X.shape[1]) == X.shape[1] - 1, 0.0, X)[:, :-1],
                      "EPA/play and home field": np.column_stack([home, epa["epa"].fillna(0.0)]),
                      "Home field only": home[:, None]}.items():
        table[label] = scores(*ols(Xv), y)
    print(pd.DataFrame(table).T.round(3).to_string())

    # Is a point a point, and is the range honest?
    A = np.column_stack([pred, np.ones(len(y))])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ A)) * np.var(y - A @ b))
    print(f"\nResult = {b[0]:.2f} (± {se[0]:.2f}) × projected {b[1]:+.2f} (± {se[1]:.2f})")
    cover = {f"{lv:.0%}": float((np.abs(y - pred) <= ndtri(0.5 + lv / 2) * sd).mean()) for lv in (0.5, 0.8, 0.9)}
    print("Games inside the range: " + ", ".join(f"{k} range {v:.1%}" for k, v in cover.items())
          + f" (the 80% range is ±{float(np.median(ndtri(0.9) * sd)):.1f} points, typically)")
    size = pd.cut(np.abs(pred), [-0.01, 2, 4, 7, 10, 40], labels=["0-2", "2-4", "4-7", "7-10", "10+"])
    fav = np.where(pred >= 0, y, -y)
    by_size = pd.DataFrame({"games": 1, "projected": np.abs(pred), "result": fav, "won": (fav > 0) + 0.5 * (fav == 0),
                            "expected to win": ndtr(np.abs(pred) / sd)}).groupby(size, observed=True).agg(
        {"games": "size", "projected": "mean", "result": "mean", "expected to win": "mean", "won": "mean"})
    print("By the size of the projected spread (the favorite's margin):\n" + by_size.round(3).to_string())

    # Against the spread.
    gap, push = pred - line, y == line
    ats = {}
    for g in GAPS:
        on = (np.abs(gap) >= g) & (gap != 0) & ~push
        ats[str(g)] = {"games": int(on.sum()), "covered": float(((gap > 0) == (y > line))[on].mean())}
    print(f"\nAgainst the spread, the model's side by its distance from the line (break-even {BREAK_EVEN:.1%}):")
    print(pd.DataFrame(ats).T.assign(se=lambda t: np.sqrt(0.25 / t["games"])).round(3).to_string())
    B = np.column_stack([line, gap])
    c, *_ = np.linalg.lstsq(B, y, rcond=None)
    cse = np.sqrt(np.diag(np.linalg.inv(B.T @ B)) * np.var(y - B @ c))
    print(f"Result = {c[0]:.2f} (± {cse[0]:.2f}) × line + {c[1]:.2f} (± {cse[1]:.2f}) × (model − line)")
    print(f"Average distance from the line: {np.abs(gap).mean():.2f} points")

    def both(mask) -> dict:
        m, ln = scores(pred[mask], sd[mask], y[mask]), scores(line[mask], LINE_SD, y[mask])
        return {"games": m["games"], "MAE": m["MAE"], "line MAE": ln["MAE"], "picked": m["picked"],
                "line picked": ln["picked"], "log loss": m["log loss"], "line log loss": ln["log loss"]}

    by_season = {str(s): both((d["season"] == s).to_numpy()) for s in seasons}
    print("\nBy season:\n" + pd.DataFrame(by_season).T.round(3).to_string())
    wk = pd.cut(d["week"], [0, 1, 4, 8, 12, 18], labels=["1", "2-4", "5-8", "9-12", "13+"])
    by_week = {str(w): both((wk == w).to_numpy()) for w in wk.cat.categories}
    print("\nBy week:\n" + pd.DataFrame(by_week).T.round(3).to_string())

    # The playoffs, with the published model (they weren't in its fit).
    pm = post[sim.PARTS].sum(axis=1).to_numpy()
    psd = float(sim.margin_sd(model, 17, 17))
    playoff = {"Model": scores(pm, psd, post["margin"]), "Betting line": scores(post["spread"], LINE_SD, post["margin"])}
    print("\nThe playoffs:\n" + pd.DataFrame(playoff).T.round(3).to_string())

    rnd = (lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict)
           else round(o, 4) if isinstance(o, float) else o)
    spreads.CHECK_FILE.write_text(json.dumps(rnd({
        "seasons": f"{first}-{last}", "fitted to": fitted_to, "games": int(len(d)),
        "table": table, "slope": {"b": float(b[0]), "se": float(se[0])}, "cover": cover,
        "ats": ats, "line weight": {"gap": float(c[1]), "se": float(cse[1])},
        "from the line": float(np.abs(gap).mean()), "by season": by_season, "by week": by_week,
        "playoffs": playoff}), indent=1) + "\n")
    print(f"\nWrote {spreads.CHECK_FILE}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
