"""
Check the Referee crews page's numbers (referees.py).

    python tools/validate_referees.py 2015 2025 [dir]

`dir` holds local play_by_play_{season}.parquet files (else nflverse's are
downloaded). Over each regular season it prints
- the flags read from the play text next to nflverse's penalty columns;
- how much teams really differ in the flags they get and draw, by type
  (`TEAM_PRIOR_FLAGS`: the expected flags a team's own rate is blended with);
- each baseline's mean z² over the crews: 1 is what chance alone gives, more
  is crews that differ (or a baseline that misses);
- how well each baseline expects a crew's second half of the season from the
  first, and whether adding the crew's own first-half rate helps;
- how much of a crew's difference from the teams it officiated is there again
  the next season, by type, situation and importance;
- whether several seasons together (the page's Together) say more about a
  referee's next one than the last alone, and the chance range they leave.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nflreadpy
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import referees as ref  # noqa: E402

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
COLS = [c for c in ref.SOURCE_COLS if not c.endswith("_player_name")] + ["penalty", "penalty_type"]
DIMS = [None, *ref.DIMENSIONS.values()]


def read(season: int, local: str | None, crews: pd.Series, table: pd.DataFrame):
    src = Path(local) / f"play_by_play_{season}.parquet" if local else PBP_URL.format(y=season)
    pbp = pd.read_parquet(src, columns=COLS)
    s = ref.season_flags(pbp, crews, table)
    return ref.select(s), text_check(season, pbp, s)


def text_check(season: int, pbp: pd.DataFrame, s: ref.SeasonFlags) -> dict:
    p = pbp[pbp["penalty"] == 1].set_index(["game_id", "play_id"])["penalty_type"]
    f = s.flags[s.flags["How"] == ref.ACCEPTED].drop_duplicates(["game_id", "play_id"]).set_index(["game_id", "play_id"])
    t = f["Type"].reindex(p.index)
    same = p.str.replace(r"\s*\(\d+ Yards?\)", "", regex=True).replace(ref._SAME_TYPE).eq(t)
    n = s.flags["How"].value_counts()
    return {"season": season, "penalty=1": len(p), "in text": t.notna().mean(), "same type": same.mean(),
            "flags": len(s.flags), "declined": n.get("declined", 0), "offsetting": n.get("offsetting", 0),
            "games": len(s.games), "with crew": s.games["crew"].notna().mean()}


def team_spread(seasons: dict) -> pd.DataFrame:
    """Between-team variance of (flags ÷ expected) beyond chance, pooled
    over seasons, as the prior k = 1 / CV²."""
    rows = {}
    pool: dict = {}
    for col, cell in [(None, ref.TOTAL), *((d, c) for d in ref.DIMENSIONS.values() for c in ref.CELLS[d])]:
        for kind in ("called", "drawn"):
            num = den = 0.0
            for s in seasons.values():
                c = ref._counts(s, col, [cell])
                rate = c.flags.sum() / (2 * c.snaps.sum())
                h, a = c.games["home"].to_numpy(), c.games["away"].to_numpy()
                own = (0, 1) if kind == "called" else (1, 0)
                d = pd.DataFrame({"t": np.r_[h, a], "n": np.r_[c.flags[:, own[0], 0], c.flags[:, own[1], 0]],
                                  "e": np.r_[c.snaps[:, 0], c.snaps[:, 0]] * rate}).groupby("t").sum()
                num += ((d["n"] - d["e"]) ** 2 - d["e"]).sum()
                den += (d["e"] ** 2).sum()
                # a dimension's prior: every cell weighing by its expected flags
                q = pool.setdefault((col, kind), [0.0, 0.0])
                q[0] += (((d["n"] - d["e"]) ** 2 - d["e"]) / d["e"].mean()).sum()
                q[1] += (d["e"] ** 2 / d["e"].mean()).sum()
            cv2 = num / den
            rows.setdefault(cell, {})[f"{kind} CV"] = np.sqrt(max(cv2, 0))
            rows[cell][f"{kind} k"] = 1 / cv2 if cv2 > 0 else np.inf
    for (col, kind), (num, den) in pool.items():
        rows.setdefault(f"= {col or ref.TOTAL}", {}).update(
            {f"{kind} CV": np.sqrt(max(num / den, 0)), f"{kind} k": den / num if num > 0 else np.inf})
    return pd.DataFrame(rows).T


def dispersion(seasons: dict) -> None:
    """Variance ÷ mean of a game's flags around the crew's own rate
    (`DISPERSION`: 1 is independent flags), and how far the teams officiated
    move a crew's expected flags from the league's."""
    out, shift = {}, {}
    for col in DIMS:
        cells = [ref.TOTAL] if col is None else ref.CELLS[col]
        num, df = np.zeros(len(cells)), 0
        for s in seasons.values():
            c = ref._counts(s, col, cells)
            crews = c.games["crew"].to_numpy()
            n = c.flags.sum(1)
            for crew in set(crews):
                m = crews == crew
                if m.sum() < 10:
                    continue
                e = c.snaps[m] * ref._rate(n[m].sum(0), c.snaps[m].sum(0))
                num += np.divide((n[m] - e) ** 2, e, out=np.zeros_like(e), where=e > 0).sum(0)
                df += m.sum() - 1
        out.update({(col or "", cell): v for cell, v in zip(cells, num / df)})
        t, g = crew_rows(seasons, ref.TEAMS, col), crew_rows(seasons, ref.LEAGUE, col)
        r = (t["Expected"] / g["Expected"])[g["Expected"] >= ref.MIN_EXPECTED] - 1
        shift[col or ref.TOTAL] = {"SD": r.std(), "largest": r.abs().max()}
    print("\nVariance ÷ mean of the flags in a game, around the crew's own rate")
    print(pd.Series(out).round(2).to_string())
    print("\nTeams officiated vs the league this season: expected flags ÷ expected flags − 1")
    print(pd.DataFrame(shift).T.round(3).to_string())


def crew_rows(seasons: dict, baseline: str, col: str | None) -> pd.DataFrame:
    out = []
    for y, s in seasons.items():
        d = ref.compare(s, seasons.get(y - 1), baseline, col)
        out.append(d[(d["Games"] >= 10)].assign(season=y))
    return pd.concat(out, ignore_index=True)


def halves(seasons: dict) -> None:
    """Flags in weeks 10+ expected from weeks 1-9, per crew, mean Poisson
    deviance over the crews' cells."""
    def deviance(n, e):
        e = np.maximum(e, 1e-9)
        return 2 * (np.where(n > 0, n * np.log(np.maximum(n, 1e-9) / e), 0) - (n - e))
    res = {}
    for col in DIMS:
        cells = [ref.TOTAL] if col is None else ref.CELLS[col]
        dev = {"League": [], "Teams officiated": [], "League + crew's own, k=100": [], "Teams + crew's own, k=100": []}
        for s in seasons.values():
            c = ref._counts(s, col, cells)
            wk, crews = c.games["week"].to_numpy(), c.games["crew"].to_numpy()
            early = wk <= 9
            rate = ref._rate(c.flags[early].sum((0, 1)), c.snaps[early].sum(0))
            for crew in set(crews[early]) & set(crews[~early]):
                late = ~early & (crews == crew)
                if late.sum() < 5:
                    continue
                sub = early | late
                g = ref._Counts(c.games[sub], c.flags[sub], c.snaps[sub])
                lg = c.snaps[late].sum(0) * rate
                tm = ref._team_expected(g, late[sub], ref.TEAM_PRIOR_FLAGS[col])[0].sum((0, 1))
                n = c.flags[late].sum((0, 1))
                e_mine = early & (crews == crew)
                own_n, own_e = c.flags[e_mine].sum(), (c.snaps[e_mine] * rate).sum()
                f = (own_n + 100) / (own_e + 100)
                for k, e in zip(dev, (lg, tm, lg * f, tm * f)):
                    dev[k].append(deviance(n, e).sum())
        res[str(col or ref.TOTAL)] = {k: np.mean(v) for k, v in dev.items()}
    print(pd.DataFrame(res).T.round(3).to_string())


def persistence(seasons: dict) -> pd.DataFrame:
    """Next season's difference (flags ÷ expected − 1, teams officiated) on
    this one's, weighted by the expected flags, for crews under the same
    referee."""
    rows = []
    for col in DIMS:
        d = crew_rows(seasons, ref.TEAMS, col)
        nxt = d.assign(season=d["season"] - 1)
        m = d.merge(nxt, on=["Crew", "Cell", "season"], suffixes=("", "_n"))
        m = m[(m["Expected"] > 0) & (m["Expected_n"] > 0)]
        for cell, g in m.groupby("Cell", sort=False):
            x, y, w = g["Diff %"], g["Diff %_n"], np.sqrt(g["Expected"] * g["Expected_n"])
            mx, my = np.average(x, weights=w), np.average(y, weights=w)
            cov = np.average((x - mx) * (y - my), weights=w)
            r = cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))
            rows.append({"By": col or "", "Cell": cell, "Pairs": len(g), "Exp. flags": g["Expected"].mean(),
                         "SD diff": np.sqrt(np.average(x ** 2, weights=w)), "chance SD": np.sqrt((1 / g["Expected"]).mean()),
                         "r next season": r, "2/√n": 2 / np.sqrt(len(g))})
    return pd.DataFrame(rows)


def pooling(seasons: dict, ks: tuple[int, ...] = (1, 3, 5)) -> pd.DataFrame:
    """The correlation of a referee's difference over the last k seasons
    together with the next season's, for the same referee-seasons whatever k
    (max(ks) seasons before, all led), weighted by the expected flags; and the
    average chance range (±2 SE, relative) of k seasons together."""
    need, rows = max(ks), []
    for col in DIMS:
        d = crew_rows(seasons, ref.TEAMS, col).assign(var=lambda x: x["SE"] ** 2)
        for cell, g in d.groupby("Cell", sort=False):
            w = g.pivot(index="Crew", columns="season", values=["Flags", "Expected", "var"])
            pairs = [(c, y) for y in sorted(seasons)[need:] for c in w.index[
                w["Flags"].reindex(columns=range(y - need, y + 1)).notna().all(axis=1)]]
            if len(pairs) < 20:
                continue
            f, e, v = (w[k] for k in ("Flags", "Expected", "var"))
            yv = np.array([f.at[c, y] / e.at[c, y] - 1 for c, y in pairs])
            wt = np.array([e.at[c, y] for c, y in pairs])
            r = {"By": col or "", "Cell": cell, "n": len(pairs)}
            for k in ks:
                past = [(f.loc[c, y - k:y - 1].sum(), e.loc[c, y - k:y - 1].sum(), v.loc[c, y - k:y - 1].sum())
                        for c, y in pairs]
                x = np.array([a / b - 1 for a, b, _ in past])
                cov = np.cov(x, yv, aweights=wt)
                r[f"r, last {k}"] = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
                r[f"±{k}"] = np.mean([2 * np.sqrt(s) / b for _, b, s in past])
            rows.append(r)
    return pd.DataFrame(rows)


def main(first: int, last: int, local: str | None = None) -> None:
    table = ref.leverage_table()
    years = list(range(first, last + 1))
    sched = nflreadpy.load_schedules(years).to_pandas()
    crews = ref.crews_by_game(nflreadpy.load_officials().to_pandas(), sched)
    with ThreadPoolExecutor(4) as ex:
        got = dict(zip(years, ex.map(lambda y: read(y, local, crews, table), years)))
    seasons = {y: g[0] for y, g in got.items()}
    print("Flags in the text vs nflverse's penalty columns")
    print(pd.DataFrame([g[1] for g in got.values()]).round(4).to_string(index=False))
    allf = pd.concat([s.flags for s in seasons.values()])
    n_games = sum(len(s.games) for s in seasons.values())
    print(f"\nFlags per game {len(allf) / n_games:.2f}; per game by importance and snaps:")
    sn = pd.concat([s.snaps for s in seasons.values()])
    for col in ("Importance", "Situation"):
        t = pd.DataFrame({"flags": allf.groupby(col).size(), "snaps": sn.groupby(col)["n"].sum()}).reindex(ref.CELLS[col])
        print(t.assign(per100=100 * t["flags"] / t["snaps"]).round(2).to_string())
    print("Other:", allf.loc[allf["Family"] == ref.OTHER, "Type"].value_counts().to_dict())
    print("\nTeams' own rates, beyond chance")
    print(team_spread(seasons).round(3).to_string())
    dispersion(seasons)
    print("\nMean z² over crews (10+ games) and cells expecting MIN_EXPECTED+ flags")
    zz = {}
    for b in ref.BASELINES:
        for col in DIMS:
            d = crew_rows(seasons, b, col)
            d = d[d["Expected"] >= ref.MIN_EXPECTED]
            zz.setdefault(b, {})[col or ref.TOTAL] = (d["z"] ** 2).mean()
            zz[b][f"{col or ref.TOTAL} |z|≥2"] = (d["z"].abs() >= 2).mean()
    print(pd.DataFrame(zz).T.round(3).to_string())
    print("\nWeeks 10+ expected from weeks 1-9 (Poisson deviance per crew, lower is better)")
    halves(seasons)
    print("\nA crew's difference from the teams it officiated, next season's on this one's")
    print(persistence(seasons).round(3).to_string(index=False))
    print("\nThe last k seasons together: r with the next season, and their chance range")
    print(pooling(seasons).round(2).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
