"""
Rebuild models/fourth_down_cfb.csv, the college 4th-down decisions' inputs
(CollegeLeague.fourth_down_wp()): replay_core.fit_fourth_down()'s rows over
college play-by-play (how often a 3rd or 4th down converts by distance and
how far a conversion goes, a touchdown on the snap by the spot, where a punt
leaves the other team) plus two of college's own:
- kind "kick", `opp_yl`: the receiving team's mean yardline_100 on its first
  snap after a regulation kickoff (the NFL takes nflfastR's KICK_START);
- kind "xp", `rate`: a touchdown's try in points (kicks good, plus two-point
  tries converted times 2), so 6 + rate is a touchdown's worth.

    python tools/build_cfb_fourth_down_table.py 2023 2025 [dir]

`dir` holds the release's play_by_play_{season}.parquet files (else they're
downloaded). It prints the table, the Brier score of the conversion rates on
each season left out of the fit in turn next to one rate for every 4th down,
and where a missed field goal leaves the other team: college gives the ball
back at the line of scrimmage (or the 20), not at the spot of the kick as the
NFL does, which CollegeLeague.fourth_down_wp() passes as kick_back=0.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfb_feed  # noqa: E402
import replay_core as core  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "models" / "fourth_down_cfb.csv"


def read(season: int, local: str | None) -> pd.DataFrame:
    raw = (cfb_feed.read_season_file(Path(local) / f"play_by_play_{season}.parquet") if local
           else cfb_feed.read_season(season))
    return cfb_feed.to_pbp(raw, core.PBP_COLS).assign(season=season).reset_index(drop=True)


def next_snaps(pbp: pd.DataFrame, rows: pd.Index) -> pd.DataFrame:
    """For each of `rows`, the next row of its game with a down: its posteam
    and yardline_100 (NaN where the game has none left)."""
    downs = pbp[pbp["down"].notna()]
    pos = downs.index.searchsorted(rows, side="right")
    ok = pos < len(downs)
    nxt = downs.iloc[np.minimum(pos, len(downs) - 1)]
    same = ok & (nxt["game_id"].to_numpy() == pbp.loc[rows, "game_id"].to_numpy())
    return pd.DataFrame({"posteam": np.where(same, nxt["posteam"], None),
                         "yardline_100": np.where(same, nxt["yardline_100"].astype(float), np.nan)},
                        index=rows)


def kickoff_start(pbp: pd.DataFrame) -> pd.Series:
    """The receiving team's first snap after each regulation kickoff (to_pbp
    puts the receiving team as posteam on a kickoff)."""
    k = pbp.index[(pbp["play_type"] == "kickoff") & (pbp["qtr"] <= 4)]
    n = next_snaps(pbp, k)
    return n.loc[n["posteam"].to_numpy() == pbp.loc[k, "posteam"].to_numpy(), "yardline_100"].dropna()


def try_points(pbp: pd.DataFrame) -> pd.Series:
    kick = pbp["play_type"] == "extra_point"
    two = pbp["two_point_conv_result"].notna()
    return pd.concat([(pbp.loc[kick, "extra_point_result"] == "good").astype(float),
                      2.0 * (pbp.loc[two, "two_point_conv_result"] == "success")])


def missed_fg_spots(pbp: pd.DataFrame) -> pd.DataFrame:
    m = pbp.index[(pbp["play_type"] == "field_goal") & (pbp["field_goal_result"] == "missed")
                  & (pbp["qtr"] <= 4)]
    n = next_snaps(pbp, m)
    keep = n["posteam"].to_numpy() == pbp.loc[m, "defteam"].to_numpy()
    yl = pbp.loc[m, "yardline_100"].to_numpy(float)[keep]
    return pd.DataFrame({"yl": yl, "next": n["yardline_100"].to_numpy(float)[keep]})


def fourth_goes(pbp: pd.DataFrame) -> pd.DataFrame:
    s = pbp[(pbp["down"] == 4) & pbp["play_type"].isin(["pass", "run"]) & (pbp["qtr"] <= 4)]
    conv = (s["first_down"].fillna(0) == 1) | (s["pass_touchdown"] == 1) | (s["rush_touchdown"] == 1)
    return pd.DataFrame({"bin": core._fourth_bin(s["ydstogo"]), "conv": conv.astype(float)})


def table(pbp: pd.DataFrame) -> pd.DataFrame:
    kick, pts = kickoff_start(pbp), try_points(pbp)
    extra = pd.DataFrame([{"kind": "kick", "bin": 0, "opp_yl": kick.mean(), "plays": len(kick)},
                          {"kind": "xp", "bin": 0, "rate": min(pts.mean(), 1.0), "plays": len(pts)}])
    return pd.concat([core.fit_fourth_down(pbp), extra], ignore_index=True)[
        ["kind", "bin", "rate", "extra", "fail", "opp_yl", "plays"]]


def main(first: int, last: int, local: str | None = None) -> None:
    seasons = {y: read(y, local) for y in range(first, last + 1)}
    pbp = pd.concat(seasons.values(), ignore_index=True)
    out = table(pbp)
    pd.set_option("display.width", 160)
    print(out.to_string(index=False))
    for y in seasons:
        fit = core.fit_fourth_down(pd.concat([p for k, p in seasons.items() if k != y], ignore_index=True))
        held = fourth_goes(seasons[y])
        rate = fit[fit["kind"] == "go"].set_index("bin")["rate"].reindex(held["bin"]).to_numpy()
        brier = ((held["conv"] - rate) ** 2).mean()
        flat = ((held["conv"] - held["conv"].mean()) ** 2).mean()
        print(f"{y}: {len(held)} 4th-down tries, Brier {brier:.4f} (one rate {flat:.4f}), "
              f"converted {held['conv'].mean():.1%} vs table {np.nanmean(rate):.1%}")
    miss = pd.concat([missed_fg_spots(p) for p in seasons.values()], ignore_index=True)
    line = np.minimum(100 - miss["yl"], 80)
    kick_spot = np.minimum(100 - (miss["yl"] + core.FOURTH_KICK_BACK), 80)
    print(f"missed field goals ({len(miss)}): the other team's first snap within a yard of the line "
          f"(or the 20) {np.mean(np.abs(miss['next'] - line) <= 1):.1%}, of the spot of the kick "
          f"{np.mean(np.abs(miss['next'] - kick_spot) <= 1):.1%}")
    OUT.parent.mkdir(exist_ok=True)
    out.round(4).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), int(a[1]), a[2] if len(a) > 2 else None)
