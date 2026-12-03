"""
Write the college Season simulation's inputs for finished seasons, so the
page never builds a whole college season's tables (over 1.5 GB at peak,
which crashed Streamlit Community Cloud):

- models/cfb_prior.csv: each season's net EPA/play per FBS team (offense
  less what the defense allowed, opponent-adjusted, the regular season with
  its title games), the next season's prior (college_sim_view.prior_ratings).
- models/cfb_sim_tables.csv: each season's opponent-adjusted regular-season
  team tables from its first week through each week played, offense and
  defense allowed, the columns the simulation reads (cfp_sim.TABLE_COLS and
  the model's feature stats): the simulation from any "Start of week k".

    python tools/build_cfb_sim_inputs.py [first=2023] [last=2025] [--prior-only]

The tables only matter from cfp_sim.FIRST_SEASON; earlier seasons get the
prior alone. Rows of other seasons already in the files are kept. Rerun after
refitting models/season_sim_cfb.json with other features.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfp_sim  # noqa: E402
import college_sim_view  # noqa: E402
import leagues  # noqa: E402

COLLEGE = leagues.COLLEGE


def _replace(path: Path, first: int, last: int, new: list[pd.DataFrame], keys: list[str]) -> None:
    try:
        old = pd.read_csv(path)
        old = old[~old["season"].between(first, last)]
    except OSError:
        old = None
    out = pd.concat([d for d in [old, *new] if d is not None and len(d)])
    out.sort_values(keys).to_csv(path, index=False)
    print(f"wrote {path}")


def weekly_tables(season: int, model: dict) -> pd.DataFrame:
    """The season's tables through each regular-season week played."""
    stamp = COLLEGE.stamp()
    pbp = COLLEGE.season_pbp(season, stamp)
    weeks = sorted(int(w) for w in pbp.loc[~pbp["postseason"], "week"].dropna().unique())
    cols = cfp_sim.TABLE_COLS + list(dict.fromkeys(s["stat"] for s in model["features"].values()))
    rows = []
    for k in weeks:
        t = leagues.season_tables(COLLEGE, season, stamp, (weeks[0], k), "Regular season", "Opponent-adjusted")
        for side in ("offense", "defense"):
            df = t[side][cols].astype(float).round(5)
            rows.append(df.rename_axis("team").reset_index().assign(season=season, through=k, side=side))
        print(f"  {season} through week {k}")
    return pd.concat(rows)[["season", "through", "side", "team", *cols]]


def main(first: int = 2023, last: int = 2025, prior_only: bool = False) -> None:
    model = cfp_sim.load_model()
    priors, tables = [], []
    for season in range(first, last + 1):
        prior = college_sim_view.prior_ratings(season)
        if prior is None or prior.empty:
            print(f"{season}: no data, skipped")
            continue
        prior = prior.dropna()
        print(f"{season}: {len(prior)} teams, top {prior.idxmax()} {prior.max():+.3f}")
        priors.append(pd.DataFrame({"season": season, "team": prior.index, "net_epa": prior.round(5).to_numpy()}))
        if not prior_only and season >= cfp_sim.FIRST_SEASON:
            tables.append(weekly_tables(season, model))
    _replace(cfp_sim.PRIOR_FILE, first, last, priors, ["season", "team"])
    if tables:
        _replace(cfp_sim.TABLES_FILE, first, last, tables, ["season", "through", "side", "team"])


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(*(int(a) for a in args[:2]), prior_only="--prior-only" in sys.argv)
