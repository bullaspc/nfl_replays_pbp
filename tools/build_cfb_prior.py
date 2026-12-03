"""
Write each finished college season's net EPA/play per FBS team (offense less
what the defense allowed, opponent-adjusted, the regular season with its
title games) to models/cfb_prior.csv: the college Season simulation's prior
for the season after. The page computes it the same way
(college_sim_view.prior_ratings) when the file lacks a season, but that
builds a whole college season's tables, over 1.5 GB at peak, which crashed
Streamlit Community Cloud.

    python tools/build_cfb_prior.py [first=2023] [last=2025]

Rows of other seasons already in the file are kept.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfp_sim  # noqa: E402
import college_sim_view  # noqa: E402


def main(first: int = 2023, last: int = 2025) -> None:
    path = cfp_sim.PRIOR_FILE
    try:
        out = pd.read_csv(path)
        out = out[~out["season"].between(first, last)]
    except OSError:
        out = pd.DataFrame(columns=["season", "team", "net_epa"])
    for season in range(first, last + 1):
        prior = college_sim_view.prior_ratings(season)
        if prior is None or prior.empty:
            print(f"{season}: no data, skipped")
            continue
        prior = prior.dropna()
        print(f"{season}: {len(prior)} teams, top {prior.idxmax()} {prior.max():+.3f}")
        out = pd.concat([o for o in (out, pd.DataFrame({"season": season, "team": prior.index,
                                            "net_epa": prior.round(5).to_numpy()})) if len(o)])
    out.sort_values(["season", "team"]).to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
