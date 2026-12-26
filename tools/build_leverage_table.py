"""
Rebuild models/leverage.csv: how much a snap usually moves the win
probability by clock, the offense's win probability and down, as a multiple
of the average snap (referees.fit_leverage()), which the Referee crews page
reads as a flag's importance.

    python tools/build_leverage_table.py 2015 2025 [dir]

`dir` holds local play_by_play_{season}.parquet files (else nflverse's are
downloaded). It prints how the snaps and their win probability swings split
over the `IMPORTANCE` levels, and how well the table does on each season
left out of the fit: the mean |WPA| of the snaps it calls Low … Critical.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import referees as ref  # noqa: E402

PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet"
COLS = [c for c in ref.SOURCE_COLS if not c.endswith("_player_name")]


def read(season: int, local: str | None) -> pd.DataFrame:
    src = Path(local) / f"play_by_play_{season}.parquet" if local else PBP_URL.format(y=season)
    return ref.snap_rows(pd.read_parquet(src, columns=COLS))


def levels(snaps: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    g = snaps["wpa"].abs().groupby(ref.importance(ref.leverage(snaps, table)))
    d = g.agg(["size", "mean", "sum"]).reindex(ref.IMPORTANCE)
    return pd.DataFrame({"Snaps": d["size"] / d["size"].sum(), "Mean |WPA|": d["mean"],
                         "Share of |WPA|": d["sum"] / d["sum"].sum()})


def main(first: int, last: int, local: str | None = None) -> None:
    years = range(first, last + 1)
    with ThreadPoolExecutor(4) as ex:
        seasons = dict(zip(years, ex.map(lambda y: read(y, local), years)))
    snaps = pd.concat(seasons.values(), ignore_index=True)
    table = ref.fit_leverage(snaps)
    print(f"{first}-{last}: {len(snaps)} snaps, mean |WPA| {snaps['wpa'].abs().mean():.4f}")
    print(levels(snaps, table).round(4).to_string())
    print("Each season left out of the fit, mean |WPA| by level:")
    out = {}
    for y, held in seasons.items():
        rest = pd.concat([d for s, d in seasons.items() if s != y], ignore_index=True)
        out[y] = levels(held, ref.fit_leverage(rest))["Mean |WPA|"]
    print(pd.DataFrame(out).T.round(4).to_string())
    table.to_csv(ref.LEVERAGE_TABLE, index=False)
    print(f"Wrote {ref.LEVERAGE_TABLE} ({len(table)} cells)")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
