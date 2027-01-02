"""How well general_manager.py reads trades from ESPN's transactions text:
its trades of past seasons against nflverse's file, which has them in full.

python tools/validate_trades.py 2024 2025

Trades of picks alone are left out (ESPN's feed hardly has draft-day swaps).
"""
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nflreadpy
import pandas as pd

import general_manager as gm
from replay_core import player_key


def main(seasons: list[int]) -> None:
    known = gm.nflverse_trades(nflreadpy.load_trades().to_pandas())
    players, deals, _ = gm.contract_tables(nflreadpy.load_contracts())
    last_team = gm.traded_from(players, deals)
    for season in seasons:
        k = known[known["season"] == season]
        told = gm.parse_trades(gm.read_moves(season))
        mine = gm.trade_rows(gm.merge_tellings(told, last_team), 1)

        def shape(df: pd.DataFrame) -> dict[int, tuple]:
            out = {}
            for i, g in df.groupby("trade_id"):
                people = g[g["pick_round"].isna() & g["player"].notna()]
                if len(people):
                    out[i] = (frozenset({*g["gave"], *g["received"]}), g["date"].iloc[0],
                              {(player_key(r.player), r.received) for r in people.itertuples()},
                              sorted((int(r.pick_round), r.received) for r in g[g["pick_round"].notna()].itertuples()))
            return out

        a, b = shape(k), shape(mine)
        found = same_players = same_picks = 0
        used, missing = set(), []
        for t in a.values():
            hit = next((j for j, m in b.items() if j not in used and m[0] == t[0] and {n for n, _ in m[2]} & {n for n, _ in t[2]}
                        and abs(m[1] - t[1]) <= timedelta(days=30)), None)
            if hit is None:
                missing.append(t)
                continue
            used.add(hit)
            found += 1
            same_players += b[hit][2] == t[2]
            same_picks += b[hit][3] == t[3]
        print(f"{season}: {len(a)} trades with a player on nflverse, {found} found on ESPN "
              f"({same_players} with the same players each way, {same_picks} the same rounds); "
              f"{len(b) - len(used)} only on ESPN")
        for t in missing:
            print("  missing:", t[1], *sorted(t[0]), sorted(t[2]))
        for j in set(b) - used:
            print("  ESPN only:", b[j][1], *sorted(b[j][0]), sorted(b[j][2]))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2024, 2025])
