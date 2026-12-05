"""
Rebuild one league's entry of models/fourth_choice.json
(replay_core.fit_fourth_choice()): how often teams go for it, kick a field
goal or punt on 4th down by distance, field position, score and clock, for
leagues without a 4th-down WP model (college). Game management's play call
reads it on 4th down and on the half's last play.

    python tools/build_fourth_choice.py CFB 2023 2025

It prints the log loss of the choice on each season left out of the fit in
turn, next to the fitted seasons' overall shares.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfb_feed  # noqa: E402
import replay_core as core  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "models" / "fourth_choice.json"


def situations(season: int) -> pd.DataFrame:
    pbp = cfb_feed.to_pbp(cfb_feed.read_season(season), core.PBP_COLS).assign(season=season)
    return core.fourth_situations(pbp.reset_index(drop=True))


def log_loss(sits: pd.DataFrame, probs: pd.DataFrame) -> float:
    p = probs.to_numpy()[np.arange(len(sits)), sits["choice"].map({"Go": 0, "FG": 1, "Punt": 2}).to_numpy()]
    return float(-np.log(np.clip(p, 1e-4, 1)).mean())


def main(league: str, first: int, last: int) -> None:
    if league != "CFB":
        sys.exit("only CFB: the NFL's 4th downs use the WP model and coach profiles (build_coach_table.py)")
    seasons = {y: situations(y) for y in range(first, last + 1)}
    total, base, n = 0.0, 0.0, 0
    for y, held in seasons.items():
        rest = pd.concat([s for k, s in seasons.items() if k != y], ignore_index=True)
        model = core.fit_fourth_choice(rest)
        shares = rest["choice"].value_counts(normalize=True)
        flat = pd.DataFrame({k: shares.get(k, 0.0) for k in core.FOURTH_OPTIONS}, index=held.index)
        ll = log_loss(held, core.coach_probs(core.kick_options(held), model))
        print(f"  {y} left out: {len(held)} 4th downs, log loss {ll:.4f} (overall shares {log_loss(held, flat):.4f})")
        total += ll * len(held)
        base += log_loss(held, flat) * len(held)
        n += len(held)
    print(f"{league} {first}-{last} out of sample: log loss {total / n:.4f} (overall shares {base / n:.4f})")
    sits = pd.concat(seasons.values(), ignore_index=True)
    model = core.fit_fourth_choice(sits)
    model["fit"] = {"seasons": [first, last], "downs": int(len(sits)),
                    "shares": sits["choice"].value_counts(normalize=True).round(4).to_dict()}
    old = json.loads(OUT.read_text()) if OUT.exists() else {}
    old[league] = model
    OUT.write_text(json.dumps(old, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
