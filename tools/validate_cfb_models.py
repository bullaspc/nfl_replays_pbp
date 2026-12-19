"""
Check cfb_models (college EP and win probability on made-up states, for the
4th-down decisions) against the published college play-by-play, whose
EP_start and wp_before come from the same models.

1. The models: every regulation scrimmage snap's state, as the release has it,
   renamed to the app's state columns (replay_core._WP_STATE_COLS) and run
   through cfb_models; EP vs EP_start, WP vs wp_before.
2. The app's path: the 4th downs core.fourth_situations() takes from
   cfb_feed.to_pbp(), the states the decisions start from, WP vs the
   published home_wp. Most of the difference is timeouts: to_pbp recounts
   them (3 a half, from the timeout rows), where sportsdataverse's counts
   take TV timeouts as a team's (2025: about 70% of 4th downs have the same
   counts, and 94% are within 0.01 with the release's counts swapped in).

    python tools/validate_cfb_models.py 2025 [path to the season's release parquet]
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cfb_feed  # noqa: E402
import cfb_models  # noqa: E402
import replay_core as core  # noqa: E402

STATE = {  # the release's pre-snap columns → the app's
    "start.TimeSecsRem": "half_seconds_remaining", "start.adj_TimeSecsRem": "game_seconds_remaining",
    "pos_score_diff_start": "score_differential", "start.down": "down", "start.distance": "ydstogo",
    "start.yardsToEndzone": "yardline_100", "start.is_home": "home",
    "start.posTeamTimeouts": "posteam_timeouts_remaining",
    "start.defPosTeamTimeouts": "defteam_timeouts_remaining",
    "start.pos_team_receives_2H_kickoff": "receive_2h_ko", "homeTeamSpread": "spread_line",
}
COLS = list(STATE) + ["period", "type.text", "kickoff_play", "EP_start", "wp_before", "start.pos_team_spread"]


def summary(name: str, diff: np.ndarray) -> None:
    d = np.abs(diff[~np.isnan(diff)])
    print(f"  {name}: n={len(d):,}  median |diff| {np.median(d):.5f}  p95 {np.percentile(d, 95):.4f}  "
          f"p99 {np.percentile(d, 99):.4f}  within 1e-4 {np.mean(d < 1e-4):.1%}  within 0.01 {np.mean(d < 0.01):.1%}")


def main(season: int, path: str | None) -> None:
    if path:
        src = path
    else:
        r = requests.get(cfb_feed._season_url(season), timeout=180)
        r.raise_for_status()
        src = io.BytesIO(r.content)
    raw = pd.read_parquet(src, columns=sorted(set(COLS) | set(cfb_feed.RAW_COLS)))
    models = cfb_models.load_models()

    # 1. The models on the release's own states.
    d = raw[raw["start.down"].between(1, 4) & raw["period"].between(1, 4)
            & raw["wp_before"].notna() & ~raw["kickoff_play"].fillna(False).astype(bool)
            & raw["type.text"].ne("Timeout")]
    states = d[list(STATE)].rename(columns=STATE).astype(float)
    X = cfb_models.features(states, models)
    wp = cfb_models.wp_from_features(X, models)
    print(f"{season}: regulation scrimmage snaps (no kickoffs or timeouts), the release's states")
    off_spread = X["spread"].to_numpy() - d["start.pos_team_spread"].astype(float).fillna(0).to_numpy()
    print(f"  offense's spread from spread_line and home: {np.mean(np.abs(off_spread) < 1e-9):.1%} as published")
    print(f"  period from the clocks: {np.mean(X['period'].to_numpy() == d['period'].to_numpy()):.1%} as published")
    summary("EP vs EP_start", X["ep"].to_numpy() - d["EP_start"].to_numpy(dtype=float))
    summary("WP vs wp_before", wp - d["wp_before"].to_numpy(dtype=float))
    off = np.abs(wp - d["wp_before"].to_numpy(dtype=float)) > 0.01
    if off.any():
        print("  off by more than 0.01, by play type:",
              d.loc[off, "type.text"].value_counts().head(5).to_dict())

    # 2. The app's 4th downs, from to_pbp.
    pbp = cfb_feed.to_pbp(raw[cfb_feed.RAW_COLS], core.PBP_COLS)
    sits = core.fourth_situations(pbp)
    sits["down"] = 4.0
    pub = pbp.loc[sits["row"], "home_wp"].to_numpy(dtype=float)
    pub = np.where(sits["home"] == 1, pub, 1 - pub)
    mine = cfb_models.wp_for_states(sits[core._WP_STATE_COLS], models)
    print(f"{season}: 4th downs the decisions grade (fourth_situations over to_pbp)")
    print(f"  with a spread: {sits['spread_line'].notna().mean():.1%}")
    summary("WP vs published home_wp", mine - pub)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
