"""
College football's win probability for made-up states (the 4th-down
decisions, CollegeLeague.fourth_down_wp()), from the models the published
college play-by-play's win probability comes from: sportsdataverse-py 0.2.0's
(MIT), the package that builds the `espn_cfb_pbp` release.

- `ep_model.ubj`: expected points, 7 next-score classes, from the half's
  clock, yards to goal, down, distance and the offense's margin.
- `wp_spread.ubj`: the win probability booster, 13 features, the offense's
  pregame spread among them (decayed over the game, `spread_time`) and its
  expected margin per second left (margin + EP).
- `wp_ot_reach.ubj` and the overtime correction every prediction goes through
  (sportsdataverse's cfb_wp_overtime.adjust_wp()): the boosters were trained
  without games that reached overtime, so a regulation state's win
  probability is (1 - q) * wp + q * tie, q the chance the game reaches
  overtime and tie a logistic in the pregame spread (`OT_SPREAD_SLOPE`, from
  the booster's model card).

The three files come from the package's wheel on PyPI, downloaded once to
`CACHE_DIR` and checked by sha256. The app's requirements pin sportsdataverse
0.1.4 for live games, whose bundled models are older and don't reproduce the
release. tools/validate_cfb_models.py checks this module against it: every
published scrimmage play's EP_start and wp_before from its own state.

The app's states carry nflfastR's names (replay_core._WP_STATE_COLS):
`spread_line` is the game's spread with the home team favored positive
(sportsdataverse's homeTeamSpread), so the offense's is `spread_line` at home
and minus it away, and a change of possession needs no sign flip.
"""

from __future__ import annotations

import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

WHEEL_URL = ("https://files.pythonhosted.org/packages/df/cf/"
             "bf23bc6b417e2b20ddac32150592ddeff9b035e839f911af5b049a736085/"
             "sportsdataverse-0.2.0-py3-none-any.whl")
WHEEL_SHA256 = "40afe1344026719b0febbbc5782e8f60342ddc28f9d69181052b08eb81aa43e6"
MODEL_FILES = {  # file in sportsdataverse/cfb/models/ -> its sha256
    "ep_model.ubj": "88fb8ceebca9601be076616c241ec96f77806cd4ba3f3c684a0928fc50c6859b",
    "wp_spread.ubj": "e0895bd32fd12c730468f877209c6eeebffc27a80936c26d0996a2e4f2528a89",
    "wp_ot_reach.ubj": "89f1239f0349602f6a24b9de463504587fd897289f73a469e25434ec588bd638",
}
CACHE_DIR = Path(os.environ.get("NFLFASTR_MODEL_CACHE",
                                Path.home() / ".cache" / "nfl_replays_pbp")) / "cfb_models"

# The EP model's classes in order, as points for the offense.
EP_SCORES = np.array([7, -7, 3, -3, 2, -2, 0], dtype=float)
EP_FEATURES = ["TimeSecsRem", "yards_to_goal", "distance", "down_1", "down_2", "down_3", "down_4",
               "pos_score_diff_start"]
WP_FEATURES = ["pos_team_receives_2H_kickoff", "spread_time", "TimeSecsRem", "adj_TimeSecsRem",
               "ExpScoreDiff_Time_Ratio", "pos_score_diff_start", "down", "distance", "yards_to_goal",
               "is_home", "pos_team_timeouts_rem_before", "def_pos_team_timeouts_rem_before", "period"]
OT_FEATURES = ["adj_TimeSecsRem", "pos_score_diff_start", "down", "distance", "yards_to_goal",
               "pos_team_timeouts_rem_before", "def_pos_team_timeouts_rem_before", "period"]
# P(win | the game reaches overtime) = 1 / (1 + exp(-slope * the offense's
# spread)): wp_ot_reach.card.json's overtime.spread_slope.
OT_SPREAD_SLOPE = 0.035248


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch(cache_dir: Path) -> None:
    """The wheel from PyPI, its three model files written to `cache_dir`."""
    with urllib.request.urlopen(WHEEL_URL, timeout=120) as r:
        blob = r.read()
    if _sha256(blob) != WHEEL_SHA256:
        raise ValueError("sportsdataverse 0.2.0's wheel doesn't match its sha256")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for name, sha in MODEL_FILES.items():
            data = z.read(f"sportsdataverse/cfb/models/{name}")
            if _sha256(data) != sha:
                raise ValueError(f"{name} in sportsdataverse 0.2.0's wheel doesn't match its sha256")
            tmp = cache_dir / f"{name}.part"
            tmp.write_bytes(data)
            tmp.replace(cache_dir / name)


def load_models(cache_dir: Path = CACHE_DIR) -> dict[str, xgb.Booster]:
    """Download (once) and load the EP, WP and overtime boosters."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {n: cache_dir / n for n in MODEL_FILES}
    if not all(p.exists() and _sha256(p.read_bytes()) == MODEL_FILES[n] for n, p in paths.items()):
        _fetch(cache_dir)
    models = {}
    for key, name in (("ep", "ep_model.ubj"), ("wp", "wp_spread.ubj"), ("ot", "wp_ot_reach.ubj")):
        b = xgb.Booster()
        b.load_model(str(paths[name]))
        models[key] = b
    return models


def _predict(booster: xgb.Booster, X: pd.DataFrame, names: list[str]) -> np.ndarray:
    return booster.predict(xgb.DMatrix(X[names].astype(float), feature_names=names))


def features(states: pd.DataFrame, models: dict) -> pd.DataFrame:
    """sportsdataverse's WP features, the EP model run, from the app's state
    columns (`_WP_STATE_COLS`): the period from the two clocks, the offense's
    spread from `spread_line` and `home` (a missing spread is a pick'em)."""
    half = states["half_seconds_remaining"].to_numpy(dtype=float)
    game = states["game_seconds_remaining"].to_numpy(dtype=float)
    first_half = game - half > 900  # 1800 in the 1st half, 0 in the 2nd
    period = np.where(first_half, np.where(half > 900, 1, 2), np.where(half > 900, 3, 4))
    home = states["home"].to_numpy(dtype=float)
    line = np.nan_to_num(states["spread_line"].to_numpy(dtype=float), nan=0.0)
    spread = np.where(home == 1, line, -line)
    down = states["down"].to_numpy(dtype=float)
    X = pd.DataFrame({
        "TimeSecsRem": half, "adj_TimeSecsRem": game,
        "yards_to_goal": states["yardline_100"].to_numpy(dtype=float),
        "distance": states["ydstogo"].to_numpy(dtype=float), "down": down,
        "down_1": (down == 1).astype(float), "down_2": (down == 2).astype(float),
        "down_3": (down == 3).astype(float), "down_4": (down == 4).astype(float),
        "pos_score_diff_start": states["score_differential"].to_numpy(dtype=float),
        "pos_team_receives_2H_kickoff": states["receive_2h_ko"].to_numpy(dtype=float),
        "is_home": home,
        "pos_team_timeouts_rem_before": states["posteam_timeouts_remaining"].to_numpy(dtype=float),
        "def_pos_team_timeouts_rem_before": states["defteam_timeouts_remaining"].to_numpy(dtype=float),
        "period": period.astype(float), "spread": spread,
    })
    probs = _predict(models["ep"], X, EP_FEATURES).reshape(len(X), -1)
    X["ep"] = probs @ EP_SCORES
    X["ExpScoreDiff_Time_Ratio"] = (X["pos_score_diff_start"] + X["ep"]) / (game + 1)
    X["spread_time"] = spread * np.exp(-4 * (3600 - game) / 3600)
    return X


def wp_from_features(X: pd.DataFrame, models: dict) -> np.ndarray:
    """The offense's win probability on `features()` rows (regulation): the
    booster mixed with the overtime the state may reach, and a state with no
    time left decided by its margin (a tie goes to overtime)."""
    wp = _predict(models["wp"], X, WP_FEATURES)
    q = _predict(models["ot"], X, OT_FEATURES)
    tie = 1 / (1 + np.exp(-OT_SPREAD_SLOPE * X["spread"].to_numpy(dtype=float)))
    out = (1 - q) * wp + q * tie
    margin = X["pos_score_diff_start"].to_numpy(dtype=float)
    final = (X["period"].to_numpy() == 4) & (X["adj_TimeSecsRem"].to_numpy() <= 0)
    return np.where(final, np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, tie)), out)


def wp_for_states(states: pd.DataFrame, models: dict) -> np.ndarray:
    """The offense's win probability in made-up regulation states, the
    columns of replay_core._WP_STATE_COLS. For "what if" states, not plays."""
    if states.empty:
        return np.array([], dtype=float)
    return wp_from_features(features(states, models), models)
