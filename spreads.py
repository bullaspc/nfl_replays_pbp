"""
The NFL game model's inputs and the projected spreads of the Matchup page
(its game) and Team stats' Spreads tab (every game, any two teams).

The model is the Season simulation's (season_sim.py, models/season_sim.json):
`prepared()` gathers what it needs from a season for both pages, so a
regular-season game has the same expected margin on each. `board()` is the spreads': every
game not played yet with its margin, what it's made of, the chance to win and
the betting line, and any two teams set against each other.

How good the spreads are is measured by tools/validate_spread.py, which
writes `CHECK_FILE` for the page to quote.

UI-free but for Streamlit's caching, and not in `leagues._CODE_FILES`, like
rosters.py: a change here doesn't make the season store rebuild.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import ndtr, ndtri

import leagues
import replay_core as core
import season_sim as sim

FIRST_SEASON = 2016  # snap counts, injury reports and the model's fit start here
CHECK_FILE = Path(__file__).parent / "models" / "spread_check.json"
RANGE = 0.80  # the share of games the page's likely range holds


def load_check(path: Path = CHECK_FILE) -> dict | None:
    """tools/validate_spread.py's results, or None without them."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def half_range(sd: float) -> float:
    """Points either side of a spread that hold `RANGE` of the results."""
    return float(ndtri(0.5 + RANGE / 2) * sd)


@st.cache_data(ttl=600, show_spinner=False)
def schedule(season: int) -> pd.DataFrame:
    """nflverse's schedule with ESPN's finals on the games it doesn't have a
    result for yet (it's rebuilt a few times a day; ESPN has them in minutes)."""
    return sim.nfl_with_finals(leagues.load_schedule(season))


@st.cache_data(ttl=30, show_spinner=False)
def live_schedule(season: int) -> pd.DataFrame:
    """`schedule()` with the games in progress counted at their current
    score (not tied ones), for the simulation's Count games in progress."""
    return sim.nfl_with_finals(schedule(season), live=True)


def prior_ratings(season: int) -> pd.Series | None:
    """A season's net EPA/play per team (offense less what the defense
    allowed, opponent-adjusted), under the next season's abbreviations too."""
    sched = leagues.load_schedule(season)
    if sched.empty:
        return None
    weeks = sorted(int(w) for w in sched.loc[sched["game_type"] == "REG", "week"].unique())
    try:
        t = leagues.season_tables(leagues.NFL, season, leagues.NFL.stamp(), (weeks[0], weeks[-1]),
                                  "Regular season", "Opponent-adjusted")
    except leagues.GameLoadError:
        return None
    net = t["offense"]["EPA/play"] - t["defense"]["EPA/play"]
    for new, old in core.FRANCHISE_MOVES.items():
        if old in net.index and new not in net.index:
            net[new] = net[old]
    return net


def season_numbers(season: int, stamp: str, as_of: int | None) -> tuple:
    """The model's season tables, from the regular-season weeks played
    before `as_of` (None: all of them), opponent-adjusted: (offense,
    defense, the weeks covered), None each before any game."""
    played = leagues.season_index(leagues.NFL, season, stamp).reg_weeks
    weeks = [w for w in played if as_of is None or w < as_of]
    if not weeks:
        return None, None, None
    span = (weeks[0], weeks[-1])
    t = leagues.season_tables(leagues.NFL, season, stamp, span, "Regular season", "Opponent-adjusted")
    return (core.season_qualified(t["offense"], core.SEASON_MIN_PLAYS),
            core.season_qualified(t["defense"], core.SEASON_MIN_PLAYS), span)


def prepared(season: int, stamp: str, model: dict, as_of: int | None = None, live: bool = False) -> tuple:
    """A season from a week (None: now) as `season_sim.prepare()` has it:
    (SimInput, games left, lineup changes, the weeks the numbers cover)."""
    off, def_, span = season_numbers(season, stamp, as_of)
    avail = leagues.NFL.availability(season)
    inp, left, changes = sim.prepare(season, (live_schedule if live else schedule)(season), off, def_,
                                     prior_ratings(season - 1), leagues.load_team_divisions(), model,
                                     avail.snaps, avail.injuries, avail.roster, as_of)
    return inp, left, changes, span


@dataclass
class Board:
    games: pd.DataFrame    # not played yet: game_id, week, away, home, neutral, season_sim.PARTS, mu, sd, p_home, line
    pairs: pd.DataFrame    # the row team's expected margin over the column team at a neutral site, strongest first
    hfa: float             # home field, points
    roster_moves: bool     # the pairs count the players off the rosters (not once the regular season is over)
    span: tuple[int, int] | None  # the regular-season weeks the numbers cover


def _playoff_games(sched: pd.DataFrame, season: int, stamp: str, model: dict, as_of: int | None) -> pd.DataFrame:
    """The postseason games with both teams set and not played yet (from
    `as_of` on), as `season_sim.prepare()` has the regular season's: each
    with its own week's injury report and roster."""
    g = sched[(sched["game_type"] != "REG") & sched["home_team"].notna() & sched["away_team"].notna()]
    g = g[g["result"].isna()] if as_of is None else g[g["week"] >= as_of]
    off, def_, _ = season_numbers(season, stamp, as_of)
    if g.empty or off is None:
        return pd.DataFrame()
    reg = sim.regular_season(sched)
    reg = reg[reg["played"] & (reg["week"] < (as_of or np.inf))]
    counts = pd.concat([reg["home"], reg["away"]]).value_counts()
    avail = leagues.NFL.availability(season)
    prior = prior_ratings(season - 1)
    out = []
    for week, d in g.groupby("week"):
        d = pd.DataFrame({"game_id": d["game_id"], "week": int(week), "home": d["home_team"], "away": d["away_team"],
                          "neutral": d["location"].eq("Neutral")}).reset_index(drop=True)
        # From an earlier week, that week's report: a later one wasn't out yet.
        lost = playoff_lineups(d, reg, avail.snaps, avail.injuries, avail.roster, min(int(week), as_of or 99))
        d[sim.PARTS] = sim.margin_parts(d, off, def_, lost, prior, model, counts)
        out.append(d)
    out = pd.concat(out, ignore_index=True)
    out["mu"] = out[sim.PARTS].sum(axis=1)
    out["games_home"], out["games_away"] = out["home"].map(counts), out["away"].map(counts)
    return out


def playoff_lineups(games: pd.DataFrame, reg: pd.DataFrame, snaps: pd.DataFrame, injuries: pd.DataFrame,
                    roster: pd.DataFrame, week: int) -> dict:
    """Each playoff team's players gone (`season_sim.lineup_lost()`) on
    `week`'s report and roster, next to its regular-season games (`reg`)."""
    lost = {}
    if snaps is None or snaps.empty:
        return lost
    for r in games.itertuples(index=False):
        for team in (r.home, r.away):
            ids = reg.loc[(reg["home"] == team) | (reg["away"] == team), "game_id"].unique()
            lost[team] = sim.lineup_lost(core.lineup_change(snaps, injuries, roster, team, week, ids))
    return lost


@st.cache_data(max_entries=4, show_spinner=False, ttl=6 * 3600)
def _board(season: int, stamp: str, avail_stamp: str, as_of: int | None, results: str) -> Board | None:
    model = sim.load_model()
    sched = schedule(season)
    if model is None or sched.empty:
        return None
    inp, left, _, span = prepared(season, stamp, model, as_of)
    tau = dict(zip(inp.teams, inp.team_sd))
    left = left.assign(sd=np.sqrt(model["game_sd"] ** 2 + left["home"].map(tau) ** 2 + left["away"].map(tau) ** 2))
    post = _playoff_games(sched, season, stamp, model, as_of)
    if not post.empty:
        post["sd"] = sim.margin_sd(model, post["games_home"], post["games_away"])
        post["p_home"] = ndtr(post["mu"] / post["sd"])
    games = pd.concat([d for d in (left, post) if not d.empty], ignore_index=True) if len(left) + len(post) else left
    games["line"] = games["game_id"].map(sched.set_index("game_id")["spread_line"]).astype(float)
    keep = ["game_id", "week", "away", "home", "neutral", *sim.PARTS, "mu", "sd", "p_home", "line"]
    pairs = pd.DataFrame(inp.pair, index=inp.teams, columns=inp.teams)
    order = pairs.mean(axis=1).sort_values(ascending=False).index
    return Board(games[keep], pairs.loc[order, order], model["hfa"], not left.empty, span)


def board(season: int, stamp: str, as_of: int | None = None) -> Board | None:
    """The season's projected spreads from a week on (None: now), or None
    without the model or the schedule. Cached by the data's stamps and the
    games finished so far, so a new final redoes it."""
    sched = schedule(season)
    if season < FIRST_SEASON or sched.empty:
        return None
    return _board(season, leagues.data_stamp(leagues.NFL, season, stamp), leagues.nflverse_stamp("injuries"), as_of,
                  sim.results_key(sched.loc[sched["result"].notna(), "game_id"]))
