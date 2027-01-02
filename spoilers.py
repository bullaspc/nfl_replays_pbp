"""The spoiler line: the first week whose results a viewer hasn't seen.

Set on any page (`picker()`, in the sidebar) and kept for the session in
`_spoiler` by (league, season), so every page reads the same one; the replay
also keeps it in its URL as `upto`. Each page leaves out the games from that
week on: the replay doesn't list later weeks and keeps the ticker off, Team
stats, Player stats and Matchup count only the weeks before it, and the Season simulation
starts from it without showing what happened.

Weeks are the league's own numbers (the NFL's postseason is weeks 19–22, 18–21
before 2021); college's postseason, numbered from 1 again in its feed, is
`POSTSEASON`, after every regular-season week. UI only, outside
`leagues._CODE_FILES` like rosters.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import leagues

POSTSEASON = 99  # college's postseason, after every regular-season week
OFF = "Nothing hidden"


def week_keys(league, week: pd.Series, postseason: pd.Series) -> pd.Series:
    """The spoiler line's week for each game or play: its week, or
    `POSTSEASON` for a college postseason game."""
    w = pd.to_numeric(week, errors="coerce").fillna(0).astype(int)
    if league is leagues.COLLEGE:
        w = w.where(~postseason.fillna(False).astype(bool), POSTSEASON)
    return w


def game_weeks(league, games: pd.DataFrame) -> pd.Series:
    """`week_keys()` of `League.games()` rows."""
    post = (games["season_type"].eq(3) if "season_type" in games.columns
            else games.get("game_type", pd.Series("REG", index=games.index)).ne("REG"))
    return week_keys(league, games["week"], post)


def postseason_past(league, games: pd.DataFrame, line: int) -> bool:
    """Whether any postseason game of a season (`leagues.SeasonIndex.games`)
    is from the line's week or later: the pages then leave the postseason
    out, since it isn't picked by week."""
    post = games[games["postseason"]]
    return bool((week_keys(league, post["week"], post["postseason"]) >= line).any())


def season_weeks(league, season: int, stamp: str) -> dict[int, str]:
    """The season's weeks with a game kicked off, in order: week → label
    ("Week 7", college's "Postseason"); empty if the games can't be listed."""
    try:
        g = league.week_list(season, stamp)
    except leagues.GameLoadError:
        return {}
    if g.empty or "week" not in g.columns:
        return {}
    out: dict[int, str] = {}
    for w, lab in sorted(zip(game_weeks(league, g), g["week_label"]), key=lambda t: t[0]):
        out.setdefault(int(w), str(lab))  # the week's first label
    return out


def picker(league, season: int, stamp: str, page: str) -> int | None:
    """The sidebar's "Hide results from" box: the first week not seen, or
    None. `page` keeps each page's widget key its own; the value is the
    session's, so it carries from page to page."""
    weeks = season_weeks(league, season, stamp)
    store = st.session_state.setdefault("_spoiler", {})
    k = (league.key, season)
    if k not in store:
        # A link with the line in it (the replay's `upto`), for its league and season.
        q = st.query_params
        store[k] = None
        if (q.get("upto", "").isdigit() and q.get("league", league.name) == league.name
                and q.get("season", str(season)) == str(season)):
            store[k] = int(q["upto"])
    options = [None] + list(weeks)
    if store[k] is not None and store[k] not in options:
        options.append(store[k])
    wkey = f"_spoiler_{page}_{league.key}_{season}"
    st.session_state[wkey] = store[k]  # the session's value, whichever page set it

    def _changed() -> None:
        store[k] = st.session_state[wkey]

    st.selectbox(
        "🙈 Hide results from", options, key=wkey, on_change=_changed,
        format_func=lambda w: OFF if w is None else weeks.get(w, f"Week {w}"),
        help="The first week you haven't watched. Every page then leaves out the games from "
             "that week on: the replay lists no later weeks and keeps the ticker off, Team "
             "stats, Player stats and Matchup count only the weeks before it, and the Season simulation "
             "starts from it without showing what happened. Kept as you move between pages, "
             "and in the replay's link.")
    return store[k]


def label(league, season: int, stamp: str, week: int) -> str:
    """"Week 7" / "Postseason" for a spoiler line."""
    return season_weeks(league, season, stamp).get(week, f"Week {week}")
