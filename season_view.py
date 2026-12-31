"""What the Team stats and Player stats pages share: the sidebar (league,
season, games, weeks, situation filters), the selection's tables, the
comparison with earlier seasons and the Methodology's common parts.

Both pages draw the same sidebar with the same keys (`_ss_`), kept for the
session (`persist_state`), so the selection carries over from one page to the
other. UI and caching only, outside `leagues._CODE_FILES` like rosters.py:
leagues.py loads and caches, replay_core computes, views styles.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

import leagues
import spoilers
from replay_core import (ADJUST_MAX_PASSES, COMPARE_ABS_FULL, COMPARE_FULL_PCT, COMPARE_MODES,
    FRANCHISE_MOVES, FREEZING_F, HOT_F, OT_QTR, PLAYER_MIN_PLAYS, SEASON_MIN_PLAYS, SHRINK_GAMES,
    VENUES, WEATHER, WINDY_MPH, PlayFilter)

QUARTERS = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", OT_QTR: "OT"}
_TODAY = date.today()
# A season is named for the year it starts in; before September it's last year's.
LATEST_SEASON = _TODAY.year if _TODAY.month >= 9 else _TODAY.year - 1

COMPARE_MAX = 3  # earlier seasons at once: each is a season's play-by-play to load
COMPARE_STATS_MAX = 4

# What each page calls itself and what Add seasons does on it.
_PAGES = {
    "team": ("📊", "Team", "The Teams table adds these seasons' rows",
             " The Team tab stays on the season above."),
    "player": ("🏃", "Player", "The leaderboards add these seasons' rows", ""),
}
_KEEP = {"persist_state": "session"}  # the sidebar carries over between the two pages
_MOVED_TO = {old: new for new, old in FRANCHISE_MOVES.items()}  # OAK → LV, …


def current_team(team: str) -> str:
    """A team's abbreviation now (a moved franchise's old one mapped)."""
    return _MOVED_TO.get(team, team)


@dataclass
class Selection:
    """The sidebar's picks and what they load."""
    league: leagues.League
    season: int
    stamp: str
    spoiler_week: int | None
    class_years: dict      # college rosters' class years (Fr … Sr); empty for the NFL
    draft_board: dict      # next year's NFL draft boards (college)
    team_names: dict       # abbreviation → name
    ranked_teams: pd.Series
    shown_teams: list      # the ranked ones the division / conference filter keeps, by name
    weeks: tuple[int, int]
    part: str
    adjust: str
    venue: str
    play_filter: PlayFilter
    min_team_plays: int
    tables: dict           # leagues.season_tables() of the selection
    note: str              # the selection in words, for the captions
    more_tables: dict      # Add seasons: each earlier season's tables

    @property
    def adjusted(self) -> bool:
        return leagues.SEASON_ADJUST[self.adjust]

    @property
    def multi(self) -> bool:
        """Several seasons in the tables."""
        return bool(self.more_tables)

    @property
    def can_compare(self) -> bool:
        """The comparison with earlier seasons is NFL only."""
        return isinstance(self.league, leagues.NFLLeague)

    @property
    def games_max(self) -> int:
        return int(self.tables["offense"]["Games"].max())

    def nm(self, team: str) -> str:
        """The team's name (`league.team_names()`), else its abbreviation."""
        return self.team_names.get(team, team)

    def default_min(self, kind: str, per_game: float | None = None) -> int:
        """The default player minimum: the per-game one (`PLAYER_MIN_PLAYS`)
        × games, scaled by the share of plays the filters keep."""
        per_game = PLAYER_MIN_PLAYS[kind] if per_game is None else per_game
        return max(1, round(per_game * self.games_max * self.tables["play_share"]))

    # The season against earlier ones, each taken over the same selection:
    # games, weeks, situation, venue and Raw / adjusted.
    def compare_controls(self, where: str) -> tuple[list[int], str]:
        """The earlier seasons to compare with (a dropdown, newest first) and
        how a change is written (a radio: % or Normal), as `COMPARE_MODES`."""
        earlier = list(range(self.season - 1, self.league.first_season - 1, -1))
        c1, c2 = st.columns([3, 2])
        years = c1.multiselect("Compare with seasons", earlier, max_selections=COMPARE_MAX,
                               placeholder="Pick earlier seasons",
                               key=f"_ss_cmp_{where}_{self.season}")
        mode = c2.radio("Variation", list(COMPARE_MODES), horizontal=True, key=f"_ss_cmp_mode_{where}",
                        help="%: the change relative to the earlier season's value. Normal: the "
                             "difference, in the stat's own units (rates in percentage points).")
        return sorted(years, reverse=True), COMPARE_MODES[mode]

    def earlier_tables(self, years: list[int]) -> dict[int, dict]:
        """`leagues.season_tables` for each earlier season, over the selection."""
        out = {}
        for y in years:
            try:
                with st.spinner(f"Loading the {y} season…"):
                    out[y] = leagues.season_tables(self.league, y, self.stamp, self.weeks, self.part,
                                                   self.adjust, self.play_filter, self.venue)
            except leagues.GameLoadError as e:
                st.warning(f"{y}: {e}")
        return out

    def compare_note(self, mode: str) -> str:
        """What the comparison tables show, for their captions."""
        return ("Each earlier season is taken over the same selection (" + (self.note or "all games")
                + "; the same week numbers). "
                + ("Δ% is the change relative to the earlier value (one near 0, like an EPA/play, "
                   "makes it large: Normal reads better there). " if mode == "pct" else
                   "Δ is the difference, in the stat's units (rates in percentage points). ")
                + f"Green is a change for the better, red for the worse, strongest at ±{COMPARE_FULL_PCT:.0f}%"
                " relative (EPA, CPOE and RYOE, which sit near 0, by the difference: ±"
                f"{COMPARE_ABS_FULL['EPA/play']} EPA/play, ±{COMPARE_ABS_FULL['CPOE']:.0f} CPOE, "
                f"±{COMPARE_ABS_FULL['RYOE/att']} RYOE/att); volumes and style stay plain. "
                "A dash: no row that season.")


def select(page: str) -> Selection:
    """Draw the sidebar and the title of `page` ("team" or "player") and load
    the selection. Stops the page, with a message, when there's nothing to show."""
    icon, name, adds, stays = _PAGES[page]
    with st.sidebar:
        st.header("Season")
        league = leagues.LEAGUES[st.radio("League", list(leagues.LEAGUES), horizontal=True,
                                          key="_ss_league", **_KEEP)]
        season = int(st.number_input("Season", min_value=league.first_season,
                                     max_value=LATEST_SEASON, value=LATEST_SEASON,
                                     key="_ss_season", **_KEEP))
        # More seasons: the tables list their rows too, with a Season column.
        # Earlier ones only: they're finished, no spoilers. College takes two:
        # a season the store doesn't keep (situation filters, venue) is
        # computed from its play-by-play, ~250 MB a season in memory.
        more_seasons = []
        if season > league.first_season:
            _nfl = isinstance(league, leagues.NFLLeague)
            more_seasons = sorted(st.multiselect(
                "Add seasons", list(range(season - 1, league.first_season - 1, -1)),
                max_selections=3 if _nfl else 2, placeholder="Earlier seasons",
                key=f"_ss_more_{league.name}_{season}", **_KEEP,
                help=f"{adds}, with a Season column, each over the same selection (games, week "
                     "numbers, situation, venue, Raw / adjusted) and colored within its own "
                     f"season.{stays}"
                     + ("" if _nfl else f" The {league.season_group_label} filter uses the main "
                                        "season's conferences for every season.")), reverse=True)

    st.title(f"{icon} {league.name} {name} Stats · {season}"
             + "".join(f", {y}" for y in more_seasons))
    title_note = st.empty()  # filled once the spoiler line is known (sidebar, below)

    stamp = league.stamp()
    class_years = league.class_years(season, stamp)
    draft_board = league.draft_board(season, stamp)
    try:
        with st.spinner(f"Loading the {season} season…"):
            pbp_all = league.season_pbp(season, stamp)
            ranked_teams = league.season_teams(season, stamp)
    except leagues.GameLoadError as e:
        st.warning(str(e))
        st.stop()

    reg_weeks = sorted(int(w) for w in pbp_all.loc[~pbp_all["postseason"], "week"].dropna().unique())
    has_post = bool(pbp_all["postseason"].any())

    with st.sidebar:
        # The spoiler line: only the weeks before it, and the postseason only
        # once all of it is before it (it isn't picked by week).
        spoiler_week = spoilers.picker(league, season, stamp, "season")
    what = f"The replay's {name.lower()} stats over a season"
    if spoiler_week is None:
        title_note.caption(f"{what}. This page shows results: set **Hide results from** in the "
                           "sidebar to leave out the weeks you haven't watched.")
    else:
        line = spoilers.label(league, season, stamp, spoiler_week)
        title_note.caption(f"{what}, before {line}: nothing from {line} on is counted or shown "
                           "(**Hide results from**).")
        reg_weeks = [w for w in reg_weeks if w < spoiler_week]
        has_post = has_post and not (spoilers.pbp_weeks(league, pbp_all[pbp_all["postseason"]])
                                     >= spoiler_week).any()
        if not reg_weeks and not has_post:
            st.info(f"No games before {line}.")
            st.stop()

    with st.sidebar:
        parts = [p for p, (reg, post) in leagues.SEASON_PARTS.items()
                 if (not reg or reg_weeks) and (not post or has_post)]
        part = st.radio("Games", parts, index=parts.index("Regular season") if "Regular season" in parts
                        else 0, horizontal=True, key="_ss_part", **_KEEP)
        weeks = (reg_weeks[0], reg_weeks[-1]) if reg_weeks else (0, 0)
        if leagues.SEASON_PARTS[part][0] and len(reg_weeks) > 1:
            weeks = st.select_slider("Regular-season weeks", options=reg_weeks, value=weeks,
                                     # A newly published week resets it to the full range.
                                     key=f"_ss_weeks_{league.name}_{season}_{reg_weeks[-1]}", **_KEEP)
        groups = sorted(g for g in ranked_teams.unique() if g)
        picked = st.multiselect(league.season_group_label, groups, placeholder="All",
                                key=f"_ss_groups_{league.name}", **_KEEP)
        adjust = st.radio("Stats", list(leagues.SEASON_ADJUST), horizontal=True, key="_ss_adjust",
                          help="Opponent-adjusted: each offense's numbers less the average strength "
                               "of the defenses it faced, and each defense's less that of the "
                               "offenses it faced, iterated until they settle (like SRS). Counts of "
                               "plays, time of possession, penalties, aDOT and defenders' stats "
                               "stay as played.", **_KEEP)
        st.subheader("Situation")
        venue = st.radio("Venue", list(VENUES), horizontal=True, key="_ss_venue",
                         help="Each team's own home or away games, for its offense and its defense.",
                         **_KEEP)
        quarters = st.multiselect("Quarters", list(QUARTERS), placeholder="All", key="_ss_quarters",
                                  format_func=QUARTERS.get, **_KEEP)
        garbage = None
        if st.checkbox("Exclude garbage time", key="_ss_garbage",
                       help="Drops plays where the offense's win probability before the snap is "
                            "below the cutoff or above 100% minus it.", **_KEEP):
            garbage = st.slider("Win probability cutoff (%)", 1, 25, 10, key="_ss_garbage_wp",
                                **_KEEP) / 100
        clutch = None
        if st.checkbox("Clutch time only", key="_ss_clutch",
                       help="The last minutes of the 4th quarter and all of overtime, with the "
                            "score within the margin before the snap.", **_KEEP):
            clutch = (st.slider("Minutes left in the 4th quarter", 1, 15, 15, key="_ss_clutch_min",
                                **_KEEP),
                      st.slider("Score within (points)", 0, 16, 8, key="_ss_clutch_pts", **_KEEP))
        weather = []
        if league.has_weather:
            weather = st.multiselect(
                "Weather", list(WEATHER), format_func=WEATHER.get, placeholder="Any",
                key="_ss_weather",
                help="Only games played in any of the picked conditions: snow or rain in the "
                     "gamebook's weather line, kickoff temperature, wind, or a dome / closed roof "
                     "(outdoor conditions never count under a roof). Whole games, for both teams.",
                **_KEEP)
        play_filter = PlayFilter(tuple(sorted(quarters)), garbage, clutch,
                                 tuple(k for k in WEATHER if k in weather))
        min_team_plays = SEASON_MIN_PLAYS
        if page == "team":
            min_team_plays = int(st.number_input(
                "Min plays per team", min_value=0, value=SEASON_MIN_PLAYS, step=5,
                key="_ss_min_team_plays",
                help="Teams with fewer plays (offense) or plays faced (defense) in the selection "
                     "aren't shown or ranked: their rates would be mostly chance.", **_KEEP))
        st.caption(f"Data as of {stamp}")

    # Abbreviations (TTU, USM, JAX, …) are hard to place: the team tables show
    # names, college schools ("Texas Tech") and NFL nicknames ("Jaguars").
    names = league.team_names(season, stamp)
    shown_teams = sorted(ranked_teams.index[ranked_teams.isin(picked)] if picked else ranked_teams.index,
                         key=lambda t: names.get(t, t).lower())

    with st.spinner("Computing season stats…"):
        tables = leagues.season_tables(league, season, stamp, weeks, part, adjust, play_filter, venue)
    if tables["offense"].empty:
        st.info("No games in that weather in this selection." if play_filter.weather
                else "No plays in this selection.")
        st.stop()

    note = f"weeks {weeks[0]}–{weeks[1]}" if leagues.SEASON_PARTS[part][0] else ""
    note = {"Regular season": note, "Postseason": "postseason", "Both": f"{note} + postseason"}[part]
    filter_notes = [
        " + ".join(QUARTERS[q] for q in sorted(quarters)) if quarters else "",
        f"no garbage time (WP {garbage:.0%}–{1 - garbage:.0%})" if garbage is not None else "",
        f"clutch (last {clutch[0]} min of Q4 + OT, within {clutch[1]})" if clutch else "",
        f"{venue.lower()} games" if VENUES[venue] else "",
        " or ".join(WEATHER[k].split(" ", 1)[1].lower() for k in play_filter.weather) + " games"
        if play_filter.weather else "",
        "opponent-adjusted" if leagues.SEASON_ADJUST[adjust] else "",
    ]
    note = " · ".join(n for n in [note, *filter_notes] if n)

    sel = Selection(league, season, stamp, spoiler_week, class_years, draft_board, names, ranked_teams,
                    shown_teams, weeks, part, adjust, venue, play_filter, min_team_plays, tables, note, {})
    if more_seasons:
        sel.more_tables = sel.earlier_tables(more_seasons)
    return sel


# ---------- Methodology ----------
def method_data(league) -> str:
    """The Methodology's opening: the data, and what a play and a success are."""
    college = league.season_group_label == "Conference"
    return f"""
**Data.** {"College play-by-play from ESPN as published by sportsdataverse, with its college "
           "EPA model; games count when an FBS team played in them, and only FBS teams are "
           "ranked (FCS opponents still count as opponents)" if college else
           "nflverse's nflfastR play-by-play, with nflfastR's EPA model"}. Only finished, published
games are used; the sidebar picks the regular-season weeks and/or the postseason.

**Definitions** are the replay's. Plays are pass attempts (sacks included) plus rush attempts
(scrambles and kneels included); a play is a *success* when its EPA is above 0, and SR is the share
of successes. EPA/play and SR also count a pass or run a penalty wiped out ("No Play"), whose EPA is
the penalty's, for the offense and the players named on it; play counts, yards and other rates
count real plays only."""


METHOD_ADJUST = f"""**Opponent adjustment** (Stats: Opponent-adjusted). Each offense's season value is reduced by
the average *strength* of the defenses it faced, and each defense's by that of the offenses it
faced; a strength is how far a team's adjusted value sits from the league average. Because each
team's strength depends on its opponents' adjusted values, the two are recomputed in turn until
they stop moving (at most {ADJUST_MAX_PASSES} passes), as the Simple Rating System does for
points. A team's strength is shrunk toward average by games ÷ (games + {SHRINK_GAMES}), so a team
seen in only a game or two can't swing its opponents' numbers, and the league average is kept
where it was. Play counts, time of possession, a team's own penalties, aDOT and defenders' stats
stay as played.
A player's SR% and EPA/play are adjusted by the strength of the defenses his plays came against,
weighted by how many plays he had against each. The adjustment adds and subtracts, so a team or
player with only a few plays in a cell can land past what the stat can be (a success rate below
0% or above 100%, fewer than 0 turnovers a game, more rushes and completions than plays, fewer QB
hits than sacks): such a value is shown at the nearest one it can take."""

METHOD_FILTERS = f"""**Filters** (sidebar, Situation). *Home / Away* keeps each team's own home or away games, for its
offense and its defense (neutral-site games count for the team listed at home); with
Opponent-adjusted on, opponent strengths still come from all games and only the team's venue games
are adjusted, by the opponents it met there. *Quarters* keeps plays in the picked quarters (OT is
every overtime period). *Exclude garbage time* drops plays where the offense's win probability
before the snap is below the cutoff or above 100% minus it (default 10%–90%). *Clutch time* keeps
the last minutes of the 4th quarter (default all 15) and overtime when the score before the snap is
within the margin (default 8, one score). *Weather* (NFL) keeps whole games played in any of the
picked conditions: snow or rain named in the gamebook's weather line (forecasts such as "chance of
rain" don't count), a kickoff temperature at or below {FREEZING_F}°F or at or above {HOT_F}°F, wind
at or above {WINDY_MPH} mph, or a dome or closed roof; under a roof nothing else counts. Filters act on plays, so Games counts the games with a
play left in, per-game numbers and time of possession cover only the plays kept, and the default
player minimums shrink with the share of plays kept."""

METHOD_LIMITS = """**Limits.** No home-field term in the adjustment. The adjustment is
additive, not a regression, and like any season stat it is noisy on small samples: early weeks,
the postseason, or a team's few plays in one situation."""
