"""
The Season stats page: the replay's team and player stats over a whole season
(or some of its weeks), for every season a league has published. Teams are
ranked against each other: counts are per game, and each cell is colored by
its percentile among the season's teams (FBS teams for college).

Unlike the replay this page shows results; there is no play cursor here.
No data loading or stat logic of its own: leagues.py loads and caches,
replay_core computes, views styles.
"""

from datetime import date
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import leagues
import spoilers
from rosters import load_roster, roster_groups, roster_table
from replay_core import (FRANCHISE_MOVES, SEASON_ADJUST_SKIP, SEASON_VOLUME,
    MIDDLE8_SECS, FUMBLE_RECOVERY_RATE, INT_PER_PASS_DEFENSED, TURNOVER_POINTS,
    USAGE_GLOSSARY, USAGE_MIN_PER_GAME, USAGE_RATE_COLS, share_hhi, MIX_DECIDED_WP, MIX_OPEN_WP,
    MIX_PREDICTABILITY, MIX_BOUNDS, MIX_EVEN_Z, season_play_mix,
    ADJUST_MAX_PASSES, CHART_ROWS, CLASS_COL, COMPARE_ABS_FULL, COMPARE_FULL_PCT, COMPARE_MODES, PLAYER_LOWER_IS_BETTER, EXPLOSIVE_RUN_YDS, HEAVY_BOX, LINE_ROWS, NGS_CHART_COLS, NGS_COLS, NGS_GLOSSARY,
    NGS_RATE_COLS, PLAYER_GLOSSARY, SCRAMBLE_FIRST_SEASON, SCRAMBLE_MIN_PLAYS, SCATTER_HIGHER_IS_BETTER, SCATTER_LOWER_IS_BETTER,
    PLAYER_MIN_PLAYS, PLAYER_VOLUME_COL, FG_BANDS, KICK_GLOSSARY, KICK_MIN_PER_GAME, KICK_RATE_COLS,
    KICK_VOLUME_COL, PUNT_GLOSSARY, PUNT_TOUCHBACK_YDS,
    OT_QTR, SEASON_MIN_PLAYS, SHRINK_GAMES, SR_SITUATIONS, STUFF_MAX_YDS, OPPORTUNITY_RUN_YDS, SCORING_OPP_YDS, TENDENCY_DOWNS, VENUES, NO_FILTER, PlayFilter, WEATHER, weather_games, FREEZING_F, HOT_F, WINDY_MPH,
    availability_summary, by_roles, has_air_yards, injury_report, snap_roles, team_snaps, venue_plays, weekly_snaps,
    pass_tendencies, run_tendencies, season_lower_is_better, season_player_distributions,
    season_qualified, season_rank_label, season_ranks, situational_distributions_from,
    situational_table, team_chart_games, team_chart_summary, team_schedule, with_class_year, with_draft,
    with_nextgen, compare_team, player_season_compare, team_season_compare, teams_season_compare,
    FOURTH_FG_MAX, FOURTH_PLAY_SECS, FOURTH_PUNT_MIN, FOURTH_TOSS_UP, _ordinal, fourth_down_summary,
    fourth_down_table, COACH_ZONE_LABELS, COACH_ZONES, coach_table,
)
from views import (draft_note, style_play_mix, style_usage_table,
    mobile_css, section_nav, pass_tendency_figure, player_scatter_figure, run_tendency_figure, stat_table,
    team_scatter_figure,
    style_availability_summary, SCATTER_MAX_LABELS,
    style_defense_table, style_injury_report, style_kicking_table,
    style_chart_games, style_player_table, style_season_table, style_snap_table, style_sr_table,
    style_team_chart, style_team_season,
    style_team_schedule, style_weekly_snaps, style_player_compare, style_team_compare,
    style_teams_compare, style_fourth_downs, style_fourth_summary, style_coach_table,
)

st.set_page_config(page_title="Season Stats", layout="wide", page_icon="📊")
mobile_css()  # the Team tab's sticky section links

QUARTERS = {1: "Q1", 2: "Q2", 3: "Q3", 4: "Q4", OT_QTR: "OT"}

# The team table's column groups (replay_core.SEASON_COLS is "All").
TEAM_VIEWS = {
    "Efficiency": ["Games", "EPA/play", "Pass EPA/play", "Rush EPA/play", "SR", "Pass SR", "Rush SR",
                   "ED SR", "CMP%", "CPOE", "aDoT", "RYOE/att", "Yds/Play", "Yds/Dropback", "Explosive %",
                   "1st Down %", "3rd Down %", "RZ TD%", "Havoc %", "Pts/Drive", "RZ Trip TD%", "Turnovers",
                   "Lost Poss."],
    # Game on Paper's Drives and Expected points groups (a defense has Off. EPA
    # only: special teams and penalties are its team's, not "allowed")
    "Drives": ["Games", "Drives", "Avg Start", "Plays/Drive", "Yds/Drive", "Avail Yds %", "Pts/Drive",
               "Scoring Opps", "Pts/Opp", "RZ Trip TD%"],
    "EPA": ["Games", "Total EPA", "Off. EPA", "ST EPA", "Penalty EPA", "EPA/play", "Pass EPA/play",
            "Rush EPA/play", "SR"],
    # The middle eight and turnover luck (a defense: what it allowed in the
    # middle eight; luck is its team's, in the offense table)
    "Middle 8 & luck": ["Games", "M8 Pts", "M8 Margin", "M8 EPA/play", "Turnovers", "TO Luck",
                        "Luck Pts"],
    "Volume": ["Games", "Plays", "Pass Plays", "Rush Plays", "Rush+Comp", "Pass Yds", "Rush Yds",
               "Total Yds", "Drives", "Scoring Opps", "Turnovers", "Lost Poss.", "Penalties", "Penalty Yds",
               "TOP"],
    "Line play": ["Games", *LINE_ROWS],
    "Charting": ["Games", *CHART_ROWS],  # FTN's, NFL 2022 on
    "All": None,
}
SIDES = {"Offense": "posteam", "Defense (allowed)": "defteam"}
PLAYER_KINDS = {"Passing": "passing", "Rushing": "rushing", "Receiving": "receiving",
                "Usage": "usage", "Defense": "defenders", "Kicking": "kicking",
                "Punting": "punting"}
_TODAY = date.today()
# A season is named for the year it starts in; before September it's last year's.
LATEST_SEASON = _TODAY.year if _TODAY.month >= 9 else _TODAY.year - 1


def _charting_note(side: str, ftn: bool, n_charted: int, n_games: int) -> str:
    """What the charting columns are, for the captions."""
    note = ("**Charting**, downs only: Under C % (snaps under center, not in the shotgun or "
            "pistol) and No-huddle % per snap, from the play text")
    if not ftn:
        return note + (f". FTN's charting (motion, play action, blitzes, catchable throws …) "
                       f"covers the NFL from {leagues.CHART_FIRST_SEASON} on.")
    return (note + "; the rest by FTN Data via nflverse (CC-BY-SA 4.0), over the plays FTN has "
            "charted" + (f" ({n_charted} of the selection's {n_games} games so far)"
                         if n_charted < n_games else "")
            + ". Motion % and RPO % are per snap; PA % (play action) and Screen % per dropback; "
            f"Blitz % is dropbacks with a blitzer, Rushers the pass rushers per dropback, 8+ Box % "
            f"designed runs against {HEAVY_BOX}+ in the box"
            + (": the defense's own calls, the rest what it faced" if side == "defteam"
               else ": the defenses' calls")
            + ". PA EPA/play is per play-action dropback, Blitz EPA/play per dropback against a "
            "blitz" + (" (when this defense blitzed)" if side == "defteam" else "")
            + ". Catchable % is throws FTN charted catchable, of those aimed (no throwaways); "
            "Drop % is drops per catchable ball; INT-worthy % throws that should have been "
            "picked, per throw.")


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Season")
    league = leagues.LEAGUES[st.radio("League", list(leagues.LEAGUES), horizontal=True,
                                      key="_ss_league")]
    season = int(st.number_input("Season", min_value=league.first_season,
                                 max_value=LATEST_SEASON, value=LATEST_SEASON, key="_ss_season"))
    # More seasons: the Teams and Players tables list their rows too, with a
    # Season column. Earlier ones only: they're finished, no spoilers. College
    # takes two: a season the store doesn't keep (situation filters, venue)
    # is computed from its play-by-play, ~250 MB a season in memory.
    more_seasons = []
    if season > league.first_season:
        _nfl = isinstance(league, leagues.NFLLeague)
        more_seasons = sorted(st.multiselect(
            "Add seasons", list(range(season - 1, league.first_season - 1, -1)),
            max_selections=3 if _nfl else 2, placeholder="Earlier seasons",
            key=f"_ss_more_{league.name}_{season}",
            help="The Teams and Players tables add these seasons' rows, with a Season column, "
                 "each over the same selection (games, week numbers, situation, venue, Raw / "
                 "adjusted) and colored within its own season. The Team tab stays on the "
                 "season above" + ("." if _nfl else
                                   f", and the {league.season_group_label} filter uses its "
                                   "conferences for every season.")), reverse=True)

st.title(f"📊 {league.name} Season Stats · {season}"
         + "".join(f", {y}" for y in more_seasons))
_title_note = st.empty()  # filled once the spoiler line is known (sidebar, below)

stamp = league.stamp()
# College rosters' class years (Fr … Sr) for the player tables; empty for the NFL.
class_years = league.class_years(season, stamp)
# Next year's NFL draft boards (college): the player tables' Draft / Mock.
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
if spoiler_week is None:
    _title_note.caption("The replay's team and player stats over a season. This page shows "
                        "results: set **Hide results from** in the sidebar to leave out the "
                        "weeks you haven't watched.")
else:
    _line = spoilers.label(league, season, stamp, spoiler_week)
    _title_note.caption(f"The replay's team and player stats over a season, before {_line}: "
                        f"nothing from {_line} on is counted or shown (**Hide results from**).")
    reg_weeks = [w for w in reg_weeks if w < spoiler_week]
    has_post = has_post and not (spoilers.pbp_weeks(league, pbp_all[pbp_all["postseason"]])
                                 >= spoiler_week).any()
    if not reg_weeks and not has_post:
        st.info(f"No games before {_line}.")
        st.stop()

with st.sidebar:
    parts = [p for p, (reg, post) in leagues.SEASON_PARTS.items()
             if (not reg or reg_weeks) and (not post or has_post)]
    part = st.radio("Games", parts, index=parts.index("Regular season") if "Regular season" in parts
                    else 0, horizontal=True, key="_ss_part")
    weeks = (reg_weeks[0], reg_weeks[-1]) if reg_weeks else (0, 0)
    if leagues.SEASON_PARTS[part][0] and len(reg_weeks) > 1:
        weeks = st.select_slider("Regular-season weeks", options=reg_weeks, value=weeks,
                                 # A newly published week resets it to the full range.
                                 key=f"_ss_weeks_{league.name}_{season}_{reg_weeks[-1]}")
    groups = sorted(g for g in ranked_teams.unique() if g)
    picked = st.multiselect(league.season_group_label, groups, placeholder="All",
                            key=f"_ss_groups_{league.name}")
    adjust = st.radio("Stats", list(leagues.SEASON_ADJUST), horizontal=True, key="_ss_adjust",
                      help="Opponent-adjusted: each offense's numbers less the average strength "
                           "of the defenses it faced, and each defense's less that of the "
                           "offenses it faced, iterated until they settle (like SRS). Counts of "
                           "plays, time of possession, penalties, aDOT and defenders' stats "
                           "stay as played.")
    st.subheader("Situation")
    venue = st.radio("Venue", list(VENUES), horizontal=True, key="_ss_venue",
                     help="Each team's own home or away games, for its offense and its defense.")
    quarters = st.multiselect("Quarters", list(QUARTERS), placeholder="All", key="_ss_quarters",
                              format_func=QUARTERS.get)
    garbage = None
    if st.checkbox("Exclude garbage time", key="_ss_garbage",
                   help="Drops plays where the offense's win probability before the snap is "
                        "below the cutoff or above 100% minus it."):
        garbage = st.slider("Win probability cutoff (%)", 1, 25, 10, key="_ss_garbage_wp") / 100
    clutch = None
    if st.checkbox("Clutch time only", key="_ss_clutch",
                   help="The last minutes of the 4th quarter and all of overtime, with the "
                        "score within the margin before the snap."):
        clutch = (st.slider("Minutes left in the 4th quarter", 1, 15, 15, key="_ss_clutch_min"),
                  st.slider("Score within (points)", 0, 16, 8, key="_ss_clutch_pts"))
    weather = []
    if league.has_weather:
        weather = st.multiselect(
            "Weather", list(WEATHER), format_func=WEATHER.get, placeholder="Any", key="_ss_weather",
            help="Only games played in any of the picked conditions: snow or rain in the "
                 "gamebook's weather line, kickoff temperature, wind, or a dome / closed roof "
                 "(outdoor conditions never count under a roof). Whole games, for both teams.")
    play_filter = PlayFilter(tuple(sorted(quarters)), garbage, clutch,
                             tuple(k for k in WEATHER if k in weather))
    min_team_plays = int(st.number_input(
        "Min plays per team", min_value=0, value=SEASON_MIN_PLAYS, step=5, key="_ss_min_team_plays",
        help="Teams with fewer plays (offense) or plays faced (defense) in the selection aren't "
             "shown or ranked: their rates would be mostly chance."))
    st.caption(f"Data as of {stamp}")

# Abbreviations (TTU, USM, JAX, …) are hard to place: the team tabs show
# names, college schools ("Texas Tech") and NFL nicknames ("Jaguars").
_school_names = league.team_names(season, stamp)


def _nm(team: str) -> str:
    """The team's name (`league.team_names()`), else its abbreviation."""
    return _school_names.get(team, team)


def _named_opp(opp: str) -> str:
    """A Schedule Opp ("vs ALA", "@ ALA") with the team's name."""
    where, _, abbr = opp.partition(" ")
    return f"{where} {_nm(abbr)}" if abbr else opp


def _boxscore_url(game_id: str | None) -> str | None:
    """A Schedule game's link: the replay page (the site's root, relative to
    this page) in Full game, since its score is already in the table, with
    the spoiler line; None for a game still to play or past the line."""
    if not game_id:
        return None
    params = {"league": league.name, "season": season, "game": game_id, "q": "Full game",
              "area": "Game"}
    if spoiler_week is not None:
        params["upto"] = spoiler_week
    return "./?" + urlencode(params)


shown_teams = sorted(ranked_teams.index[ranked_teams.isin(picked)] if picked else ranked_teams.index,
                     key=lambda t: _nm(t).lower())

with st.spinner("Computing season stats…"):
    tables = leagues.season_tables(league, season, stamp, weeks, part, adjust, play_filter, venue)
if tables["offense"].empty:
    st.info("No games in that weather in this selection." if play_filter.weather
            else "No plays in this selection.")
    st.stop()

# Teams with too few plays in the selection are left out of the tables and the ranks.
team_tables = {"offense": season_qualified(tables["offense"], min_team_plays),
               "defense": season_qualified(tables["defense"], min_team_plays)}
if team_tables["offense"].empty:
    st.info(f"No team has {min_team_plays}+ plays in this selection.")
    st.stop()
sit_dists = situational_distributions_from(
    tables["situational_team"][tables["situational_team"].index.isin(team_tables["offense"].index)])
games_max = int(tables["offense"]["Games"].max())
sel_note = (f"weeks {weeks[0]}–{weeks[1]}" if leagues.SEASON_PARTS[part][0] else "")
sel_note = {"Regular season": sel_note, "Postseason": "postseason",
            "Both": f"{sel_note} + postseason"}[part]
filter_notes = [
    " + ".join(QUARTERS[q] for q in sorted(quarters)) if quarters else "",
    f"no garbage time (WP {garbage:.0%}–{1 - garbage:.0%})" if garbage is not None else "",
    f"clutch (last {clutch[0]} min of Q4 + OT, within {clutch[1]})" if clutch else "",
    f"{venue.lower()} games" if VENUES[venue] else "",
    " or ".join(WEATHER[k].split(" ", 1)[1].lower() for k in play_filter.weather) + " games"
    if play_filter.weather else "",
]
sel_note = " · ".join(n for n in [sel_note, *filter_notes] if n)
adjusted = leagues.SEASON_ADJUST[adjust]
if adjusted:
    sel_note += " · opponent-adjusted"
# Player minimums scale with the share of plays the filters keep.
play_share = tables["play_share"]



def _default_min(kind: str) -> int:
    """The default player minimum: the per-game one × games, scaled by the
    share of plays the filters keep."""
    return max(1, round(PLAYER_MIN_PLAYS[kind] * games_max * play_share))


# ---------- Comparison with earlier seasons (NFL) ----------
# The Team and Players tabs set the season against earlier ones, each taken
# over the same selection: games, weeks, situation, venue and Raw / adjusted.
CAN_COMPARE = isinstance(league, leagues.NFLLeague)
COMPARE_MAX = 3  # earlier seasons at once: each is a season's play-by-play to load
COMPARE_STATS_MAX = 4
COMPARE_DEFAULTS = {"passing": ["EPA/play", "Yds"], "rushing": ["EPA/play", "Yds"],
                    "receiving": ["EPA/play", "Yds"], "defenders": ["Tackles", "Sacks"],
                    "kicking": ["FG%", "FG EPA"], "punting": ["Net", "Punt EPA"]}


def _compare_controls(where: str) -> tuple[list[int], str]:
    """The earlier seasons to compare with (a dropdown, newest first) and
    how a change is written (a radio: % or Normal), as `COMPARE_MODES`."""
    earlier = list(range(season - 1, league.first_season - 1, -1))
    c1, c2 = st.columns([3, 2])
    years = c1.multiselect("Compare with seasons", earlier, max_selections=COMPARE_MAX,
                           placeholder="Pick earlier seasons", key=f"_ss_cmp_{where}_{season}")
    mode = c2.radio("Variation", list(COMPARE_MODES), horizontal=True, key=f"_ss_cmp_mode_{where}",
                    help="%: the change relative to the earlier season's value. Normal: the "
                         "difference, in the stat's own units (rates in percentage points).")
    return sorted(years, reverse=True), COMPARE_MODES[mode]


def _earlier_tables(years: list[int]) -> dict[int, dict]:
    """`leagues.season_tables` for each earlier season, over the selection."""
    out = {}
    for y in years:
        try:
            with st.spinner(f"Loading the {y} season…"):
                out[y] = leagues.season_tables(league, y, stamp, weeks, part, adjust,
                                               play_filter, venue)
        except leagues.GameLoadError as e:
            st.warning(f"{y}: {e}")
    return out


def _compare_note(mode: str) -> str:
    """What the comparison tables show, for their captions."""
    return ("Each earlier season is taken over the same selection (" + (sel_note or "all games")
            + "; the same week numbers). "
            + ("Δ% is the change relative to the earlier value (one near 0, like an EPA/play, "
               "makes it large: Normal reads better there). " if mode == "pct" else
               "Δ is the difference, in the stat's units (rates in percentage points). ")
            + f"Green is a change for the better, red for the worse, strongest at ±{COMPARE_FULL_PCT:.0f}%"
            " relative (EPA, CPOE and RYOE, which sit near 0, by the difference: ±"
            f"{COMPARE_ABS_FULL['EPA/play']} EPA/play, ±{COMPARE_ABS_FULL['CPOE']:.0f} CPOE, "
            f"±{COMPARE_ABS_FULL['RYOE/att']} RYOE/att); volumes and style stay plain. "
            "A dash: no row that season.")


def _teams_compare(table, side: str, side_label: str, options: list[str], sort_by: str,
                   view: str) -> None:
    """The Teams tab's teams (`table`, as shown) against their own earlier
    seasons: the picked stats of the view, each season's value and the change."""
    st.markdown("**Compare with earlier seasons**")
    years, mode = _compare_controls("teams")
    defaults = list(dict.fromkeys(c for c in [sort_by, "EPA/play"] if c in options))
    stats = st.multiselect("Stats to compare", options, default=defaults,
                           max_selections=COMPARE_STATS_MAX, key=f"_ss_cmp_stats_teams_{view}")
    if not years or not stats:
        st.caption(f"Pick up to {COMPARE_MAX} earlier seasons and up to {COMPARE_STATS_MAX} of "
                   "this view's stats to set every team above against its own earlier seasons.")
        return
    which = "offense" if side == "posteam" else "defense"
    prev = _earlier_tables(years)
    earlier = {y: season_qualified(t[which], min_team_plays) for y, t in prev.items()}
    cmp = teams_season_compare(table, earlier, stats, season, mode)
    stat_table(style_teams_compare(cmp.rename(index=_nm), stats, mode, season_lower_is_better(side)))
    st.caption(f"{side_label}, in the table's order. " + _compare_note(mode)
               + " Counts are per game. Moved franchises are matched (OAK → LV, SD → LAC, "
                 "STL → LA)." + (" For a defense, less allowed is better." if side == "defteam" else ""))


# ---------- More seasons in the tables ----------
_MOVED_TO = {old: new for new, old in FRANCHISE_MOVES.items()}  # OAK → LV, …
more_tables = _earlier_tables(more_seasons) if more_seasons else {}
multi = bool(more_tables)


def _current_team(team: str) -> str:
    """A team's abbreviation now (a moved franchise's old one mapped)."""
    return _MOVED_TO.get(team, team)


# The teams chart's starting picks (Color and Size can be "None").
TEAM_SCATTER_DEFAULTS = {"x": "Pass EPA/play", "y": "Rush EPA/play", "color": "EPA/play",
                         "size": "None"}


def _teams_scatter(teams: pd.DataFrame, side: str, side_label: str, lower: set) -> None:
    """The Teams tab's teams as a scatter (`team_scatter_figure`), the
    players charts' way: the viewer picks the X and Y axes, the color and
    the size among the season table's columns, to see where each team sits."""
    metrics = [c for c in teams.columns if c != "Games"
               and pd.api.types.is_numeric_dtype(teams[c]) and teams[c].notna().any()]
    if len(teams) < 3 or len(metrics) < 2:
        return
    with st.expander(f"**Teams chart** · {side_label}", expanded=True, key="_ss_exp_teams_chart"):
        picks = {}
        for col, (part, label) in zip(st.columns(4), [("x", "X axis"), ("y", "Y axis"),
                                                      ("color", "Color"), ("size", "Size")]):
            options = metrics if part in ("x", "y") else ["None", *metrics]
            default = TEAM_SCATTER_DEFAULTS[part]
            default = default if default in options else options[0]
            if part == "y" and default == picks.get("x"):
                default = next(m for m in metrics if m != picks["x"])
            picks[part] = col.selectbox(label, options, index=options.index(default),
                                        key=f"_ss_tscatter_{part}")
        color = None if picks["color"] == "None" else picks["color"]
        size = None if picks["size"] == "None" else picks["size"]
        chosen = list(dict.fromkeys(c for c in [picks["x"], picks["y"], color, size] if c))
        shown = teams.dropna(subset=chosen)
        if len(shown) < 3:
            st.caption("Too few teams have all of these metrics in this selection.")
            return
        adj = ({c: f"{c} (adj.)" for c in chosen if c not in SEASON_ADJUST_SKIP}
               if adjusted else {})
        st.plotly_chart(team_scatter_figure(shown, picks["x"], picks["y"], color, size, lower, adj,
                                            {t: _nm(t) for t in shown.index}),
                        width="stretch",
                        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
        neutral = color in SEASON_ADJUST_SKIP - {"TOP", "Penalties", "Penalty Yds"}
        st.caption(
            f"{len(shown)} teams · {side_label.lower()}"
            + (", what each defense allowed" if side == "defteam" else "") + ". "
            + ("" if not color else
               f"Color: {color}, which isn't good or bad, dark (low) to yellow (high). " if neutral else
               f"Color: {color}, green good, red bad, white at the median team. ")
            + (f"Size: {size}, smallest to largest. " if size else "")
            + "The dotted lines are the medians, so each quarter of the chart is a type of team; "
            "tap or hover a point for its numbers. Counts and yards are per game."
            + (" Adjusted for the opponents faced except play counts, penalties and the "
               "charting's choices." if adjusted else ""))


def _teams_multi(which: str, side: str, cols: list[str], sort_by: str):
    """The Teams tab's table over the season and `more_tables`: a row per
    team and season (Team, Season, then `cols`), best first by `sort_by`'s
    value, with each row's ranks within its own season."""
    lower = season_lower_is_better(side)
    frames, rank_frames = [], []
    for y, full_y in [(season, team_tables[which]),
                      *((y, season_qualified(t[which], min_team_plays))
                        for y, t in more_tables.items())]:
        keep = [t for t in full_y.index if _current_team(t) in shown_teams]
        part_y = full_y.loc[keep, [c for c in cols if c in full_y.columns]].reindex(columns=cols)
        ranks_y = season_ranks(full_y, lower).loc[keep]
        lead = pd.DataFrame({"Team": [_nm(_current_team(t)) for t in keep], "Season": y},
                            index=keep)
        frames.append(pd.concat([lead, part_y], axis=1))
        rank_frames.append(ranks_y)
    table = pd.concat(frames, ignore_index=True)
    ranks = pd.concat(rank_frames, ignore_index=True)
    if sort_by in table.columns:
        order = table[sort_by].sort_values(ascending=sort_by in lower, kind="stable",
                                           na_position="last").index
        table, ranks = table.loc[order].reset_index(drop=True), ranks.loc[order].reset_index(drop=True)
    return table, ranks


def _stacked(kind: str, base: pd.DataFrame, ngs_for=None) -> pd.DataFrame:
    """A leaderboard's rows over the season (`base`) and `more_tables`, with
    a Season column after Team; earlier seasons' teams filtered as the
    season's are (moved franchises under their old abbreviation)."""
    frames = []
    for y, df in [(season, base), *((y, t.get(kind, pd.DataFrame())) for y, t in more_tables.items())]:
        if df.empty:
            continue
        if ngs_for is not None and y != season:
            df = ngs_for(y, df)
        df = df[df["Team"].map(_current_team).isin(shown_teams)].copy()
        df.insert(df.columns.get_loc("Team") + 1, "Season", y)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else base


def _with_badges(df: pd.DataFrame) -> pd.DataFrame:
    """College class years and draft badges on a leaderboard, each row's from
    its own season's roster and draft board when several seasons are shown."""
    if not multi or "Season" not in df.columns:
        return with_draft(with_class_year(df, class_years), draft_board)
    parts = []
    for y, rows in df.groupby("Season", sort=False):
        years = class_years if y == season else league.class_years(int(y), stamp)
        board = draft_board if y == season else league.draft_board(int(y), stamp)
        parts.append(with_draft(with_class_year(rows, years), board))
    out = pd.concat(parts).loc[df.index]
    if CLASS_COL in out.columns:  # after Player, as with_class_year puts it
        cols = [c for c in out.columns if c != CLASS_COL]
        cols.insert(cols.index("Player") + 1, CLASS_COL)
        out = out[cols].fillna({CLASS_COL: ""})
    return out


tab_teams, tab_team, tab_players = st.tabs(["Teams", "Team", "Players"])

# ---------- Teams ----------
with tab_teams:
    c1, c2, c3 = st.columns([2, 3, 2])
    side_label = c1.segmented_control("Side", list(SIDES), default="Offense",
                                      key="_ss_side") or "Offense"
    view = c2.segmented_control("Stats", list(TEAM_VIEWS), default="Efficiency",
                                key="_ss_view") or "Efficiency"
    side = SIDES[side_label]
    full = team_tables["offense" if side == "posteam" else "defense"]
    # The play text's formation (Under C %, No-huddle %) and FTN's charting (NFL 2022 on).
    charting = any(c in full.columns for c in CHART_ROWS)
    ftn = "Motion %" in full.columns
    if view == "Charting" and not charting:
        st.info("No charting for this season: FTN's covers the NFL from "
                f"{leagues.CHART_FIRST_SEASON} on, and this season's play text doesn't mark the "
                "formation.")
    else:
        lower = season_lower_is_better(side)
        ranks = season_ranks(full, lower)
        cols = [c for c in (TEAM_VIEWS[view] or full.columns) if c in full.columns]
        sortable = [c for c in cols if c != "Games"]
        # EPA/play where the view has it (Pts/Drive in the Drives view), else its
        # first stat with a best and worst, never a count.
        rated = [c for c in sortable if c not in SEASON_VOLUME] or sortable
        default_sort = next((c for c in ("EPA/play", "Pts/Drive", "M8 Margin") if c in sortable),
                            rated[0])
        sort_by = c3.selectbox("Sort by", sortable, index=sortable.index(default_sort),
                               key=f"_ss_sort_{view}")
        # Best first: by rank, so "lower is better" stats sort the right way.
        order = ranks.loc[full.index, sort_by].sort_values(ascending=False, kind="stable").index
        table = full.loc[[t for t in order if t in shown_teams], cols]
        if multi:
            shown_multi, ranks_multi = _teams_multi(
                "offense" if side == "posteam" else "defense", side, cols, sort_by)
            stat_table(style_season_table(shown_multi, ranks_multi), hide_index=True, pin="Team")
        else:
            stat_table(style_season_table(table.rename(index=_nm), ranks.rename(index=_nm)))
        n_charted, n_games = tables["charted"]
        st.caption(
            f"{side_label} · {sel_note} · counts and yards are per game. Colors rank each team "
            f"among the {len(full)} {'FBS ' if league.season_group_label == 'Conference' else ''}teams "
            f"with {min_team_plays}+ plays "
            "(green = best, red = worst"
            + ("; for a defense, less allowed is better and more turnovers and sacks forced is"
               if side == "defteam" else "") + "). Plays, dropbacks, runs and snaps aren't "
            "colored: volume isn't good or bad"
            + ("; nor are the charting's choices ("
               + ("motion, under center, no-huddle, RPO, play action, screens, blitzes, rushers, "
                  "8+ box" if ftn else "under center, no-huddle") + ")"
               if charting and view in ("Charting", "All") else "") + ". Sorted best first."
            + (" Adjusted for the " + ("offenses" if side == "defteam" else "defenses")
               + " faced; play counts, penalties and the charting's choices are as played."
               if adjusted else "")
            + (" Every picked season is listed, a row per team and season, sorted by the value; "
               "colors rank each row among its own season's teams. Moved franchises are under "
               "today's name." if multi else ""))
        if charting and view in ("Charting", "All"):
            st.caption(_charting_note(side, ftn, n_charted, n_games))
        if not multi:
            _teams_scatter(full.loc[table.index], side, side_label, lower)
        if CAN_COMPARE and not multi:
            _teams_compare(table, side, side_label, sortable, sort_by, view)

# ---------- Team ----------
with tab_team:
    team = st.selectbox("Team", shown_teams, format_func=_nm, key=f"_ss_team_{league.name}")
    team_name = _nm(team)
    # Whole games, for the final score and the snap counts; with no situation
    # filter they're also the situation's plays (one copy of the season, not two).
    all_plays = leagues.season_plays(league, season, stamp, weeks, part)
    sit_plays = (all_plays if play_filter == NO_FILTER else
                 leagues.season_plays(league, season, stamp, weeks, part, play_filter))
    pbp = venue_plays(sit_plays, VENUES[venue])
    # The tab runs about fifteen phone screens: one sticky row of links to its sections.
    team_charting = any(c in team_tables["offense"].columns for c in CHART_ROWS)
    section_nav([("Season", "ss-season")]
                + ([("Compare", "ss-compare")] if CAN_COMPARE else [])
                + [("Schedule", "ss-schedule"),
                 ("Situations", "ss-situations"), ("Run/pass mix", "ss-mix"),
                 ("Tendencies", "ss-tendencies")]
                + ([("Charting", "ss-charting")] if team_charting else [])
                + [("Leaders", "ss-leaders")]
                + ([("4th downs", "ss-fourth")] if league.fourth_notes() else [])
                + [("Snaps", "ss-snaps")]
                + ([("Injuries", "ss-injuries")] if league.availability(season).source else []))
    st.subheader(f"{team_name} · {ranked_teams.get(team, '')}".rstrip(" ·"), anchor="ss-season")
    col_o, col_d = st.columns(2)
    for col, side_label in [(col_o, "Offense"), (col_d, "Defense (allowed)")]:
        side = SIDES[side_label]
        full = team_tables["offense" if side == "posteam" else "defense"]
        lower = season_lower_is_better(side)
        with col:
            st.markdown(f"**{side_label}**")
            if team not in full.index:
                st.caption(f"Fewer than {min_team_plays} plays in this selection: not ranked.")
                continue
            # The charting has its own summary below (Charting).
            card = full.loc[team].drop(CHART_ROWS, errors="ignore")
            stat_table(style_team_season(card, season_ranks(full, lower).loc[team],
                                         season_rank_label(full, team, lower)))
    st.caption(f"{sel_note} · per game where it's a count · rank among the teams with {min_team_plays}+ plays"
               + (" · the charting is under Charting, below." if team_charting else "."))

    if CAN_COMPARE:
        st.markdown("<span id='ss-compare'></span>**Compare with earlier seasons**",
                    unsafe_allow_html=True)
        cmp_years, cmp_mode = _compare_controls("team")
        if not cmp_years:
            st.caption(f"Pick up to {COMPARE_MAX} earlier seasons to set {team_name}'s numbers against.")
        else:
            prev_tables = _earlier_tables(cmp_years)
            col_o, col_d = st.columns(2)
            for col, side_label in [(col_o, "Offense"), (col_d, "Defense (allowed)")]:
                side = SIDES[side_label]
                which = "offense" if side == "posteam" else "defense"
                full = team_tables[which]
                with col:
                    st.markdown(f"**{side_label}**")
                    if team not in full.index:
                        st.caption(f"Fewer than {min_team_plays} plays in this selection.")
                        continue
                    earlier = {}
                    for y, t in prev_tables.items():
                        prev = season_qualified(t[which], min_team_plays)
                        name = compare_team(team, prev)
                        earlier[y] = prev.loc[name] if name else None
                    cmp = team_season_compare(full.loc[team].drop(CHART_ROWS, errors="ignore"),
                                              earlier, season, cmp_mode)
                    stat_table(style_team_compare(cmp, season_lower_is_better(side), cmp_mode))
            st.caption(_compare_note(cmp_mode) + " Moved franchises are matched (OAK → LV, "
                       "SD → LAC, STL → LA); a season where the team had fewer than "
                       f"{min_team_plays} plays shows a dash. For a defense, less allowed is better.")

    # Whole games, for the final score (and the snap counts below); the EPA
    # follows the situation filters, over both offenses (not `pbp`, which
    # keeps only the offense at the venue).
    sel_games = all_plays
    if VENUES[venue]:
        sel_games = sel_games[sel_games[VENUES[venue]] == team]
    if play_filter.weather:  # a game's weather, so whole games
        sel_games = sel_games[sel_games["game_id"].isin(weather_games(sel_games, play_filter.weather))]
    st.markdown("<span id='ss-schedule'></span>**Schedule**", unsafe_allow_html=True)
    try:
        upcoming = league.upcoming(season, stamp)
    except leagues.GameLoadError:
        upcoming = None
    if play_filter.weather:
        upcoming = None  # no weather before kickoff
    if spoiler_week is not None and not play_filter.weather:
        # Games past the spoiler line are listed like games still to play: no score.
        _g = league.games(season, stamp)
        _g = _g[(spoilers.game_weeks(league, _g) >= spoiler_week)
                & ~_g["game_id"].isin(upcoming["game_id"] if upcoming is not None else [])]
        upcoming = pd.concat([_g, upcoming]) if upcoming is not None else _g
    if upcoming is not None and VENUES[venue] and not upcoming.empty:
        upcoming = upcoming[upcoming[VENUES[venue]] == team]
    schedule = team_schedule(sel_games, sit_plays, team, upcoming)
    if schedule.empty:
        st.caption("No games in this selection.")
    else:
        if _school_names:
            schedule = schedule.assign(Opp=schedule["Opp"].map(_named_opp))
        stat_table(style_team_schedule(schedule), hide_index=True, pin="Opp",
                   links={"Result": schedule["_game_id"].map(_boxscore_url).tolist()})
        st.caption("Each game's final score, linked to its boxscore and full stats on the "
                   "replay page (games still to play"
                   + (" or past the spoiler line" if spoiler_week is not None else "")
                   + ": the kickoff date), the offense's EPA/play and what the defense allowed "
                   "(scrimmage plays, as played: not opponent-adjusted), and Net = offense − "
                   "defense. Colors rank each game against every team-game in the selection: "
                   "green = top, red = bottom.")
    st.markdown("<span id='ss-situations'></span>**Situational success rates**",
                unsafe_allow_html=True)
    sr, counts = situational_table(pbp, [team, None], subtotals=True)
    if team in tables["situational_team"].index:  # raw, or adjusted for the defenses faced
        own = tables["situational_team"].loc[team]
        for (label, metric), v in own.items():
            if label in sr.index and f"{team} {metric}" in sr.columns:
                sr.at[label, f"{team} {metric}"] = v
    if _school_names:  # "ALA Pass SR%" → "Alabama Pass SR%", and the counts' keys with it
        sr = sr.rename(columns=lambda c: f"{team_name}{c[len(team):]}" if c.startswith(f"{team} ") else c)
        counts = {(sit, team_name if who == team else who): n for (sit, who), n in counts.items()}
    stat_table(style_sr_table(sr, sit_dists, counts))
    st.caption("Success rate and EPA/play by down and distance (pass plays include sacks; "
               "no spikes or kneels), plays in brackets. Colors rank the season against every "
               "team's season: green = top, red = bottom."
               + (f" {team_name}'s numbers are adjusted for the defenses faced; the league's are as "
                  "played." if adjusted else ""))

    # Run/pass mix: the replay's section over the selection's whole games (the
    # score before each snap and the clock phases need them), so the situation
    # filters and opponent adjustment don't apply; the venue does.
    st.markdown("<span id='ss-mix'></span>**Run/pass mix**", unsafe_allow_html=True)
    mix_season, mix_games = season_play_mix(
        all_plays, team, leagues.situational_baselines(league, season),
        leagues.pass_rate_table(league.key), VENUES[venue])
    if mix_season.empty:
        st.caption("No passes or runs in this selection.")
    else:
        mix_all = leagues.season_play_mix(league, season, stamp, weeks, part)
        tot = mix_season.loc["All downs"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pass %", f"{tot['Pass %']:.0%}", help=f"of {int(tot['Calls'])} calls")
        c2.metric("Best %", f"{tot['Best %']:.0%}",
                  help=f"usual for the scores and clocks it played in: {tot['Usual %']:.0%}")
        c3.metric("EPA lost / 100 calls", f"{100 * tot['EPA lost'] / tot['Calls']:.2f}",
                  help=f"{tot['EPA lost']:.1f} EPA over the selection")
        c4.metric("Call", tot["Call"])
        if team in mix_all.index and not VENUES[venue]:
            st.caption(f"{_ordinal(list(mix_all.index).index(team) + 1)} of {len(mix_all)} in EPA "
                       "lost per 100 calls (1st = fewest).")
        stat_table(style_play_mix(mix_season))
        with st.expander(f"Run/pass mix by game ({len(mix_games)})", expanded=False,
                         key="_ss_exp_mix_games"):
            stat_table(style_play_mix(mix_games.assign(Opp=mix_games["Opp"].map(
                lambda o: o.split(" ")[0] + " " + _nm(o.split(" ", 1)[1])))), hide_index=True)
            st.caption("Each game as the replay's Game area shows it at the final whistle: the "
                       "league's usual EPA weighed against that game's own.")
        with st.expander("Every team", expanded=False, key="_ss_exp_mix_league"):
            stat_table(style_play_mix(mix_all.rename(index=_nm)))
            st.caption("Every team's season, all venues, fewest EPA lost per 100 calls first.")
        st.caption(
            "Each down group × distance: Pass % called vs Usual % (how often offenses pass at "
            "that down, distance, score and clock) and Best %, the mix that gets the most out of "
            "how passes and runs worked (the league's usual EPA weighed against the season's "
            "own) while staying unpredictable: each call's usual rate moved by the EPA gap "
            f"(0.10 EPA/play → {0.10 / (2 * MIX_PREDICTABILITY):.0%}) as far as the game was "
            f"open (Open %: full with the offense's win probability within "
            f"{MIX_OPEN_WP:.0%}–{1 - MIX_OPEN_WP:.0%}, none past "
            f"{MIX_DECIDED_WP:.0%}/{1 - MIX_DECIDED_WP:.0%}, less in a half's last minutes), "
            f"within {MIX_BOUNDS[0]:.0%}–{MIX_BOUNDS[1]:.0%}. EPA lost is what the gap cost beyond "
            f"chance; Call is Balanced within {MIX_EVEN_Z} standard errors. Whole games of the "
            "selection's weeks and venue, as played: the situation filters and opponent "
            "adjustment don't apply. Over a season even a small lean is more than chance, so "
            "EPA lost per 100 calls says more than the Call.")

    st.markdown("<span id='ss-tendencies'></span>**Tendencies**", unsafe_allow_html=True)
    tend_downs = st.segmented_control("Downs", list(TENDENCY_DOWNS), default="All downs",
                                      key="_ss_tend_downs", label_visibility="collapsed") or "All downs"
    tend_base = leagues.season_tendencies(league, season, stamp, weeks, part,
                                         play_filter).get(tend_downs, {})
    air = has_air_yards(pbp)
    runs = run_tendencies(pbp, team, league.run_gaps, TENDENCY_DOWNS[tend_downs])
    passes = pass_tendencies(pbp, team, TENDENCY_DOWNS[tend_downs], air)
    col_r, col_p = st.columns(2)
    with col_r:
        st.caption(f"Runs · {runs['Plays'].sum()} with a direction")
        if runs["Plays"].sum():
            st.plotly_chart(run_tendency_figure(runs, tend_base.get("runs")), width="stretch",
                            config={"displayModeBar": False})
    with col_p:
        st.caption(f"Passes · {passes['Plays'].sum()} with a direction")
        if passes["Plays"].sum():
            st.plotly_chart(pass_tendency_figure(passes, tend_base.get("air" if air else "text")),
                            width="stretch", config={"displayModeBar": False})
    st.caption("From the offense's side, as on the replay; the grey dash and hover compare "
               "with the whole league over the same games. Colors are EPA/play.")

    # Charting: the season's summary, then game by game.
    chart_summary = team_chart_summary(team_tables["offense"], team_tables["defense"], team)
    if team_charting:
        st.markdown("<span id='ss-charting'></span>**Charting**", unsafe_allow_html=True)
        if chart_summary.empty:
            st.caption(f"Fewer than {min_team_plays} plays in this selection: not ranked.")
        else:
            stat_table(style_team_chart(chart_summary, team_name))
            n_charted, n_games = tables["charted"]
            st.caption(
                f"{sel_note} · the season: {team_name}'s offense and its defense. The results are "
                "ranked among the teams and colored (green = best"
                + ("; adjusted for the opponents faced" if adjusted else "") + "); the calls are "
                "ranked by how high or low they run (\"4th highest\"), not best to worst, and "
                "aren't colored. League is the teams' average. "
                + _charting_note("defteam", "Motion %" in chart_summary.index, n_charted, n_games))
    chart_games = leagues.season_chart_games(league, season, stamp, weeks, part, play_filter)
    if chart_games["posteam"].shape[1]:  # the play text's formation and/or FTN's charting
        with st.expander("Charting by game", expanded=False, key="_ss_exp_chart_games"):
            cg_label = st.segmented_control("Side", list(SIDES), default="Offense",
                                            key="_ss_chart_side",
                                            label_visibility="collapsed") or "Offense"
            cg_side = SIDES[cg_label]
            by_game, shades = team_chart_games(chart_games[cg_side], sel_games, team, cg_side)
            if by_game.empty:
                st.caption("No charted plays in this selection's games.")
            else:
                if _school_names:  # "8 @ SEA" → "8 @ Alabama"
                    _cols = {c: " ".join(c.split(" ")[:-1] + [_nm(c.split(" ")[-1])])
                             for c in by_game.columns if c != "Season"}
                    by_game, shades = by_game.rename(columns=_cols), shades.rename(columns=_cols)
                stat_table(style_chart_games(by_game, shades))
                n_charted, n_games = tables["charted"]
                ftn_games = "Motion %" in by_game.index
                st.caption(f"{cg_label}: each game as played, downs only, over the same plays as "
                           "the Schedule's EPA; **Season** adds them up (not opponent-adjusted). "
                           "Results are colored against every team-game in the selection (green = "
                           "best); the calls stay plain. Under C % and No-huddle % come from the "
                           "play text"
                           + (", the rest from FTN Data's charting via nflverse (CC-BY-SA 4.0), "
                              "over the plays it has charted"
                              + (f" ({n_charted} of the selection's {n_games} games so far)"
                                 if n_charted < n_games else "") if ftn_games else "")
                           + ". Definitions: the Teams tab's Charting view and Methodology.")

    st.markdown("<span id='ss-leaders'></span>**Player leaders**", unsafe_allow_html=True)
    player_min = {k: _default_min(k) for k in PLAYER_MIN_PLAYS}
    player_dists = season_player_distributions({k: tables[k] for k in PLAYER_MIN_PLAYS}, player_min)
    col_a, col_b = st.columns(2)
    for col, kinds in [(col_a, [("passing", 3), ("rushing", 5)]),
                       (col_b, [("receiving", 8), ("defenders", 10)])]:
        with col:
            for kind, n in kinds:
                df = tables[kind]
                df = df[df["Team"] == team].drop(columns="Team").head(n) if not df.empty else df
                df = with_draft(with_class_year(df, class_years, team), draft_board, team)
                st.caption("Defense" if kind == "defenders" else kind.capitalize())
                if df.empty:
                    st.caption("No data")
                elif kind == "defenders":
                    stat_table(style_defense_table(df), hide_index=True)
                else:
                    stat_table(style_player_table(df, kind, player_dists, player_min[kind]),
                               hide_index=True)
    if draft_board:
        st.caption(f"{draft_note(season)}.")
    use = tables.get("usage", pd.DataFrame())
    use = use[use["Team"] == team].drop(columns="Team") if not use.empty else use
    if not use.empty:
        with st.expander("Usage: who gets the ball", expanded=False, key="_ss_exp_usage"):
            stat_table(style_usage_table(with_draft(with_class_year(
                use.reset_index(drop=True), class_years, team), draft_board, team)),
                hide_index=True)
            st.caption(f"Target concentration (HHI): {share_hhi(use['Tgt %']):.2f} · "
                       f"opportunities {share_hhi(use['Opp %']):.2f} (the sum of the squared "
                       "shares: 1 = one player got them all, 0.20 = five evenly) · "
                       + " · ".join(f"{c}: {v}" for c, v in USAGE_GLOSSARY.items())
                       + " · as played. Every team's: the Players tab's Usage leaderboard.")

    # 4th downs: each call against the league's win probability after going,
    # kicking and punting (replay_core.fourth_down_wp; nflfastR's for the NFL,
    # cfb_models for college).
    notes4 = league.fourth_notes()
    if notes4:
        st.markdown("<span id='ss-fourth'></span>**4th-down decisions**", unsafe_allow_html=True)
        calls4 = leagues.season_fourth_downs(league, season, stamp, weeks, part)
        if VENUES[venue] and not calls4.empty:
            home_games = calls4["home"] == 1
            calls4 = calls4[(home_games if VENUES[venue] == "home_team" else ~home_games)
                            | (calls4["posteam"] != team)]
        # Places and Every team among the ranked teams (college: FBS, not its FCS opponents).
        summary4 = fourth_down_summary(calls4)
        summary4 = summary4[summary4.index.isin(ranked_teams.index)] if not summary4.empty else summary4
        if team not in summary4.index:
            st.caption("No 4th downs in this selection, or the win probability model isn't available.")
        else:
            r4 = summary4.loc[team]
            place = list(summary4.index).index(team) + 1
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Went for it", f"{r4['Go %']:.0%}", help=f"of {int(r4['4th downs'])} 4th downs")
            c2.metric("Model says go", f"{r4['Model go %']:.0%}")
            c3.metric("Agree with the model", f"{r4['Agree %']:.0%}")
            c4.metric("WP lost / call", f"{r4['WP lost/call']:.2f}",
                      help=f"{r4['WP lost']:.1f} win probability points over the selection")
            st.caption(f"{_ordinal(place)} of {len(summary4)} in WP lost per call (1st = fewest). "
                       f"{int(r4['Should go'])} times {team_name} kicked or punted where going for it "
                       f"was worth {FOURTH_TOSS_UP * 100:.0f}+ WP point more.")
            mine = calls4[calls4["posteam"] == team].sort_values("lost", ascending=False)
            cm = league.coach_model()
            if cm is not None and "coach" in mine.columns:
                for name, n in mine["coach"].value_counts().items():
                    lean = cm["coaches"].get(name)
                    if not lean:
                        st.caption(f"**{name}** ({n} 4th downs here): no coach profile.")
                        continue
                    zones = ", ".join(f"{COACH_ZONE_LABELS[z].lower()} {np.exp(lean['go'] + lean[f'go_{z}']):.1f}×"
                                      for z in COACH_ZONES)
                    yrs = lean["seasons"]
                    st.markdown(f"**{name}** goes for it at {np.exp(lean['go']):.1f}× the odds of the average "
                                f"coach in the same spots ({zones}): {lean['go_rate']:.0%} of his "
                                f"{lean['downs']} 4th downs {yrs[0]}–{yrs[-1]}, where the average coach "
                                f"would have gone {lean['league_go']:.0%}.")
            with st.expander(f"Calls against the model: {team_name} "
                             f"({int((mine['Verdict'].str.startswith('Should')).sum())})",
                             expanded=False, key="_ss_exp_fourth_team"):
                off = mine[mine["Verdict"].str.startswith("Should")]
                shown = fourth_down_table(off)
                if shown.empty:
                    st.caption("None: every call was the model's best or within a point of it.")
                else:
                    shown.insert(0, "Wk", [f"{int(w)}" + (" (post)" if p else "") if pd.notna(w) else ""
                                           for w, p in zip(off["week"], off["postseason"])])
                    stat_table(style_fourth_downs(shown), hide_index=True)
            with st.expander("Every team", expanded=False, key="_ss_exp_fourth_league"):
                stat_table(style_fourth_summary(summary4.rename(index=_nm)))
            if cm is not None:
                with st.expander("Coach profiles", expanded=False, key="_ss_exp_coaches"):
                    stat_table(style_coach_table(coach_table(cm)))
                    st.caption("Every head coach with 50+ 4th downs in regulation, NFL "
                               f"{cm['fit']['seasons'][0]}–{cm['fit']['seasons'][1]}, most aggressive first. "
                               "Expected go % is how often the average coach goes in the same spots (distance, "
                               "field position, score, clock and the WP going would gain, a league model); "
                               "Go odds × is the coach's own lean on it (2× = twice the odds of going), overall "
                               "and by part of the field, shrunk toward 1 by his number of 4th downs. Model go %, "
                               "Agree % and WP lost/call are the decision model's, over his 4th downs. With "
                               "the leans, the choice (go, kick, punt) is predicted better in seasons left out "
                               "of the fit (log loss 0.299 → 0.295, tools/build_coach_table.py).")
            st.caption("Each 4th down in regulation, graded by the offense's win probability after going "
                       f"for it, kicking or punting ({notes4['wp']}; conversion rates by distance from "
                       f"{notes4['downs']}): Model go % is how often going was the best option, WP lost the "
                       "win probability points the calls gave up, summed. Whole games: the selection's "
                       "weeks and venue apply, the situation filters don't. Details in Methodology.")

    # The college roster (CFBD's, through cfbfastR-data), collapsed.
    if league is leagues.COLLEGE:
        with st.expander(f"{team_name} roster", expanded=False, key="_ss_exp_roster"):
            roster = load_roster(season, (stamp,), _school_names)
            groups = roster_groups(roster, team)
            if not groups:
                st.caption(f"No {season} roster for {team_name} in cfbfastR-data yet.")
            else:
                pick = st.segmented_control("Position", ["All", *groups], default="All",
                                            key="_ss_roster_group",
                                            label_visibility="collapsed") or "All"
                shown = roster_table(roster, team, None if pick == "All" or pick not in groups else pick)
                stat_table(with_draft(shown, draft_board, team), hide_index=True, pin="Player")
                st.caption(f"{len(shown)} players · {season} season roster from CFBD via cfbfastR-data, "
                           "by position group and jersey number. Yr is the class year (Fr/So/Jr/Sr), "
                           "Ht in feet and inches, Wt in pounds."
                           + (f" {draft_note(season)}." if draft_board else ""))

    # Snap counts and the latest injury report. Snap counts are whole games,
    # so they follow the selection's games (weeks, games, venue) but not its
    # quarter, garbage-time or clutch filters.
    avail = league.availability(season)
    st.markdown("<span id='ss-snaps'></span>**Snap counts**", unsafe_allow_html=True)
    if not avail.source:
        st.caption(f"No snap counts or injury reports for {league.name} in this app's data.")
    else:
        mine = sel_games[(sel_games["home_team"] == team) | (sel_games["away_team"] == team)]
        game_ids = mine["game_id"].unique()
        snaps = team_snaps(avail.snaps, team, game_ids)
        counted = avail.snaps.loc[(avail.snaps["team"] == team) & avail.snaps["game_id"].isin(game_ids),
                                  "game_id"].nunique() if not avail.snaps.empty else 0
        if snaps.empty:
            st.caption("No snap counts for these games yet.")
        else:
            roles = st.pills("Roles", snap_roles(snaps), selection_mode="multi", key="_ss_snap_roles",
                             help="Show only these position groups, in the totals and by week. "
                                  "None picked: every player.")
            shown_snaps = by_roles(snaps, roles)
            for label, title in (("Off", "Offense"), ("Def", "Defense"), ("ST", "Special teams")):
                if not (shown_snaps[label] > 0).any():
                    continue
                st.markdown(f"*{title}*")
                stat_table(style_snap_table(shown_snaps, label), hide_index=True)
            if not (shown_snaps[["Off", "Def", "ST"]] > 0).any().any():
                st.caption("No snaps for these roles.")
            st.caption(f"Each player's snaps over the {counted} of {team_name}'s {len(game_ids)} selected "
                       "games PFR has counted so far, and his share of the team's offensive, "
                       "defensive and special-teams snaps in them. Whole games: the quarter, "
                       "garbage-time and clutch filters don't apply.")
            with st.expander("Snap % by week", expanded=False):
                _phases = {"Off": "Offense", "Def": "Defense", "ST": "Special teams"}
                wk_phase = st.radio("Phase", list(_phases), format_func=_phases.get, horizontal=True,
                                    key="_ss_snap_phase", label_visibility="collapsed")
                weekly = by_roles(weekly_snaps(avail.snaps, team, wk_phase, game_ids), roles)
                if weekly.empty:
                    st.caption("No snaps in this phase" + (" for these roles." if roles else "."))
                else:
                    stat_table(style_weekly_snaps(weekly), hide_index=True)
                st.caption("Each player's share of the team's snaps in each selected game PFR has "
                           "counted, by week (blank: no snap in this phase that week), and Total over "
                           "those games. Bye weeks and games not counted yet have no column.")

        st.markdown("<span id='ss-injuries'></span>**Injury report**", unsafe_allow_html=True)
        team_reports = (avail.injuries[avail.injuries["team"] == team] if not avail.injuries.empty
                        else avail.injuries)
        if spoiler_week is not None and not team_reports.empty:
            # The week's own report comes before its games; a later one tells of them.
            team_reports = team_reports[team_reports["week"] <= spoiler_week]
        if avail.injuries.empty:
            st.caption("The injury reports couldn't be loaded.")
        elif team_reports.empty:
            st.caption(f"No injury reports for {team_name} this season.")
        else:
            report_week = int(team_reports["week"].max())
            report = injury_report(avail.injuries, team, report_week, team_snaps(avail.snaps, team),
                                   avail.starters)
            units = availability_summary(report)
            if not units.empty:
                stat_table(style_availability_summary(units), hide_index=True)
            stat_table(style_injury_report(report), hide_index=True)
            st.caption(f"Week {report_week}, {team_name}'s latest report"
                       + (" before the spoiler line." if spoiler_week is not None else
                          f" (as of {avail.as_of or 'the latest build'})."))
            # The column notes run about eight lines on a phone: collapsed, as on Matchup.
            with st.expander("How to read the report", expanded=False, key="_ss_exp_report_help"):
                st.caption(
                    "**Status** is the game status on the final report: Out, Doubtful (rarely plays) or "
                    "Questionable (may play); before it there's only practice participation. **Snaps** "
                    "is his share of the team's snaps this season in the phase he plays most (O, D, "
                    "ST), **Starter** his slot on the latest depth chart; **Snaps out** adds up the "
                    "out-or-doubtful players' shares of the unit's phase (1.0 = one full-time player). "
                    f"From {avail.source}.")

# ---------- Players ----------
def _special_leaderboard(kind: str, c2, c3) -> None:
    """The Players tab's kicking or punting leaderboard: every kicker or
    punter over a minimum of field goal tries or punts, as played."""
    df = tables.get(kind, pd.DataFrame())
    if multi:
        df = _stacked(kind, df)
    if df.empty:
        st.info("No kicks in this selection." if kind == "kicking" else "No punts in this selection.")
        return
    df = df[df["Team"].map(_current_team).isin(shown_teams)]
    vol = KICK_VOLUME_COL[kind]
    default = max(1, round(KICK_MIN_PER_GAME[kind] * games_max * play_share))
    min_n = int(c2.number_input(f"Min {'FG tries' if kind == 'kicking' else 'punts'}",
                                min_value=0, value=default, step=1,
                                key=f"_ss_min_{kind}_{default}"))
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(df[c])]
    first = "Pts" if kind == "kicking" else "Net"
    sort_by = c3.selectbox("Sort by", numeric, index=numeric.index(first), key=f"_ss_psort_{kind}")
    base = df if multi else tables[kind]
    qualified_all = base[base[vol] >= min_n]
    dists = {c: np.sort(qualified_all[c].dropna().to_numpy(float)) for c in KICK_RATE_COLS[kind]}
    df = df[df[vol] >= min_n]
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    df = _with_badges(df)
    df.index = df.index + 1
    if df.empty:
        st.info(f"No one has {min_n}+ {'field goal tries' if kind == 'kicking' else 'punts'} "
                "in this selection.")
        return
    stat_table(style_kicking_table(df, dists))
    if not multi:
        _player_compare(kind, df)
    glossary = KICK_GLOSSARY if kind == "kicking" else PUNT_GLOSSARY
    shown = [c for c in df.columns if c in glossary]
    st.caption(f"Season totals ({sel_note.replace(' · opponent-adjusted', '')}), as played: "
               "no opponent adjustment. "
               + "; ".join(f"**{c}** {glossary[c]}" for c in shown) + ". "
               + f"{' and '.join(KICK_RATE_COLS[kind])} colors rank each "
               f"{'kicker' if kind == 'kicking' else 'punter'} among those with {min_n}+ "
               f"{'field goal tries' if kind == 'kicking' else 'punts'} · green = top · red = bottom."
               + (" Yr is the class year on the season's roster." if class_years else "")
               + (f" {draft_note(season)}." if draft_board else ""))


def _usage_leaderboard(c2, c3) -> None:
    """The Players tab's Usage leaderboard: who gets the ball, every ball
    carrier and target over a minimum of opportunities, as played."""
    df = tables.get("usage", pd.DataFrame())
    if multi:
        df = _stacked("usage", df)
    if df.empty:
        st.info("No carries or targets in this selection.")
        return
    df = df[df["Team"].map(_current_team).isin(shown_teams)]
    default = max(1, round(USAGE_MIN_PER_GAME * games_max * play_share))
    min_n = int(c2.number_input("Min opportunities", min_value=0, value=default, step=5,
                                key=f"_ss_min_usage_{default}"))
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(df[c])]
    sort_by = c3.selectbox("Sort by", numeric, index=numeric.index("Opp"), key="_ss_psort_usage")
    df = df[df["Opp"] >= min_n]
    dists = {c: np.sort(df[c].dropna().to_numpy(float)) for c in USAGE_RATE_COLS}
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    if df.empty:
        st.info(f"No one has {min_n}+ opportunities in this selection.")
        return
    df = _with_badges(df)
    df.index = df.index + 1
    stat_table(style_usage_table(df, dists))
    st.caption(f"Season totals ({sel_note.replace(' · opponent-adjusted', '')}), as played: no "
               "opponent adjustment. **G** games with an opportunity, **Opp/G** per game; "
               + "; ".join(f"**{c}** {v}" for c, v in USAGE_GLOSSARY.items()) + " (shares of his "
               "team's over the same plays: a traded player has a row per team). "
               f"{', '.join(USAGE_RATE_COLS)} colors rank each player among those with {min_n}+ "
               "opportunities · green = top · red = bottom."
               + (" Yr is the class year on the season's roster." if class_years else "")
               + (f" {draft_note(season)}." if draft_board else ""))


def _leaderboard(kind: str, c2, c3) -> None:
    """The Players tab's `kind` leaderboard, with its minimum and sort controls."""
    if kind == "usage":
        _usage_leaderboard(c2, c3)
        return
    if kind in KICK_VOLUME_COL:
        _special_leaderboard(kind, c2, c3)
        return
    df = tables[kind]
    if df.empty:
        st.info("No players in this selection.")
        return
    df = df[df["Team"].isin(shown_teams)]
    ngs = nextgen.get(kind)
    if ngs is not None:
        df = with_nextgen(df, ngs, leagues.season_player_ids(league, season, stamp))
    if multi:
        df = _stacked(kind, df, _ngs_for(kind) if ngs is not None else None)
    has_ngs = any(c in df.columns for c in NGS_COLS.get(kind, []))
    if kind == "defenders":
        min_plays = None
    else:
        vol = PLAYER_VOLUME_COL[kind]
        min_plays = int(c2.number_input(
            f"Min {'dropbacks' if kind == 'passing' else 'carries' if kind == 'rushing' else 'targets'}",
            min_value=0, value=_default_min(kind), step=5,
            key=f"_ss_min_{kind}_{_default_min(kind)}"))
        df = df[df[vol] >= min_plays]
    qualified = df  # every player over the minimum, for the passers chart
    # Next Gen Stats only the chart plots stay out of the table.
    df = df.drop(columns=[c for c in NGS_CHART_COLS.get(kind, []) if c in df.columns])
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)]
    sort_by = c3.selectbox("Sort by", numeric,
                           index=numeric.index("Yds" if "Yds" in numeric else numeric[0]),
                           key=f"_ss_psort_{kind}")
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    df = _with_badges(df)
    df.index = df.index + 1
    if kind == "defenders":
        stat_table(style_defense_table(df))
        if not multi:
            _player_compare(kind, df)
        if "Tackles" in df.columns and league.season_group_label == "Conference":
            st.caption("College tackles, TFLs and hurries come from the play text's stat-crew "
                       "notes, which only some games have, so season totals undercount.")
    else:
        base = tables[kind]
        if has_ngs:
            base = with_nextgen(base, ngs, leagues.season_player_ids(league, season, stamp))
        if multi:
            base = qualified  # every picked season's, already stacked
        dists = season_player_distributions({kind: base}, {kind: min_plays})
        stat_table(style_player_table(df, kind, dists, min_plays))
        st.caption(f"Season totals ({sel_note}); dropbacks include sacks. SR%, aDOT and "
                   f"EPA/play colors rank each player among those with {min_plays}+ "
                   f"{PLAYER_VOLUME_COL[kind].lower()} · green = top · red = bottom. A traded "
                   "player has a row per team."
                   + (" Yr is the class year on the season's roster." if class_years else "")
                   + (f" {draft_note(season)}." if draft_board else "")
                   + (" SR% and EPA/play are adjusted for the defenses each player's plays "
                      "came against; counts and aDOT are as played." if adjusted else "")
                   + (" Every picked season is listed, a row per player, team and season; "
                      "colors rank among all of them." if multi else ""))
        if "Scr" in df.columns:
            st.caption("**Scr** scrambles, **Scr SR%** and **Scr EPA/play** their success rate and "
                       "EPA per play, as played (ones a penalty wiped out count in the rates, not in Scr). They count as carries in Rushing, not in the "
                       f"passing numbers; colored from {SCRAMBLE_MIN_PLAYS} scrambles.")
        if has_ngs:
            st.caption(_ngs_note(kind))
        if multi:
            # One point per player and season: the season in the name.
            qualified = qualified.assign(
                Player=qualified["Player"] + " '" + (qualified["Season"] % 100).map("{:02d}".format))
        else:
            _player_compare(kind, df)
        _player_scatter(kind, qualified, min_plays)


def _player_compare(kind: str, df: pd.DataFrame) -> None:
    """The leaderboard's shown players (`df`) against their own earlier
    seasons (NFL): the picked stats, each season's value and the change."""
    if not CAN_COMPARE or df.empty:
        return
    st.markdown("**Compare with earlier seasons**")
    years, mode = _compare_controls("players")
    base = tables[kind]
    numeric = [c for c in base.columns if c not in ("Player", "Team", CLASS_COL)
               and pd.api.types.is_numeric_dtype(base[c])]
    defaults = [c for c in COMPARE_DEFAULTS[kind] if c in numeric] or numeric[:2]
    stats = st.multiselect("Stats to compare", numeric, default=defaults,
                           max_selections=COMPARE_STATS_MAX, key=f"_ss_cmp_stats_{kind}")
    if not years or not stats:
        st.caption(f"Pick up to {COMPARE_MAX} earlier seasons and up to {COMPARE_STATS_MAX} stats "
                   "to set the players shown above against their own earlier seasons.")
        return
    prev = _earlier_tables(years)
    ids = {y: leagues.season_player_ids(league, y, stamp) for y in [season, *prev]}
    volume = PLAYER_VOLUME_COL.get(kind, KICK_VOLUME_COL.get(kind))
    cmp = player_season_compare(df, {y: t.get(kind, pd.DataFrame()) for y, t in prev.items()},
                                stats, season, mode, ids, volume)
    stat_table(style_player_compare(cmp, stats, mode, PLAYER_LOWER_IS_BETTER[kind]))
    st.caption(_compare_note(mode) + " The players are the leaderboard's above, in its order; "
               "each one's earlier row is his own (by gsis id where the play-by-play has one, "
               "else by name), whatever team he was on, his busiest if he was traded. Counts "
               "are season totals over the selection.")


# The players chart's starting picks per leaderboard: with Next Gen Stats
# where the season has them, else from the leaderboard's own columns.
# Color and size can be "None".
SCATTER_DEFAULTS = {
    "passing": {"ngs": {"x": "TTT", "y": "CAY", "color": "EPA/play", "size": "Cmp%"},
                "pbp": {"x": "aDOT", "y": "SR%", "color": "EPA/play", "size": "Att"}},
    "receiving": {"ngs": {"x": "aDOT", "y": "Sep", "color": "EPA/play", "size": "Tgt"},
                  "pbp": {"x": "aDOT", "y": "Yds", "color": "EPA/play", "size": "Tgt"}},
    "rushing": {"ngs": {"x": "8+D%", "y": "RYOE/att", "color": "EPA/play", "size": "Att"},
                "pbp": {"x": "SR%", "y": "Yds", "color": "EPA/play", "size": "Att"}},
}
SCATTER_NOUNS = {"passing": "Passers", "rushing": "Rushers", "receiving": "Receivers"}
_NONE = "None"


def _player_scatter(kind: str, qualified: pd.DataFrame, min_plays: int) -> None:
    """A leaderboard's players over the minimum as a scatter
    (`player_scatter_figure`): the viewer picks the metric on each axis, the
    color and the size from the leaderboard's columns and its chart-only
    Next Gen Stats ones."""
    metrics = [c for c in qualified.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(qualified[c]) and qualified[c].notna().any()]
    if len(qualified) < 3 or len(metrics) < 2:
        return
    noun = SCATTER_NOUNS[kind]
    st.markdown(f"**{noun} chart**")
    # Keyed by the options too: a season with Next Gen Stats offers more.
    tag = "ngs" if any(c in metrics for c in NGS_COLS.get(kind, [])) else "pbp"
    defaults = SCATTER_DEFAULTS[kind][tag]
    picks = {}
    for col, (part, label) in zip(st.columns(4), [("x", "X axis"), ("y", "Y axis"),
                                                  ("color", "Color"), ("size", "Size")]):
        options = metrics if part in ("x", "y") else [_NONE, *metrics]
        default = defaults[part] if defaults[part] in metrics else options[0]
        if part == "y" and default == picks.get("x"):
            default = next(m for m in metrics if m != picks["x"])
        picks[part] = col.selectbox(label, options, index=options.index(default),
                                    key=f"_ss_scatter_{kind}_{part}_{tag}")
    color = None if picks["color"] == _NONE else picks["color"]
    size = None if picks["size"] == _NONE else picks["size"]
    chosen = list(dict.fromkeys(c for c in [picks["x"], picks["y"], color, size] if c))
    shown = qualified.dropna(subset=chosen)
    if len(shown) < 3:
        st.caption(f"Too few {noun.lower()} over the minimum have all of these metrics in this "
                   "selection.")
        return
    adj = {c: f"{c} (adj.)" for c in ("SR%", "EPA/play", "Total EPA")} if adjusted else {}
    glossary = {**PLAYER_GLOSSARY[kind], **NGS_GLOSSARY}
    vol_col = PLAYER_VOLUME_COL[kind]
    st.plotly_chart(player_scatter_figure(shown, picks["x"], picks["y"], color, size, adj, glossary,
                                          label_by=vol_col),
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
    what = "; ".join(f"**{c}** {glossary[c]}" for c in chosen if c in glossary)
    if color in SCATTER_HIGHER_IS_BETTER or color in SCATTER_LOWER_IS_BETTER:
        tint = f"Color: {color}, green good, red bad, white at the median of these {noun.lower()}. "
    elif color:
        tint = f"Color: {color}, which isn't good or bad, from dark (low) to yellow (high). "
    else:
        tint = ""
    vol = {"passing": "dropbacks", "rushing": "carries", "receiving": "targets"}[kind]
    st.caption(f"{len(shown)} {noun.lower()} with {min_plays}+ {vol} and every metric picked. "
               + (f"{what}. " if what else "") + tint
               + (f"Size: {size}, smallest to largest. " if size else "")
               + "The dotted lines are the medians. "
               + (f"Names on the {SCATTER_MAX_LABELS} with the most {vol}; tap or hover any point "
                  "for his name and numbers." if len(shown) > SCATTER_MAX_LABELS
                  else "Tap or hover a point for his numbers.")
               + (" SR% and EPA are opponent-adjusted; the rest are as played." if adjusted else ""))


def _ngs_note(kind: str) -> str:
    """The Players tab's caption on its Next Gen Stats columns."""
    cols = ", ".join(f"**{c}** {NGS_GLOSSARY[c]}" for c in NGS_COLS[kind])
    colored = NGS_RATE_COLS.get(kind)
    partial = not nextgen[kind].attrs.get("whole_season")
    return (f"Next Gen Stats (the NFL's player tracking, via nflverse): {cols}. "
            + (f"{', '.join(colored)} are colored like the rates; the rest are style, not "
               "good or bad. " if colored else "Uncolored: they're style, not good or bad. ")
            + "Whole games, as played: the situation filters and opponent adjustment don't "
              "apply to them. "
            + ("Here they add up NGS's weekly lines (the selection isn't the whole regular "
               "season, or NGS hasn't published its last week yet), which list a player only "
               "in games he met NGS's minimum; a part-time player's are from his bigger games. "
               if partial else
               "NGS's own season line; a player traded in-season, or under its season "
               "minimum, adds up his weekly lines, which list only games he met NGS's minimum. ")
            + {"receiving": "NGS lists wide receivers and tight ends only. ",
               "rushing": "NGS lists running backs only. "}.get(kind, "")
            + "A dash: NGS doesn't list him.")


# Next Gen Stats for the leaderboards (NFL, 2016 on): whole games in the
# selection's weeks, games and venue.
nextgen = leagues.season_nextgen(league, season, stamp, weeks, part, venue)


def _ngs_for(kind: str):
    """Adds an earlier season's Next Gen Stats to its `kind` leaderboard."""
    def add(y: int, df: pd.DataFrame) -> pd.DataFrame:
        ngs_y = leagues.season_nextgen(league, y, stamp, weeks, part, venue).get(kind)
        if ngs_y is None or df.empty:
            return df
        return with_nextgen(df, ngs_y, leagues.season_player_ids(league, y, stamp))
    return add

with tab_players:
    c1, c2, c3 = st.columns([3, 2, 2])
    kind_label = c1.segmented_control("Leaderboard", list(PLAYER_KINDS), default="Passing",
                                      key="_ss_kind") or "Passing"
    kind = PLAYER_KINDS[kind_label]
    _leaderboard(kind, c2, c3)

# ---------- Methodology ----------
_bands = {lbl.split(" · ")[1]: dist for lbl, _, dist in SR_SITUATIONS}
_band = lambda k: (f"{_bands[k][0]}+" if _bands[k][1] >= 99 else f"{_bands[k][0]}–{_bands[k][1]}")
_college = league.season_group_label == "Conference"
st.divider()
with st.expander("Methodology", expanded=False, key="_ss_exp_method"):
    st.markdown(f"""
**Data.** {"College play-by-play from ESPN as published by sportsdataverse, with its college "
           "EPA model; games count when an FBS team played in them, and only FBS teams are "
           "ranked (FCS opponents still count as opponents)" if _college else
           "nflverse's nflfastR play-by-play, with nflfastR's EPA model"}. Only finished, published
games are used; the sidebar picks the regular-season weeks and/or the postseason.

**Definitions** are the replay's. Plays are pass attempts (sacks included) plus rush attempts
(scrambles and kneels included); a play is a *success* when its EPA is above 0, and SR is the share
of successes. EPA/play and SR also count a pass or run a penalty wiped out ("No Play"), whose EPA is
the penalty's, for the offense and the players named on it; play counts, yards and other rates
count real plays only. 1st Down % is first downs per play, 3rd Down % third-down conversions per attempt,
ED SR is the success rate on 1st and 2nd down, passes and runs together. RZ TD% touchdowns per play snapped at or inside the opponent's 20, RZ Trip TD% the share of drives reaching the 20 that end in a touchdown. Yds/Play is yards per pass or run (sacks included), Yds/Dropback net passing yards per pass or sack, Explosive % the share of passes of 20+ yards and runs of 10+. Havoc % is the share of snaps (no kneels or spikes) the defense disrupted: a tackle for loss (a sack, or a pass or run that lost yards), an interception, a forced or lost fumble, or a pass defensed; fewer is better for an offense, more for a defense. Pts/Drive is the offense's own points (touchdowns, field goals, tries) per drive with a down snapped. Turnovers are interceptions plus lost
fumbles; Lost Poss. adds turnovers on downs and missed or blocked field goals. Time of possession is read from the game clock within each drive. Line play counts downs
only: dropbacks (no spikes), Sack % and QB Hit % (hits include sacks) per dropback, designed runs
(no kneels or scrambles), Stuff % (≤ {STUFF_MAX_YDS} yds) and Explosive Run % (≥ {EXPLOSIVE_RUN_YDS} yds)
per designed run, Opportunity % (≥ {OPPORTUNITY_RUN_YDS} yds: the line did its part) too, Power Success % per power run (a designed run on 3rd or 4th and 1–2, the sneaks and
the tush push: the share earning a first down or a touchdown without a lost fumble), and OL Penalty % (the offense's holding, false start and ineligible-downfield
flags) per snap.

**Drives** (Game on Paper's). Drives with a down snapped. Avg Start is the first snap's yard line ("Own 28"),
Plays/Drive and Yds/Drive count passes and runs (net yards), Avail Yds % is the yards gained of those in
front of the offense at the start (a touchdown drive gains them all), Scoring Opps the drives with a snap
at or inside the opponent's {SCORING_OPP_YDS} (per game) and Pts/Opp the offense's points on them. Where
drives start is down to the other team's punts and kickoffs, not its defense, so Avg Start isn't
opponent-adjusted.

**Expected points.** Total EPA (per game) = Off. EPA (the passes and runs EPA/play counts) + ST EPA
(kickoffs, punts, field goal tries and extra points, returns included) + Penalty EPA (the other accepted
penalties that wiped a play out: false starts, offside, a flag on a kick that's retried). Every play's EPA
is in one part at most, so the parts add up. Special teams and penalty EPA are net: a play's EPA counts for
the team it helped and against the other, so a return touchdown is the returners' and a false start the
defense's. They're the team's own, so the defense table has Off. EPA (what it allowed) only; they aren't
opponent-adjusted, and adjusted Total EPA is adjusted Off. EPA plus the two.

**Middle 8 & luck.** The middle eight is the last {MIDDLE8_SECS // 60}:00 of the 1st half and the
first {MIDDLE8_SECS // 60}:00 of the 2nd (by the clock before the snap), where a score before the half and
the 2nd half's first drive can make two in a row: M8 Pts (per game) are the points the team scored in it
any way, M8 Margin those less the points it allowed, M8 EPA/play its passes and runs there; for a defense
M8 Pts and M8 EPA/play are what it allowed. Turnover luck is Bill Connelly's: an offense's expected
turnovers are {FUMBLE_RECOVERY_RATE:.0%} of its fumbles (recovering one is about a coin flip) plus
{INT_PER_PASS_DEFENSED:.0%} of the passes defensed against it (interceptions plus breakups; his share
is 22%, from older college data; this data's is 19%), over its scrimmage plays; TO Luck (per game) is the
team's turnover margin less the expected one, Luck Pts that × {TURNOVER_POINTS:g} points, positive for
the luckier team. A game whose text names no pass breakups counts its interceptions as expected. Neither
is opponent-adjusted.

**Over expected.** CPOE is completion % over expected, in percentage points: nflfastR's completion
probability model per pass{" (the college data has none, so it's blank)" if _college else ""}. RYOE/att
is rushing yards over expected per designed run: each run's yards less the league's average
designed run from the same down, distance and field position (`models/xrush_yards.csv`).

**Charting** (Teams' Charting view, Team tab cards and Charting by game). Under C % (snaps with
the QB under center, not in the shotgun or pistol) and No-huddle % come from the play text, which
marks both{" in the stat crew's text most college games have had since 2025 (each game's crew "
"marks it, so a game is only as consistent as its crew)" if _college else ", every game"}; snaps on
downs whose text marks the formation.{"" if _college else f''' The rest is
FTN Data's charting of every snap ({leagues.CHART_FIRST_SEASON} on), via nflverse (CC-BY-SA 4.0),
published weekly during the season; it can be a game or two behind the play-by-play, so each of
those numbers counts the charted plays only, on downs. Motion % and RPO % are per snap; PA % (play
action) and Screen % per dropback (pass attempts plus sacks, no spikes); Blitz % is the dropbacks
where FTN counted a blitzer, Rushers the average pass rushers per dropback, and 8+ Box % the
designed runs against {HEAVY_BOX} or more defenders in the box. PA EPA/play is EPA per play-action
dropback and Blitz EPA/play per dropback against a blitz (for a defense, when it blitzed).
Catchable % is the throws FTN rated catchable among those aimed at a receiver (throwaways left
out), Drop % the drops per catchable ball and INT-worthy % the throws that should have been
intercepted, per throw.'''} The calls are choices rather than results, so they aren't colored or
adjusted, and they're ranked by how high or low they run ("4th highest of 32"), not best to worst;
for a defense{"" if _college else " Blitz %, Rushers and 8+ Box % are its own calls and"} the others
are what it faced.
**Per game and colors.** Counts and yards are divided by the games each team played. Every
colored cell is the team's percentile within its column among the ranked teams: green is best,
red worst. Where lower is better (turnovers, penalties, sacks, stuffs …) the scale is flipped,
and for a defense it's flipped throughout: allowing less is better, forcing more turnovers and
sacks is better. Plays, dropbacks, runs and snaps aren't colored: volume isn't good or bad.

**Situational success.** Early downs are 1st–2nd, late downs 3rd–4th; distance is short
({_band("Short")} yds), medium ({_band("Medium")}) or long ({_band("Long")}). Passes include sacks
but not spikes, runs leave out kneels. Colors compare the team's season with every ranked team's.

**Tendencies.** Run and pass direction come from the play text (from the offense's side; {"college "
"text names the side of a run, not the gap" if _college else "runs by gap"}), pass depth from air
yards. The grey dash and hover are the whole league over the same games.

**Players.** Season totals for the selection; a traded player has a row per team. Rates (SR%,
aDOT, EPA/play) are colored only for players above the minimum, by default the per-game
minimum ({PLAYER_MIN_PLAYS["passing"]} dropbacks, {PLAYER_MIN_PLAYS["rushing"]} carries,
{PLAYER_MIN_PLAYS["receiving"]} targets) times the most games a team played. A
passer's scrambles (Scr, NFL from {SCRAMBLE_FIRST_SEASON}: college text doesn't tell them from other
runs) are his carries the play text calls scrambles; they stay as played. Kicking and
punting are as played: field goals made/attempted overall and by distance
({", ".join(b for b, _, _ in FG_BANDS)} yds, the kick's length), extra points, and FG EPA, the
expected points his field goal tries added (a make from 50 is worth more than one from 25, a miss
costs); punts with gross and net average (net takes off the return and {PUNT_TOUCHBACK_YDS} yards a
touchback), punts that left the receiver inside his 20, touchbacks, blocks and Punt EPA, the
expected points his punts added (higher is better). Their default minimum is
{KICK_MIN_PER_GAME["kicking"]} field goal try or {KICK_MIN_PER_GAME["punting"]} punts per game
times the most games a team played.{" College tackles, "
"TFLs and hurries need the stat-crew play text, which only some games have, so they undercount."
if _college else ""}
{"" if _college else '''
**Next Gen Stats** (Players tab, 2016 on). The NFL's player-tracking numbers as nflverse publishes
them, matched to the leaderboards by gsis id. Passers get time to throw and air yards: TTT,
completed air yards (CAY), the air yards differential (CAY less intended air yards; the table's
aDOT already gives the intended depth), air yards to the sticks and the longest completed air
distance. Receivers get all of NGS's rates: cushion, separation, intended air yards, share of the
team's intended air yards, catch %, YAC, expected YAC and YAC over expected per reception
(separation, catch % and YAC over expected are colored). Rushers get all of NGS's rates too:
efficiency (yards run per yard gained), the share of carries against 8+ defenders in the box,
time to the line of scrimmage, yards per carry, expected yards per carry, rushing yards over
expected (total and per carry; NGS's model, not the team tables' RYOE) and the share of carries
that beat their expected yards (the last two colored). NGS lists receiving for wide receivers and
tight ends only and rushing for running backs only. They're whole games and as played, so the
situation filters and the opponent adjustment don't apply. Over the whole regular season they're
NGS's own season line; over some of the weeks, the postseason or one venue they're NGS's weekly
lines added up, weighted by attempts, completions, carries, targets or receptions. NGS lists a
player in a week only when he met its minimum that game, so those totals leave out a part-time
player's smaller games.

**Players charts** (under each leaderboard). The players over the minimum, plotted on any two of
the leaderboard's numbers, with a third as the color and a fourth as the size (the passers' chart
can also use NGS's completion %, expected completion %, completion % over expected and
aggressiveness). Colors run red to green where higher is better, reversed for interceptions,
sacks, hits and stuffs, with white at the plotted players' median; numbers that are style or
volume rather than good or bad get a neutral scale. The dotted lines are the medians.'''}

**Opponent adjustment** (Stats: Opponent-adjusted). Each offense's season value is reduced by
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
hits than sacks): such a value is shown at the nearest one it can take.

**4th-down decisions** (Team tab). Every 4th down in regulation (a pass, run, punt or field goal try; fakes count as going for it) is graded by the offense's win probability after each option, from nflfastR's WP model: going for it is the chance of converting at that distance (3rd and 4th downs, NFL 2019–2025, `models/fourth_down.csv`) times the WP of a first down past the marker by the average extra yards (or a touchdown), plus the WP of the other team's ball at the spot; the field goal is nflfastR's make rate, a miss giving the ball at the spot of the kick (or the 20); the punt is the average spot the other team starts from after a punt from there. No field goal option past the opponent's {FOURTH_FG_MAX}, no punt inside its {FOURTH_PUNT_MIN}; each option takes {FOURTH_PLAY_SECS} seconds off the clock. WP lost is the best option less the one chosen; a call within {FOURTH_TOSS_UP * 100:.0f} WP point of the best is close. In 2025 the chosen option's WP was within 0.3 points of nflverse's after the play, on average, for every choice (`tools/validate_fourth_downs.py`). College uses the model behind the published college win probability (sportsdataverse's, with the pregame spread), college conversion rates and punt spots (2023–2025, `models/fourth_down_cfb.csv`), FBS field goals' make rate, and a miss gives the ball back at the line of scrimmage, as college rules have it; in 2025 the chosen option's WP was within 0.5 points of the published win probability after the play, for every choice. College has no coach profiles.

**Snap counts and injury reports** (Team tab, NFL). Snap counts are PFR's, per player and game:
a player's share is his snaps over the team's snaps in the selected games, counted per phase
(offense, defense, special teams). They're whole games, so only the weeks, games and venue apply.
The injury report is the team's latest, the NFL's own as nflverse publishes it; each listed player
has his share of the team's snaps this season and his slot on the latest depth chart.

**Filters** (sidebar, Situation). *Home / Away* keeps each team's own home or away games, for its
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
player minimums shrink with the share of plays kept. *Min plays per team* (default {SEASON_MIN_PLAYS})
leaves out, and doesn't rank, a team with fewer plays (or plays faced, for a defense) in the
selection, so a narrow filter isn't topped by a team's handful of snaps.

**Limits.** No home-field term in the adjustment. The adjustment is
additive, not a regression, and like any season stat it is noisy on small samples: early weeks,
the postseason, or a team's few plays in one situation.
""")
