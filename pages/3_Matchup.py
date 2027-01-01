"""
The Matchup page: two teams' season stats set against each other for a game
not played yet, and on request a short AI preview of it (Kimi by default).
The matchups set each team's offense against the other's defense; head to
head compares like with like, offense with offense and defense with defense.

The numbers come from finished games only, so there's nothing to spoil.
No data loading or stat logic of its own: leagues.py loads and caches,
replay_core computes, views styles and game_summary writes the preview.
"""

import os
import time
from datetime import date

import pandas as pd
import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import formation
import game_summary
import leagues
import season_sim
import spoilers
import spreads
from rosters import load_roster, roster_groups, roster_table
from replay_core import (EDGE_EVEN, LIKELY_OUT, LINEUP_EFFECTS, LINEUP_SHOWN, MATCHUP_LEADERS,
                         HEAVY_BOX, PLAYER_MIN_PLAYS, matchup_chart_stats, matchup_stats,
                         PROJ_SHRINK, SEASON_MIN_PLAYS, SITUATION_MIN_PLAYS, PlayFilter,
                         availability_summary, head_to_head, injury_report, lineup_adjustment,
                         lineup_change, lineup_groups, matchup_table, season_player_distributions,
                         season_qualified, situational_matchup, status_by_name, team_snaps,
                         with_class_year, with_draft)
from views import (draft_note, MATCHUP_TINTS, logo_img, mobile_css, section_nav, spread_parts_html, spread_text, stat_table, status_badge, style_availability_summary,
                   style_defense_table, style_head_to_head, style_injury_report, style_lineup_change,
                   style_lineup_groups, style_matchup_table, style_player_table,
                   style_situational_matchup, style_spread_board, style_spread_check, style_spread_grid)

st.set_page_config(page_title="Matchup", layout="wide", page_icon="🆚")
mobile_css()  # the section links' sticky row

SIDES = {"Offense": "posteam", "Defense (allowed)": "defteam"}
# The By down and distance toggle: which pass and run metrics the tables show.
SITUATION_VIEWS = {"Success rate": ("Pass SR%", "Rush SR%"), "EPA/play": ("Pass EPA/play", "Rush EPA/play")}
LEADERS = MATCHUP_LEADERS
_TODAY = date.today()
# A season is named for the year it starts in; before September it's last year's.
LATEST_SEASON = _TODAY.year if _TODAY.month >= 9 else _TODAY.year - 1
_PREVIEW_POLL_SECS = 3


def _setting(name: str) -> str | None:
    """A setting from .streamlit/secrets.toml, else the environment (as the
    replay page reads its summary keys)."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml
        pass
    return os.environ.get(name) or None


# ---------- Sidebar: the game ----------
with st.sidebar:
    st.header("Matchup")
    league = leagues.LEAGUES[st.radio("League", list(leagues.LEAGUES), horizontal=True,
                                      key="_mu_league")]
    season = int(st.number_input("Season", min_value=league.first_season,
                                 max_value=LATEST_SEASON, value=LATEST_SEASON, key="_mu_season"))

stamp = league.stamp()
# College rosters' class years (Fr … Sr) for Key players; empty for the NFL.
class_years = league.class_years(season, stamp)
# Next year's NFL draft boards (college): Key players' Draft / Mock.
draft_board = league.draft_board(season, stamp)
try:
    with st.spinner(f"Loading the {season} season…"):
        upcoming = league.upcoming(season, stamp)
        pbp_all = league.season_pbp(season, stamp)
        ranked_teams = league.season_teams(season, stamp)
except leagues.GameLoadError as e:
    st.title(f"🆚 {league.name} Matchup")
    st.warning(str(e) if getattr(e, "transient", False)
               else f"{e} A matchup needs games played this season.")
    st.stop()
# Names outside the tables ("Bears", "Texas Tech"); tables keep abbreviations,
# which fit a phone's width.
names = league.team_names(season, stamp)


def nm(team: str) -> str:
    return names.get(team, team)


# Only games between two teams with season numbers (not an FCS opponent).
if not upcoming.empty:
    upcoming = upcoming[upcoming["home_team"].isin(ranked_teams.index)
                        & upcoming["away_team"].isin(ranked_teams.index)]
if upcoming.empty:
    st.title(f"🆚 {league.name} Matchup")
    st.info(f"No games left to play in the {season} season.")
    st.stop()

with st.sidebar:
    week = st.selectbox("Week", list(dict.fromkeys(upcoming["week_label"])),
                        key=f"_mu_week_{league.name}_{season}")
    games = upcoming[upcoming["week_label"] == week]
    group = "All"
    if league.group_label:
        # Every upcoming week's groups, so the options don't change with the week.
        groups = sorted({g for gs in upcoming["groups"] for g in gs if isinstance(g, str) and g})
        group = st.selectbox(league.group_label, ["All"] + groups, key=f"_mu_group_{league.name}")
        if group != "All":
            games = games[games["groups"].apply(lambda gs: group in gs)]
    if games.empty:
        st.caption(f"No {group} games in {week}.")
        st.stop()
    # By game id: a college label carries AP ranks, which a new poll changes.
    labels = dict(zip(games["game_id"], games["label"]))
    game_id = st.selectbox("Game", list(labels), format_func=labels.get,
                           key=f"_mu_game_{league.name}_{season}_{week}_{group}")
    game = games[games["game_id"] == game_id].iloc[0]

# ---------- Sidebar: the season numbers ----------
reg_weeks = sorted(int(w) for w in pbp_all.loc[~pbp_all["postseason"], "week"].dropna().unique())
has_post = bool(pbp_all["postseason"].any())
with st.sidebar:
    st.subheader("Season numbers")
    # The spoiler line: only the weeks before it, and the postseason only once
    # all of it is before it (it isn't picked by week).
    spoiler_week = spoilers.picker(league, season, stamp, "matchup")
if spoiler_week is not None:
    reg_weeks = [w for w in reg_weeks if w < spoiler_week]
    has_post = has_post and not (spoilers.pbp_weeks(league, pbp_all[pbp_all["postseason"]])
                                 >= spoiler_week).any()
    if not reg_weeks and not has_post:
        st.title(f"🆚 {nm(game['away_team'])} @ {nm(game['home_team'])}")
        st.info(f"No games before {spoilers.label(league, season, stamp, spoiler_week)} "
                "(Hide results from) to build the season numbers on.")
        st.stop()
# Any postseason games played so far count too, unless past the spoiler line.
part = "Both" if has_post else "Regular season"
with st.sidebar:
    adjust = st.radio("Stats", list(leagues.SEASON_ADJUST), index=1, horizontal=True,
                      key="_mu_adjust",
                      help="Opponent-adjusted: each offense's numbers less the average strength "
                           "of the defenses it faced, and each defense's less that of the "
                           "offenses it faced, as on the Team stats page.")
    weeks = (reg_weeks[0], reg_weeks[-1]) if reg_weeks else (0, 0)
    if len(reg_weeks) > 1:
        weeks = st.select_slider("Regular-season weeks", options=reg_weeks, value=weeks,
                                 # A newly published week resets it to the full range.
                                 key=f"_mu_weeks_{league.name}_{season}_{reg_weeks[-1]}")
    garbage = None
    if st.checkbox("Exclude garbage time", key="_mu_garbage",
                   help="Drops plays where the offense's win probability before the snap is "
                        "below the cutoff or above 100% minus it."):
        garbage = st.slider("Win probability cutoff (%)", 1, 25, 10, key="_mu_garbage_wp") / 100
    st.caption(f"Data as of {stamp}")
play_filter = PlayFilter((), garbage, None)

with st.spinner("Computing season stats…"):
    tables = leagues.season_tables(league, season, stamp, weeks, part, adjust, play_filter)
off_table = season_qualified(tables["offense"], SEASON_MIN_PLAYS)
def_table = season_qualified(tables["defense"], SEASON_MIN_PLAYS)
away, home = game["away_team"], game["home_team"]
short = [t for t in (away, home) if t not in off_table.index or t not in def_table.index]
if short:
    st.title(f"🆚 {nm(away)} @ {nm(home)}")
    st.info(f"{' and '.join(map(nm, short))} {'has' if len(short) == 1 else 'have'} fewer than "
            f"{SEASON_MIN_PLAYS} plays in this selection.")
    st.stop()

_, logos, _ = league.team_meta(season, stamp)
tints = dict(zip((away, home), MATCHUP_TINTS))
tint_note = f"orange for {nm(away)}, blue for {nm(home)}"
# The college feed has no QB hits (its QB Hit % would only repeat Sack %)
# and no completion model (CPOE).
rows = matchup_stats(off_table, tables["missing"])
sel_plays = leagues.season_plays(league, season, stamp, weeks, part, play_filter)
# Ranked among the same teams as the main tables.
sit_off = tables["situational_team"][tables["situational_team"].index.isin(off_table.index)]
sit_def = tables["situational_defense"][tables["situational_defense"].index.isin(def_table.index)]
_sit_metrics = tuple(m for ms in SITUATION_VIEWS.values() for m in ms)
situational = {away: situational_matchup(sit_off, sit_def, away, home, sel_plays, _sit_metrics),
               home: situational_matchup(sit_off, sit_def, home, away, sel_plays, _sit_metrics)}

# What the numbers cover, for the captions and the preview.
n_teams = len(off_table)
week_note = (f"week {weeks[0]}" if weeks[0] == weeks[1] else f"weeks {weeks[0]}–{weeks[1]}")
sel_note = f"{season} {week_note}" + (" + postseason" if has_post else "")
if garbage is not None:
    sel_note += f" · no garbage time (WP {garbage:.0%}–{1 - garbage:.0%})"
sel_note += " · opponent-adjusted" if leagues.SEASON_ADJUST[adjust] else " · as played"

# Who's hurt: each team's injury report for the game's week, with each listed
# player's share of his team's snaps this season, and the statuses by the
# names the season tables use (for the Key players badges).
avail = league.availability(season)
game_week = int(game["week"])
# Past the spoiler line, the line week's own report (filed before its games):
# a later one tells of the injuries in them.
report_week = game_week if spoiler_week is None else min(game_week, spoiler_week)
player_ids = leagues.season_player_ids(league, season, stamp)
reports, report_units, statuses = {}, {}, {}
for team in (away, home):
    reports[team] = injury_report(avail.injuries, team, report_week, team_snaps(avail.snaps, team),
                                  avail.starters)
    report_units[team] = availability_summary(reports[team])
    statuses[team] = status_by_name(reports[team], team, player_ids, avail.short_names)
injury_note = (f"the week {report_week} reports, as of {avail.as_of or 'the latest build'}"
               if not avail.injuries.empty else "")

# How each lineup differs from the one behind its season numbers (its games in
# this selection): the week's report and roster, so also players on a reserve
# list, who drop off the injury report, and starters coming back.
_games = leagues.season_plays(league, season, stamp, weeks, part)
lineups, lineup_net = {}, {}
for team in (away, home):
    _ids = _games.loc[(_games["home_team"] == team) | (_games["away_team"] == team), "game_id"].unique()
    lineups[team] = lineup_change(avail.snaps, avail.injuries, avail.roster, team, report_week, _ids)
    lineup_net[team] = lineup_groups(lineups[team])
# Proj. moved by the players gone (replay_core.LINEUP_EFFECTS), where there are
# snap counts and injury reports to tell who they are.
has_lineup = not avail.snaps.empty and not avail.injuries.empty
adjustments = ({away: lineup_adjustment(lineups[away], lineups[home]),
                home: lineup_adjustment(lineups[home], lineups[away])} if has_lineup else {})
matchups = {away: matchup_table(off_table, def_table, away, home, rows, adjustments.get(away)),
            home: matchup_table(off_table, def_table, home, away, rows, adjustments.get(home))}
# Charting: the same table over the charting's columns, the play text's
# formation (Under C %, No-huddle %) and FTN's charting (NFL 2022 on).
chart_rows = matchup_chart_stats(off_table)
charting = ({away: matchup_table(off_table, def_table, away, home, chart_rows),
             home: matchup_table(off_table, def_table, home, away, chart_rows)} if chart_rows else {})
ftn = "Motion %" in chart_rows
n_charted, n_games = tables["charted"]
chart_games = (f" ({n_charted} of the selection's {n_games} games so far)" if n_charted < n_games
               else "")
chart_note = ("Under C % and No-huddle % from the play text"
              + (f"; the rest FTN Data's charting via nflverse, over the plays charted{chart_games}"
                 if ftn else ""))
# Before the final report there are no game statuses, so only roster moves count.
no_status = [t for t in (away, home) if has_lineup and not (reports[t]["Status"] != "").any()]
# What the injury report doesn't show: gone off the roster, or back.


def _off_report(team: str) -> pd.DataFrame:
    ch = lineups[team]
    return ch[~ch["Why"].isin(LIKELY_OUT) & (ch["Change"].abs() >= LINEUP_SHOWN)]


def _with_status(df: pd.DataFrame, team: str, badge: bool) -> pd.DataFrame:
    """A leaders table with a Status column after Player, if any of its
    players has a game status, and a college player's class year (Yr) and
    draft badge (after the name lookups: the badge changes the name)."""
    df = with_class_year(df, class_years, team)
    status = [statuses[team].get(p, "") for p in df["Player"]] if "Player" in df.columns else []
    if any(status):
        df = df.copy()
        df.insert(1, "Status", [status_badge(s) for s in status] if badge else status)
    return with_draft(df, draft_board, team)

kick = pd.Timestamp(game["game_date"])
when = f"{week} · {kick:%a %b} {kick.day}" + (" · neutral site" if game.get("neutral") else "")
line = leagues.betting_line(nm(home), nm(away), game.get("home_spread"), game.get("total"))

# ---------- Header ----------
st.markdown(
    "<div style='display:flex;align-items:center;justify-content:center;"
    "gap:clamp(8px,3vw,24px);margin:0.25rem 0 0.5rem'>"
    f"{logo_img(away, logos)}"
    # Names can be long ("Florida International"): they wrap on a phone.
    f"<div style='font-size:clamp(1.3rem,6vw,2.4rem);font-weight:700;text-align:center;"
    f"line-height:1.2'>{nm(away)} @ {nm(home)}</div>"
    f"{logo_img(home, logos)}</div>",
    unsafe_allow_html=True)
st.markdown(f"<div style='text-align:center'>{when}" + (f" · {line}" if line else "") + "</div>",
            unsafe_allow_html=True)
st.caption(f"Season numbers: {sel_note} · places among the {n_teams} teams with "
           f"{SEASON_MIN_PLAYS}+ plays · counts and yards are per game.")

# ---------- AI preview ----------
# As the replay's summary: the click is recorded by on_click (so a run cut
# short still counts), the first run to get here with it set starts the job
# on a worker thread, and a fragment polls for the result. The page has no
# timer of its own, but any widget change reruns it while the model writes.
# One row of links to the sections, sticky under Streamlit's header: the
# page runs about a dozen phone screens.
# Each team's latest depth chart (NFL 2025 on), for the Formation section.
# With a spoiler line, the last one from before the line week's first game.
_line_day = None
if spoiler_week is not None:
    _g = league.games(season, stamp)
    _line_dates = _g.loc[spoilers.game_weeks(league, _g) >= spoiler_week, "game_date"].dropna()
    _line_day = str(_line_dates.min())[:10] if len(_line_dates) else None
depth_chart = (formation.load_depth_chart(season, before=_line_day) if avail.source
               else pd.DataFrame())
# The Season simulation's game model (NFL): this game's projected spread, the
# week's and any two teams', from the weeks before the spoiler line.
spread_board = None
if league is leagues.NFL:
    with st.spinner("Projecting the spreads…"):
        spread_board = spreads.board(season, stamp, spoiler_week)
spread = (spread_board.games[spread_board.games["game_id"] == game_id]
          if spread_board is not None else pd.DataFrame())
section_nav([("Preview", "preview")] + ([("Spread", "spread")] if not spread.empty else [])
            + [("Availability", "availability")]
            + ([("Formation", "formation")] if not depth_chart.empty else [])
            + [("Matchups", "matchups")]
            + ([("Charting", "charting")] if charting else [])
            + [("Head to head", "head-to-head"), ("Downs", "downs"), ("Players", "key-players")])
st.subheader("🧠 Matchup preview", anchor="preview")
preview_key = (league.name, season, game["game_id"])
_providers = game_summary.configured_providers(_setting)
_job = st.session_state.get("_mu_job")
if st.session_state.get("_mu_requested") not in (None, preview_key) or (
        _job is not None and "_mu_requested" in st.session_state):
    del st.session_state["_mu_requested"]
if not _providers:
    st.caption("Add `MOONSHOT_API_KEY` (Kimi) or `ANTHROPIC_API_KEY` (Claude) to "
               "`.streamlit/secrets.toml` or the environment to get an AI preview of the matchup.")
else:
    # The default provider (SUMMARY_PROVIDER, else Kimi, else the one with a key).
    _prov = next(iter(_providers))
    _has = preview_key in st.session_state.get("_mu_previews", {})
    st.button("Writing the preview…" if _job is not None and _job["key"] == preview_key
                else ("Update preview" if _has else "Write a matchup preview"),
                disabled=_job is not None,
                on_click=lambda k=preview_key: st.session_state.update(_mu_requested=k),
                help="Sends this page's tables to the model; nothing else.")
    if st.session_state.get("_mu_requested") == preview_key:
        _leaders = {}
        for kind, n in LEADERS:
            df = tables[kind]
            for team in (away, home):
                if not df.empty:
                    _leaders[(team, "defense" if kind == "defenders" else kind)] = _with_status(
                        df[df["Team"] == team].drop(columns="Team").head(n), team, badge=False)
        _shown = ["Player", "Pos", "Status", "Snaps", "Starter", "Practice", "Injury"]
        _ctx = game_summary.MatchupContext(
            league=league.key, away=away, home=home, when=when.replace(" · ", ", "), line=line,
            names={t: nm(t) for t in (away, home)},
            selection=sel_note.replace(" · ", ", "), n_teams=n_teams,
            matchups=matchups, situational=situational, leaders=_leaders,
            charting=charting, charting_note=chart_note if charting else "",
            injuries={t: reports[t][_shown] for t in (away, home)}, injury_units=report_units,
            injury_note=injury_note,
            lineup_groups=lineup_net if not avail.snaps.empty else {},
            lineup_players={t: _off_report(t).drop(columns="Unit").round(2) for t in (away, home)})
        _future, _progress = game_summary.submit_preview(_ctx, _providers[_prov])
        st.session_state["_mu_job"] = {"future": _future, "progress": _progress,
                                       "key": preview_key, "started": time.time(),
                                       "selection": sel_note, "injuries_as_of": avail.as_of}
        st.session_state.pop("_mu_error", None)
        del st.session_state["_mu_requested"]
        st.rerun()  # redraw the button as busy, and start the fragment polling


@st.fragment(run_every=_PREVIEW_POLL_SECS if "_mu_job" in st.session_state else None)
def _preview_result() -> None:
    """The preview, or that it's being written, or why it failed."""
    job = st.session_state.get("_mu_job")
    if job and job["future"].done():
        try:
            res = job["future"].result()
        except Exception as e:  # SummaryError, or anything the worker didn't expect
            st.session_state["_mu_error"] = {
                "key": job["key"],
                "text": str(e) if isinstance(e, game_summary.SummaryError) else f"The preview failed: {e}"}
        else:
            st.session_state["_mu_previews"] = {
                **st.session_state.get("_mu_previews", {}),
                job["key"]: {"text": res.text, "model": res.model, "selection": job["selection"],
                             "injuries_as_of": job["injuries_as_of"]}}
        del st.session_state["_mu_job"]
        st.rerun()  # a full run: the button frees up, and polling stops
    if job and job["key"] == preview_key:
        with st.status(f"🧠 {job['progress'].status}… ({time.time() - job['started']:.0f}s)",
                       state="running"):
            st.caption("The preview shows up here when it's ready.")
    err = st.session_state.get("_mu_error")
    if err and err["key"] == preview_key:
        st.error(err["text"])
    preview = st.session_state.get("_mu_previews", {}).get(preview_key)
    if preview:
        # Open when written; the viewer can fold it away, and it stays folded
        # (keyed) through reruns and later previews.
        with st.expander("🧠 Preview", expanded=True, key="_mu_exp_ai_preview"):
            st.markdown(preview["text"])
            note = f"{preview['model']} · {preview['selection']}"
            if preview["selection"] != sel_note:
                note += " · the numbers below have changed since: press Update preview to redo it"
            elif preview.get("injuries_as_of", "") != avail.as_of:
                note += " · the injury report has been updated since: press Update preview to redo it"
            st.caption(note)


_preview_result()

# ---------- Projected spread ----------
if not spread.empty:
    _g = spread.iloc[0]
    st.subheader("Projected spread", anchor="spread")
    _fav, _p = (home, _g["p_home"]) if _g["p_home"] >= 0.5 else (away, 1 - _g["p_home"])
    _half = spreads.half_range(_g["sd"])
    _ends = [spread_text(v, nm(home), nm(away), 0).replace("Even", "a tie")
             for v in (_g["mu"] - _half, _g["mu"] + _half)]
    if _g["mu"] < 0:
        _ends.reverse()  # the favorite's big win last, whoever it is
    st.markdown(f"<div style='font-size:1.6rem;font-weight:700;line-height:1.3'>"
                f"{spread_text(_g['mu'], nm(home), nm(away))}</div>", unsafe_allow_html=True)
    st.markdown(f"Win chance: **{nm(_fav)} {_p:.0%}**"
                + (f" · betting line: **{'Pick’em' if _g['line'] == 0 else spread_text(_g['line'], nm(home), nm(away))}**"
                   if pd.notna(_g["line"]) else " · no betting line yet")
                + f" · {spreads.RANGE:.0%} of games like it end between {_ends[0]} and {_ends[1]}")
    st.markdown(spread_parts_html(_g[season_sim.PARTS].astype(float), nm(home), nm(away)), unsafe_allow_html=True)
    _span = spread_board.span
    st.caption("The Season simulation's model: what each part is worth in points, and to whom; they add up to the "
               "spread. " + (f"From {season}'s regular-season weeks {_span[0]}–{_span[1]}, opponent-adjusted"
                             if _span else "No games played yet this season, so last season's ratings")
               + ", whatever the sidebar's stats, weeks and garbage time."
               + (f" {' and '.join(map(nm, no_status))} {'has' if len(no_status) == 1 else 'have'} no game statuses "
                  "on the report yet, so Players out counts only roster moves there." if no_status else ""))

    _week_games = spread_board.games[spread_board.games["week"] == _g["week"]]
    st.markdown(f"**{week}: every spread and what it's made of**")
    stat_table(style_spread_board(_week_games, season_sim.PARTS, game_id), hide_index=True, pin="Game")
    st.caption("Each cell names the team it favors and by how many points: blue for the home team, orange for the "
               "visitors, stronger the more points. **Proj.** is the model's spread, **Line** the betting line (not used "
               "by the model). **Offense** and **Defense** compare the two teams' EPA/play and points per drive, **Last "
               "season** their ratings then (it counts less as games are played), **Players out** the injury report's Out "
               "and Doubtful and the players off the roster since the season numbers.")
    with st.expander("Any two teams", expanded=False, key="_mu_exp_spread_grid"):
        _later = season_sim.load_model()["decay"]
        stat_table(style_spread_grid(spread_board.pairs, spread_board.hfa))
        st.caption(f"The team on the left at home against the team on top: **+7** is the home team by 7, **−7** the "
                   f"visitors. Strongest teams first. At a neutral site, take {spread_board.hfa:.0f} points off. "
                   + (f"For a game further ahead, players off the roster count for {_later['roster'][-1]:.0%} and the "
                      f"injury report's for {_later['report'][-1]:.0%}: the shares usually still out two months on."
                      if spread_board.roster_moves else
                      "Players out aren't counted here once the regular season is over."))

    _check = spreads.load_check()
    if _check:
        _m, _l = _check["table"]["Model"], _check["table"]["Betting line"]
        st.markdown(f"**How good is it?** Over {_m['games']:,} games it hadn't seen ({_check['seasons'].replace('-', '–')}), "
                    f"the model missed the final margin by **{_m['MAE']:.1f}** points on average and picked "
                    f"**{_m['picked']:.0%}** of winners; the betting line, {_l['MAE']:.1f} and {_l['picked']:.0%}.")
        with st.expander("The model against the results and the betting line", expanded=False, key="_mu_exp_spread_check"):
            _rows = {"Betting line": "Betting line", "Model": "This model", "Model, no injuries": "… without injuries",
                     "Model, no last season": "… without last season", "Home field only": "Home field only"}
            stat_table(style_spread_check({n: _check["table"][k] for k, n in _rows.items()}, "Spread"), hide_index=True)
            _ats, _far = _check["ats"]["0"], _check["ats"]["4"]
            st.markdown(f"""
- **The line is better.** The two are {_check['from the line']:.1f} points apart on average, and the model's side of that
  gap covered {_ats['covered']:.0%} of the time ({_far['covered']:.0%} of the {_far['games']} games they were 4 or more
  apart): no better than a coin flip, and betting at −110 needs 52.4%.
- **Its points are real points.** A spread one point bigger has meant {_check['slope']['b']:.2f} points more on the
  scoreboard, and {_check['cover']['80%']:.0%} of games ended inside its {spreads.RANGE:.0%} range.
- **One game is mostly luck.** Even the line misses by {_l['MAE']:.1f} points on average.
- **The playoffs** ({_check['playoffs']['Model']['games']} games): missed by {_check['playoffs']['Model']['MAE']:.1f} points,
  the line by {_check['playoffs']['Betting line']['MAE']:.1f}.
""")
            stat_table(style_spread_check(_check["by season"], "Season"), hide_index=True)
            st.caption(f"Each game projected from the weeks before it, with its week's injury reports, by the model fitted "
                       f"on the other seasons ({_check['fitted to'] + 1} on: the model as it is, fitted before them). "
                       "Winners leaves out ties. The line is the closing one, nflverse's. "
                       "From `tools/validate_spread.py`.")

# ---------- Availability ----------
st.subheader("Availability", anchor="availability")
if not avail.source:
    st.caption(f"No injury reports or snap counts for {league.name} in this app's data.")
elif avail.injuries.empty:
    st.caption("The injury reports couldn't be loaded.")
else:
    for col, team in zip(st.columns(2), (away, home)):
        with col:
            st.markdown(f"**{nm(team)}** · week {report_week} injury report"
                        + (" (before the spoiler line)" if report_week != game_week else ""))
            if reports[team].empty:
                st.caption("Not filed yet: teams file the first one about three days before the game.")
            else:
                # The unit summary up front, the players behind it collapsed:
                # on a phone both teams' full lists ran several screens
                # before the Matchups.
                if not report_units[team].empty:
                    stat_table(style_availability_summary(report_units[team]), hide_index=True)
                with st.expander(f"Injury report ({len(reports[team])} players)", expanded=False,
                                 key=f"_mu_exp_report_{'away' if team == away else 'home'}"):
                    stat_table(style_injury_report(reports[team]), hide_index=True)
            if not avail.snaps.empty:
                st.markdown(f"**{nm(team)}** · lineup vs the season numbers")
                stat_table(style_lineup_groups(lineup_net[team]), hide_index=True)
                if not _off_report(team).empty:
                    with st.expander(f"Not on the report ({len(_off_report(team))} players)",
                                     expanded=False,
                                     key=f"_mu_exp_lineup_{'away' if team == away else 'home'}"):
                        stat_table(style_lineup_change(_off_report(team)), hide_index=True)
    with st.expander("How to read availability", expanded=False, key="_mu_exp_avail_help"):
        st.caption(
        "**Status** is the game status on the final report, the day before the game (Wednesday for "
        "a Thursday game): Out, Doubtful (rarely plays) or Questionable (may play); before it there's "
        "only practice participation. **Snaps** is the player's share of his team's snaps this "
        "season in the phase he plays most (O offense, D defense, ST special teams), **Starter** "
        "his slot on the latest depth chart. **Snaps out** adds up the out-or-doubtful players' "
        "shares of the unit's phase: 1.0 is one full-time player. **Lineup vs the season "
        "numbers** is how far each group is from the players behind the numbers above, in "
        "full-time players: one out now takes away his share of those games' snaps (**Was**; "
        "half, if he missed half of them), one back adds the share he plays when he does "
        "(**Now**) less what he had. Gone counts the report's Out and Doubtful and the roster's "
        "reserve lists, releases and trades (players on injured reserve aren't on the report); "
        f"the table lists what the report doesn't show, {LINEUP_SHOWN:.1f}+ players' worth. "
        f"From {avail.source}; reports as of {avail.as_of or 'the latest build'}.")

# ---------- Formation ----------
# Each offense against the other's defense, from the depth charts with the
# players the week's report or roster rules out replaced by their backups.
if not depth_chart.empty:
    st.subheader("Formation", anchor="formation")
    _before_line = {} if spoiler_week is None else dict(
        chart_note="last pre-line", snaps_note="before the spoiler line",
        snap_games={t: _games.loc[(_games["home_team"] == t) | (_games["away_team"] == t),
                                  "game_id"].unique() for t in (away, home)})
    formation.section(depth_chart, avail, season, away, home, report_week, nm, tints,
                      formation.load_personnel(season), "_mu_form", **_before_line)

# ---------- Matchups ----------
st.subheader("Matchups", anchor="matchups")
_epa = LINEUP_EFFECTS["EPA/play"]
for col, (off, def_) in zip(st.columns(2), ((away, home), (home, away))):
    with col:
        st.markdown(f"**{nm(off)} offense** vs {nm(def_)} defense")
        stat_table(style_matchup_table(matchups[off], off, def_, tints))
st.caption(
    "Each value carries its place among the teams (for a defense, allowing less is better and "
    "forcing more turnovers and sacks is better), colored green = best, red = worst. **Edge** is "
    f"who ranks better and by how many percentile points, tinted {tint_note} "
    f"(\"Even\": within {EDGE_EVEN}). **Proj.** is a guess for this game: the league average plus "
    f"{PROJ_SHRINK:.0%} of the offense's and the defense's distances from it (games have landed "
    "about that far back toward the average). Plays and aDoT are style, so they get no edge."
    + (f" **w/ lineup** moves Proj. ({', '.join(LINEUP_EFFECTS)}) by the players gone from both "
       "lineups (Availability, above), by what such losses have done to games since 2016: about "
       f"{abs(_epa['QB']):.2f} EPA/play less for each full-time QB gone, {abs(_epa['OL']):.2f} for "
       f"each lineman or skill player, and {_epa['Front']:.2f} more for each starter the defense "
       "is missing. Players back aren't counted: they've made no measurable difference."
       if has_lineup else "")
    + (f" {' and '.join(map(nm, no_status))} {'has' if len(no_status) == 1 else 'have'} no game statuses "
       "on the report yet (they come on the final one, the day before the game), so w/ lineup "
       "counts only roster moves." if no_status else ""))

# ---------- Charting ----------
if charting:
    st.subheader("Charting", anchor="charting")
    for col, (off, def_) in zip(st.columns(2), ((away, home), (home, away))):
        with col:
            st.markdown(f"**{nm(off)} offense** vs {nm(def_)} defense")
            stat_table(style_matchup_table(charting[off], off, def_, tints))
    st.caption(
        "Downs only. Under C % (snaps under center, not in the shotgun or pistol) and No-huddle % "
        "per snap come from the play text"
        + (f"; the rest is FTN Data's charting via nflverse (CC-BY-SA 4.0), over the plays "
           f"charted{chart_games}" if ftn else
           f"; FTN's charting (play action, blitzes, catchable throws …) covers the NFL from "
           f"{leagues.CHART_FIRST_SEASON} on") + ". Places, Edge and Proj. as in Matchups. "
        "**Calls** are uncolored and get no edge: their place says how high or low the rate "
        "runs among the teams (\"4th highest\"), not how good it is, and Proj. how often to "
        "expect them in this game."
        + ("" if not ftn else " The "
        "defense makes the call on Blitz % (dropbacks with a blitzer), Rushers (pass rushers per "
        f"dropback) and 8+ Box % (designed runs against {HEAVY_BOX}+ in the box), so there the "
        "offense column is what it has faced; the offense makes the rest (PA % and Screen % per "
        "dropback; Motion %, Under C %, No-huddle % and RPO % per snap), and the "
        "defense column is what it has faced. **PA EPA/play** is per play-action dropback and "
        "**Blitz EPA/play** per dropback against a blitz (for the defense, when it blitzed): set "
        "the offense's against the defense's to see who wins the call. **Catchable %** is throws "
        "charted catchable, of those aimed (no throwaways); **Drop %** drops per catchable ball; "
        "**INT-worthy %** throws that should have been picked, per throw."))

# ---------- Head to head ----------
st.subheader("Head to head", anchor="head-to-head")
side_label = st.segmented_control("Side", list(SIDES), default="Offense", key="_mu_side",
                                  label_visibility="collapsed") or "Offense"
side = SIDES[side_label]
h2h = head_to_head(off_table if side == "posteam" else def_table, away, home, side, rows)
stat_table(style_head_to_head(h2h, away, home, tints))
st.caption(f"{side_label}: each team's value and place. **Δ** is {nm(away)} ({away}) − "
           f"{nm(home)} ({home}) in the stat's "
           f"units (rates in points of percent), tinted for the team that ranks better: "
           f"{tint_note} (none within {EDGE_EVEN} percentile points).")

# ---------- Down and distance ----------
st.subheader("By down and distance", anchor="downs")
sit_view = st.segmented_control("Metric", list(SITUATION_VIEWS), default="Success rate", key="_mu_sit_metric",
                                label_visibility="collapsed") or "Success rate"
for off, def_ in ((away, home), (home, away)):  # stacked: seven columns each
    st.markdown(f"**{nm(off)} offense** vs {nm(def_)} defense · O = offense, D = defense allowed")
    stat_table(style_situational_matchup(situational[off], off, def_, tints, SITUATION_VIEWS[sit_view]))
st.caption(("Success rate (EPA > 0)" if sit_view == "Success rate" else "EPA per play")
           + ", the season's plays in brackets. Early downs are 1st–2nd, late 3rd–4th; "
           "short is 1–3 yards to go, medium 4–6, long 7+. Passes include sacks but not spikes, "
           f"runs leave out kneels. No edge (—) unless both sides have {SITUATION_MIN_PLAYS}+ "
           "plays there.")

# ---------- Key players ----------
st.subheader("Key players", anchor="key-players")
games_max = int(tables["offense"]["Games"].max())
player_min = {k: max(1, round(PLAYER_MIN_PLAYS[k] * games_max * tables["play_share"]))
              for k in PLAYER_MIN_PLAYS}
player_dists = season_player_distributions({k: tables[k] for k in PLAYER_MIN_PLAYS}, player_min)
for col, team in zip(st.columns(2), (away, home)):
    with col:
        st.markdown(f"**{nm(team)}**")
        for kind, n in LEADERS:
            df = tables[kind]
            df = df[df["Team"] == team].drop(columns="Team").head(n) if not df.empty else df
            st.caption("Defense" if kind == "defenders" else kind.capitalize())
            if df.empty:
                st.caption("No data")
            elif kind == "defenders":
                stat_table(style_defense_table(_with_status(df, team, badge=True)), hide_index=True)
            else:
                stat_table(style_player_table(_with_status(df, team, badge=True), kind,
                                              player_dists, player_min[kind]),
                           hide_index=True)
st.caption("Season totals over the same games. SR%, aDOT and EPA/play are colored against the "
           "season's players with enough plays, as on the Player stats page. **Status** is the "
           "player's game status on this week's injury report, where he has one."
           + (f" {draft_note(season)}." if draft_board else ""))

# College rosters (CFBD's), one collapsed expander per team, stacked: seven columns each.
if league is leagues.COLLEGE:
    roster = load_roster(season, (stamp,), names)
    for team in (away, home):
        with st.expander(f"{nm(team)} roster", expanded=False, key=f"_mu_exp_roster_{team}"):
            groups = roster_groups(roster, team)
            if not groups:
                st.caption(f"No {season} roster for {nm(team)} in cfbfastR-data yet.")
                continue
            pick = st.segmented_control("Position", ["All", *groups], default="All",
                                        key=f"_mu_roster_group_{team}",
                                        label_visibility="collapsed") or "All"
            shown = roster_table(roster, team, None if pick not in groups else pick)
            stat_table(with_draft(shown, draft_board, team), hide_index=True, pin="Player")
            st.caption(f"{len(shown)} players · {season} roster from CFBD via cfbfastR-data, by "
                       "position group and jersey number. Yr is the class year, Ht feet and "
                       "inches, Wt pounds." + (f" {draft_note(season)}." if draft_board else ""))

# ---------- How to read this ----------
st.divider()
with st.expander("How to read this", expanded=False, key="_mu_exp_howto"):
    st.markdown(f"""
**Data.** The Team stats page's numbers, over the finished games picked in the sidebar (and
any postseason games played so far); the game previewed hasn't been played. Teams with fewer than
{SEASON_MIN_PLAYS} plays in the selection aren't ranked. Opponent-adjusted (the default here) takes
each team's schedule out, as on the Team stats page.

**Matchups** set one team's offense against the other's defense. Every value is ranked among the
{n_teams} teams and turned into a percentile (100 = best). **Edge** is the offense's percentile less the
defense's: "{away} 30" means the {nm(away)} unit ranks 30 percentile points better than the one it faces.
**Proj.** starts from the league average and adds how far the offense and the defense each sit from
it (the same additive view of offense and defense the opponent adjustment uses), kept at
{PROJ_SHRINK:.0%}: in NFL backtests (`tools/validate_matchup.py`: each regular-season week from week 4
on in 2024 and 2025, from the weeks before it), game results landed a quarter to two thirds of the
way from the average to the full sum. Shrunk, Proj. came closer to the game than the offense's own number or the league
average for EPA/play, pass EPA/play and 1st-down rate in both seasons, and about as close for the
rest. Turnovers and lost possessions, 3rd-down rate, sack rate and the run game carry over least from one game to the
next: an edge there says more about the season than about the game. Power Success % (designed runs on 3rd or 4th and
1–2, the sneaks and the tush push, that earn a first down or score) didn't carry over measurably at all: a team
has two or three such runs a game, so its edge describes the season, not the game. The projected EPA/play margin
picked 58–68% of winners opponent-adjusted (60–67% as played); the betting favorite 63–74%. It
knows nothing of weather, and of injuries only through **w/ lineup**.

**Charting** is mostly FTN Data's charting of every NFL snap (2022 on), via nflverse, published
weekly during the season: what the play-by-play doesn't say, such as play action, the blitz and
whether a throw was catchable. It counts the plays FTN has charted, which can be a game or two
behind the play-by-play. Under C % and No-huddle % come from the play text instead, which marks
the formation, so they cover every game, college's too where the stat crew's text marks it. The calls (how often a team uses play action or blitzes) are style, so
they get no edge; what a team does with them (EPA on play action, against the blitz) does. A
heavy-blitzing defense against an offense that does well against the blitz is the kind of
matchup the table is for. Blitz EPA/play and PA EPA/play rest on fewer plays than EPA/play, so
they're noisier.

**Projected spread** (NFL) is the Season simulation's expected margin for the game: the two
offenses' Proj. against the other defense, in points, with the players gone, last season's ratings
(less and less as games are played) and home field. Unlike the tables it always uses the whole
regular season so far, opponent-adjusted, which is what its weights were fitted on.

**Head to head** compares like with like. Δ is {nm(away)} − {nm(home)}; whether more is better depends on
the stat, so the tint, not the sign, says who's better.

**Down and distance** splits the success rates by down and distance. Small samples are noisy, so
a cell needs {SITUATION_MIN_PLAYS} plays on both sides for an edge.

**Availability** is each team's injury report for the game's week, the NFL's own as nflverse
publishes it, with each listed player's share of his team's snaps this season (PFR's snap counts)
and his slot on the latest depth chart. The season numbers above include the games he played, so a
starter who is out takes some of his unit's strength with him. **Lineup vs the season numbers**
measures that against the players behind the numbers, not against a full-strength team: a starter
out since week 2 has been missing from most of them already, so he takes away little.

**w/ lineup** is what the players gone have done to games before. `tools/validate_injuries.py` set
every opponent-adjusted Proj. from week 4 on, 2016–2025 (4,194 offense-games), against the game, and
fitted the miss on how many full-time players each group was missing: the offense's QB, its line,
its skill players, the defense's front seven and secondary. It doesn't need the replacements' own
numbers (often there are none): an effect is how far results moved, on average, with a group that
short, whoever filled in. A starting QB gone has cost his offense about {abs(_epa['QB']):.2f}
EPA/play, each other full-time player about {abs(_epa['OL']):.2f}, and each full-time player a
defense is missing has given the offense about {_epa['Front']:.2f}. Tested a season at a time on
effects fitted on the other seasons, it came closer to the game than Proj. for EPA/play (RMSE
0.1839 → 0.1814; 0.1946 → 0.1828 in the 471 games with a QB change), pass EPA/play (0.2990 →
0.2954) and pass success rate (0.0938 → 0.0927), and the projected EPA/play margin picked 63.1% of
winners instead of 61.5% (the betting favorite: 67.8%). The run game and sack rate didn't move, so
they aren't adjusted.
Players coming back aren't counted either: on their own, they made no measurable difference (a
starting QB back: −0.02 ± 0.03 EPA/play against Proj.). The adjustment is small next to how far
single games stray from any projection.

**Matchup preview.** On request, the matchup tables, down and distance, key players and the injury
reports on this page are sent to the model (Kimi by default; Claude if that's the key set) with
instructions to use only those numbers and reports. It isn't told about news, and it doesn't
predict a score.
""")
