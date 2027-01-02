"""
Football Game Boxscore
----------------------
A spoiler-free way to follow an NFL or college football game on tape delay.

You tell the app:
  1. Which game you're watching
  2. When you started watching (i.e. your personal "kickoff")
The app reveals plays, score, and stats only up to your current viewing point.

This file is the replay page (app.py holds the menu): sidebar, play cursor and sections. Where the games
come from is in leagues.py, the stats in replay_core.py, and table styling,
figures and the time bar in views.py.

Run with:
    pip install -r requirements.txt
    streamlit run app.py
"""

import os
import time

import streamlit as st
import pandas as pd

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import game_summary
import formation
import leagues
import records
import replay_core as core
import scoreboard
import spoilers
import welcome
from replay_core import (
    EXPLOSIVE_RUN_YDS, GAME_SECONDS, LINE_LOWER_IS_BETTER, boxscore, cursor_anchor, cursor_from_anchor, cursor_from_elapsed,
    down_distance, drive_chart, drive_field_spots, explosive_plays, field_pos_label, filter_plays,
    HEAVY_BOX, PLAY_KINDS, CHART_SIDES, chart_rates, chart_view, game_ranks, PLAYER_MIN_PLAYS, TENDENCY_DOWNS, chart_table, has_air_yards, line_play_stats, pass_tendencies, period_label, play_timeline,
    run_tendencies, scoring_timeline, game_over, play_splits, series_success, situation_label, situational_success_rate, situational_table, stat_percentiles, team_stats, top_defenders, top_players, SCRAMBLE_COLS, top_plays, top_plays_wpa, TOP_PLAY_MODES, special_teams_box, kick_log, top_kickers, top_punters, with_class_year, with_draft, wp_crossings,
    FG_RANGE, RUNOFF_SECS, first_downs_to_kick_last, milks_for_kick, HURRY_PLAY_SECS, HURRY_RUNOFF_SECS, HURRY_STOP_SHARE, NET_PUNT, RUN_SECS, SCENARIO_SECS, first_downs_to_kneel, fmt_clock, next_snap, scores_needed,
    clock_stops, plays_left, snap_wp_state, three_and_out, timeouts_left,
    PASS_MARGIN_BINS, PASS_PHASES, PASS_STOP_SHARE, PASS_ZONES, after_three_and_out, pass_phase, pass_rate,
    pass_zones, runoff_secs,
    FG_SHOW_FROM, fg_spots, FOURTH_OPTIONS, FOURTH_TOSS_UP, fourth_down_calls, fourth_down_summary, fourth_down_table, fourth_choice_table, fourth_situations,
    snap_fourth_situation, coach_lean_label, coach_probs, kick_options, coach_table, _zone, last_play,
    coach_picks, coach_pick_label,
    MIX_BOUNDS, MIX_PREDICTABILITY, MIX_PRIOR_PLAYS, MIX_EVEN_Z, MIX_OPEN_WP, MIX_DECIDED_WP, play_mix, play_mix_summary,
    TEAM_STAT_GROUPS, SCORING_OPP_YDS, OPPORTUNITY_RUN_YDS,
    MIDDLE8_SECS, middle8_status, middle8_table, turnover_luck, FUMBLE_RECOVERY_RATE,
    INT_PER_PASS_DEFENSED, TURNOVER_POINTS, usage_table, defense_usage_table, share_hhi,
    USAGE_GLOSSARY,
)
from views import style_middle8_table, style_luck_table, style_usage_table
from views import (draft_note, 
    MATCHUP_TINTS, build_plays_df, call_bar_html, drive_field_figure, hex_or_none, keep_screen_awake,
    mobile_css, momentum_figure, pass_tendency_figure, plays_table, run_tendency_figure, scoreboard_html, smap, style_drive_chart,
    stat_table, style_chart_table, style_defense_table, style_fourth_downs, style_fourth_summary, style_kick_log, style_kicking_table, style_line_table, style_matchup_table, scramble_table, style_player_table,
    style_play_mix, style_play_splits, style_scoring_timeline, style_series_table, style_sr_table, style_stat_table, ticker_html, time_bar_html,
    timeout_pips, EPA_FLOW_VIEWS, epa_flow_figure, wp_area_figure,
)

st.set_page_config(page_title="Football Game Boxscore", layout="wide", page_icon="🏈")


# Charts a swipe scrolls past: no toolbar, and no drag-to-zoom or pan, which
# on a touchscreen would catch the finger scrolling the page. Hover still
# shows the values, and a legend tap still hides a team. The WP chart's
# x-axis stays capped at the cursor either way.
# Auto-advance's choices of seconds between plays.
INTERVALS = [30, 45, 60, 90]

_STATIC_CHART = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


_TIMER_POLL_SECS = 2


def _rerun_every(key: str, secs: float) -> int:
    """Rerun the whole page every `secs` seconds; returns the tick count.

    Pure Python, in place of the streamlit-autorefresh component, whose
    frontend Streamlit Community Cloud now and then failed to load ("trouble
    loading the streamlit_autorefresh.st_autorefresh component"), leaving the
    page without its timer. A fragment polls every `_TIMER_POLL_SECS`; a run of
    it alone, once `secs` have passed since the last tick, is a tick: it counts
    and reruns the app. The run that draws it as part of the page only clears
    the `_drawn` flag, so a click never counts as a tick. Fragment runs can
    queue up behind full runs (the ticker's, the AI polls'), so the clock, not
    the number of runs, decides: no bursts, and a lost run costs one poll.
    """
    drawn, count, at = (f"_timer_{key}_drawn", f"_timer_{key}_ticks",
                        f"_timer_{key}_at")
    st.session_state[drawn] = True
    st.session_state.setdefault(at, time.monotonic())

    def _tick() -> None:
        if st.session_state.pop(drawn, False):
            return
        now = time.monotonic()
        if now - st.session_state.get(at, now) < secs - 0.5:
            return
        st.session_state[at] = now
        st.session_state[count] = st.session_state.get(count, 0) + 1
        st.rerun(scope="app")

    st.fragment(run_every=min(secs, _TIMER_POLL_SECS))(_tick)()
    return st.session_state.get(count, 0)


def _touch_safe(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig.update_layout(dragmode=False)

FULL_GAME = "Full game"


def _setting(name: str) -> str | None:
    """A setting from .streamlit/secrets.toml, else the environment."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml
        pass
    return os.environ.get(name) or None


# ---------- Saved position ----------
# The selection and the play cursor are mirrored into the URL (_save_url()), so
# a phone that loses its session comes back where it was: a tab left in the
# background longer than the server keeps a disconnected session, or a tab the
# browser unloaded and reloads. The URL is read once per session and its values
# only seed the widget defaults, which must stay put for the session: an
# unkeyed widget whose default changes starts over.
if "_url" not in st.session_state:
    st.session_state["_url"] = st.query_params.to_dict()
    st.session_state["_url_restore"] = True
    # A first visit gets the welcome (welcome.py): no setup in the link, no
    # other page opened this session (each one's spoiler picker sets
    # `_spoiler`), and no cookie from an earlier visit.
    if (not {"league", "season", "game"} & set(st.session_state["_url"])
            and "_spoiler" not in st.session_state
            and welcome.COOKIE not in st.context.cookies):
        st.session_state["_welcome"] = "first"
_url = st.session_state["_url"]


def _url_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return min(max(int(_url[name]), lo), hi)
    except (KeyError, ValueError):
        return default


# The Spoiler shield's switches, saved in the URL as `hide` (a comma list,
# "none" when all are off). Without one the ticker starts hidden: other games'
# finals spoil the ones a viewer has recorded too.
SHIELDS = ("wp", "desc", "leaders", "ticker", "blur")
_shielded = set(_url.get("hide", "ticker").split(","))


def _url_anchor(name: str) -> tuple[float, int]:
    """A cursor_anchor() saved as "elapsed:rank"; KeyError/ValueError if absent."""
    e, rank = _url[name].split(":")
    return (float(e), int(rank))


def _full_game_toggled() -> None:
    """Checking Full game doesn't take effect yet: it's unchecked again and the
    confirmation below opens. Unchecking goes back to the replay at once."""
    if st.session_state["_v_full"]:
        st.session_state["_v_full"] = False
        st.session_state["_full_ask"] = True


@st.dialog("📊 Show the full game?")
def _confirm_full_game() -> None:
    """Confirm Full game. Yes is recorded in `_full_confirmed`, which the next
    run copies onto the checkbox's key before it's drawn."""
    st.write("This unlocks **every play**: the final score, the win probability "
             "curve and every stat. Use it for a game you've already watched, or "
             "don't mind having spoiled.")
    st.caption("Uncheck **Full game** in the sidebar any time to go back to the "
               "spoiler-free replay.")
    yes, no = st.columns(2)
    if yes.button("Show full game", type="primary", use_container_width=True):
        st.session_state["_full_confirmed"] = True
        st.rerun()
    if no.button("Keep it hidden", use_container_width=True):
        st.rerun()


# ---------- UI ----------
with st.sidebar:
    st.header("Setup")
    _league_names = list(leagues.LEAGUES)
    league_name = st.radio("League", _league_names, horizontal=True,
                           index=_league_names.index(_url["league"])
                           if _url.get("league") in _league_names else 0)
    league = leagues.LEAGUES[league_name]

mobile_css()
# Placeholders: drawn as the replay's here, rewritten once the game turns out
# to be live (`live_open`, below), since the game isn't known yet.
with st.container(key="page_head"):
    _head_title, _head_tagline = st.empty(), st.empty()
    # Written here, not read from league.title: a change in leagues.py makes
    # GitHub Actions rebuild the whole season store.
    _head_title.title("🏈 NFL Game Boxscore" if league is leagues.NFL else "🏈 College Football Game Boxscore")
    _head_tagline.caption("Spoiler-free boxscore that unlocks as your broadcast progresses.")

with st.sidebar:
    season = int(st.number_input("Season", min_value=league.first_season,
                                 max_value=2026, step=1,
                                 value=_url_int("season", 2026, league.first_season, 2026)))

# The welcome asks how the app will be used and sets it up. On a first visit
# nothing is loaded behind it yet; reopened from the sidebar ("again") the page
# stays drawn behind it. Kept open on every run until it's answered or closed.
# Once shown, the browser keeps a cookie, so a later visit with a bare link
# skips it (set here: an answer can go straight to another page).
if st.session_state.get("_welcome"):
    if welcome.COOKIE not in st.context.cookies:
        with st.sidebar:
            welcome.remember()
    welcome.show(_url, season)
    if st.session_state["_welcome"] == "first":
        st.stop()

with st.sidebar:
    stamp = league.stamp()
    with st.spinner("Loading play-by-play..."):
        try:
            games = league.games(season, stamp)
        except leagues.GameLoadError as e:
            st.error(str(e))
            st.stop()
    if games.empty:
        st.warning(f"No games found for the {season} season yet.")
        st.stop()
    # The spoiler line: no week after it is listed (the game on screen stays).
    spoiler_week = spoilers.picker(league, season, stamp, "replay")
    if spoiler_week is not None:
        games = games[(spoilers.game_weeks(league, games) <= spoiler_week)
                      | (games["game_id"] == st.session_state.get("_game_id", _url.get("game")))]
    if league.has_weather:
        # Snow, rain, cold, heat, wind or a roof: narrows the Week and Game boxes.
        weather = st.multiselect(
            "Weather", list(core.WEATHER), format_func=core.WEATHER.get, placeholder="Any",
            key="_weather_pick",
            help="Games played in any of the picked conditions, from nflverse's roof, kickoff "
                 "temperature and wind and the gamebook's weather line. Live games have no "
                 "rain or snow yet.")
        if weather:
            games = games[games[list(weather)].any(axis=1)]
            if games.empty:
                st.warning("No games this season in that weather.")
                st.stop()
    week_labels = list(dict.fromkeys(games["week_label"]))
    # Default to the week and game last on screen (from the URL on a new
    # session). A game's label changes when it goes from live to official,
    # which starts the Game box over, so it reselects the game by id.
    _last_game = st.session_state.get("_game_id", _url.get("game"))
    _last_row = games[games["game_id"] == _last_game]
    week = st.selectbox("Week", week_labels,
                        index=week_labels.index(_last_row["week_label"].iloc[0])
                        if not _last_row.empty else len(week_labels) - 1)
    games = games[games["week_label"] == week]
    if league.group_label:
        # College has 50+ games a Saturday: narrow by conference.
        groups = sorted({g for gs in games["groups"] for g in gs if isinstance(g, str) and g})
        group = st.selectbox(league.group_label, ["All"] + groups)
        if group != "All":
            games = games[games["groups"].apply(lambda gs: group in gs)]
    _game_ids = games["game_id"].tolist()
    game_label = st.selectbox("Game", games["label"].tolist(),
                              index=_game_ids.index(_last_game)
                              if _last_game in _game_ids else 0)
    game_row = games.loc[games["label"] == game_label].iloc[0]
    game_id = game_row["game_id"]
    st.session_state["_game_id"] = game_id
    source = game_row["source"]

    try:
        loaded = league.load_game(game_row, season, stamp)
    except leagues.GameLoadError as e:
        st.error(str(e))
        st.stop()
    pbp_game, live_state = loaded.pbp, loaded.live_state
    for note in loaded.notes:
        st.caption(note)
    if loaded.warning:
        st.warning(loaded.warning)
    if pbp_game.empty:
        st.info("This game hasn't started yet — no plays to show.")
        st.stop()
    home = pbp_game["home_team"].iloc[0]
    away = pbp_game["away_team"].iloc[0]
    timeline = play_timeline(pbp_game)
    last_idx = len(pbp_game) - 1
    team_colors, team_logos, team_nicks = league.team_meta(season, stamp)
    # Names where there's room (scoreboard, boxscore); other tables keep abbreviations.
    _names = league.team_names(season, stamp)

    st.divider()
    st.subheader("Your viewing")

    # Watching the game as it airs: follow the feed instead of a typed clock.
    # Plays are revealed only once they've sat in the feed for `live_delay`
    # seconds, so a stream that runs behind ESPN never shows a play first.
    # Follow live, its delay and Auto-advance are drawn in the Playback
    # popover under the time bar (`_playback()`), where they're at hand on a
    # phone, but the cursor needs them before that: they're read here from
    # their keys, with the URL's values until the popover has drawn them.
    live_open = source == "live" and live_state != "post"
    if live_open:  # a game still being played: say so in the tagline; the title stays the same
        _head_tagline.caption("Spoiler-free: plays unlock as your broadcast airs them.")
    # Full game: the whole game at once, for analysis of a game already seen.
    # Its own checkbox at the top so it's easy to find; turning it on asks
    # first (_confirm_full_game()), since it shows the final score. A session
    # restored from a URL saved in Full game starts in it without asking.
    if "_full_confirmed" in st.session_state:
        st.session_state["_v_full"] = st.session_state.pop("_full_confirmed")
    elif "_v_full" not in st.session_state:
        st.session_state["_v_full"] = _url.get("q") == FULL_GAME
    st.checkbox("📊 Full game (shows the final score)", key="_v_full",
                on_change=_full_game_toggled,
                help="Unlock every play at once, to look at the boxscore and stats of a "
                     "game you've already watched. Uncheck to replay it spoiler-free.")
    full_game = st.session_state["_v_full"]
    if full_game:
        st.caption("Every play is unlocked: the final score and all the stats, plus each "
                   "team's rank for the game's charting (Blitz %, Under C %, …) in Teams → "
                   "Charting. Uncheck to replay the game spoiler-free.")
    follow_live = (not full_game and live_open
                   and st.session_state.get("_v_follow", _url.get("follow") == "1"))
    live_delay = st.session_state.get("_v_delay", _url_int("delay", 45, 0, 180)) if follow_live else 0

    if full_game:
        qtr_pick, clock_str = FULL_GAME, "0:00"
    elif follow_live:
        st.caption("Following the live feed. Scrub back any time — you'll stay "
                   "where you are until you catch up.")
        qtr_pick, clock_str = "Q1", "15:00"
    else:
        st.caption("Set roughly where you are with the game clock, then sync exactly "
                   "with the time bar.")
        # The game clock counts DOWN within each quarter from 15:00 to 0:00.
        _qtrs = ["Q1", "Q2", "Q3", "Q4", "OT"]

        def _quarter_changed():
            # A new quarter starts at 15:00: keeping the old clock (Q1 3:00 →
            # Q2 3:00) would jump past most of the new quarter and spoil it.
            st.session_state["_v_clock"] = "15:00"
            _url["clock"] = "15:00"

        qtr_pick = st.selectbox("Quarter", _qtrs,
                                index=_qtrs.index(_url["q"]) if _url.get("q") in _qtrs else 0,
                                on_change=_quarter_changed)
        if league.untimed_ot and qtr_pick == "OT":
            st.caption("Overtime has no clock here: you start at the end of "
                       "regulation. Step through it with ▶ Next play.")
            clock_str = "15:00"
        else:
            # Keyed so a quarter change can reset it; seeded from the URL (or
            # 15:00) whenever it isn't in the session yet.
            if "_v_clock" not in st.session_state:
                st.session_state["_v_clock"] = _url.get("clock", "15:00")
            clock_str = st.text_input("Game clock remaining (MM:SS)", key="_v_clock",
                                      help="Time left on the in-quarter clock, e.g. 7:32")
    try:
        mm, ss = clock_str.strip().split(":")
        remaining_in_qtr = int(mm) * 60 + int(ss)
        assert 0 <= remaining_in_qtr <= 15 * 60
    except Exception:
        st.warning("Use MM:SS format, e.g. 7:32. Defaulting to 15:00.")
        remaining_in_qtr = 15 * 60

    qtr_idx = {"Q1": 1, "Q2": 2, "Q3": 3, "Q4": 4, "OT": 5, FULL_GAME: 5}[qtr_pick]
    # Game seconds elapsed = full quarters completed * 900 + (900 - remaining)
    # OT in pbp is qtr=5; treat it as starting after Q4 ends.
    completed_qtrs = qtr_idx - 1
    baseline_elapsed = float(completed_qtrs * 900 + (900 - remaining_in_qtr))
    auto = not follow_live and not full_game and st.session_state.get("_v_auto", _url.get("auto") == "1")
    _every = _url_int("every", 30, 30, 90)
    refresh_interval = st.session_state.get("_v_every", _every if _every in INTERVALS else 30)
    if not full_game:
        st.caption("Follow live and Auto-advance: **Playback**, under the step buttons.")
    auto_tick = 0
    if follow_live:
        # Fast enough that the delay above is honoured to within ~10s.
        _rerun_every("live_follow", 10)
    elif auto:
        # The timer's tick count: a play is revealed only when it changes (see
        # the play cursor below), not on every rerun.
        auto_tick = _rerun_every("autorefresh", refresh_interval)
    elif source == "live" and live_state != "post":
        # Keep pulling new plays in. This only makes them available to the
        # ▶ buttons — it never moves the cursor or unlocks anything.
        _rerun_every("live_refresh", 30)
    awake = st.checkbox("Keep screen awake", value=True,
                        help="Stops your phone from dimming or locking while this "
                             "page is open. Needs HTTPS and a recent browser "
                             "(iOS 16.4+, Android Chrome).")
    keep_screen_awake(awake)

    st.divider()
    st.subheader("🙈 Spoiler shield")
    safety_margin = st.slider(
        "Stay this many seconds *behind* my entered position",
        min_value=0, max_value=120, value=_url_int("margin", 15, 0, 120), step=5,
        help="Buffer against accidentally revealing the next play. "
             "15s is enough to absorb small clock drift.",
    )
    hide_wp = st.checkbox("Hide win probability chart", value="wp" in _shielded,
                          help="The WP curve telegraphs upcoming swings.")
    hide_descriptions = st.checkbox("Hide play descriptions", value="desc" in _shielded,
                                    help="Show yards/EPA only — descriptions can foreshadow what's about to happen on screen.")
    hide_leaders = st.checkbox("Hide player leaders", value="leaders" in _shielded,
                               help="A QB suddenly at 4 TDs hints something just happened.")
    if spoiler_week is None:
        hide_ticker = st.checkbox("Hide other games' scores", value="ticker" in _shielded,
                                  help="The ticker of the league's other live games above the "
                                       "score, with recent finals. The game you're watching is "
                                       "never in it. Hidden unless you turn it on.")
    else:  # the ticker's games are the latest ones, past the line
        hide_ticker = st.checkbox("Hide other games' scores", value=True, disabled=True,
                                  help="Always hidden while Hide results from is set.")
    blur_until_ready = st.checkbox("Blur everything until I click 'Reveal'",
                                   value="blur" in _shielded)
    st.caption("These settings are kept in the page's link: bookmark it to keep them.")
    st.button("👋 Show the welcome again", type="tertiary",
              on_click=lambda: st.session_state.update(_welcome="again"),
              help="How do you want to use the app? Pick again and it's set up for you.")

# Full game was just checked: confirm before revealing anything (the checkbox
# stays off until then, so this run still shows the replay).
_full_asking = st.session_state.pop("_full_ask", False)
if _full_asking:
    _confirm_full_game()

# ---------- Play cursor ----------
# The cursor is the single source of truth for viewing position. A play index is
# exact where a game-seconds scalar is not: plays sharing one clock value (a
# penalty, a timeout, two snaps inside a second) become individually addressable,
# and overtime steps one play at a time. OT is the worst case for a clock filter,
# because its clock restarts inside the regulation range — every OT play looks
# *earlier* than the end of Q4, so a game-seconds threshold unlocks the entire
# overtime period at once. The clock inputs only seed the cursor.
#   _cursor_idx  the play you're currently on
#   _cursor_max  furthest play unlocked; this is the spoiler gate
#   _cursor_key  when the clock inputs change, re-seed both from the baseline
#   _cursor_frame / _cursor_anchor  when the frame under the cursor changes
#                (live plays arrive, or live → official switch), carry the
#                position over by game time instead of by index
baseline_cursor = cursor_from_elapsed(timeline, max(float(baseline_elapsed) - float(safety_margin), 0.0))
baseline_cursor = last_idx if full_game else min(baseline_cursor, last_idx)

# Full game re-seeds as live plays arrive, so it keeps showing all of them.
_seed_key = (game_id, qtr_pick, clock_str, safety_margin, last_idx if full_game else None)
# A new session for a game in the URL picks up its saved cursor. The anchors
# are by game time, so they hold however many live plays arrived meanwhile,
# or after the switch from live to official, as in the frame change below.
if st.session_state.pop("_url_restore", False) and _url.get("game") == game_id:
    try:
        _r_anchor = (_url_anchor("at"), _url_anchor("max"))
    except (KeyError, ValueError):
        _r_anchor = None
    if _r_anchor:
        st.session_state["_cursor_key"] = _seed_key
        st.session_state["_cursor_frame"] = None  # carry the anchors over below
        st.session_state["_cursor_anchor"] = _r_anchor
        if follow_live:
            # When the plays past the saved edge arrived isn't known: start
            # their delay now rather than count them as aired, and don't jump
            # to the edge as switching Follow live on does.
            _r_max = cursor_from_anchor(timeline, _r_anchor[1])
            st.session_state.setdefault("_live_seen", {})[game_id] = (
                [0.0] * (_r_max + 1) + [time.time()] * (last_idx - _r_max))
            st.session_state["_live_follow_on"] = game_id
if st.session_state.get("_cursor_key") != _seed_key:
    st.session_state["_cursor_key"] = _seed_key
    st.session_state["_cursor_max"] = baseline_cursor
    st.session_state["_cursor_idx"] = baseline_cursor
elif (st.session_state.get("_cursor_frame") != (game_id, source, len(pbp_game))
        and "_cursor_anchor" in st.session_state):
    _a_idx, _a_max = st.session_state["_cursor_anchor"]
    st.session_state["_cursor_max"] = cursor_from_anchor(timeline, _a_max)
    st.session_state["_cursor_idx"] = min(cursor_from_anchor(timeline, _a_idx),
                                          st.session_state["_cursor_max"])
st.session_state["_cursor_frame"] = (game_id, source, len(pbp_game))

cursor_max = max(min(int(st.session_state["_cursor_max"]), last_idx), -1)
cursor_idx = max(min(int(st.session_state["_cursor_idx"]), cursor_max), -1)

# Follow live: unlock every play that has been in the feed for `live_delay`
# seconds. `_live_seen[game_id]` is the wall time each play position first
# showed up. Plays already there when you start following count as aired, all
# but the newest, which waits out the delay like any play arriving later.
_just_followed = follow_live and st.session_state.get("_live_follow_on") != game_id
st.session_state["_live_follow_on"] = game_id if follow_live else None
if follow_live:
    _now = time.time()
    _seen = st.session_state.setdefault("_live_seen", {})
    _ts = _seen.get(game_id)
    if _ts is None:
        _ts = [0.0] * last_idx + [_now]
    else:
        # ESPN can drop a play on revision; positions past the end are forgotten.
        _ts = _ts[: last_idx + 1] + [_now] * (last_idx + 1 - len(_ts))
    _seen[game_id] = _ts
    _aired = [i for i, t in enumerate(_ts) if t <= _now - live_delay]
    _live_target = _aired[-1] if _aired else -1
    if _live_target > cursor_max:
        # Carry the view along only if it was already at the edge, as auto-advance
        # does, so a replayed drive isn't yanked away mid-scrub.
        if cursor_idx >= cursor_max:
            cursor_idx = _live_target
        cursor_max = _live_target
    if _just_followed:
        cursor_idx = cursor_max

# Auto-advance: one play per refresh tick, here before anything is drawn, so
# the play shows on the tick that unlocked it. Only a tick advances: any other
# rerun (a click, a fragment's st.rerun(), the first run of a session restored
# from the URL) leaves the count where it was, so it can't reveal a play early.
_new_tick = auto and auto_tick != st.session_state.get("_auto_tick", 0)
st.session_state["_auto_tick"] = auto_tick
if _new_tick and cursor_max < last_idx:
    # Carry the view along only if it was already at the edge, so a replayed
    # drive isn't yanked away mid-scrub.
    if cursor_idx >= cursor_max:
        cursor_idx = cursor_max + 1
    cursor_max += 1
st.session_state["_cursor_max"] = cursor_max
st.session_state["_cursor_idx"] = cursor_idx
st.session_state["_cursor_anchor"] = (cursor_anchor(timeline, cursor_idx),
                                      cursor_anchor(timeline, cursor_max))

# ---------- Areas ----------
# The sections, grouped by what they answer, one area at a time: the dock's
# switcher picks it and only that area is built. Players isn't offered with
# Hide player leaders. A new session starts in the URL's area.
AREAS = {"Game": ":material/scoreboard:", "Plays": ":material/format_list_bulleted:",
         "Flow": ":material/show_chart:", "Teams": ":material/groups:",
         "Players": ":material/person:", "AI": ":material/auto_awesome:"}
_areas = [a for a in AREAS if not (a == "Players" and hide_leaders)]
if st.session_state.get("_area") not in _areas:
    st.session_state["_area"] = _url.get("area") if _url.get("area") in _areas else _areas[0]


def _save_url() -> None:
    """Write the selection and the cursor anchors to the URL (see "Saved
    position" at the top). Only when they change: each write reaches the
    browser."""
    params = {"league": league_name, "season": str(season), "game": str(game_id),
              "margin": str(safety_margin), "area": st.session_state["_area"]}
    _on = (hide_wp, hide_descriptions, hide_leaders, hide_ticker, blur_until_ready)
    params["hide"] = ",".join(n for n, on in zip(SHIELDS, _on) if on) or "none"
    if spoiler_week is not None:
        params["upto"] = str(spoiler_week)
    if follow_live:
        params |= {"follow": "1", "delay": str(live_delay)}
    else:
        params |= {"q": qtr_pick, "clock": clock_str}
        if auto:
            params |= {"auto": "1", "every": str(refresh_interval)}
    for name, (e, rank) in zip(("at", "max"), st.session_state["_cursor_anchor"]):
        params[name] = f"{e!r}:{rank}"
    if st.query_params.to_dict() != params:
        st.query_params.from_dict(params)


_save_url()

revealed = pbp_game.iloc[: cursor_idx + 1].copy()
# Player-leader columns this game's data can't fill (e.g. tackles in older
# college games), dropped rather than shown as zeros.
missing_stats = league.missing_stats(revealed)
# College rosters' class years (Fr … Sr) for the leaders tables; empty for the NFL.
class_years = league.class_years(season, stamp)
# Next year's NFL draft boards (college): the leaders tables' Draft / Mock.
draft_board = league.draft_board(season, stamp)
# Line play's QB Hit % drops out where the data has no QB hits (college).
_line_drop = frozenset({"QB Hit %"}) if "QB Hits" in missing_stats else frozenset()
# elapsed_s is still derived because the win probability chart caps its x-axis
# with it; nothing filters on it any more.
elapsed_s = float(timeline.iloc[cursor_idx]) if cursor_idx >= 0 else 0.0

# Header summary (no future info)
qtr_now = int(revealed["qtr"].iloc[-1]) if not revealed.empty else 1
game_clock = "—"
if not revealed.empty and pd.notna(revealed["time"].iloc[-1]):
    game_clock = str(revealed["time"].iloc[-1])

if not revealed.empty:
    _last = revealed.iloc[-1]
    home_score = int(_last["total_home_score"] or 0)
    away_score = int(_last["total_away_score"] or 0)
else:
    home_score = away_score = 0

# Each team's record (college: and in conference games) from the schedule's
# games before this one, so nothing past it shows; once the revealed plays
# reach the final whistle, with this game too, from the score on the screen.
# Shown under the team names in the scoreboard line.
_final = game_over(revealed)
_results = records.game_results(league.key, season, stamp)
_records = records.team_records(
    _results, game_id, away, home,
    final=records.final_margins(away, home, away_score, home_score) if _final else None)
_record_tip = records.record_note(_results, game_id, _final) if _records else ""


# ---------- Other games ticker ----------
# The league's other games from ESPN's scoreboard, ESPN-ticker style, while any
# of them is on: score, clock, who has the ball and where. The game being
# watched is never in it (its live score would spoil it). A fragment, so it
# keeps itself current on a replay too, where nothing else reruns the page,
# without rerunning the page; fast only while a game is on or about to start.
_TICKER_SECS, _TICKER_IDLE_SECS = 30, 300
_ticker_every = None
if not hide_ticker:
    _ticker_every = (_TICKER_SECS if scoreboard.busy(league.ticker(game_row), pd.Timestamp.now(tz="UTC"))
                     else _TICKER_IDLE_SECS)


@st.fragment(run_every=_ticker_every)
def _ticker() -> None:
    others = league.ticker(game_row)
    if any(g.state == "in" for g in others):
        st.markdown(ticker_html(others), unsafe_allow_html=True)


if not hide_ticker:
    _ticker()

def _move_cursor(idx: int, unlock: bool = False) -> None:
    """Move the cursor and rerun. Only `unlock` raises the ceiling — advancing the
    reveal is always an explicit act, never a side effect of scrubbing."""
    idx = max(min(int(idx), last_idx), -1)
    st.session_state["_cursor_idx"] = idx
    if unlock:
        st.session_state["_cursor_max"] = max(int(st.session_state["_cursor_max"]), idx)
    st.session_state["_cursor_anchor"] = (
        cursor_anchor(timeline, idx),
        cursor_anchor(timeline, int(st.session_state["_cursor_max"])))
    st.rerun()


def _drive_end(cur: int) -> int:
    """Last play of the drive that the play after `cur` belongs to."""
    nxt = min(cur + 1, last_idx)
    drv = pbp_game["drive"]
    d = drv.iloc[nxt]
    if pd.isna(d):
        return nxt
    j = nxt
    while j < last_idx and drv.iloc[j + 1] == d:
        j += 1
    return j

# How far the ▶ buttons may go on a game still being played:
# - Follow live: only to what has aired (`cursor_max`). Past it are plays the
#   delay is holding back, and a tap would show them early.
# - Otherwise ▶▶ Next drive waits for the drive to end. The feed's last drive
#   is still going, so its "end" would be ESPN's newest play, maybe several
#   plays past the broadcast. ▶ Next play still steps one play at a time.
_step_max = cursor_max if follow_live else last_idx
_drive_to = min(_drive_end(cursor_idx), _step_max) if cursor_idx < _step_max else cursor_idx
_drive_open = (source == "live" and live_state != "post" and not follow_live
               and _drive_to == last_idx)

# ---------- The dock ----------
# The scoreboard, the time bar, the step buttons and the area switcher, in one
# block that sticks under Streamlit's header while the page scrolls
# (views._MOBILE_CSS), so moving through the game is a tap away from anywhere
# on the page. On a phone its two columns stack: the score and the time bar,
# then the buttons (icons alone) and the areas.
# The next snap, estimated from the last revealed play only (next_snap(), never
# the row after it): who has the ball next in the scoreboard, and Game
# management's estimates.
_snap = next_snap(revealed, league.clock)
_status = (f"Final{'/' + period_label(qtr_now) if qtr_now >= 5 else ''}" if _final
           # The last revealed row closes a period (END QUARTER n, END OVERTIME n).
           else ("Halftime" if qtr_now == 2 else f"End {period_label(qtr_now)}")
           if not revealed.empty and str(revealed["desc"].iloc[-1]).upper().startswith("END ")
           # College overtime has no clock to show.
           else period_label(qtr_now) + ("" if qtr_now >= 5 and game_clock == "—" else " · " + game_clock))
_bar_fill = "#4c78a8"
_in_ot = False
if cursor_idx >= 0:
    _cur_row = pbp_game.iloc[cursor_idx]
    _bar_fill = (hex_or_none(team_colors.get(_cur_row["posteam"]))
                 or hex_or_none(team_colors.get(home))
                 or _bar_fill)
    _in_ot = pd.notna(_cur_row["qtr"]) and int(_cur_row["qtr"]) >= 5
with st.container(key="dock"):
    _d_score, _d_ctrl = st.columns([1, 1.4], vertical_alignment="center")
    with _d_score:
        st.markdown(scoreboard_html(away, home, away_score, home_score, _names, team_logos,
                                    {t: records.record_line(r) for t, r in _records.items()},
                                    _record_tip, _status,
                                    ball=_snap.posteam if _snap is not None and not _final else None),
                    unsafe_allow_html=True)
        st.markdown(time_bar_html(elapsed_s / 3600.0, _bar_fill, _in_ot), unsafe_allow_html=True)
    with _d_ctrl:
        # One row on a phone too (wrap=False), where mobile_css() shows the icons
        # alone. The icons are the glyphs the captions and help texts name.
        with st.container(key="stepbar"):
            _b1, _b2, _b3, _b4, _b5 = st.columns(5, wrap=False)
        if _b1.button("Start", icon=":material/skip_previous:", key="bar_start", width='stretch',
                      disabled=cursor_idx <= 0):
            _move_cursor(0)
        if _b2.button("Prev", icon=":material/arrow_left:", key="bar_prev", width='stretch',
                      disabled=cursor_idx <= 0):
            _move_cursor(cursor_idx - 1)
        if _b3.button("Next play", icon=":material/play_arrow:", key="bar_next", width='stretch',
                      disabled=cursor_idx >= _step_max):
            _move_cursor(cursor_idx + 1, unlock=True)
        if _b4.button("Next drive", icon=":material/fast_forward:", key="bar_drive", width='stretch',
                      disabled=cursor_idx >= _step_max or _drive_open,
                      help="This drive is still being played: step through it with ▶ Next play."
                           if _drive_open else None):
            _move_cursor(_drive_to, unlock=True)
        if _b5.button("Catch up", icon=":material/skip_next:", key="bar_catchup", width='stretch',
                      disabled=cursor_idx >= cursor_max):
            _move_cursor(cursor_max)
        st.segmented_control("Area", _areas, key="_area", required=True,
                             format_func=lambda a: f"{AREAS[a]} {a}",
                             label_visibility="collapsed", width="stretch")

# max_value is the spoiler gate: the slider physically cannot reach a play you
# haven't unlocked, so scrubbing is free but advancing needs a button.
if cursor_max >= 1:
    # 1-based so the slider's endpoints read the same as the caption's "play N".
    _pick = st.slider("Scrub within unlocked plays",
                      min_value=1, max_value=cursor_max + 1,
                      value=max(cursor_idx, 0) + 1,
                      help="Drag back to review a play you've already seen. To reveal "
                           "the next one, use ▶ Next play — the slider can't run ahead "
                           "of the broadcast.")
    if _pick - 1 != cursor_idx:
        _move_cursor(_pick - 1)

if cursor_idx >= 0:
    _r = pbp_game.iloc[cursor_idx]
    _q = int(_r["qtr"]) if pd.notna(_r["qtr"]) else 0
    _bits = [period_label(_q) if _q >= 1 else "—"]
    if pd.notna(_r["time"]):
        _bits.append(str(_r["time"]))
    _dd, _fp = down_distance(_r), field_pos_label(_r)
    if _dd and _fp:
        _bits.append(f"{_dd} at {_fp}")
    elif _dd or _fp:
        _bits.append(_dd or _fp)
    # "of N unlocked", never "of N total" — the play count alone would leak
    # whether the game ran long.
    _bits.append(f"play {cursor_idx + 1} of {cursor_max + 1} unlocked")
    if _q <= 4:  # overtime's place on the timeline isn't real game minutes
        _bits.append(f"⏱ {elapsed_s / 60:.1f} game min "
                     f"(≈ {elapsed_s / GAME_SECONDS * league.broadcast_minutes:.0f} broadcast min)")
    _position = " · ".join(_bits)
else:
    _position = ("Kickoff — nothing revealed yet. "
                 + ("Plays show up here as they air." if follow_live
                    else "Press **▶ Next play** to begin."))

def _playback() -> None:
    """Follow live (and its delay) or Auto-advance (and its interval), next to
    the controls they drive. Drawn before the reveal gate, which can stop the
    script: a keyed widget not drawn in a run loses its value."""
    label = (f"Live · {live_delay}s behind" if follow_live
             else f"Auto-advance · every {refresh_interval}s" if auto else "Playback")
    with st.popover(label, icon=":material/tune:"):
        if live_open:
            st.toggle("🔴 Follow live", value=_url.get("follow") == "1", key="_v_follow",
                      help="Keep up with the game as it airs. New plays appear on their own, "
                           "each held back by the delay below so the feed can't run ahead "
                           "of your TV or stream.")
            if follow_live:
                st.slider("Hold each new play back (seconds)", min_value=0, max_value=180,
                          value=_url_int("delay", 45, 0, 180), step=5, key="_v_delay",
                          help="How far your broadcast runs behind ESPN's play feed. Cable "
                               "is usually close to live; streaming apps often run 30–90s "
                               "behind.")
                return
        st.checkbox("Auto-advance play by play", value=_url.get("auto") == "1", key="_v_auto",
                    help="Unlocks the next play on a timer, as if it just aired.")
        if auto:
            st.selectbox("Every", INTERVALS, index=INTERVALS.index(refresh_interval),
                         format_func=lambda x: f"{x}s", key="_v_every")


@st.dialog("🔴 This game is live")
def _ask_follow_live() -> None:
    """Offer Follow live once per game when a live game is opened. Yes switches
    the Playback popover's toggle on (and sets its delay); either answer, or
    closing the box, leaves the choice to the popover from then on."""
    st.write("Follow it as it airs? New plays appear on their own, each held back "
             "so the feed can't run ahead of your TV or stream.")
    delay = st.slider("Your broadcast runs behind the feed by (seconds)",
                      min_value=0, max_value=180, value=_url_int("delay", 45, 0, 180),
                      step=5, help="Cable is usually close to live; streaming apps "
                                   "often run 30–90s behind.")
    st.caption("You can change this any time under **Playback**, below the step buttons.")
    yes, no = st.columns(2)
    if yes.button("Follow live", type="primary", use_container_width=True):
        # The toggle's own key; the delay slider isn't drawn until Follow live is
        # on, so its default (the URL's value) is what it starts from.
        st.session_state["_v_follow"] = True
        st.session_state.pop("_v_delay", None)
        _url["delay"] = str(delay)
        st.rerun()
    if no.button("Not now", use_container_width=True):
        st.rerun()


# Asked once per game and session; not on a session restored from a URL that
# already names this game (it was answered there), nor when it's already on.
_asked = st.session_state.setdefault("_live_asked", set())
if (live_open and not follow_live and not full_game and not _full_asking
        and not st.session_state.get("_welcome") and game_id not in _asked):
    _asked.add(game_id)
    if _url.get("game") != game_id:
        _ask_follow_live()

# Where the cursor is, with Playback beside it (under it on a narrow phone).
with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    st.caption(_position)
    if not full_game:
        _playback()

# ---------- Reveal gate ----------
if blur_until_ready:
    if "revealed_ok" not in st.session_state:
        st.session_state.revealed_ok = False
    if not st.session_state.revealed_ok:
        st.warning("Content is hidden. Click below when you've caught up on the broadcast and are ready to see the current state.")
        if st.button("👁 Reveal current state"):
            st.session_state.revealed_ok = True
            st.rerun()
        st.stop()
    if st.button("🙈 Re-hide (next scrub)"):
        st.session_state.revealed_ok = False
        st.rerun()

# The Charting table and its notes (the Teams area's Charting tab).
def _charting_block(ranks: bool = False):
    """The Charting table and its notes (here under the Boxscore in Full game,
    else in the Charting section), from the side the Offense / Defense control
    picks: an offense's calls, the blitzes and boxes it faced and its results,
    or a defense's calls, what it faced and what it allowed."""
    _chart = chart_table(revealed, home, away)
    if _chart.empty:
        st.caption("No snaps yet.")
        return
    _side = st.segmented_control("Side", list(CHART_SIDES), default="Offense", key="_chart_side",
                                 label_visibility="collapsed", persist_state="page") or "Offense"
    _defense = _side == "Defense"
    _own = None
    if ranks:
        # Each team's rank among its own games this season (finished games
        # published so far); blank for a game that isn't one of them yet.
        try:
            _rates = chart_rates(leagues.season_chart_games(
                league, season, stamp, (1, 99), "Both")["defteam" if _defense else "posteam"])
            _own = {t: game_ranks(_rates, game_id, t, defense=_defense) for t in (away, home)}
        except Exception:  # season not published yet: no ranks
            _own = {}
    stat_table(style_chart_table(chart_view(_chart, home, away, _side),
                                 leagues.chart_baselines(league, season), ranks=_own, side=_side))
    _over = "the whole game" if ranks else "the snaps shown so far"
    st.caption(
        (f"Each team's defense over {_over}, downs only: its own calls first (Blitz %, Rushers, "
         "8+ Box %), then the offense's calls it faced, then what it allowed (green = good for "
         "the defense)." if _defense else
         f"Each team's offense over {_over}, downs only: its own calls first, then the defense's "
         "calls it faced (Blitz %, Rushers, 8+ Box %), then its results.")
        + (" Rank: this game among the team's own games this season, in the published data "
           "(1 = best; for the calls, 1 = highest)." if ranks else ""))
    with st.expander("How to read charting", expanded=False):
        st.caption(
            "Under C % (snaps under center, not in the shotgun or pistol) and No-huddle % come "
            "from the play text."
            + (" The rest is FTN Data's charting via nflverse (CC-BY-SA 4.0): Motion % and RPO % "
               "per snap; PA % (play action) and Screen % per dropback; Blitz % is dropbacks with a "
               "blitzer, Rushers the pass rushers per dropback, 8+ Box % designed runs against "
               f"{HEAVY_BOX}+ in the box; PA EPA/play per play-action dropback, Blitz EPA/play per "
               "dropback against a blitz (for a defense: EPA/play when blitzing); Catchable % of "
               "the throws aimed at a receiver, Drop % per catchable ball, INT-worthy % per throw "
               "(Opp. = the offense it faced). Results are colored against single games of the "
               f"{league.baseline_label}; the calls stay plain."
               if loaded.charted else
               " FTN Data's charting (motion, play action, blitzes, catchable throws …) covers NFL "
               "games from 2022 on, a day or two after they're played; it shows up here once FTN "
               "has charted this one."))

_area = st.session_state["_area"]

# ---------- Game ----------
# Where the game stands: the score by quarter next to its key numbers, the
# scoring plays, the drive under way, then the clock, the timeouts and the
# next call (Game management).
# The Teams area's Stats rows shown here, for a look at the game in one table.
KEY_STAT_ROWS = ["Total Yds", "Yds/Play", "EPA/play", "Pass EPA/play", "Rush EPA/play",
                 "3rd Down %", "Turnovers", "TOP"]
if _area == "Game":
    _g_box, _g_key = st.columns([1.25, 1])
    with _g_box:
        st.subheader("Boxscore", anchor="boxscore")
        # Team names: the boxscore is narrow enough for them on a phone.
        _box = boxscore(revealed, home, away)
        stat_table(_box.assign(Team=lambda b: b["Team"].map(lambda t: _names.get(t, t))),
                   hide_index=True)
        # ---------- Scoring timeline ----------
        # Collapsed; the label counts the revealed scores.
        _stl_df = scoring_timeline(revealed, home, away) if not revealed.empty else pd.DataFrame()
        with st.expander(f"Scoring timeline ({len(_stl_df)})", expanded=False, key="_exp_scoring"):
            if not _stl_df.empty:
                _stl_cols = ["Q", "Clock", "Team", "Type", "Score"]
                if not hide_descriptions:
                    _stl_cols = ["Q", "Clock", "Team", "Type", "Score", "Description"]
                stat_table(style_scoring_timeline(_stl_df[_stl_cols]), hide_index=True)
            elif revealed.empty:
                st.caption("No plays revealed yet.")
            else:
                st.caption("No scores yet.")
    with _g_key:
        st.subheader("Key stats", anchor="key-stats")
        _key = team_stats(revealed, home, away)
        stat_table(style_stat_table(_key.loc[[r for r in KEY_STAT_ROWS if r in _key.index]], away, home,
                                    leagues.stat_baselines(league, season), final=_final))
        st.caption(f"Colors show percentile vs {league.baseline_label} (game totals once the game "
                   "is over) · every stat: **Teams** → Stats")
        # ---------- Run/pass mix ----------
        st.subheader("Run/pass mix", anchor="run-pass-mix")
        _mix = play_mix_summary(revealed, [away, home], leagues.situational_baselines(league, season),
                                leagues.pass_rate_table(league.key))
        if _mix.empty:
            st.caption("No passes or runs yet.")
        else:
            stat_table(style_play_mix(_mix))
            st.caption("Pass % called vs the best mix given how passes and runs have worked "
                       "(the league's usual EPA early on, this game's as it goes), the score and "
                       "clock, and the need to stay unpredictable; EPA lost to the gap · by "
                       "situation: **Teams** → Run/pass mix")

    # ---------- Current drive ----------
    if not revealed.empty:
        # Anchor the current drive on the most recent scrimmage play so that after a
        # score → PAT → kickoff sequence the section still shows the offensive drive,
        # not a one-play kickoff "drive".
        _scrimmage_all = revealed[
            (revealed["pass_attempt"].fillna(0) == 1) |
            (revealed["rush_attempt"].fillna(0) == 1)
        ]
        _drive_src = _scrimmage_all if not _scrimmage_all.empty else revealed
        # "drive" can be missing or all-NaN (e.g. early in a game), so dropna() may be empty.
        _drive_vals = _drive_src["drive"].dropna() if "drive" in revealed.columns else None
        _cur_drive = _drive_vals.iloc[-1] if _drive_vals is not None and not _drive_vals.empty else None

        if _cur_drive is not None:
            _drive_raw = revealed[
                (revealed["drive"] == _cur_drive) & (revealed["play_type"] != "kickoff")
            ].copy()

            # Drive summary stats (scrimmage plays only)
            _scrimmage = _drive_raw[
                (_drive_raw["pass_attempt"].fillna(0) == 1) |
                (_drive_raw["rush_attempt"].fillna(0) == 1)
            ]
            _drive_plays = len(_scrimmage)
            _drive_sr = (_scrimmage["epa"].fillna(0) > 0).mean() * 100 if _drive_plays > 0 else float("nan")

            _clocks = _scrimmage["game_seconds_remaining"].dropna()
            if len(_clocks) >= 2:
                _drive_top_s = int(_clocks.iloc[0] - _clocks.iloc[-1])
                _top_str = f"{_drive_top_s // 60}:{_drive_top_s % 60:02d}"
            else:
                _top_str = "—"

            _poss = _scrimmage["posteam"].dropna()
            if _poss.empty:
                _poss = _drive_raw["posteam"].dropna()
            _possession_team = _poss.iloc[-1] if not _poss.empty else "—"
            _sr_str = f"{_drive_sr:.0f}%" if not pd.isna(_drive_sr) else "—"
            drive_df = build_plays_df(_drive_raw, hide_descriptions)
            with st.expander(f"Current drive ({_possession_team} · {_drive_plays} plays)",
                             expanded=True, key="_exp_drive"):
                st.caption(
                    f"**{_possession_team}** · {_drive_plays} plays · "
                    f"Success rate: {_sr_str} · Time of possession: {_top_str}"
                )
                plays_table(drive_df)
        else:
            st.caption("No drive data available.")
    else:
        st.caption("No plays revealed yet.")

    # ---------- Game management ----------
    # Timeouts, win probability and the end-of-half clock. The next snap is
    # estimated from the last revealed play (next_snap), never read from the play
    # after it, which isn't revealed.
    st.subheader("Game management", anchor="game-management")


    def _scenario_wp(states: list[dict]) -> list[float] | None:
        """The offense's win probability in each wp_state(), from the league's
        model; None where it has none (college) or a state is in overtime."""
        if not states or any(s["_qtr"] > 4 for s in states):
            return None
        wp = league.scenario_wp(pd.DataFrame(states).rename(columns=lambda c: c[1:]))
        return None if wp is None else [float(w) for w in wp]


    _tos = timeouts_left(revealed, home, away)
    # The pregame spread (home favored positive), which college's WP model reads.
    _spread = (float(revealed["spread_line"].dropna().iloc[-1])
               if "spread_line" in revealed.columns and revealed["spread_line"].notna().any() else float("nan"))
    _n4 = league.fourth_notes()
    _wp_team = {}
    if not hide_wp and not revealed.empty:
        _now = _scenario_wp([snap_wp_state(_snap)]) if _snap is not None and _snap.half_secs is not None else None
        if _now is not None:
            _wp_team = {_snap.posteam: _now[0], _snap.defteam: 1 - _now[0]}
        elif revealed["home_wp"].notna().any():
            _hwp = float(revealed["home_wp"].dropna().iloc[-1])
            _wp_team = {home: _hwp, away: 1 - _hwp}
    with st.container(key="row_wp"):
        _wp_cols = st.columns(2, wrap=False)
    for col, team in zip(_wp_cols, (away, home)):
        with col:
            _ball = " 🏈" if _snap is not None and _snap.posteam == team else ""
            if team in _wp_team:
                st.metric(f"{team}{_ball} win probability", f"{_wp_team[team]:.0%}")
            else:
                st.markdown(f"**{team}**{_ball}")
            _t = _tos.get(team)
            st.caption(f"Timeouts {timeout_pips(_t, max(3, _t or 0))}"
                       + (f" · {_t} left" if _t is not None else ""))

    def _margin_label(m: int) -> str:
        """The `PASS_MARGIN_BINS` bin a margin falls in, in words."""
        if m == 0:
            return "tied"
        edges = PASS_MARGIN_BINS
        for lo, hi in zip(edges, edges[1:]):
            if lo < m <= hi:
                a, b = (abs(hi), abs(lo) - 1) if m < 0 else (lo + 1, hi)
                a, b = min(a, b), max(a, b)
                span = f"{a}+" if b >= 98 else (f"{a}" if a == b else f"{a}–{b}")
                return f"{'down' if m < 0 else 'up'} {span}"
        return ""


    def _fmt_timeouts(v: float) -> str:
        return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"≈ {v:.1f}"


    def _clock_range(r) -> str:
        if r["Ball back with"] < 0.5:
            return "0:00, the kick is the last play" if r.get("Kicked last") else "0:00, time runs out"
        out = fmt_clock(r["Ball back with"])
        if r["High"] - r["Low"] >= 5:
            out += f" ({fmt_clock(r['Low'])}–{fmt_clock(r['High'])})"
        return out


    _pass_rates = leagues.pass_rate_table(league.key)
    if _snap is not None:
        _P, _D, _h = _snap.posteam, _snap.defteam, _snap.half_secs
        _lead = _snap.score[_P] - _snap.score[_D]
        if _snap.kickoff:
            _where = "receives the kickoff"
        else:
            _togo = "Goal" if _snap.ydstogo >= _snap.yardline_100 else int(_snap.ydstogo)
            _where = f"{_snap.down} & {_togo} at {field_pos_label({'yardline_100': _snap.yardline_100})}"
        _bits = [f"Next snap: **{_P}** {_where}"]
        if _h is not None:
            _qclock = _h - 900 if _snap.qtr in (1, 3) else _h
            _bits.append(f"{fmt_clock(_qclock)} left in {period_label(_snap.qtr)}")
            _bits.append("clock running" if _snap.running else "clock stopped")
        st.caption(" · ".join(_bits) + " (estimated from the last play)")

        # The field goal from this spot, and where it gets to FG_LEVELS make rates.
        if not _snap.kickoff and _snap.yardline_100 <= FG_SHOW_FROM:
            _fg_roof = revealed["roof"].dropna().iloc[-1] if revealed["roof"].notna().any() else None
            _curve = league.fg_curve(season, _fg_roof)
            if _curve is not None:
                _yl = int(round(_snap.yardline_100))
                _fg_now = _curve[min(max(_yl, 1), 99) - 1]
                _lvls = []
                for _lv, _spot in fg_spots(_curve).items():
                    if _spot is None:
                        continue
                    if _yl <= _spot:
                        _lvls.append(f"{_lv:.0%} ✓")
                    else:
                        _lvls.append(f"{_lv:.0%} at the {field_pos_label({'yardline_100': _spot})} "
                                     f"({_spot + 17} yd, {_yl - _spot} more yard{'s' if _yl - _spot > 1 else ''})")
                st.markdown(f"Field goal from here: **{_yl + 17} yards, good {_fg_now:.0%}**"
                            + (" · " + " · ".join(_lvls) if _lvls else ""))
                st.caption(f"{league.fg_note()}; a try's length is the spot "
                           "+ 17 (the 10-yard end zone and the hold 7 yards back). ✓ = already there.")

        # The call teams make here: a trailing offense throws more, the later it gets.
        _down, _dist = (1, 10.0) if _snap.kickoff else (_snap.down, _snap.ydstogo)
        _p = pass_rate(_pass_rates, _down, _dist, _lead, _snap.qtr, _h, _snap.yardline_100)
        # The offense's passes and runs so far in this game (revealed plays only)
        # in the next snap's situation (down group × distance, the Situations tab's rows).
        _sit_lbl = situation_label(_down, _dist)
        _out_md = None
        if _sit_lbl is not None:
            _sit_t, _sit_n = situational_table(revealed, [_P])

            def _so_far(kind: str, label: str) -> str:
                n = _sit_n[(_sit_lbl, _P)][kind]
                if not n:
                    return f"{label}: none yet"
                epa, sr = _sit_t.loc[_sit_lbl, f"{_P} {kind} EPA/play"], _sit_t.loc[_sit_lbl, f"{_P} {kind} SR%"]
                return (f"{label}: **{round(epa, 2) + 0:+.2f}** EPA/play · **{sr:.0f}%** SR"
                        f" ({n} play{'s' if n != 1 else ''})")

            _out_md = (f"{_P} so far on {_sit_lbl.replace(' · ', ' downs, ').lower()}: "
                       f"{_so_far('Pass', 'Pass')} &nbsp;|&nbsp; {_so_far('Rush', 'Run')}")
        # On 4th down (and the half's last play, any down) the call is go, kick or
        # punt first: the coach model's chances, the team's coach where it has
        # him, with going split into pass and run at the table's rate.
        _kick_call = None
        if _p is not None and not _snap.kickoff and (_snap.down == 4 or last_play(_snap)):
            _roof_c = revealed["roof"].dropna().iloc[-1] if revealed["roof"].notna().any() else None
            _sit_c = snap_fourth_situation(_snap, _roof_c, _spread)
            _wp_c = league.fourth_down_wp(_sit_c) if not _sit_c.empty else None
            _cm_c = league.coach_model()
            if _wp_c is not None and _cm_c is not None and not (last_play(_snap) and _snap.qtr == 4 and _lead > 0):
                _side_c = "home_coach" if _P == home else "away_coach"
                _coach_c = (revealed[_side_c].dropna().iloc[0]
                            if _side_c in revealed.columns and revealed[_side_c].notna().any() else None)
                _coach_c = _coach_c if _coach_c in _cm_c["coaches"] else None
                _pc = coach_probs(pd.concat([_sit_c, _wp_c], axis=1), _cm_c, _coach_c).iloc[0]
                _kick_call = ({"Pass": _pc["Go"] * _p, "Run": _pc["Go"] * (1 - _p), "FG": _pc["FG"], "Punt": _pc["Punt"]},
                              _coach_c)
            # No coach profiles (college): the league's choices by the spot alone.
            _ch_c = leagues.fourth_choice_model(league.key) if _cm_c is None and not _sit_c.empty else None
            if _ch_c is not None and not (last_play(_snap) and _snap.qtr == 4 and _lead > 0):
                _pc = coach_probs(kick_options(_sit_c), _ch_c).iloc[0]
                _kick_call = ({"Pass": _pc["Go"] * _p, "Run": _pc["Go"] * (1 - _p), "FG": _pc["FG"],
                               "Punt": _pc["Punt"]}, "spot")
        if _kick_call is not None:
            _shares, _coach_c = _kick_call
            _spot_only = _coach_c == "spot"
            _coach_c = None if _spot_only else _coach_c
            _top = sorted(((k, v) for k, v in _shares.items() if v >= 0.005), key=lambda t: -t[1])
            st.markdown("Play call: " + " · ".join((f"**{k} {v:.0%}**" if i == 0 else f"{k} {v:.0%}")
                                                    for i, (k, v) in enumerate(_top)))
            st.markdown(call_bar_html(_shares), unsafe_allow_html=True)
            if _out_md:
                st.markdown(_out_md)
            st.caption((f"How often FBS teams go for it, kick or punt in spots like this (distance, field "
                        f"position, score and clock, {_ch_c['fit']['seasons'][0]}–{_ch_c['fit']['seasons'][1]})"
                        if _spot_only else
                        f"What {_coach_c or 'the average coach'} does in spots like this (go, kick or punt: "
                        "distance, field position, score, clock and what going would gain, NFL 2019–2025"
                        + (", his own lean on the average coach's" if _coach_c else "") + ")")
                       + f"; going for it split by how often offenses pass on "
                       + f"{_down}{'st' if _down == 1 else 'nd' if _down == 2 else 'rd' if _down == 3 else 'th'} & "
                       + ("1–2" if _dist <= 2 else "3–6" if _dist <= 6 else "7–10" if _dist <= 10 else "11+")
                       + f" ({_p:.0%}).")
        elif _p is not None:
            _phase = PASS_PHASES[pass_phase(_snap.qtr, _h)]
            _field_zone = PASS_ZONES[int(pass_zones([_snap.yardline_100])[0])]
            _dist_label = "1–2" if _dist <= 2 else "3–6" if _dist <= 6 else "7–10" if _dist <= 10 else "11+"
            st.markdown(f"Play call: **{_p:.0%} pass** · {1 - _p:.0%} run")
            st.markdown(call_bar_html({"Pass": _p, "Run": 1 - _p}), unsafe_allow_html=True)
            if _out_md:
                st.markdown(_out_md)
            st.caption(f"How often {league.name if league.key == 'NFL' else 'FBS'} offenses pass on "
                       f"{_down}{'st' if _down == 1 else 'nd' if _down == 2 else 'rd' if _down == 3 else 'th'} "
                       f"& {_dist_label} from {_field_zone}, {_margin_label(_lead)}, {_phase}"
                       + (" (after the kickoff)" if _snap.kickoff else "")
                       + (" when they go for it" if _down == 4 else "")
                       + ": teams that trail throw more, the later it gets, and teams run more near either goal line.")

        # 4th down coming up: what the win probability model says to do.
        if not hide_wp:
            _roof = revealed["roof"].dropna().iloc[-1] if revealed["roof"].notna().any() else None
            _sit4 = snap_fourth_situation(_snap, _roof, _spread)
            _wp4 = league.fourth_down_wp(_sit4) if not _sit4.empty else None
            if _wp4 is not None and not _wp4.empty:
                _r4 = _wp4.iloc[0]
                if bool(_r4["Last"]):
                    # The half's last play, whatever the down: kick it or take one shot at the end zone.
                    if not (_snap.qtr == 4 and _lead > 0):  # a leader just kneels
                        def _result(pts: int) -> str:
                            m = _lead + pts
                            if _snap.qtr == 2:
                                return f"{'up' if m > 0 else 'down' if m < 0 else 'tied'}{f' {abs(m)}' if m else ''} at the half"
                            return "win" if m > 0 else "overtime" if m == 0 else "still a loss"
                        _parts = []
                        if pd.notna(_r4["FG"]):
                            _parts.append((_r4["FG"], f"Field goal: good {_r4['FG %']:.0%} of the time → {_result(3)}"))
                        _parts.append((_r4["Go"], f"Try for a touchdown: {_r4['TD %']:.0%} → {_result(6)}"))
                        _parts.sort(key=lambda t: -t[0])
                        _end_of = "the game" if _snap.qtr == 4 else "the half"
                        st.markdown(f"Last play of {_end_of}: " + "  \n".join(
                            ("**" + t + "**" if i == 0 else t) for i, (_, t) in enumerate(_parts)))
                        st.caption(f"The clock runs out on this snap, whatever the down. The field goal's chance is "
                                   f"{_n4['fg']} from this spot; the touchdown's, how often a pass or run "
                                   f"from here scored on the snap ({_n4['downs']})."
                                   + (f" {_P}'s win probability after each: "
                                      + " · ".join(f"{o} {_r4[o]:.0%}" for o in ("FG", "Go") if pd.notna(_r4[o]))
                                      + " (the 2nd half's kickoff next)." if _snap.qtr == 2 else ""))
                else:
                    _opts = [(o, _r4[o]) for o in FOURTH_OPTIONS if pd.notna(_r4[o])]
                    _best = max(_opts, key=lambda t: t[1])
                    _second = max((t for t in _opts if t[0] != _best[0]), key=lambda t: t[1], default=None)
                    _edge = (_best[1] - _second[1]) if _second else 0
                    _verb = {"Go": "go for it", "FG": "kick the field goal", "Punt": "punt"}[_best[0]]
                    st.markdown(f"4th-down call: **{_verb}**"
                                + (" (close)" if _edge < FOURTH_TOSS_UP else f" by {_edge * 100:.1f} WP points")
                                + " · " + " · ".join(f"{o} {w:.0%}" for o, w in _opts))
                    st.caption(f"{_P}'s win probability after each choice ({_n4['wp']}): going converts "
                               f"{_r4['Conv %']:.0%} of the time at this distance ({_n4['downs']})"
                               + (f", the field goal is good {_r4['FG %']:.0%}" if pd.notna(_r4["FG %"]) else "")
                               + ".")
                    # What coaches do here: this team's coach, the average coach and one to compare.
                    _cm = league.coach_model()
                    if _cm is not None:
                        _side = "home_coach" if _P == home else "away_coach"
                        _own = (revealed[_side].dropna().iloc[0]
                                if _side in revealed.columns and revealed[_side].notna().any() else None)
                        _spot = pd.concat([_sit4, _wp4], axis=1)
                        _known = coach_picks(_cm)
                        # Drawn on 4th downs only, so the pick is kept in a key of its own between them.
                        if "_coach_pick" not in st.session_state and st.session_state.get("_coach_keep") in _known:
                            st.session_state["_coach_pick"] = st.session_state["_coach_keep"]
                        _pick = st.selectbox("Compare a coach", ["—", *_known], key="_coach_pick",
                                             help="What another head coach (2019–2025) usually does in this spot.")
                        st.session_state["_coach_keep"] = _pick
                        _rows = [("Average coach", None)] + ([(_own, _own)] if _own else []) \
                                + ([(_pick, _pick)] if _pick != "—" and _pick != _own else [])
                        _lines = []
                        for _label, _name in _rows:
                            _pp = coach_probs(_spot, _cm, _name).iloc[0]
                            _lines.append(f"**{_label}**: " + " · ".join(
                                f"{o} {_pp[o]:.0%}" for o in FOURTH_OPTIONS if _pp[o] >= 0.005))
                        st.markdown("What coaches do here: " + "  \n".join(_lines))
                        _z = _zone(_spot["yardline_100"]).iloc[0]
                        _notes = [f"{n} goes for it {coach_lean_label(_cm['coaches'].get(n), _z)} in this part "
                                  "of the field" for _, n in _rows[1:] if n]
                        st.caption("How often head coaches choose each option in spots like this one (NFL 2019–2025: "
                                   "distance, field position, score, clock and what going would gain), each coach's "
                                   "own lean on top, shrunk toward the average by his number of 4th downs."
                                   + (" " + "; ".join(_notes) + "." if _notes else "")
                                   + (f" No profile for {_own}." if _own and _own not in _cm["coaches"] else ""))

        _late = _h is not None and _h <= SCENARIO_SECS and _snap.qtr in (2, 4, 5, 6, 7, 8)
        if _late:
            _end = "the half" if _snap.qtr == 2 else "the game"
            _notes = []
            # In field-goal range, a team runs and uses the play clock to kick last (in the 4th, when a
            # field goal ties or keeps it ahead).
            _milk = milks_for_kick(_snap)
            _n = None
            if _lead > 0:
                _n = first_downs_to_kneel(_snap, league.clock)
                if _n == 0:
                    _notes.append(f"**{_P}** can kneel out {_end}, even with {_D} using every timeout.")
                elif _n == 1:
                    _notes.append(f"One more first down lets **{_P}** kneel out {_end}.")
                elif _n is not None:
                    _notes.append(f"**{_P}** needs {_n} more first downs to kneel out {_end}.")
            if _milk and _n != 0:
                _m = first_downs_to_kick_last(_snap, league.clock)
                _fgd = int(round(_snap.yardline_100)) + 17
                _after = _lead + 3
                if _snap.qtr == 2:
                    _does = ("ties it" if _after == 0 else f"puts it up {_after}" if _after > 0
                             else f"cuts it to {-_after}") + " at the half"
                else:
                    _does = "ties it" if _after == 0 else "wins it" if _lead <= 0 else f"puts it up {_after}"
                _own_to = (_snap.timeouts.get(_P) or 0) > 0
                _stop = ("calling its own timeout for the kick" if _own_to
                         else "with no timeout left to stop the clock for the kick")
                if _m is not None and (_n is None or _m < _n):
                    _lead_in = (f"**{_P}** is in field-goal range (a {_fgd}-yard try, which {_does}): "
                                "running the ball and using the play clock, ")
                    if _m == 0:
                        _notes.append(_lead_in + f"it can run the clock out on the downs it has and kick on "
                                                 f"the last play ({_stop}), even with {_D} using every timeout.")
                    elif _m == 1:
                        _notes.append(_lead_in + "one more first down lets it run the clock out and kick on "
                                                 f"the last play ({_stop}).")
                    else:
                        _notes.append(_lead_in + f"it needs {_m} more first downs to run the clock out and "
                                                 "kick on the last play.")
            if _snap.qtr >= 4 and _lead != 0:
                _trail = _D if _lead > 0 else _P
                _notes.append(f"**{_trail}** trails by {abs(_lead)}: {scores_needed(abs(_lead))}.")
            if _lead < 0 and not _milk:
                _tos_p = _snap.timeouts.get(_P) or 0
                _stops = clock_stops(_snap, _P, _h, _tos_p, league.clock)
                _notes.append(f"**{_P}** has {fmt_clock(_h)} and {_tos_p} timeout{'s' if _tos_p != 1 else ''}"
                              + (" plus the two-minute warning" if _stops > _tos_p else "")
                              + f" to stop the clock: about **{plays_left(_h, _stops)} plays** at a "
                                "hurry-up pace.")
                if _snap.qtr >= 4 and not _snap.kickoff:
                    # Late and behind, it goes for it on 4th: a stop hands the leader the ball at the spot.
                    _tod = three_and_out(_snap, league.clock, _pass_rates, go_for_it=True)
                    if not _tod.empty and _tod["Ball back with"].iloc[0] > 0:
                        _r = _tod.iloc[0]
                        _k = first_downs_to_kneel(after_three_and_out(_snap, _r.to_dict()), league.clock)
                        _then = ("can kneel it out" if _k == 0 else
                                 "needs one first down to kneel it out" if _k == 1 else
                                 f"needs {_k} first downs to kneel it out" if _k is not None else
                                 f"still has to hold {_P} off")
                        _notes.append(f"If **{_P}** turns it over on downs, **{_D}** gets the ball with "
                                      f"≈ {fmt_clock(_r['Ball back with'])} and {_then}.")
            for _note in _notes:
                st.markdown(f"- {_note}")

            _tao = three_and_out(_snap, league.clock, _pass_rates) if _lead >= 0 or _milk else pd.DataFrame()
            if not _tao.empty:
                _fg = _snap.yardline_100 <= FG_RANGE
                _runs = max(4 - _snap.down, 0)
                _kick = "kicks a field goal" if _fg else "punts"
                _pr = _tao["Pass rate"].iloc[0]
                _known = not pd.isna(_pr) and _pass_rates is not None
                if _milk and _runs:
                    _how = (f"runs on its next {_runs} down{'s' if _runs > 1 else ''} without converting, "
                            f"using the play clock, and {_kick}")
                elif _runs == 1:
                    _how = (f"doesn't convert on {_snap.down}rd down"
                            + (f" (teams pass there {_pr:.0%} of the time at this spot, score and clock)" if _known else "")
                            + f" and {_kick}")
                elif _runs:
                    _how = (f"doesn't convert on its next {_runs} downs"
                            + (f", passing on about {_pr:.0%} of them as teams do at this spot, score and clock," if _known
                               else "")
                            + f" and {_kick}")
                else:
                    _how = _kick
                st.markdown(f"If **{_P}** {_how}, **{_D}** gets the ball back with:")
                _tbl = pd.DataFrame({
                    f"{_D} timeouts used": _tao["Timeouts used"].map(_fmt_timeouts),
                    "Clock left": _tao.apply(_clock_range, axis=1),
                    f"{_D} timeouts left": _tao["Timeouts left"].map(_fmt_timeouts),
                    f"{_D} plays": _tao["Plays"].where(_tao["Ball back with"] >= 0.5).map(
                        lambda v: "—" if pd.isna(v) else f"≈ {int(v)}"),
                })
                _wps = None if hide_wp else _scenario_wp(_tao.filter(like="_").to_dict("records"))
                if _wps is not None:
                    # Time runs out before the kick: the game is decided (or goes
                    # to overtime); at the half there's nothing to show.
                    _over = (_tao["Ball back with"] < 0.5).to_numpy()
                    _wps = [(None if _snap.qtr == 2 else 0.0 if _tao["_score_differential"].iloc[i] < 0 else 0.5)
                            if _over[i] else w for i, w in enumerate(_wps)]
                    _tbl[f"{_D} win probability"] = ["—" if w is None else f"{w:.0%}" for w in _wps]
                stat_table(_tbl, hide_index=True)
                _ro = RUNOFF_SECS if _milk else runoff_secs(_lead)
                st.caption(f"≈ {_ro + RUN_SECS}s a snap with the clock running "
                           + ("(an offense in field-goal range running the ball and the play clock down, to "
                              "kick last; if the clock would run out first, it stops it and kicks on the last "
                              "play); " if _milk else
                              f"({'a leading' if _lead > 0 else 'a tied'} offense's pace, NFL 2019–2025); ")
                           + ("" if _milk else f"{PASS_STOP_SHARE:.0%} of passes and few runs stop the clock in a series "
                              "that doesn't convert (incomplete, out of bounds), so the clock is an "
                              "average, with the middle 80% of outcomes in brackets; "
                              if _pass_rates is not None else "every down a run; ")
                           + f"{_D} spends a timeout only when the clock is running; "
                           + ("the field goal good and a touchback on the kickoff"
                              if _fg else f"a {NET_PUNT}-yard net punt")
                           + ("; the two-minute warning stops the clock once"
                              if league.clock.two_minute(_snap.season) and _snap.qtr in (2, 4) and _h > 120 else "")
                           + (". Win probability: nflfastR's model, 1st & 10 after the kick." if _wps else ".")
                           + f" Plays: a hurry-up pace, {HURRY_STOP_SHARE:.0%} of plays stopping the clock "
                             f"(≈ {HURRY_PLAY_SECS}s each) and the rest ≈ {HURRY_PLAY_SECS + HURRY_RUNOFF_SECS}s, "
                             "each timeout or the two-minute warning saving one runoff.")
        elif _h is not None:
            st.caption(f"Clock scenarios show up in the last {SCENARIO_SECS // 60} minutes of each half.")
    elif not revealed.empty:
        st.caption("Nothing to estimate: the half is over, or the last play hasn't been scored yet.")

# ---------- Plays ----------
# The game play by play, and the plays that stand out: the biggest swings, the
# explosive ones, every 4th-down decision and every kick.
elif _area == "Plays":
    # Every revealed 4th down, graded by the win probability after each choice
    # (the state before the snap and the choice the row itself shows: nothing
    # after the cursor). NFL regulation only.
    _wps4 = _ch4 = None
    if not revealed.empty:
        _sits4 = fourth_situations(revealed)
        # Empty (not None) before the first 4th down where the league has a
        # model, so the tab is there from the start and the tabs don't change.
        _wps4 = None if hide_wp else league.fourth_down_wp(_sits4)
        # No WP model (college with Hide win probability on, or its model
        # unavailable): what teams usually do there instead. Not a win
        # probability, so Hide win probability leaves it.
        _ch4 = leagues.fourth_choice_model(league.key) if _wps4 is None else None
    # Every field goal try and punt names its kicker: hidden with the player leaders.
    _kicks_df = None if hide_leaders else kick_log(revealed)
    _pt_names = (["Play by play", "Top plays", "Explosive"] + (["4th downs"] if _wps4 is not None or _ch4 is not None else [])
                 + (["Kicks"] if _kicks_df is not None else []))
    _pt = dict(zip(_pt_names, st.tabs(_pt_names)))
    with _pt["Play by play"]:
        def _reset_recent_page():
            st.session_state.recent_plays_page = 1

        _DOWN_NAMES = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
        st.markdown(
            '<span style="background:#ffeeba;padding:2px 8px;border-radius:3px;margin-right:6px">3rd down</span>'
            '<span style="background:#ffd0a6;padding:2px 8px;border-radius:3px;margin-right:6px">4th-down attempt</span>'
            '<span style="background:#be2337;color:#fff;padding:2px 8px;border-radius:3px;margin-right:6px">Red zone</span>'
            '<span style="margin-right:6px">🏈 Pass &nbsp; 🏃 Run</span>'
            '<span style="margin-right:6px">✅ Positive EPA</span>',
            unsafe_allow_html=True,
        )
        _f_down, _f_kind, _f_team = st.columns([4, 6, 3])
        with _f_down:
            _sel_downs = st.pills("Down", list(_DOWN_NAMES), selection_mode="multi",
                                  format_func=_DOWN_NAMES.get, key="plays_downs",
                                  on_change=_reset_recent_page, persist_state="page")
        with _f_kind:
            _sel_kinds = st.pills("Play type", PLAY_KINDS, selection_mode="multi",
                                  key="plays_kinds", on_change=_reset_recent_page,
                                  persist_state="page")
        with _f_team:
            # Keyed by game: the options are this game's teams.
            _sel_teams = st.pills("Offense", [away, home], selection_mode="multi",
                                  key=f"plays_teams_{game_id}", on_change=_reset_recent_page,
                                  persist_state="page")
        _filtered = bool(_sel_downs or _sel_kinds or _sel_teams)
        _matching = filter_plays(revealed, _sel_downs, _sel_kinds, _sel_teams)

        if _matching.empty:
            st.caption("No plays match these filters yet." if _filtered and not revealed.empty
                       else "No plays revealed yet.")
        else:
            _PAGE_SIZE = 15
            _all_rev = _matching.iloc[::-1].copy()
            _total_plays = len(_all_rev)
            _total_pages = max(1, (_total_plays + _PAGE_SIZE - 1) // _PAGE_SIZE)
            if "recent_plays_page" not in st.session_state:
                st.session_state.recent_plays_page = 1
            _page = min(int(st.session_state.recent_plays_page), _total_pages)

            _slice = _all_rev.iloc[(_page - 1) * _PAGE_SIZE : _page * _PAGE_SIZE]
            recent_df = build_plays_df(_slice, hide_descriptions, reverse=False)
            plays_table(recent_df)
            with st.container(key="row_pager"):
                col_prev, col_info, col_next = st.columns([1, 4, 1], wrap=False,
                                                          vertical_alignment="center")
            with col_prev:
                if st.button("◀ Prev", disabled=(_page <= 1), key="prev_plays"):
                    st.session_state.recent_plays_page = _page - 1
                    st.rerun()
            with col_info:
                _count = (f"{_total_plays} of {len(revealed)} plays" if _filtered
                          else f"{_total_plays} plays total")
                st.caption(f"Page {_page} of {_total_pages}  ({_count})")
            with col_next:
                if st.button("Next ▶", disabled=(_page >= _total_pages), key="next_plays"):
                    st.session_state.recent_plays_page = _page + 1
                    st.rerun()
    with _pt["Top plays"]:
        # Ranked by win probability added (the swing in the game) or by EPA (the
        # play's own value, whatever the score), a toggle away; keyed so the pick
        # holds through reruns.
        _top_by = st.segmented_control("Rank by", list(TOP_PLAY_MODES), default=TOP_PLAY_MODES[0],
                                       key="_top_by", label_visibility="collapsed",
                                       persist_state="page") or TOP_PLAY_MODES[0]
        _by_epa = _top_by == "EPA"
        if not revealed.empty:
            _top = top_plays(revealed, home, away, by=_top_by)
            if not _top.empty:
                display_cols = ["Q", "Clock", "Off", "D&D", "Score", "For", "EPA", "WPA"]
                if not hide_descriptions:
                    display_cols = ["Q", "Clock", "Off", "D&D", "Score", "For", "Description", "EPA", "WPA"]
                _top_display = _top[display_cols].copy()
                _top_display.index = range(1, len(_top_display) + 1)

                def _swing_color(val, strong: float):
                    """Green above 0, red below; stronger past `strong`."""
                    if pd.isna(val):
                        return ""
                    if val > strong:
                        return "background-color: #d4edda; color: #155724"
                    if val < -strong:
                        return "background-color: #f8d7da; color: #721c24"
                    if val > 0:
                        return "background-color: #e8f5e9; color: #155724"
                    return "background-color: #fdecea; color: #721c24"

                # The ranked column is the colored one: EPA for the offense (green =
                # good for it), WPA for the home team (green = home benefits).
                styled_top = (smap(_top_display.style, _swing_color, strong=2.0, subset=["EPA"]) if _by_epa
                              else smap(_top_display.style, _swing_color, strong=0.15, subset=["WPA"]))
                styled_top = styled_top.format({"WPA": "{:+.3f}", "EPA": "{:+.2f}"}, na_rep="—")
                styled_top = styled_top.set_properties(**{"text-align": "center"}).set_table_styles(
                    [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
                )
                stat_table(styled_top)
                st.caption("Ranked by the size of the play's EPA (expected points added for the offense) · "
                           "green = good for the offense · red = good for the defense · For = the team it "
                           "helped · WPA = change in home-team win probability"
                           if _by_epa else
                           "Ranked by the size of the play's WPA (change in home-team win probability) · "
                           "green = home benefits · red = away benefits · EPA = the offense's expected "
                           "points added on the play")
            else:
                st.caption("No EPA data available." if _by_epa else "No win probability data available.")
        else:
            st.caption("No plays revealed yet.")
    with _pt["Explosive"]:
        _exp_df = explosive_plays(revealed)
        if not _exp_df.empty:
            st.caption(f"{len(_exp_df)} explosive plays, longest first: passes of 15+ yards and "
                       "runs of 10+.")
            plays_table(build_plays_df(_exp_df, hide_descriptions, reverse=False))
        else:
            st.caption("No explosive plays yet." if not revealed.empty else "No plays revealed yet.")
    if "4th downs" in _pt:
        with _pt["4th downs"]:
            if _sits4.empty:
                st.caption("No 4th downs yet.")
            elif _wps4 is None:
                _t4 = fourth_choice_table(_sits4, _ch4)
                _odd4 = int((_t4["Choice"] != _t4["Usually"]).sum())
                st.caption(f"{len(_t4)} 4th downs so far"
                           + (f", {_odd4} not what teams usually do there" if _odd4 else "") + ".")
                stat_table(style_fourth_downs(_t4), hide_index=True)
                st.caption(" · ".join(
                    f"**{t}**: went for it {int((g['Choice'] == 'Go').sum())} of {len(g)}, "
                    f"{g['Go'].sum():.1f} expected" for t, g in _t4.groupby("Team", sort=False)))
                _f4 = _ch4["fit"]
                st.caption("Go, FG and Punt: how often FBS teams go for it, kick or punt in that spot "
                           f"(distance, field position, score and clock, {_f4['seasons'][0]}–{_f4['seasons'][1]}), "
                           "the usual one underlined. What teams do, not what's best"
                           + (" (Hide win probability hides the model's grades)" if hide_wp else "")
                           + ". Expected: the go chances summed. Fakes count as going for it; regulation only.")
            else:
                _calls4 = fourth_down_calls(_sits4, _wps4)
                _n_off = int((_calls4["Verdict"].str.startswith("Should")).sum())
                st.caption(f"{len(_calls4)} 4th-down decisions so far"
                           + (f", {_n_off} against the model" if _n_off else "") + ".")
                _n4 = league.fourth_notes()
                _cm4 = league.coach_model()
                # Without coach profiles (college), what teams usually do in each spot.
                _usual4 = leagues.fourth_choice_model(league.key) if _cm4 is None else None
                _cmp4 = None
                if _cm4 is not None:
                    _known4 = coach_picks(_cm4)
                    # Starts at the next snap's pick, if one was made; its own key after that.
                    if "_coach_recap" not in st.session_state and st.session_state.get("_coach_keep") in _known4:
                        st.session_state["_coach_recap"] = st.session_state["_coach_keep"]
                    _cmp4 = st.selectbox("Compare a coach", ["—", *_known4], key="_coach_recap", persist_state="page",
                                         format_func=lambda n: n if n == "—" else coach_pick_label(_cm4, n),
                                         help="What another head coach usually does on each of these 4th downs: "
                                              "the ones with 300+ 4th downs (2019–2025) who go for it clearly "
                                              "more or less than the average coach, most aggressive first.")
                    _cmp4 = None if _cmp4 == "—" else _cmp4
                stat_table(style_fourth_downs(fourth_down_table(_calls4, _cm4 or _usual4, _cmp4,
                                                                "Coach usually" if _cm4 else "Teams usually")),
                           hide_index=True)
                _sum4 = fourth_down_summary(_calls4)
                st.caption(" · ".join(
                    f"**{t}**: went {r['Go %']:.0%}, model says go {r['Model go %']:.0%}, "
                    f"{r['WP lost']:.1f} WP points given up" for t, r in _sum4.iterrows()))
                st.caption(f"Each option is the offense's win probability after it ({_n4['wp']}): "
                           "going for it weighs a first down past the marker (or a touchdown) against the "
                           "other team's ball at the spot, at the conversion rate for that distance "
                           f"({_n4['downs']}); the field goal {_n4['fg']}, {_n4['miss']} (or the 20); "
                           "the punt the average spot the other team starts "
                           "from after one from there. Best option underlined; a call within "
                           f"{FOURTH_TOSS_UP * 100:.0f} WP point of it is Close. WP lost is in points. "
                           + ("Coach usually: what the team's head coach most often does in spots like it "
                              "(NFL 2019–2025, his lean shrunk toward the average coach); a coach picked above "
                              "adds what he would usually do on each. " if _cm4 else
                              "Teams usually: what FBS teams most often do in spots like it (distance, field "
                              "position, score and clock). " if _usual4 else "")
                           + "Fakes count as going for it; regulation only. " + _n4.get("check", ""))
    if "Kicks" in _pt:
        with _pt["Kicks"]:
            if _kicks_df.empty:
                st.caption("No kicks yet.")
            else:
                st.caption(f"Every field goal try and punt so far ({len(_kicks_df)}), with its result "
                           "(a punt's net, In20, touchback or block) and EPA.")
                stat_table(style_kick_log(_kicks_df), hide_index=True)

# ---------- Flow ----------
# How the game went: every drive on the field, then each offense's momentum
# and the win probability, on the play timeline up to the cursor.
elif _area == "Flow":
    # ---------- Drive chart ----------
    st.subheader("Drive chart", anchor="drive-chart")
    if not revealed.empty:
        _dc = drive_chart(revealed)
        _spots = drive_field_spots(revealed)
        if not _spots.empty:
            st.plotly_chart(
                drive_field_figure(_spots, home, away, team_colors, team_logos, team_nicks),
                width='stretch', config={"displayModeBar": False},
            )
            st.caption(f"{home} drives left → right · {away} drives right → left · "
                       "● start · ▶ end · one segment per play, ticks mark each snap · "
                       "latest drive on top")
        if not _dc.empty:
            with st.expander(f"Drive table ({len(_dc)})", expanded=False, key="_exp_drive_table"):
                stat_table(style_drive_chart(_dc), hide_index=True)
        else:
            st.caption("No drive data available.")
    else:
        st.caption("No plays revealed yet.")

    # ---------- Total EPA ----------
    # x is each play's place on the play timeline, so overtime plots after
    # regulation (and untimed college OT gets room) instead of on top of Q4.
    _el_min = pd.Series(timeline.iloc[: len(revealed)].to_numpy() / 60.0, index=revealed.index)
    st.subheader("Total EPA", anchor="total-epa")
    if not revealed.empty:
        _epa_view = st.segmented_control("Total EPA view", list(EPA_FLOW_VIEWS), default="Total",
                                         required=True, key="_epa_view", persist_state="page",
                                         label_visibility="collapsed")
        st.plotly_chart(
            _touch_safe(epa_flow_figure(revealed.assign(_el_min=_el_min), home, away, team_colors,
                                        _names, max(elapsed_s / 60.0, 1.0),
                                        EPA_FLOW_VIEWS[_epa_view or "Total"])),
            width='stretch', config=_STATIC_CHART)
        st.caption("Each team's EPA added so far · Offense: its passes and runs (a snap a penalty "
                   "wiped out included), as EPA/play counts them · Special teams: kickoffs, punts, "
                   "field goals and extra points, returns included · Penalties: the other accepted "
                   "flags that wiped a play out (false starts, offside, a flag on a kick) · "
                   "special teams and penalties are net: a play's EPA counts for the team it "
                   "helped and against the other, so a return touchdown is the returners' · "
                   "Total adds the three · Teams → Stats has the totals")
    else:
        st.caption("No plays revealed yet.")

    # ---------- Momentum and win probability ----------
    if not hide_wp:
        st.subheader("Momentum", anchor="momentum")
        if not revealed.empty:
            _mom_plays = revealed.assign(_el_min=_el_min)
            _mom_scrimmage = (_mom_plays["pass_attempt"].fillna(0) == 1) | (_mom_plays["rush_attempt"].fillna(0) == 1)
            if _mom_scrimmage.any():
                st.caption("EPA/play over each offense's last 5 snaps (each capped at ±3 EPA, so one big play "
                           "can't dominate), one panel per offense; bars are single snaps, uncapped. "
                           "Solid lines end a quarter, dotted lines start a drive (D = the game's drive number), "
                           "★ a touchdown, ◆ a field goal.")
                fig_mom = momentum_figure(_mom_plays, home, away, team_colors, team_nicks,
                                          max(elapsed_s / 60.0, 1.0))
                st.plotly_chart(_touch_safe(fig_mom), width='stretch', config=_STATIC_CHART)
            else:
                st.caption("Not enough plays for momentum chart.")

        st.subheader("Win probability", anchor="win-probability")
        if not revealed.empty:
            wp_df = (revealed[["home_wp", "qtr", "time"]].assign(elapsed=_el_min)
                     .dropna(subset=["home_wp", "elapsed"]))
            # Lock x-axis to elapsed-so-far. Otherwise Plotly auto-fits to the data
            # and the right edge silently moves forward as you scrub — and if the
            # game went to OT, an axis ending at 75+ minutes is itself a spoiler.
            x_cap = max(elapsed_s / 60.0, 1.0)
            if not wp_df.empty:
                fig = wp_area_figure(wp_df, home, away, team_colors, x_cap,
                                     wp_crossings(revealed, _el_min))
                st.plotly_chart(_touch_safe(fig), width='stretch', config=_STATIC_CHART)
                st.caption(f"{_names.get(home, home)}'s chance above the dashed 50% line, "
                           f"{_names.get(away, away)}'s below; the area takes the color of the team "
                           "that's ahead · dashed lines mark each lead change in win probability")
            else:
                st.caption("No win probability for these plays.")

# ---------- Teams ----------
# How each team is playing, a tab each: the team stats, by down and distance,
# the line, kicking, run and pass tendencies, and charting.
elif _area == "Teams":
    _tt = st.tabs(["Stats", "Situations", "Run/pass mix", "Line", "Kicking", "Tendencies", "Charting"])
    with _tt[0]:
        stat_df = team_stats(revealed, home, away)
        _baselines = leagues.stat_baselines(league, season)
        _over = game_over(revealed)
        # A table per group (Game on Paper's layout), two columns on a wide
        # screen; on a phone they stack in this order.
        _sc = st.columns(2)
        for _col, _groups in zip(_sc, (["Overall", "Expected points"], ["Drives", "Box score"])):
            with _col:
                for _g in _groups:
                    st.markdown(f"**{_g}**")
                    stat_table(style_stat_table(stat_df.loc[TEAM_STAT_GROUPS[_g]], away, home,
                                                _baselines, final=_over))
        st.caption(f"Colors show percentile vs {league.baseline_label} · green = top · red = bottom · "
                   "yards, plays, drives, turnovers and time of possession are colored once the game is over · "
                   "EPA/play and SR count a pass or run a penalty wiped out (its EPA is the penalty's) · "
                   "ED SR: success rate on 1st and 2nd down, passes and runs · Yds/Dropback: net "
                   "passing yards per pass or sack · Havoc %: snaps the defense disrupted (a tackle for "
                   "loss or sack, an interception, a forced fumble, a pass defensed), lower is better · "
                   "CPOE: completion % over expected (nflfastR's model, points) · RYOE/att: rushing yards "
                   "over expected per designed run, vs the league's average run from the same down, "
                   "distance and field position")
        st.caption("**Drives** with a down snapped · Avg Start: the first snap's yard line · "
                   "Plays/Drive and Yds/Drive: passes and runs, net yards · Avail Yds %: the yards "
                   "gained of those in front of the offense at the start (a touchdown drive gains them "
                   f"all) · Scoring Opps: drives with a snap at or inside the opponent's {SCORING_OPP_YDS}, "
                   "Pts/Opp the offense's points on them · **Expected points**: Total EPA = Off. EPA "
                   "(its passes and runs) + ST EPA (kickoffs, punts, field goals, extra points) + "
                   "Penalty EPA (other accepted flags that wiped a play out); special teams and "
                   "penalties are net, what one team gains the other loses · EPA is green above 0, "
                   "red below · Flow → Total EPA draws them over the game")
        _mc, _lc = st.columns(2)
        with _mc:
            st.markdown("**Middle 8**")
            _m8 = middle8_status(revealed)
            if _m8 == "before":
                st.caption(f"Not reached yet: the last {MIDDLE8_SECS // 60}:00 of the 1st half "
                           f"and the first {MIDDLE8_SECS // 60}:00 of the 2nd.")
            else:
                stat_table(style_middle8_table(middle8_table(revealed, home, away)))
                st.caption(f"The last {MIDDLE8_SECS // 60}:00 of the 1st half and the first "
                           f"{MIDDLE8_SECS // 60}:00 of the 2nd, where a score before the half and "
                           "the 2nd half's first drive can make two in a row · Points scored any "
                           "way · Drives with a snap in it · Plays, EPA/play, SR, Yds/Play: its "
                           "passes and runs" + (" · still going" if _m8 == "in" else ""))
        with _lc:
            st.markdown("**Turnover luck**")
            _luck, _luck_ints = turnover_luck(revealed, home, away)
            stat_table(style_luck_table(_luck))
            st.caption(f"Expected turnovers: {FUMBLE_RECOVERY_RATE:.0%} of an offense's fumbles "
                       "(recovering one is about a coin flip)"
                       + (f" + {INT_PER_PASS_DEFENSED:.0%} of the passes defensed against it "
                          "(interceptions + breakups)" if _luck_ints else
                          " + its interceptions as thrown (this game's data names no pass "
                          "breakups)")
                       + f" · Luck (TO): the turnover margin less the expected one, green = "
                       f"luckier · Luck (pts): × {TURNOVER_POINTS:g} points a turnover · "
                       "scrimmage plays only")
    with _tt[1]:
        st.caption(f"Colors show percentile vs {league.baseline_label} · green = top · red = bottom · "
                   "CPOE and RYOE as in Team stats")
        _sr_subtotals = st.toggle("Early/late subtotals", value=False, key="_sr_subtotals",
                                  persist_state="page",
                                  help="Add rows totalling early downs (1st–2nd) and "
                                       "late downs (3rd–4th) over every distance.")
        sr_df, _sit_counts = situational_success_rate(revealed, home, away,
                                                      subtotals=_sr_subtotals)
        _sit_baselines = leagues.situational_baselines(league, season)
        stat_table(style_sr_table(sr_df, _sit_baselines, _sit_counts))

        _series_base = leagues.series_baselines(league, season)
        st.markdown("**Series success**")
        stat_table(style_series_table(series_success(revealed, [away, home]),
                                      _series_base.get("series")))
        st.caption("Series Conversion Rate (SCR): the share of series starting on 1st down that "
                   "earn a new first down or a touchdown, over every series and by the series' first "
                   "snap (# = series). A punt, field goal try, turnover or failed 4th down ends a "
                   "series unconverted; a series still going isn't counted yet, nor one opened by a kneel.")
        st.markdown("**By play type**")
        col_a, col_h = st.columns(2)
        for col, team in [(col_a, away), (col_h, home)]:
            with col:
                st.markdown(f"**{team}**")
                stat_table(style_play_splits(play_splits(revealed, team), _series_base.get("splits")))
        st.caption("EPA/play and SR (EPA > 0) count snaps a penalty wiped out, as above; 1st% is the "
                   "share of real plays that earned a first down. Early downs = 1st–2nd, late = 3rd–4th; "
                   "no kneels or spikes. Colors show percentile vs team games in the "
                   f"{league.baseline_label}.")
    with _tt[2]:
        _mix_base = leagues.situational_baselines(league, season)
        _mix_rates = leagues.pass_rate_table(league.key)
        col_a, col_h = st.columns(2)
        for col, team in [(col_a, away), (col_h, home)]:
            with col:
                st.markdown(f"**{_names.get(team, team)}**")
                _tm_mix = play_mix(revealed, team, _mix_base, _mix_rates)
                if _tm_mix.empty:
                    st.caption("No passes or runs yet.")
                else:
                    stat_table(style_play_mix(_tm_mix))
        with st.expander("How to read the run/pass mix", expanded=False, key="_exp_mix_help"):
            st.markdown(
                f"Each down group × distance of the Situations tab, for the offense's passes and "
                f"runs (no kneels or spikes; scrambles count as runs, sacks as passes).\n\n"
                f"- **Pass %**: how often it passed. **Usual %**: how often offenses pass in the "
                f"same down, distance, score, clock and part of the field (the Game area's play-call model), so a team "
                f"trailing late is expected to throw.\n"
                f"- **Pass EPA / Run EPA**: what each call is worth here: the {league.baseline_label}'s "
                f"usual EPA/play, weighed against this game's own as if worth {MIX_PRIOR_PLAYS} plays. "
                f"Early in the game it's mostly the league's; the more snaps of a kind, the more "
                f"it's this game's (snaps a penalty wiped out count, as in Situations; garbage-time "
                f"snaps count only as much as Open % below).\n"
                f"- **Open %**: how much the score and clock left the calls to EPA. A call counts "
                f"fully while the offense's win probability is between {MIX_OPEN_WP:.0%} and "
                f"{1 - MIX_OPEN_WP:.0%}, not at all under {MIX_DECIDED_WP:.0%} or over "
                f"{1 - MIX_DECIDED_WP:.0%} (the game decided), and half or a quarter in the last "
                f"2:00 of a half and the 4th's last 5:00, when time and timeouts drive the call. "
                f"EPA doesn't see the clock: a leader running it out or a trailer throwing isn't a "
                f"mistake, so there the best call is the usual one for that score and time.\n"
                f"- **Best %**: the mix that gets the most out of them while staying unpredictable: "
                f"the further a mix strays from what defenses expect, the more they key on it, so "
                f"each call's best is its Usual % moved by the EPA gap as far as Open % allows "
                f"(0.10 EPA/play → "
                f"{0.10 / (2 * MIX_PREDICTABILITY):.0%}), and never under {MIX_BOUNDS[0]:.0%} or over "
                f"{MIX_BOUNDS[1]:.0%} passes: a one-dimensional attack is never best.\n"
                f"- **EPA lost**: what the gap between Pass % and Best % cost over the calls, "
                f"beyond the gap a team mixing perfectly would show by chance over that few calls. "
                f"**Call**: Balanced while the gap is within what chance gives a team mixing at "
                f"Best % over that many calls ({MIX_EVEN_Z} standard errors), else which way it "
                f"should have leaned.\n\n"
                f"A model of the trade-off, not a grade of each call: it doesn't see the defense's "
                f"personnel, the matchups or the weather, and how strongly defenses punish a "
                f"lean is a set value, not fitted.")
    with _tt[3]:
        st.caption(f"Each team's offensive line; the other column is its defensive front's side. "
                   f"Colors show percentile vs {league.baseline_label} · green = top · red = bottom")
        line_df = line_play_stats(revealed, home, away, drop=_line_drop)
        stat_table(style_line_table(line_df, leagues.line_baselines(league, season)))
        st.caption(f"Dropbacks include sacks; QB hits include sacks. Designed runs leave out "
                   f"kneels and scrambles: stuffed = no gain or a loss, opportunity = {OPPORTUNITY_RUN_YDS}+ yards "
                   f"(the line did its part), explosive = {EXPLOSIVE_RUN_YDS}+ yards. "
                   f"Power runs: designed runs on 3rd or 4th and 1–2 (sneaks, the tush push), "
                   f"a success when they earn a first down or score without a lost fumble; "
                   f"a game has only a few, so one run swings the rate. "
                   f"OL penalties: holding, false starts and ineligible man downfield on the "
                   f"offense, per snap (pass, run or no-play).")
    with _tt[4]:
        # Each team's kicking and punting totals so far (field goals made/attempted
        # overall and by distance, the longest, extra points; punts with gross and net
        # average). Its kickers and punters are in Players, every kick in Plays.
        st.caption("Kicking and punting")
        stat_table(style_kicking_table(special_teams_box(revealed, home, away)), hide_index=True)
        st.caption("FG and its distance bands: made/attempted · Long: longest field goal made · "
                   "Avg / Net: gross and net yards per punt (net takes off the return and 20 a "
                   "touchback) · In20: punts that left the receiver inside his 20 · TB: touchbacks. "
                   + ("Kickers and punters are hidden with the player leaders (Spoiler shield)."
                      if hide_leaders else
                      "Each kicker and punter: **Players**; every field goal try and punt: **Plays** → Kicks."))
    with _tt[5]:
        _tend_downs = st.segmented_control("Downs", list(TENDENCY_DOWNS), default="All downs",
                                           key="_tend_downs", label_visibility="collapsed",
                                           persist_state="page") or "All downs"
        _tend_base = leagues.tendency_baselines(league, season).get(_tend_downs, {})
        _tend_air = has_air_yards(revealed)
        _tend_any = False
        col_a, col_h = st.columns(2)
        for col, team in [(col_a, away), (col_h, home)]:
            with col:
                st.markdown(f"**{team}**")
                _runs = run_tendencies(revealed, team, league.run_gaps, TENDENCY_DOWNS[_tend_downs])
                _passes = pass_tendencies(revealed, team, TENDENCY_DOWNS[_tend_downs], _tend_air)
                st.caption(f"Runs · {_runs['Plays'].sum()} with a direction")
                if _runs["Plays"].sum():
                    st.plotly_chart(run_tendency_figure(_runs, _tend_base.get("runs")), width='stretch',
                                    config={"displayModeBar": False})
                st.caption(f"Passes · {_passes['Plays'].sum()} with a direction")
                if _passes["Plays"].sum():
                    st.plotly_chart(pass_tendency_figure(_passes, _tend_base.get("air" if _tend_air else "text")), width='stretch',
                                    config={"displayModeBar": False})
                _tend_any = _tend_any or bool(_runs["Plays"].sum() or _passes["Plays"].sum())
        if _tend_any:
            _gap_note = " (LE = left end … Mid … RE = right end)" if league.run_gaps else ""
            st.caption("From the offense's side: left is the quarterback's left. Runs: share of designed "
                       f"runs (no kneels or scrambles), under each gap{_gap_note} its carries · yards per "
                       "carry; the grey dash is the league's share. Passes: attempts · share, completions · "
                       "EPA/play, by air yards past the line of scrimmage"
                       + ("" if _tend_air else " (this feed has none, so by the play text's short/deep)")
                       + "; sacks aren't thrown, so they're out. Plays whose text names no direction "
                       "are left out. Colors are EPA/play (green above 0, red below). League = "
                       f"{league.baseline_label}.")
        elif not revealed.empty:
            st.caption("This game's play text gives no run or pass directions.")
    with _tt[6]:
        # Over the revealed plays only, like every section: the charting is per play
        # (FTN's rows by play id, the text's formation), so it grows snap by snap and
        # nothing past the cursor is read. Whether FTN has charted the game at all is
        # a fact about the data (loaded.charted), not about what happened in it.
        _charting_block(ranks=full_game)

# ---------- Players ----------
# Each team's leaders side by side, one kind at a time: passing, rushing,
# receiving, defense, then the kickers and punters. Not offered with Hide
# player leaders (Spoiler shield).
elif _area == "Players":
    _player_baselines = leagues.player_baselines(league, season)
    st.caption(f"SR%, aDOT and EPA/play colors show percentile vs player games in the "
               f"{league.baseline_label} · green = top · red = bottom · only players with "
               f"{PLAYER_MIN_PLAYS['passing']}+ dropbacks, {PLAYER_MIN_PLAYS['rushing']}+ "
               f"carries or {PLAYER_MIN_PLAYS['receiving']}+ targets are colored"
               + (" · Yr: class year on the season's roster" if class_years else "")
               + (f" · {draft_note(season)}" if draft_board else ""))
    for _kind, _n in [("passing", 3), ("rushing", 4), ("receiving", 8), ("defense", 10)]:
        st.subheader(_kind.capitalize())
        for col, team in zip(st.columns(2), (away, home)):
            with col:
                st.markdown(f"**{team}**")
                if _kind == "defense":
                    _lead_df = top_defenders(revealed, team, _n, drop=missing_stats)
                else:
                    _lead_df = top_players(revealed, team, _kind, _n, drop=missing_stats)
                _lead_df = with_draft(with_class_year(_lead_df, class_years, team), draft_board, team)
                if _lead_df.empty:
                    st.caption("No data yet")
                elif _kind == "defense":
                    stat_table(style_defense_table(_lead_df), hide_index=True)
                else:
                    # Scrambles in a table of their own: as columns they'd run off
                    # the side of a half-width passing table.
                    _scr_cols = [c for c in SCRAMBLE_COLS if c in _lead_df.columns]
                    stat_table(style_player_table(_lead_df.drop(columns=_scr_cols), _kind,
                                                  _player_baselines), hide_index=True)
                    if _scr_cols:
                        _scr_df = _lead_df.loc[_lead_df["Scr EPA/play"].notna(), ["Player", *_scr_cols]]
                        if not _scr_df.empty:
                            st.caption("Scrambles")
                            stat_table(scramble_table(_scr_df), hide_index=True)
        if _kind == "passing" and "Scr" not in missing_stats:
            st.caption("Scrambles count as carries in Rushing, not in the passing numbers; uncolored, "
                       "since a game has only a few.")
    st.subheader("Kicking and punting")
    col_a, col_h = st.columns(2)
    for col, team in [(col_a, away), (col_h, home)]:
        with col:
            st.markdown(f"**{team}**")
            for _label, _st_df in [("Kicking", top_kickers(revealed, team)),
                                   ("Punting", top_punters(revealed, team))]:
                st.caption(_label)
                if not _st_df.empty:
                    stat_table(style_kicking_table(with_draft(with_class_year(
                        _st_df, class_years, team), draft_board, team)), hide_index=True)
                else:
                    st.caption("None yet")
    st.caption("FG and its distance bands: made/attempted · Long: longest made (yds) · FG EPA / "
               "Punt EPA: expected points his tries or punts added · Avg / Net: gross and net yards "
               "per punt (net takes off the return and 20 a touchback) · In20: punts that left the "
               "receiver inside his 20 · TB: touchbacks.")
    st.subheader("Usage")
    _tackles = "Tackles" not in missing_stats
    for col, team in zip(st.columns(2), (away, home)):
        with col:
            st.markdown(f"**{team}**")
            _use = usage_table(revealed, team)
            if _use.empty:
                st.caption("No carries or targets yet")
            else:
                stat_table(style_usage_table(with_draft(with_class_year(
                    _use, class_years, team), draft_board, team)), hide_index=True)
                st.caption(f"Concentration (HHI): targets {share_hhi(_use['Tgt %']):.2f} · "
                           f"opportunities {share_hhi(_use['Opp %']):.2f}")
            if _tackles:
                _duse = defense_usage_table(revealed, team)
                st.caption("Tackles")
                if _duse.empty:
                    st.caption("None yet")
                else:
                    stat_table(style_usage_table(with_draft(with_class_year(
                        _duse, class_years, team), draft_board, team)), hide_index=True)
    st.caption(" · ".join(f"{k}: {v}" for k, v in USAGE_GLOSSARY.items())
               + " · HHI: the sum of the squared shares, 1 = one player got them all, 0.20 = "
               "five evenly"
               + (" · Tkl: solo + assists on scrimmage plays, each assist a full tackle; "
                  "Share: his part of the team's" if _tackles else ""))
    # Each offense against the other's defense as they stood going into the
    # game (NFL 2025 on): the last depth chart dated before game day, the
    # week's injury report, snap shares from the teams' earlier games and last
    # season's personnel usage, so nothing from this game or after it shows.
    _avail = league.availability(season)
    _gameday = game_row.get("gameday")
    if _avail.source and isinstance(_gameday, str) and pd.notna(game_row.get("week")):
        _chart = formation.load_depth_chart(season, before=_gameday)
        if not _chart.empty:
            with st.expander("🏈 Formation", expanded=True, key="_exp_formation"):
                _wk = str(game_id)[:7]  # "2025_05": season and week, sorts by week
                _snap_ids = {t: [g for g in _avail.snaps.loc[_avail.snaps["team"] == t, "game_id"].unique()
                                 if str(g)[:7] < _wk] if not _avail.snaps.empty else []
                             for t in (away, home)}
                formation.section(_chart, _avail, season, away, home, int(game_row["week"]),
                                  lambda t: _names.get(t, t), dict(zip((away, home), MATCHUP_TINTS)),
                                  formation.load_personnel(season, earlier=True), "_form",
                                  snap_games=_snap_ids, chart_note="last pre-game",
                                  snaps_note="in its games before this one",
                                  persist_state="page")

# ---------- AI ----------
# On request: a spoiler-free preview of the game, a summary of what's been
# unlocked so far, and two analysts talking it over (the booth).
elif _area == "AI":
    # ---------- Spoiler-free preview ----------
    # The Matchup page's preview of this game, written from the season before it:
    # leagues.pregame() takes only the weeks ahead of the game's own, so nothing
    # of this game or later ones can show, and it doesn't depend on the cursor.
    # The job runs as the game summary's does (on_click records the request, the
    # first run to get here builds the context and starts the worker, a fragment
    # polls for the result), under its own `_pv_` keys.
    _PREGAME_POLL_SECS = 3
    _providers = game_summary.configured_providers(_setting)
    _pv_key = (league.name, season, game_id)
    _pv_job = st.session_state.get("_pv_job")
    if st.session_state.get("_pv_requested") not in (None, _pv_key) or (
            _pv_job is not None and "_pv_requested" in st.session_state):
        del st.session_state["_pv_requested"]
    st.subheader("🔮 Before kickoff", anchor="preview")
    st.caption("A spoiler-free preview, from the season before this game.")
    if not _providers:
        st.caption("Add `MOONSHOT_API_KEY` (Kimi) or `ANTHROPIC_API_KEY` (Claude) to "
                   "`.streamlit/secrets.toml` or the environment to get a preview of the game.")
    else:
        # The default provider (SUMMARY_PROVIDER, else Kimi, else the one with a key).
        _pv_prov = next(iter(_providers))
        st.button("Writing the preview…" if _pv_job is not None and _pv_job["key"] == _pv_key
                       else ("Update preview" if _pv_key in st.session_state.get("_pv_previews", {})
                             else "Preview this game"),
                       disabled=_pv_job is not None,
                       on_click=lambda k=_pv_key: st.session_state.update(_pv_requested=k),
                       help="Uses only the games played before this one (the season numbers, "
                            "injury reports and betting line), never this game or any after it.")
        if st.session_state.get("_pv_requested") == _pv_key:
            with st.spinner("Reading the season so far…"):
                _pg = leagues.pregame(league, season, stamp, game_row)
            if _pg.context is None:
                st.session_state["_pv_error"] = {"key": _pv_key, "text": _pg.reason}
            else:
                _future, _progress = game_summary.submit_preview(_pg.context, _providers[_pv_prov])
                st.session_state["_pv_job"] = {"future": _future, "progress": _progress, "key": _pv_key,
                                               "started": time.time(), "matchups": _pg.matchups,
                                               "selection": _pg.context.selection}
                st.session_state.pop("_pv_error", None)
            del st.session_state["_pv_requested"]
            st.rerun()  # redraw the button as busy, and start the fragment polling


    @st.fragment(run_every=_PREGAME_POLL_SECS if "_pv_job" in st.session_state else None)
    def _pregame_result() -> None:
        """The preview, or that it's being written, or why it can't be."""
        job = st.session_state.get("_pv_job")
        if job and job["future"].done():
            try:
                res = job["future"].result()
            except Exception as e:  # SummaryError, or anything the worker didn't expect
                st.session_state["_pv_error"] = {
                    "key": job["key"],
                    "text": str(e) if isinstance(e, game_summary.SummaryError) else f"The preview failed: {e}"}
            else:
                st.session_state["_pv_previews"] = {
                    **st.session_state.get("_pv_previews", {}),
                    job["key"]: {"text": res.text, "model": res.model, "selection": job["selection"],
                                 "matchups": job["matchups"]}}
            del st.session_state["_pv_job"]
            st.rerun()  # a full run: the button frees up, and polling stops
        if job and job["key"] == _pv_key:
            with st.status(f"🔮 {job['progress'].status}… ({time.time() - job['started']:.0f}s)",
                           state="running"):
                st.caption("The preview shows up here when it's ready; you can keep watching meanwhile.")
        err = st.session_state.get("_pv_error")
        if err and err["key"] == _pv_key:
            st.info(err["text"])
        preview = st.session_state.get("_pv_previews", {}).get(_pv_key)
        if preview:
            # Open when written; the viewer can fold it away, and it stays folded
            # (keyed) through reruns and later previews.
            with st.expander("🔮 Preview", expanded=True, key="_exp_ai_preview"):
                st.markdown(preview["text"])
                st.caption(f"{preview['model']} · {preview['selection']}")
            with st.expander("The numbers behind it"):
                _tints = dict(zip((away, home), MATCHUP_TINTS))
                for off, def_ in ((away, home), (home, away)):
                    st.markdown(f"**When {off} has the ball** · {off} offense vs {def_} defense")
                    stat_table(style_matchup_table(preview["matchups"][off], off, def_, _tints))
                st.caption("Season numbers before this game, as on the Matchup page: each value with its "
                           "place among the teams, **Edge** the percentile points by which the better "
                           "unit leads, **Proj.** a guess for the game.")


    _pregame_result()

    # ---------- AI game summary ----------
    # An agent reads the same stats as the sections below, built from `revealed`
    # only, and explains the score so far. It runs only when asked, and the result
    # is kept until the next request.
    #
    # A full rerun stops the running script and starts a new one at once
    # (Streamlit's runner.fastReruns), and a live game reruns every 10-30 s while
    # a summary takes a minute or more. So nothing here waits on one run:
    # - the click is recorded by the button's on_click callback, which runs at the
    #   start of the click's run, in `_summary_requested` (game id). The first run
    #   to get this far with it set starts the job, so a click whose run is cut
    #   short still counts;
    # - the summary is written on a worker thread (game_summary.submit), kept in
    #   `_summary_job` with where the viewer was;
    # - the result is shown by a fragment that, while a job is out, reruns on its
    #   own every few seconds to collect it. Fragment reruns never cancel a full
    #   run (they queue behind it), so they can't starve the page the way polling
    #   with full reruns can when runs are slow, and they work on replays, where
    #   nothing else reruns the page.
    # The button stays outside the fragment: a fragment click queued behind a slow
    # full run is dropped when the next full rerun replaces it.
    # State is written before what it replaces is cleared, so a run cut off in
    # between leaves work to redo, never a lost click or result.
    _SUMMARY_POLL_SECS = 3


    def _game_context() -> game_summary.GameContext:
        """What the AI summary and the booth may look at: the sections' stats,
        built from `revealed` only."""
        _season_baselines = leagues.stat_baselines(league, season)
        _stats = team_stats(revealed, home, away)
        _sit, _sit_n = situational_success_rate(revealed, home, away)
        _line = line_play_stats(revealed, home, away, drop=_line_drop)
        return game_summary.GameContext(
            home=home, away=away, revealed=revealed,
            league=league.key,
            line_play=_line,
            line_pct=stat_percentiles(_line, leagues.line_baselines(league, season),
                                      LINE_LOWER_IS_BETTER),
            run_gaps=league.run_gaps,
            tendency_baselines=leagues.tendency_baselines(league, season),
            records=records.summary_records(_records), records_note=_record_tip,
            boxscore=boxscore(revealed, home, away),
            scoring=scoring_timeline(revealed, home, away),
            team_stats=_stats, team_pct=stat_percentiles(_stats, _season_baselines,
                                                            final=game_over(revealed)),
            situational=_sit, situational_counts=_sit_n,
            drives=drive_chart(revealed),
            top_wpa=top_plays_wpa(revealed, home, away),
            explosive=explosive_plays(revealed),
            leaders={
                **{(t, k): with_draft(with_class_year(top_players(revealed, t, k, n, drop=missing_stats),
                                                      class_years, t), draft_board, t)
                   for t in (away, home)
                   for k, n in (("passing", 3), ("rushing", 4), ("receiving", 8))},
                **{(t, "defense"): with_draft(with_class_year(top_defenders(revealed, t, 10,
                                                                            drop=missing_stats),
                                                              class_years, t), draft_board, t)
                   for t in (away, home)},
            },
        )



    st.subheader("🧠 Why the score is what it is")
    _providers = game_summary.configured_providers(_setting)
    _job = st.session_state.get("_summary_job")
    # A request made on another game (the viewer switched since) or while a job
    # is already out is dropped.
    if st.session_state.get("_summary_requested") not in (None, game_id) or (
            _job is not None and "_summary_requested" in st.session_state):
        del st.session_state["_summary_requested"]
    if not _providers:
        st.caption("Add `MOONSHOT_API_KEY` (Kimi) or `ANTHROPIC_API_KEY` (Claude) to "
                   "`.streamlit/secrets.toml` or the environment to get an AI summary of "
                   "what you've watched.")
    elif revealed.empty:
        st.caption("No plays revealed yet.")
    else:
        _prov = next(iter(_providers))  # the default provider, as for the preview
        _has_summary = (st.session_state.get("_summary") or {}).get("game_id") == game_id
        st.button("Writing the summary…" if _job is not None and _job["game_id"] == game_id
                        else ("Update summary" if _has_summary else "Explain the score so far"),
                        disabled=_job is not None,
                        on_click=lambda gid=game_id: st.session_state.update(_summary_requested=gid),
                        help="Only the plays you've unlocked are sent to the model.")
        if st.session_state.get("_summary_requested") == game_id:
            _ctx = _game_context()
            _future, _progress = game_summary.submit(_ctx, _providers[_prov])
            st.session_state["_summary_job"] = {
                "future": _future, "progress": _progress,
                "game_id": game_id, "started": time.time(),
                "anchor": cursor_anchor(timeline, cursor_idx),
                "as_of": f"{game_summary.game_status(revealed)[0]}, play {cursor_idx + 1}",
            }
            st.session_state.pop("_summary_error", None)
            del st.session_state["_summary_requested"]
            st.rerun()  # redraw the button as busy, and start the fragment polling


    @st.fragment(run_every=_SUMMARY_POLL_SECS if "_summary_job" in st.session_state else None)
    def _summary_result() -> None:
        """The summary, or that it's being written, or why it failed."""
        job = st.session_state.get("_summary_job")
        if job and job["future"].done():
            try:
                res = job["future"].result()
            except Exception as e:  # SummaryError, or anything the worker didn't expect
                st.session_state["_summary_error"] = {
                    "game_id": job["game_id"],
                    "text": str(e) if isinstance(e, game_summary.SummaryError) else f"The summary failed: {e}"}
            else:
                st.session_state["_summary"] = {
                    "game_id": job["game_id"], "text": res.text, "model": res.model,
                    "anchor": job["anchor"], "as_of": job["as_of"]}
            del st.session_state["_summary_job"]
            st.rerun()  # a full run: the button frees up, and polling stops
        if job and job["game_id"] == game_id:
            # What the agent is doing right now, and the lookups it has done.
            p = job["progress"]
            with st.status(f"🧠 {p.status}… ({time.time() - job['started']:.0f}s)",
                           state="running", expanded=True):
                for step in p.steps:
                    st.markdown(f"✓ {step}")
                st.caption("The summary shows up here when it's ready; you can keep watching meanwhile.")
        err = st.session_state.get("_summary_error")
        if err and err["game_id"] == game_id:
            st.error(err["text"])
        summary = st.session_state.get("_summary")
        # Show a summary only for this game and only up to the unlocked edge. Moving the
        # clock inputs back lowers that edge and hides it until you get there again.
        if summary and summary["game_id"] == game_id and summary["anchor"] <= cursor_anchor(timeline, cursor_max):
            with st.expander("🧠 Summary", expanded=True, key="_exp_ai_summary"):
                st.markdown(summary["text"])
                note = f"As of {summary['as_of']} · {summary['model']}"
                if summary["anchor"] != cursor_anchor(timeline, cursor_idx):
                    note += " · you've moved since, press Update summary to catch it up"
                st.caption(note)


    _summary_result()

    # ---------- The booth ----------
    # Two AI analysts talk the game over, one per team (game_summary.discuss()),
    # and the viewer can jump in from the chat box (game_summary.reply(): each
    # analyst answers once). Same flow and spoiler gate as the summary, under
    # `_talk_` keys: a callback records the request, the first run to get here
    # starts the worker, and a polling fragment shows each line as it's written.
    # `_talks[game_id]` keeps every conversation of the session, oldest first, each
    # with the anchor it was written at; one is shown only while that anchor is
    # within the unlocked edge. Each can be downloaded as Markdown, which is how
    # a conversation outlives the session.
    _TALKS_KEPT = 10
    st.subheader("🎙️ The booth", anchor="booth")
    _talk_job = st.session_state.get("_talk_job")
    _talk_edge = cursor_anchor(timeline, cursor_max) if not revealed.empty else None
    _talks = st.session_state.setdefault("_talks", {}).get(game_id, [])


    def _visible_talk(i: int) -> bool:
        return _talk_edge is not None and _talks[i]["anchor"] <= _talk_edge


    # The talk a jump-in adds to: the latest one, if it's shown.
    _talk_base = len(_talks) - 1 if _talks and _visible_talk(len(_talks) - 1) else None
    # A request made on another game or while a job is out is dropped.
    for _k in ("_talk_requested", "_talk_reply"):
        _req = st.session_state.get(_k)
        if _req is not None and (_req[0] != game_id or _talk_job is not None):
            del st.session_state[_k]
    _booth_ready = bool(_providers) and not revealed.empty
    if not _providers:
        st.caption("Add `MOONSHOT_API_KEY` (Kimi) or `ANTHROPIC_API_KEY` (Claude) to "
                   "`.streamlit/secrets.toml` or the environment to have two AI analysts "
                   "talk the game over.")
    elif revealed.empty:
        st.caption("No plays revealed yet.")
    else:
        _speakers = game_summary.DEBATE_SPEAKERS
        st.button("They're talking…" if _talk_job is not None and _talk_job["game_id"] == game_id
                  else ("New conversation" if _talk_base is not None else "Let them talk it over"),
                  disabled=_talk_job is not None,
                  on_click=lambda gid=game_id: st.session_state.update(_talk_requested=(gid,)),
                  help=f"{_speakers[0]} covers {away}, {_speakers[1]} covers {home}. "
                       "Only the plays you've unlocked are sent to the models. The conversation "
                       "before is kept below.")


    def _start_talk(kind: str, fan_text: str = "") -> None:
        ctx, provs = _game_context(), list(_providers.values())
        if kind == "reply":
            base = _talks[_talk_base]["lines"] if _talk_base is not None else []
            future, progress = game_summary.submit_reply(ctx, provs, base, fan_text)
        else:
            future, progress = game_summary.submit_discussion(ctx, provs)
        st.session_state["_talk_job"] = {
            "future": future, "progress": progress, "game_id": game_id, "started": time.time(),
            "kind": kind, "base": _talk_base if kind == "reply" else None,
            "anchor": cursor_anchor(timeline, cursor_idx),
            "as_of": f"{game_summary.game_status(revealed)[0]}, play {cursor_idx + 1}",
        }
        st.session_state.pop("_talk_error", None)


    if _booth_ready and st.session_state.get("_talk_requested"):
        _start_talk("new")
        del st.session_state["_talk_requested"]
        st.rerun()


    def _booth_lines(lines) -> None:
        """The lines as chat bubbles: each analyst with the logo of the team
        covered, the viewer's own lines as "You"."""
        for ln in lines:
            if ln.speaker == game_summary.FAN:
                with st.chat_message("user", avatar="🗣️"):
                    st.markdown(f"**You** · {ln.text}")
                continue
            logo = team_logos.get(ln.team) or None
            with st.chat_message(ln.speaker, avatar=logo or ("🟠" if ln.team == away else "🔵")):
                st.markdown(f"**{ln.speaker}** · {_names.get(ln.team, ln.team)}")
                st.markdown(ln.text)


    def _talk_download(talk: dict, n: int) -> None:
        title = f"The booth: {_names.get(away, away)} at {_names.get(home, home)}, {season}"
        st.download_button(
            "💾 Save conversation", key=f"_talk_dl_{game_id}_{n}", on_click="ignore",
            data=game_summary.discussion_markdown(talk["lines"], title, talk["as_of"], _names),
            file_name=f"booth_{season}_{away}_at_{home}_{n + 1}.md", mime="text/markdown")


    @st.fragment(run_every=_SUMMARY_POLL_SECS if "_talk_job" in st.session_state else None)
    def _booth_result() -> None:
        """The conversation, the one being written, or why it failed."""
        job = st.session_state.get("_talk_job")
        if job and job["future"].done():
            try:
                res = job["future"].result()
            except Exception as e:
                st.session_state["_talk_error"] = {
                    "game_id": job["game_id"],
                    "text": str(e) if isinstance(e, game_summary.SummaryError) else f"The booth failed: {e}"}
            else:
                talks = list(st.session_state["_talks"].get(job["game_id"], []))
                models = {ln.model for ln in res.lines if ln.model}
                if job["base"] is not None and job["base"] < len(talks):
                    old = talks[job["base"]]
                    later = job["anchor"] >= old["anchor"]
                    talks[job["base"]] = {
                        "lines": res.lines, "models": sorted(models | set(old["models"])),
                        "anchor": job["anchor"] if later else old["anchor"],
                        "as_of": job["as_of"] if later else old["as_of"]}
                else:
                    talks = (talks + [{"lines": res.lines, "models": sorted(models),
                                       "anchor": job["anchor"], "as_of": job["as_of"]}])[-_TALKS_KEPT:]
                st.session_state["_talks"] = {**st.session_state["_talks"], job["game_id"]: talks}
            del st.session_state["_talk_job"]
            st.rerun()
        if job and job["game_id"] == game_id:
            p = job["progress"]
            # Lines written so far, behind the same gate as a finished talk.
            if _talk_edge is not None and job["anchor"] <= _talk_edge and p.lines:
                with st.expander(f"🎙️ Conversation ({len(p.lines)} lines)", expanded=True,
                                 key="_exp_ai_booth"):
                    _booth_lines(list(p.lines))
            with st.status(f"🎙️ {p.status}… ({time.time() - job['started']:.0f}s)", state="running"):
                for step in p.steps:
                    st.markdown(f"✓ {step}")
        else:
            err = st.session_state.get("_talk_error")
            if err and err["game_id"] == game_id:
                st.error(err["text"])
            if _talk_base is not None:
                talk = _talks[_talk_base]
                with st.expander(f"🎙️ Conversation ({len(talk['lines'])} lines)", expanded=True,
                                 key="_exp_ai_booth"):
                    _booth_lines(talk["lines"])
                    note = f"As of {talk['as_of']} · {' & '.join(talk['models'])}"
                    if talk["anchor"] != cursor_anchor(timeline, cursor_idx):
                        note += " · you've moved since: jump in or start a new conversation to catch them up"
                    st.caption(note)
                    _talk_download(talk, _talk_base)
        earlier = [i for i in range(len(_talks)) if i != _talk_base and _visible_talk(i)]
        if earlier:
            with st.expander(f"Earlier conversations ({len(earlier)})", key="_exp_talks"):
                for i in reversed(earlier):
                    st.markdown(f"**As of {_talks[i]['as_of']}**")
                    _booth_lines(_talks[i]["lines"])
                    _talk_download(_talks[i], i)
                    st.divider()


    _booth_result()

    # Jump in: the viewer's line goes into the conversation shown (or starts one)
    # and both analysts answer it. Outside the fragment, as the buttons are.
    if _booth_ready:
        with st.container(key="booth_say"):
            st.chat_input(
                f"Jump in: ask {' and '.join(game_summary.DEBATE_SPEAKERS)} something", key="_talk_say",
                max_chars=game_summary.FAN_MAX_CHARS, disabled=_talk_job is not None,
                on_submit=lambda gid=game_id: st.session_state.update(
                    _talk_reply=(gid, st.session_state.get("_talk_say") or "")))
        _req = st.session_state.get("_talk_reply")
        if _req and _req[1].strip():
            _start_talk("reply", _req[1])
            del st.session_state["_talk_reply"]
            st.rerun()
        st.session_state.pop("_talk_reply", None)
