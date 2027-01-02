"""The welcome: a first visit's setup, in a dialog over the replay page.

It asks how the app will be used and sets the page up for it:
- **Replay a game spoiler-free**: the game picked here from kickoff, the
  default shields, and on request the spoiler line at the game's week
  (`spoilers.py`) for a viewer behind on the week's other games too;
- **Follow a game live**: a game in progress (ESPN's scoreboard says "in")
  with Follow live on at the delay picked here;
- **Just the numbers**: a game's Full game with the shields off, or another
  page (Team stats, Player stats, Matchup, Season simulation) in the league picked here.

The page opens it (`show()`) on a session's first run when the link carries
no setup, no other page has been opened this session and the browser has no
`COOKIE` from an earlier visit (`remember()`, set once it has been shown),
and again from the sidebar's "Show the welcome again". It writes the page's
own state: the session's URL values (`url`), `_game_id`, `_v_follow`,
`_full_confirmed`, `_live_asked`, `_spoiler`. UI only, outside
`leagues._CODE_FILES` like rosters.py.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import leagues
import scoreboard
import spoilers

COOKIE = "replay_welcomed_1d"
# The year-long cookie before COOKIE_DAYS was 1: renamed so those browsers see
# the welcome again, and deleted by remember().
OLD_COOKIE = "replay_welcomed"
COOKIE_DAYS = 1  # the welcome shows again a day later

MODES = {
    "replay": ("🙈 Replay a game spoiler-free",
               "Watching a recording or on delay: the stats unlock play by play as you "
               "catch up, and nothing past your spot shows."),
    "live": ("🔴 Follow a game live",
             "Watching as it airs: new plays appear on their own, held back so the "
             "feed can't run ahead of your TV or stream."),
    "stats": ("📊 Just the numbers",
              "Games you've seen or don't mind having spoiled: full box scores, "
              "season stats, matchups."),
}
# Just the numbers: what to look at. A page's entry is (path, its League radio's key).
STATS_VIEWS = {
    "game": "📋 A game's full box score and stats",
    "teams": "📊 Team stats over a season",
    "players": "🏃 Player stats over a season",
    "matchup": "🆚 Matchup: an upcoming game, side by side",
    "sim": "🎲 Season simulation: playoff odds",
}
STATS_PAGES = {
    "teams": ("app_pages/1_Team_stats.py", "_ss_league"),
    "players": ("app_pages/2_Player_stats.py", "_ss_league"),
    "matchup": ("app_pages/3_Matchup.py", "_mu_league"),
    "sim": ("app_pages/4_Season_simulation.py", "_sim_league"),
}


def _dismissed() -> None:
    st.session_state["_welcome"] = False


def _pick_game(games: pd.DataFrame) -> pd.Series:
    """Week and Game boxes, the latest week first, as in the sidebar."""
    weeks = list(dict.fromkeys(games["week_label"]))
    week = st.selectbox("Week", weeks, index=len(weeks) - 1)
    games = games[games["week_label"] == week]
    label = st.selectbox("Game", games["label"].tolist(),
                         help="Type to search, e.g. a team's abbreviation.")
    return games[games["label"] == label].iloc[0]


def _started(league, games: pd.DataFrame) -> pd.DataFrame:
    """`games` less those ESPN's scoreboard has yet to kick off: the lists
    take a day's games from midnight, and one not started has no plays."""
    pre = {g.event_id for g in leagues.load_scoreboard(league.key) if g.state == "pre"}
    if not pre or games.empty:
        return games
    ids = games[league.espn_id_col].map(scoreboard._event_id)
    return games[~(games["source"].eq("live") & ids.isin(pre))]


def live_games(league, games: pd.DataFrame) -> pd.DataFrame:
    """The listed games being played right now: ESPN's scoreboard has them
    "in" (halftime too). Without the scoreboard, every game listed as live,
    some of which may be about to start or just over."""
    live = games[games["source"] == "live"]
    board = leagues.load_scoreboard(league.key)
    if board and not live.empty:
        on = {g.event_id for g in board if g.state == "in"}
        live = live[live[league.espn_id_col].map(scoreboard._event_id).isin(on)]
    return live


def _next_kickoff(league) -> str | None:
    """"BUF @ KC, Sun 4:25 PM" for the scoreboard's next game, if any."""
    pre = [g for g in leagues.load_scoreboard(league.key) if g.state == "pre"]
    if not pre:
        return None
    g = min(pre, key=scoreboard._kickoff)
    return f"{g.away.abbr} @ {g.home.abbr}, {g.status}"


@st.dialog("👋 Welcome", width="medium", on_dismiss=_dismissed)
def show(url: dict, season: int) -> None:
    """The welcome. `url` is the page's session copy of the link's values
    (`_url`), which seed the sidebar's widgets; `season` the sidebar's."""
    st.write("Follow football on delay without spoilers, or dig into the numbers. "
             "Pick how you'll use it and the app is set up for you. Everything can "
             "be changed later in the sidebar.")
    names = list(leagues.LEAGUES)
    name = st.radio("League", names, horizontal=True,
                    index=names.index(url["league"]) if url.get("league") in names else 0)
    league = leagues.LEAGUES[name]
    mode = st.radio("What do you want to do?", list(MODES), format_func=lambda m: MODES[m][0],
                    captions=[c for _, c in MODES.values()])
    view = "game"
    if mode == "stats":
        view = st.radio("Look at", list(STATS_VIEWS), format_func=STATS_VIEWS.get)

    row, behind, delay = None, False, 45
    if view == "game":
        with st.spinner("Loading the games..."):
            try:
                games = league.games(season, league.stamp())
            except leagues.GameLoadError as e:
                st.error(str(e))
                games = pd.DataFrame()
        games = _started(league, games)
        if mode == "live":
            games = live_games(league, games) if not games.empty else games
            if games.empty:
                nxt = _next_kickoff(league)
                st.info(f"No {name} game is being played right now."
                        + (f" Next kickoff: {nxt}." if nxt else "")
                        + " Pick **Replay a game spoiler-free** to watch one from kickoff.")
            else:
                label = st.selectbox("Game", games["label"].tolist())
                row = games[games["label"] == label].iloc[0]
                delay = st.slider("Your broadcast runs behind the feed by (seconds)",
                                  min_value=0, max_value=180, value=45, step=5,
                                  help="Cable is usually close to live; streaming apps "
                                       "often run 30–90s behind.")
        elif not games.empty:
            row = _pick_game(games)
            if mode == "replay":
                behind = st.checkbox(
                    "I haven't seen this week's other results either",
                    help="Sets 🙈 Hide results from to this game's week: the replay lists "
                         "no later weeks, and the season pages, Matchup and the Season "
                         "simulation count only the weeks before it. Change it in the "
                         "sidebar any time.")
                st.caption("You start at kickoff. Step with **▶ Next play** as your "
                           "broadcast goes, or set the clock in the sidebar.")
            else:
                st.caption("Every play is unlocked: the final score and all the stats.")

    start, skip = st.columns(2)
    go = start.button("Start", type="primary", width="stretch",
                      disabled=view == "game" and row is None)
    if skip.button("I'll set it up myself", width="stretch"):
        _dismissed()
        st.rerun()
    if not go:
        return
    _dismissed()
    # Just the numbers: nothing to hide, on this page or another.
    store = st.session_state.setdefault("_spoiler", {})
    if mode == "stats":
        url["hide"] = "none"  # the shields off, the other games' ticker shown
        store[(league.key, season)] = None
    elif url.get("hide") == "none":
        url.pop("hide")  # back to the default shields
    if view in STATS_PAGES:
        page, key = STATS_PAGES[view]
        st.session_state[key] = name
        st.switch_page(page)

    url["league"] = name
    url["season"] = str(season)
    game_id = row["game_id"]
    if st.session_state.get("_game_id") != game_id:
        # A new game starts at kickoff (the sidebar's clock would carry over).
        url["q"], url["clock"] = "Q1", "15:00"
        st.session_state["_v_clock"] = "15:00"
    st.session_state["_game_id"] = game_id
    st.session_state["_full_confirmed"] = mode == "stats"  # copied onto Full game
    st.session_state["_v_follow"] = mode == "live"
    if mode == "live":
        st.session_state.pop("_v_delay", None)  # starts from the URL's value
        url["delay"] = str(delay)
    # Answered here: the page doesn't also ask whether to follow it live.
    st.session_state.setdefault("_live_asked", set()).add(game_id)
    if mode == "replay":
        store[(league.key, season)] = (
            int(spoilers.game_weeks(league, row.to_frame().T).iloc[0]) if behind else None)
    st.rerun()


def remember() -> None:
    """Tell the browser the welcome has been seen, so a visit with a bare
    link within `COOKIE_DAYS` skips it (read back through
    `st.context.cookies`); after that it shows again."""
    st.html(f"""<script>
document.cookie = "{COOKIE}=1; max-age={COOKIE_DAYS * 86400}; path=/; SameSite=Lax";
document.cookie = "{OLD_COOKIE}=; max-age=0; path=/; SameSite=Lax";
</script>""", unsafe_allow_javascript=True)
