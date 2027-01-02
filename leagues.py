"""
Where each league's games come from, behind one interface.

A `League` lists a season's games, loads one as play-by-play in the app's
layout (`replay_core.PBP_COLS`), and supplies team colors/logos/nicknames and
the play-by-play its percentile baselines are built from. The page picks one
with the sidebar's League radio and otherwise never branches on the league.

- NFL: nflverse's published nflfastR pbp, read with nflreadpy (nflverse's
  successor to nfl_data_py, which can't run on pandas 2), and for games it
  hasn't published yet ESPN's live feed (live_feed.py) with nflfastR's models
  (nflfastr_models.py).
- College football: sportsdataverse's published pbp (cfb_feed.py), and for
  games it hasn't published yet ESPN's live feed run through sportsdataverse's
  own processing (cfb_feed.live_raw).

The loaders here are cached with Streamlit; the modules they call aren't.
"""

import hashlib
import json
import os
import pickle
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import nflreadpy
import numpy as np
import pandas as pd
import requests
import streamlit as st
from nflreadpy.config import update_config

import bucket
import cfb_feed
import cfb_models
import game_summary
import live_feed
import nflfastr_models
import replay_core as core
import season_store
import scoreboard


class GameLoadError(Exception):
    """Nothing could be loaded; the message says why, for the sidebar.
    `transient`: the data exists but couldn't be downloaded just now (an
    outage), so trying again later can work."""

    def __init__(self, message: str, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class SeasonNotPublished(ValueError):
    """nflverse has no play-by-play file for the season (yet)."""


class DownloadFailed(ValueError):
    """The season's file is there, but downloading it failed (GitHub timing
    out, a network error): not a reason to say the season has no games."""


@dataclass
class LoadedGame:
    pbp: pd.DataFrame           # PBP_COLS layout, one row per play, in game order
    live_state: str             # ESPN's "pre" / "in" / "post"
    notes: list[str]            # sidebar captions about where the data comes from
    warning: str | None = None  # something the viewer should know (e.g. no models)
    # FTN has charted the game, and `pbp` carries it (core.with_charting); a
    # fact about the data, not the game, so the replay can say so up front
    charted: bool = False


@dataclass
class Availability:
    """Who's hurt and how much each player plays (replay_core's Availability
    section); empty frames where a league has none."""
    injuries: pd.DataFrame      # weekly injury reports, one row per player and week
    snaps: pd.DataFrame         # snap counts per player and game, with gsis_id
    starters: pd.Series         # gsis id → slot on the team's latest depth chart
    short_names: pd.Series      # gsis id → short name ("T.Edwards")
    roster: pd.DataFrame = field(default_factory=pd.DataFrame)  # weekly rosters: team, week, gsis_id, status
    source: str = ""            # where they come from, for captions; "" when the league has none
    as_of: str = ""             # when the injury reports were last rebuilt


NO_AVAILABILITY = Availability(pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=object),
                               pd.Series(dtype=object))


@dataclass(frozen=True)
class League:
    """What the page needs from a league. Subclasses fill in the methods."""
    name: str                   # the sidebar's League option
    key: str                    # game_summary's league key
    title: str
    first_season: int
    broadcast_minutes: float    # a typical broadcast, for the "≈ broadcast min" readout
    baseline_label: str         # what the percentile colors compare against
    group_label: str | None = None  # a sidebar filter on games["groups"], e.g. conference
    untimed_ot: bool = False    # OT has no clock: the sidebar seeds OT at its start
    run_gaps: bool = False      # the play text names a run's gap, not just its side
    has_weather: bool = False   # published games carry roof/temp/wind/weather (core.game_weather)
    espn_id_col: str = "game_id"  # the games() column with ESPN's event id
    clock: core.ClockRules = core.NFL_CLOCK  # what Game management's clock estimates follow
    season_group_label: str = "Division"  # the Season stats page's team filter
    # The day of `season` + 1 from which the season is over and won't change
    # (month, day): its Season stats are then kept on disk (`season_final`).
    season_over: tuple[int, int] = (3, 1)

    def stamp(self) -> str:
        """When the published data was last rebuilt; a cache key."""
        raise NotImplementedError

    def games(self, season: int, stamp: str) -> pd.DataFrame:
        """The season's games in display order: game_id, label, source,
        week_label (and groups, a tuple per game, if group_label is set).
        Raises GameLoadError if nothing could be loaded."""
        raise NotImplementedError

    def load_game(self, row: pd.Series, season: int, stamp: str) -> LoadedGame:
        """One game, `row` from games(). Raises GameLoadError."""
        raise NotImplementedError

    def team_meta(self, season: int, stamp: str) -> tuple[dict, dict, dict]:
        """(colors, logos, nicknames) keyed by team abbreviation."""
        raise NotImplementedError

    def team_names(self, season: int, stamp: str) -> dict[str, str]:
        """Team abbreviation → the name text outside tables uses ("Chiefs",
        "Texas Tech"); a team missing from it keeps its abbreviation."""
        raise NotImplementedError

    def baseline_pbp(self, season: int) -> pd.DataFrame | None:
        """Play-by-play (core.BASELINE_COLS) the percentile baselines for
        `season` are built from; None if unavailable."""
        raise NotImplementedError

    def _baseline_pbp_uncached(self, season: int) -> pd.DataFrame | None:
        """`baseline_pbp` without keeping it in a memory cache: the
        baselines built from it are what's kept (`compute_baselines`)."""
        return self.baseline_pbp(season)

    def missing_stats(self, pbp: pd.DataFrame) -> frozenset:
        """Player-leader columns (top_players/top_defenders `drop=`) the data
        behind `pbp` doesn't have."""
        raise NotImplementedError

    def scenario_wp(self, states: pd.DataFrame) -> np.ndarray | None:
        """The offense's win probability in made-up states (core.wp_state()
        columns, without their `_`), for Game management's what-ifs; None
        if the league has no model to run on them."""
        return None

    def fg_curve(self, season: int, roof) -> np.ndarray | None:
        """A field goal's make rate from yardline_100 1..99 (index 0 = the 1)
        in that season and roof; None if the league has no model."""
        return None

    def fg_note(self) -> str:
        """Where fg_curve()'s make rates come from, for Game management's caption."""
        return ""

    def fourth_down_wp(self, sits: pd.DataFrame) -> pd.DataFrame | None:
        """`core.fourth_down_wp()` on `core.fourth_situations()` rows: the
        offense's win probability after going, kicking and punting; None if
        the league has no model."""
        return None

    def fourth_notes(self) -> dict[str, str]:
        """Caption phrases for fourth_down_wp(): `wp` (the WP model), `downs`
        (the plays behind the conversion rates), `fg` (the make rate), `miss`
        (where a missed field goal leaves the ball)."""
        return {}

    def coach_model(self) -> dict | None:
        """The 4th-down coach profiles (`coach_model()`, NFL), or None: a
        league without them gets `fourth_choice_model()` for its usual calls."""
        return None

    def season_pbp(self, season: int, stamp: str) -> pd.DataFrame:
        """Every finished game of `season` published so far (PBP_COLS), plus
        `postseason` (bool), for the Season stats page. Raises
        GameLoadError if the season isn't published. Up to 400 MB in memory:
        a page that needs the season's games, teams or weeks takes
        `season_index()`, and one that needs some teams' plays
        `season_plays(teams=)`, which don't load it."""
        key = data_stamp(self, season, stamp)
        if key == FINAL:
            return _final_season_pbp(self.name, season)
        return self._season_pbp(season, key)

    def _season_pbp(self, season: int, stamp: str) -> pd.DataFrame:
        """`season_pbp` from the season store or the published data."""
        raise NotImplementedError

    def season_final(self, season: int) -> bool:
        """Whether `season` is over and its published data won't change: past
        `season_over` of the next year (the NFL's Super Bowl in February,
        college's title game in January, with a margin for the last rebuilds)."""
        month, day = self.season_over
        return date.today() >= date(season + 1, month, day)

    def season_teams(self, season: int, stamp: str) -> pd.Series:
        """The teams the Season stats page ranks, abbreviation → group
        (`season_group_label`): NFL divisions, FBS conferences."""
        return season_index(self, season, stamp).teams

    def _season_teams(self, season: int, stamp: str) -> pd.Series:
        """`season_teams` from the published data."""
        raise NotImplementedError

    def week_list(self, season: int, stamp: str) -> pd.DataFrame:
        """`games()` without what needs the play-by-play (its labels, weather
        and source): the games kicked off, their weeks, dates and teams."""
        return self.games(season, stamp)

    def upcoming(self, season: int, stamp: str) -> pd.DataFrame:
        """The season's games not played yet, for the Matchup page, in week
        and kickoff order: game_id, week, week_label, game_date, home_team,
        away_team, label, neutral, home_spread (the betting line, home team
        favored by; NaN where the data has none), total (NaN likewise) and,
        if group_label is set, groups."""
        raise NotImplementedError

    def availability(self, season: int) -> Availability:
        """The season's injury reports, snap counts and starters; empty
        (`NO_AVAILABILITY`) where the league has none."""
        return NO_AVAILABILITY

    def nextgen(self, season: int) -> dict[str, pd.DataFrame]:
        """The season's Next Gen Stats by kind ("passing", "receiving"), one
        row per player and week (week 0: the regular season), as nflverse
        publishes them; empty where the league has none (college)."""
        return {}

    def charting(self, season: int) -> pd.DataFrame:
        """FTN's charting of the season's plays, one row per play keyed by
        nflverse_game_id / nflverse_play_id (core.with_charting); empty
        where the league has none (college, NFL before
        `CHART_FIRST_SEASON`)."""
        return pd.DataFrame()

    def class_years(self, season: int, stamp: str) -> dict[tuple[str, str], str]:
        """(team, core.player_key(name)) → class year ("Fr" … "Sr") for the
        leaders tables' Yr column (core.with_class_year); empty where the
        league has none (the NFL)."""
        return {}

    def draft_board(self, season: int, stamp: str) -> dict[tuple[str, str], dict]:
        """(team, core.player_key(name)) → the leaders tables' Draft / Mock
        cells (core.draft_keys, core.with_draft) for the players on the
        next draft's boards; empty where the league has none (the NFL)."""
        return {}

    def ticker(self, row: pd.Series) -> list[scoreboard.TickerGame]:
        """The league's other games on ESPN's scoreboard around now
        (scoreboard.ticker), never `row`'s: its live score would spoil it."""
        return scoreboard.ticker(load_scoreboard(self.key), row.get(self.espn_id_col),
                                 (row["home_team"], row["away_team"]), pd.Timestamp.now(tz="UTC"))


# ---------- NFL ----------
NFLVERSE_RELEASE = "https://github.com/nflverse/nflverse-data/releases/download"

# The app decides when to download again (nflverse's timestamp.json, below):
# nflreadpy's own day-long memory cache would keep serving a season after
# nflverse republishes it. A season of pbp can take longer than its 30s default.
update_config(cache_mode="off", timeout=120)


def nflverse_teams() -> pd.DataFrame:
    """nflverse's team table: abbreviation, colors, logos, nickname."""
    return nflreadpy.load_teams().to_pandas()


# Columns the app reads that a season's published pbp didn't have, by seasons.
MISSING_PBP_COLS: dict[tuple, list[str]] = {}


def nflverse_pbp(seasons: list[int], columns: list[str]) -> pd.DataFrame:
    """nflverse play-by-play for `seasons`, `columns` only, with float64 columns
    stored as float32 to save memory, as nfl_data_py did, and the players of
    a pass or run a penalty wiped out named (`core.name_nullified()`). Raises
    if a season isn't published."""
    extra = list(core.NFLVERSE_NAME_COLS)
    read = [c for c in columns if c != "xrush_yards"]  # the app's own, added below
    frame = nflreadpy.load_pbp(seasons)
    # A column nflverse renamed or dropped (nflfastR 6.0 came with 2026) is
    # added empty instead of failing the whole season, and named for the logs.
    want = list(dict.fromkeys(read + extra))
    missing = [c for c in want if c not in frame.columns]
    if missing:
        print(f"nflverse pbp {seasons}: missing columns {missing}", flush=True)
        MISSING_PBP_COLS[tuple(seasons)] = missing
    df = frame.select([c for c in want if c in frame.columns]).to_pandas()
    for c in missing:
        df[c] = np.nan
    df = core.name_nullified(df).drop(columns=extra)
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return with_xrush(df, "NFL") if "xrush_yards" in columns else df


XRUSH_TABLE = Path(__file__).parent / "models" / "xrush_yards.csv"


@st.cache_resource
def xrush_table(league_key: str) -> pd.DataFrame | None:
    """The league's expected rushing yards table (tools/build_xrush_table.py),
    or None if it isn't there: RYOE is then blank."""
    try:
        t = pd.read_csv(XRUSH_TABLE)
    except OSError:
        return None
    t = t[t["league"] == league_key].drop(columns="league")
    return None if t.empty else t


FOURTH_DOWN_TABLE = Path(__file__).parent / "models" / "fourth_down.csv"


@st.cache_resource
def fourth_down_table() -> pd.DataFrame | None:
    """The NFL's 3rd/4th-down conversion rates and punt spots
    (tools/build_fourth_down_table.py), or None if it isn't there: the
    4th-down decisions are then left out."""
    try:
        return pd.read_csv(FOURTH_DOWN_TABLE)
    except OSError:
        return None


COACH_MODEL = Path(__file__).parent / "models" / "fourth_coaches.json"


@st.cache_resource
def coach_model() -> dict | None:
    """The 4th-down coach profiles (tools/build_coach_table.py), or None if
    the file isn't there: the profiles are then left out."""
    try:
        return json.loads(COACH_MODEL.read_text())
    except (OSError, ValueError):
        return None


FOURTH_CHOICE = Path(__file__).parent / "models" / "fourth_choice.json"


@st.cache_resource
def fourth_choice_model(league_key: str) -> dict | None:
    """The league's go / field goal / punt model without a WP model
    (tools/build_fourth_choice.py; college), or None."""
    try:
        return json.loads(FOURTH_CHOICE.read_text()).get(league_key)
    except (OSError, ValueError):
        return None


CFB_FOURTH_TABLE = Path(__file__).parent / "models" / "fourth_down_cfb.csv"
CFB_FOURTH_SEASONS = (2023, 2025)  # tools/build_cfb_fourth_down_table.py's seasons


@st.cache_resource
def cfb_fourth_down_table() -> pd.DataFrame | None:
    """College's 3rd/4th-down conversion rates, punt spots, kickoff start
    ("kick") and a try's points ("xp") (tools/build_cfb_fourth_down_table.py),
    or None: the college 4th-down decisions are then left out."""
    try:
        return pd.read_csv(CFB_FOURTH_TABLE)
    except OSError:
        return None


@st.cache_resource
def load_cfb_models():
    """sportsdataverse's college EP/WP boosters (cfb_models), or the error
    that stopped them."""
    try:
        return cfb_models.load_models(), None
    except Exception as e:  # no network to PyPI, a changed file, ...
        return None, str(e)


CFB_FG_TABLE = Path(__file__).parent / "models" / "fg_prob_cfb.json"


@st.cache_resource
def cfb_fg_model() -> dict | None:
    """College field goals' make rate by spot, `prob` for yardline_100 1..99
    (tools/build_cfb_fg_table.py), or None."""
    try:
        model = json.loads(CFB_FG_TABLE.read_text())
        return model if len(model.get("prob", ())) == 99 else None
    except (OSError, ValueError):
        return None


PASS_RATE_TABLE = Path(__file__).parent / "models" / "pass_rate.csv"


@st.cache_resource
def pass_rate_table(league_key: str) -> pd.DataFrame | None:
    """How often the league's offenses pass by down, distance, score margin,
    clock and field zone (tools/build_pass_rate_table.py), or None if it isn't there: Game
    management's scenarios then run on every down."""
    try:
        t = pd.read_csv(PASS_RATE_TABLE)
    except OSError:
        return None
    t = t[t["league"] == league_key].drop(columns="league")
    return None if t.empty else t.astype({k: float for k in core.PASS_KEYS})


def with_xrush(pbp: pd.DataFrame, league_key: str) -> pd.DataFrame:
    """`pbp` with each designed run's expected yards (`xrush_yards`)."""
    return core.add_expected_rush(pbp, xrush_table(league_key))


@st.cache_data(ttl=3600)
def load_team_colors() -> dict[str, str]:
    """Map team abbreviation → primary hex color."""
    try:
        df = nflverse_teams()
    except Exception:  # network error / upstream file moved: fall back to defaults
        return {}
    return dict(zip(df["team_abbr"], df["team_color"]))


@st.cache_data(ttl=3600)
def load_team_logos() -> dict[str, str]:
    """Map team abbreviation → ESPN logo URL."""
    try:
        df = nflverse_teams()
    except Exception:
        return {}
    col = "team_logo_espn" if "team_logo_espn" in df.columns else "team_logo_wikipedia"
    if col not in df.columns:
        return {}
    return {a: u for a, u in zip(df["team_abbr"], df[col]) if isinstance(u, str)}


@st.cache_data(ttl=3600)
def load_team_nicknames() -> dict[str, str]:
    """Map team abbreviation → nickname (e.g. KC → Chiefs)."""
    try:
        df = nflverse_teams()
    except Exception:
        return {}
    if "team_nick" not in df.columns:
        return {}
    return {a: n for a, n in zip(df["team_abbr"], df["team_nick"]) if isinstance(n, str)}


@st.cache_data(ttl=60)
def nflverse_stamp(release: str = "pbp") -> str:
    """When nflverse last rebuilt a release's files (pbp, injuries, …).
    Checked every minute, so a newly published game shows up right away
    instead of on a fixed timer."""
    try:
        r = requests.get(f"{NFLVERSE_RELEASE}/{release}/timestamp.json", timeout=10)
        r.raise_for_status()
        return str(r.json().get("last_updated", ""))
    except Exception:
        # Unknown: fall back to refreshing every 10 minutes.
        return f"unknown-{int(time.time() // 600)}"


# A download that fails is tried again this many times, waiting
# NFLVERSE_BACKOFF_SECS × the try: GitHub's release downloads now and then
# answer 504 for a while, most often for files rebuilt in the last day.
NFLVERSE_TRIES = 4
NFLVERSE_BACKOFF_SECS = 2.0
# After a season's download fails it isn't tried again for this long (each
# try can wait ~10s for GitHub's 504), so pages rerunning every 10-30s stay
# quick. Shared by every session, like the caches.
NFLVERSE_RETRY_AFTER_SECS = 120
_PBP_FAILED: dict[tuple[int, str], tuple[float, str]] = {}
# The last season of pbp that downloaded is kept on disk (SEASON_CACHE_DIR's
# last_pbp/), so an outage serves it, a day or so old, instead of no games at
# all. Recent seasons only: finished ones have the disk cache and the store.


def _http_status(e: BaseException) -> int | None:
    """The HTTP status behind nflreadpy's ConnectionError, if there was one."""
    while e is not None:
        resp = getattr(e, "response", None)
        if resp is not None and getattr(resp, "status_code", None):
            return int(resp.status_code)
        e = e.__cause__
    return None


def _last_pbp_path(season: int) -> Path:
    return SEASON_CACHE_DIR / "last_pbp" / f"nfl_pbp_{season}.parquet"


def _save_last_pbp(season: int, df: pd.DataFrame) -> None:
    if season < date.today().year - 1:
        return
    path = _last_pbp_path(season)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        bucket.put(path, f"{bucket.KEEP}/last_pbp/{path.name}")
    except Exception:  # unwritable folder, no pyarrow: just no fallback
        pass


def _read_last_pbp(season: int) -> pd.DataFrame | None:
    path = _last_pbp_path(season)
    try:
        if not path.exists():  # a new instance: another one's last good copy
            bucket.get(f"{bucket.KEEP}/last_pbp/{path.name}", path)
        return pd.read_parquet(path)
    except Exception:
        return None


def nflverse_pbp_retry(season: int, columns: list[str]) -> pd.DataFrame:
    """`nflverse_pbp([season], columns)`, tried `NFLVERSE_TRIES` times.
    Raises SeasonNotPublished on a 404 and DownloadFailed otherwise."""
    for attempt in range(1, NFLVERSE_TRIES + 1):
        try:
            return nflverse_pbp([season], columns)
        except Exception as e:
            status = _http_status(e)
            if status == 404:
                raise SeasonNotPublished(str(e)) from e
            if attempt == NFLVERSE_TRIES:
                raise DownloadFailed(f"{e}") from e
            time.sleep(NFLVERSE_BACKOFF_SECS * attempt)


def _unpublished_message(season: int) -> str:
    return (f"No play-by-play data is available for the {season} season yet. "
            "nflverse publishes it once games have been played.")


def _download_message(season: int, why: str) -> str:
    return (f"The {season} play-by-play couldn't be loaded from nflverse right now. "
            f"It's tried again every few minutes. ({why})")


def _reason(e: BaseException) -> str:
    """The error behind a failed load, short enough for the page."""
    text = f"{type(e).__name__}: {e}"
    return text if len(text) <= 300 else text[:297] + "…"


# The season caches are keyed by the data's stamp, which changes with each
# rebuild (several times on a college game day). Without this, the replaced
# copy stayed in memory next to the new one until max_entries pushed it out:
# 380 MB for a college season's raw and mapped frames.
_SEASON_STAMPS: dict[tuple[str, int], str] = {}
_SEASON_STAMPS_LOCK = threading.Lock()


def _forget_older_stamp(cached, season: int, stamp: str) -> None:
    """Called while `cached(season, stamp)` is being built: drops the entry
    for the stamp it replaces (`cached` takes (season, stamp))."""
    key = (getattr(cached, "__qualname__", None) or str(id(cached)), season)
    with _SEASON_STAMPS_LOCK:
        old = _SEASON_STAMPS.get(key)
        _SEASON_STAMPS[key] = stamp
    if old is not None and old != stamp:
        try:
            cached.clear(season, old)
        except Exception:  # an older Streamlit without per-argument clear
            pass


@st.cache_data(max_entries=4)
def _load_pbp(season: int, stamp: str) -> pd.DataFrame:
    """A fresh download, saved as the season's last good copy. Raises, so a
    failed download isn't cached and the next run tries again."""
    _forget_older_stamp(_load_pbp, season, stamp)
    df = nflverse_pbp_retry(season, core.PBP_COLS)
    if df.empty:
        raise SeasonNotPublished(_unpublished_message(season))
    _save_last_pbp(season, df)
    return df


def load_pbp(season: int, stamp: str) -> pd.DataFrame:
    """Load nflverse play-by-play for a season. `stamp` is only a cache key:
    the file is downloaded again when nflverse republishes it. If the
    download fails, the last copy that downloaded is served (it may lack the
    newest games); without one, DownloadFailed. SeasonNotPublished when
    nflverse has no file for the season."""
    failed = _PBP_FAILED.get((season, stamp))
    if failed is None or time.time() - failed[0] > NFLVERSE_RETRY_AFTER_SECS:
        try:
            df = _load_pbp(season, stamp)
            _PBP_FAILED.pop((season, stamp), None)
            return df
        except SeasonNotPublished as e:
            raise SeasonNotPublished(_unpublished_message(season)) from e
        except DownloadFailed as e:
            _PBP_FAILED[(season, stamp)] = (time.time(), _reason(e.__cause__ or e))
    # Caches keyed by `stamp` keep what's served here until nflverse's next
    # rebuild (about daily in season): a day-old copy beats no games at all.
    last = _read_last_pbp(season)
    if last is not None and not last.empty:
        return last
    raise DownloadFailed(_download_message(season, _PBP_FAILED[(season, stamp)][1]))


@st.cache_data(ttl=3600)
def _load_schedule(season: int) -> pd.DataFrame:
    """Raises on a failed read, so it isn't cached for the hour."""
    for attempt in range(1, NFLVERSE_TRIES + 1):
        try:
            sched = nflreadpy.load_schedules([season]).to_pandas()
            break
        except Exception:
            if attempt == NFLVERSE_TRIES:
                raise
            time.sleep(NFLVERSE_BACKOFF_SECS * attempt)
    return sched[sched["season"] == season].reset_index(drop=True)


def load_schedule(season: int) -> pd.DataFrame:
    """nflverse's schedule: ESPN event id, spread line, roof, kickoff time;
    empty if it can't be read (tried again on the next run)."""
    try:
        return _load_schedule(season)
    except Exception:
        return pd.DataFrame()


def _kicked_off(sched: pd.DataFrame) -> pd.Series:
    """The schedule's games from today or before that ESPN's feed has."""
    return (sched["gameday"] <= date.today().isoformat()) & sched["espn"].notna()


def list_games(pbp: pd.DataFrame, sched: pd.DataFrame) -> pd.DataFrame:
    """One row per game with date, teams, game_id and data source.

    source is "nflfastR" once nflverse has published the game's pbp, and
    "live" for a game that has kicked off (or is about to) but isn't
    published yet — those are read from ESPN's play feed.
    """
    published = set(pbp["game_id"].unique()) if not pbp.empty else set()
    if not sched.empty:
        g = sched.copy()
        g["game_date"] = g["gameday"]
        g = g[g["game_id"].isin(published) | _kicked_off(g)]
        g["source"] = np.where(g["game_id"].isin(published), "nflfastR", "live")
        g = g.sort_values(["week", "gameday", "gametime"])
    elif not pbp.empty:
        g = (
            pbp.groupby("game_id", as_index=False)
            .agg(week=("week", "first"),
                 game_date=("game_date", "first"),
                 home_team=("home_team", "first"),
                 away_team=("away_team", "first"))
            .sort_values(["week", "game_date"])
        )
        g["source"] = "nflfastR"
    else:
        return pd.DataFrame(columns=["game_id", "label", "source", "week_label"])
    g["week_label"] = "Week " + g["week"].astype(int).astype(str)
    g = with_weather(g, pbp)
    g["label"] = g.apply(
        lambda r: f"{r['away_team']} @ {r['home_team']} ({r['game_date']})"
                  + (f" {r['weather_icons']}" if r["weather_icons"] else "")
                  + (" 🔴 live" if r["source"] == "live" else ""),
        axis=1,
    )
    return g.reset_index(drop=True)


def with_weather(g: pd.DataFrame, pbp: pd.DataFrame) -> pd.DataFrame:
    """`g` (one row per game) with a bool column per `core.WEATHER`
    condition and `weather_icons`: from the published pbp's roof, temp, wind
    and gamebook text, else (a live game) the schedule's roof, temp and wind,
    which have no rain or snow."""
    src = g[["game_id"] + [c for c in ("roof", "temp", "wind") if c in g.columns]]
    if not pbp.empty and "weather" in pbp.columns:
        published = pbp[["game_id", "roof", "temp", "wind", "weather"]]
        live = src[~src["game_id"].isin(published["game_id"])]
        src = (pd.concat([published, live.dropna(axis=1, how="all")], ignore_index=True)
               if not live.empty else published)
    w = core.game_weather(src) if not src.empty else pd.DataFrame(columns=list(core.WEATHER))
    flags = w.reindex(g["game_id"])[list(core.WEATHER)].fillna(False).astype(bool)
    flags.index = g.index
    g = g.drop(columns=[c for c in core.WEATHER if c in g.columns]).join(flags)
    g["weather_icons"] = [core.weather_label(r) for _, r in flags.iterrows()]
    return g


def upcoming_games(sched: pd.DataFrame, published: set) -> pd.DataFrame:
    """The schedule's games without a result that aren't in the published
    pbp, with `League.upcoming`'s columns. nflverse's spread_line is how
    many points the home team is favored by."""
    if sched.empty:
        return pd.DataFrame(columns=["game_id", "week_label", "home_team", "away_team", "label"])
    g = sched[sched["result"].isna() & ~sched["game_id"].isin(published)]
    g = g.sort_values(["week", "gameday", "gametime"]).reset_index(drop=True)
    day = pd.to_datetime(g["gameday"]).dt.strftime("%a")
    return g.assign(
        week_label="Week " + g["week"].astype(int).astype(str), game_date=g["gameday"],
        neutral=g["location"].eq("Neutral"), home_spread=g["spread_line"], total=g["total_line"],
        label=[f"{a} @ {h} ({d} {gd})" for a, h, d, gd in zip(g["away_team"], g["home_team"], day,
                                                                 g["gameday"])])


@st.cache_resource
def load_nflfastr_models():
    """nflfastR's EP/WP boosters + FG table, or the error that stopped them."""
    try:
        return nflfastr_models.load_models(), nflfastr_models.load_fg_table(), None
    except Exception as e:  # no network to fastrmodels, xgboost missing, ...
        return None, None, str(e)


# The last summary each live game's feed returned, so one failed refresh (an
# ESPN 403 that outlasts espn_get's retries) keeps the page on the plays it
# had instead of an error. Shared by every session, like the caches.
_LAST_SUMMARY: dict[tuple[str, str], tuple[dict, str]] = {}


def _summary_or_last(league: str, game_id, fetch) -> tuple[dict, str]:
    """(summary, fetched-at clock): a fresh fetch, else the last good one
    for the game (its own, earlier clock), else the fetch's error."""
    key = (league, str(game_id))
    try:
        got = fetch(game_id), datetime.now().strftime("%H:%M:%S")
    except Exception:
        if key in _LAST_SUMMARY:
            return _LAST_SUMMARY[key]
        raise
    _LAST_SUMMARY[key] = got
    return got


@st.cache_data(ttl=20)
def load_live_game(sched_row: dict) -> tuple[pd.DataFrame, str, str, str | None]:
    """A not-yet-published game from ESPN's play feed, in nflfastR's layout,
    with EP/EPA/WP from nflfastR's models. Returns (pbp, espn state,
    fetched-at clock, model error). Cached 20s, so reruns don't hammer ESPN."""
    summary, fetched_at = _summary_or_last("NFL", int(sched_row["espn"]), live_feed.fetch_summary)
    models, fg_table, model_err = load_nflfastr_models()
    df = with_xrush(live_feed.build_live_pbp(summary, sched_row, models, fg_table, core.PBP_COLS), "NFL")
    return df, live_feed.game_state(summary), fetched_at, model_err


def _nfl_games(season: int, stamp: str, today: str) -> tuple[pd.DataFrame, tuple | None]:
    """The game list and, if the season's pbp didn't load, (transient, why).
    Live games can still load without it. A failed download isn't cached:
    the next run tries again."""
    try:
        pbp = load_pbp(season, stamp)
    except DownloadFailed as e:
        return list_games(pd.DataFrame(columns=core.PBP_COLS), load_schedule(season)), (True, str(e))
    except Exception as e:
        return _nfl_games_unpublished(season, stamp, today, str(e))
    return _nfl_games_cached(season, stamp, today), None


@st.cache_data(max_entries=4)
def _nfl_games_cached(season: int, stamp: str, today: str) -> pd.DataFrame:
    """`today` is a cache key: live games are listed from their kickoff date."""
    return list_games(load_pbp(season, stamp), load_schedule(season))


@st.cache_data(max_entries=4)
def _nfl_games_unpublished(season: int, stamp: str, today: str, err: str):
    """Nothing published for this season yet: live games can still load."""
    return list_games(pd.DataFrame(columns=core.PBP_COLS), load_schedule(season)), (False, err)


@st.cache_data(max_entries=8)
def _nfl_game(season: int, stamp: str, game_id: str) -> pd.DataFrame:
    pbp = load_pbp(season, stamp)
    return pbp[pbp["game_id"] == game_id].sort_values("play_id").reset_index(drop=True)


@st.cache_data(ttl=3600)
def load_team_divisions() -> dict[str, str]:
    """Map team abbreviation → division (e.g. KC → AFC West)."""
    try:
        df = nflverse_teams()
    except Exception:
        return {}
    return {a: d for a, d in zip(df["team_abbr"], df["team_division"]) if isinstance(d, str)}


# Shared, not copied, like _final_season_pbp: callers must not modify it.
@st.cache_resource(max_entries=2)
def _nfl_season_pbp(season: int, stamp: str) -> pd.DataFrame:
    _forget_older_stamp(_nfl_season_pbp, season, stamp)
    return _season_frame("NFL", season, stamp, lambda: _map_nfl_season(season, stamp),
                         # not when load_pbp served an older copy for want of a download
                         keep=lambda: (season, stamp) not in _PBP_FAILED)


def _map_nfl_season(season: int, stamp: str) -> pd.DataFrame:
    pbp = load_pbp(season, stamp)
    sched = load_schedule(season)
    if not sched.empty and "game_type" in sched.columns:
        post = set(sched.loc[sched["game_type"] != "REG", "game_id"])
        return pbp.assign(postseason=pbp["game_id"].isin(post))
    # No schedule: the regular season ran 16 weeks to 2020, 17 games since.
    return pbp.assign(postseason=pbp["week"] > (17 if season <= 2020 else 18))


@st.cache_data(ttl=86400, max_entries=1)
def _nfl_baseline_pbp(season: int) -> pd.DataFrame | None:
    """The 3 NFL seasons before `season`."""
    return _read_nfl_baseline(season)


def _read_nfl_baseline(season: int) -> pd.DataFrame | None:
    """`_nfl_baseline_pbp` without its cache."""
    prior = [s for s in [season - 3, season - 2, season - 1] if s >= 1999]
    if not prior:
        return None
    df = nflverse_pbp(prior, core.BASELINE_COLS)
    return None if df.empty else df


# Injury reports, snap counts, depth charts, rosters, Next Gen Stats and FTN
# charting. Each nflverse release has its own timestamp.json, so each file is
# downloaded again only when it's rebuilt. The cached readers (`_read_*`)
# raise when a download fails, so a failure is never cached: before, one
# GitHub 504 left a release empty until its next rebuild (a day for snap
# counts, and 24 hours of players without gsis ids, so no snap shares at
# all). `_side_load()` serves them: a failed read is empty for the run and
# tried again after `NFLVERSE_RETRY_AFTER_SECS`. A file nflverse doesn't
# have (a 404: a season not out yet) is a cached empty frame.
_SIDE_FAILED: dict[tuple, tuple[float, str]] = {}
SIDE_TRIES = 2  # each failed try waits NFLVERSE_BACKOFF_SECS × the try


class _NotPublished(Exception):
    """nflverse has no such file (404)."""


def _nflverse_read(read):
    """`read()`, tried `SIDE_TRIES` times; _NotPublished on a 404."""
    for attempt in range(1, SIDE_TRIES + 1):
        try:
            return read()
        except Exception as e:
            if _http_status(e) == 404:
                raise _NotPublished(str(e)) from e
            if attempt == SIDE_TRIES:
                raise
            time.sleep(NFLVERSE_BACKOFF_SECS * attempt)


def _side_load(loader, *args, empty):
    """`loader(*args)` (a `_read_*`), or `empty()` while it fails: logged,
    and not tried again for `NFLVERSE_RETRY_AFTER_SECS`."""
    key = (loader.__name__, *args)
    failed = _SIDE_FAILED.get(key)
    if failed is not None and time.time() - failed[0] <= NFLVERSE_RETRY_AFTER_SECS:
        return empty()
    try:
        out = loader(*args)
    except _NotPublished:
        return empty()
    except Exception as e:
        _SIDE_FAILED[key] = (time.time(), _reason(e))
        print(f"nflverse {loader.__name__}{args}: {_reason(e)}", flush=True)
        return empty()
    _SIDE_FAILED.pop(key, None)
    return out


_PLAYER_COLS = ["gsis_id", "pfr_id", "short_name"]


@st.cache_data(ttl=86400)
def _read_players() -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_players().select(_PLAYER_COLS).to_pandas())


def _players() -> pd.DataFrame:
    """nflverse's players: gsis id, PFR id and short name ("D.Maye")."""
    return _side_load(_read_players, empty=lambda: pd.DataFrame(columns=_PLAYER_COLS))


@st.cache_data(max_entries=2)
def _read_injuries(season: int, stamp: str) -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_injuries([season]).to_pandas())


def load_injuries(season: int, stamp: str) -> pd.DataFrame:
    """The NFL's weekly injury reports for `season`, as nflverse publishes them."""
    return _side_load(_read_injuries, season, stamp, empty=pd.DataFrame)


@st.cache_data(max_entries=2)
def _read_snap_counts(season: int, stamp: str) -> pd.DataFrame:
    snaps = _nflverse_read(lambda: nflreadpy.load_snap_counts([season]).to_pandas())
    # Raises when the players can't be read, so snaps without gsis ids
    # (which no injury report or roster could be matched to) aren't cached.
    p = _read_players().dropna(subset=["pfr_id", "gsis_id"]).drop_duplicates("pfr_id")
    return snaps.assign(gsis_id=snaps["pfr_player_id"].map(p.set_index("pfr_id")["gsis_id"]))


def load_snap_counts(season: int, stamp: str) -> pd.DataFrame:
    """PFR's snap counts per player and game, with gsis_id (through nflverse's
    players table; NaN for a player it doesn't link)."""
    return _side_load(_read_snap_counts, season, stamp, empty=pd.DataFrame)


@st.cache_data(max_entries=4)
def _read_nextgen(season: int, kind: str, stamp: str) -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_nextgen_stats([season], kind).to_pandas())


def load_nextgen(season: int, kind: str, stamp: str) -> pd.DataFrame:
    """NGS's `kind` stats ("passing", "rushing", "receiving") for `season`,
    one row per player and week, from 2016; empty if nflverse has none."""
    return _side_load(_read_nextgen, season, kind, stamp, empty=pd.DataFrame)


CHART_FIRST_SEASON = 2022  # FTN's charting starts in 2022


@st.cache_data(max_entries=5)  # the season shown plus the replay baseline's three
def _read_charting(season: int, stamp: str) -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_ftn_charting([season]).to_pandas())


def load_charting(season: int, stamp: str) -> pd.DataFrame:
    """FTN's charting of `season` (nflverse's ftn_charting release, weekly
    during the season), one row per play; empty if nflverse has none."""
    return _side_load(_read_charting, season, stamp, empty=pd.DataFrame)


_ROSTER_COLS = ["team", "week", "gsis_id", "status"]


@st.cache_data(max_entries=2)
def _read_roster_status(season: int, stamp: str) -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_rosters_weekly([season]).select(_ROSTER_COLS).to_pandas())


def load_roster_status(season: int, stamp: str) -> pd.DataFrame:
    """Each team's weekly roster: team, week, gsis_id and status (ACT,
    RES for a reserve list, CUT, …), for who's gone that the injury report
    doesn't list (replay_core.lineup_change)."""
    return _side_load(_read_roster_status, season, stamp,
                      empty=lambda: pd.DataFrame(columns=_ROSTER_COLS))


@st.cache_data(max_entries=2)
def _read_starters(season: int, stamp: str) -> pd.Series:
    def read():
        dc = nflreadpy.load_depth_charts([season])
        # Only the columns read below: since 2025 the file holds every daily
        # chart (760k rows in November), too big to convert whole.
        keep = [c for c in ("dt", "pos_rank", "pos_abb", "week", "depth_team", "depth_position",
                            "club_code", "team", "gsis_id") if c in dc.columns]
        return dc.select(keep).to_pandas()
    dc = _nflverse_read(read)
    if {"dt", "pos_rank", "pos_abb"} <= set(dc.columns):
        first = dc[(dc["dt"] == dc.groupby("team")["dt"].transform("max")) & (dc["pos_rank"] == 1)]
        slot = first["pos_abb"]
    elif {"week", "depth_team", "depth_position"} <= set(dc.columns):
        team = "club_code" if "club_code" in dc.columns else "team"
        first = dc[(dc["week"] == dc.groupby(team)["week"].transform("max"))
                   & (dc["depth_team"].astype(str) == "1")]
        slot = first["depth_position"]
    else:
        return pd.Series(dtype=object)
    return pd.Series(slot.to_numpy(), index=first["gsis_id"].to_numpy(), dtype=object).loc[
        lambda s: ~s.index.duplicated() & pd.notna(s.index)]


def load_starters(season: int, stamp: str) -> pd.Series:
    """gsis id → slot ("LT", "MLB", "RCB") for each team's first-team players
    on its latest depth chart. Since 2025 nflverse keeps ESPN's daily charts
    (dt, pos_abb, pos_rank); before, one per week (week, depth_team,
    depth_position)."""
    return _side_load(_read_starters, season, stamp, empty=lambda: pd.Series(dtype=object))


class NFLLeague(League):
    def stamp(self) -> str:
        return nflverse_stamp()

    def games(self, season: int, stamp: str) -> pd.DataFrame:
        g, err = _nfl_games(season, stamp, date.today().isoformat())
        if g.empty and err:
            raise GameLoadError(f"Could not load pbp: {err[1]}", transient=err[0])
        return g

    def load_game(self, row: pd.Series, season: int, stamp: str) -> LoadedGame:
        if row["source"] == "nflfastR":
            pbp = _nfl_game(season, stamp, row["game_id"])
            # FTN's charting, once it has charted the game (a day or two after it).
            ftn = self.charting(season)
            ftn = (ftn[ftn["nflverse_game_id"] == row["game_id"]]
                   if not ftn.empty and "nflverse_game_id" in ftn.columns else ftn.iloc[0:0])
            return LoadedGame(core.with_charting(pbp, ftn) if not ftn.empty else pbp, "post",
                              [f"📊 Official nflfastR play-by-play · nflverse data as of {stamp}"],
                              charted=not ftn.empty)
        # Not published by nflverse yet: ESPN's live play feed, run through
        # nflfastR's own EP/WP models. Switches to the official data by
        # itself once nflverse publishes the game.
        sched_row = {k: (None if pd.isna(v) else v) for k, v in row.items()
                     if k in ("game_id", "season", "game_type", "week", "gameday", "home_team",
                              "away_team", "espn", "spread_line", "roof", "location")}
        try:
            pbp, state, fetched_at, model_err = load_live_game(sched_row)
        except Exception as e:
            raise GameLoadError(f"Could not load the live play feed: {e}") from e
        return LoadedGame(
            pbp, state,
            [f"🔴 Live · ESPN play feed + nflfastR models · updated {fetched_at}. "
             "Switches to official nflfastR data once nflverse publishes it."],
            warning=(f"nflfastR's models couldn't load ({model_err}); "
                     "EPA and win probability are blank until they do.") if model_err else None)

    def team_meta(self, season: int, stamp: str) -> tuple[dict, dict, dict]:
        return load_team_colors(), load_team_logos(), load_team_nicknames()

    def team_names(self, season: int, stamp: str) -> dict[str, str]:
        return load_team_nicknames()

    def baseline_pbp(self, season: int) -> pd.DataFrame | None:
        return _nfl_baseline_pbp(season)

    def _baseline_pbp_uncached(self, season: int) -> pd.DataFrame | None:
        return _read_nfl_baseline(season)

    def missing_stats(self, pbp: pd.DataFrame) -> frozenset:
        drop = frozenset({"Hurries"})  # nflfastR has QB hits instead
        season = int(str(pbp["game_id"].iloc[0])[:4]) if len(pbp) else core.SCRAMBLE_FIRST_SEASON
        return drop if season >= core.SCRAMBLE_FIRST_SEASON else drop | set(core.SCRAMBLE_COLS)

    def _season_pbp(self, season: int, stamp: str) -> pd.DataFrame:
        try:
            return _nfl_season_pbp(season, stamp)
        except DownloadFailed as e:
            raise GameLoadError(str(e), transient=True) from e
        except ValueError as e:
            raise GameLoadError(str(e)) from e

    def _season_teams(self, season: int, stamp: str) -> pd.Series:
        divisions = load_team_divisions()
        teams = sorted(self.season_pbp(season, stamp)["posteam"].dropna().unique())
        return pd.Series({t: divisions.get(t, "") for t in teams}, dtype=object)

    def week_list(self, season: int, stamp: str) -> pd.DataFrame:
        # From the schedule: games() reads the whole play-by-play for its weather icons.
        sched = load_schedule(season)
        if sched.empty:
            return self.games(season, stamp)
        g = sched[sched["game_id"].isin(self._published(season, stamp)) | _kicked_off(sched)]
        return g.assign(week_label="Week " + g["week"].astype(int).astype(str), game_date=g["gameday"])

    def _published(self, season: int, stamp: str) -> set:
        """The published games' ids, none if there's no play-by-play (yet)."""
        try:
            return set(season_index(self, season, stamp).games["game_id"])
        except GameLoadError:
            return set()

    def upcoming(self, season: int, stamp: str) -> pd.DataFrame:
        return upcoming_games(load_schedule(season), self._published(season, stamp))

    def availability(self, season: int) -> Availability:
        injuries_stamp = nflverse_stamp("injuries")
        p = _players().dropna(subset=["gsis_id", "short_name"]).drop_duplicates("gsis_id")
        return Availability(
            injuries=load_injuries(season, injuries_stamp),
            snaps=load_snap_counts(season, nflverse_stamp("snap_counts")),
            starters=load_starters(season, nflverse_stamp("depth_charts")),
            short_names=p.set_index("gsis_id")["short_name"],
            roster=load_roster_status(season, nflverse_stamp("weekly_rosters")),
            source="the NFL's injury reports, PFR snap counts and ESPN depth charts, via nflverse",
            as_of="" if injuries_stamp.startswith("unknown") else injuries_stamp)

    def nextgen(self, season: int) -> dict[str, pd.DataFrame]:
        if season < 2016:  # NGS starts in 2016
            return {}
        stamp = nflverse_stamp("nextgen_stats")
        return {kind: load_nextgen(season, kind, stamp) for kind in core.NGS_COLS}

    def charting(self, season: int) -> pd.DataFrame:
        if season < CHART_FIRST_SEASON:
            return pd.DataFrame()
        return load_charting(season, nflverse_stamp("ftn_charting"))

    def scenario_wp(self, states: pd.DataFrame) -> np.ndarray | None:
        models, _, _ = load_nflfastr_models()
        if models is None or states.empty:
            return None
        return nflfastr_models.wp_for_states(states, models)

    def fg_curve(self, season: int, roof) -> np.ndarray | None:
        _, fg_table, _ = load_nflfastr_models()
        if fg_table is None:
            return None
        return nflfastr_models.fg_make_prob(season, roof, np.arange(1, 100), fg_table)

    def fg_note(self) -> str:
        return "nflfastR's make rate by spot, kicking era and roof"

    def fourth_notes(self) -> dict[str, str]:
        return {"wp": "nflfastR's WP model", "downs": "3rd and 4th downs, NFL 2019–2025",
                "fg": "nflfastR's make rate", "miss": "a miss giving the ball at the spot of the kick",
                "check": "Checked by tools/validate_fourth_downs.py: in 2025 the chosen option's WP was "
                         "within 0.3 points of nflverse's after the play, on average, for every choice."}

    def coach_model(self) -> dict | None:
        return coach_model()

    def fourth_down_wp(self, sits: pd.DataFrame) -> pd.DataFrame | None:
        models, fg_table, _ = load_nflfastr_models()
        table = fourth_down_table()
        if models is None or table is None:
            return None
        return core.fourth_down_wp(
            sits, table,
            wp=lambda states: nflfastr_models.wp_for_states(states, models),
            fg_prob=lambda s: nflfastr_models.fg_make_prob(
                s["season"], s["roof"] if "roof" in s.columns else None,
                s["yardline_100"], fg_table),
            kickoff_yl=lambda s: nflfastr_models.kickoff_start(s["season"]))


# ---------- College football ----------
# Published games only, from sportsdataverse (see cfb_feed). Like nflverse, it
# is rebuilt about once a day; a game shows up the morning after it's played.
# Published games only, from sportsdataverse (see cfb_feed). Like nflverse, it
# is rebuilt about once a day; a game shows up the morning after it's played.
@st.cache_data(ttl=60)
def cfb_stamp() -> str:
    """When the college pbp was last rebuilt. Checked every minute."""
    return cfb_feed.stamp() or f"unknown-{int(time.time() // 600)}"


# The raw college release (~230 MB in memory as a frame) is kept on disk,
# not in memory: one game is read with DuckDB (cfb_feed.read_season_file),
# and the few things built from the whole season are cached once per stamp.
def _cfb_raw_dir() -> Path:
    for d in (SEASON_CACHE_DIR / "cfb_raw", Path(tempfile.gettempdir()) / "nfl_replays_pbp_cfb_raw"):
        try:
            d.mkdir(parents=True, exist_ok=True)
            return d
        except OSError:
            continue
    raise OSError("no writable folder for the college season file")


@st.cache_resource(max_entries=2)
def _cfb_raw_path(season: int, stamp: str) -> str:
    """The season's release file on disk, downloaded once per `stamp` (the
    previous stamp's file is deleted). Raises if it isn't published."""
    _forget_older_stamp(_cfb_raw_path, season, stamp)
    folder = _cfb_raw_dir()
    path = folder / f"play_by_play_{season}_{hashlib.sha256(stamp.encode()).hexdigest()[:12]}.parquet"
    if not path.exists():
        cfb_feed.download_season(season, path)
    for old in folder.glob(f"play_by_play_{season}_*.parquet"):
        if old != path:
            old.unlink(missing_ok=True)
    return str(path)


def _cfb_raw_file(season: int, stamp: str) -> str:
    path = _cfb_raw_path(season, stamp)
    if not os.path.exists(path):  # deleted under us: download it again
        _cfb_raw_path.clear(season, stamp)
        path = _cfb_raw_path(season, stamp)
    return path


def load_cfb_season(season: int, stamp: str) -> pd.DataFrame:
    """A season of college pbp, raw release columns: a new frame read from
    disk on each call (~0.3 s, ~230 MB), so only call it from functions
    cached by `stamp`. Raises if the season isn't published."""
    return cfb_feed.read_season_file(_cfb_raw_file(season, stamp))


@st.cache_data(ttl=3600)
def load_cfb_schedule(season: int) -> pd.DataFrame:
    return cfb_feed.read_schedule(season)


def _cfb_season_or_empty(season: int, stamp: str) -> tuple[pd.DataFrame, str | None]:
    """The published season, or an empty one (and why) if it isn't out yet:
    its live games can still be listed from the schedule."""
    try:
        return load_cfb_season(season, stamp), None
    except Exception as e:
        return pd.DataFrame(columns=cfb_feed.RAW_COLS), str(e)


@st.cache_data(max_entries=4)
def list_cfb_games(season: int, stamp: str, today: str) -> tuple[pd.DataFrame, str | None]:
    """The game list and, if the season's pbp didn't load, why. `today` (US
    Eastern) is a cache key: live games are listed from their kickoff date."""
    raw, err = _cfb_season_or_empty(season, stamp)
    return cfb_feed.list_games(raw, load_cfb_schedule(season), today), err


@st.cache_data(max_entries=2)
def list_cfb_upcoming(season: int, stamp: str, today: str) -> pd.DataFrame:
    """Games not played yet (cfb_feed.upcoming_games). `today` (US Eastern)
    is a cache key."""
    raw, _ = _cfb_season_or_empty(season, stamp)
    return cfb_feed.upcoming_games(raw, load_cfb_schedule(season), today)


@st.cache_data(max_entries=8)
def load_cfb_game(season: int, stamp: str, game_id: str) -> pd.DataFrame:
    raw = cfb_feed.read_season_file(_cfb_raw_file(season, stamp), game_id)
    return with_xrush(cfb_feed.to_pbp(raw, core.PBP_COLS), "CFB")


@st.cache_data(ttl=20)
def load_cfb_live_game(game_id: str) -> tuple[pd.DataFrame, str, str]:
    """A not-yet-published college game from ESPN's feed, through
    sportsdataverse's processing, in the app's layout. Returns (pbp, ESPN
    state, fetched-at clock). Cached 20s, so reruns don't hammer ESPN."""
    summary, fetched_at = _summary_or_last("CFB", game_id, cfb_feed.fetch_summary)
    pbp = with_xrush(cfb_feed.to_pbp(cfb_feed.live_raw(summary, game_id), core.PBP_COLS,
                                     ended=cfb_feed.ended_period(summary)), "CFB")
    board = next((g for g in load_scoreboard("CFB") if g.event_id == str(game_id)), None)
    if board is not None and board.state == "in":
        pbp = cfb_feed.cap_live_timeouts(pbp, board.period,
                                         {"home": board.home_timeouts, "away": board.away_timeouts})
    return pbp, cfb_feed.game_state(summary), fetched_at


@st.cache_data(ttl=3600)
def load_cfb_team_meta(season: int, stamp: str) -> tuple[dict, dict, dict]:
    """(colors, logos, nicknames) keyed by team abbreviation."""
    return cfb_feed.team_meta(_cfb_season_or_empty(season, stamp)[0],
                              cfb_feed.read_team_info(season), load_cfb_schedule(season))


@st.cache_data(ttl=3600)
def load_cfb_team_names(season: int, stamp: str) -> dict[str, str]:
    """Abbreviation → school name."""
    return cfb_feed.team_names(_cfb_season_or_empty(season, stamp)[0],
                               cfb_feed.read_team_info(season), load_cfb_schedule(season))


@st.cache_data(ttl=86400, max_entries=2, show_spinner=False)
def load_cfb_class_years(season: int, stamp: str) -> dict[tuple[str, str], str]:
    """The season's rosters as core.class_year_keys(); empty if unavailable."""
    return core.class_year_keys(cfb_feed.read_rosters(season, load_cfb_team_names(season, stamp)))


@st.cache_data(ttl=3600, show_spinner=False)
def load_cfb_team_ids(season: int, stamp: str) -> pd.DataFrame:
    """(abbr, id): ESPN's team id → the abbreviation the pbp uses."""
    return cfb_feed.team_ids(_cfb_season_or_empty(season, stamp)[0], load_cfb_schedule(season),
                             cfb_feed.read_team_info(season))


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def load_cfb_draft_board(season: int, stamp: str) -> dict[tuple[str, str], str]:
    """The draft after `season` (the 2026 season's players go in the 2027
    draft): its latest snapshot in models/draft_boards.csv (ESPN's big board,
    Tankathon's board and mock draft; tools/build_draft_board.py adds one a
    week), as core.draft_keys(). No network calls; empty if the archive has
    no snapshot of that draft."""
    board = cfb_feed.read_draft_archive(int(season) + 1)
    if board.empty:
        return {}
    board = cfb_feed.board_teams(board, load_cfb_team_ids(season, stamp),
                                 load_cfb_team_names(season, stamp))
    return core.draft_keys(board, load_cfb_class_years(season, stamp))


# Shared, not copied, like _final_season_pbp: callers must not modify it.
@st.cache_resource(max_entries=2)
def _cfb_season_pbp(season: int, stamp: str) -> pd.DataFrame:
    """The season's finished games with an FBS team in them, mapped to the
    app's layout, with `postseason`."""
    _forget_older_stamp(_cfb_season_pbp, season, stamp)
    return _season_frame("College football", season, stamp, lambda: _map_cfb_season(season, stamp))


def _map_cfb_season(season: int, stamp: str) -> pd.DataFrame:
    raw = load_cfb_season(season, stamp)
    done = raw.groupby("game_id")["status_type_completed"].transform(lambda s: s.eq(True).all())
    raw = raw[done]
    fbs = set(_cfb_season_teams(season, stamp).index)
    raw = raw[raw["homeTeamAbbrev"].isin(fbs) | raw["awayTeamAbbrev"].isin(fbs)]
    post = set(raw.loc[raw["seasonType"] == 3, "game_id"].astype(str))
    pbp = with_xrush(cfb_feed.to_pbp(raw, core.PBP_COLS), "CFB")
    return pbp.assign(postseason=pbp["game_id"].astype(str).isin(post))


@st.cache_data(max_entries=2)
def _cfb_season_teams(season: int, stamp: str) -> pd.Series:
    """FBS teams that have played a published game, abbreviation → conference."""
    games, _ = list_cfb_games(season, stamp, "")
    sched = load_cfb_schedule(season)
    if games.empty:
        return pd.Series(dtype=object)
    games = games[games["source"] == "published"]
    division = {}
    if not sched.empty and {"home_division", "away_division"} <= set(sched.columns):
        s = sched.assign(game_id=sched["game_id"].astype(str)).set_index("game_id")
        division = {"home": games["game_id"].map(s["home_division"]),
                    "away": games["game_id"].map(s["away_division"])}
    out = {}
    for side in ("home", "away"):
        fbs = division[side].eq("fbs") if division else pd.Series(True, index=games.index)
        for team, conf in zip(games.loc[fbs, f"{side}_team"], games.loc[fbs, f"{side}_conf"]):
            if isinstance(team, str) and team:
                out[team] = conf if isinstance(conf, str) else ""
    return pd.Series(out, dtype=object).sort_index()


@st.cache_data(ttl=86400, max_entries=1)
def _cfb_baseline_pbp(season: int) -> pd.DataFrame:
    """The college season before `season`, FBS-vs-FBS games only, mapped to
    the app's layout. Empty if it isn't published."""
    prior = season - 1
    if prior < cfb_feed.FIRST_SEASON:
        return pd.DataFrame(columns=core.BASELINE_COLS)
    return _cfb_baseline_build(prior)


# Games mapped at a time for the college baseline: a whole season through
# `to_pbp` with every column peaked near 1.6 GB, more than Streamlit Community
# Cloud gives the app (a live college game's page crashed while loading it).
_BASELINE_CHUNK_GAMES = 100


def _cfb_baseline_build(prior: int) -> pd.DataFrame:
    """`_cfb_baseline_pbp`'s table, built a chunk of games at a time: the
    FBS-vs-FBS games are picked from the raw rows first, and each chunk keeps
    only `BASELINE_COLS`, so the whole season is never in `PBP_COLS` at once.
    `to_pbp` works game by game, so the result is the same."""
    raw = cfb_feed.read_season(prior)
    fbs = cfb_feed.fbs_games(cfb_feed.read_schedule(prior))
    if fbs:
        raw = raw[raw["game_id"].astype(str).isin(fbs)]
    ids = np.sort(raw["game_id"].unique())
    def mapped(rows: pd.DataFrame) -> pd.DataFrame:
        return with_xrush(cfb_feed.to_pbp(rows, core.PBP_COLS), "CFB")[core.BASELINE_COLS]

    parts = []
    for start in range(0, len(ids), _BASELINE_CHUNK_GAMES):
        chunk_ids = ids[start:start + _BASELINE_CHUNK_GAMES]
        chunk = raw[raw["game_id"].isin(chunk_ids)]
        try:
            parts.append(mapped(chunk))
        except Exception:  # one malformed game (older feeds): map them one by one, skip it
            for gid in chunk_ids:
                try:
                    parts.append(mapped(chunk[chunk["game_id"] == gid]))
                except Exception:
                    continue
    del raw
    if not parts:
        return pd.DataFrame(columns=core.BASELINE_COLS)
    return pd.concat(parts, ignore_index=True)


class CollegeLeague(League):
    def stamp(self) -> str:
        return cfb_stamp()

    def games(self, season: int, stamp: str) -> pd.DataFrame:
        today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        g, err = list_cfb_games(season, stamp, today)
        if g.empty and err:
            raise GameLoadError(f"No college play-by-play for the {season} season yet ({err}).")
        return g.assign(groups=list(zip(g["home_conf"], g["away_conf"])))

    def load_game(self, row: pd.Series, season: int, stamp: str) -> LoadedGame:
        if row["source"] == "published":
            return LoadedGame(load_cfb_game(season, stamp, row["game_id"]), "post", [
                f"📊 College play-by-play from ESPN, with sportsdataverse's EPA and "
                f"win probability models · data as of {stamp}"])
        # Not published yet: ESPN's live feed through sportsdataverse's own
        # processing. Switches to the published data by itself once it's out.
        try:
            pbp, state, fetched_at = load_cfb_live_game(row["game_id"])
        except ImportError as e:
            raise GameLoadError("Live college games need the sportsdataverse package "
                                "(pip install -r requirements.txt).") from e
        except Exception as e:
            raise GameLoadError(f"Could not load the live play feed: {e}") from e
        return LoadedGame(pbp, state, [
            f"🔴 Live · ESPN play feed + sportsdataverse's college models · updated {fetched_at}. "
            "Switches to the published data once sportsdataverse publishes it."])

    def team_meta(self, season: int, stamp: str) -> tuple[dict, dict, dict]:
        return load_cfb_team_meta(season, stamp)

    def team_names(self, season: int, stamp: str) -> dict[str, str]:
        return load_cfb_team_names(season, stamp)

    def baseline_pbp(self, season: int) -> pd.DataFrame | None:
        df = _cfb_baseline_pbp(season)
        return None if df.empty else df

    def _baseline_pbp_uncached(self, season: int) -> pd.DataFrame | None:
        if season - 1 < cfb_feed.FIRST_SEASON:
            return None
        df = _cfb_baseline_build(season - 1)
        return None if df.empty else df

    def missing_stats(self, pbp: pd.DataFrame) -> frozenset:
        return cfb_feed.missing_leader_stats(pbp)

    def fg_curve(self, season: int, roof) -> np.ndarray | None:
        # One curve for every season and roof: the feed has no roof, and the
        # make rate moved little from season to season.
        model = cfb_fg_model()
        return None if model is None else np.asarray(model["prob"], dtype=float)

    def fg_note(self) -> str:
        model = cfb_fg_model()
        first, last = model["seasons"] if model else ("", "")
        return f"How often FBS field goals from this spot were good ({first}–{last})"

    def fourth_down_wp(self, sits: pd.DataFrame) -> pd.DataFrame | None:
        # The published games' own win probability model (cfb_models), with
        # college's conversion rates, punt spots, kickoff start and try, the
        # FBS make rate, and a miss given back at the line of scrimmage.
        models, _ = load_cfb_models()
        table, curve = cfb_fourth_down_table(), self.fg_curve(0, None)
        if models is None or table is None or curve is None:
            return None
        extra = table[table["kind"].isin(["kick", "xp"])].set_index("kind")
        kick, xp = float(extra.at["kick", "opp_yl"]), float(extra.at["xp", "rate"])
        return core.fourth_down_wp(
            sits, table[~table["kind"].isin(["kick", "xp"])],
            wp=lambda states: cfb_models.wp_for_states(states, models),
            fg_prob=lambda s: curve[np.clip(np.rint(s["yardline_100"].to_numpy(float)), 1, 99).astype(int) - 1],
            kickoff_yl=lambda s: np.full(len(s), kick), xp_prob=xp, kick_back=0)

    def fourth_notes(self) -> dict[str, str]:
        first, last = CFB_FOURTH_SEASONS
        model = cfb_fg_model()
        fg = f"FBS field goals' make rate ({model['seasons'][0]}–{model['seasons'][1]})" if model else "FBS make rate"
        return {"wp": "the college WP model behind the published games' win probability",
                "downs": f"3rd and 4th downs, college {first}–{last}", "fg": fg,
                "miss": "a miss giving the ball back at the line of scrimmage",
                "check": "Checked by tools/validate_fourth_downs.py CFB: in 2025 the chosen option's WP was "
                         "within 0.5 points of the published win probability after the play, on average, "
                         "for every choice."}

    def class_years(self, season: int, stamp: str) -> dict[tuple[str, str], str]:
        return load_cfb_class_years(season, stamp)

    def draft_board(self, season: int, stamp: str) -> dict[tuple[str, str], dict]:
        return load_cfb_draft_board(season, stamp)

    def _season_pbp(self, season: int, stamp: str) -> pd.DataFrame:
        try:
            return _cfb_season_pbp(season, stamp)
        except Exception as e:
            raise GameLoadError(f"No college play-by-play for the {season} season yet ({e}).") from e

    def _season_teams(self, season: int, stamp: str) -> pd.Series:
        return _cfb_season_teams(season, stamp)

    def upcoming(self, season: int, stamp: str) -> pd.DataFrame:
        today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        g = list_cfb_upcoming(season, stamp, today)
        if g.empty:
            return g
        # The college schedule has no betting lines.
        return g.assign(groups=list(zip(g["home_conf"], g["away_conf"])), home_spread=np.nan,
                        total=np.nan)


NFL = NFLLeague(
    name="NFL", key="NFL", title="🏈 NFL Tape-Delay Replay", first_season=1999,
    # A real NFL broadcast runs ~3h10m for 60 minutes of game clock.
    broadcast_minutes=190.0, baseline_label="last 3 seasons", run_gaps=True,
    has_weather=True,
    espn_id_col="espn")
COLLEGE = CollegeLeague(
    name="College football", key="CFB", title="🏈 College Football Tape-Delay Replay",
    first_season=cfb_feed.FIRST_SEASON,
    # ~3h20m. One college season has about as many team-games as three NFL ones.
    broadcast_minutes=200.0, baseline_label="last season's FBS-vs-FBS games",
    group_label="Conference", untimed_ot=True, clock=core.CFB_CLOCK,
    season_group_label="Conference", season_over=(2, 1))
LEAGUES = {lg.name: lg for lg in (NFL, COLLEGE)}


# ---------- Other games ----------
@st.cache_data(ttl=20)
def load_scoreboard(league_key: str) -> list[scoreboard.TickerGame]:
    """The league's games on ESPN's scoreboard (scoreboard.games), or none
    if it can't be read: the ticker then just doesn't show. Cached 20s like
    the live play feeds, and shared by every viewer."""
    try:
        return scoreboard.games(league_key)
    except Exception:
        return []


# ---------- Percentile baselines ----------
# The replay's percentile colors, from the league's earlier seasons
# (`League.baseline_pbp`). All seven are built from one load of those seasons
# (`compute_baselines`) and kept together (`_baseline_bundle`); the
# play-by-play itself isn't kept. The season store publishes the bundle for
# each league's current season, so a fresh deploy downloads ~1.5 MB instead
# of loading a season or three of play-by-play (over a gigabyte at its peak
# for college, which crashed the app on Streamlit Community Cloud).
BASELINE_KINDS = ("stat", "situational", "series", "line", "player", "tendency", "chart")
# The seasons the season store has baselines for, from these on: the NFL's
# use the three seasons before (data from 1999), college's the one before
# (its release's files before 2014 lack columns the app reads). Keep in step
# with .github/workflows/season_store.yml.
BASELINE_STORE_FIRST = {"NFL": 2000, "College football": 2015}


def compute_baselines(league_name: str, season: int) -> dict:
    """Every percentile baseline for `season`, by `BASELINE_KINDS`, from one
    load of the baseline play-by-play. A kind that can't be built (no
    data, a network error) is {}."""
    lg = LEAGUES[league_name]
    try:
        raw = lg._baseline_pbp_uncached(season)
    except Exception:  # network error, missing season data, etc.
        raw = None
    if raw is None or raw.empty:
        return {k: {} for k in BASELINE_KINDS}
    out = {
        "stat": core.stat_distributions(raw),
        "situational": core.situational_distributions(raw),
        "series": {"series": core.series_distributions(raw),
                   "splits": core.play_split_distributions(raw)},
        "line": core.line_play_distributions(raw),
        "player": core.player_distributions(raw),
        "tendency": core.tendency_baselines(raw, lg.run_gaps),
        "chart": {},
    }
    if "play_id" in raw.columns:
        # FTN's charting of the baseline seasons it has (2022 on), from game ids' seasons.
        seasons = sorted({int(g[:4]) for g in raw["game_id"].astype(str).unique() if g[:4].isdigit()})
        ftn = [c for c in (lg.charting(s) for s in seasons) if not c.empty]
        charted = core.with_charting(raw, pd.concat(ftn, ignore_index=True)) if ftn else raw
        out["chart"] = core.chart_distributions(charted)
    return out


def _stored_baselines(league_name: str, season: int) -> dict | None:
    """The season store's bundle for `season`, if it has one built by this code."""
    if season < BASELINE_STORE_FIRST.get(league_name, 10_000):
        return None
    data = _store_get(season_store.asset_name(league_name, season, "baselines"))
    try:
        return season_store.unpack_tree(data, _CODE_VERSION) if data else None
    except Exception:
        return None


@st.cache_data(ttl=86400, max_entries=2, show_spinner=False)
def _baseline_bundle(league_name: str, season: int) -> dict:
    """`compute_baselines`, from the season store, else the disk cache (its
    seasons are over), else computed. Failures are cached too (as {}), so a
    missing season or a dropped network doesn't make every auto-refresh
    rerun retry the download."""
    stored = _stored_baselines(league_name, season)
    if stored is not None:
        return stored
    if LEAGUES[league_name].season_final(season - 1):
        return disk_cached("baselines", (league_name, season),
                           lambda: compute_baselines(league_name, season))
    return compute_baselines(league_name, season)


def _stat_baselines(league: str, season: int) -> dict[str, np.ndarray]:
    return _baseline_bundle(league, season).get("stat", {})


def _situational_baselines(league: str, season: int) -> dict[str, dict[str, np.ndarray]]:
    return _baseline_bundle(league, season).get("situational", {})


def _series_baselines(league: str, season: int) -> dict[str, dict]:
    return _baseline_bundle(league, season).get("series", {})


def _line_baselines(league: str, season: int) -> dict[str, np.ndarray]:
    return _baseline_bundle(league, season).get("line", {})


def _player_baselines(league: str, season: int) -> dict[str, dict[str, np.ndarray]]:
    return _baseline_bundle(league, season).get("player", {})


def _tendency_baselines(league: str, season: int) -> dict[str, dict[str, pd.DataFrame]]:
    return _baseline_bundle(league, season).get("tendency", {})


def tendency_baselines(league: League, season: int) -> dict[str, dict[str, pd.DataFrame]]:
    """League-wide tendencies for `season`'s baseline, by
    `core.TENDENCY_DOWNS` option (see `core.tendency_baselines`)."""
    return _tendency_baselines(league.name, season)


def player_baselines(league: League, season: int) -> dict[str, dict[str, np.ndarray]]:
    """Player leaders percentile baselines for `season`, by table kind and stat."""
    return _player_baselines(league.name, season)


def _chart_baselines(league: str, season: int) -> dict[str, np.ndarray]:
    return _baseline_bundle(league, season).get("chart", {})


def chart_baselines(league: League, season: int) -> dict[str, np.ndarray]:
    """The replay's Charting baselines for `season`: each number over the
    baseline seasons' team-games (FTN's where it has charted them), by stat."""
    return _chart_baselines(league.name, season)


def line_baselines(league: League, season: int) -> dict[str, np.ndarray]:
    """Line play percentile baselines for `season`, by stat."""
    return _line_baselines(league.name, season)


def series_baselines(league: League, season: int) -> dict[str, dict]:
    """Series success ("series": SCR by `core.SERIES_ROWS` row) and play-type
    split ("splits": by `core.PLAY_SPLITS` row and rate) baselines for
    `season`, over team-games."""
    return _series_baselines(league.name, season)


def stat_baselines(league: League, season: int) -> dict[str, np.ndarray]:
    """Team stats percentile baselines for `season`, by stat."""
    return _stat_baselines(league.name, season)


def situational_baselines(league: League, season: int) -> dict[str, dict[str, np.ndarray]]:
    """Situational success-rate baselines for `season`, by situation and metric."""
    return _situational_baselines(league.name, season)


# ---------- Disk cache (finished seasons) ----------
# A finished season's published data doesn't change, so its play-by-play and
# Season stats tables are computed once and kept on disk: a restart, or the
# server sleeping, doesn't mean downloading and computing them again. Files
# are keyed by what they were built from plus a hash of the code that builds
# them, so a change to the stat logic starts over instead of serving old
# numbers. The oldest-used files go once the folder passes its size cap.
SEASON_CACHE_DIR = Path(os.environ.get("SEASON_CACHE_DIR",
                                       nflfastr_models.CACHE_DIR / "seasons"))
SEASON_CACHE_MAX_BYTES = int(float(os.environ.get("SEASON_CACHE_MAX_GB", "2")) * 1e9)
# Bump to drop every saved season (e.g. after nflverse republishes old seasons).
SEASON_CACHE_EPOCH = 1
_CODE_FILES = ("replay_core.py", "leagues.py", "cfb_feed.py", "live_feed.py",
               "nflfastr_models.py", "season_store.py")


def _code_version() -> str:
    """A hash of the modules the cached data is built with."""
    h = hashlib.sha256(str(SEASON_CACHE_EPOCH).encode())
    here = Path(__file__).resolve().parent
    for name in _CODE_FILES:
        try:
            h.update((here / name).read_bytes())
        except OSError:
            h.update(name.encode())
    return h.hexdigest()[:12]


_CODE_VERSION = _code_version()


def _disk_path(kind: str, key: tuple) -> Path:
    digest = hashlib.sha256(repr((key, _CODE_VERSION)).encode()).hexdigest()[:24]
    return SEASON_CACHE_DIR / f"{kind}_{key[0].replace(' ', '_')}_{key[1]}_{digest}.pkl"


def disk_cached(kind: str, key: tuple, build, folder: str = bucket.CODE, keep=lambda value: True):
    """`build()`'s result, saved under (`kind`, `key`, the code's hash) the
    first time and read back after that. `key` starts (league name, season).
    A file that can't be read is built again; a cache that can't be written
    is skipped, so the page works the same, only slower. Where a bucket is
    configured, instances share the files through its `folder`. A value
    `keep` turns down (built while some of its data couldn't be read) isn't
    saved."""
    path = _disk_path(kind, key)
    shared = f"{folder}/seasons/{path.name}"
    if not path.exists():
        bucket.get(shared, path)
    try:
        with path.open("rb") as f:
            value = pickle.load(f)
        os.utime(path)  # most recently used: pruned last
        return value
    except FileNotFoundError:
        pass
    except Exception:  # truncated or from another pandas: build it again
        path.unlink(missing_ok=True)
    value = build()
    if not keep(value):
        return value
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)  # whole files only, for other sessions reading it
        bucket.put(path, shared)
        _prune_disk_cache()
    except OSError:
        pass
    return value


def _prune_disk_cache() -> None:
    """Delete the least recently used files past `SEASON_CACHE_MAX_BYTES`
    (files from an older version of the code are never read again, so they
    go first)."""
    stats = []
    for p in [*SEASON_CACHE_DIR.glob("*.pkl"), *SEASON_CACHE_DIR.glob("store/*"),
              *SEASON_CACHE_DIR.glob("pbp/*.parquet")]:
        try:
            stats.append((p.stat().st_mtime, p.stat().st_size, p))
        except OSError:
            continue
    total = sum(size for _, size, _ in stats)
    for _, size, p in sorted(stats):
        if total <= SEASON_CACHE_MAX_BYTES:
            break
        p.unlink(missing_ok=True)
        total -= size


# ---------- Season store ----------
# The pages' season numbers, precomputed (season_store.py) and published as
# release assets of this public repo: the finished seasons' in one release,
# the seasons under way in another (.github/workflows/season_store.yml and
# current_season_store.yml). A file built by other code than the app's is
# ignored. Files are kept on disk once read.
_RELEASES = "https://github.com/bullaspc/nfl_replays_pbp/releases/download"
SEASON_STORE_URL = os.environ.get("SEASON_STORE_URL", f"{_RELEASES}/season-store-v2")
CURRENT_STORE_URL = os.environ.get("CURRENT_STORE_URL", f"{_RELEASES}/season-store-current")
# The leagues and first seasons the workflow publishes.
SEASON_STORE_FIRST = {"NFL": 2016, "College football": 2016}
CURRENT_STORE_LEAGUES = {"NFL", "College football"}
# The store is rebuilt after the league's data is, and GitHub runs its
# schedule late (about every 7 hours, a day at worst). Until then the pages
# read the last whole build rather than computing the season themselves, up
# to this much older than the data.
CURRENT_STORE_MAX_LAG_HOURS = 36
FINAL = "final"  # the data stamp of a finished season, which won't change


def _store_get(name: str, base: str | None = None) -> bytes | None:
    try:
        r = requests.get(f"{base or SEASON_STORE_URL}/{name}", timeout=20)
        return r.content if r.status_code == 200 else None
    except requests.RequestException:
        return None


def _read_manifest(league_name: str, season: int, base: str) -> dict | None:
    """A season's manifest at `base`, if it was built by this code."""
    data = _store_get(season_store.asset_name(league_name, season, "manifest"), base)
    try:
        m = json.loads(data) if data else None
    except ValueError:
        return None
    return m if m and m.get("code") == _CODE_VERSION and m.get("format") == season_store.FORMAT else None


@st.cache_data(ttl=3600, max_entries=40, show_spinner=False)
def _store_manifest(league_name: str, season: int) -> dict | None:
    """A finished season's manifest, checked again hourly, so files the
    workflow publishes after a deploy are picked up."""
    if season < SEASON_STORE_FIRST.get(league_name, 10_000):
        return None
    return _read_manifest(league_name, season, SEASON_STORE_URL)


@st.cache_data(ttl=300, max_entries=8, show_spinner=False)
def _current_manifest(league_name: str, season: int) -> dict | None:
    """The newest build of the season under way, checked again every 5 minutes."""
    if league_name not in CURRENT_STORE_LEAGUES:
        return None
    return _read_manifest(league_name, season, CURRENT_STORE_URL)


# Each season's builds seen, by data stamp: a page that started on one finishes
# on it when a newer one comes out meanwhile (its files stay published until
# the build after that). The last two.
_MANIFESTS: dict[tuple[str, int], dict[str, dict]] = {}


def _newest_build(league_name: str, season: int) -> dict | None:
    """The newest build's manifest, kept in `_MANIFESTS`: the last one seen
    while it can't be read (GitHub replaces a file by deleting it first)."""
    if league_name not in CURRENT_STORE_LEAGUES:
        return None
    seen = _MANIFESTS.setdefault((league_name, season), {})
    m = _current_manifest(league_name, season)
    if m and seen.get(m["stamp"]) != m:
        seen.pop(m["stamp"], None)
        seen[m["stamp"]] = m
        for old in list(seen)[:-2]:
            seen.pop(old, None)
    return m or next(reversed(seen.values()), None)


def _manifest_for(league_name: str, season: int, key: str) -> dict | None:
    """The manifest of the build holding the data `key` (`data_stamp()`), or None."""
    if key == FINAL:
        return _store_manifest(league_name, season)
    _newest_build(league_name, season)
    return _MANIFESTS.get((league_name, season), {}).get(key)


def _stamp_time(stamp: str) -> datetime | None:
    """A release's stamp ("2027-01-02 04:27:41 EST") as a time, without its zone."""
    try:
        return datetime.fromisoformat(stamp[:19])
    except ValueError:
        return None


def data_stamp(league: "League", season: int, stamp: str) -> str:
    """Which data the season numbers come from, given the league's stamp now:
    `FINAL` for a finished season, the season store's stamp while its last
    build is recent enough, else `stamp`. The NFL's season computes in
    seconds, so there a build that lacks a finished game isn't used."""
    if league.season_final(season):
        return FINAL
    m = _newest_build(league.name, season)
    if not m or m["stamp"] == stamp or _manifest_for(league.name, season, stamp):
        return stamp
    now, built = _stamp_time(stamp), _stamp_time(m["stamp"])  # an unknown stamp: the store's
    if now and built and (now - built).total_seconds() > CURRENT_STORE_MAX_LAG_HOURS * 3600:
        return stamp
    if now and league.name == "NFL":
        sched = load_schedule(season)
        if not sched.empty and not set(sched.loc[sched["result"].notna(), "game_id"]) <= set(m["games"]["game_id"]):
            return stamp
    return m["stamp"]


def data_note(league: "League", season: int, stamp: str) -> str:
    """"Data as of …" for the pages: the data their numbers come from."""
    key = data_stamp(league, season, stamp)
    if key in (FINAL, stamp):
        return f"Data as of {stamp}"
    now, built = _stamp_time(stamp), _stamp_time(key)
    newer = now and built and now > built
    return f"Data as of {key}" + (f" (the {stamp} update is being prepared)" if newer else "")


def _write_file(path: Path, data: bytes) -> bool:
    """`data` at `path`, whole or not at all; False if it can't be written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def _drop_older(path: Path, pattern: str, keep: int = 1) -> None:
    """Deletes the files of `path`'s folder matching `pattern` but the `keep`
    newest: a season's earlier builds (Cloud Run's disk is its memory)."""
    try:
        for p in sorted(path.parent.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)[keep:]:
            if p != path:
                p.unlink(missing_ok=True)
    except OSError:
        pass


def _store_bytes(league_name: str, season: int, key: str, what: str) -> bytes | None:
    """A file of the season store's build of `key`, from the disk, else
    downloaded; None without one."""
    m = _manifest_for(league_name, season, key)
    if not m:
        return None
    build = m.get("build", "")
    name = season_store.asset_name(league_name, season, what, build)
    path = SEASON_CACHE_DIR / "store" / f"{_CODE_VERSION}_{name}"
    try:
        data = path.read_bytes()
        os.utime(path)
        return data
    except OSError:
        pass
    data = _store_get(name, CURRENT_STORE_URL if build else SEASON_STORE_URL)
    if not data or not season_store.valid(data, _CODE_VERSION, m.get("stamp")):
        return None
    if _write_file(path, data):
        if build:
            builds = {x.get("build") for x in _MANIFESTS.get((league_name, season), {}).values()}
            for p in path.parent.glob(f"*_{league_name.replace(' ', '_')}_{season}_*"):
                if not any(f"_{season}_{b}_" in p.name for b in builds):
                    p.unlink(missing_ok=True)
        _prune_disk_cache()
    return data


def _stored_selection(league_name: str, season: int, key: str, weeks: tuple[int, int], part: str) -> bytes | None:
    """The stored bundle of a selection's games, or None."""
    if not _manifest_for(league_name, season, key):
        return None
    index = SeasonIndex(*_season_index(league_name, season, key))
    name = season_store.lookup(index.reg_weeks, index.has_post, weeks, part)
    return _store_bytes(league_name, season, key, name) if name else None


def _stored_tables(league_name: str, season: int, key: str, weeks: tuple[int, int], part: str,
                   play_filter: core.PlayFilter, venue: str | None, adjusted: bool) -> dict | None:
    """The selection's tables from the season store, or None if it doesn't
    keep this selection (or can't be reached)."""
    variant = season_store.variant(play_filter, venue, adjusted)
    data = variant and _stored_selection(league_name, season, key, weeks, part)
    try:
        packed = season_store.member(data, variant) if data else None
        return season_store.unpack_tables(packed, _CODE_VERSION) if packed else None
    except Exception:
        return None


def _stored_extras(league_name: str, season: int, key: str, weeks: tuple[int, int], part: str,
                   play_filter: core.PlayFilter, what: str):
    """One of `season_extras()` over the selection from the season store, or None."""
    name = season_store.filter_name(play_filter)
    data = name and _stored_selection(league_name, season, key, weeks, part)
    try:
        packed = season_store.member(data, f"extras_{name}") if data else None
        return season_store.unpack_tree(packed, _CODE_VERSION).get(what) if packed else None
    except Exception:
        return None


def _stored_by_game(league_name: str, season: int, key: str, what: str) -> pd.DataFrame | None:
    """One of `season_by_game()`'s tables from the season store, or None."""
    data = _store_bytes(league_name, season, key, "season")
    try:
        packed = season_store.member(data, what) if data else None
        return season_store.unpack_tree(packed, _CODE_VERSION)["df"] if packed else None
    except Exception:
        return None


# ---------- A season's play-by-play ----------
# Kept on disk as parquet (the season store's, or built here the first time),
# so a page can read two teams' games in a tenth of a second.
def _pbp_path(league_name: str, season: int, key: str) -> Path:
    digest = hashlib.sha256(f"{_CODE_VERSION}|{key}".encode()).hexdigest()[:16]
    return SEASON_CACHE_DIR / "pbp" / f"{league_name.replace(' ', '_')}_{season}_{digest}.parquet"


def _pbp_shared(path: Path, key: str) -> str:
    """The file's name in the bucket."""
    return f"{bucket.CODE if key == FINAL else bucket.RECENT}/seasons/{path.name}"


def _pbp_file(league_name: str, season: int, key: str) -> Path | None:
    """The season's play-by-play on disk, copied from the season store or
    the bucket if need be; None if it has to be built."""
    path = _pbp_path(league_name, season, key)
    if path.exists():
        return path
    m = _manifest_for(league_name, season, key)
    if m:
        build = m.get("build", "")
        data = _store_get(season_store.asset_name(league_name, season, "pbp", build),
                          CURRENT_STORE_URL if build else SEASON_STORE_URL)
        frame = season_store.frame_bytes(data, _CODE_VERSION, m.get("stamp")) if data else None
        if frame and _write_file(path, frame):
            _drop_older(path, f"{league_name.replace(' ', '_')}_{season}_*.parquet")
            return path
    if not key.startswith("unknown") and bucket.get(_pbp_shared(path, key), path):
        return path
    return None


def _season_frame(league_name: str, season: int, key: str, build, keep=lambda: True) -> pd.DataFrame:
    """The season's play-by-play of the data `key`: from its file, else
    `build()`, kept as that file (unless `keep()` says no)."""
    if key != FINAL and LEAGUES[league_name].season_final(season):
        return build()  # what `_final_season_pbp` keeps
    path = _pbp_file(league_name, season, key)
    if path is not None:
        try:
            return pd.read_parquet(path)
        except Exception:  # truncated
            path.unlink(missing_ok=True)
    df = build()
    # A store's stamp whose file couldn't be read: this is the newer data.
    if key != FINAL and (key.startswith("unknown") or key != LEAGUES[league_name].stamp()):
        return df
    path = _pbp_path(league_name, season, key)
    if keep() and _write_file(path, season_store.frame_file(df)):
        _drop_older(path, f"{league_name.replace(' ', '_')}_{season}_*.parquet")
        bucket.put(path, _pbp_shared(path, key))
        _prune_disk_cache()
    return df


# A season's play-by-play (a college one is ~400 MB in memory) is shared,
# not copied: st.cache_data unpickles a fresh copy on every call, and a
# Season stats run makes several, which crashed Community Cloud. Callers
# must not modify it (`season_plays` slices into a new frame).
@st.cache_resource(max_entries=4, show_spinner=False)
def _final_season_pbp(league_name: str, season: int) -> pd.DataFrame:
    """A finished season's `League.season_pbp`."""
    league = LEAGUES[league_name]
    return _season_frame(league_name, season, FINAL, lambda: league._season_pbp(season, league.stamp()))


@st.cache_data(max_entries=8, show_spinner=False)
def _team_plays(league_name: str, season: int, key: str, teams: tuple[str, ...]) -> pd.DataFrame:
    """The whole games `teams` played, as in `season_pbp`, read from its
    file without loading the season (4–6 MB a team)."""
    path = _pbp_file(league_name, season, key)
    if path is not None:
        try:
            return pd.read_parquet(path, filters=[[("home_team", "in", list(teams))],
                                                  [("away_team", "in", list(teams))]])
        except Exception:
            pass
    pbp = LEAGUES[league_name].season_pbp(season, key)
    return pbp[pbp["home_team"].isin(teams) | pbp["away_team"].isin(teams)]


@dataclass(frozen=True)
class SeasonIndex:
    """A season's finished games (`season_store.GAME_COLS`) and ranked teams
    (`League.season_teams`), without its play-by-play."""
    games: pd.DataFrame
    teams: pd.Series

    @property
    def reg_weeks(self) -> list[int]:
        return sorted(int(w) for w in self.games.loc[~self.games["postseason"], "week"].dropna().unique())

    @property
    def has_post(self) -> bool:
        return bool(self.games["postseason"].any())


@st.cache_data(max_entries=12, show_spinner=False)
def _season_index(league_name: str, season: int, key: str) -> tuple[pd.DataFrame, pd.Series]:
    m = _manifest_for(league_name, season, key)
    if m:
        return pd.DataFrame(m["games"]), pd.Series(m["teams"], dtype=object)
    league = LEAGUES[league_name]
    pbp = league.season_pbp(season, key)
    return season_store.season_games(pbp), league._season_teams(season, league.stamp() if key == FINAL else key)


def season_index(league: League, season: int, stamp: str) -> SeasonIndex:
    """The season's games and teams. Raises GameLoadError like `season_pbp`."""
    return SeasonIndex(*_season_index(league.name, season, data_stamp(league, season, stamp)))


# ---------- Season stats ----------
# Which games the Season stats page counts: (regular season, postseason).
SEASON_PARTS = {"Regular season": (True, False), "Postseason": (False, True),
                "Both": (True, True)}


def _in_selection(df: pd.DataFrame, weeks: tuple[int, int], part: str) -> pd.Series:
    """Which rows (`week`, `postseason`) are in the selection's games."""
    reg, post = SEASON_PARTS[part]
    keep = df["postseason"] & post
    if reg:
        keep |= ~df["postseason"] & df["week"].between(*weeks)
    return keep


def season_plays(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                 play_filter: core.PlayFilter = core.NO_FILTER,
                 teams: tuple[str, ...] | None = None) -> pd.DataFrame:
    """The season's plays in regular-season `weeks` (inclusive) and/or the
    postseason, as `SEASON_PARTS[part]` says, in the situations
    `play_filter` names (`core.filter_plays_by`). With `teams`, only the
    games they played, which is all a page about one or two teams should
    ask for: the whole season takes up to 400 MB."""
    pbp = (league.season_pbp(season, stamp) if teams is None else
           _team_plays(league.name, season, data_stamp(league, season, stamp), tuple(sorted(teams))))
    pbp = pbp[_in_selection(pbp, weeks, part)]
    if play_filter == core.NO_FILTER:
        return pbp
    # The score before each play, and the points on it (the middle eight),
    # need whole games, so they're taken first.
    return core.filter_plays_by(pd.concat([pbp.assign(_margin=core.pre_play_margin(pbp)),
                                           core.play_points(pbp)], axis=1), play_filter)


def selection_games(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str) -> pd.DataFrame:
    """The selection's games (`season_store.GAME_COLS`)."""
    games = season_index(league, season, stamp).games
    return games[_in_selection(games, weeks, part)]


# How the Season stats page's numbers are taken: as played, or adjusted for
# the opponents faced (core.opponent_adjust).
SEASON_ADJUST = {"Raw": False, "Opponent-adjusted": True}


def _scrimmage(pbp: pd.DataFrame) -> int:
    return int(((pbp["pass_attempt"] == 1) | (pbp["rush_attempt"] == 1)).sum())


def _chart_version(league: League, season: int, key: str) -> str:
    """What FTN's charting in the numbers depends on: the store's build, or
    its release's stamp; "" where it can't change."""
    if key == FINAL or not isinstance(league, NFLLeague) or season < CHART_FIRST_SEASON:
        return ""
    m = _manifest_for(league.name, season, key)
    return m["build"] if m else nflverse_stamp("ftn_charting")


@st.cache_data(max_entries=6, show_spinner=False)
def _season_tables(league_name: str, season: int, key: str, weeks: tuple[int, int],
                   part: str, play_filter: core.PlayFilter, venue: str | None,
                   adjusted: bool, charted: str = "") -> dict:
    """`season_tables()` of the data `key`: the season store's, else computed
    (about 10 s for the NFL, up to a minute for college) and kept on disk."""
    stored = _stored_tables(league_name, season, key, weeks, part, play_filter, venue, adjusted)
    if stored is not None:
        return stored
    build = lambda: _build_season_tables(league_name, season, key, weeks, part,  # noqa: E731
                                         play_filter, venue, adjusted)

    def keep(t: dict) -> bool:
        # Not when a store build's play-by-play couldn't be read and today's stood in for it.
        return (_whole_tables(t, league_name, season)
                and (key in (FINAL, LEAGUES[league_name].stamp()) or _pbp_path(league_name, season, key).exists()))

    selection = (league_name, season, weeks, part, tuple(play_filter), venue, adjusted)
    if key == FINAL:
        return disk_cached("tables", selection, build, keep=keep)
    if not bucket.name() or any(s.startswith("unknown") for s in (key, charted)):
        return build()
    # With a bucket, once per rebuild of the data for every instance.
    return disk_cached("tables", (*selection, key, charted), build, bucket.RECENT, keep)


def _whole_tables(tables: dict, league_name: str, season: int) -> bool:
    """False for tables built while the teams or FTN's charting couldn't be
    read: fine for this run, not to be saved."""
    charted = league_name != "NFL" or season < CHART_FIRST_SEASON or not LEAGUES[league_name].charting(season).empty
    return charted and not tables["offense"].empty


def _build_season_tables(league_name: str, season: int, stamp: str, weeks: tuple[int, int],
                         part: str, play_filter: core.PlayFilter, venue: str | None,
                         adjusted: bool) -> dict:
    return _build_tables(league_name, season, stamp, weeks, part, play_filter, venue, (adjusted,))[adjusted]


def _build_tables(league_name: str, season: int, stamp: str, weeks: tuple[int, int], part: str,
                  play_filter: core.PlayFilter, venue: str | None, adjusts: tuple[bool, ...]) -> dict[bool, dict]:
    """The selection's tables as played (False) and / or opponent-adjusted
    (True): most of the work is the same for both."""
    league = LEAGUES[league_name]
    # FTN's charting adds core.CHART_ROWS to the team tables (chart_stamp keys the cache).
    pbp = core.with_charting(season_plays(league, season, stamp, weeks, part, play_filter),
                             league.charting(season))
    every = _scrimmage(season_plays(league, season, stamp, weeks, part))
    ranked = list(league.season_teams(season, stamp).index)
    missing = league.missing_stats(pbp)

    def _rows(df: pd.DataFrame) -> pd.DataFrame:
        return df[df.index.isin(ranked)] if ranked and not df.empty else df

    # Every team plays a part in the adjustment, then only the ranked are kept.
    # Opponent strengths always come from all of a team's games; a venue only
    # picks which of its own games are shown (and adjusted).
    offense, defense = core.season_team_table(pbp), core.season_team_table(pbp, "defteam")
    situational, sit_defense = core.season_situational(pbp), core.season_situational(pbp, "defteam")
    if venue:
        v_offense = core.season_team_table(pbp, venue=venue)
        v_defense = core.season_team_table(pbp, "defteam", venue)
        v_situational = core.season_situational(pbp, venue=venue)
        v_sit_defense = core.season_situational(pbp, "defteam", venue)
    team_plays = core.venue_plays(pbp, venue)
    players = {kind: core.season_players(team_plays, kind, missing, teams=ranked or None)
               for kind in core.PLAYER_NAME_COL}
    as_played = {
        "defenders": core.season_defenders(core.venue_plays(pbp, venue, "defteam"), missing,
                                           teams=ranked or None),
        # Kickers and punters, as played (no opponent adjustment).
        "kicking": core.season_kickers(team_plays, teams=ranked or None),
        "punting": core.season_punters(team_plays, teams=ranked or None),
        # Who gets the ball, as played.
        "usage": core.season_usage(team_plays, teams=ranked or None),
    }

    def _tables(offense, defense, situational, sit_defense, players) -> dict:
        situational = _rows(situational)
        return {
            "offense": _rows(offense),
            "defense": _rows(defense),
            **players,
            **as_played,
            "situational_team": situational,
            "situational_defense": _rows(sit_defense),
            "situational": core.situational_distributions_from(situational),
            "missing": missing,
            "play_share": _scrimmage(pbp) / every if every else 1.0,
            "charted": core.charted_games(pbp),
        }

    out = {}
    if False in adjusts:
        out[False] = (_tables(v_offense, v_defense, v_situational, v_sit_defense, players) if venue else
                      _tables(offense, defense, situational, sit_defense, players))
    if True in adjusts:
        games = core.season_games(pbp)
        offense, defense, off_strength, def_strength = core.opponent_adjust(offense, defense, games)
        situational, sit_defense, sit_off, sit_def = core.opponent_adjust(
            situational, sit_defense, games, set())
        if venue:
            v_games = core.venue_games(games, venue)
            offense = core.apply_strength(v_offense, def_strength, v_games)
            defense = core.apply_strength(v_defense, off_strength, v_games)
            situational = core.apply_strength(v_situational, sit_def, v_games)
            sit_defense = core.apply_strength(v_sit_defense, sit_off, v_games)
        players = {kind: core.adjust_players(df, team_plays, kind, def_strength)
                   for kind, df in players.items()}
        # Additive, so a few plays can land past a stat's range.
        out[True] = _tables(*(core.possible_values(t) for t in (offense, defense, situational, sit_defense)),
                            {kind: core.possible_values(df) for kind, df in players.items()})
    return out


def season_tables(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                  adjust: str = "Raw", play_filter: core.PlayFilter = core.NO_FILTER,
                  venue: str = "All") -> dict:
    """The Season stats page's tables for the selection, cached: "offense" /
    "defense" (`core.season_team_table`, the ranked teams only), the
    "passing" / "rushing" / "receiving" / "defenders" / "usage" leaderboards, each
    ranked offense's situational success ("situational_team",
    `core.season_situational`) and their distributions ("situational"),
    what each ranked defense allowed by situation ("situational_defense"), the
    leader columns the data lacks ("missing") and the share of the
    selection's scrimmage plays `play_filter` keeps ("play_share"). `venue`
    (`core.VENUES`) keeps each team's home or away games. With `adjust`
    "Opponent-adjusted" (`SEASON_ADJUST`) the team tables, situational
    success and player rates are adjusted for the opponents faced
    (`core.opponent_adjust` / `core.adjust_players`), opponent strengths
    from all games (`core.apply_strength` for a venue); counts, penalties
    and defenders aren't. Where the league has FTN's charting
    (`League.charting`), the team tables add `core.CHART_ROWS`, and
    "charted" is (games charted, games) in the selection."""
    key = data_stamp(league, season, stamp)
    return _season_tables(league.name, season, key, tuple(int(w) for w in weeks), part, play_filter,
                          core.VENUES[venue], SEASON_ADJUST[adjust], _chart_version(league, season, key))


@st.cache_data(max_entries=6, show_spinner=False)
def _season_nextgen(league_name: str, season: int, stamp: str, ngs_stamp: str,
                    weeks: tuple[int, int], part: str, venue: str | None) -> dict:
    league = LEAGUES[league_name]
    ngs = league.nextgen(season)
    if not ngs:
        return {}
    every = season_index(league, season, stamp).games
    games = selection_games(league, season, stamp, weeks, part)  # whole games: no situation filter
    reg_weeks = every.loc[~every["postseason"], "week"].dropna()
    post_weeks = every.loc[every["postseason"], "week"].dropna().unique()
    out = {}
    for kind, df in ngs.items():
        # Week 0 is NGS's own regular season: used when that's the selection
        # and NGS has the same weeks published as the play-by-play.
        ngs_reg = df.loc[(df["season_type"] == "REG") & (df["week"] > 0), "week"] if not df.empty else []
        whole = (SEASON_PARTS[part] == (True, False) and venue is None and len(reg_weeks)
                 and tuple(weeks) == (int(reg_weeks.min()), int(reg_weeks.max()))
                 and len(ngs_reg) and int(max(ngs_reg)) == int(reg_weeks.max()))
        out[kind] = core.ngs_season(df, kind, core.team_games(games, venue), post_weeks, bool(whole))
        out[kind].attrs["whole_season"] = bool(whole)  # for the page's caption
    return out


def season_nextgen(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                   venue: str = "All") -> dict[str, pd.DataFrame]:
    """Next Gen Stats per (gsis_id, team) for the Season stats leaderboards
    (`core.ngs_season`, `core.NGS_COLS`) over the selection's weeks, games
    and venue; whole games, so the situation filters don't apply. Each
    table's attrs["whole_season"] says whether it's NGS's own season line.
    Empty where the league has none."""
    ngs_stamp = nflverse_stamp("nextgen_stats") if isinstance(league, NFLLeague) else ""
    return _season_nextgen(league.name, season, data_stamp(league, season, stamp), ngs_stamp, tuple(weeks), part,
                           core.VENUES[venue])


# ---------- League-wide numbers beside the tables ----------
# What the pages set a team against, for a whole selection. Each comes from
# the season store where it has the situation filter (`season_store.FILTERS`),
# without loading the season's play-by-play.
def season_by_game(pbp: pd.DataFrame, charting: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """What splits by game, so any weeks' come from the season's: each
    team-game's EPA/play ("epa", `core.game_epa`) and charting counts
    ("chart_posteam" / "chart_defteam", `core.chart_by_game`) over `pbp`."""
    charted = core.with_charting(pbp, charting)
    return {"epa": core.game_epa(pbp).to_frame("epa"),
            **{f"chart_{side}": core.chart_by_game(charted, side) for side in ("posteam", "defteam")}}


def _by_game(league: League, season: int, key: str, weeks: tuple[int, int], part: str,
             play_filter: core.PlayFilter, what: str) -> pd.DataFrame | None:
    """The selection's rows of one of `season_by_game()`'s stored tables."""
    name = season_store.filter_name(play_filter)
    df = _stored_by_game(league.name, season, key, f"{what}_{name}") if name else None
    if df is None:
        return None
    ids = selection_games(league, season, key, weeks, part)["game_id"]
    return df[df.index.get_level_values("game_id").isin(ids)]


@st.cache_data(max_entries=4, show_spinner=False)
def _season_chart_games(league_name: str, season: int, key: str, charted: str,
                        weeks: tuple[int, int], part: str, play_filter: core.PlayFilter) -> dict:
    league = LEAGUES[league_name]
    sides = ("posteam", "defteam")
    stored = {side: _by_game(league, season, key, weeks, part, play_filter, f"chart_{side}") for side in sides}
    if all(df is not None for df in stored.values()):
        return stored
    pbp = core.with_charting(season_plays(league, season, key, weeks, part, play_filter),
                             league.charting(season))
    return {side: core.chart_by_game(pbp, side) for side in sides}


def season_chart_games(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                       play_filter: core.PlayFilter = core.NO_FILTER) -> dict[str, pd.DataFrame]:
    """Each team-game's charting counts over the selection (`core.chart_by_game`,
    "posteam" for offenses, "defteam" for what each defense faced), for the
    Season stats Team tab's Charting by game: the play text's formation, plus
    FTN's charting where the league has it (`League.charting`)."""
    key = data_stamp(league, season, stamp)
    return _season_chart_games(league.name, season, key, _chart_version(league, season, key), tuple(weeks),
                               part, play_filter)


@st.cache_data(max_entries=4, show_spinner=False)
def _season_game_epa(league_name: str, season: int, key: str, weeks: tuple[int, int], part: str,
                     play_filter: core.PlayFilter) -> pd.Series:
    league = LEAGUES[league_name]
    stored = _by_game(league, season, key, weeks, part, play_filter, "epa")
    if stored is not None:
        return stored["epa"]
    return core.game_epa(season_plays(league, season, key, weeks, part, play_filter))


def season_game_epa(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                    play_filter: core.PlayFilter = core.NO_FILTER) -> pd.Series:
    """Every team-game's EPA/play over the selection (`core.game_epa`), what
    the Schedule's colors rank a game against."""
    return _season_game_epa(league.name, season, data_stamp(league, season, stamp), tuple(weeks), part, play_filter)


@st.cache_data(max_entries=6, show_spinner=False)
def _season_player_ids(league_name: str, season: int, key: str) -> pd.DataFrame:
    stored = _stored_by_game(league_name, season, key, "ids")
    if stored is not None:
        return stored
    build = lambda: core.player_ids(LEAGUES[league_name].season_pbp(season, key))  # noqa: E731
    return disk_cached("ids", (league_name, season), build) if key == FINAL else build()


def season_player_ids(league: League, season: int, stamp: str) -> pd.DataFrame:
    """(team, name, gsis_id) for the season's passers, rushers and receivers
    (`core.player_ids`), to find a season table's players on an injury
    report. Empty without ids (college)."""
    return _season_player_ids(league.name, season, data_stamp(league, season, stamp))


@st.cache_data(max_entries=6, show_spinner=False)
def _season_tendencies(league_name: str, season: int, key: str, weeks: tuple[int, int],
                       part: str, play_filter: core.PlayFilter) -> dict:
    stored = _stored_extras(league_name, season, key, weeks, part, play_filter, "tendencies")
    if stored is not None:
        return stored
    league = LEAGUES[league_name]
    return core.tendency_baselines(season_plays(league, season, key, weeks, part, play_filter),
                                   league.run_gaps)


def season_tendencies(league: League, season: int, stamp: str, weeks: tuple[int, int],
                      part: str, play_filter: core.PlayFilter = core.NO_FILTER) -> dict:
    """League-wide tendencies over the selection (`core.tendency_baselines`),
    what a team's split is compared against on the Season stats page."""
    return _season_tendencies(league.name, season, data_stamp(league, season, stamp), tuple(weeks), part,
                              play_filter)


def pack_situations(rates: pd.DataFrame, counts: dict) -> dict:
    """`core.situational_table`'s (rates, counts) as `season_store.pack_tree`
    takes it; `unpack_situations()` undoes it."""
    return {"rates": rates, "counts": pd.DataFrame([(sit, who, n["Pass"], n["Rush"])
                                                    for (sit, who), n in counts.items()],
                                                   columns=["sit", "who", "Pass", "Rush"])}


def unpack_situations(tree: dict) -> tuple[pd.DataFrame, dict]:
    return tree["rates"], {(r.sit, r.who): {"Pass": int(r.Pass), "Rush": int(r.Rush)}
                           for r in tree["counts"].itertuples()}


@st.cache_data(max_entries=6, show_spinner=False)
def _season_league_situations(league_name: str, season: int, key: str, weeks: tuple[int, int], part: str,
                              play_filter: core.PlayFilter, venue: str | None) -> tuple[pd.DataFrame, dict]:
    stored = None if venue else _stored_extras(league_name, season, key, weeks, part, play_filter, "situations")
    if stored is not None:
        return unpack_situations(stored)
    plays = season_plays(LEAGUES[league_name], season, key, weeks, part, play_filter)
    return core.situational_table(core.venue_plays(plays, venue), [None], subtotals=True)


def season_league_situations(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                             play_filter: core.PlayFilter = core.NO_FILTER,
                             venue: str = "All") -> tuple[pd.DataFrame, dict]:
    """The whole league by situation over the selection: the "League" columns
    and counts of `core.situational_table`, with the subtotals."""
    return _season_league_situations(league.name, season, data_stamp(league, season, stamp), tuple(weeks), part,
                                     play_filter, core.VENUES[venue])


def fourth_down_grades(league: League, pbp: pd.DataFrame) -> pd.DataFrame:
    """Every 4th down of `pbp`'s games graded (`core.fourth_down_calls`);
    empty where the league has no model."""
    sits = core.fourth_situations(pbp)
    wps = league.fourth_down_wp(sits) if not sits.empty else None
    return pd.DataFrame() if wps is None else core.fourth_down_calls(sits, wps)


@st.cache_data(max_entries=4, show_spinner=False)
def _season_fourth_downs(league_name: str, season: int, key: str, weeks: tuple[int, int],
                         part: str) -> pd.DataFrame:
    stored = _stored_by_game(league_name, season, key, "fourth")
    if stored is not None:
        return stored[_in_selection(stored, weeks, part)].reset_index(drop=True)
    league = LEAGUES[league_name]
    return fourth_down_grades(league, season_plays(league, season, key, weeks, part))


def season_fourth_downs(league: League, season: int, stamp: str, weeks: tuple[int, int],
                        part: str) -> pd.DataFrame:
    """Every 4th down of the selection's games graded by the decision model
    (`core.fourth_down_calls`), whole games (the score before each snap needs
    them); empty where the league has no model."""
    return _season_fourth_downs(league.name, season, data_stamp(league, season, stamp), tuple(weeks), part)


@st.cache_data(max_entries=4, show_spinner=False)
def _season_play_mix(league_name: str, season: int, key: str, weeks: tuple[int, int],
                     part: str) -> pd.DataFrame:
    stored = _stored_extras(league_name, season, key, weeks, part, core.NO_FILTER, "mix")
    if stored is not None:
        return stored
    league = LEAGUES[league_name]
    pbp = season_plays(league, season, key, weeks, part)
    teams = sorted(league.season_teams(season, key).index)
    return core.league_play_mix(pbp, teams, situational_baselines(league, season),
                                pass_rate_table(league.key))


def season_play_mix(league: League, season: int, stamp: str, weeks: tuple[int, int],
                    part: str) -> pd.DataFrame:
    """Every ranked team's run/pass mix over the selection's whole games
    (`core.league_play_mix`), fewest EPA lost per 100 calls first."""
    return _season_play_mix(league.name, season, data_stamp(league, season, stamp), tuple(weeks), part)


def season_extras(league: League, season: int, stamp: str, weeks: tuple[int, int], part: str,
                  play_filter: core.PlayFilter) -> dict:
    """A stored selection's league-wide numbers, computed
    (tools/build_season_store.py): "tendencies", "situations" and, for whole
    games, "mix" (left out without its baselines: the page computes it)."""
    plays = season_plays(league, season, stamp, weeks, part, play_filter)
    out = {"tendencies": core.tendency_baselines(plays, league.run_gaps),
           "situations": pack_situations(*core.situational_table(plays, [None], subtotals=True))}
    baselines = situational_baselines(league, season)
    if play_filter == core.NO_FILTER and baselines:
        out["mix"] = core.league_play_mix(plays, sorted(league.season_teams(season, stamp).index), baselines,
                                          pass_rate_table(league.key))
    return out


# ---------- Pre-game preview ----------
@dataclass
class Pregame:
    """What a game's spoiler-free preview is built from: `context` for
    game_summary.preview() and the `matchups` it shows (offense team ->
    `core.matchup_table`), or why there are none (`reason`)."""
    context: game_summary.MatchupContext | None
    matchups: dict
    reason: str = ""


def is_postseason(game: pd.Series) -> bool:
    """Whether a `League.games()` row is a postseason game (the NFL's
    `game_type`, college's `season_type` 3)."""
    return game.get("game_type", "REG") != "REG" or game.get("season_type") == 3


def betting_line(home: str, away: str, spread, total) -> str:
    """"Bears favored by 3, total 50.5" from the home team's spread and the total
    (either may be missing); "" without either."""
    line = ""
    if pd.notna(spread):
        line = "Pick'em" if spread == 0 else f"{home if spread > 0 else away} favored by {abs(spread):g}"
    if pd.notna(total):
        line += (", " if line else "") + f"total {total:g}"
    return line


def pregame(league: League, season: int, stamp: str, game: pd.Series) -> Pregame:
    """The Matchup page's preview of `game` (a `League.games()` row), made
    safe to read while watching it: the season numbers, snap counts and
    lineups cover only the regular-season weeks before the game's (every
    one, for a postseason game), opponent-adjusted, so neither the game nor
    anything after it is in them. The injury report and the betting line are
    the ones the game was played under."""
    away, home = game["away_team"], game["home_team"]
    names = league.team_names(season, stamp)
    week = int(game["week"])
    weeks = [w for w in season_index(league, season, stamp).reg_weeks if is_postseason(game) or w < week]
    if not weeks:
        return Pregame(None, {}, "No games were played before this one this season.")
    span = (weeks[0], weeks[-1])
    tables = season_tables(league, season, stamp, span, "Regular season", "Opponent-adjusted")
    off_table = core.season_qualified(tables["offense"], core.SEASON_MIN_PLAYS)
    def_table = core.season_qualified(tables["defense"], core.SEASON_MIN_PLAYS)
    short = [t for t in (away, home) if t not in off_table.index or t not in def_table.index]
    if short:
        return Pregame(None, {}, f"{' and '.join(short)} had fewer than {core.SEASON_MIN_PLAYS} "
                                 "plays before this game.")
    rows = core.matchup_stats(off_table, tables["missing"])
    plays = season_plays(league, season, stamp, span, "Regular season", teams=(away, home))
    sit_off = tables["situational_team"][tables["situational_team"].index.isin(off_table.index)]
    sit_def = tables["situational_defense"][tables["situational_defense"].index.isin(def_table.index)]
    situational = {away: core.situational_matchup(sit_off, sit_def, away, home, plays),
                   home: core.situational_matchup(sit_off, sit_def, home, away, plays)}

    avail = league.availability(season)
    player_ids = season_player_ids(league, season, stamp)
    reports, report_units, statuses, lineups, lineup_net = {}, {}, {}, {}, {}
    for team in (away, home):
        ids = plays.loc[(plays["home_team"] == team) | (plays["away_team"] == team),
                        "game_id"].unique()
        reports[team] = core.injury_report(avail.injuries, team, week,
                                           core.team_snaps(avail.snaps, team, ids), avail.starters)
        report_units[team] = core.availability_summary(reports[team])
        statuses[team] = core.status_by_name(reports[team], team, player_ids, avail.short_names)
        lineups[team] = core.lineup_change(avail.snaps, avail.injuries, avail.roster, team, week, ids)
        lineup_net[team] = core.lineup_groups(lineups[team])
    has_lineup = not avail.snaps.empty and not avail.injuries.empty
    adjustments = ({away: core.lineup_adjustment(lineups[away], lineups[home]),
                    home: core.lineup_adjustment(lineups[home], lineups[away])} if has_lineup else {})
    matchups = {away: core.matchup_table(off_table, def_table, away, home, rows, adjustments.get(away)),
                home: core.matchup_table(off_table, def_table, home, away, rows, adjustments.get(home))}
    # FTN's charting (NFL 2022 on), as the Matchup page's Charting table.
    chart_rows = core.matchup_chart_stats(off_table)
    charting = ({away: core.matchup_table(off_table, def_table, away, home, chart_rows),
                 home: core.matchup_table(off_table, def_table, home, away, chart_rows)}
                if chart_rows else {})
    n_charted, n_games = tables["charted"]
    charting_note = ("Under C % and No-huddle % from the play text"
                     + ("; the rest FTN Data's charting via nflverse, over the plays charted"
                        + (f" ({n_charted} of {n_games} games)" if n_charted < n_games else "")
                        if "Motion %" in chart_rows else "")
                     if charting else "")

    years = league.class_years(season, stamp)
    draft = league.draft_board(season, stamp)

    def _with_status(df: pd.DataFrame, team: str) -> pd.DataFrame:
        df = core.with_class_year(df, years, team)
        status = [statuses[team].get(p, "") for p in df["Player"]] if "Player" in df.columns else []
        if any(status):
            df = df.copy().assign(Status=status)[["Player", "Status",
                                                  *[c for c in df.columns if c != "Player"]]]
        return core.with_draft(df, draft, team)

    leaders = {}
    for kind, n in core.MATCHUP_LEADERS:
        df = tables[kind]
        for team in (away, home):
            if not df.empty:
                leaders[(team, "defense" if kind == "defenders" else kind)] = _with_status(
                    df[df["Team"] == team].drop(columns="Team").head(n), team)
    shown = ["Player", "Pos", "Status", "Snaps", "Starter", "Practice", "Injury"]

    def _off_report(team: str) -> pd.DataFrame:
        ch = lineups[team]
        return ch[~ch["Why"].isin(core.LIKELY_OUT) & (ch["Change"].abs() >= core.LINEUP_SHOWN)]

    kick = pd.Timestamp(game["game_date"])
    when = f"{game['week_label']}, {kick:%a %b} {kick.day}" + (
        ", neutral site" if game.get("location") == "Neutral" or game.get("neutral") is True else "")
    week_note = f"week {span[0]}" if span[0] == span[1] else f"weeks {span[0]}–{span[1]}"
    context = game_summary.MatchupContext(
        league=league.key, away=away, home=home, when=when,
        names={t: names.get(t, t) for t in (away, home)},
        line=betting_line(names.get(home, home), names.get(away, away),
                          game.get("spread_line"), game.get("total_line")),
        selection=f"{season} {week_note}, the games before this one, opponent-adjusted",
        n_teams=len(off_table), matchups=matchups, situational=situational, leaders=leaders,
        injuries={t: reports[t][shown] for t in (away, home)}, injury_units=report_units,
        injury_note=f"the week {week} reports" if not avail.injuries.empty else "",
        lineup_groups=lineup_net if not avail.snaps.empty else {},
        lineup_players={t: _off_report(t).drop(columns="Unit").round(2) for t in (away, home)},
        charting=charting, charting_note=charting_note)
    return Pregame(context, matchups)
