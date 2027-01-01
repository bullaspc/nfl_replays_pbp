"""
College football play-by-play in the app's nflfastR column layout.

Source: sportsdataverse's `espn_cfb_pbp` release, ESPN's college play feed run
through sportsdataverse-py's processing (its own EP/EPA and WP models, trained
on college games). It is rebuilt about once a day, like nflverse's NFL pbp.
Schedules (kickoff time, conferences, AP rank) and team info (colors, logos,
mascots) come from the same release repo.

The release carries columns that look past the play they sit on: final scores,
how the drive ended, the next play's values (`lead_*`), win probability after
the play. Reading them would leak what hasn't been watched yet, so only the
columns in `RAW_COLS` are ever read, and none of those look ahead.

`to_pbp()` maps the raw rows to `PBP_COLS` the way `live_feed` builds the NFL
layout from ESPN: the receiving team has the ball on kickoffs, the try after a
touchdown is its own row, END QUARTER / END GAME rows close each period, and
drives are numbered from changes of possession.

Live games: `fetch_summary()` reads ESPN's college summary for a game and
`live_raw()` runs it through sportsdataverse-py's own processing, the pipeline
that builds the release. Its rows have the release's columns, so `to_pbp()`
maps a live game exactly like a published one, and a game moving from live to
published keeps the same layout. No Streamlit calls here.
"""

import copy
import html
import io
import json
import os
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RELEASE = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary"
FIRST_SEASON = 2004
ESPN_LOGO = "https://a.espncdn.com/i/teamlogos/ncaa/500/{}.png"

# Every column read from the release. Each describes the play it's on (or the
# state before it), never anything later. homeScore/awayScore are the score
# after the play; home_wp_after/away_wp_after are only used for the try row
# inserted right after a touchdown, as that row's pre-snap win probability.
RAW_COLS = [
    "season", "week", "seasonType", "game_id", "game_play_number", "wallclock",
    "homeTeamId", "awayTeamId", "homeTeamAbbrev", "awayTeamAbbrev", "pos_team_id",
    "period", "clock.displayValue", "start.adj_TimeSecsRem",
    "type.text", "text", "start.down", "start.distance", "start.yardsToEndzone",
    "goal_to_go", "statYardage", "homeScore", "awayScore",
    "EPA", "EP_start", "home_wp_before", "away_wp_before", "home_wp_after", "away_wp_after",
    "pass", "rush", "completion", "sack", "int", "fumble_lost",
    "touchdown", "pass_td", "rush_td", "safety",
    "kickoff_play", "punt", "fg_attempt", "field_goal_result", "kneel_down",
    "penalty_flag", "penalty_declined", "penalty_offset", "penalty_no_play",
    "penalized_team", "yds_penalty", "first_down_created", "firstD_by_penalty",
    "yds_rushed", "yds_receiving", "air_yards", "yards_after_catch",
    "passer_player_name", "rusher_player_name", "receiver_player_name",
    "sack_player_name", "sack_player_name2", "interception_player_name",
    "pass_breakup_player_name", "fumble_forced_player_name",
    "fg_kicker_player_name", "yds_fg", "xp_kicker_player_name",
    "punter_player_name", "yds_punted", "yds_punt_return", "punt_tb", "punt_blocked",
    "pointAfterAttempt.text", "status_type_completed",
    "start.homeTeamTimeouts", "start.awayTeamTimeouts", "end.homeTeamTimeouts", "end.awayTeamTimeouts",
    "homeTeamSpread",
]

# Player-leader columns the college feed doesn't have: it has no QB hits (it
# has hurries), and only stat-crew text names tacklers (see _crew_columns).
# No scrambles either (replay_core.SCRAMBLE_COLS): the text calls them runs.
NO_QB_HITS = frozenset({"QB Hits", "Hits", "Scr", "Scr SR%", "Scr EPA/play"})
TACKLE_STATS = frozenset({"Tackles", "TFL", "Hurries"})
_TACKLE_COLS = ["solo_tackle_1_player_name", "assist_tackle_1_player_name"]


def missing_leader_stats(pbp: pd.DataFrame) -> frozenset:
    """The Player-leader columns `pbp` can't fill: QB hits and scrambles always, and
    tackles, TFLs and hurries when its text names no tacklers (games before
    late 2025, mostly), rather than a column of zeros."""
    named = any(c in pbp.columns and pbp[c].notna().any() for c in _TACKLE_COLS)
    return NO_QB_HITS if named else NO_QB_HITS | TACKLE_STATS

# A clock reading this far after both neighbours is a feed glitch (a stray
# 0:00 mid-quarter, say), not a play that happened later.
_SPIKE_SECS = 60


def _get(url: str, timeout: float = 60) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def stamp() -> str:
    """When the college pbp release was last rebuilt."""
    try:
        r = requests.get(f"{RELEASE}/espn_cfb_pbp/timestamp.json", timeout=10)
        r.raise_for_status()
        return str(r.json().get("last_updated", ""))
    except Exception:
        return ""


def _season_url(season: int) -> str:
    return f"{RELEASE}/espn_cfb_pbp/play_by_play_{int(season)}.parquet"


def read_season(season: int) -> pd.DataFrame:
    """One season of published college pbp, `RAW_COLS` only. Raises if the
    season isn't published (yet)."""
    return pd.read_parquet(io.BytesIO(_get(_season_url(season), timeout=120)), columns=RAW_COLS)


def download_season(season: int, path: Path) -> None:
    """The season's release file (~45 MB), saved to `path` as published, for
    `read_season_file`. Written whole (a temporary file, then renamed), so a
    reader never sees half a file. Raises if the season isn't published."""
    blob = _get(_season_url(season), timeout=120)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, path)


def read_season_file(path: Path | str, game_id: str | None = None) -> pd.DataFrame:
    """`RAW_COLS` of a season file `download_season` saved: all of it, or only
    the rows of `game_id`, which DuckDB reads without loading the season (~40
    ms; the same frame `read_season` filtered by game_id gives, numbered from
    0)."""
    if game_id is None:
        return pd.read_parquet(path, columns=RAW_COLS)
    import duckdb  # only needed here

    cols = ", ".join(f'"{c}"' for c in RAW_COLS)
    gid = int(game_id) if str(game_id).isdigit() else str(game_id)
    with duckdb.connect() as con:
        rel = con.sql(f"SELECT {cols} FROM read_parquet($path) WHERE game_id = $gid",
                      params={"path": str(path), "gid": gid})
        # DuckDB 2 names it to_arrow_table; 1.x has arrow().
        table = rel.to_arrow_table() if hasattr(rel, "to_arrow_table") else rel.arrow()
    return table.to_pandas()


def read_schedule(season: int) -> pd.DataFrame:
    """The season's schedule. It has final scores too: never show those."""
    try:
        return pd.read_parquet(io.BytesIO(_get(f"{RELEASE}/cfb_schedules/cfb_schedules_{int(season)}.parquet")))
    except Exception:
        return pd.DataFrame()


def read_team_info(season: int) -> pd.DataFrame:
    for s in (int(season), int(season) - 1):
        try:
            return pd.read_parquet(io.BytesIO(_get(f"{RELEASE}/cfb_team_info/cfb_team_info_{s}.parquet")))
        except Exception:
            continue
    return pd.DataFrame()


# Season rosters (CFBD's, through cfbfastR-data): school name, player name
# and class year, 1 (freshman) to 4 (senior), 2004 onward.
ROSTER_URL = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-data/main/rosters/parquet/rosters_{}.parquet"
ROSTER_COLS = ["team", "first_name", "last_name", "year"]


def read_rosters(season: int, names: dict[str, str]) -> pd.DataFrame:
    """The season's rosters (`ROSTER_COLS`), team as the play-by-play's
    abbreviation through `names` (abbreviation → school, `team_names()`);
    schools it doesn't know are dropped. Empty if it can't be read."""
    try:
        r = pd.read_parquet(io.BytesIO(_get(ROSTER_URL.format(int(season)))), columns=ROSTER_COLS)
    except Exception:
        return pd.DataFrame(columns=ROSTER_COLS)
    school_abbr = {school: abbr for abbr, school in names.items()}
    return r.assign(team=r["team"].map(school_abbr)).dropna(subset=["team"]).reset_index(drop=True)


# ---------- NFL draft prospects ----------
# The app reads the boards from models/draft_boards.csv, an archive that
# tools/build_draft_board.py adds a snapshot to (weekly, from GitHub
# Actions); these readers are for that script, so the app makes no calls.
DRAFT_ARCHIVE = Path(__file__).resolve().parent / "models" / "draft_boards.csv"
# ESPN's big board for a draft (Kiper and Reid's ranks: overall and by
# position), best first; each entry is a link to the prospect's own record.
DRAFT_BOARD_URL = ("https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/"
                   "seasons/{}/draft/athletes?limit=500")
# Past ESPN's top this many, the board's records aren't read (a past
# draft's board lists 600+, one request each): enough for all seven rounds
# (257 picks) as the board fills in toward the draft.
DRAFT_BOARD_MAX = 300
# Tankathon's big board and mock draft: always the next draft's, the year
# in the page's title.
TANKATHON_BOARD_URL = "https://www.tankathon.com/nfl/big_board"
TANKATHON_MOCK_URL = "https://www.tankathon.com/nfl/mock_draft"
# One row per player and board: ESPN's college team id (ESPN rows) or the
# school's name (Tankathon rows), the board's rank, and Tankathon's mock
# pick and NFL team. The archive adds draft_year and as_of in front.
DRAFT_COLS = ["source", "team_id", "school", "first_name", "last_name", "pos", "rank",
              "mock_pick", "mock_team"]
ARCHIVE_COLS = ["draft_year", "as_of", *DRAFT_COLS]
_TK_ROW = re.compile(
    r'mock-row-pick-number">(\d+)</div>.*?<img[^>]*?alt="([^"]*)"[^>]*?src="([^"]*)"'
    r'.*?mock-row-name">([^<]*)</div>\s*<div class="mock-row-school-position">([^<]*)<', re.S)
_TK_YEAR = re.compile(r"<title>\s*(\d{4}) NFL")


def _no_draft() -> pd.DataFrame:
    return pd.DataFrame(columns=DRAFT_COLS)


def _split_name(full: str) -> tuple[str, str]:
    first, _, last = full.strip().partition(" ")
    return first, last


def read_espn_draft_board(draft_year: int) -> pd.DataFrame:
    """ESPN's big board for `draft_year` (`DRAFT_COLS`, source "ESPN", rank
    overall, its top `DRAFT_BOARD_MAX`). Empty if unavailable."""
    try:
        refs = [i["$ref"] for i in json.loads(_get(DRAFT_BOARD_URL.format(int(draft_year)),
                                                   timeout=20))["items"]]
    except Exception:
        return _no_draft()

    def one(url: str) -> dict | None:
        try:
            return json.loads(_get(url.replace("http://", "https://", 1), timeout=20))
        except Exception:
            return None

    with ThreadPoolExecutor(8) as pool:
        players = [p for p in pool.map(one, refs[:DRAFT_BOARD_MAX]) if p]
    rows = []
    for p in players:
        attrs = {a.get("name"): a.get("value") for a in p.get("attributes", [])}
        tid = re.search(r"/teams/(\d+)", (p.get("team") or {}).get("$ref", ""))
        if not attrs.get("overall"):
            continue
        rows.append({"source": "ESPN", "team_id": int(tid.group(1)) if tid else None,
                     "school": None, "first_name": p.get("firstName", ""),
                     "last_name": p.get("lastName", ""),
                     "pos": (p.get("position") or {}).get("abbreviation", ""),
                     "rank": int(attrs["overall"]), "mock_pick": None, "mock_team": None})
    return pd.DataFrame(rows, columns=DRAFT_COLS) if rows else _no_draft()


def _tankathon_rows(html_text: str, draft_year: int) -> list[tuple]:
    """(pick, logo alt, logo src, name, "POS | School") per row of a Tankathon
    page for `draft_year`; none if the page is another draft's."""
    year = _TK_YEAR.search(html_text)
    if not year or int(year.group(1)) != int(draft_year):
        return []
    # The big board's page repeats it grouped by school below.
    html_text = html_text.split('id="big-board-by-school"')[0]
    return [tuple(html.unescape(v).strip() for v in m) for m in _TK_ROW.findall(html_text)]


def tankathon_year(html_text: str) -> int | None:
    """The draft a Tankathon page is on, from its title."""
    m = _TK_YEAR.search(html_text)
    return int(m.group(1)) if m else None


def read_tankathon(draft_year: int) -> pd.DataFrame:
    """Tankathon's big board (source "Tankathon", rank its own) with each
    player's pick in its mock draft (mock_pick, and mock_team: the NFL
    team's abbreviation), `DRAFT_COLS`. Only for the draft the site is on,
    which is the next one. Empty if unavailable or another draft's."""
    try:
        board = _tankathon_rows(_get(TANKATHON_BOARD_URL, timeout=20).decode("utf-8", "replace"),
                                draft_year)
    except Exception:
        board = []
    if not board:
        return _no_draft()
    try:
        mock = _tankathon_rows(_get(TANKATHON_MOCK_URL, timeout=20).decode("utf-8", "replace"),
                               draft_year)
    except Exception:
        mock = []
    picks, mock_school = {}, {}
    for pick, _alt, src, name, pos_school in mock:
        nfl = re.search(r"/nfl/([a-z]+)\.svg", src)
        picks.setdefault(name, (int(pick), nfl.group(1).upper() if nfl else None))
        mock_school.setdefault(name, pos_school)
    rows, seen = [], set()
    for rank, _alt, _src, name, pos_school in board:
        if name in seen:
            continue
        seen.add(name)
        pos, _, school = (s.strip() for s in pos_school.partition("|"))
        first, last = _split_name(name)
        pick, nfl_team = picks.get(name, (None, None))
        rows.append({"source": "Tankathon", "team_id": None, "school": school,
                     "first_name": first, "last_name": last, "pos": pos, "rank": int(rank),
                     "mock_pick": pick, "mock_team": nfl_team})
    # Mocked players the big board doesn't list, with their pick only.
    for name, (pick, nfl_team) in picks.items():
        if name in seen:
            continue
        seen.add(name)
        pos, _, school = (s.strip() for s in mock_school[name].partition("|"))
        first, last = _split_name(name)
        rows.append({"source": "Tankathon", "team_id": None, "school": school,
                     "first_name": first, "last_name": last, "pos": pos, "rank": None,
                     "mock_pick": pick, "mock_team": nfl_team})
    return pd.DataFrame(rows, columns=DRAFT_COLS)


def read_draft_archive(draft_year: int, path: Path = DRAFT_ARCHIVE) -> pd.DataFrame:
    """The latest snapshot of `draft_year`'s boards in the archive
    (`DRAFT_COLS` plus as_of); empty if it has none."""
    try:
        a = pd.read_csv(path, dtype={"school": str, "mock_team": str})
    except Exception:
        return pd.DataFrame(columns=["as_of", *DRAFT_COLS])
    a = a[a["draft_year"] == int(draft_year)]
    if a.empty:
        return pd.DataFrame(columns=["as_of", *DRAFT_COLS])
    return a[a["as_of"] == a["as_of"].max()].drop(columns="draft_year").reset_index(drop=True)


def board_teams(board: pd.DataFrame, ids: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """The boards with team: the play-by-play's abbreviation, from ESPN's team
    id through `ids` (`team_ids()`) or the school's name through `names`
    (`team_names()`, abbreviation → school) by `school_key()`."""
    by_id = dict(zip(ids["id"].astype(int), ids["abbr"])) if not ids.empty else {}
    by_school = {school_key(school): abbr for abbr, school in names.items()}
    tid = pd.to_numeric(board["team_id"], errors="coerce")
    team = [by_id.get(int(t)) if pd.notna(t) else by_school.get(school_key(s))
            for t, s in zip(tid, board["school"])]
    return board.assign(team=team)


# School names as other sites write them, where they differ from CFBD's
# (`team_names()`), keyed by `school_key()`.
_SCHOOL_ALIASES = {
    "miamifl": "miami", "pitt": "pittsburgh", "northcarolinastate": "ncstate",
    "appalachianstate": "appstate", "louisianamonroe": "ulmonroe", "ulm": "ulmonroe",
    "fau": "floridaatlantic", "fiu": "floridainternational", "umass": "massachusetts",
    "southernmississippi": "southernmiss",
}


def school_key(name) -> str:
    """A school's name reduced to its letters, lower case ("Texas A&M" →
    "texasam", "San José State" → "sanjosestate"), through `_SCHOOL_ALIASES`."""
    if not isinstance(name, str):
        return ""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    key = re.sub(r"[^a-z]", "", plain.lower())
    return _SCHOOL_ALIASES.get(key, key)


def _utc(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True, errors="coerce")


def _local_date(ts: pd.Series) -> pd.Series:
    """UTC timestamps → the calendar date in US Eastern time."""
    return _utc(ts).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")


def week_label(season_type, week) -> str:
    return "Postseason" if season_type == 3 else f"Week {int(week)}"


def team_ids(raw: pd.DataFrame, sched: pd.DataFrame, info: pd.DataFrame | None = None) -> pd.DataFrame:
    """(abbr, id) for every team: ESPN's abbreviations from the published plays,
    then from the schedule (it leaves them blank for games not played yet),
    then team info's as a last resort."""
    pairs = [
        raw[["homeTeamAbbrev", "homeTeamId"]].set_axis(["abbr", "id"], axis=1),
        raw[["awayTeamAbbrev", "awayTeamId"]].set_axis(["abbr", "id"], axis=1),
    ]
    if not sched.empty and {"home_abbreviation", "home_id"} <= set(sched.columns):
        pairs += [sched[[f"{s}_abbreviation", f"{s}_id"]].set_axis(["abbr", "id"], axis=1)
                  for s in ("home", "away")]
    if info is not None and not info.empty and {"abbreviation", "team_id"} <= set(info.columns):
        pairs.append(info[["abbreviation", "team_id"]].set_axis(["abbr", "id"], axis=1))
    ids = pd.concat(pairs).dropna()
    ids["id"] = ids["id"].astype(int)
    return ids.drop_duplicates("id").drop_duplicates("abbr").reset_index(drop=True)


def list_games(raw: pd.DataFrame, sched: pd.DataFrame, today: str | None = None) -> pd.DataFrame:
    """One row per game: game_id, week label, date, teams, label, conferences
    and source. Ranks are the AP rank going into the game.

    source is "published" for a finished game in the release and "live" for
    one that kicks off by `today` (US Eastern, YYYY-MM-DD) with an FBS team in
    it but isn't published yet: those are read from ESPN's feed. The release
    is rebuilt during game days too, so it can hold a game still in progress,
    frozen at build time (status_type_completed False): that one is "live"
    as well, until a build has it finished."""
    g = (raw.assign(kickoff=_utc(raw["wallclock"]),
                    unfinished=raw["status_type_completed"].eq(False))
         .groupby("game_id", as_index=False)
         .agg(season_type=("seasonType", "first"), week=("week", "first"),
              home_team=("homeTeamAbbrev", "first"), away_team=("awayTeamAbbrev", "first"),
              kickoff=("kickoff", "min"), unfinished=("unfinished", "all")))
    g["home_conf"] = g["away_conf"] = ""
    g["home_rank"] = g["away_rank"] = np.nan
    if not sched.empty and "game_id" in sched.columns:
        s = sched.set_index("game_id")
        if "start_date" in s.columns:
            k = _utc(g["game_id"].map(s["start_date"]))
            g["kickoff"] = k.where(k.notna(), g["kickoff"])
        for col, src in (("home_conf", "home_conference"),
                         ("away_conf", "away_conference"), ("home_rank", "home_rank"),
                         ("away_rank", "away_rank")):
            if src in s.columns:
                v = g["game_id"].map(s[src])
                g[col] = v.where(v.notna(), g[col])
    g["source"] = np.where(g.pop("unfinished"), "live", "published")
    g["game_id"] = g["game_id"].astype(str)
    if today and not sched.empty and "start_date" in sched.columns:
        g = pd.concat([g, _live_games(sched, set(g["game_id"]), team_ids(raw, sched), today)],
                      ignore_index=True)
    return _labelled(g)


def _labelled(g: pd.DataFrame) -> pd.DataFrame:
    """`g` with game_date, week_label and label (AP ranks; 🔴 for a live
    game), in week and kickoff order."""
    g["game_date"] = _local_date(g["kickoff"])
    g["week_label"] = [week_label(t, w) for t, w in zip(g["season_type"], g["week"])]
    g["week_order"] = np.where(g["season_type"] == 3, 100, g["week"])

    def team(abbr, rank):
        return f"#{int(rank)} {abbr}" if pd.notna(rank) and rank <= 25 else abbr

    g["label"] = [f"{team(a, ar)} @ {team(h, hr)} ({d})" + (" 🔴 live" if src == "live" else "")
                  for a, ar, h, hr, d, src in zip(g["away_team"], g["away_rank"], g["home_team"],
                                                  g["home_rank"], g["game_date"], g["source"])]
    return g.sort_values(["week_order", "kickoff", "game_id"]).reset_index(drop=True)


def _schedule_games(sched: pd.DataFrame) -> pd.DataFrame:
    """The schedule with string game ids, UTC kickoffs and only games with an
    FBS team (the release covers those)."""
    s = sched.assign(game_id=sched["game_id"].astype(str), kickoff=_utc(sched["start_date"]))
    if "fbs_participant" not in s.columns:
        return s
    return s[s["fbs_participant"].fillna(False).astype(bool)]


def _schedule_rows(s: pd.DataFrame, ids: pd.DataFrame, source: str) -> pd.DataFrame:
    """Schedule rows `s` (`_schedule_games`) as list_games rows, teams by
    abbreviation (`team_ids`; the schedule leaves them blank for games not
    played yet)."""
    abbr = dict(zip(ids["id"], ids["abbr"]))

    def name(side):
        known = s[f"{side}_id"].map(lambda i: abbr.get(int(i)) if pd.notna(i) else None)
        return s[f"{side}_abbreviation"].fillna(known).fillna(s[f"{side}_team"])

    return pd.DataFrame({
        "game_id": s["game_id"],
        "season_type": np.where(s["season_type"].astype(str).str.startswith("post"), 3, 2),
        "week": s["week"], "home_team": name("home"), "away_team": name("away"),
        "kickoff": s["kickoff"],
        "home_conf": s.get("home_conference", ""), "away_conf": s.get("away_conference", ""),
        "home_rank": s.get("home_rank", np.nan), "away_rank": s.get("away_rank", np.nan),
        "source": source,
    })


def _live_games(sched: pd.DataFrame, published: set[str], ids: pd.DataFrame, today: str) -> pd.DataFrame:
    """Schedule rows for games that kick off by `today`, have an FBS team and
    aren't published yet."""
    s = _schedule_games(sched)
    s = s[~s["game_id"].isin(published) & (_local_date(s["kickoff"]).fillna("9999") <= today)]
    return _schedule_rows(s, ids, "live")


def upcoming_games(raw: pd.DataFrame, sched: pd.DataFrame, today: str) -> pd.DataFrame:
    """Games with an FBS team that kick off `today` (US Eastern, YYYY-MM-DD)
    or later and aren't finished (in the schedule or the release), for the
    Matchup page: list_games' columns plus neutral, in week and kickoff
    order. AP ranks are the schedule's latest."""
    if sched.empty or "start_date" not in sched.columns:
        return pd.DataFrame(columns=["game_id", "week_label", "home_team", "away_team", "label"])
    s = _schedule_games(sched)
    finished = set(raw.loc[raw["status_type_completed"].eq(True), "game_id"].astype(str))
    completed = s["completed"].eq(True) if "completed" in s.columns else False
    s = s[~completed & ~s["game_id"].isin(finished) & (_local_date(s["kickoff"]).fillna("") >= today)]
    g = _schedule_rows(s, team_ids(raw, sched), "upcoming")
    g["neutral"] = s["neutral_site"].eq(True) if "neutral_site" in s.columns else False
    return _labelled(g)


def team_meta(raw: pd.DataFrame, info: pd.DataFrame,
              sched: pd.DataFrame | None = None) -> tuple[dict, dict, dict]:
    """(colors, logos, nicknames) keyed by the abbreviation the pbp uses."""
    ids = team_ids(raw, sched if sched is not None else pd.DataFrame(), info)
    by_id = info.set_index("team_id") if not info.empty and "team_id" in info.columns else pd.DataFrame()
    colors, logos, nicks = {}, {}, {}
    for abbr, tid in zip(ids["abbr"], ids["id"]):
        r = by_id.loc[tid] if tid in by_id.index else None
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        color = r.get("color") if r is not None else None
        if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            colors[abbr] = color
        logo = r.get("logo") if r is not None else None
        logos[abbr] = logo if isinstance(logo, str) and logo.startswith("http") else ESPN_LOGO.format(int(tid))
        nick = r.get("mascot") if r is not None else None
        if isinstance(nick, str) and nick:
            nicks[abbr] = nick
    return colors, logos, nicks


def team_names(raw: pd.DataFrame, info: pd.DataFrame,
               sched: pd.DataFrame | None = None) -> dict[str, str]:
    """School names ("Texas Tech") keyed by the abbreviation the pbp uses:
    mascots alone repeat (dozens of Tigers)."""
    ids = team_ids(raw, sched if sched is not None else pd.DataFrame(), info)
    if info.empty or not {"team_id", "school"} <= set(info.columns):
        return {}
    school = info.drop_duplicates("team_id").set_index("team_id")["school"]
    return {abbr: school[tid] for abbr, tid in zip(ids["abbr"], ids["id"])
            if tid in school.index and isinstance(school[tid], str) and school[tid]}


# ---------- live games ----------
# What sportsdataverse's own fetch (CFBPlayProcess.espn_cfb_pbp) puts in place
# of a key ESPN's summary leaves out, e.g. "drives" before kickoff.
_SUMMARY_DICTS = ("boxscore", "format", "gameInfo", "drives", "predictor", "header", "standings")
_SUMMARY_LISTS = ("leaders", "broadcasts", "pickcenter", "againstTheSpread", "odds",
                  "winprobability", "scoringPlays", "videos", "injuries", "gameNotes")


def fetch_summary(event_id, timeout: float = 15) -> dict:
    """ESPN's public college summary for one game: header, drives and plays."""
    from live_feed import espn_get
    return espn_get(SUMMARY_URL, {"event": str(event_id)}, timeout)


def game_state(summary: dict) -> str:
    """ESPN's "pre" / "in" / "post"."""
    comp = ((summary.get("header") or {}).get("competitions") or [{}])[0]
    return ((comp.get("status") or {}).get("type") or {}).get("state") or "pre"


def ended_period(summary: dict) -> int | None:
    """The newest period in the feed once ESPN has posted its end row ("End
    Period", "End of Half"), None while it's still being played.
    sportsdataverse drops those rows, so to_pbp() is told. A late row of the
    period can be listed after its end row, so any place in it counts."""
    drives = summary.get("drives") or {}
    plays = [p for d in [*(drives.get("previous") or []), drives.get("current") or {}]
             for p in d.get("plays") or []]
    rows = [((p.get("period") or {}).get("number") or 0, (p.get("type") or {}).get("text") or "")
            for p in plays]
    newest = max((q for q, _ in rows), default=0)
    return newest if any(q == newest and t.startswith("End ") for q, t in rows) else None


# ESPN's feed now and then stamps every play of a drive with the clock at the
# drive's start (Michigan at Ohio State, live in 2026: 30 plays on 4 clocks;
# Buffalo at Akron, still so once final and in the release: 116 of 147 plays
# on the clock before them; about 5% of the release's plays, in a fifth of
# its games): it reads a play's clock from the text, and a stat-crew text
# without its leading "(08:47)" carries the last one, so only the plays
# whose text gives a clock (", clock 11:32" on scores and timeouts), the
# period ends and the scoreboard stay right. Two snaps never start at the
# same time, so a regulation period's run of plays on one clock is stale
# once STALE_CLOCK_SNAPS snaps follow its first scrimmage snap (the score,
# try, kickoff or timeout before that snap took no time off). Those snaps and
# the plays among them get clocks estimated between that snap and the next
# play with a different clock (or, for a live game's drive still going, the
# scoreboard's clock now), in proportion to the real time (`wallclock`,
# never earlier than a play before it) between them. tools/
# validate_cfb_clock.py: on clean 2025-26 games made stale, the median miss
# goes from 80-110 s to 20-35 s; 2 snaps is as accurate as 1 with half the
# changes to plays whose own text clock agreed with the feed, and 3 misses more.
STALE_CLOCK_SNAPS = 2
_SNAP_TYPE = re.compile(r"Rush|Pass|Sack|Interception|Fumble", re.I)
_NOT_SNAP = re.compile(r"Two Point|Extra Point", re.I)
_SCORE_TYPE = re.compile(r"Touchdown|Safety", re.I)
# A run is left as it is when its clock would have to fall faster than real
# time (more than this much slack): the wallclocks are off.
_CLOCK_SLACK_SECS = 60


def _clock_secs(v) -> float:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(v or ""))
    return float(int(m.group(1)) * 60 + int(m.group(2))) if m else np.nan


def _clock_text(secs: float) -> str:
    return f"{int(secs) // 60}:{int(secs) % 60:02d}"


def _snap_kinds(types) -> tuple[np.ndarray, np.ndarray]:
    """(snap, scrimmage snap that isn't a score) per ESPN play type."""
    t = pd.Series(types, dtype=object).fillna("").astype(str)
    snap = t.str.contains(_SNAP_TYPE) & ~t.str.contains(_NOT_SNAP)
    return snap.to_numpy(), (snap & ~t.str.contains(_SCORE_TYPE)).to_numpy()


def stale_clocks(game, period, clock, wall, types, tail: tuple | None = None) -> np.ndarray:
    """Seconds left in the period, estimated, for the plays of a stale run
    after its first scrimmage snap (see `STALE_CLOCK_SNAPS`); NaN for every
    other play.

    Plays in feed order: `game` ids, `period`, `clock` (seconds left in the
    period, NaN where missing), `wall` (`wallclock` as epoch seconds, NaN
    where missing), `types` (ESPN's play type). `tail` (period, clock, wall)
    ends the last play's run where no play follows: the scoreboard's clock,
    while the game is on."""
    game, period = np.asarray(game), np.asarray(period, float)
    clock = np.asarray(clock, float)
    snap, anchor_ok = _snap_kinds(types)
    n = len(clock)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    # Real time never runs backwards: a timeout logged before the play ahead of it, a 00:00:00 stamp.
    wall = pd.Series(np.asarray(wall, float)).groupby(game).cummax().to_numpy()
    same = np.r_[False, (game[1:] == game[:-1]) & (period[1:] == period[:-1]) & (clock[1:] == clock[:-1])]
    starts = np.flatnonzero(~same)
    ends = np.r_[starts[1:], n] - 1
    anchor = np.minimum.reduceat(np.where(anchor_ok, np.arange(n), n), starts)
    has = anchor < n
    a = np.minimum(anchor, n - 1)
    cs = np.cumsum(snap)
    after = cs[ends] - cs[a]
    stale = (has & (after >= STALE_CLOCK_SNAPS) & (period[starts] <= 4)
             & ~np.isnan(clock[starts]) & ~np.isnan(wall[a]))
    nx = np.minimum(ends + 1, n - 1)
    follows = (ends + 1 < n) & (game[nx] == game[starts]) & (period[nx] == period[starts])
    end_clock = np.where(follows, clock[nx], np.nan)
    end_wall = np.where(follows, wall[nx], np.nan)
    if tail is not None and ends[-1] == n - 1 and tail[0] == period[starts[-1]]:
        end_clock[-1], end_wall[-1] = tail[1], max(tail[2], wall[n - 1]) if not np.isnan(wall[n - 1]) else tail[2]
    with np.errstate(invalid="ignore"):
        span = end_wall - wall[a]
        drop = clock[starts] - end_clock
        ok = stale & (span > 0) & (drop > 0) & (drop <= span + _CLOCK_SLACK_SECS)
    for k in np.flatnonzero(ok):
        s, e, t0 = a[k], ends[k], clock[starts[k]]
        frac = np.clip((wall[s + 1:e + 1] - wall[s]) / span[k], 0.0, 1.0)
        est = np.round(t0 - frac * drop[k])
        # A play with no wallclock keeps the one before it; never back up.
        out[s + 1:e + 1] = np.minimum.accumulate(np.where(np.isnan(est), t0, est))
    return out


def _epoch(values) -> np.ndarray:
    t = pd.to_datetime(pd.Series(values), utc=True, errors="coerce")
    return (t - pd.Timestamp(0, tz="UTC")).dt.total_seconds().to_numpy(float)


def repair_stale_clock(summary: dict, now: pd.Timestamp | None = None) -> tuple[dict, int]:
    """`summary` (ESPN's) with an estimated clock on every play of a stale
    run (`stale_clocks`), and how many plays got one. A feed without one
    comes back as it was; `now` (UTC) is when the scoreboard's clock was read."""
    drives = summary.get("drives") or {}
    groups = list(drives.get("previous") or []) + ([drives["current"]] if drives.get("current") else [])
    plays, seen = [], set()
    for d in groups:
        for p in d.get("plays") or []:
            if str(p.get("id")) not in seen:
                seen.add(str(p.get("id")))
                plays.append(p)
    if not plays:
        return summary, 0
    status = ((summary.get("header") or {}).get("competitions") or [{}])[0].get("status") or {}
    tail = None
    if (status.get("type") or {}).get("state") == "in":
        now = now if now is not None else pd.Timestamp.now(tz="UTC")
        tail = (float(status.get("period") or 0), _clock_secs(status.get("displayClock")),
                (now - pd.Timestamp(0, tz="UTC")).total_seconds())
    est = stale_clocks(np.zeros(len(plays)), [(p.get("period") or {}).get("number") or np.nan for p in plays],
                       [_clock_secs((p.get("clock") or {}).get("displayValue")) for p in plays],
                       _epoch([p.get("wallclock") for p in plays]),
                       [(p.get("type") or {}).get("text") for p in plays], tail)
    fixed = {str(p.get("id")): e for p, e in zip(plays, est) if not np.isnan(e)}
    if not fixed:
        return summary, 0
    out = copy.deepcopy(summary)
    drives = out.get("drives") or {}
    for d in list(drives.get("previous") or []) + ([drives["current"]] if drives.get("current") else []):
        for p in d.get("plays") or []:
            secs = fixed.get(str(p.get("id")))
            if secs is not None:
                p.setdefault("clock", {})["displayValue"] = _clock_text(secs)
                if "value" in p["clock"]:
                    p["clock"]["value"] = float(secs)
    return out, len(fixed)


def _dropped_td_points(score, is_td) -> np.ndarray:
    """One team's score after each play with a touchdown's 6 points put back
    where the feed lost them: the touchdown's row has them (0 → 7) but the rows
    after it only the try's (1), until the feed catches up. A touchdown a
    review took back goes to 0 again, so it isn't touched."""
    fixed = np.array(score, dtype=float)
    short = False
    for i in range(1, len(fixed)):
        before = fixed[i - 1]
        if short and fixed[i] < before:
            fixed[i] += 6
        else:
            short = bool(is_td[i - 1] and i > 1 and before - fixed[i - 2] in (7, 8) and fixed[i] == before - 6)
            if short:
                fixed[i] += 6
    return fixed


def repair_scores(summary: dict) -> tuple[dict, int]:
    """`summary` (ESPN's) with `_dropped_td_points` put back, and how many
    plays were changed. A live feed does it after a touchdown in the older
    text ('CJ Carr pass to J. Greathouse for 7 yds, for a TD (S. Porath
    KICK)'); no published game since 2024 has it."""
    def plays_of(s: dict) -> list[dict]:
        drives = s.get("drives") or {}
        groups = list(drives.get("previous") or []) + ([drives["current"]] if drives.get("current") else [])
        return [p for d in groups for p in d.get("plays") or []]

    plays = list({str(p.get("id")): p for p in plays_of(summary)}.values())
    is_td = ["Touchdown" in str((p.get("type") or {}).get("text")) for p in plays]
    fixes: dict[str, dict] = {}
    for side in ("homeScore", "awayScore"):
        raw = pd.to_numeric(pd.Series([p.get(side) for p in plays], dtype=object), errors="coerce").to_numpy(float)
        for p, was, now in zip(plays, raw, _dropped_td_points(raw, is_td)):
            if now != was and not np.isnan(now):
                fixes.setdefault(str(p.get("id")), {})[side] = int(now)
    if not fixes:
        return summary, 0
    out = copy.deepcopy(summary)
    for p in plays_of(out):
        p.update(fixes.get(str(p.get("id")), {}))
    return out, len(fixes)


def repair_raw_clock(raw: pd.DataFrame) -> pd.DataFrame:
    """Release rows (sorted by game and play number) with `stale_clocks`'
    estimates in `clock.displayValue` and `start.adj_TimeSecsRem`: what a
    finished game's feed kept stale. The release's win probabilities were
    computed on the stale clock and stay as published."""
    if raw.empty or "wallclock" not in raw.columns:
        return raw
    clock = raw["clock.displayValue"].map(_clock_secs).to_numpy(float)
    est = stale_clocks(raw["game_id"].to_numpy(), raw["period"].to_numpy(float), clock,
                       _epoch(raw["wallclock"].to_numpy()), raw["type.text"].to_numpy())
    hit = ~np.isnan(est)
    if not hit.any():
        return raw
    raw = raw.copy()
    idx = raw.index[hit]
    raw.loc[idx, "clock.displayValue"] = [_clock_text(e) for e in est[hit]]
    adj = pd.to_numeric(raw["start.adj_TimeSecsRem"], errors="coerce").astype(float)
    adj.loc[idx] -= clock[hit] - est[hit]
    raw["start.adj_TimeSecsRem"] = adj
    return raw


def live_raw(summary: dict, game_id, odds: dict | None = None) -> pd.DataFrame:
    """ESPN's summary for one game → rows with the release's `RAW_COLS`.

    Runs sportsdataverse-py's processing, the same that builds the release:
    EP/EPA and win probability from its college models. Skips its player-id
    lookups (names come from the play text; see _text_offense_names) and its
    4th-down and two-point models, so nothing but the spread needs the
    network: when the summary has no pickcenter, it asks ESPN's odds
    endpoint. `odds` (gameSpread, overUnder, homeFavorite,
    gameSpreadAvailable) skips that too. A feed whose clock is stale gets
    estimated clocks first (`repair_stale_clock`), one that lost a touchdown's
    points gets them back (`repair_scores`)."""
    from sportsdataverse.cfb import CFBPlayProcess  # heavy (polars, models): live games only

    # Before its win probability reads the clock and the score.
    summary, _ = repair_stale_clock(summary)
    summary, _ = repair_scores(summary)
    payload = {"timeouts": {}}
    payload.update({k: summary.get(k) or {} for k in _SUMMARY_DICTS})
    payload.update({k: summary.get(k) or [] for k in _SUMMARY_LISTS})
    proc = CFBPlayProcess(gameId=int(game_id), join_participants=False, odds_override=odds)
    proc.json = payload
    out = proc.run_processing_pipeline(fourth_down_probs=False, two_pt_probs=False)
    plays = pd.DataFrame(out.get("plays") or [])
    if plays.empty:
        return pd.DataFrame(columns=RAW_COLS)
    if "EPA" not in plays.columns:
        # sportsdataverse skips a feed it judges corrupt (e.g. a finished game
        # with under 50 plays) and hands back the plays unprocessed.
        raise ValueError("sportsdataverse couldn't process this game's ESPN feed")
    # The release keeps the possession team's id as pos_team_id (and its name
    # in pos_team); the pipeline's own output has the id in pos_team.
    if "pos_team_id" not in plays.columns:
        plays["pos_team_id"] = plays["pos_team"]
    for c in RAW_COLS:
        if c not in plays.columns:
            plays[c] = np.nan
    return _text_offense_names(plays[RAW_COLS].copy())


def fbs_games(sched: pd.DataFrame) -> set[str]:
    """Game ids of FBS-vs-FBS games, for the percentile baselines."""
    if sched.empty or not {"home_division", "away_division"} <= set(sched.columns):
        return set()
    m = (sched["home_division"] == "fbs") & (sched["away_division"] == "fbs")
    return set(sched.loc[m, "game_id"].astype(str))


# ---------- raw rows → nflfastR layout ----------
_TD_TRY = re.compile(r"^(.*?\bTOUCHDOWN\b(?:,? clock \d{1,2}:\d{2})?(?:,? 1ST DOWN)?"
                     r"(?:,? PENALTY [^#]*? declined)?\.?)\s+(\S.*)$", re.S)
_PAREN_TRY = re.compile(r"^(.*\S)\s*\(([^()]*)\)\s*$", re.S)


def _split_try(text: str, fallback: str) -> tuple[str, str]:
    """A touchdown row's text → (touchdown part, try part). ESPN puts the try
    on the touchdown's row, in two styles: '... TOUCHDOWN, clock 05:07 #39
    C.Salas kick attempt good (...)' and '... for a TD (Conor Talty KICK)'. A
    declined penalty can sit between the two ('... TOUCHDOWN, clock 11:29, 1ST
    DOWN, PENALTY MSU Offside declined #88 R.Meyer kick attempt good')."""
    m = _TD_TRY.match(text) or _PAREN_TRY.match(text)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return text, fallback


# Stat-crew play text, which ESPN's college feed has carried for most games
# since late 2025, names the defenders: '(08:47) Shotgun #7 A.Powell rush
# middle for 2 yards gain to the NDSU09 (#51 G.Sell; #9 K.Ford Jr)'. The
# parentheses after the ball carrier's spot hold whoever made the tackle: one
# player alone, two sharing it (';', or ',' on a sack). The older text
# ('Quinton Jackson run for 4 yds to the RICE 38') names no tacklers. Stat-crew
# rows are told apart by their jersey numbers, which the older text never has;
# the leading clock is missing from some of them ('No Huddle-Shotgun #9
# L.Avant rush ...'), more often in a game still being played.
_CREW = re.compile(r"#\d+ [A-Za-z]")
_CREW_RUN_DIR = re.compile(r" rush (left|middle|right)\b")
_CREW_PASS_DIR = re.compile(r" pass (?:complete |incomplete )?(short|deep) (left|middle|right)\b")
# A name: 'G.Sell', 'M.Abou Jaoude', 'H.Dyson III', 'D.Simon, Jr.'. Later
# words start with a capital and a lowercase letter, so 'QB', 'PENALTY' and
# 'TURNOVER' end it.
_WORD = r"(?:[A-Z][a-z][^\s;,()#]*|I{2,3}|IV)(?![^\s;,()#])"
_NAME = rf"[^\s;,()#]+(?: (?!End\b|The\b){_WORD})*(?:, (?:Jr|Sr|I{{2,3}}|IV)\.?(?![^\s;,()#]))?"
_PLAYER = rf"#\d+ ({_NAME})"
# Where the ball carrier's own play ends: a turnover, a return, a flag, a
# review note. A tackle after it is made by the other side.
_PLAY_END = re.compile(r"\s(?:fumbled? by|intercepted|PENALTY|return|recovered by|lateral)\b", re.I)
_REVIEW = re.compile(r"\s(?:The previous play is under|\S+ is challenging the ruling|\(Original Play)")
_TACKLED = re.compile(r"\bto the [^()]*?\((#\d+ [^()]*)\)")
_HURRY = re.compile(rf"QB hurried by (#\d+ {_NAME}(?:(?:,| and|, and) #\d+ {_NAME})*)")


def _crew_name(name: str) -> str:
    """'D.Simon, Jr.' and 'D.Simon Jr.' → 'D.Simon Jr'."""
    return re.sub(r",\s*", " ", name).strip().rstrip(".")


def crew_spelling(name):
    """A full name as stat-crew text writes it: 'Dylan Lee' → 'D.Lee',
    'Kenneth Ford Jr.' → 'K.Ford Jr'. Already short names stay as they are."""
    if not isinstance(name, str):
        return name
    first, _, rest = name.strip().partition(" ")
    return _crew_name(f"{first[:1]}.{rest}") if rest else first


def _crew_defenders(text: str) -> dict[str, list[str]]:
    """The defenders one stat-crew play's text names, in order: tacklers,
    hurriers, pass breakups, the interceptor, fumble forcers."""
    body = _REVIEW.split(text, maxsplit=1)[0]
    m = _TACKLED.search(_PLAY_END.split(body, maxsplit=1)[0])
    tacklers = re.split(r"[;,]\s*(?=#\d)", m.group(1)) if m else []
    return {
        "tacklers": [_crew_name(t.split(" ", 1)[1]) for t in tacklers if " " in t],
        "hurriers": [_crew_name(n) for h in _HURRY.finditer(body) for n in re.findall(_PLAYER, h.group(1))],
        "pbu": [_crew_name(n) for n in re.findall(rf"broken up by {_PLAYER}", body)],
        "int": [_crew_name(n) for n in re.findall(rf"intercepted by {_PLAYER}", body)],
        "ff": [_crew_name(n) for n in re.findall(rf"forced by {_PLAYER}", body)],
    }


# A pass or run a penalty wiped out, in the text before the flag.
_FLAG = re.compile(r"\bPENALTY\b|\bPenalty\b")
_SNAP_PASS = re.compile(r" (?:pass|sacked)\b")
_SNAP_RUN = re.compile(r" (?:rush|run|scrambles?)\b")


def _spellings(name: str) -> list[str]:
    """The ways the feed's texts write a player the feed names `name`, in
    lower case: as is, stat-crew's 'l.marble', 'marble,luke' and 'marble, luke'."""
    first, _, rest = name.partition(" ")
    forms = [name] + ([crew_spelling(name), f"{rest},{first}", f"{rest}, {first}"] if rest else [])
    return [f.lower() for f in forms]


def _named(text: str, names) -> str | None:
    """The one of `names` the text writes first, in any of its spellings
    (any case: 'LOWRY, Broc')."""
    best, text = None, text.lower()
    for n in names:
        for s in _spellings(n):
            i = text.find(s)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, n)
    return best[1] if best else None


def _nullified_names(out: pd.DataFrame, text: pd.Series) -> None:
    """Name the passer and receiver, or the rusher, of a pass or run a penalty
    wiped out ("NO PLAY"), in place, as replay_core.nullified_snaps() reads
    them; the feed names few. They're read from the text before the flag,
    among the players the offense's real plays in the game name, so a snap
    goes to a player as he's spelled on those."""
    rows = out.index[(out["play_type"] == "no_play") & out["down"].notna()
                     & out["passer_player_name"].isna() & out["rusher_player_name"].isna()]
    if rows.empty:
        return
    pre = text[rows].str.split(_FLAG.pattern, n=1, regex=True).str[0]
    rows = rows[pre.str.contains(_SNAP_PASS) | pre.str.contains(_SNAP_RUN)]
    if rows.empty:
        return
    keys = ["game_id", "posteam"]
    real = out[out["play_type"].isin(["pass", "run"])]
    roster = {col: real.dropna(subset=[col]).groupby(keys)[col].unique()
              for col in ("passer_player_name", "rusher_player_name", "receiver_player_name")}

    def known(col, key):
        return roster[col].get(key, [])

    for i in rows:
        key = (out.at[i, "game_id"], out.at[i, "posteam"])
        snap = pre[i]
        if _SNAP_PASS.search(snap):
            act = _SNAP_PASS.search(snap).start()
            passer = _named(snap[:act], known("passer_player_name", key))
            if passer is None:
                continue
            out.at[i, "passer_player_name"] = passer
            to = snap.find(" to ", act)
            if to >= 0:
                out.at[i, "receiver_player_name"] = _named(snap[to:], known("receiver_player_name", key))
        else:
            act = _SNAP_RUN.search(snap).start()
            out.at[i, "rusher_player_name"] = _named(snap[:act], known("rusher_player_name", key))


# A play whose snap, its first player action, is a run: '(03:52) No
# Huddle-Shotgun #13 D.Jones rush left for 3 yards loss ...', or a botched
# snap the crew credits to the team, 'Shotgun Georgia Tech rush middle ...';
# not a two-point try, '#24 C.Hawkins rush attempt failed'.
_SNAP_IS_RUN = re.compile(rf"^[^#]*?(?:#\d+ {_NAME} )?rush\b(?! attempt\b)")
# ESPN's types for a run that ended in a fumble or a safety.
_RUN_END_TYPES = re.compile(r"^(?:Fumble|Safety)")
_PASSER = re.compile(rf"#\d+ ({_NAME}) (?:pass|sacked)\b")
_RUSHER = re.compile(rf"#\d+ ({_NAME}) rush\b|Kneel down by #\d+ ({_NAME})")
_RECEIVER = re.compile(rf"pass (?:complete|incomplete)[^#]*?\bto #\d+ ({_NAME})")
_YD_PASS = re.compile(r"^([^()#,]+?) -?\d+ Yd pass from ")
# The passer in the older text: 'CJ Carr pass to ...', '... Yd pass from Beau Pribula (...)'.
_OLD_PASSER = re.compile(r"^([^()#,]+?) (?:pass|sacked)\b|-?\d+ Yd pass from ([^()#,]+?)\s*(?:\(|,|$)")
# A touchdown that isn't the passer's or the runner's: a return of a turnover or a kick.
_RETURN_TD = re.compile(r"Return|Recovery|Blocked")


def _td_receiver(text: pd.Series, receiver: pd.Series) -> pd.Series:
    """The feed leaves the receiver blank on some touchdown passes in the
    older text ('Nic Anderson 7 Yd pass from Garrett Nussmeier (...)'), so
    the passer got the touchdown and the receiver didn't; the text names him
    first."""
    named = text.str.extract(_YD_PASS, expand=False)
    return receiver.where(receiver.notna() & (receiver != "TEAM"), named)


def _text_offense_names(raw: pd.DataFrame) -> pd.DataFrame:
    """Passer, rusher and receiver names for a live game, from stat-crew
    text. Without the player-id lookups, sportsdataverse's own text parsing
    credits most touchdown passes in that text to "TEAM", and the odd row in
    the older style ("John Rogers 2 Yd pass from Beau Pribula") comes out
    under the full name. Here crew rows take the text's names and every other
    row its crew_spelling(), so each player has one spelling ("B.Pribula").
    The older text's own touchdown passes ("CJ Carr pass to J. Greathouse for
    7 yds, for a TD") come out as "TEAM" too, and a returned interception as a
    touchdown pass: both are put right here. Published games keep the
    release's names, which come from ESPN's player ids."""
    text = raw["text"].fillna("").str.strip()
    crew = text.str.contains(_CREW)
    returned = raw["type.text"].fillna("").str.contains(_RETURN_TD)
    for col in ("pass_td", "rush_td"):
        raw[col] = _b(raw[col]) & ~returned
    passer = raw["passer_player_name"]
    unnamed = _b(raw["pass"]) & ~crew & (passer.isna() | (passer == "TEAM"))
    raw["passer_player_name"] = passer.mask(
        unnamed, text.str.extract(_OLD_PASSER).bfill(axis=1).iloc[:, 0].fillna(passer))
    if not crew.any():
        return raw
    raw["receiver_player_name"] = _td_receiver(text, raw["receiver_player_name"])
    body = text.str.split(_REVIEW.pattern, n=1, regex=True).str[0]

    def found(pattern: re.Pattern) -> pd.Series:
        hits = body.str.extract(pattern)
        return hits.bfill(axis=1).iloc[:, 0].where(crew).map(_crew_name, na_action="ignore")

    # sportsdataverse marks a stat-crew run that ended in a fumble or a
    # safety neither a run nor a pass in a live game ('#13 D.Jones rush left
    # for 3 yards loss ... fumbled by ...', typed Fumble Recovery), though the
    # release, built later, has it as a run: until the game was published,
    # the play had no type, and its carry and EPA counted for no one.
    is_pass = _b(raw["pass"])
    untyped_run = (crew & ~is_pass & ~_b(raw["rush"]) & body.str.match(_SNAP_IS_RUN)
                   & raw["type.text"].fillna("").str.match(_RUN_END_TYPES))
    raw["rush"] = _b(raw["rush"]) | untyped_run
    is_rush = raw["rush"]
    for col, pattern, role in (("passer_player_name", _PASSER, is_pass),
                               ("rusher_player_name", _RUSHER, is_rush),
                               ("receiver_player_name", _RECEIVER, is_pass)):
        named = found(pattern).where(role)
        raw[col] = named.where(named.notna(), raw[col].map(crew_spelling))
    _text_kicks(raw, body, crew)
    return raw


_FG_TRY = re.compile(rf"{_PLAYER} field goal attempt from (\d+) yards?\b")
_PUNTED = re.compile(rf"{_PLAYER} punt (-?\d+) yards?\b")
_PUNT_RETURN = re.compile(r"\breturn (-?\d+) yards?\b")


def _text_kicks(raw: pd.DataFrame, body: pd.Series, crew: pd.Series) -> None:
    """Field goal and punt columns of a live game, from stat-crew text, in
    place. sportsdataverse's own parsing reads only the older text ('35 Yd
    Field Goal', 'punt for 42 yds'), so on stat-crew rows ('#38 K.McLaughlin
    field goal attempt from 42 yards NO GOOD', '#34 P.Stainton punt 51 yards
    to the BUFF29 #6 M.Greer return 4 yards') it leaves the kicker, the
    distance and the punt's yards blank and reads the return as 0 or none.
    The release, built later, has them; this fills them its way: a blocked
    punt 0 yards, a touchback's return 20, a fair catch's 0 (no return in the
    text keeps sportsdataverse's). The older rows'
    kickers and punters take crew_spelling(), as the passers do."""
    fg, punt = _b(raw["fg_attempt"]), _b(raw["punt"])
    for col in ("fg_kicker_player_name", "punter_player_name"):
        raw[col] = raw[col].map(crew_spelling)
    kick = body.str.extract(_FG_TRY).where(crew & fg)
    has = kick[1].notna()
    raw.loc[has, "fg_kicker_player_name"] = kick.loc[has, 0].map(_crew_name)
    raw.loc[has, "yds_fg"] = kick.loc[has, 1].astype(float)
    punted = body.str.extract(_PUNTED).where(crew & punt)
    has = punted[1].notna()
    raw.loc[has, "punter_player_name"] = punted.loc[has, 0].map(_crew_name)
    raw.loc[has, "yds_punted"] = punted.loc[has, 1].astype(float).where(
        ~_b(raw.loc[has, "punt_blocked"]), 0.0)
    ret = body.str.extract(_PUNT_RETURN, expand=False).where(has).astype(float)
    tb = _b(raw["punt_tb"])
    fair = body.str.contains(r"fair catch", case=False)
    raw.loc[has, "yds_punt_return"] = ret.where(ret.notna(), pd.Series(np.where(
        tb, 20.0, np.where(fair, 0.0, _num(raw["yds_punt_return"]))), index=raw.index))[has]


def _crew_columns(out: pd.DataFrame, text: pd.Series, scrimmage: pd.Series) -> None:
    """Fill the defender columns of `out` from stat-crew text, in place, on
    the rows that have it. They replace the feed's own sacker, interceptor,
    pass breakup and forced fumble names there, so each player is spelled one
    way (the text's) in the leader table; in a game whose text switches
    style part-way, the feed's full names on its other rows are shortened to
    match. College credit rules: a shared tackle is an assist for each, and a
    shared sack or tackle for loss is half of one each; the sacker also makes
    the tackle."""
    crew = text.str.contains(_CREW)
    if not crew.any():
        return
    other = ~crew & crew.groupby(out["game_id"]).transform("any")
    for col in ("sack_player_name", "half_sack_1_player_name", "half_sack_2_player_name",
                "interception_player_name", "pass_defense_1_player_name",
                "forced_fumble_player_1_player_name"):
        out.loc[other, col] = out.loc[other, col].map(crew_spelling)
    c = pd.DataFrame(text[crew].map(_crew_defenders).tolist(), index=text.index[crew])
    tk = c["tacklers"]
    on = scrimmage[crew]
    solo = on & (tk.str.len() == 1)
    shared = on & (tk.str.len() >= 2)
    sack = (out["sack"] == 1)[crew]
    loss = (out["yards_gained"] < 0)[crew]
    live = (out["play_type"] != "no_play")[crew]
    cols = {
        "solo_tackle_1_player_name": tk.str[0].where(solo),
        "assist_tackle_1_player_name": tk.str[0].where(shared),
        "assist_tackle_2_player_name": tk.str[1].where(shared),
        "tackle_for_loss_1_player_name": tk.str[0].where(solo & loss),
        "half_tfl_1_player_name": tk.str[0].where(shared & loss),
        "half_tfl_2_player_name": tk.str[1].where(shared & loss),
        "sack_player_name": tk.str[0].where(solo & sack),
        "half_sack_1_player_name": tk.str[0].where(shared & sack),
        "half_sack_2_player_name": tk.str[1].where(shared & sack),
        "interception_player_name": c["int"].str[0].where((out["interception"] == 1)[crew]),
        **{f"qb_hurry_{i + 1}_player_name": c["hurriers"].str[i].where(on & (out["pass_attempt"] == 1)[crew])
           for i in range(3)},
        **{f"pass_defense_{i + 1}_player_name": c["pbu"].str[i].where(live) for i in range(2)},
        **{f"forced_fumble_player_{i + 1}_player_name": c["ff"].str[i].where(live) for i in range(2)},
    }
    for col, v in cols.items():
        if col not in out.columns:
            out[col] = None
        out.loc[crew, col] = v


def _b(s: pd.Series) -> pd.Series:
    return s.fillna(False).astype(bool)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").astype(float)


TIMEOUTS_PER_HALF = 3
TIMEOUTS_PER_OT = 1  # each team gets one per overtime period


def _timeout_segment(qtr: pd.Series) -> pd.Series:
    """What a team's timeouts are counted over: 1 = first half, 2 = second,
    then each overtime period on its own (5, 6, ...)."""
    return pd.Series(np.where(qtr <= 2, 1, np.where(qtr <= 4, 2, qtr)), index=qtr.index)


def _timeouts_left(df: pd.DataFrame, gid: pd.Series, qtr: pd.Series,
                   timeout: pd.Series) -> pd.DataFrame:
    """Each team's timeouts left after each row (before the next snap).

    sportsdataverse counts down on every "Timeout <team>" row, but ESPN's
    college feed logs TV timeouts that way too (and now and then misses a
    real one), so a team can show five or six in a half and the count goes
    below zero (USC @ Indiana 2026: USC's six first-half "timeouts" took it
    to -3). Recounted here: the team is the timeout row's pos_team_id, each
    half starts at 3 (each overtime period at 1) and no team goes below 0.
    Nothing on the rows tells a TV timeout from a team's (skipping the ones
    next to a kickoff matched ESPN's scoreboard less often), so a live game
    takes the scoreboard's count too (cap_live_timeouts)."""
    seg = _timeout_segment(qtr)
    allowance = np.where(seg <= 2, TIMEOUTS_PER_HALF, TIMEOUTS_PER_OT)
    left = {}
    for side in ("home", "away"):
        mine = (timeout & df["pos_team_id"].eq(df[f"{side}TeamId"])).astype(int)
        used = mine.groupby([gid, seg]).cumsum()
        left[side] = np.clip(allowance - used, 0, None).astype(float)
    return pd.DataFrame(left, index=df.index)


def cap_live_timeouts(pbp: pd.DataFrame, period: int | None,
                      left: dict[str, int | None]) -> pd.DataFrame:
    """Reconcile a live game's recount with ESPN's own scoreboard count
    (`left`: home/away timeouts left now, at `period`), which the feed's rows
    can't match: they list TV timeouts as a team's and now and then miss a
    real one. Timeouts left only go down within a half, so no row of the
    half the scoreboard is in shows fewer than it does now, and the feed's
    newest row shows exactly its count. Only when the feed's newest row is
    in that half (or overtime period)."""
    if pbp.empty or not period:
        return pbp
    seg = _timeout_segment(pbp["qtr"].astype(float))
    now = int(_timeout_segment(pd.Series([float(period)])).iloc[0])
    if seg.iloc[-1] != now:
        return pbp
    rows = seg.eq(now)
    allowance = TIMEOUTS_PER_HALF if now <= 2 else TIMEOUTS_PER_OT
    pbp = pbp.copy()
    for side in ("home", "away"):
        n = left.get(side)
        if n is None:
            continue
        n = float(min(max(n, 0), allowance))
        col = f"{side}_timeouts_remaining"
        pbp.loc[rows, col] = pbp.loc[rows, col].clip(lower=n)
        pbp.iloc[-1, pbp.columns.get_loc(col)] = n
    return pbp


def to_pbp(raw: pd.DataFrame, columns: list[str], ended: int | None = None) -> pd.DataFrame:
    """Raw release rows (one or many games) → the app's pbp layout. Every name
    in `columns` is present (NaN if the college feed doesn't have it). `ended`:
    a live game's newest period if it's over (`ended_period()`), so its END
    QUARTER row is there before the next period's first play."""
    if raw.empty:
        return pd.DataFrame(columns=columns)
    df = _relocate_late_rows(repair_raw_clock(raw.sort_values(["game_id", "game_play_number"], kind="stable")))
    df = _relocate_timeouts(df)
    gid = df["game_id"]
    first_row = gid != gid.shift()
    home, away = df["homeTeamAbbrev"], df["awayTeamAbbrev"]
    ttype = df["type.text"].fillna("")
    text = df["text"].fillna("").str.strip()

    # Any row still listed after a later period keeps the period in progress,
    # so boxscore quarters and drive clocks stay in order.
    period = df["period"].astype(float)
    qtr = period.groupby(gid).cummax()

    timeout = ttype.eq("Timeout")
    no_play = timeout | ttype.eq("Penalty") | _b(df["penalty_no_play"])
    two_pt = ttype.str.startswith("Two Point")
    is_pass, is_rush = _b(df["pass"]), _b(df["rush"])
    kneel = _b(df["kneel_down"])
    spike = is_pass & text.str.contains(r"\bspike", case=False)
    play_type = pd.Series(np.select(
        [no_play, _b(df["kickoff_play"]), _b(df["punt"]), _b(df["fg_attempt"]),
         two_pt & ttype.str.contains("Pass"), two_pt, kneel, spike, is_pass, is_rush],
        ["no_play", "kickoff", "punt", "field_goal", "pass", "run",
         "qb_kneel", "qb_spike", "pass", "run"], default=""), index=df.index).replace("", None)

    out = pd.DataFrame(index=df.index)
    out["game_id"] = gid.astype(str)
    out["season"] = df["season"]
    out["week"] = df["week"]
    out["game_date"] = _local_date(_utc(df["wallclock"]).groupby(gid).transform("min"))
    out["home_team"], out["away_team"] = home, away
    pos = np.where(df["pos_team_id"] == df["homeTeamId"], home,
                   np.where(df["pos_team_id"] == df["awayTeamId"], away, None))
    out["posteam"] = pd.Series(pos, index=df.index).where(~timeout, None)
    out["defteam"] = np.where(out["posteam"] == home, away, np.where(out["posteam"] == away, home, None))
    out["qtr"] = qtr
    reg = qtr <= 4
    out["time"] = df["clock.displayValue"].where(reg & (period == qtr))

    # Clock: game seconds remaining in regulation. Overtime has none (untimed),
    # nor does a row listed in a later period than its own.
    gsr = _num(df["start.adj_TimeSecsRem"]).where(reg & (period == qtr))
    el = 3600 - gsr
    spike_clock = ((el - el.groupby(gid).shift(1) > _SPIKE_SECS)
                   & (el - el.groupby(gid).shift(-1) > _SPIKE_SECS))
    out["game_seconds_remaining"] = gsr.mask(spike_clock)

    out["desc"] = text
    out["play_type"] = play_type
    down = _num(df["start.down"])
    # A timeout's row carries the snap before's down and spot: blank, as in nflfastR.
    valid_down = down.between(1, 4) & ~play_type.isin(["kickoff"]) & ~two_pt & ~timeout
    out["down"] = down.where(valid_down)
    out["ydstogo"] = _num(df["start.distance"]).where(valid_down)
    ytg = _num(df["start.yardsToEndzone"])
    # ESPN measures a kickoff from the kicking team; nflfastR from the receiver.
    ytg = ytg.where(play_type != "kickoff", 100 - ytg)
    out["yardline_100"] = ytg.where(ytg.between(1, 99) & ~timeout)
    out["goal_to_go"] = (_b(df["goal_to_go"]) & valid_down).astype(float)

    scrimmage = play_type.isin(["pass", "run"]) & ~two_pt
    pass_att = (play_type == "pass") & ~two_pt
    rush_att = play_type.isin(["run", "qb_kneel"]) & ~two_pt
    # A review that took a touchdown away: the feed keeps the original call's
    # type and flags ('Passing Touchdown', completion, on a pass ruled
    # incomplete), and sportsdataverse scored it as a touchdown. The text
    # before the review note is the ruling.
    lost_td = _overturned_td(text, _b(df["touchdown"]))
    complete = pass_att & _b(df["completion"]) & ~(lost_td & text.str.contains(r" pass incomplete\b"))
    out["yards_gained"] = _num(df["statYardage"]).where(play_type != "no_play", 0.0)
    out["pass_attempt"] = pass_att.astype(float)
    out["rush_attempt"] = rush_att.astype(float)
    out["complete_pass"] = complete.astype(float)
    out["sack"] = (pass_att & _b(df["sack"])).astype(float)
    out["interception"] = (pass_att & _b(df["int"])).astype(float)
    out["qb_kneel"] = (play_type == "qb_kneel").astype(float)
    out["qb_spike"] = (play_type == "qb_spike").astype(float)
    out["qb_hit"] = np.nan
    rec_yds = _num(df["yds_receiving"]).fillna(_num(df["statYardage"]))
    out["passing_yards"] = rec_yds.where(complete)
    out["receiving_yards"] = rec_yds.where(complete)
    out["rushing_yards"] = _num(df["yds_rushed"]).fillna(_num(df["statYardage"])).where(rush_att)
    real_pass = pass_att & ~out["sack"].astype(bool)
    out["air_yards"] = _num(df["air_yards"]).where(real_pass)
    out["yards_after_catch"] = _num(df["yards_after_catch"]).where(complete)
    # Direction (the offense's left/right), from stat-crew text only: 'rush
    # middle', 'pass incomplete short left'. It names no gap, and the older
    # text has no direction at all.
    designed_run = (play_type == "run") & ~two_pt
    out["run_location"] = text.str.extract(_CREW_RUN_DIR, expand=False).where(designed_run)
    out["run_gap"] = None
    zone = text.str.extract(_CREW_PASS_DIR)
    out["pass_length"] = zone[0].where(real_pass)
    out["pass_location"] = zone[1].where(real_pass)
    # The formation, from stat-crew text only ('No Huddle-Shotgun #9 L.Avant
    # rush ...'): the older text never marks it, so it's NaN there, not "under
    # center".
    crew = text.str.contains(_CREW)
    out["shotgun"] = text.str.contains("Shotgun", regex=False).astype(float).where(crew)
    out["no_huddle"] = text.str.contains("No Huddle", regex=False).astype(float).where(crew)

    live = ~no_play & ~lost_td
    out["touchdown"] = (_b(df["touchdown"]) & live).astype(float)
    out["pass_touchdown"] = (_b(df["pass_td"]) & live).astype(float)
    out["rush_touchdown"] = (_b(df["rush_td"]) & live).astype(float)
    out["safety"] = _b(df["safety"]).astype(float)
    out["fumble_lost"] = (_b(df["fumble_lost"]) & live).astype(float)
    # Any fumble, lost or not (nflfastR's `fumble`, for turnover luck): the
    # feed flags only lost ones, the text names every one.
    out["fumble"] = ((text.str.contains("fumble", case=False, regex=False)
                      | _b(df["fumble_lost"])) & live).astype(float)
    out["field_goal_result"] = df["field_goal_result"].where(play_type == "field_goal")
    out["extra_point_result"] = None
    out["two_point_conv_result"] = None

    first_down = (_b(df["first_down_created"]) | _b(df["firstD_by_penalty"])).astype(float)
    out["first_down"] = first_down
    converted = (first_down == 1) | (out["touchdown"] == 1)
    for d, name in ((3, "third"), (4, "fourth")):
        on_down = scrimmage & (out["down"] == d)
        out[f"{name}_down_converted"] = (on_down & converted).astype(float)
        out[f"{name}_down_failed"] = (on_down & ~converted).astype(float)

    penalty = _b(df["penalty_flag"]) & ~_b(df["penalty_declined"]) & ~_b(df["penalty_offset"])
    pen_team = np.where(df["penalized_team"] == df["homeTeamId"], home,
                        np.where(df["penalized_team"] == df["awayTeamId"], away, None))
    out["penalty"] = penalty.astype(float)
    out["penalty_team"] = pd.Series(pen_team, index=df.index).where(penalty, None)
    out["penalty_yards"] = _num(df["yds_penalty"]).abs().where(penalty)

    # The feed names a team play's player "TEAM" (a spike, a pass with no
    # passer in the text); nflfastR leaves those blank, so no "TEAM" row
    # shows up in the player leaders.
    for c in ("passer_player_name", "rusher_player_name", "receiver_player_name"):
        out[c] = df[c].where(df[c] != "TEAM")
    out["receiver_player_name"] = _td_receiver(text, out["receiver_player_name"])
    two_sackers = df["sack_player_name2"].notna()
    sacked = out["sack"] == 1
    out["sack_player_name"] = df["sack_player_name"].where(sacked & ~two_sackers)
    out["half_sack_1_player_name"] = df["sack_player_name"].where(sacked & two_sackers)
    out["half_sack_2_player_name"] = df["sack_player_name2"].where(sacked & two_sackers)
    out["interception_player_name"] = df["interception_player_name"].where(out["interception"] == 1)
    out["pass_defense_1_player_name"] = df["pass_breakup_player_name"].where(live)
    out["forced_fumble_player_1_player_name"] = df["fumble_forced_player_name"].where(live)
    _crew_columns(out, text, scrimmage)
    _nullified_names(out, text)

    # Kicking and punting, as nflfastR's kicker/punter/kick_distance columns.
    fg, punt = play_type == "field_goal", play_type == "punt"
    out["kicker_player_name"] = df["fg_kicker_player_name"].where(fg & (df["fg_kicker_player_name"] != "TEAM"))
    out["punter_player_name"] = df["punter_player_name"].where(punt & (df["punter_player_name"] != "TEAM"))
    out["punt_blocked"] = (_b(df["punt_blocked"]) & punt).astype(float)
    out["kick_distance"] = np.where(fg, _num(df["yds_fg"]),
                                    np.where(punt, _num(df["yds_punted"]).mask(out["punt_blocked"] == 1, 0.0),
                                             np.nan))
    out["touchback"] = (_b(df["punt_tb"]) & punt).astype(float)
    out["return_yards"] = _num(df["yds_punt_return"]).fillna(0.0).where(punt)

    # Timeouts left before the play, and on a timeout's own row after it, as
    # nflfastR has them: recounted (_timeouts_left), not the feed's.
    left = _timeouts_left(df, gid, qtr, timeout)
    out["home_timeouts_remaining"], out["away_timeouts_remaining"] = left["home"], left["away"]

    out["total_home_score"], out["total_away_score"] = _clean_scores(df)
    out["home_wp"] = _num(df["home_wp_before"])
    out["away_wp"] = _num(df["away_wp_before"])
    out["epa"] = _num(df["EPA"]).mask(lost_td, _review_epa(df))

    # Standalone two-point tries (the alternating tries from the third OT on).
    pre_h = out["total_home_score"].groupby(gid).shift(1).where(~first_row, 0.0)
    pre_a = out["total_away_score"].groupby(gid).shift(1).where(~first_row, 0.0)
    gained = (out["total_home_score"] - pre_h) + (out["total_away_score"] - pre_a)
    out.loc[two_pt, "two_point_conv_result"] = np.where(gained[two_pt] >= 2, "success", "failure")
    out["sp"] = (gained.fillna(0) != 0).astype(float)

    out["_ord"] = np.arange(len(out), dtype=float)
    out["_try"] = False
    out["_end"] = False
    # END rows first: they copy the score after the period's last play, which
    # _try_rows() then rewrites to the touchdown's 6 points on touchdown rows.
    ends = _end_rows(out, df, ended)
    tries = _try_rows(out, df, pre_h, pre_a)
    full = pd.concat([r for r in (out, tries, ends) if not r.empty], ignore_index=True)
    full = full.sort_values(["game_id", "_ord"], kind="stable").reset_index(drop=True)
    full["drive"] = _drives(full)
    full["play_id"] = full.groupby("game_id").cumcount().astype(float) + 1
    # The pregame spread, home favored positive (the win probability model's).
    spread = _num(df["homeTeamSpread"]).groupby(gid.astype(str)).first()
    full["spread_line"] = full["game_id"].map(spread)
    full = full.drop(columns=["_ord", "_try", "_end"])
    for c in columns:
        if c not in full.columns:
            full[c] = np.nan
    return full


def _overturned_td(text: pd.Series, touchdown: pd.Series) -> pd.Series:
    """Rows the feed flags as touchdowns whose ruling after review isn't one."""
    ruling = text.str.split(_REVIEW.pattern, n=1, regex=True).str[0]
    return touchdown & (ruling != text) & ~ruling.str.contains("TOUCHDOWN")


def _review_epa(df: pd.DataFrame) -> pd.Series:
    """EPA from the next snap's EP, as sportsdataverse computes it on plays
    it reads right: the next snap's EP_start (negated if the other team has
    the ball), or 0 when the half or the game ends first. NaN while a live
    game has no next snap yet."""
    ep = _num(df["EP_start"])
    snap = ep.notna() & df["type.text"].ne("Timeout")
    s = pd.DataFrame({"ep": ep, "pos": df["pos_team_id"], "gid": df["game_id"],
                      "half": np.where(df["period"] <= 2, 1, np.where(df["period"] <= 4, 2, df["period"]))})[snap]
    nxt = s.groupby("gid")[["ep", "pos", "half"]].shift(-1)
    ep_end = np.where(nxt["half"] != s["half"], 0.0,
                      np.where(nxt["pos"] == s["pos"], nxt["ep"], -nxt["ep"]))
    over = _b(df["status_type_completed"])[snap]
    ep_end = pd.Series(ep_end, index=s.index).where(nxt["half"].notna(), np.where(over, 0.0, np.nan))
    return (ep_end - s["ep"]).reindex(df.index)


def _clean_scores(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The score after each play, with the feed's glitches taken out.

    Scores never go down, but ESPN's college feed has rows that say otherwise:
    a stale score on a late-listed play, a negative score, and, worst for a
    spoiler-free app, a row in the 2nd quarter carrying the game's final
    score. Per game, the longest chain of rows whose scores never go down is
    kept (runs of equal scores weighted by length); every other row is a
    glitch and gets the last good score before it."""
    h = _num(df["homeScore"]).to_numpy()
    a = _num(df["awayScore"]).to_numpy()
    out_h, out_a = np.zeros(len(df)), np.zeros(len(df))
    for idx in df.groupby("game_id", sort=False).indices.values():
        hv, av = h[idx], a[idx]
        change = np.r_[True, (hv[1:] != hv[:-1]) | (av[1:] != av[:-1])]
        starts = np.flatnonzero(change)
        width = np.diff(np.r_[starts, len(idx)])
        rh, ra = hv[starts], av[starts]
        ok = ~np.isnan(rh) & ~np.isnan(ra) & (rh >= 0) & (ra >= 0)
        best = np.full(len(starts), -1.0)
        prev = np.full(len(starts), -1)
        for j in np.flatnonzero(ok):
            fits = np.flatnonzero((best[:j] >= 0) & (rh[:j] <= rh[j]) & (ra[:j] <= ra[j]))
            # Ties go to the later run: the feed corrects itself as it goes.
            k = fits[len(fits) - 1 - np.argmax(best[fits][::-1])] if len(fits) else -1
            best[j] = width[j] + (best[k] if k >= 0 else 0)
            prev[j] = k
        keep = np.zeros(len(starts), bool)
        j = len(best) - 1 - int(np.argmax(best[::-1])) if (best >= 0).any() else -1
        while j >= 0:
            keep[j] = True
            j = prev[j]
        good_h, good_a = np.where(keep, rh, np.nan), np.where(keep, ra, np.nan)
        run_h = pd.Series(np.repeat(good_h, width)).ffill().fillna(0).to_numpy()
        run_a = pd.Series(np.repeat(good_a, width)).ffill().fillna(0).to_numpy()
        out_h[idx], out_a[idx] = run_h, run_a
    return pd.Series(out_h, index=df.index), pd.Series(out_a, index=df.index)


def _relocate_late_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Move rows the feed lists after a later period back into their own.

    ESPN sometimes appends plays it fixed up late, e.g. a run of 3rd-quarter
    plays after the final kneel-down. Left there, they'd show up after the
    game ended, carrying a stale score. Each goes back into its period, after
    the last play there whose clock shows at least as much time left."""
    df = df.reset_index(drop=True)
    gid, per = df["game_id"].to_numpy(), df["period"].to_numpy(float)
    late = per < df.groupby("game_id")["period"].cummax().to_numpy(float)
    if not late.any():
        return df
    secs = pd.to_numeric(df["start.adj_TimeSecsRem"], errors="coerce").to_numpy(float)
    order = np.arange(len(df), dtype=float)
    for i in np.flatnonzero(late):
        home = np.flatnonzero((gid == gid[i]) & (per == per[i]) & ~late)
        if len(home) == 0:
            continue
        before = home[secs[home] >= secs[i]] if not np.isnan(secs[i]) else home
        anchor = order[before[-1]] if len(before) else order[home[0]] - 1
        # Between the anchor and the next row; ties keep their feed order.
        order[i] = anchor + 0.5 + i * 1e-7
    return df.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)


def _relocate_timeouts(df: pd.DataFrame) -> pd.DataFrame:
    """Move a timeout listed after the snap it came before back ahead of it.

    sportsdataverse sorts a game by ESPN's play ids, and a stat-crew feed gives
    a timeout its id after the next snap's: 84% of 2026's timeouts, one or two
    plays late. Left there, a field goal after a timeout was followed by a row
    with the score before it, and its points came off the scoreboard until the
    next play. A timeout moves up past the plays of its period that were run
    later (`wallclock`) with no more time on the clock. It takes the win
    probability before the snap it now precedes (its own was computed after
    it) and no score: a published game's carries that snap's points already, so
    _clean_scores() gives it the last one before it."""
    timeout = df["type.text"].eq("Timeout").to_numpy()
    if not timeout.any():
        return df
    gid, per = df["game_id"].to_numpy(), df["period"].to_numpy(float)
    wall = _epoch(df["wallclock"].to_numpy())
    secs = pd.to_numeric(df["start.adj_TimeSecsRem"], errors="coerce").to_numpy(float)
    order = np.arange(len(df), dtype=float)
    moved = {}
    for i in np.flatnonzero(timeout):
        j = i
        while (j > 0 and gid[j - 1] == gid[i] and per[j - 1] == per[i]
               and wall[j - 1] > wall[i] and secs[j - 1] <= secs[i]):
            j -= 1
        if j < i:
            order[i] = j - 0.5 + i * 1e-7  # before row j; ties keep their feed order
            moved[i] = j
    if not moved:
        return df
    df = df.copy()
    at, to = list(moved), list(moved.values())
    for side in ("home", "away"):
        before = df[f"{side}_wp_before"].to_numpy()[to]
        for c in (f"{side}_wp_before", f"{side}_wp_after"):
            df.loc[df.index[at], c] = before
        df[f"{side}Score"] = _num(df[f"{side}Score"])
        df.loc[df.index[at], f"{side}Score"] = np.nan
    return df.iloc[np.argsort(order, kind="stable")].reset_index(drop=True)


def _try_rows(out: pd.DataFrame, df: pd.DataFrame, pre_h: pd.Series, pre_a: pd.Series) -> pd.DataFrame:
    """Split each touchdown row in two, as nflfastR has them: the touchdown
    (worth 6) and the try. Edits the touchdown rows of `out` in place and
    returns the new try rows."""
    post_h, post_a = out["total_home_score"], out["total_away_score"]
    dh, da = post_h - pre_h, post_a - pre_a
    home_scored, away_scored = dh >= 6, da >= 6
    pat = df["pointAfterAttempt.text"]
    pts = np.where(home_scored, dh, da) - 6
    split = ((out["touchdown"] == 1) & (home_scored ^ away_scored)
             & pd.Series(pts, index=out.index).isin([0, 1, 2]) & (pat.notna() | (pts > 0)))
    if not split.any():
        return pd.DataFrame()
    idx = out.index[split]
    pts = pd.Series(pts, index=out.index)[idx]
    pat = pat[idx].fillna("Not Available")
    is_two = pat.str.startswith("Two Point") | ((pat == "Not Available") & (pts == 2))

    tries = out.loc[idx].copy()
    td_desc, try_desc = zip(*[_split_try(t, p) for t, p in zip(out.loc[idx, "desc"], pat)])
    out.loc[idx, "desc"] = list(td_desc)
    out.loc[idx, "total_home_score"] = np.where(home_scored[idx], pre_h[idx] + 6, post_h[idx])
    out.loc[idx, "total_away_score"] = np.where(away_scored[idx], pre_a[idx] + 6, post_a[idx])

    scorer = np.where(home_scored[idx], out.loc[idx, "home_team"], out.loc[idx, "away_team"])
    other = np.where(home_scored[idx], out.loc[idx, "away_team"], out.loc[idx, "home_team"])
    tries["desc"] = list(try_desc)
    tries["posteam"], tries["defteam"] = scorer, other
    tries["play_type"] = np.where(is_two, np.where(pat.str.contains("Pass"), "pass", "run"), "extra_point")
    tries["extra_point_result"] = np.where(
        is_two, None, np.where(pts == 1, "good", np.where(pat.str.contains("Blocked"), "blocked", "failed")))
    tries["two_point_conv_result"] = np.where(is_two, np.where(pts == 2, "success", "failure"), None)
    tries["yardline_100"] = 3.0
    tries["sp"] = (pts > 0).astype(float).values
    for c in ("down", "ydstogo", "yards_gained", "epa", "air_yards", "yards_after_catch",
              "passing_yards", "receiving_yards", "rushing_yards", "field_goal_result",
              "penalty_team", "penalty_yards"):
        tries[c] = np.nan
    for c in ("goal_to_go", "pass_attempt", "rush_attempt", "complete_pass", "sack", "interception",
              "qb_kneel", "qb_spike", "touchdown", "pass_touchdown", "rush_touchdown", "safety",
              "fumble_lost", "first_down", "third_down_converted", "third_down_failed",
              "fourth_down_converted", "fourth_down_failed", "penalty"):
        tries[c] = 0.0
    for c in out.columns:
        if c.endswith("_player_name"):
            tries[c] = None
    for c in ("kick_distance", "return_yards", "touchback", "punt_blocked"):
        tries[c] = np.nan
    xp_kicker = df.loc[idx, "xp_kicker_player_name"]
    tries["kicker_player_name"] = xp_kicker.where(~is_two & (xp_kicker != "TEAM")).values
    # The try's pre-snap win probability is the touchdown's after-play one.
    tries["home_wp"] = _num(df.loc[idx, "home_wp_after"]).values
    tries["away_wp"] = _num(df.loc[idx, "away_wp_after"]).values
    tries["_ord"] = out.loc[idx, "_ord"] + 0.5
    tries["_try"] = True
    return tries


def _end_rows(out: pd.DataFrame, df: pd.DataFrame, ended: int | None = None) -> pd.DataFrame:
    """'END QUARTER n' after each period and 'END GAME' after a finished game,
    as nflfastR has them. The app reads them to close the drive in progress.
    A live game's newest period gets its row once it's over (`ended`)."""
    gid = out["game_id"]
    last_in_game = gid != gid.shift(-1)
    done = _b(df["status_type_completed"]) & last_in_game
    period_ends = (((out["qtr"] != out["qtr"].shift(-1)) & ~last_in_game)
                   | (last_in_game & ~done & out["qtr"].eq(ended if ended else -1)))
    idx = out.index[period_ends | done]
    if len(idx) == 0:
        return pd.DataFrame()
    ends = out.loc[idx, ["game_id", "season", "week", "game_date", "home_team", "away_team",
                         "qtr", "total_home_score", "total_away_score", "home_wp", "away_wp",
                         "_ord"]].copy()
    # Some older games' first rows carry no period, so their quarter is
    # unknown: no END QUARTER for those, but a finished game keeps END GAME.
    fin = done[idx].to_numpy()
    keep = ends["qtr"].notna().to_numpy() | fin
    ends, fin = ends[keep], fin[keep]
    if ends.empty:
        return pd.DataFrame()
    q = ends["qtr"]
    qi = q.fillna(0).astype(int)
    ends["desc"] = np.where(fin, "END GAME",
                            np.where(q <= 4, "END QUARTER " + qi.astype(str),
                                     "END OVERTIME " + (qi - 4).astype(str)))
    ends["time"] = np.where(q <= 4, "0:00", None)
    ends["game_seconds_remaining"] = np.where(q <= 4, (4 - q) * 900, np.nan)
    ends["posteam"] = ends["defteam"] = ends["play_type"] = None
    ends["sp"] = 0.0
    ends["_ord"] += 0.75
    ends["_end"] = True
    ends["_try"] = False
    return ends


def _drives(df: pd.DataFrame) -> pd.Series:
    """Drive numbers from changes of possession, as nflfastR's fixed_drive
    counts them: a new drive whenever posteam changes, with every kickoff, and
    at the start of the second half and of each overtime period (an OT period
    can open with the team that had the ball last). Tries and admin rows join
    the drive in progress. A re-kick or an onside recovery stays in the
    kickoff's drive, as in live_feed."""
    gid = df["game_id"]
    has = df["posteam"].notna() & ~df["_try"] & ~df["_end"]
    p = df.loc[has, ["game_id", "posteam", "qtr", "play_type"]]
    same_game = p["game_id"] == p["game_id"].shift()
    kick = p["play_type"] == "kickoff"
    after_kick = kick.shift(fill_value=False) & same_game
    q_change = (p["qtr"] != p["qtr"].shift()) & ((p["qtr"] == 3) | (p["qtr"] >= 5))
    new = (~same_game) | (((p["posteam"] != p["posteam"].shift()) | kick) & ~after_kick) | (q_change & same_game)
    drive = pd.Series(np.nan, index=df.index)
    drive[has] = new.astype(int).groupby(p["game_id"]).cumsum().astype(float)
    return drive.groupby(gid).transform(lambda s: s.ffill().bfill())
