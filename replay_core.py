"""
League-neutral replay logic: the play timeline and cursor, and every stat the
app shows, built from play-by-play in nflfastR's column layout (`PBP_COLS`).

Both leagues' data is mapped to that layout (see leagues.py), so nothing here
knows which league it's looking at. No Streamlit: everything is a plain
function of DataFrames, importable from tools and tests.
"""

import re
from dataclasses import dataclass, replace
from itertools import product
from typing import NamedTuple

import numpy as np
import pandas as pd

# ---------- Layout ----------
# Every column the app reads. The live feed is built to the same layout.
PBP_COLS = [
    "game_id", "season", "week", "game_date", "home_team", "away_team",
    "posteam", "defteam", "qtr", "time", "game_seconds_remaining",
    "play_id", "desc", "play_type", "down", "ydstogo", "yards_gained",
    "touchdown", "field_goal_result", "extra_point_result",
    "two_point_conv_result", "safety", "sp",
    "total_home_score", "total_away_score",
    "home_wp", "away_wp", "epa",
    "passer_player_name", "rusher_player_name", "receiver_player_name",
    # nflverse's gsis ids, which the injury reports and snap counts use (NaN
    # for live NFL and college games)
    "passer_player_id", "rusher_player_id", "receiver_player_id",
    "passing_yards", "rushing_yards", "receiving_yards", "yards_after_catch",
    "pass_touchdown", "rush_touchdown",
    "interception", "fumble", "fumble_lost", "sack", "qb_hit",
    "complete_pass", "pass_attempt", "rush_attempt", "qb_kneel", "qb_spike",
    "first_down",
    "air_yards",
    # nflverse's completion % over expected (percentage points; NaN for live
    # NFL and college games) and the expected rushing yards of a designed run
    # (add_expected_rush(), from the league's table in models/)
    "cpoe", "xrush_yards",
    "run_location", "run_gap", "pass_location", "pass_length",
    # the formation the play text marks, as nflfastR reads it: "Shotgun"
    # (pistol included) and "No Huddle", 1/0; NaN where the text doesn't say
    # (college text without the stat crew's markers)
    "shotgun", "no_huddle",
    "third_down_converted", "third_down_failed",
    "fourth_down_converted", "fourth_down_failed",
    "goal_to_go", "yardline_100", "drive",
    "home_timeouts_remaining", "away_timeouts_remaining",
    "penalty", "penalty_team", "penalty_yards",
    # defensive player columns
    "solo_tackle_1_player_name", "solo_tackle_2_player_name",
    "assist_tackle_1_player_name", "assist_tackle_2_player_name",
    "assist_tackle_3_player_name", "assist_tackle_4_player_name",
    "sack_player_name", "half_sack_1_player_name", "half_sack_2_player_name",
    "qb_hit_1_player_name", "qb_hit_2_player_name",
    "tackle_for_loss_1_player_name", "tackle_for_loss_2_player_name",
    "interception_player_name",
    "pass_defense_1_player_name", "pass_defense_2_player_name",
    "forced_fumble_player_1_player_name", "forced_fumble_player_2_player_name",
    # kicking and punting: the kicker of a field goal or extra point, the
    # punter, the kick's distance (a field goal's or a punt's gross yards),
    # and on punts the return yards, touchback and block flags
    "kicker_player_name", "punter_player_name", "kick_distance",
    "return_yards", "touchback", "punt_blocked",
    # the game's weather, nflverse's from the schedule and the gamebook: roof
    # (dome, closed, open, outdoors), kickoff temperature (°F) and wind (mph),
    # NaN under a roof, and the gamebook's weather text ("Light Rain Temp:
    # 45° F, Humidity: 89%, Wind: SSW 12 mph"); NaN for live NFL and college
    "roof", "temp", "wind", "weather",
    # nflverse's head coaches (live NFL games: the schedule's; NaN for college)
    "home_coach", "away_coach",
    # the pregame spread, the home team favored positive (nflverse's
    # spread_line, sportsdataverse's homeTeamSpread): college's win
    # probability model reads it for the 4th-down decisions
    "spread_line",
]

GAME_SECONDS = 3600.0
# College overtime is untimed: play_timeline() spaces its plays this far apart.
UNTIMED_OT_PLAY_SECS = 30


# ---------- Play timeline and cursor ----------
def play_timeline(pbp_game: pd.DataFrame) -> pd.Series:
    """Elapsed game seconds at each play, indexed positionally like `pbp_game`.

    game_seconds_remaining counts DOWN from 3600 at kickoff to 0 at the end of
    regulation. Null-clock rows (timeouts, end-of-period admin plays) inherit
    the nearest real clock value so they aren't treated as kickoff-time.

    Overtime gets its own stretch after regulation: OT period n (qtr 4 + n)
    spans 3600 + 900·(n-1) to 3600 + 900·n, the same 15-minute slot the
    sidebar's quarter + clock inputs give it. In nflfastR an OT clock counts
    down inside its period (a 2024 OT game carries 600, 563, 523, ...), so
    taken as game seconds remaining every OT play would land at or before the
    end of Q4, and seeding the cursor at any OT clock would unlock the whole
    overtime. College OT is untimed: its plays have no clock, so each is
    placed UNTIMED_OT_PLAY_SECS after the one before it within its period.

    cummax keeps the series sorted (every lookup into it needs that) where a
    feed's clock steps backwards; it only ever moves a play later.
    """
    q = pbp_game["qtr"].ffill().bfill().fillna(1).to_numpy(float)
    gsr = pbp_game["game_seconds_remaining"]
    el = (3600 - gsr.ffill().bfill().fillna(3600)).to_numpy(float)
    ot = q >= 5
    if ot.any():
        o = pd.DataFrame({"q": q[ot], "c": gsr.to_numpy(float)[ot]})
        clock = o.groupby("q")["c"].transform(lambda s: s.ffill().bfill())
        nth = o.groupby("q").cumcount() + 1
        start = 3600 + (o["q"] - 5) * 900
        # Strictly after the period start, so the end of Q4 never unlocks
        # a playoff OT's opening kickoff (its clock reads a full 15:00).
        el[ot] = np.where(clock.notna(), np.maximum(start + 900 - clock, start + 1),
                          start + np.minimum(nth * UNTIMED_OT_PLAY_SECS, 899))
    return pd.Series(el).cummax()


def cursor_from_elapsed(timeline: pd.Series, elapsed_game_s: float) -> int:
    """Index of the last play at or before `elapsed_game_s`; -1 if none."""
    return int(np.searchsorted(timeline.values, float(elapsed_game_s), side="right")) - 1

def cursor_anchor(timeline: pd.Series, idx: int) -> tuple[float, int]:
    """A frame-independent handle on play `idx`: its elapsed game seconds and
    its rank among the plays sharing that second (1 = first)."""
    if idx < 0:
        return (-1.0, 0)
    e = float(timeline.iloc[idx])
    return (e, idx - int(np.searchsorted(timeline.values, e, side="left")) + 1)

def cursor_from_anchor(timeline: pd.Series, anchor: tuple[float, int]) -> int:
    """The play in another frame of the same game that `anchor` points to.

    Used when the frame under the cursor changes: the live feed gains plays,
    or the game switches from the live feed to official nflfastR pbp (whose
    indices differ — it has extra admin rows). Never lands past the anchor's
    second, and within that second never past the same rank, so a switch
    can't unlock anything."""
    e, rank = anchor
    if e < 0:
        return -1
    lo = int(np.searchsorted(timeline.values, e, side="left"))
    hi = int(np.searchsorted(timeline.values, e, side="right"))
    if hi > lo:
        return min(lo + rank - 1, hi - 1)
    return lo - 1


def period_label(q) -> str:
    """Q1-Q4, then OT, 2OT, 3OT, ..."""
    q = int(q)
    return f"Q{q}" if q <= 4 else ("OT" if q == 5 else f"{q - 4}OT")


# ---------- Stat builders ----------
def boxscore(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Quarter-by-quarter score from revealed plays."""
    if revealed.empty:
        return pd.DataFrame({"Team": [away, home], "Q1": [0, 0], "Q2": [0, 0],
                             "Q3": [0, 0], "Q4": [0, 0], "OT": [0, 0], "Total": [0, 0]})

    # Use the latest play in each quarter to get cumulative score, then diff
    out = {"Team": [away, home]}
    last_h, last_a = 0, 0
    for q in [1, 2, 3, 4, 5]:
        # Every overtime period goes in the one OT column.
        in_q = revealed[revealed["qtr"] >= 5] if q == 5 else revealed[revealed["qtr"] == q]
        if in_q.empty:
            h_pts, a_pts = 0, 0
        else:
            last = in_q.iloc[-1]
            cum_h = int(last["total_home_score"] or 0)
            cum_a = int(last["total_away_score"] or 0)
            h_pts = cum_h - last_h
            a_pts = cum_a - last_a
            last_h, last_a = cum_h, cum_a
        label = "OT" if q == 5 else f"Q{q}"
        out[label] = [a_pts, h_pts]
    out["Total"] = [last_a, last_h]
    return pd.DataFrame(out)

def _rate(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")

LOWER_IS_BETTER = {"Turnovers", "Lost Poss.", "Penalties", "Penalty Yds", "Havoc %"}


def _lost_possessions(td: pd.DataFrame, tos: int) -> int:
    """Possessions given away: turnovers (`tos`), plus turnovers on downs and
    missed or blocked field goals. A 4th-down interception or lost fumble is
    already a turnover, so it isn't counted again as one on downs."""
    giveaway = (td["interception"].fillna(0) == 1) | (td["fumble_lost"].fillna(0) == 1)
    on_downs = int(((td["fourth_down_failed"].fillna(0) == 1) & ~giveaway).sum())
    missed_fg = int(td["field_goal_result"].isin(["missed", "blocked"]).sum())
    return tos + on_downs + missed_fg

def _top_seconds(td: pd.DataFrame) -> float:
    """Time of possession in seconds, estimated from drive×quarter clock diffs."""
    top = 0.0
    # Drive numbers restart every game, so a season's plays group by game too.
    keys = ["game_id", "drive", "qtr"] if "game_id" in td.columns else ["drive", "qtr"]
    for _, grp in td.groupby(keys, dropna=True):
        gsr = grp["game_seconds_remaining"].dropna()
        if len(gsr) >= 2:
            top += max(0.0, float(gsr.max() - gsr.min()))
    return top

def fmt_top(v) -> str:
    if pd.isna(v):
        return "—"
    v = int(v)
    return f"{v // 60}:{v % 60:02d}"

def percentile_of(value: float, sorted_arr: np.ndarray) -> float:
    """0–100 percentile rank of value in a pre-sorted array."""
    if pd.isna(value) or len(sorted_arr) == 0:
        return float("nan")
    return float(np.searchsorted(sorted_arr, value, side="right") / len(sorted_arr) * 100)

# ---------- Snaps a penalty wiped out ----------
# A pass or run the officials wiped out ("No Play") still moved the ball by
# the penalty. Its EPA (the penalty's) counts in EPA/play and success rate,
# the team's and the named players', as rbsdm.com counts them; plays,
# yards and other rates (CMP%, 1st Down %, line play) count real plays only.
# Every source names a wiped-out snap's players in the *_player_name columns:
# nflverse through name_nullified(), live_feed and cfb_feed from the text
# before the flag.
NFLVERSE_NAME_COLS = {"passer": "passer_player_name", "rusher": "rusher_player_name",
                      "receiver": "receiver_player_name"}
# Counts a wiped-out snap doesn't add to (the leaders' columns are sums or
# means of these): blanked on those rows by _player_plays().
_REAL_PLAY_COLS = ["passing_yards", "rushing_yards", "receiving_yards", "yards_after_catch",
                   "yards_gained", "air_yards", "pass_touchdown", "rush_touchdown",
                   "interception", "complete_pass", "sack", "qb_hit"]


def name_nullified(pbp: pd.DataFrame) -> pd.DataFrame:
    """nflverse play-by-play with the players of a wiped-out pass or run
    copied into its *_player_name columns, which nflverse leaves blank on
    no_play rows, from `passer`/`rusher`/`receiver` (`NFLVERSE_NAME_COLS`),
    which it fills. A wiped-out scramble names the QB as the rusher, as a
    scramble's own row does. Changes `pbp` in place and returns it."""
    np_ = pbp["play_type"] == "no_play"
    scramble = np_ & pbp["desc"].str.contains(" scrambles ", na=False, regex=False)
    pbp.loc[np_, "passer_player_name"] = pbp.loc[np_, "passer"].where(~scramble)
    pbp.loc[np_, "rusher_player_name"] = pbp.loc[np_, "rusher"].where(
        ~scramble, pbp.loc[np_, "passer"])
    pbp.loc[np_, "receiver_player_name"] = pbp.loc[np_, "receiver"]
    return pbp


def nullified_snaps(td: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(passes, runs) a penalty wiped out: no_play rows on a down that name a
    passer (a pass), or only a rusher (a run)."""
    np_ = (td["play_type"] == "no_play") & td["down"].notna()
    passer = td["passer_player_name"].notna()
    return np_ & passer, np_ & ~passer & td["rusher_player_name"].notna()


def _cpoe(passes: pd.DataFrame) -> float:
    """Completion % over expected, in percentage points: nflfastR's per-pass
    cpoe averaged over the passes that have one (NaN where the data has none:
    live NFL and college games)."""
    return float(passes["cpoe"].mean()) if "cpoe" in passes.columns else float("nan")


def _early_down_sr(td: pd.DataFrame, snaps: pd.Series) -> float:
    """Early-down success rate: the share of `snaps` (passes and runs, the
    ones a penalty wiped out included) on 1st or 2nd down with EPA > 0."""
    early = snaps & td["down"].isin([1, 2])
    return _rate((td.loc[early, "epa"].fillna(0) > 0).sum(), int(early.sum()))


def _net_pass_yards(td: pd.DataFrame) -> int:
    """A team's net passing yards, as the official box score has them:
    passing yards (completions) plus its sacks' yards_gained, a loss. Every
    source puts the sack's yardage in yards_gained. A sack a penalty wiped
    out (no_play) doesn't count. The passer's own Yds stays gross."""
    sacks = (td["sack"].fillna(0) == 1) & (td["play_type"] != "no_play")
    return int(td["passing_yards"].fillna(0).sum() + td.loc[sacks, "yards_gained"].fillna(0).sum())


def _ryoe(td: pd.DataFrame) -> float:
    """Rushing yards over expected per designed run: rushing yards less
    `xrush_yards` (add_expected_rush()), over the runs that have one."""
    runs = td[_designed_runs(td)] if "xrush_yards" in td.columns else td.iloc[:0]
    oe = (runs["rushing_yards"].fillna(0) - runs["xrush_yards"])[runs["xrush_yards"].notna()]
    return float(oe.mean()) if len(oe) else float("nan")


TEAM_STAT_ROWS = [
    "Plays", "Pass Plays", "Rush Plays", "Rush+Comp",
    "Pass Yds", "Rush Yds", "Total Yds", "Yds/Play", "Yds/Dropback", "Explosive %",
    "CMP%", "CPOE", "aDoT", "RYOE/att",
    "Pass EPA/play", "Rush EPA/play", "EPA/play",
    "Pass SR", "Rush SR", "SR", "ED SR",
    "1st Down %", "3rd Down %", "RZ TD%", "Havoc %",
    "Drives", "Avg Start", "Plays/Drive", "Yds/Drive", "Avail Yds %", "Pts/Drive",
    "Scoring Opps", "Pts/Opp", "RZ Trip TD%",
    "Total EPA", "Off. EPA", "ST EPA", "Penalty EPA",
    "Turnovers", "Lost Poss.", "Penalties", "Penalty Yds", "TOP",
]
# The Teams area's Stats tab draws them a table per group (Game on Paper's
# layout): every row of TEAM_STAT_ROWS in exactly one.
TEAM_STAT_GROUPS = {
    "Overall": ["EPA/play", "SR", "Yds/Play", "Pass EPA/play", "Rush EPA/play", "Yds/Dropback",
                "Pass SR", "Rush SR", "ED SR", "Explosive %", "1st Down %", "3rd Down %", "RZ TD%",
                "Havoc %", "CMP%", "CPOE", "aDoT", "RYOE/att"],
    "Drives": ["Drives", "Avg Start", "Plays/Drive", "Yds/Drive", "Avail Yds %", "Pts/Drive",
               "Scoring Opps", "Pts/Opp", "RZ Trip TD%"],
    "Expected points": ["Total EPA", "Off. EPA", "ST EPA", "Penalty EPA"],
    "Box score": ["Plays", "Pass Plays", "Rush Plays", "Rush+Comp", "Pass Yds", "Rush Yds",
                  "Total Yds", "Turnovers", "Lost Poss.", "Penalties", "Penalty Yds", "TOP"],
}


# A pass of 20+ yards or a run of 10+ (`EXPLOSIVE_RUN_YDS`) is explosive.
EXPLOSIVE_PASS_YDS = 20
# A drive with a snap at or inside the opponent's 40 is a scoring opportunity
# (Bill Connelly's "trips inside the 40", Game on Paper's Scoring Opportunities).
SCORING_OPP_YDS = 40

# ---------- Total EPA: offense, special teams, penalties ----------
# Every row's EPA belongs to at most one part (so the parts add up to Total
# EPA): "Off. EPA" the passes and runs EPA/play counts (a snap a penalty
# wiped out included), "ST EPA" kickoffs, punts, field goal tries and extra
# points (their returns included), "Penalty EPA" the other accepted
# penalties that wiped a play out (a false start, offside, a flag on a kick
# that's retried). The offense's EPA is its own; special teams and penalties
# are net, as each play's EPA belongs to the team with the ball (nflfastR's
# posteam, the receiving team on a kickoff) and the same amount, the other
# way, to the other team, so a return touchdown counts for the returners
# and a false start for the defense. Timeouts and the like have no part.
SPECIAL_TEAMS_PLAYS = ("kickoff", "punt", "field_goal", "extra_point")
EPA_PARTS = ("Off. EPA", "ST EPA", "Penalty EPA")
NET_EPA_PARTS = ("ST EPA", "Penalty EPA")


def epa_parts(plays: pd.DataFrame) -> pd.Series:
    """Which part of Total EPA (`EPA_PARTS`) each row's EPA is, None for none."""
    null_pass, null_rush = nullified_snaps(plays)
    off = ((plays["pass_attempt"].fillna(0) == 1) | (plays["rush_attempt"].fillna(0) == 1)
           | null_pass | null_rush)
    st_ = plays["play_type"].isin(SPECIAL_TEAMS_PLAYS) & ~off
    pen = (plays["play_type"] == "no_play") & (plays["penalty"].fillna(0) == 1) & ~off
    return pd.Series(np.select([off, st_, pen], list(EPA_PARTS), default=None),
                     index=plays.index, dtype=object)


def team_epa(plays: pd.DataFrame, team: str, parts: pd.Series | None = None) -> pd.Series:
    """Each row's EPA credited to `team` (0 where none is): its offense's
    passes and runs, plus or minus the special teams and penalty plays it was
    in (`epa_parts`)."""
    parts = epa_parts(plays) if parts is None else parts
    epa = plays["epa"].astype(float).fillna(0.0)
    pos, de = plays["posteam"] == team, plays["defteam"] == team
    net = parts.isin(NET_EPA_PARTS)
    return (epa.where((parts == "Off. EPA") & pos, 0.0) + epa.where(net & pos, 0.0)
            - epa.where(net & de, 0.0))


def net_epa_parts(plays: pd.DataFrame, team: str) -> dict:
    """{"ST EPA": …, "Penalty EPA": …}: `team`'s net special teams and penalty
    EPA over `plays`."""
    plays = plays[(plays["posteam"] == team) | (plays["defteam"] == team)]
    parts = epa_parts(plays)
    credit = team_epa(plays, team, parts)
    return {p: float(credit[parts == p].sum()) for p in NET_EPA_PARTS}


def cumulative_epa(revealed: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """The rows of `revealed` that move a team's Total EPA, one per team and
    row (index: the row's): team, part (`EPA_PARTS`), epa (credited to the
    team, `team_epa`) and each part's running total and Total EPA's, so far."""
    parts = epa_parts(revealed)
    out = []
    for team in teams:
        credit = team_epa(revealed, team, parts)
        mine = parts.notna() & ((revealed["posteam"] == team)
                                | (parts.isin(NET_EPA_PARTS) & (revealed["defteam"] == team)))
        df = pd.DataFrame({"team": team, "part": parts[mine], "epa": credit[mine]})
        for p in EPA_PARTS:
            df[p] = df["epa"].where(df["part"] == p, 0.0).cumsum()
        df["Total EPA"] = df["epa"].cumsum()
        out.append(df)
    return pd.concat(out) if out else pd.DataFrame(
        columns=["team", "part", "epa", *EPA_PARTS, "Total EPA"])


def _havoc_rate(td: pd.DataFrame, sc_mask: pd.Series) -> float:
    """Havoc % over the snaps in `sc_mask` (no kneels or spikes): the share
    the defense disrupted with a tackle for loss (a sack, or a real pass or
    run that lost yards), an interception, a forced fumble or a lost one, or
    a pass defensed. Lower is better for the offense."""
    snaps = sc_mask & (td["qb_kneel"].fillna(0) == 0) & (td["qb_spike"].fillna(0) == 0)
    loss = (td["play_type"] != "no_play") & (td["yards_gained"].fillna(0) < 0)
    havoc = ((td["sack"].fillna(0) == 1) | loss | (td["interception"].fillna(0) == 1)
             | (td["fumble_lost"].fillna(0) == 1))
    for col in ("forced_fumble_player_1_player_name", "pass_defense_1_player_name"):
        if col in td.columns:
            havoc |= td[col].notna()
    return _rate(int((snaps & havoc).sum()), int(snaps.sum()))


def _drive_keys(td: pd.DataFrame) -> pd.Series:
    """(game, drive) of each row as one key: drive numbers restart every game."""
    game = td["game_id"].astype(str) if "game_id" in td.columns else ""
    return game + ":" + td["drive"].astype(str)


def _yards_drives(td: pd.DataFrame, sc_mask: pd.Series, total_yds: float) -> dict:
    """Yds/Play and Explosive % over the snaps in `sc_mask`, then the drive
    outcomes of the offense in `td`: Drives (with a down snapped: a kickoff
    returned for a score isn't one), Avg Start (the first snap's yard line,
    from the offense's own goal line), Plays/Drive and Yds/Drive (passes and
    runs, net yards), Avail Yds % (the yards gained of those in front of it
    at the start, a touchdown drive gaining them all), Pts/Drive (its own
    touchdowns, field goals and tries; not the defense's or a return
    team's), Scoring Opps (drives with a snap at or inside the opponent's
    40, `SCORING_OPP_YDS`) and Pts/Opp, and RZ Trip TD% (drives with a snap
    at or inside the opponent's 20 that end in its touchdown)."""
    plays = int(sc_mask.sum())
    explosive = sc_mask & (
        ((td["pass_attempt"].fillna(0) == 1) & (td["passing_yards"].fillna(0) >= EXPLOSIVE_PASS_YDS)) |
        ((td["rush_attempt"].fillna(0) == 1) & (td["rushing_yards"].fillna(0) >= EXPLOSIVE_RUN_YDS)))
    keys = _drive_keys(td)
    snapped = td["down"].notna()
    drives = set(keys[snapped])
    on_drive = keys.isin(drives)
    off_td = on_drive & ((td["pass_touchdown"].fillna(0) == 1) | (td["rush_touchdown"].fillna(0) == 1))
    row_pts = (6 * off_td.astype(int)
               + 3 * (on_drive & (td["field_goal_result"] == "made")).astype(int)
               + (on_drive & (td["extra_point_result"] == "good")).astype(int)
               + 2 * (on_drive & (td["two_point_conv_result"] == "success")).astype(int))
    points = int(row_pts.sum())
    yl = td["yardline_100"]
    rz_trips = set(keys[sc_mask & (yl.fillna(100) <= 20)])
    rz_tds = rz_trips & set(keys[off_td])

    # Per drive (numpy, as the baselines run this for every team-game): its
    # yards (as Total Yds: net passing, rushing), snaps, points, whether it
    # reached the 40 and where its first snap was.
    sacks = (td["sack"].fillna(0) == 1) & (td["play_type"] != "no_play")
    row_yds = (td["passing_yards"].fillna(0) + td["rushing_yards"].fillna(0)
               + td["yards_gained"].fillna(0).where(sacks, 0.0))
    on = on_drive.to_numpy()
    codes, uniq = pd.factorize(keys[on_drive])  # drives in the order they start
    n = len(uniq)

    def _per(s: pd.Series) -> np.ndarray:
        return np.bincount(codes, weights=s.to_numpy(dtype=float)[on], minlength=n)

    yds, snaps, pts = _per(row_yds), _per(sc_mask), _per(row_pts)
    td_drive = _per(off_td) > 0
    opp = _per(snapped & (yl.fillna(100) <= SCORING_OPP_YDS)) > 0
    first = (snapped & yl.notna()).to_numpy()[on]
    start = np.full(n, np.nan)
    _, at = np.unique(codes[first], return_index=True)
    start[codes[first][at]] = yl.to_numpy(dtype=float)[on][first][at]
    valid = ~np.isnan(start)
    gained = np.minimum(np.where(td_drive, start, np.maximum(yds, 0.0)), start)[valid]
    return {
        "Yds/Play": _rate(total_yds, plays),
        "Explosive %": _rate(int(explosive.sum()), plays),
        "Drives": len(drives),
        "Avg Start": float((100 - start[valid]).mean()) if valid.any() else float("nan"),
        "Plays/Drive": _rate(float(snaps.sum()), n),
        "Yds/Drive": _rate(float(yds.sum()), n),
        "Avail Yds %": _rate(float(gained.sum()), float(start[valid].sum())),
        "Pts/Drive": _rate(points, len(drives)),
        "Scoring Opps": int(opp.sum()),
        "Pts/Opp": _rate(float(pts[opp].sum()), int(opp.sum())),
        "RZ Trip TD%": _rate(len(rz_tds), len(rz_trips)),
    }


def _team_col(plays: pd.DataFrame, team: str, side: str = "posteam") -> list:
    """One team's Team stats (`TEAM_STAT_ROWS` order) over `plays`: its
    offense with side="posteam", or what its defense allowed with
    side="defteam". Penalties are always the team's own. Special teams and
    penalty EPA are the team's net (`epa_parts`), and with side="defteam" its
    opponents', so Total EPA is what they totalled against it."""
    td = plays[plays[side] == team]

    pass_mask = td["pass_attempt"].fillna(0) == 1
    rush_mask = td["rush_attempt"].fillna(0) == 1
    scrimmage_mask = pass_mask | rush_mask

    pass_plays = int(pass_mask.sum())
    rush_plays = int(rush_mask.sum())
    total_plays = int(scrimmage_mask.sum())

    pass_yds = _net_pass_yards(td)
    rush_yds = int(td["rushing_yards"].fillna(0).sum())

    cmp =td.loc[pass_mask, "complete_pass"].fillna(0).sum()
    adot = td.loc[pass_mask, "air_yards"].mean()  # nan if no pass plays
    cpoe, ryoe = _cpoe(td[pass_mask]), _ryoe(td)

    # EPA and success rate also count the snaps a penalty wiped out.
    null_pass, null_rush = nullified_snaps(td)
    epa_pass, epa_rush = pass_mask | null_pass, rush_mask | null_rush
    epa_snaps = epa_pass | epa_rush
    pass_epa = td.loc[epa_pass, "epa"].fillna(0).sum()
    rush_epa = td.loc[epa_rush, "epa"].fillna(0).sum()
    total_epa = td.loc[epa_snaps, "epa"].fillna(0).sum()

    pass_sr = (td.loc[epa_pass, "epa"].fillna(0) > 0).sum()
    rush_sr = (td.loc[epa_rush, "epa"].fillna(0) > 0).sum()
    ed_sr = _early_down_sr(td, epa_snaps)

    first_downs = td.loc[scrimmage_mask, "first_down"].fillna(0).sum()

    third_conv = td["third_down_converted"].fillna(0).sum()
    third_fail = td["third_down_failed"].fillna(0).sum()

    rz_mask = scrimmage_mask & (td["yardline_100"].fillna(100) <= 20)
    rz_plays = int(rz_mask.sum())
    rz_td = td.loc[rz_mask, "touchdown"].fillna(0).sum()

    tos = int(td["interception"].fillna(0).sum() + td["fumble_lost"].fillna(0).sum())
    comp_rush = int(cmp) + rush_plays
    top = _top_seconds(td)

    # Penalties are charged against the team penalized (penalty_team),
    # which may differ from possession — so this is computed on the
    # full play set, not the posteam-filtered `td`.
    pen_mask = plays["penalty_team"] == team
    penalties = int(pen_mask.sum())
    penalty_yds = int(plays.loc[pen_mask, "penalty_yards"].fillna(0).sum())
    yd = _yards_drives(td, scrimmage_mask, pass_yds + rush_yds)

    net = net_epa_parts(plays, team)
    if side != "posteam":  # the opponents' net is the team's, the other way
        net = {k: -v for k, v in net.items()}
    stats = {
        "Plays": total_plays,
        "Pass Plays": pass_plays,
        "Rush Plays": rush_plays,
        "Rush+Comp": comp_rush,
        "Pass Yds": pass_yds,
        "Rush Yds": rush_yds,
        "Total Yds": pass_yds + rush_yds,
        "Yds/Dropback": _rate(pass_yds, pass_plays),
        "CMP%": _rate(cmp, pass_plays),
        "CPOE": cpoe,
        "aDoT": adot if not pd.isna(adot) else float("nan"),
        "RYOE/att": ryoe,
        "Pass EPA/play": _rate(pass_epa, int(epa_pass.sum())),
        "Rush EPA/play": _rate(rush_epa, int(epa_rush.sum())),
        "EPA/play": _rate(total_epa, int(epa_snaps.sum())),
        "Pass SR": _rate(pass_sr, int(epa_pass.sum())),
        "Rush SR": _rate(rush_sr, int(epa_rush.sum())),
        "SR": _rate(pass_sr + rush_sr, int(epa_snaps.sum())),
        "ED SR": ed_sr,
        "1st Down %": _rate(first_downs, total_plays),
        "3rd Down %": _rate(third_conv, third_conv + third_fail),
        "RZ TD%": _rate(rz_td, rz_plays),
        "Havoc %": _havoc_rate(td, scrimmage_mask),
        **yd,
        "Total EPA": float(total_epa) + net["ST EPA"] + net["Penalty EPA"],
        "Off. EPA": float(total_epa),
        **net,
        "Turnovers": tos,
        "Lost Poss.": _lost_possessions(td, tos),
        "Penalties": penalties,
        "Penalty Yds": penalty_yds,
        "TOP": top,
    }
    return [stats[r] for r in TEAM_STAT_ROWS]


def team_stats(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Advanced offensive team stats, returned as a transposed comparison table.

    Rows are stat names; columns are [away, home] team abbreviations.
    """
    stats = {team: _team_col(revealed, team) for team in [away, home]}
    return pd.DataFrame(stats, index=pd.Index(TEAM_STAT_ROWS, name="Stat"))

# Team stats that pile up over a game: against whole games they only say
# something once this one is over, so until then they get no percentile.
GAME_TOTAL_ROWS = {"Pass Yds", "Rush Yds", "Total Yds", "Pass Plays", "Rush Plays", "Plays",
                   "Rush+Comp", "Drives", "Scoring Opps", "Turnovers", "Lost Poss.", "TOP",
                   "Total EPA", "Off. EPA", "ST EPA", "Penalty EPA"}


def game_over(revealed: pd.DataFrame) -> bool:
    """Whether `revealed` runs to the game's end: its last row is the END GAME
    marker every source closes a finished game with."""
    return not revealed.empty and str(revealed["desc"].iloc[-1]).startswith("END GAME")


def stat_percentiles(df: pd.DataFrame, baselines: dict,
                     lower_is_better: set = LOWER_IS_BETTER, final: bool = True) -> pd.DataFrame:
    """Percentile of each Team stats cell vs the baseline seasons, 100 = best
    (flipped for the stats in `lower_is_better`). NaN without a baseline, and
    for `GAME_TOTAL_ROWS` unless the game is `final`."""
    out = pd.DataFrame(index=df.index, columns=df.columns, dtype=float)
    for row in df.index:
        if not final and row in GAME_TOTAL_ROWS:
            continue
        arr = baselines.get(row, np.array([]))
        for team in df.columns:
            pct = percentile_of(float(df.at[row, team]), arr)
            out.at[row, team] = 100.0 - pct if row in lower_is_better and pd.notna(pct) else pct
    return out


# ---------- Percentile baselines ----------
# Every column the baselines read, so the college season is mapped only once.
BASELINE_COLS = [
    "game_id", "posteam", "defteam",
    "pass_attempt", "rush_attempt", "qb_kneel", "qb_spike", "epa",
    "passing_yards", "rushing_yards",
    "complete_pass", "air_yards",
    "interception", "fumble_lost", "first_down",
    "third_down_converted", "third_down_failed", "fourth_down_failed",
    "yardline_100", "touchdown", "field_goal_result",
    "pass_touchdown", "rush_touchdown", "extra_point_result", "two_point_conv_result",
    "drive", "qtr", "game_seconds_remaining",
    "penalty", "penalty_team", "penalty_yards",
    "down", "ydstogo",
    "desc", "play_type", "yards_gained", "sack", "qb_hit",
    "passer_player_name", "rusher_player_name", "receiver_player_name",
    "run_location", "run_gap", "pass_location", "pass_length",
    "cpoe", "xrush_yards",
    # the charting's: play ids to match FTN's rows, and the text's formation
    "play_id", "shotgun", "no_huddle",
    # Havoc %'s forced fumbles and passes defensed
    "forced_fumble_player_1_player_name", "pass_defense_1_player_name",
]


def stat_distributions(raw_all: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-stat distributions over every team-game in `raw_all` (plays with
    `BASELINE_COLS`), sorted ascending: what Team stats percentiles compare
    against."""
    raw = raw_all[raw_all["posteam"].notna()]

    def _game_stats(td):
        pass_mask = (td["pass_attempt"].fillna(0) == 1) & (td["qb_spike"].fillna(0) == 0)
        rush_mask = (td["rush_attempt"].fillna(0) == 1) & (td["qb_kneel"].fillna(0) == 0)
        sc_mask   = pass_mask | rush_mask
        pp = int(pass_mask.sum())
        rp = int(rush_mask.sum())
        tp = int(sc_mask.sum())
        pass_yds = _net_pass_yards(td)
        rush_yds = int(td["rushing_yards"].fillna(0).sum())
        cmp      =td.loc[pass_mask, "complete_pass"].fillna(0).sum()
        adot     = td.loc[pass_mask, "air_yards"].mean()
        cpoe, ryoe = _cpoe(td[pass_mask]), _ryoe(td)
        null_pass, null_rush = nullified_snaps(td)
        epa_pass, epa_rush = pass_mask | null_pass, rush_mask | null_rush
        epa_sc   = epa_pass | epa_rush
        pass_epa = td.loc[epa_pass, "epa"].fillna(0).sum()
        rush_epa = td.loc[epa_rush, "epa"].fillna(0).sum()
        tot_epa  = td.loc[epa_sc,   "epa"].fillna(0).sum()
        pass_sr  = (td.loc[epa_pass, "epa"].fillna(0) > 0).sum()
        rush_sr  = (td.loc[epa_rush, "epa"].fillna(0) > 0).sum()
        ed_sr    = _early_down_sr(td, epa_sc)
        fd       = td.loc[sc_mask, "first_down"].fillna(0).sum()
        tc       = td["third_down_converted"].fillna(0).sum()
        tf       = td["third_down_failed"].fillna(0).sum()
        rz_mask  = sc_mask & (td["yardline_100"].fillna(100) <= 20)
        rz_plays = int(rz_mask.sum())
        rz_td    = int(td.loc[rz_mask, "touchdown"].fillna(0).sum())
        tos      = int(td["interception"].fillna(0).sum() + td["fumble_lost"].fillna(0).sum())
        comp_rush = int(cmp) + rp
        top       = _top_seconds(td)
        yd        = _yards_drives(td, sc_mask, pass_yds + rush_yds)
        return pd.Series({
            "Plays":        tp,
            "Pass Plays":   pp,
            "Rush Plays":   rp,
            "Rush+Comp":    comp_rush,
            "Pass Yds":     pass_yds,
            "Rush Yds":     rush_yds,
            "Total Yds":    pass_yds + rush_yds,
            "Yds/Play":     yd["Yds/Play"],
            "Yds/Dropback": _rate(pass_yds, pp),
            "Explosive %":  yd["Explosive %"],
            "CMP%":         _rate(cmp, pp),
            "CPOE":         cpoe,
            "aDoT":         adot,
            "RYOE/att":     ryoe,
            "Pass EPA/play":_rate(pass_epa, int(epa_pass.sum())),
            "Rush EPA/play":_rate(rush_epa, int(epa_rush.sum())),
            "EPA/play":     _rate(tot_epa,  int(epa_sc.sum())),
            "Pass SR":      _rate(pass_sr,  int(epa_pass.sum())),
            "Rush SR":      _rate(rush_sr,  int(epa_rush.sum())),
            "SR":           _rate(pass_sr + rush_sr, int(epa_sc.sum())),
            "ED SR":        ed_sr,
            "1st Down %":   _rate(fd, tp),
            "3rd Down %":   _rate(tc, tc + tf),
            "RZ TD%":       _rate(rz_td, rz_plays),
            "Havoc %":      _havoc_rate(td, sc_mask),
            **{k: v for k, v in yd.items() if k not in ("Yds/Play", "Explosive %")},
            "Off. EPA":     tot_epa,
            "Turnovers":    tos,
            "Lost Poss.":   _lost_possessions(td, tos),
            "TOP":          top,
        })

    try:
        per_game = raw.groupby(["game_id", "posteam"]).apply(
            _game_stats, include_groups=False
        )
    except TypeError:
        per_game = raw.groupby(["game_id", "posteam"]).apply(_game_stats)

    # Penalties are charged against penalty_team, which can differ from
    # posteam (e.g. a defensive penalty), so they're aggregated from the
    # full unfiltered play set and joined in by (game_id, penalty_team).
    pen = raw_all[
        (raw_all["penalty"].fillna(0) == 1) & raw_all["penalty_team"].notna()
    ]
    pen_stats = pen.groupby(["game_id", "penalty_team"]).agg(
        **{
            "Penalties": ("penalty", "size"),
            "Penalty Yds": ("penalty_yards", lambda s: s.fillna(0).sum()),
        }
    )
    pen_stats.index = pen_stats.index.set_names(["game_id", "posteam"])
    per_game = per_game.join(pen_stats, how="left")
    per_game[["Penalties", "Penalty Yds"]] = per_game[["Penalties", "Penalty Yds"]].fillna(0)

    # Special teams and penalty EPA are net (epa_parts): each play's EPA for
    # the team with the ball, less that of the plays where it hadn't.
    parts = epa_parts(raw_all)
    net = raw_all.assign(_part=parts, _epa=raw_all["epa"].astype(float).fillna(0.0))[
        parts.isin(NET_EPA_PARTS)]
    as_pos = net.groupby(["game_id", "posteam", "_part"])["_epa"].sum().unstack()
    as_def = net.groupby(["game_id", "defteam", "_part"])["_epa"].sum().unstack()
    as_pos.index = as_pos.index.set_names(["game_id", "posteam"])
    as_def.index = as_def.index.set_names(["game_id", "posteam"])
    net_epa = as_pos.sub(as_def, fill_value=0.0).reindex(columns=list(NET_EPA_PARTS))
    per_game = per_game.join(net_epa, how="left")
    per_game[list(NET_EPA_PARTS)] = per_game[list(NET_EPA_PARTS)].fillna(0.0)
    per_game["Total EPA"] = per_game[["Off. EPA", *NET_EPA_PARTS]].sum(axis=1)

    return {
        stat: np.sort(per_game[stat].dropna().values)
        for stat in per_game.columns
    }


# ---------- Line play ----------
LINE_ROWS = ["Dropbacks", "Sack %", "QB Hit %", "Designed Runs", "Stuff %", "Opportunity %",
             "Explosive Run %", "Power Runs", "Power Success %", "Snaps", "OL Penalty %"]
LINE_COUNT_ROWS = {"Dropbacks", "Designed Runs", "Power Runs", "Snaps"}
LINE_LOWER_IS_BETTER = {"Sack %", "QB Hit %", "Stuff %", "OL Penalty %"}
STUFF_MAX_YDS = 0       # a designed run for no gain or a loss
OPPORTUNITY_RUN_YDS = 4  # Opportunity %: designed runs of 4+ yards (Bill Connelly's opportunity rate)
EXPLOSIVE_RUN_YDS = 10  # as explosive_plays()
# Short yardage: designed runs on 3rd and 4th down with 1–2 yards to go
# (sneaks, the tush push, a tight end or back pushing the pile), goal to go
# included. Power Success % is the share that earn a first down or score
# without losing the ball (Football Outsiders' Power Success, less its 1st-
# and 2nd-and-goal runs).
POWER_DOWNS = (3, 4)
POWER_MAX_TOGO = 2
# The penalties that are on the offensive line, as both leagues' text names
# them: "Offensive Holding" / college "Holding" (the flag must be the
# offense's, so defensive holding never counts), "False Start", and
# "Ineligible Downfield Pass" / college "Ineligible Downfield on Pass".
OL_PENALTY = r"(?i)(?<!defensive )holding|false start|ineligible downfield|illegal man downfield"


def scrambles(td: pd.DataFrame) -> pd.Series:
    """Rows whose text says the QB scrambled (NFL gamebook text, reliably from
    `SCRAMBLE_FIRST_SEASON` on; college text never says so)."""
    return td["desc"].fillna("").str.contains("scrambles", case=False, regex=False)


def _designed_runs(td: pd.DataFrame) -> pd.Series:
    """Runs on a down, leaving out kneels and scrambles."""
    return (td["down"].notna() & (td["rush_attempt"].fillna(0) == 1)
            & (td["qb_kneel"].fillna(0) == 0) & ~scrambles(td))


# ---------- Expected rushing yards ----------
# Rushing yards over expected (RYOE) without tracking data: a designed run's
# expected yards are the average of the league's designed runs from the same
# down, distance and field position (a 5-yard band near the goal line, wider
# further out), fitted by tools/build_xrush_table.py into
# models/xrush_yards.csv, one table per league. A cell with fewer than
# XRUSH_MIN_RUNS runs falls back to down × distance.
XRUSH_DIST_BINS = [0, 1, 3, 6, 10, 99]                # ydstogo: 1, 2–3, 4–6, 7–10, 11+
XRUSH_FIELD_BINS = [0, 2, 5, 10, 20, 40, 60, 80, 99]  # yardline_100
XRUSH_KEYS = ["down", "dist_bin", "field_bin"]
XRUSH_MIN_RUNS = 50


def _xrush_bins(plays: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "down": plays["down"],
        "dist_bin": pd.cut(plays["ydstogo"], XRUSH_DIST_BINS, labels=False),
        "field_bin": pd.cut(plays["yardline_100"], XRUSH_FIELD_BINS, labels=False),
    }, index=plays.index)


def fit_expected_rush(pbp: pd.DataFrame) -> pd.DataFrame:
    """The expected-yards table (`XRUSH_KEYS`, xyds, runs) from the designed
    runs in `pbp`: every down × distance × field cell, its own mean where it
    has `XRUSH_MIN_RUNS` runs, else its down × distance mean."""
    runs = pbp[_designed_runs(pbp)]
    keys = _xrush_bins(runs).assign(yds=runs["rushing_yards"].fillna(0)).dropna(subset=XRUSH_KEYS)
    cells = keys.groupby(XRUSH_KEYS)["yds"].agg(xyds="mean", runs="size").reset_index()
    coarse = keys.groupby(["down", "dist_bin"])["yds"].mean().rename("_coarse").reset_index()
    grid = pd.MultiIndex.from_product(
        [[1, 2, 3, 4], range(len(XRUSH_DIST_BINS) - 1), range(len(XRUSH_FIELD_BINS) - 1)],
        names=XRUSH_KEYS).to_frame(index=False)
    t = grid.merge(cells, on=XRUSH_KEYS, how="left").merge(coarse, on=["down", "dist_bin"], how="left")
    t["runs"] = t["runs"].fillna(0).astype(int)
    t["xyds"] = t["xyds"].where(t["runs"] >= XRUSH_MIN_RUNS, t["_coarse"]).fillna(keys["yds"].mean())
    return t[[*XRUSH_KEYS, "xyds", "runs"]]


def add_expected_rush(pbp: pd.DataFrame, table: pd.DataFrame | None) -> pd.DataFrame:
    """`pbp` with `xrush_yards`: a designed run's expected yards from
    `table` (fit_expected_rush()), NaN on every other play or without a
    table."""
    out = pbp.copy()
    out["xrush_yards"] = np.nan
    if table is None or table.empty or pbp.empty:
        return out
    runs = _designed_runs(pbp)
    bins = _xrush_bins(pbp[runs]).reset_index()
    xy = bins.merge(table[[*XRUSH_KEYS, "xyds"]], on=XRUSH_KEYS, how="left").set_index("index")["xyds"]
    out.loc[xy.index, "xrush_yards"] = xy.astype(float)
    return out


def _line_stats(td: pd.DataFrame) -> dict[str, float]:
    """Line play numbers for offensive plays `td` (one offense's, or what one
    defense faced). Downs only, so two-point tries don't count. Dropbacks are pass attempts
    plus sacks (nflfastR's pass_attempt); QB hits include sacks; designed
    runs leave out kneels and scrambles (Opportunity % the ones gaining
    `OPPORTUNITY_RUN_YDS`+); power runs are the designed runs on
    3rd/4th and 1–2 (`POWER_DOWNS`, `POWER_MAX_TOGO`), a success when it
    gains a first down or scores without a lost fumble; snaps are pass, run
    and no-play rows, and the penalty rate counts the offense's own holding,
    false start and ineligible-downfield flags on them (`OL_PENALTY`)."""
    on_down = td["down"].notna()
    drop = on_down & (td["pass_attempt"].fillna(0) == 1) & (td["qb_spike"].fillna(0) == 0)
    sacks = drop & (td["sack"].fillna(0) == 1)
    hits = drop & ((td["qb_hit"].fillna(0) == 1) | sacks)
    desc = td["desc"].fillna("")
    run = _designed_runs(td)
    yds = td["yards_gained"]
    snaps = on_down & td["play_type"].isin(["pass", "run", "no_play"])
    flags = (snaps & (td["penalty"].fillna(0) == 1) & (td["penalty_team"] == td["posteam"])
             & desc.str.contains(OL_PENALTY))
    power = run & td["down"].isin(POWER_DOWNS) & (td["ydstogo"] <= POWER_MAX_TOGO)
    converted = (((td["first_down"].fillna(0) == 1) | (td["rush_touchdown"].fillna(0) == 1))
                 & (td["fumble_lost"].fillna(0) == 0))
    n_drop, n_run, n_snaps = int(drop.sum()), int(run.sum()), int(snaps.sum())
    n_power = int(power.sum())
    return {
        "Dropbacks":       n_drop,
        "Sack %":          _rate(sacks.sum(), n_drop),
        "QB Hit %":        _rate(hits.sum(), n_drop),
        "Designed Runs":   n_run,
        "Stuff %":         _rate((run & (yds <= STUFF_MAX_YDS)).sum(), n_run),
        "Opportunity %":   _rate((run & (yds >= OPPORTUNITY_RUN_YDS)).sum(), n_run),
        "Explosive Run %": _rate((run & (yds >= EXPLOSIVE_RUN_YDS)).sum(), n_run),
        "Power Runs":      n_power,
        "Power Success %": _rate((power & converted).sum(), n_power),
        "Snaps":           n_snaps,
        "OL Penalty %":    _rate(flags.sum(), n_snaps),
    }


def line_play_stats(revealed: pd.DataFrame, home: str, away: str,
                    drop: frozenset = frozenset()) -> pd.DataFrame:
    """Each offense's line play (`_line_stats`) as a transposed table: rows
    are `LINE_ROWS` (less any in `drop`), columns [away, home]. The other
    team's column is the same numbers from its defensive front's side."""
    df = pd.DataFrame(
        {team: _line_stats(revealed[revealed["posteam"] == team]) for team in [away, home]},
        index=pd.Index(LINE_ROWS, name="Stat"),
    )
    return df.drop(index=[r for r in df.index if r in drop])


def line_play_distributions(raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-stat line play distributions over every team-game in `raw`."""
    raw = raw[raw["posteam"].notna()]
    per_game = pd.DataFrame(
        [_line_stats(grp) for _, grp in raw.groupby(["game_id", "posteam"])]
    )
    if per_game.empty:
        return {}
    return {stat: np.sort(per_game[stat].dropna().values) for stat in per_game.columns}


# ---------- Tendencies ----------
# Where each offense runs and throws, from its own side (its left is the
# quarterback's left), as the play text says: NFL runs name a gap ('left
# tackle', 'up the middle'), passes a depth and side ('pass short right').
# College stat-crew text names a side for runs but no gap. Pass depth is
# measured in air yards (`PASS_BANDS`) where the data has them; live NFL games
# don't, so they fall back on the text's short/deep (`PASS_DEPTHS`).
RUN_GAPS = {("left", "end"): "LE", ("left", "tackle"): "LT", ("left", "guard"): "LG",
            ("middle", None): "Mid",
            ("right", "guard"): "RG", ("right", "tackle"): "RT", ("right", "end"): "RE"}
RUN_SIDES = {"left": "Left", "middle": "Middle", "right": "Right"}
PASS_DEPTHS = {"deep": "Deep", "short": "Short"}
# Air-yard bands, deepest first: (label, lowest, highest + 1).
PASS_BANDS = [("Deep 20+", 20, np.inf), ("Inter 10–19", 10, 20), ("Short 0–9", 0, 10),
              ("Behind LOS", -np.inf, 0)]
PASS_SIDES = RUN_SIDES
TENDENCY_DOWNS = {"All downs": (1, 4), "Early downs": (1, 2), "Late downs": (3, 4)}


def _tendency(plays: pd.DataFrame, labels: pd.Series, order: list) -> pd.DataFrame:
    """Plays, Share, Yds/Play, SR% and EPA/play per label, rows in `order`
    (a label with no plays has Plays 0 and the rest NaN)."""
    plays = plays.assign(_label=labels, _epa=plays["epa"].fillna(0)).dropna(subset=["_label"])
    g = plays.groupby("_label")
    n = g.size().reindex(order, fill_value=0)
    out = pd.DataFrame({
        "Plays": n,
        "Share": n / n.sum() if n.sum() else np.nan,
        "Yds/Play": g["yards_gained"].mean(),
        "SR%": g["_epa"].apply(lambda e: (e > 0).mean()),
        "EPA/play": g["_epa"].mean(),
    }, index=pd.Index(order))
    out["Plays"] = out["Plays"].astype(int)
    return out


def run_tendencies(pbp: pd.DataFrame, team: str | None = None, gaps: bool = True,
                   downs: tuple[int, int] = (1, 4)) -> pd.DataFrame:
    """`team`'s designed runs (every team's if None) on `downs`, by gap
    (`RUN_GAPS`) or, without `gaps`, by side (`RUN_SIDES`). Runs whose text
    names no direction are left out."""
    td = pbp if team is None else pbp[pbp["posteam"] == team]
    td = td[_designed_runs(td) & td["down"].between(*downs)]
    loc = td["run_location"]
    if gaps:
        gap = td["run_gap"].where(loc != "middle")
        labels = pd.Series([RUN_GAPS.get((l, None if pd.isna(g) else g)) for l, g in zip(loc, gap)],
                           index=td.index, dtype=object)
        return _tendency(td, labels, list(RUN_GAPS.values()))
    return _tendency(td, loc.map(RUN_SIDES), list(RUN_SIDES.values()))


def has_air_yards(pbp: pd.DataFrame) -> bool:
    """Whether `pbp`'s passes carry air yards: False only once passes have
    been thrown and none has them (a live NFL game)."""
    thrown = pbp[(pbp["pass_attempt"].fillna(0) == 1) & (pbp["sack"].fillna(0) == 0)
                 & pbp["pass_location"].notna()]
    return thrown.empty or bool(thrown["air_yards"].notna().any())


def pass_tendencies(pbp: pd.DataFrame, team: str | None = None,
                    downs: tuple[int, int] = (1, 4), air: bool = True) -> pd.DataFrame:
    """`team`'s passes thrown (no sacks or spikes; every team's if None) on
    `downs`, by depth × side: rows ("Deep 20+", "Left") … ("Behind LOS",
    "Right") by air yards (`PASS_BANDS`), or without `air` ("Deep", "Left") …
    ("Short", "Right") by the text's depth, with Cmp% and aDOT added. Passes
    whose text names no direction (college interceptions, for one) are left
    out, and by air yards so are those without any."""
    td = pbp if team is None else pbp[pbp["posteam"] == team]
    td = td[td["down"].between(*downs) & (td["pass_attempt"].fillna(0) == 1)
            & (td["sack"].fillna(0) == 0) & (td["qb_spike"].fillna(0) == 0)]
    side = td["pass_location"].map(PASS_SIDES)
    if air:
        depths = [b[0] for b in PASS_BANDS]
        depth = pd.Series(np.nan, index=td.index, dtype=object)
        for label, lo, hi in PASS_BANDS:
            depth = depth.mask((td["air_yards"] >= lo) & (td["air_yards"] < hi), label)
    else:
        depths = list(PASS_DEPTHS.values())
        depth = td["pass_length"].map(PASS_DEPTHS)
    labels = depth + " " + side
    order = [(d, s) for d in depths for s in PASS_SIDES.values()]
    out = _tendency(td, labels, [f"{d} {s}" for d, s in order])
    g = td.assign(_label=labels).dropna(subset=["_label"]).groupby("_label")
    out["Cmp%"] = g["complete_pass"].mean()
    out["aDOT"] = g["air_yards"].mean()
    out.index = pd.MultiIndex.from_tuples(order, names=["Depth", "Side"])
    return out


def tendency_baselines(raw: pd.DataFrame, gaps: bool) -> dict[str, dict[str, pd.DataFrame]]:
    """League-wide tendencies over every play in `raw`, per `TENDENCY_DOWNS`
    option: what each team's split is compared against. Each holds "runs",
    and passes both by air yards ("air") and by the text's depth ("text")."""
    return {k: {"runs": run_tendencies(raw, gaps=gaps, downs=d),
                "air": pass_tendencies(raw, downs=d),
                "text": pass_tendencies(raw, downs=d, air=False)}
            for k, d in TENDENCY_DOWNS.items()}


SR_SITUATIONS = [
    ("Early · Short",  (1, 2), (1,  3)),
    ("Late · Short",   (3, 4), (1,  3)),
    ("Early · Medium", (1, 2), (4,  6)),
    ("Late · Medium",  (3, 4), (4,  6)),
    ("Early · Long",   (1, 2), (7, 99)),
    ("Late · Long",    (3, 4), (7, 99)),
]
# Subtotal rows: every distance, early downs vs late downs.
SR_SUBTOTALS = [
    ("Early · Total",  (1, 2), (0, 99)),
    ("Late · Total",   (3, 4), (0, 99)),
]


def situation_label(down, togo) -> str | None:
    """The `SR_SITUATIONS` row a down and distance fall in ("Early · Long"),
    or None (no down)."""
    if pd.isna(down) or pd.isna(togo):
        return None
    for label, downs, (d_min, d_max) in SR_SITUATIONS:
        if down in downs and d_min <= max(togo, 1) <= d_max:
            return label
    return None


SR_METRICS = ["Pass SR%", "Pass EPA/play", "Pass CPOE", "Rush SR%", "Rush EPA/play", "Rush RYOE"]


def _situation_row(plays: pd.DataFrame) -> dict[str, float]:
    """`SR_METRICS` for one team's plays in one situation: success rate (EPA
    > 0) and EPA/play on passes without spikes and runs without kneels, and
    the ones a penalty wiped out; CPOE on the passes and RYOE per designed
    run (`_cpoe()`, `_ryoe()`)."""
    null_pass, null_rush = nullified_snaps(plays)
    pass_plays = plays[((plays["pass_attempt"].fillna(0) == 1) & (plays["qb_spike"].fillna(0) == 0))
                       | null_pass]
    rush_plays = plays[((plays["rush_attempt"].fillna(0) == 1) & (plays["qb_kneel"].fillna(0) == 0))
                       | null_rush]

    def _sr(p) -> float:
        return float("nan") if p.empty else (p["epa"].fillna(0) > 0).mean() * 100

    def _epa_per_play(p) -> float:
        return float("nan") if p.empty else p["epa"].fillna(0).mean()

    return {
        "Pass SR%": _sr(pass_plays),
        "Pass EPA/play": _epa_per_play(pass_plays),
        "Pass CPOE": _cpoe(pass_plays),
        "Rush SR%": _sr(rush_plays),
        "Rush EPA/play": _epa_per_play(rush_plays),
        "Rush RYOE": _ryoe(rush_plays),
        "_pass": len(pass_plays),
        "_rush": len(rush_plays),
    }


def _situation_mask(plays: pd.DataFrame, downs, d_min, d_max) -> pd.Series:
    return plays["down"].isin(downs) & plays["ydstogo"].fillna(0).between(d_min, d_max)


def situational_success_rate(revealed: pd.DataFrame, home: str, away: str,
                             subtotals: bool = False) -> pd.DataFrame:
    """Success rate and EPA/play split by down group × distance × play type.
    With `subtotals`, the early-down and late-down totals (`SR_SUBTOTALS`)
    follow the situation rows."""
    return situational_table(revealed, [away, home], subtotals)


def situational_table(plays: pd.DataFrame, teams: list, subtotals: bool = False,
                      side: str = "posteam"):
    """`situational_success_rate` for any columns: `teams` are values of
    `side` (posteam, or defteam for what a defense allowed), and a team of
    None takes every play: the league over a season, labelled "League"."""
    situations = SR_SITUATIONS + (SR_SUBTOTALS if subtotals else [])
    rows = []
    counts: dict[tuple, dict[str, int]] = {}
    for label, downs, (d_min, d_max) in situations:
        sit_mask = _situation_mask(plays, downs, d_min, d_max)
        for team in teams:
            tm = plays[sit_mask & ((plays[side] == team) if team is not None
                                   else plays["posteam"].notna())]
            r = _situation_row(tm)
            name = "League" if team is None else team
            counts[(label, name)] = {"Pass": r.pop("_pass"), "Rush": r.pop("_rush")}
            rows.append({"Situation": label, "Team": name, **r})

    df = pd.DataFrame(rows)
    metrics = SR_METRICS
    pivot = df.pivot(index="Situation", columns="Team", values=metrics)
    pivot.columns = [f"{team} {stat}" for stat, team in pivot.columns]
    col_order = []
    for team in teams:
        for m in metrics:
            col_order.append(f"{'League' if team is None else team} {m}")
    pivot = pivot[[c for c in col_order if c in pivot.columns]]
    # pivot sorts the rows; keep the situations alphabetical, subtotals last.
    subtotal_labels = [lbl for lbl, _, _ in SR_SUBTOTALS]
    pivot = pivot.reindex(
        sorted(i for i in pivot.index if i not in subtotal_labels)
        + [lbl for lbl in subtotal_labels if lbl in pivot.index]
    )
    pivot.index.name = "Situation"
    return pivot, counts


def situational_distributions(raw: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per-situation metric distributions over every team-game in `raw`."""
    raw = raw[raw["posteam"].notna()]
    result: dict[str, dict[str, np.ndarray]] = {}
    for label, downs, (d_min, d_max) in SR_SITUATIONS + SR_SUBTOTALS:
        sit = raw[_situation_mask(raw, downs, d_min, d_max)]
        rows = [_situation_row(grp) for _, grp in sit.groupby(["game_id", "posteam"])]
        if not rows:
            result[label] = {}
            continue
        per_game = pd.DataFrame(rows)
        result[label] = {
            m: np.sort(per_game[m].dropna().values) for m in SR_METRICS
        }
    return result


# ---------- Run/pass mix ----------
# How far each offense's pass/run choices were from the best mix, cell by
# cell of `SR_SITUATIONS` (the Situations tab's down group × distance).
# - EPA of a pass and of a run in the cell: the league's usual value (the
#   mean team-game EPA/play of the baseline, `situational_baselines()`) shrunk
#   toward this game's own by plays: (n·game + MIX_PRIOR_PLAYS·league) /
#   (n + MIX_PRIOR_PLAYS). Early on it's the league's; as the game goes on,
#   the team's own.
# - Usual pass rate p0: the pass-rate model (`pass_rate()`: down, distance,
#   margin, clock, field zone) averaged over the team's own calls in the cell,
#   so a team trailing late is expected to throw.
# - Variety: a mix's value is p·EPA_pass + (1 − p)·EPA_run − λ·(p − p0)²: the
#   further a mix strays from what defenses expect, the more they key on it
#   (λ = MIX_PREDICTABILITY). Its best is p* = p0 + (EPA_pass − EPA_run)/(2λ),
#   kept within MIX_BOUNDS (never a one-dimensional attack), and a mix p costs
#   λ·(p − p*)² per call.
# - Noise: even a team mixing at exactly p* lands off it by chance over n
#   calls (variance p*(1 − p*)/n), so EPA lost counts only the deviation beyond
#   that: n·λ·max(0, (p − p*)² − p*(1 − p*)/n).
# - Game state: EPA counts a play's yards and downs, not the clock or what
#   the score needs, so the EPA edge only applies while the game is open.
#   Each call gets a weight w (`mix_state_weight()`): 1 with the offense's win
#   probability within MIX_OPEN_WP, falling to 0 at MIX_DECIDED_WP (garbage
#   time: prevent defenses, kneel-downs in all but name), times
#   MIX_CLOCK_WEIGHT in the clock phases where time and timeouts drive the call
#   (the last 2:00 of a half, the 4th's last 5:00). A call's best is
#   p0 + w·(EPA_pass − EPA_run)/(2λ): with the game decided, or the clock
#   deciding, it's the usual call for that score and time, which the pass-rate
#   model already knows (a leader runs, a trailer throws). The game's own
#   snaps count toward the blended EPA by the same weight, so garbage-time
#   yards don't move it.
# λ is a modelling choice, not fitted: an EPA/play gap of 0.10 moves the best
# mix 10 points.
MIX_PREDICTABILITY = 0.5
MIX_OPEN_WP = 0.20           # weight 1 while the offense's WP is within 20-80%
MIX_DECIDED_WP = 0.05        # weight 0 under 5% or over 95%
# `PASS_PHASES` index → weight: the last 2:00 of the 1st half, 4th 5:00-2:00,
# the 4th's last 2:00 (overtime maps to the last two).
MIX_CLOCK_WEIGHT = {1: 0.5, 5: 0.5, 6: 0.25}
MIX_PRIOR_PLAYS = 20
MIX_BOUNDS = (0.15, 0.85)
# "Balanced" while the gap is within what chance gives a team mixing at p*
# over that many calls: |p − p*| < MIX_EVEN_Z standard errors (90%, two-sided).
MIX_EVEN_Z = 1.64
MIX_TOTAL = "All downs"
MIX_COLS = ["Calls", "Open %", "Pass %", "Usual %", "Best %", "Pass EPA", "Run EPA", "EPA lost", "Call"]


def _phase(plays: pd.DataFrame) -> pd.Series:
    """Each row's `PASS_PHASES` index, as `pass_calls()` bins it."""
    gsr = plays["game_seconds_remaining"]
    half = gsr.where(plays["qtr"] > 2, gsr - 1800)
    return pd.Series([pass_phase(q, h) for q, h in zip(plays["qtr"], half)], index=plays.index)


def mix_state_weight(plays: pd.DataFrame) -> pd.Series:
    """How much each row's game state leaves the call to EPA (0-1): the
    offense's win probability (1 within `MIX_OPEN_WP` of a toss-up's band,
    0 past `MIX_DECIDED_WP`, linear between; 1 where there's no WP) times
    `MIX_CLOCK_WEIGHT` for its clock phase."""
    if plays.empty:
        return pd.Series(dtype=float, index=plays.index)
    wp = offense_wp(plays) if "home_wp" in plays.columns else pd.Series(np.nan, index=plays.index)
    edge = np.minimum(wp, 1 - wp)
    w_wp = ((edge - MIX_DECIDED_WP) / (MIX_OPEN_WP - MIX_DECIDED_WP)).clip(0, 1).fillna(1.0)
    w_clock = _phase(plays).map(MIX_CLOCK_WEIGHT).fillna(1.0)
    return (w_wp * w_clock).astype(float)


def _mix_snaps(plays: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(passes, runs) as `_situation_row()` counts them: no spikes or kneels,
    the snaps a penalty wiped out included."""
    null_pass, null_rush = nullified_snaps(plays)
    passes = ((plays["pass_attempt"].fillna(0) == 1) & (plays["qb_spike"].fillna(0) == 0)) | null_pass
    runs = ((plays["rush_attempt"].fillna(0) == 1) & (plays["qb_kneel"].fillna(0) == 0)) | null_rush
    return passes, runs


def _mix_calls(plays: pd.DataFrame, rates: pd.DataFrame | None) -> pd.DataFrame:
    """`plays`' pass/run calls on downs (`pass_calls()`: no kneels or spikes,
    scrambles count as runs) with their situation, offense and the pass-rate
    model's `usual` rate (NaN without a model)."""
    calls = pass_calls(plays)
    calls["posteam"] = plays.loc[calls.index, "posteam"]
    calls["situation"] = [situation_label(d, t) for d, t in
                          zip(plays.loc[calls.index, "down"], plays.loc[calls.index, "ydstogo"])]
    calls["w"] = mix_state_weight(plays).loc[calls.index] if len(calls) else []
    if rates is not None and not rates.empty and len(calls):
        r = calls.reset_index().merge(rates[[*PASS_KEYS, "rate"]], on=PASS_KEYS, how="left")
        calls["usual"] = r.set_index("index")["rate"]
    else:
        calls["usual"] = np.nan
    return calls


def _usual_epa(baselines: dict | None, label: str, metric: str) -> float:
    vals = (baselines or {}).get(label, {}).get(metric)
    return float(np.mean(vals)) if vals is not None and len(vals) else 0.0


def _blend(epa: pd.Series, w: pd.Series, prior: float) -> float:
    """`prior` shrunk toward the snaps' EPA weighted by game state `w`:
    (Σw·epa + MIX_PRIOR_PLAYS·prior) / (Σw + MIX_PRIOR_PLAYS)."""
    return float(((epa.fillna(0) * w).sum() + MIX_PRIOR_PLAYS * prior) / (w.sum() + MIX_PRIOR_PLAYS))


def mix_verdict(pass_rate_: float, best: float, calls: int, var: float | None = None) -> str:
    """"Balanced" while `pass_rate_` is within `MIX_EVEN_Z` standard errors of
    `best` over `calls` (`var`: the variance of a mix at best, if the calls'
    bests differ), else which way the offense should have leaned."""
    if pd.isna(pass_rate_) or not calls:
        return "Balanced"
    se = np.sqrt(max(var if var is not None else best * (1 - best) / calls, 1e-9))
    if abs(pass_rate_ - best) < MIX_EVEN_Z * se:
        return "Balanced"
    return "Pass more" if pass_rate_ < best else "Run more"


def play_mix(plays: pd.DataFrame, team: str, baselines: dict | None,
             rates: pd.DataFrame | None) -> pd.DataFrame:
    """One offense's run/pass mix per `SR_SITUATIONS` cell it called a play in,
    then `MIX_TOTAL` (calls summed, rates weighted by calls): `MIX_COLS`.
    `plays` must be whole games in order up to some play (`revealed`);
    `baselines` are `situational_baselines()`, `rates` the pass-rate table."""
    calls = _mix_calls(plays, rates)
    calls = calls[calls["posteam"] == team]
    own = plays[plays["posteam"] == team]
    own_w = mix_state_weight(own)
    passes, runs = _mix_snaps(own)
    rows, var = {}, {}
    for label, downs, (d_min, d_max) in SR_SITUATIONS:
        c = calls[calls["situation"] == label]
        n = len(c)
        if not n:
            continue
        cell = _situation_mask(own, downs, d_min, d_max)
        a_pass = _blend(own.loc[cell & passes, "epa"], own_w[cell & passes],
                        _usual_epa(baselines, label, "Pass EPA/play"))
        a_run = _blend(own.loc[cell & runs, "epa"], own_w[cell & runs],
                       _usual_epa(baselines, label, "Rush EPA/play"))
        p = float(c["pass"].mean())
        usual = c["usual"].fillna(0.5)
        # Each call's best: the usual call for its score and clock, moved by
        # the EPA edge as far as the game state leaves it to EPA.
        best_i = np.clip(usual + c["w"] * (a_pass - a_run) / (2 * MIX_PREDICTABILITY), *MIX_BOUNDS)
        best = float(best_i.mean())
        var[label] = float((best_i * (1 - best_i)).sum() / n ** 2)
        excess = max(0.0, (p - best) ** 2 - var[label])
        lost = n * MIX_PREDICTABILITY * excess
        rows[label] = {"Calls": n, "Open %": float(c["w"].mean()), "Pass %": p,
                       "Usual %": float(usual.mean()), "Best %": best,
                       "Pass EPA": a_pass, "Run EPA": a_run, "EPA lost": lost,
                       "Call": mix_verdict(p, best, n, var[label])}
    df = pd.DataFrame.from_dict(rows, orient="index", columns=MIX_COLS)
    df.index.name = "Situation"
    if df.empty:
        return df
    w = df["Calls"]
    tot = {"Calls": int(w.sum()), "EPA lost": float(df["EPA lost"].sum())}
    for col in ("Open %", "Pass %", "Usual %", "Best %", "Pass EPA", "Run EPA"):
        tot[col] = float((df[col] * w).sum() / w.sum())
    tot_var = sum(var[k] * df.at[k, "Calls"] ** 2 for k in var) / tot["Calls"] ** 2
    tot["Call"] = mix_verdict(tot["Pass %"], tot["Best %"], tot["Calls"], tot_var)
    df.loc[MIX_TOTAL] = pd.Series(tot)
    return df.astype({"Calls": int})


def whole_team_games(plays: pd.DataFrame, team: str, venue: str | None = None) -> pd.DataFrame:
    """The whole games `team` played in `plays`, or only its home or away
    ones (`venue`: a `VENUES` value)."""
    mine = (plays["home_team"] == team) | (plays["away_team"] == team)
    if venue:
        mine &= plays[venue] == team
    return plays[mine]


MIX_GAME_COLS = ["Wk", "Opp", "Result", "Calls", "Open %", "Pass %", "Usual %", "Best %",
                 "EPA lost", "Call"]


def season_play_mix(plays: pd.DataFrame, team: str, baselines: dict | None,
                    rates: pd.DataFrame | None, venue: str | None = None
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A team's run/pass mix over a season (`play_mix()` over its whole games
    in `plays`: the season's own EPA soon outweighs the league's) and game by
    game (`MIX_GAME_COLS`: each game's `MIX_TOTAL` row as the replay shows it
    at the final whistle). `plays` must hold whole games in order."""
    games = whole_team_games(plays, team, venue)
    season = play_mix(games, team, baselines, rates)
    rows = []
    for gid, g in games.groupby("game_id", sort=False):
        mix = play_mix(g, team, baselines, rates)
        if mix.empty:
            continue
        r = g.iloc[-1]
        home = r["home_team"] == team
        own, opp = ((r["total_home_score"], r["total_away_score"]) if home
                    else (r["total_away_score"], r["total_home_score"]))
        res = "W" if own > opp else "L" if own < opp else "T"
        tot = mix.loc[MIX_TOTAL]
        rows.append({"Wk": f"{int(r['week'])}{' (post)' if r.get('postseason') else ''}",
                     "Opp": f"{'vs' if home else '@'} {r['away_team'] if home else r['home_team']}",
                     "Result": f"{res} {int(own)}-{int(opp)}",
                     **{c: tot[c] for c in MIX_GAME_COLS[3:]}})
    by_game = pd.DataFrame(rows, columns=MIX_GAME_COLS)
    return season, by_game.astype({"Calls": int}) if len(by_game) else by_game


def league_play_mix(plays: pd.DataFrame, teams: list, baselines: dict | None,
                    rates: pd.DataFrame | None) -> pd.DataFrame:
    """Every team's season `MIX_TOTAL` row plus EPA lost per 100 calls, fewest
    lost first (the Season stats page's "Every team")."""
    rows = {}
    for team in teams:
        mix = play_mix(whole_team_games(plays, team), team, baselines, rates)
        if not mix.empty:
            rows[team] = mix.loc[MIX_TOTAL]
    df = pd.DataFrame.from_dict(rows, orient="index", columns=MIX_COLS)
    if df.empty:
        return df
    df.insert(df.columns.get_loc("Call"), "Lost/100",
              100 * df["EPA lost"].astype(float) / df["Calls"].astype(float))
    df.index.name = "Team"
    return df.sort_values("Lost/100").astype({"Calls": int})


def play_mix_summary(plays: pd.DataFrame, teams: list, baselines: dict | None,
                     rates: pd.DataFrame | None) -> pd.DataFrame:
    """Each team's `MIX_TOTAL` row of `play_mix()`, stats as rows and teams as
    columns (the Game area's compact table); a team with no calls yet is left
    out."""
    cols = {}
    for team in teams:
        mix = play_mix(plays, team, baselines, rates)
        if not mix.empty:
            cols[team] = mix.loc[MIX_TOTAL, ["Pass %", "Best %", "EPA lost", "Call"]]
    return pd.DataFrame(cols).rename_axis("Stat")


# ---------- Series success ----------
# A series starts on a 1st down and runs to the next 1st down or the end of
# the drive; it converts if it earns a new first down or a touchdown. Series
# Conversion Rate (SCR) is the share that convert, over every series and by
# the series' first snap (a nullified pass or run counts as what it was;
# pre-snap flags are skipped). Series opened by a kneel are left out.
SERIES_ROWS = {"All series": None, "Started with rush": "Rush", "Started with pass": "Pass"}
_SERIES_COLS = ["game_id", "posteam", "defteam", "start", "converted"]


def _snap_kind(plays: pd.DataFrame) -> pd.Series:
    """"Pass", "Rush", "Kneel" or None per row; a penalty-nullified snap
    counts as the pass or run it was."""
    null_pass, null_rush = nullified_snaps(plays)
    kneel = plays["qb_kneel"].fillna(0) == 1
    is_pass = (plays["pass_attempt"].fillna(0) == 1) | null_pass
    is_rush = ((plays["rush_attempt"].fillna(0) == 1) | null_rush) & ~kneel
    return pd.Series(np.select([is_pass, is_rush, kneel], ["Pass", "Rush", "Kneel"], None),
                     index=plays.index)


def series_list(plays: pd.DataFrame) -> pd.DataFrame:
    """One row per series in `plays` (`_SERIES_COLS`). The last series is left
    out while it's still going: not converted, its drive still the last row's,
    and no punt, field goal, turnover or 4th-down snap ending it."""
    d = plays[plays["down"].notna() & plays["posteam"].notna()]
    if d.empty:
        return pd.DataFrame(columns=_SERIES_COLS)
    game = d["game_id"].astype(str) if "game_id" in d.columns else pd.Series("", index=d.index)
    key = game + "|" + d["drive"].astype(str) + "|" + d["posteam"].astype(str)
    new_drive = key != key.shift()
    prev_first = d["first_down"].fillna(0).shift().eq(1)
    # A 1st down after a 2nd–4th down opens a series too, should a feed miss
    # the first_down flag; a 1st & 15 after a flag doesn't.
    prev_later = d["down"].shift().isin([2, 3, 4]) & (d["down"] == 1)
    sid = (new_drive | prev_first | prev_later).cumsum()
    # The offense's own touchdown: no return of a turnover or a kick.
    own_td = ((d["touchdown"].fillna(0) == 1) & d["play_type"].isin(["pass", "run"])
              & (d["interception"].fillna(0) == 0) & (d["fumble_lost"].fillna(0) == 0))
    terminal = (d["play_type"].isin(["punt", "field_goal"])
                | (d["interception"].fillna(0) == 1) | (d["fumble_lost"].fillna(0) == 1)
                | ((d["down"] == 4) & d["play_type"].isin(["pass", "run"])))
    s = pd.DataFrame({"game_id": game, "posteam": d["posteam"], "defteam": d.get("defteam"), "sid": sid, "key": key,
                      "kind": _snap_kind(d),
                      "conv": (d["first_down"].fillna(0) == 1) | own_td,
                      "terminal": terminal})
    out = s.groupby("sid", sort=True).agg(
        game_id=("game_id", "first"), posteam=("posteam", "first"),
        defteam=("defteam", "first"), key=("key", "first"),
        start=("kind", "first"),  # first non-null: pre-snap flags have no kind
        converted=("conv", "any"), ended=("terminal", "any"))
    last = out.iloc[-1]
    last_row = plays.iloc[-1]
    last_key = (str(last_row.get("game_id", "")) if "game_id" in plays.columns else "") \
        + "|" + str(last_row["drive"]) + "|" + str(last_row["posteam"])
    if not last["converted"] and not last["ended"] and last["key"] == last_key:
        out = out.iloc[:-1]
    out = out[out["start"].isin(["Pass", "Rush"])]
    return out[_SERIES_COLS].reset_index(drop=True)


def series_success(plays: pd.DataFrame, teams: list, side: str = "posteam") -> pd.DataFrame:
    """SCR per `SERIES_ROWS` row for each team in `teams` (`side` posteam:
    its offense; defteam: what its defense allowed): columns "{team} #"
    (series) and "{team} SCR" (a 0–1 rate)."""
    s = series_list(plays)
    cols = {}
    for team in teams:
        ts = s[s[side] == team]
        n, rate = [], []
        for start in SERIES_ROWS.values():
            sel = ts if start is None else ts[ts["start"] == start]
            n.append(len(sel))
            rate.append(sel["converted"].mean() if len(sel) else float("nan"))
        cols[f"{team} #"] = n
        cols[f"{team} SCR"] = rate
    return pd.DataFrame(cols, index=list(SERIES_ROWS))


def series_distributions(raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """SCR per `SERIES_ROWS` row over every team-game in `raw`, sorted."""
    s = series_list(raw)
    out = {}
    for label, start in SERIES_ROWS.items():
        sel = s if start is None else s[s["start"] == start]
        out[label] = np.sort(sel.groupby(["game_id", "posteam"])["converted"].mean().values)
    return out


# ---------- Play-type splits ----------
# EPA/play, success rate, first-down rate and snaps by play type and down
# group. EPA and SR count the snaps a penalty wiped out, as Situational
# success does; 1st% is over real plays only. No kneels or spikes.
PLAY_SPLITS = [
    ("All plays",   (1, 4), None),
    ("Rush",        (1, 4), "Rush"),
    ("Pass",        (1, 4), "Pass"),
    ("Early downs", (1, 2), None),
    ("Early rush",  (1, 2), "Rush"),
    ("Early pass",  (1, 2), "Pass"),
    ("Late downs",  (3, 4), None),
    ("Late rush",   (3, 4), "Rush"),
    ("Late pass",   (3, 4), "Pass"),
]
PLAY_SPLIT_GROUPS = ["All plays", "Early downs", "Late downs"]
PLAY_SPLIT_METRICS = ["EPA/play", "SR", "1st%", "Plays"]


def _split_snaps(plays: pd.DataFrame) -> pd.DataFrame:
    """The snaps `play_splits()` counts: kind, down, EPA, success and the
    first-down flag (NaN on nullified snaps)."""
    kind = _snap_kind(plays)
    spike = plays["qb_spike"].fillna(0) == 1
    keep = kind.isin(["Pass", "Rush"]) & ~spike & plays["down"].between(1, 4)
    p = plays[keep]
    null_pass, null_rush = nullified_snaps(p)
    epa = p["epa"].fillna(0)
    return pd.DataFrame({
        "game_id": p["game_id"] if "game_id" in p.columns else "",
        "posteam": p["posteam"], "defteam": p.get("defteam"),
        "kind": kind[keep], "down": p["down"], "epa": epa, "success": (epa > 0) * 100.0,
        "first": (p["first_down"].fillna(0) * 100.0).where(~(null_pass | null_rush)),
    }, index=p.index)


def _split_mask(snaps: pd.DataFrame, downs, kind) -> pd.Series:
    m = snaps["down"].between(*downs)
    return m if kind is None else m & (snaps["kind"] == kind)


def play_splits(plays: pd.DataFrame, team: str, side: str = "posteam") -> pd.DataFrame:
    """`PLAY_SPLIT_METRICS` per `PLAY_SPLITS` row for one team's offense
    (or, with side="defteam", what its defense allowed)."""
    s = _split_snaps(plays)
    s = s[s[side] == team]
    rows = {}
    for label, downs, kind in PLAY_SPLITS:
        sel = s[_split_mask(s, downs, kind)]
        rows[label] = {"EPA/play": sel["epa"].mean(), "SR": sel["success"].mean(),
                       "1st%": sel["first"].mean(), "Plays": len(sel)}
    return pd.DataFrame.from_dict(rows, orient="index")[PLAY_SPLIT_METRICS]


def play_split_distributions(raw: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per `PLAY_SPLITS` row, each rate's sorted values over every team-game
    in `raw`."""
    s = _split_snaps(raw[raw["posteam"].notna()])
    out = {}
    for label, downs, kind in PLAY_SPLITS:
        g = s[_split_mask(s, downs, kind)].groupby(["game_id", "posteam"])
        out[label] = {"EPA/play": np.sort(g["epa"].mean().values),
                      "SR": np.sort(g["success"].mean().values),
                      "1st%": np.sort(g["first"].mean().dropna().values)}
    return out


# ---------- Player leaders ----------
PLAYER_NAME_COL = {"passing": "passer_player_name", "rushing": "rusher_player_name",
                   "receiving": "receiver_player_name"}
# The per-play averages and ratios in each leaders table, colored by
# percentile; the rest are counts.
PLAYER_RATE_COLS = {"passing": ["SR%", "aDOT", "EPA/play"],
                    "rushing": ["SR%", "EPA/play"],
                    "receiving": ["aDOT", "EPA/play"]}
# The volume column (one per play) and the minimum a player-game needs to go
# in the baseline and to be colored: a rate over a couple of plays says little.
PLAYER_VOLUME_COL = {"passing": "Att", "rushing": "Att", "receiving": "Tgt"}
PLAYER_MIN_PLAYS = {"passing": 10, "rushing": 5, "receiving": 3}
# A passer's scrambles, beside his dropbacks (they count as his carries in the
# rushing table): how many, and their success rate and EPA/play. A game has
# only a few, so the rates are colored over a season only, from
# `SCRAMBLE_MIN_PLAYS` scrambles. Leagues and seasons whose text doesn't mark
# them drop the columns (`League.missing_stats`).
SCRAMBLE_RATE_COLS = ["Scr SR%", "Scr EPA/play"]
SCRAMBLE_COLS = ["Scr", *SCRAMBLE_RATE_COLS]
SCRAMBLE_MIN_PLAYS = 10
SCRAMBLE_FIRST_SEASON = 2006


def _scramble_stats(td: pd.DataFrame) -> pd.DataFrame:
    """`SCRAMBLE_COLS` per player over one offense's plays, from the carries
    `_player_plays` credits (ones a penalty wiped out add to the rates only)."""
    runs = _player_plays(td, "rushing")
    runs = runs[scrambles(runs)]
    g = runs.assign(_n=(runs["play_type"] != "no_play").astype(int),
                    _success=(runs["epa"].fillna(0) > 0) * 100.0).groupby("rusher_player_name")
    return pd.DataFrame({"Scr": g["_n"].sum(), "Scr SR%": g["_success"].mean().round(1),
                         "Scr EPA/play": g["epa"].mean().round(2)})


def _player_plays(td: pd.DataFrame, kind: str) -> pd.DataFrame:
    """The plays a `kind` leaders table credits to a player: dropbacks (sacks
    included) without spikes, carries without kneels, or targets, and the
    ones a penalty wiped out, which add to his EPA and success rate only
    (their `_REAL_PLAY_COLS` are blanked)."""
    no_spike = td["qb_spike"].fillna(0) == 0
    null_pass, null_rush = nullified_snaps(td)
    if kind == "passing":
        real = (td["pass_attempt"] == 1) & no_spike
        null = null_pass
    elif kind == "rushing":
        real = (td["rush_attempt"] == 1) & (td["qb_kneel"].fillna(0) == 0)
        null = null_rush
    else:
        real = td["receiver_player_name"].notna() & (td["pass_attempt"].fillna(0) == 1) & no_spike
        null = null_pass & td["receiver_player_name"].notna()
    out = td[real | null]
    if null.any():
        out = out.copy()
        out.loc[null[out.index], [c for c in _REAL_PLAY_COLS if c in out.columns]] = np.nan
    return out


def top_players(revealed: pd.DataFrame, team: str, kind: str, n: int = 3,
                drop: frozenset = frozenset()) -> pd.DataFrame:
    """Leaders for a team so far. `drop` names columns the data source doesn't
    have (they'd only ever read 0)."""
    td = revealed[revealed["posteam"] == team]
    if kind == "passing":
        pass_td = _player_plays(td, kind).copy()
        if pass_td.empty:
            return pd.DataFrame()
        pass_td["_success"] = (pass_td["epa"].fillna(0) > 0).astype(int)
        sr = pass_td.groupby("passer_player_name")["_success"].mean().rename("SR%")
        g = pass_td.groupby("passer_player_name", as_index=False).agg(
            Att=("pass_attempt", "sum"), Yds=("passing_yards", "sum"),
            TD=("pass_touchdown", "sum"), INT=("interception", "sum"),
            aDOT=("air_yards", "mean"), Sacks=("sack", "sum"), Hits=("qb_hit", "sum"),
            _epa=("epa", "sum"), _plays=("epa", "count"))
        g = g.rename(columns={"passer_player_name": "Player"})
        g = g.join(sr, on="Player")
        g["aDOT"] = g["aDOT"].round(1)
        g["SR%"] = (g["SR%"] * 100).round(1)
    elif kind == "rushing":
        rush_td = _player_plays(td, kind).copy()
        if rush_td.empty:
            return pd.DataFrame()
        rush_td["_success"] = (rush_td["epa"].fillna(0) > 0).astype(int)
        rush_td["_stuffed"] = ((rush_td["yards_gained"].fillna(0) <= 0)
                               & (rush_td["rush_attempt"] == 1)).astype(int)
        sr = rush_td.groupby("rusher_player_name")["_success"].mean().rename("SR%")
        g = rush_td.groupby("rusher_player_name", as_index=False).agg(
            Att=("rush_attempt", "sum"), Yds=("rushing_yards", "sum"),
            TD=("rush_touchdown", "sum"), Stuffed=("_stuffed", "sum"),
            _epa=("epa", "sum"), _plays=("epa", "count"))
        g = g.rename(columns={"rusher_player_name": "Player"})
        g = g.join(sr, on="Player")
        g["SR%"] = (g["SR%"] * 100).round(1)
    else:  # receiving
        recv_td = _player_plays(td, kind).copy()
        if recv_td.empty:
            return pd.DataFrame()
        recv_td["_exp"] = (
            (recv_td["complete_pass"].fillna(0) == 1)
            & (recv_td["receiving_yards"].fillna(0) >= 20)
        ).astype(int)
        g = recv_td.groupby("receiver_player_name", as_index=False).agg(
            Tgt=("pass_attempt", "sum"),
            Rec=("complete_pass", "sum"),
            Yds=("receiving_yards", "sum"),
            YAC=("yards_after_catch", "sum"),
            aDOT=("air_yards", "mean"),
            TD=("pass_touchdown", "sum"),
            Exp=("_exp", "sum"),
            _epa=("epa", "sum"), _plays=("epa", "count"))
        g["Yds"] = g["Yds"].fillna(0)
        g["YAC"] = g["YAC"].fillna(0)
        g["aDOT"] = g["aDOT"].round(1)
        g = g.rename(columns={"receiver_player_name": "Player"})
    g = g.dropna(subset=["Player"])
    int_cols = [c for c in g.select_dtypes("number").columns if c not in ("_epa", "_plays", "aDOT", "EPA/play", "SR%")]
    g[int_cols] = g[int_cols].astype(int)
    g["EPA/play"] = (g["_epa"] / g["_plays"]).round(2)
    g["Total EPA"] = g["_epa"].round(1)
    if kind == "passing" and not drop.issuperset(SCRAMBLE_COLS):
        g = g.join(_scramble_stats(td), on="Player")
        g["Scr"] = g["Scr"].fillna(0).astype(int)
    g = g.drop(columns=["_epa", "_plays", *[c for c in drop if c in g.columns]])
    return g.sort_values("Yds", ascending=False).head(n)


def player_distributions(raw: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per-kind distributions of the leaders tables' rates (`PLAYER_RATE_COLS`)
    over every player-game in `raw` with at least `PLAYER_MIN_PLAYS` plays,
    computed as `top_players` does, sorted ascending."""
    raw = raw[raw["posteam"].notna()]
    out = {}
    for kind, name in PLAYER_NAME_COL.items():
        plays = _player_plays(raw, kind)
        plays = plays.assign(_success=(plays["epa"].fillna(0) > 0) * 100.0)
        g = plays.groupby(["game_id", name]).agg(
            _n=("epa", "size"), **{"SR%": ("_success", "mean"),
                                   "aDOT": ("air_yards", "mean"),
                                   "EPA/play": ("epa", "mean")})
        g = g[g["_n"] >= PLAYER_MIN_PLAYS[kind]]
        out[kind] = {stat: np.sort(g[stat].dropna().values) for stat in PLAYER_RATE_COLS[kind]}
    return out

def top_defenders(revealed: pd.DataFrame, team: str, n: int = 5,
                  drop: frozenset = frozenset()) -> pd.DataFrame:
    """Defensive leaders for a team: tackles, sacks, QB hits, hurries, TFLs,
    INTs, PDs, FFs. `drop` names columns the data source doesn't have (nflfastR
    has no hurries; the college feed has no QB hits)."""
    _ST_TYPES = {"kickoff", "punt", "field_goal", "extra_point", "no_play"}
    td = revealed[
        (revealed["defteam"] == team)
        & (~revealed["play_type"].isin(_ST_TYPES))
    ]
    if td.empty:
        return pd.DataFrame()

    def _count(cols: list[str], weight: float = 1.0) -> pd.Series:
        frames = []
        for col in cols:
            if col in td.columns:
                s = td[col].dropna()
                frames.append(s)
        if not frames:
            return pd.Series(dtype=float)
        stacked = pd.concat(frames)
        return (stacked.value_counts() * weight).rename("v")

    # Total tackles as the NFL and NCAA count them: solo + assists, each
    # assist a full tackle for every player in on it.
    solo   = _count(["solo_tackle_1_player_name", "solo_tackle_2_player_name"], 1.0)
    assist = _count([
        "assist_tackle_1_player_name", "assist_tackle_2_player_name",
        "assist_tackle_3_player_name", "assist_tackle_4_player_name",
    ], 1.0)
    tackles = solo.add(assist, fill_value=0).rename("Tackles")

    sacks = _count(["sack_player_name"], 1.0).add(
        _count(["half_sack_1_player_name", "half_sack_2_player_name"], 0.5), fill_value=0
    ).rename("Sacks")

    qb_hits = _count(["qb_hit_1_player_name", "qb_hit_2_player_name"]).rename("QB Hits")
    hurries = _count(["qb_hurry_1_player_name", "qb_hurry_2_player_name",
                      "qb_hurry_3_player_name"]).rename("Hurries")
    tfls    = _count(["tackle_for_loss_1_player_name", "tackle_for_loss_2_player_name"]).add(
        _count(["half_tfl_1_player_name", "half_tfl_2_player_name"], 0.5), fill_value=0
    ).rename("TFL")
    ints    = _count(["interception_player_name"]).rename("INT")
    pds     = _count(["pass_defense_1_player_name", "pass_defense_2_player_name"]).rename("PD")
    ffs     = _count(["forced_fumble_player_1_player_name", "forced_fumble_player_2_player_name"]).rename("FF")

    g = pd.concat([tackles, sacks, qb_hits, hurries, tfls, ints, pds, ffs], axis=1).fillna(0)
    g.index.name = "Player"
    g = g.reset_index()
    g = g[g["Player"].notna()]

    for col in ["Tackles", "QB Hits", "Hurries", "TFL", "INT", "PD", "FF"]:
        if col in g.columns:
            g[col] = g[col].round(1)
    if "Sacks" in g.columns:
        g["Sacks"] = g["Sacks"].round(1)

    # weight sacks/INTs heavily so impact players surface even with low tackle counts
    g["_sort"] = (
        g.get("Tackles", 0) + g.get("Sacks", 0) * 3
        + g.get("INT", 0) * 2 + g.get("TFL", 0) + g.get("QB Hits", 0) * 0.5
        + g.get("Hurries", 0) * 0.5
        + g.get("PD", 0) * 0.5 + g.get("FF", 0) * 1.5
    )
    g = g.drop(columns=[c for c in drop if c in g.columns])
    return g.sort_values("_sort", ascending=False).drop(columns=["_sort"]).head(n)


# ---------- Middle 8 ----------
# Bill Connelly's middle eight: the last four minutes of the 1st half and the
# first four of the 2nd, where a score before the half and the 2nd half's
# opening possession can make for two scores in a row.
MIDDLE8_SECS = 240
MIDDLE8_ROWS = ["Points", "Drives", "Plays", "EPA/play", "SR", "Yds/Play", "Turnovers"]


def middle8_mask(df: pd.DataFrame) -> pd.Series:
    """The rows in the middle eight, by the clock before the play: the 2nd
    quarter's last `MIDDLE8_SECS` and the 3rd's first."""
    gsr = pd.to_numeric(df["game_seconds_remaining"], errors="coerce")
    q = df["qtr"]
    return (((q == 2) & (gsr <= 1800 + MIDDLE8_SECS))
            | ((q == 3) & (gsr >= 1800 - MIDDLE8_SECS))).fillna(False)


def play_points(pbp: pd.DataFrame) -> pd.DataFrame:
    """Points each side scored on each row (`_home_pts`, `_away_pts`): its
    totals less the previous row's within its game (the totals are after
    the play). `pbp` must hold whole games, in order: taken before a
    situation filter drops rows, as `pre_play_margin` is."""
    g = pbp["game_id"]
    sc = pbp[["total_home_score", "total_away_score"]].apply(pd.to_numeric, errors="coerce")
    sc = sc.groupby(g).ffill().fillna(0.0)
    d = (sc - sc.groupby(g).shift().fillna(0.0)).clip(lower=0)
    return pd.DataFrame({"_home_pts": d["total_home_score"], "_away_pts": d["total_away_score"]},
                        index=pbp.index)


def middle8_status(revealed: pd.DataFrame) -> str:
    """Where the cursor is against the window: "before", "in" or "after"."""
    if revealed.empty:
        return "before"
    last = revealed.iloc[-1]
    gsr, q = last.get("game_seconds_remaining"), last.get("qtr")
    if pd.isna(q) or q < 2 or (q == 2 and pd.notna(gsr) and gsr > 1800 + MIDDLE8_SECS):
        return "before"
    if q > 3 or (q == 3 and pd.notna(gsr) and gsr < 1800 - MIDDLE8_SECS):
        return "after"
    return "in"


def middle8_table(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Each team's middle eight (`MIDDLE8_ROWS` × [away, home]): points scored
    in it (any way, from the score after each play less the one before),
    drives with a snap in it, and its passes and runs: plays, EPA/play and
    SR (snaps a penalty wiped out included, as Team stats counts them),
    yards per play, turnovers (interceptions and lost fumbles)."""
    win = middle8_mask(revealed)
    gained = play_points(revealed)[win].rename(
        columns={"_home_pts": "total_home_score", "_away_pts": "total_away_score"})
    null_pass, null_rush = nullified_snaps(revealed)
    snap = ((revealed["pass_attempt"] == 1) | (revealed["rush_attempt"] == 1)
            | null_pass | null_rush) & win
    real = ((revealed["pass_attempt"] == 1) | (revealed["rush_attempt"] == 1)) & win \
        & ~(null_pass | null_rush)
    out = {}
    for team, col in ((away, "total_away_score"), (home, "total_home_score")):
        off = revealed["posteam"] == team
        s, r = revealed[snap & off], revealed[real & off]
        yds = (r["passing_yards"].fillna(0) + r["rushing_yards"].fillna(0)
               + r["yards_gained"].where(r["sack"] == 1, 0).fillna(0)).sum()
        out[team] = {
            "Points": float(gained[col].sum()),
            "Drives": float(_drive_keys(revealed[win & off & (revealed["down"].notna())]).nunique()),
            "Plays": float(len(r)),
            "EPA/play": s["epa"].mean() if len(s) else np.nan,
            "SR": (s["epa"].fillna(0) > 0).mean() if len(s) else np.nan,
            "Yds/Play": yds / len(r) if len(r) else np.nan,
            "Turnovers": float(r["interception"].fillna(0).sum() + r["fumble_lost"].fillna(0).sum()),
        }
    return pd.DataFrame(out).loc[MIDDLE8_ROWS]


# ---------- Turnover luck ----------
# Bill Connelly's: a fumble is about a coin flip to recover, and a set share
# of passes defensed (interceptions plus breakups) are interceptions, so a
# team's expected turnovers are half its fumbles plus that share of the
# passes defensed against it; each turnover is worth about 5 points. His
# share is 22% (older college data); in this app's data it's 19%: NFL
# 2021-2025 0.17-0.20 (nflverse names more breakups), FBS 2025 0.19 (games
# whose text names them), and 47% (NFL) / 52% (FBS) of fumbles were lost.
FUMBLE_RECOVERY_RATE = 0.5
INT_PER_PASS_DEFENSED = 0.19
TURNOVER_POINTS = 5.0
LUCK_ROWS = ["Fumbles", "Lost", "Exp. lost", "Passes defensed", "INTs", "Exp. INTs",
             "Turnovers", "Exp. turnovers", "Luck (TO)", "Luck (pts)"]


def turnover_luck_plays(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each scrimmage play's part in `turnover_luck`, for whole seasons:
    posteam, defteam, game_id, `_exp` (its expected turnovers) and `_act`
    (its turnovers). A game whose data names no pass breakups but has an
    interception counts its interceptions as expected (`turnover_luck`)."""
    t = pbp[((pbp["pass_attempt"] == 1) | (pbp["rush_attempt"] == 1))
            & (pbp["play_type"] != "no_play")]
    pd_col = "pass_defense_1_player_name"
    ints = t["interception"].fillna(0) == 1
    lost = t["fumble_lost"].fillna(0) == 1
    fum = ((t["fumble"].fillna(0) == 1) | lost) if "fumble" in t.columns else lost
    named = t[pd_col].notna() if pd_col in t.columns else pd.Series(False, index=t.index)
    has_pd = (named.groupby(t["game_id"]).transform("any")
              | ~ints.groupby(t["game_id"]).transform("any"))
    defensed = ints | (named & (t["pass_attempt"] == 1))
    exp = FUMBLE_RECOVERY_RATE * fum + np.where(has_pd, INT_PER_PASS_DEFENSED * defensed, ints)
    return pd.DataFrame({"game_id": t["game_id"], "posteam": t["posteam"], "defteam": t["defteam"],
                         "_exp": exp.astype(float),
                         "_act": lost.astype(float) + ints.astype(float)}, index=t.index)


def turnover_luck(revealed: pd.DataFrame, home: str, away: str) -> tuple[pd.DataFrame, bool]:
    """Each offense's turnovers against the expected (`LUCK_ROWS` × [away,
    home]) over its scrimmage plays (passes, runs and sacks, not wiped out):
    Fumbles (its own, lost or not; nflfastR's `fumble`), Exp. lost (half of
    them), Passes defensed (its interceptions thrown plus passes the data
    names a defender breaking up), Exp. INTs (`INT_PER_PASS_DEFENSED` of them). Luck (TO) is the
    team's turnover margin less the expected one (positive: luckier), and
    Luck (pts) that × `TURNOVER_POINTS`; the two teams' add to 0. Returns
    the table and whether the interceptions part counts: data that names no
    pass defenders (older college text) would make every interception bad
    luck, so there Exp. INTs is the INTs thrown."""
    t = revealed[((revealed["pass_attempt"] == 1) | (revealed["rush_attempt"] == 1))
                 & (revealed["play_type"] != "no_play")]
    pd_col = "pass_defense_1_player_name"
    ints = t["interception"].fillna(0) == 1
    has_pd = pd_col in t.columns and (t[pd_col].notna().any() or not ints.any())
    lost = t["fumble_lost"].fillna(0) == 1
    fum = (t["fumble"].fillna(0) == 1) | lost if "fumble" in t.columns else lost
    defensed = ints | (t[pd_col].notna() & (t["pass_attempt"] == 1)) if has_pd else ints
    rows = {}
    for team in (away, home):
        o = t["posteam"] == team
        n_int = float(ints[o].sum())
        f = {"Fumbles": float(fum[o].sum()), "Lost": float(lost[o].sum()),
             "Passes defensed": float(defensed[o].sum()), "INTs": n_int}
        f["Exp. lost"] = FUMBLE_RECOVERY_RATE * f["Fumbles"]
        f["Exp. INTs"] = INT_PER_PASS_DEFENSED * f["Passes defensed"] if has_pd else n_int
        f["Turnovers"] = f["Lost"] + f["INTs"]
        f["Exp. turnovers"] = f["Exp. lost"] + f["Exp. INTs"]
        rows[team] = f
    for team, opp in ((away, home), (home, away)):
        # Fewer turnovers than expected, and the other offense more: luckier.
        own = rows[team]["Exp. turnovers"] - rows[team]["Turnovers"]
        theirs = rows[opp]["Exp. turnovers"] - rows[opp]["Turnovers"]
        rows[team]["Luck (TO)"] = own - theirs
        rows[team]["Luck (pts)"] = TURNOVER_POINTS * (own - theirs)
    return pd.DataFrame(rows).loc[LUCK_ROWS], has_pd


# ---------- Usage ----------
USAGE_COLS = ["Player", "Opp", "Opp %", "Car", "Tgt", "Tgt %", "FD+TD", "FD+TD %",
              "Expl", "Expl %", "RZ", "Opp40", "Late", "Late conv", "EPA/opp"]
USAGE_GLOSSARY = {
    "Opp": "opportunities: carries + targets", "Opp %": "his share of the team's opportunities",
    "Car": "carries (no kneels)", "Tgt": "targets", "Tgt %": "his share of the team's targets",
    "FD+TD": "first downs or touchdowns on his carries and catches",
    "FD+TD %": "FD+TD per opportunity",
    "Expl": f"explosive plays: runs of {EXPLOSIVE_RUN_YDS}+ yards, catches of {EXPLOSIVE_PASS_YDS}+",
    "Expl %": "explosive plays per opportunity",
    "RZ": "opportunities at or inside the opponent's 20",
    "Opp40": f"opportunities at or inside the opponent's {SCORING_OPP_YDS}",
    "Late": "opportunities on 3rd and 4th down", "Late conv": "of those, first downs or touchdowns",
    "EPA/opp": "EPA per opportunity",
}
DEF_USAGE_COLS = ["Player", "Tkl", "Solo", "Ast", "Share"]


def _usage_plays(td: pd.DataFrame) -> pd.DataFrame:
    """The carries (no kneels) and targets in `td`, real plays only (one a
    penalty wiped out was never his), one row each with Player and the
    flags `usage_table` counts."""
    td = td[td["play_type"] != "no_play"]
    no_spike = td["qb_spike"].fillna(0) == 0
    car = td[(td["rush_attempt"] == 1) & (td["qb_kneel"].fillna(0) == 0)
             & td["rusher_player_name"].notna()]
    tgt = td[(td["pass_attempt"] == 1) & no_spike & td["receiver_player_name"].notna()
             & (td["sack"].fillna(0) == 0)]
    car = car.assign(Player=car["rusher_player_name"], _car=1, _tgt=0,
                     _expl=car["rushing_yards"].fillna(0) >= EXPLOSIVE_RUN_YDS)
    tgt = tgt.assign(Player=tgt["receiver_player_name"], _car=0, _tgt=1,
                     _expl=(tgt["complete_pass"].fillna(0) == 1)
                     & (tgt["receiving_yards"].fillna(0) >= EXPLOSIVE_PASS_YDS))
    p = pd.concat([car, tgt])
    p["_fd"] = (p["first_down"].fillna(0) == 1) | (p["touchdown"].fillna(0) == 1)
    p["_rz"] = p["yardline_100"] <= 20
    p["_o40"] = p["yardline_100"] <= SCORING_OPP_YDS
    p["_late"] = p["down"].isin([3, 4])
    p["_lconv"] = p["_late"] & p["_fd"]
    return p


_USAGE_AGG = {"Car": ("_car", "sum"), "Tgt": ("_tgt", "sum"), "FD+TD": ("_fd", "sum"),
              "Expl": ("_expl", "sum"), "RZ": ("_rz", "sum"), "Opp40": ("_o40", "sum"),
              "Late": ("_late", "sum"), "Late conv": ("_lconv", "sum"), "_epa": ("epa", "sum")}
_USAGE_COUNTS = ("Car", "Tgt", "FD+TD", "Expl", "RZ", "Opp40", "Late", "Late conv", "Opp")


def _usage_rates(g: pd.DataFrame, team_opp, team_tgt) -> pd.DataFrame:
    """Opp and the rates of `_USAGE_AGG` sums; shares of `team_opp` /
    `team_tgt` (numbers, or Series aligned with `g`)."""
    g["Opp"] = g["Car"] + g["Tgt"]
    g["Opp %"] = g["Opp"] / team_opp
    g["Tgt %"] = (g["Tgt"] / team_tgt).where(pd.Series(team_tgt, index=g.index) > 0)
    g["FD+TD %"] = g["FD+TD"] / g["Opp"]
    g["Expl %"] = g["Expl"] / g["Opp"]
    g["EPA/opp"] = g["_epa"] / g["Opp"]
    for c in _USAGE_COUNTS:
        g[c] = g[c].astype(int)
    return g


def usage_table(revealed: pd.DataFrame, team: str) -> pd.DataFrame:
    """Who gets the ball (`USAGE_COLS`): every player of `team` with a carry
    or a target so far, most opportunities first."""
    p = _usage_plays(revealed[revealed["posteam"] == team])
    if p.empty:
        return pd.DataFrame(columns=USAGE_COLS)
    g = p.groupby("Player").agg(**_USAGE_AGG)
    g = _usage_rates(g, g["Car"].sum() + g["Tgt"].sum(), g["Tgt"].sum())
    g = g.reset_index().sort_values(["Opp", "Tgt"], ascending=False, kind="stable")
    return g[USAGE_COLS].reset_index(drop=True)


# The Player stats page's Usage leaderboard: a minimum of
# opportunities per game, and the rates colored among the qualified.
USAGE_MIN_PER_GAME = 3
USAGE_RATE_COLS = ["FD+TD %", "Expl %", "EPA/opp"]
SEASON_USAGE_COLS = ["Player", "Team", "G", "Opp", "Opp/G", "Opp %", "Car", "Tgt", "Tgt %",
                     "FD+TD", "FD+TD %", "Expl", "Expl %", "RZ", "Opp40", "Late", "Late conv",
                     "EPA/opp"]


def season_usage(pbp: pd.DataFrame, teams=None) -> pd.DataFrame:
    """Every ball carrier's and target's usage over `pbp`, one row per
    player and team (a traded player has one per team): G (games with an
    opportunity), Opp/G, the `usage_table` columns, shares of his team's
    over the same plays; as played. Most opportunities first."""
    p = _usage_plays(pbp)
    if teams is not None:
        p = p[p["posteam"].isin(teams)]
    if p.empty:
        return pd.DataFrame(columns=SEASON_USAGE_COLS)
    g = p.groupby(["posteam", "Player"]).agg(G=("game_id", "nunique"), **_USAGE_AGG)
    team = g.groupby(level="posteam")[["Car", "Tgt"]].transform("sum")
    g = _usage_rates(g, team["Car"] + team["Tgt"], team["Tgt"])
    g["Opp/G"] = g["Opp"] / g["G"]
    g = g.reset_index().rename(columns={"posteam": "Team"})
    g = g.sort_values(["Opp", "Tgt"], ascending=False, kind="stable", ignore_index=True)
    return g[SEASON_USAGE_COLS]


def team_target_hhi(pbp: pd.DataFrame, teams=None) -> pd.Series:
    """Each team's target concentration over `pbp` (`share_hhi` of its
    players' target shares)."""
    p = _usage_plays(pbp)
    p = p[p["_tgt"] == 1]
    if teams is not None:
        p = p[p["posteam"].isin(teams)]
    n = p.groupby(["posteam", "Player"]).size()
    share = n / n.groupby(level="posteam").transform("sum")
    return (share ** 2).groupby(level="posteam").sum()


def share_hhi(shares: pd.Series) -> float:
    """Herfindahl index of shares (0–1): the sum of their squares. 1 = one
    player got them all, 0.2 = five players evenly."""
    s = pd.to_numeric(shares, errors="coerce").dropna()
    return float((s ** 2).sum()) if len(s) else float("nan")


def defense_usage_table(revealed: pd.DataFrame, team: str) -> pd.DataFrame:
    """Who makes the tackles (`DEF_USAGE_COLS`): every defender of `team`
    with a tackle on a scrimmage play so far, Tkl = solo + assists (each
    assist a full tackle, as `top_defenders` counts them), Share his part of
    the team's tackles, most first."""
    td = revealed[(revealed["defteam"] == team)
                  & ~revealed["play_type"].isin({*SPECIAL_TEAMS_PLAYS, "no_play"})]

    def _count(cols):
        vals = [td[c].dropna() for c in cols if c in td.columns]
        return pd.concat(vals).value_counts() if vals else pd.Series(dtype=float)

    solo = _count(["solo_tackle_1_player_name", "solo_tackle_2_player_name"])
    ast = _count([f"assist_tackle_{i}_player_name" for i in range(1, 5)])
    g = pd.concat([solo.rename("Solo"), ast.rename("Ast")], axis=1).fillna(0)
    if g.empty:
        return pd.DataFrame(columns=DEF_USAGE_COLS)
    g["Tkl"] = g["Solo"] + g["Ast"]
    g["Share"] = g["Tkl"] / g["Tkl"].sum()
    g = g.astype({"Solo": int, "Ast": int, "Tkl": int})
    g.index.name = "Player"
    g = g.reset_index().sort_values(["Tkl", "Solo"], ascending=False, kind="stable")
    return g[DEF_USAGE_COLS].reset_index(drop=True)


# ---------- Kicking and punting ----------
# Field goals by distance (yards the kick travelled: line of scrimmage + 17ish).
FG_BANDS = [("0–39", 0, 39), ("40–49", 40, 49), ("50+", 50, 999)]
# A punt into the end zone comes out at the 20 in both leagues: net punting
# charges the punter those 20 yards, as the NFL's net average does.
PUNT_TOUCHBACK_YDS = 20
KICK_GLOSSARY = {
    "FG": "field goals made / attempted", "FG%": "field goal %",
    "Long": "longest made field goal (yds)", "XP": "extra points made / attempted",
    "Pts": "points kicked (3 a field goal, 1 an extra point)",
    "FG EPA": "expected points added over his field goal tries (a make from 50 adds more than "
              "one from 25; a miss costs)",
    **{b: f"field goals from {b} yds, made / attempted" for b, _, _ in FG_BANDS},
}
PUNT_GLOSSARY = {
    "Punts": "punts", "Yds": "gross punting yards", "Avg": "gross yards per punt",
    "Net": "net yards per punt (gross less returns and 20 a touchback)",
    "Long": "longest punt (yds)", "In20": "punts that left the receiver inside his 20",
    "TB": "touchbacks", "Blk": "punts blocked",
    "Punt EPA": "expected points added over his punts (higher is better: pinning a team deep "
                "adds, a long return costs)",
}


# The Player stats leaderboards: the volume column and the default minimum
# per game played (about half a game's field goal tries or punts).
KICK_VOLUME_COL = {"kicking": "FGA", "punting": "Punts"}
KICK_MIN_PER_GAME = {"kicking": 1, "punting": 2}
# Colored by percentile among the qualified (higher is better for each).
KICK_RATE_COLS = {"kicking": ["FG%", "FG EPA"], "punting": ["Avg", "Net", "Punt EPA"]}


def _made_att(made: int, att: int) -> str:
    return f"{int(made)}/{int(att)}"


def _kicks(td: pd.DataFrame) -> pd.DataFrame:
    """Field goal and extra point tries (a penalty's no_play excluded)."""
    return td[td["play_type"].isin(["field_goal", "extra_point"])]


def _punts(td: pd.DataFrame) -> pd.DataFrame:
    """Punts, with `_net` (gross less the return and 20 a touchback) and
    `_in20` (the receiving team starts inside its 20, a touchback not)."""
    p = td[td["play_type"] == "punt"].copy()
    dist = pd.to_numeric(p["kick_distance"], errors="coerce").fillna(0.0)
    ret = pd.to_numeric(p["return_yards"], errors="coerce").fillna(0.0)
    tb = p["touchback"].fillna(0).astype(float)
    blk = p["punt_blocked"].fillna(0).astype(float)
    p["_gross"] = dist
    p["_net"] = dist - ret - PUNT_TOUCHBACK_YDS * tb
    # Where the receiving team takes over, yards from its own goal line.
    spot = p["yardline_100"] - dist + ret
    p["_in20"] = ((tb == 0) & (blk == 0) & (spot > 0) & (spot < 20)).astype(float)
    p["_tb"], p["_blk"] = tb, blk
    return p


def _kicking_line(k: pd.DataFrame) -> dict:
    """One kicking line (a team's or a kicker's) from its tries."""
    fg = k[k["play_type"] == "field_goal"]
    xp = k[k["play_type"] == "extra_point"]
    made = fg["field_goal_result"] == "made"
    dist = pd.to_numeric(fg["kick_distance"], errors="coerce")
    xp_made = int((xp["extra_point_result"] == "good").sum())
    line = {"FG": _made_att(made.sum(), len(fg)),
            "FG%": round(100 * made.mean(), 1) if len(fg) else np.nan,
            "Long": int(dist[made].max()) if made.any() and dist[made].notna().any() else np.nan}
    for label, lo, hi in FG_BANDS:
        band = dist.between(lo, hi)
        line[label] = _made_att((made & band).sum(), band.sum())
    line["XP"] = _made_att(xp_made, len(xp))
    line["Pts"] = int(3 * made.sum() + xp_made)
    line["FG EPA"] = round(float(fg["epa"].sum()), 1) if fg["epa"].notna().any() else np.nan
    # Numbers the leaderboards sort and filter by.
    line["_fgm"], line["_fga"] = int(made.sum()), len(fg)
    return line


def _punting_line(p: pd.DataFrame) -> dict:
    """One punting line from `_punts()` rows."""
    n = len(p)
    return {"Punts": n, "Yds": int(p["_gross"].sum()),
            "Avg": round(p["_gross"].mean(), 1) if n else np.nan,
            "Net": round(p["_net"].mean(), 1) if n else np.nan,
            "Long": int(p["_gross"].max()) if n else np.nan,
            "In20": int(p["_in20"].sum()), "TB": int(p["_tb"].sum()), "Blk": int(p["_blk"].sum()),
            "Punt EPA": round(float(p["epa"].sum()), 1) if p["epa"].notna().any() else np.nan}


def special_teams_box(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """The boxscore's kicking and punting line per team (away first): field
    goals made/attempted overall and by distance, the longest, extra points,
    then punts with gross and net average, inside the 20 and touchbacks."""
    rows = []
    for team in (away, home):
        td = revealed[revealed["posteam"] == team]
        k, p = _kicking_line(_kicks(td)), _punting_line(_punts(td))
        rows.append({"Team": team, "FG": k["FG"], "Long": k["Long"],
                     **{b: k[b] for b, _, _ in FG_BANDS}, "XP": k["XP"],
                     "Punts": p["Punts"], "Avg": p["Avg"], "Net": p["Net"],
                     "In20": p["In20"], "TB": p["TB"]})
    return pd.DataFrame(rows)


def top_kickers(revealed: pd.DataFrame, team: str, n: int = 3) -> pd.DataFrame:
    """A team's kickers: field goals (overall and by distance), FG%, long,
    extra points, points and the EPA of his field goal tries."""
    k = _kicks(revealed[revealed["posteam"] == team])
    k = k[k["kicker_player_name"].notna()]
    if k.empty:
        return pd.DataFrame()
    rows = [{"Player": name, **_kicking_line(g)} for name, g in k.groupby("kicker_player_name")]
    out = pd.DataFrame(rows).sort_values(["Pts", "_fga"], ascending=False)
    return out.drop(columns=["_fgm", "_fga"]).head(n).reset_index(drop=True)


def top_punters(revealed: pd.DataFrame, team: str, n: int = 2) -> pd.DataFrame:
    """A team's punters: punts, gross and net average, long, inside the 20,
    touchbacks, blocks and the EPA of his punts."""
    p = _punts(revealed[revealed["posteam"] == team])
    p = p[p["punter_player_name"].notna()]
    if p.empty:
        return pd.DataFrame()
    rows = [{"Player": name, **_punting_line(g)} for name, g in p.groupby("punter_player_name")]
    return pd.DataFrame(rows).sort_values("Punts", ascending=False).head(n).reset_index(drop=True)


def kick_log(revealed: pd.DataFrame) -> pd.DataFrame:
    """Every field goal try and punt so far, in game order: when, the
    kicking team, the kicker or punter, the distance, how it came out (a
    field goal's result; a punt's net yards, inside the 20, touchback or
    block) and its EPA."""
    fg = revealed[revealed["play_type"] == "field_goal"]
    punts = _punts(revealed)
    rows = []
    for idx, r in pd.concat([fg, punts]).sort_index().iterrows():
        dist = pd.to_numeric(r["kick_distance"], errors="coerce")
        if r["play_type"] == "field_goal":
            kind, who = "FG", r["kicker_player_name"]
            result = {"made": "Good", "blocked": "Blocked"}.get(r["field_goal_result"], "No good")
        else:
            kind, who = "Punt", r["punter_player_name"]
            result = ("Blocked" if r["_blk"] else "Touchback" if r["_tb"]
                      else f"Net {r['_net']:.0f}" + (" · In20" if r["_in20"] else ""))
        rows.append({"Qtr": period_label(r["qtr"]), "Clock": r["time"] if isinstance(r["time"], str) else "",
                     "Team": r["posteam"], "Kick": kind, "Player": who if isinstance(who, str) else "",
                     "Yds": dist, "Result": result, "EPA": pd.to_numeric(r["epa"], errors="coerce")})
    return pd.DataFrame(rows)


def season_kickers(pbp: pd.DataFrame, teams=None) -> pd.DataFrame:
    """Every kicker's line over `pbp`, one row per kicker and team, with
    Team, G (games with a try) and FGA (for the minimum)."""
    k = _kicks(pbp[pbp["kicker_player_name"].notna()])
    if teams is not None:
        k = k[k["posteam"].isin(teams)]
    if k.empty:
        return pd.DataFrame()
    rows = [{"Player": name, "Team": team, "G": g["game_id"].nunique(), **_kicking_line(g)}
            for (team, name), g in k.groupby(["posteam", "kicker_player_name"])]
    out = pd.DataFrame(rows).rename(columns={"_fga": "FGA"}).drop(columns=["_fgm"])
    out.insert(out.columns.get_loc("FG") + 1, "FGA", out.pop("FGA"))
    return out.sort_values(["Pts", "FGA"], ascending=False, ignore_index=True)


def season_punters(pbp: pd.DataFrame, teams=None) -> pd.DataFrame:
    """Every punter's line over `pbp`, one row per punter and team, with
    Team and G."""
    p = _punts(pbp[pbp["punter_player_name"].notna()])
    if teams is not None:
        p = p[p["posteam"].isin(teams)]
    if p.empty:
        return pd.DataFrame()
    rows = [{"Player": name, "Team": team, "G": g["game_id"].nunique(), **_punting_line(g)}
            for (team, name), g in p.groupby(["posteam", "punter_player_name"])]
    return pd.DataFrame(rows).sort_values("Punts", ascending=False, ignore_index=True)


# ---------- Season filters ----------
# Situations the Season stats page can narrow its plays to. Garbage time is
# judged by the offense's win probability before the snap; clutch time is the
# 4th quarter's last minutes or overtime with the score close before the snap.
class PlayFilter(NamedTuple):
    quarters: tuple[int, ...] = ()       # 1–4, 5 = every overtime period; () = all
    garbage_wp: float | None = None      # drop plays with offense WP < x or > 1 − x
    clutch: tuple[int, int] | None = None  # (minutes left in Q4, within points)
    weather: tuple[str, ...] = ()        # games in any of these `WEATHER` conditions; () = all


# ---------- Weather ----------
# A game's conditions, from nflverse's roof, temp, wind and the gamebook's
# weather text (NFL only: college and live games have none). Under a dome or
# a closed roof a game is "Indoors" and nothing else; the text's precipitation
# words are read only outdoors (or an open roof), and forecast phrasing
# ("20% chance of rain", "no rain") doesn't count.
FREEZING_F = 32      # kickoff temperature at or below
HOT_F = 85           # at or above
WINDY_MPH = 15       # wind at or above
WEATHER = {
    "Snow": "❄️ Snow",
    "Rain": "🌧️ Rain",
    "Freezing": f"🥶 Freezing (≤ {FREEZING_F}°F)",
    "Hot": f"🥵 Hot (≥ {HOT_F}°F)",
    "Windy": f"💨 Windy (≥ {WINDY_MPH} mph)",
    "Indoors": "🏟️ Dome / closed roof",
}
WEATHER_ICONS = {k: v.split(" ", 1)[0] for k, v in WEATHER.items()}
_SNOW = re.compile(r"snow|flurr|sleet|wintry|blizzard|freezing rain", re.I)
_RAIN = re.compile(r"rain|shower|drizzle|thunder|t-storm|sprinkl", re.I)
# Forecast or negated mentions: "Chance of Rain 30%", "30% chance of showers",
# "no rain", "rain ending", "rain earlier".
_NOT_NOW = re.compile(r"\b(chance|prob\w*|threat|risk|possib\w*|no|0\s?%)\s*(of\s*)?"
                      r"(light |heavy |scattered |snow )*(rain|shower|snow|storm|drizzle|t-storm|thunder)\w*"
                      r"|(rain|shower|snow|storm)\w*\s*(ending|ended|earlier|later|clearing|"
                      r"chance|possible|likely|\d+\s?%)", re.I)
INDOOR_ROOFS = {"dome", "closed"}


def game_weather(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per game of `pbp` (index game_id): roof, temp, wind, weather
    and a bool column per `WEATHER` condition. Games without weather data
    (college, live) are all False."""
    cols = [c for c in ("roof", "temp", "wind", "weather") if c in pbp.columns]
    g = (pbp.groupby("game_id", sort=False)[cols].first() if cols
         else pd.DataFrame(index=pd.Index(pbp["game_id"].unique(), name="game_id")))
    for c in ("roof", "temp", "wind", "weather"):
        if c not in g.columns:
            g[c] = np.nan
    roof = g["roof"].astype("object").fillna("").astype(str).str.lower()
    indoors = roof.isin(INDOOR_ROOFS)
    text = g["weather"].astype("object").fillna("").astype(str)
    # The conditions come before "Temp:"; what follows is numbers ("Wind chill").
    now = text.str.split(r"Temp:", n=1, regex=True).str[0].str.replace(_NOT_NOW, " ", regex=True)
    # nflverse leaves temp/wind blank for some outdoor games whose gamebook
    # text has them ("Temp: 50° F", "Wind: WNW 7 mph").
    temp = pd.to_numeric(g["temp"], errors="coerce").fillna(
        pd.to_numeric(text.str.extract(r"Temp:\s*(-?\d+)", expand=False), errors="coerce"))
    wind = pd.to_numeric(g["wind"], errors="coerce").fillna(
        pd.to_numeric(text.str.extract(r"Wind:\s*[A-Za-z]*\s*(\d+)", expand=False), errors="coerce"))
    out = g[["roof", "weather"]].assign(temp=temp, wind=wind)
    out["Snow"] = ~indoors & now.str.contains(_SNOW)
    out["Rain"] = ~indoors & now.str.contains(_RAIN) & ~now.str.contains(r"freezing rain", case=False)
    out["Freezing"] = ~indoors & (temp <= FREEZING_F)
    out["Hot"] = ~indoors & (temp >= HOT_F)
    out["Windy"] = ~indoors & (wind >= WINDY_MPH)
    out["Indoors"] = indoors
    return out


def weather_games(pbp: pd.DataFrame, conditions: tuple[str, ...]) -> pd.Index:
    """The game ids of `pbp` played in any of `conditions` (`WEATHER` keys)."""
    w = game_weather(pbp)
    if not conditions:
        return w.index
    return w.index[w[list(conditions)].any(axis=1)]


def weather_label(row) -> str:
    """A game's conditions as icons ("❄️🥶"), from a `game_weather` row."""
    return "".join(WEATHER_ICONS[k] for k in WEATHER if bool(row.get(k, False)))


NO_FILTER = PlayFilter()
OT_QTR = 5
# Each team's own home or away games.
VENUES = {"All": None, "Home": "home_team", "Away": "away_team"}


def pre_play_margin(pbp: pd.DataFrame) -> pd.Series:
    """Home score minus away score before each play: the previous row's
    totals within its game (the totals are after the play). `pbp` must hold
    whole games, in order."""
    margin = (pbp["total_home_score"] - pbp["total_away_score"]).astype(float)
    margin = margin.groupby(pbp["game_id"]).ffill()
    return margin.groupby(pbp["game_id"]).shift().fillna(0.0)


def offense_wp(pbp: pd.DataFrame) -> pd.Series:
    """The offense's win probability before the snap."""
    return pbp["home_wp"].where(pbp["posteam"] == pbp["home_team"], 1 - pbp["home_wp"])


def filter_plays_by(pbp: pd.DataFrame, f: PlayFilter) -> pd.DataFrame:
    """`pbp`'s plays in the situations `f` names. Clutch needs the
    `_margin` column (`pre_play_margin`, taken before filtering)."""
    keep = pd.Series(True, index=pbp.index)
    if f.quarters:
        q = pbp["qtr"].clip(upper=OT_QTR)
        keep &= q.isin(f.quarters)
    if f.garbage_wp is not None:
        wp = offense_wp(pbp)
        keep &= wp.isna() | wp.between(f.garbage_wp, 1 - f.garbage_wp)
    if f.clutch is not None:
        minutes, points = f.clutch
        late = ((pbp["qtr"] == 4) & (pbp["game_seconds_remaining"] <= minutes * 60)) | (pbp["qtr"] >= OT_QTR)
        keep &= late & (pbp["_margin"].abs() <= points)
    if f.weather:
        keep &= pbp["game_id"].isin(weather_games(pbp, f.weather))
    return pbp[keep]


def venue_plays(pbp: pd.DataFrame, venue: str | None, side: str = "posteam") -> pd.DataFrame:
    """Plays where the team on `side` is at home (venue "home_team") or away
    ("away_team"); all of them for None."""
    return pbp if venue is None else pbp[pbp[side] == pbp[venue]]


# ---------- Charting ----------
# What the play-by-play doesn't say, team by team. Two numbers come from the
# play text itself, so every game of either league has them where the text
# marks the formation (`shotgun` / `no_huddle`: nflverse's, and the live and
# college loaders read them the same way): Under C % and No-huddle %. The
# rest is FTN Data's charting of every NFL snap since 2022 (nflverse's
# ftn_charting release, published weekly during the season, CC-BY-SA 4.0:
# credit FTN Data via nflverse): motion, play action, the blitz, whether a
# throw was catchable. `with_charting()` puts it on the play-by-play; each FTN
# number counts the charted plays only (FTN can be a game or two behind the
# pbp). `_chart_parts()` gives each play's share of every number, so a team's
# season (`season_team_table`) and each of its games (`chart_by_game`) add up
# the same counts.
CHART_FLAGS = ["is_motion", "is_rpo", "is_play_action", "is_screen_pass",
               "is_throw_away", "is_catchable_ball", "is_drop", "is_interception_worthy"]
CHART_COUNTS = ["n_pass_rushers", "n_blitzers", "n_defense_box"]
CHART_ROWS = ["Motion %", "Under C %", "No-huddle %", "RPO %", "PA %", "Screen %", "Blitz %",
              "Rushers", "8+ Box %", "PA EPA/play", "Blitz EPA/play", "Catchable %", "Drop %",
              "INT-worthy %"]
FORMATION_ROWS = ["Under C %", "No-huddle %"]  # from the play text, not FTN
# Choices, not results (an offense's, or for a defense its own blitzes, rushers
# and box): never colored, like the volumes, and ranked only by how high or low
# they run ("4th highest", `style_place`), never best to worst.
CHART_STYLE = {"Motion %", "Under C %", "No-huddle %", "RPO %", "PA %", "Screen %", "Blitz %",
               "Rushers", "8+ Box %"}
CHART_LOWER_IS_BETTER = {"Drop %", "INT-worthy %"}
CHART_RATES = {c for c in CHART_ROWS if c.endswith("%")}  # fractions, 0–1
HEAVY_BOX = 8        # defenders in the box on a designed run, as NGS's 8+D%
# Each number as (numerator, denominator) of `_chart_parts()` columns.
_CHART_RATIO = {
    "Motion %": ("motion", "snap"), "Under C %": ("under", "f_snap"),
    "No-huddle %": ("no_huddle", "f_snap"), "RPO %": ("rpo", "snap"), "PA %": ("pa", "drop"),
    "Screen %": ("screen", "drop"), "Blitz %": ("blitzed", "blitz_n"),
    "Rushers": ("rushers", "rushers_n"), "8+ Box %": ("heavy", "box_n"),
    "PA EPA/play": ("pa_epa", "pa_epa_n"), "Blitz EPA/play": ("blitz_epa", "blitz_epa_n"),
    "Catchable %": ("catchable", "aimed"), "Drop %": ("dropped", "catchable"),
    "INT-worthy %": ("int_worthy", "thrown"),
}


def with_charting(pbp: pd.DataFrame, charting: pd.DataFrame | None) -> pd.DataFrame:
    """`pbp` with FTN's charting (`CHART_FLAGS` as 1/0, `CHART_COUNTS`)
    matched by game and play id, and `_ftn` True on the plays FTN has
    charted; `pbp` unchanged without charting."""
    if charting is None or charting.empty or pbp.empty:
        return pbp
    cols = [c for c in [*CHART_FLAGS, *CHART_COUNTS] if c in charting.columns]
    ftn = charting.drop_duplicates(["nflverse_game_id", "nflverse_play_id"])
    ftn = ftn[cols].set_axis(pd.MultiIndex.from_arrays(
        [ftn["nflverse_game_id"].astype(str), ftn["nflverse_play_id"].astype(float)]))
    key = pd.MultiIndex.from_arrays([pbp["game_id"].astype(str), pbp["play_id"].astype(float)])
    hit = ftn.reindex(key).set_axis(pbp.index)
    out = pbp.copy()
    out["_ftn"] = key.isin(ftn.index)
    for c in cols:
        out[c] = pd.to_numeric(hit[c].astype(float), errors="coerce")
    return out


def _chart_col(td: pd.DataFrame, col: str) -> pd.Series:
    return td[col] if col in td.columns else pd.Series(np.nan, index=td.index)


def _chart_parts(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per play (downs only), its part in each charting number
    (`_CHART_RATIO`): from the play text, the snaps whose text marks the
    formation (f_snap) and those under center or in no-huddle (Under C:
    under center, i.e. not shotgun or pistol); where FTN has charted the
    play, snaps (Motion, RPO), dropbacks (pass attempts plus sacks, no
    spikes: PA, Screen; Blitz is a blitzer, Rushers the pass rushers per
    dropback), designed runs against 8+ in the box, EPA on play-action
    dropbacks and against a blitz, throws, aimed throws (no throwaways),
    catchable ones, drops and INT-worthy throws. FTN's impossible counts (0
    or 50-odd rushers) are left out. No columns for a source `pbp` doesn't
    have: the formation where no play's text marks it (older college text),
    FTN's without `with_charting`."""
    on_down = pbp["down"].notna()
    passed = pbp["pass_attempt"].fillna(0) == 1
    snaps = on_down & (passed | (pbp["rush_attempt"].fillna(0) == 1))
    parts = {}
    shotgun = pd.to_numeric(_chart_col(pbp, "shotgun"), errors="coerce")
    if (snaps & shotgun.notna()).any():
        f_snap = snaps & shotgun.notna()
        parts.update(f_snap=f_snap, under=f_snap & (shotgun == 0),
                     no_huddle=f_snap & (_chart_col(pbp, "no_huddle") == 1))
    if "_ftn" in pbp.columns:
        flag = lambda c: _chart_col(pbp, c) == 1
        snap = snaps & pbp["_ftn"].fillna(False).astype(bool)
        drop = snap & passed & (pbp["qb_spike"].fillna(0) == 0)
        thrown = drop & (pbp["sack"].fillna(0) == 0)
        aimed = thrown & ~flag("is_throw_away")
        run = snap & _designed_runs(pbp)
        rushers = _chart_col(pbp, "n_pass_rushers").where(lambda v: v.between(1, 11))
        blitzers = _chart_col(pbp, "n_blitzers").where(lambda v: v.between(0, 10) & rushers.notna())
        box = _chart_col(pbp, "n_defense_box").where(lambda v: v.between(1, 11))
        epa = pbp["epa"]
        pa, blitzed = drop & flag("is_play_action"), drop & (blitzers > 0)
        catchable = aimed & flag("is_catchable_ball")
        has_rushers = drop & rushers.notna()
        parts.update(
            snap=snap, motion=snap & flag("is_motion"), rpo=snap & flag("is_rpo"),
            drop=drop, pa=pa, screen=drop & flag("is_screen_pass"),
            blitz_n=drop & blitzers.notna(), blitzed=blitzed,
            rushers=rushers.where(has_rushers, 0.0), rushers_n=has_rushers,
            box_n=run & box.notna(), heavy=run & (box >= HEAVY_BOX),
            pa_epa=epa.where(pa & epa.notna(), 0.0), pa_epa_n=pa & epa.notna(),
            blitz_epa=epa.where(blitzed & epa.notna(), 0.0), blitz_epa_n=blitzed & epa.notna(),
            thrown=thrown, aimed=aimed, catchable=catchable,
            dropped=catchable & flag("is_drop"),
            int_worthy=thrown & flag("is_interception_worthy"))
    return pd.DataFrame(parts, index=pbp.index).astype(float)


def chart_rates(sums: pd.DataFrame) -> pd.DataFrame:
    """`CHART_ROWS` from summed `_chart_parts()` (one row per team, or per
    team-game), only those the parts have; NaN where a denominator is 0."""
    rows = [r for r in CHART_ROWS if _CHART_RATIO[r][1] in sums.columns]
    return pd.DataFrame({r: sums[_CHART_RATIO[r][0]] / sums[_CHART_RATIO[r][1]].where(
        sums[_CHART_RATIO[r][1]] > 0) for r in rows}, index=sums.index)


def charted_games(pbp: pd.DataFrame) -> tuple[int, int]:
    """(games with FTN charting, games) in `pbp`; (0, games) without it."""
    games = int(pbp["game_id"].nunique())
    if "_ftn" not in pbp.columns:
        return 0, games
    return int(pbp.loc[pbp["_ftn"], "game_id"].nunique()), games


def chart_table(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """The replay's Charting table: each offense's `CHART_ROWS` over the
    revealed plays only (rows: the stats the plays have, columns [away,
    home]); empty before the first snap. The other team's column is its
    defense's side of the same plays."""
    parts = _chart_parts(revealed)
    snaps = revealed["down"].notna() & ((revealed["pass_attempt"].fillna(0) == 1)
                                        | (revealed["rush_attempt"].fillna(0) == 1))
    if parts.shape[1] == 0 or not snaps.any():
        return pd.DataFrame()
    keep = revealed["posteam"].isin([away, home])
    sums = parts[keep].groupby(revealed.loc[keep, "posteam"]).sum().reindex([away, home],
                                                                           fill_value=0.0)
    out = chart_rates(sums).T
    out.index.name = "Stat"
    return out


# The replay's Charting table seen from one side (`chart_view`): an offense's
# own calls, then the defense's calls it faced, then its results; a defense's
# own calls (`CHART_DEFENSE_CALLS`), then the offense's calls it faced, then
# what it allowed.
CHART_SIDES = ("Offense", "Defense")
CHART_DEFENSE_CALLS = ["Blitz %", "Rushers", "8+ Box %"]
_CHART_DEFENSE_RESULTS = {"PA EPA/play": "PA EPA/play allowed",
                          "Blitz EPA/play": "EPA/play when blitzing"}


def chart_label(stat: str, side: str) -> str:
    """How `stat` reads in `side`'s view: "Blitz % faced" for an offense,
    "Motion % faced" or "PA EPA/play allowed" for a defense; its own calls
    as they are."""
    if side == "Defense":
        if stat in CHART_DEFENSE_CALLS:
            return stat
        if stat in CHART_STYLE:
            return f"{stat} faced"
        return _CHART_DEFENSE_RESULTS.get(stat, f"Opp. {stat}")
    return f"{stat} faced" if stat in CHART_DEFENSE_CALLS else stat


def chart_view(table: pd.DataFrame, home: str, away: str, side: str) -> pd.DataFrame:
    """`chart_table()` from one side: rows in `side`'s order (its own calls,
    the other side's calls it faced, the results), columns [away, home] for
    each team's offense, or with "Defense" each team's defense (the other
    team's offensive plays). The index keeps the stat names (`chart_label`
    gives what to show)."""
    if table.empty:
        return table
    stats = list(table.index)
    defense_calls = [s for s in stats if s in CHART_DEFENSE_CALLS]
    offense_calls = [s for s in stats if s in CHART_STYLE and s not in CHART_DEFENSE_CALLS]
    results = [s for s in stats if s not in CHART_STYLE]
    if side == "Defense":
        return table.loc[defense_calls + offense_calls + results, [home, away]].set_axis(
            [away, home], axis=1)
    return table.loc[offense_calls + defense_calls + results, [away, home]]


def game_ranks(rates: pd.DataFrame, game_id: str, team: str, defense: bool = False) -> pd.Series:
    """Where `team`'s numbers in one game place among its own games: `rates`
    is `chart_rates()` of `chart_by_game()` (index (game_id, team)). "3rd of
    17", 1 = best (ties share the better place; lower is better for
    `CHART_LOWER_IS_BETTER`, and with `defense` (`rates` from "defteam":
    what the defense allowed) the other way round; for the calls,
    `CHART_STYLE`, 1 = highest); "" where the game isn't among its games or
    the stat has no value."""
    mine = rates.xs(team, level=1) if team in rates.index.get_level_values(1) else rates.iloc[:0]
    out = {}
    for stat in rates.columns:
        col = mine[stat].dropna()
        if game_id not in col.index:
            out[stat] = ""
            continue
        v = col[game_id]
        lower = stat in CHART_LOWER_IS_BETTER
        if defense and stat not in CHART_STYLE:
            lower = not lower
        ahead = int((col < v).sum() if lower else (col > v).sum())
        out[stat] = f"{_ordinal(ahead + 1)} of {len(col)}"
    return pd.Series(out, dtype=object)


def chart_distributions(raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each charting number over every team-game in `raw` (baseline plays,
    with FTN's charting where it has it), sorted: what the replay's Charting
    results are colored against."""
    rates = chart_rates(chart_by_game(raw, "posteam"))
    return {c: np.sort(rates[c].dropna().to_numpy()) for c in rates.columns}


def team_chart_summary(off: pd.DataFrame, def_: pd.DataFrame, team: str) -> pd.DataFrame:
    """`team`'s charting over the season (Team stats page): its offense
    (a row of the season offense table `off`) and its defense (of `def_`:
    its own calls, Blitz %, Rushers and 8+ Box %, and what it faced), each
    with its place among the teams ("5th", or "4th highest" for the calls),
    the League average, and `_off_pct` / `_def_pct` for the colors (NaN for
    the calls). Empty where the tables have no charting."""
    rows = [r for r in CHART_ROWS if r in off.columns and off[r].notna().any()]
    if not rows or team not in off.index or team not in def_.index:
        return pd.DataFrame()
    return matchup_table(off, def_, team, team, rows)[
        ["Offense", "Off rank", "Defense", "Def rank", "League", "_off_pct", "_def_pct"]]


def chart_by_game(pbp: pd.DataFrame, side: str = "posteam") -> pd.DataFrame:
    """`_chart_parts()` summed per team-game: index (game_id, team), the
    offense's with side="posteam", what each defense faced with "defteam"."""
    parts = _chart_parts(pbp)
    keep = pbp[side].notna()
    return parts[keep].groupby([pbp.loc[keep, "game_id"], pbp.loc[keep, side]]).sum()


def team_chart_games(sums: pd.DataFrame, games: pd.DataFrame, team: str,
                     side: str = "posteam") -> tuple[pd.DataFrame, pd.DataFrame]:
    """`team`'s charting game by game: `sums` (`chart_by_game()` over the
    selection, every team) for its games in `games` (whole games, in order),
    as a table with the stats as rows and a column per game ("8 @ SEA"), then
    Season (its games added up, as played). Also each cell's 0–100 percentile
    among every team-game in `sums` (100 = best), NaN for the choices
    (`CHART_STYLE`) and the Season column."""
    rates = chart_rates(sums)
    mine = games[(games["home_team"] == team) | (games["away_team"] == team)]
    g = mine.groupby("game_id").agg(week=("week", "first"), postseason=("postseason", "first"),
                                    home_team=("home_team", "first"),
                                    away_team=("away_team", "first")).reset_index()
    g = g.sort_values(["postseason", "week", "game_id"], kind="stable")
    g = g[[(gid, team) in rates.index for gid in g["game_id"]]]
    if g.empty or rates.empty:
        return pd.DataFrame(), pd.DataFrame()
    lower = season_lower_is_better(side)
    pct = rates.rank(pct=True) * 100
    for col in pct.columns:
        if col in lower:
            pct[col] = 100.0 - pct[col] + 100.0 / max(rates[col].notna().sum(), 1)
        if col in CHART_STYLE:
            pct[col] = np.nan
    # As the Schedule's Week and Opp: "8 @ SEA", "19 (post) vs BUF".
    labels = [f"{int(r.week)}{' (post)' if r.postseason else ''} "
              f"{'vs' if r.home_team == team else '@'} "
              f"{r.away_team if r.home_team == team else r.home_team}" for r in g.itertuples()]
    keys = list(zip(g["game_id"], [team] * len(g)))
    table = rates.loc[keys].set_axis(labels).T
    table["Season"] = chart_rates(sums.loc[keys].sum().to_frame().T).iloc[0]
    shades = pct.loc[keys].set_axis(labels).T
    shades["Season"] = np.nan
    table.index.name = shades.index.name = "Stat"
    return table, shades


# ---------- Season ----------
# The Season stats page: the same stats over many games. Counts are per game
# (teams play different numbers of games), and every cell is ranked against
# the other teams (or qualified players) in the same selection.
SEASON_PER_GAME = {"Plays", "Pass Plays", "Rush Plays", "Rush+Comp", "Pass Yds", "Rush Yds",
                   "Total Yds", "Drives", "Scoring Opps", "Turnovers", "Lost Poss.", "Penalties",
                   "Penalty Yds", "TOP", "Total EPA", "Off. EPA", "ST EPA", "Penalty EPA",
                   "M8 Pts", "M8 Margin", "TO Luck", "Luck Pts", *LINE_COUNT_ROWS}
# Volumes (and the charting's choices): neither good nor bad, so never colored.
SEASON_VOLUME = {"Games", "Plays", "Pass Plays", "Rush Plays", "Drives", "Dropbacks", "Designed Runs", "Power Runs", "Snaps",
                 *CHART_STYLE}
# The middle eight and turnover luck: a defense has what it allowed in the
# middle eight, and luck is its team's (in the offense table).
SEASON_EXTRA_ROWS = ["M8 Pts", "M8 Margin", "M8 EPA/play", "TO Luck", "Luck Pts"]
SEASON_COLS = ["Games", *TEAM_STAT_ROWS, *LINE_ROWS, *SEASON_EXTRA_ROWS]
# A defense's own penalties aren't "allowed"; they're in the offense table. Nor
# are its team's special teams and penalty EPA (net, so the opponents' are
# the team's the other way), and so neither is Total EPA: Off. EPA is what the
# defense allowed.
SEASON_DEFENSE_SKIP = {"Penalties", "Penalty Yds", "Total EPA", "ST EPA", "Penalty EPA",
                       "M8 Margin", "TO Luck", "Luck Pts"}


def season_lower_is_better(side: str = "posteam") -> set:
    """The season table's columns where lower is better: the Team stats,
    Line play and charting ones for an offense, every other one for a
    defense (what it allowed, where forcing turnovers and sacks is good)."""
    offense = LOWER_IS_BETTER | LINE_LOWER_IS_BETTER | CHART_LOWER_IS_BETTER
    if side == "posteam":
        return offense
    return (set(SEASON_COLS) | set(CHART_ROWS)) - offense - SEASON_VOLUME


def _team_game_extras(pbp: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, team), both teams of every game: the middle eight's
    points for and against (`play_points`: the `_home_pts` / `_away_pts`
    columns `leagues.season_plays` adds before filtering, else computed),
    its offense's EPA sum and snaps there and what it allowed, and
    `_luck`: its turnover luck in the game (`turnover_luck_plays`: the
    offense's expected less actual turnovers, less the other offense's)."""
    pts = (pbp[["_home_pts", "_away_pts"]] if "_home_pts" in pbp.columns
           else play_points(pbp))
    win = middle8_mask(pbp)
    games = pbp.groupby("game_id")[["home_team", "away_team"]].first()
    w = pts[win].groupby(pbp.loc[win, "game_id"]).sum().reindex(games.index, fill_value=0.0)
    home = pd.DataFrame({"team": games["home_team"], "_m8_for": w["_home_pts"],
                         "_m8_against": w["_away_pts"]})
    away = pd.DataFrame({"team": games["away_team"], "_m8_for": w["_away_pts"],
                         "_m8_against": w["_home_pts"]})
    out = pd.concat([home, away]).reset_index().set_index(["game_id", "team"])
    null_pass, null_rush = nullified_snaps(pbp)
    snap = ((pbp["pass_attempt"] == 1) | (pbp["rush_attempt"] == 1) | null_pass | null_rush) & win
    m8 = pbp[snap]
    for side, tag in (("posteam", "_m8"), ("defteam", "_m8_allowed")):
        g = m8.groupby(["game_id", side])["epa"].agg(["sum", "count"])
        g.index.names = ["game_id", "team"]
        out[f"{tag}_epa"] = g["sum"].reindex(out.index).fillna(0.0)
        out[f"{tag}_snaps"] = g["count"].reindex(out.index).fillna(0.0)
    lp = turnover_luck_plays(pbp)
    own = (lp["_exp"] - lp["_act"]).groupby([lp["game_id"], lp["posteam"]]).sum()
    own.index.names = ["game_id", "team"]
    theirs = (lp["_exp"] - lp["_act"]).groupby([lp["game_id"], lp["defteam"]]).sum()
    theirs.index.names = ["game_id", "team"]
    out["_luck"] = own.reindex(out.index).fillna(0.0) - theirs.reindex(out.index).fillna(0.0)
    return out


def _season_extras(extras: pd.DataFrame, team: str, game_ids, side: str) -> dict:
    """`SEASON_EXTRA_ROWS` for `team` over `game_ids` (totals: the counts are
    made per game with the rest of `SEASON_PER_GAME`); for a defense what
    it allowed in the middle eight."""
    idx = pd.MultiIndex.from_arrays([list(game_ids), [team] * len(game_ids)])
    e = extras.reindex(idx).sum()
    if side == "posteam":
        return {"M8 Pts": e["_m8_for"], "M8 Margin": e["_m8_for"] - e["_m8_against"],
                "M8 EPA/play": e["_m8_epa"] / e["_m8_snaps"] if e["_m8_snaps"] else np.nan,
                "TO Luck": e["_luck"], "Luck Pts": TURNOVER_POINTS * e["_luck"]}
    return {"M8 Pts": e["_m8_against"],
            "M8 EPA/play": e["_m8_allowed_epa"] / e["_m8_allowed_snaps"]
            if e["_m8_allowed_snaps"] else np.nan}


def season_team_table(pbp: pd.DataFrame, side: str = "posteam",
                      venue: str | None = None) -> pd.DataFrame:
    """One row per team in `pbp` (a season's plays, or part of one): Games,
    then Team stats and Line play (`SEASON_COLS`) for its offense, or with
    side="defteam" what its defense allowed. Counts (`SEASON_PER_GAME`) are
    per game. `venue` ("home_team" / "away_team", `VENUES`) keeps each team's
    own home or away games. Then the `CHART_ROWS` the play-by-play has
    (`_chart_parts`): Under C % and No-huddle % where its text marks the
    formation, the rest with FTN's charting (`with_charting`)."""
    teams = sorted(pbp[side].dropna().unique())
    extras = _team_game_extras(pbp)
    parts = _chart_parts(pbp)
    chart_cols = list(chart_rates(parts.head(0)).columns)
    rows = {}
    for team in teams:
        plays = pbp if venue is None else pbp[pbp[venue] == team]
        mine = plays[plays[side] == team]
        if mine.empty:
            continue
        stats = dict(zip(TEAM_STAT_ROWS, _team_col(plays, team, side)))
        stats.update(_line_stats(mine))
        stats.update(_season_extras(extras, team, mine["game_id"].unique(), side))
        if chart_cols:
            stats.update(chart_rates(parts.loc[mine.index].sum().to_frame().T).iloc[0].to_dict())
        n = int(mine["game_id"].nunique())
        rows[team] = {"Games": n, **{k: (v / n if k in SEASON_PER_GAME and n else v)
                                     for k, v in stats.items()}}
    df = pd.DataFrame.from_dict(rows, orient="index",
                                columns=SEASON_COLS + chart_cols)
    df.index.name = "Team"
    if side != "posteam":
        df = df.drop(columns=[c for c in SEASON_DEFENSE_SKIP if c in df.columns])
    return df


SEASON_MIN_PLAYS = 15  # a team needs this many plays in the selection to be ranked


def season_qualified(df: pd.DataFrame, min_plays: int = SEASON_MIN_PLAYS) -> pd.DataFrame:
    """The rows of a `season_team_table` with at least `min_plays` plays in
    all (Plays is per game): fewer leave rates to chance."""
    return df[(df["Plays"] * df["Games"]).round() >= min_plays]


def season_ranks(df: pd.DataFrame, lower_is_better: set = frozenset()) -> pd.DataFrame:
    """0–100 percentile of every cell within its column, 100 = best (the
    lowest in `lower_is_better`); NaN where the value is."""
    pct = df.apply(pd.to_numeric, errors="coerce").rank(pct=True, method="average") * 100
    for col in df.columns:
        if col in lower_is_better:
            pct[col] = 100.0 - pct[col] + 100.0 / max(df[col].notna().sum(), 1)
    return pct


def season_places(df: pd.DataFrame, lower_is_better: set = frozenset()) -> pd.DataFrame:
    """Each team's place in each column of `df`, 1 = best (ties share the
    better place); NaN where the value is."""
    return pd.DataFrame({col: pd.to_numeric(df[col], errors="coerce")
                         .rank(ascending=col in lower_is_better, method="min")
                         for col in df.columns}, index=df.index)


def style_place(values: pd.Series, team: str, of: bool = False) -> str:
    """`team`'s place in a style column (`CHART_STYLE`), from whichever end
    is nearer: "4th highest" or "2nd lowest", "highest" at the top (ties
    share the better place),
    with `of` " of 32"; "" where its value is missing. Says how often, not
    how good."""
    v = pd.to_numeric(values, errors="coerce")
    if team not in v.index or pd.isna(v[team]):
        return ""
    hi = int(v.rank(ascending=False, method="min")[team])
    lo = int(v.rank(ascending=True, method="min")[team])
    place, end = (hi, "highest") if hi <= lo else (lo, "lowest")
    label = end if place == 1 else f"{_ordinal(place)} {end}"  # "highest", not "1st highest"
    return f"{label} of {int(v.notna().sum())}" if of else label


def season_rank_label(df: pd.DataFrame, team: str, lower_is_better: set = frozenset()) -> pd.Series:
    """`team`'s place in each column of `df`, 1 = best: "5th of 32"; for the
    charting's choices (`CHART_STYLE`) how high or low it runs, "4th
    highest of 32"; none for the volumes."""
    places = season_places(df, lower_is_better)
    out = {}
    for col in df.columns:
        if col in CHART_STYLE:
            out[col] = style_place(df[col], team, of=True)
            continue
        place = places.at[team, col]
        if col in SEASON_VOLUME or pd.isna(place):
            out[col] = ""
            continue
        out[col] = f"{_ordinal(int(place))} of {int(places[col].notna().sum())}"
    return pd.Series(out)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


SEASON_TABLE_ALL = 10**6  # top_players / top_defenders: every player


def season_players(pbp: pd.DataFrame, kind: str, drop: frozenset = frozenset(),
                   teams=None) -> pd.DataFrame:
    """Every player's `top_players` line over `pbp`, one row per player and
    team (a traded player has one per team), with Team and the Games he
    had a play in. `teams` limits it to those offenses."""
    teams = sorted(pbp["posteam"].dropna().unique()) if teams is None else teams
    name = PLAYER_NAME_COL[kind]
    plays = _player_plays(pbp, kind)
    games = plays.groupby(["posteam", name])["game_id"].nunique()
    frames = []
    for team in teams:
        g = top_players(pbp, team, kind, SEASON_TABLE_ALL, drop=drop)
        if g.empty:
            continue
        g.insert(1, "Team", team)
        g.insert(2, "G", [int(games.get((team, p), 0)) for p in g["Player"]])
        frames.append(g)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("Yds", ascending=False, ignore_index=True)


def season_defenders(pbp: pd.DataFrame, drop: frozenset = frozenset(), teams=None) -> pd.DataFrame:
    """Every defender's `top_defenders` line over `pbp`, with Team and, where
    the data names tacklers, Tkl % (his share of the team's tackles)."""
    teams = sorted(pbp["defteam"].dropna().unique()) if teams is None else teams
    frames = []
    for team in teams:
        g = top_defenders(pbp, team, SEASON_TABLE_ALL, drop=drop)
        if not g.empty:
            g.insert(1, "Team", team)
            if "Tackles" in g.columns and g["Tackles"].sum():
                # His share of the team's tackles (every defender is listed).
                g.insert(g.columns.get_loc("Tackles") + 1, "Tkl %", g["Tackles"] / g["Tackles"].sum())
            frames.append(g)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(out.columns[2], ascending=False, ignore_index=True)


def season_situational(pbp: pd.DataFrame, side: str = "posteam",
                       venue: str | None = None) -> pd.DataFrame:
    """Every team's situational success over `pbp`: teams as rows (offenses,
    or with side="defteam" what each defense allowed), columns (situation,
    metric) over `SR_SITUATIONS` + `SR_SUBTOTALS` × `SR_METRICS`. `venue`
    keeps each team's home or away games (`venue_plays`)."""
    pbp = venue_plays(pbp, venue, side)
    pbp = pbp[pbp[side].notna() & pbp["posteam"].notna()]
    cols = {}
    for label, downs, (d_min, d_max) in SR_SITUATIONS + SR_SUBTOTALS:
        sit = pbp[_situation_mask(pbp, downs, d_min, d_max)]
        rows = {team: _situation_row(grp) for team, grp in sit.groupby(side)}
        for m in SR_METRICS:
            cols[(label, m)] = pd.Series({t: r[m] for t, r in rows.items()}, dtype=float)
    df = pd.DataFrame(cols)
    df.index.name = "Team"
    return df


def situational_distributions_from(table: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """A `season_situational()` table as the {situation: {metric: sorted
    values}} baselines `style_sr_table` colors by."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for (label, m), col in table.items():
        out.setdefault(label, {})[m] = np.sort(col.dropna().to_numpy(dtype=float))
    return out


# ---------- Opponent adjustment ----------
# A season's numbers adjusted for the opponents faced, as SRS does for
# points: an offense's value minus the average strength of the defenses it
# played, a defense's minus that of the offenses it played, iterated until
# both settle. A strength is a team's adjusted value minus the league mean,
# shrunk toward 0 by games / (games + SHRINK_GAMES) so a team seen only once
# or twice (a college team's FCS opponent) can't swing its opponents' numbers.
SHRINK_GAMES = 2
ADJUST_MAX_PASSES = 100
ADJUST_TOL = 1e-9
# Volumes (time of possession among them: how long a team had the ball, like
# its plays), a team's own penalties and the depth a passer chooses aren't
# down to the opponent, nor is where its drives start (the other team's punts
# and kickoffs, not its defense). Special teams and penalty EPA aren't in the
# defense table, so they stay as played too, and Total EPA is then the sum of
# its adjusted and unadjusted parts (opponent_adjust()).
# Luck and the middle eight stay as played: luck is chance by definition, and
# a few minutes a game is too few plays to adjust.
SEASON_ADJUST_SKIP = SEASON_VOLUME | {"TOP", "Penalties", "Penalty Yds", "aDoT", "Avg Start",
                                      *SEASON_EXTRA_ROWS}
# The team column whose defensive strength adjusts each player rate, and the
# scale between them (player SR% is in percent, team SR a fraction).
PLAYER_ADJUST = {"passing": {"SR%": ("Pass SR", 100.0), "EPA/play": ("Pass EPA/play", 1.0)},
                 "rushing": {"SR%": ("Rush SR", 100.0), "EPA/play": ("Rush EPA/play", 1.0)},
                 "receiving": {"EPA/play": ("Pass EPA/play", 1.0)}}


def season_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """Each game's two teams: one row per team per game (team, opp, and
    whether the team was at home)."""
    g = pbp.groupby("game_id")[["home_team", "away_team"]].first().reset_index()
    return pd.concat([
        g.rename(columns={"home_team": "team", "away_team": "opp"}).assign(home=True),
        g.rename(columns={"away_team": "team", "home_team": "opp"}).assign(home=False),
    ], ignore_index=True)[["game_id", "team", "opp", "home"]]


def venue_games(games: pd.DataFrame, venue: str | None) -> pd.DataFrame:
    """`season_games` rows for each team's home (venue "home_team") or away
    ("away_team") games; all of them for None."""
    return games if venue is None else games[games["home"] == (venue == "home_team")]


def game_epa(pbp: pd.DataFrame) -> pd.Series:
    """EPA/play per (game_id, offense) over `pbp`'s scrimmage plays and the
    ones a penalty wiped out, as Team stats' EPA/play takes it."""
    null_pass, null_rush = nullified_snaps(pbp)
    scrimmage = pbp[(pbp["pass_attempt"].fillna(0) == 1) | (pbp["rush_attempt"].fillna(0) == 1)
                    | null_pass | null_rush]
    return scrimmage["epa"].fillna(0).groupby([scrimmage["game_id"], scrimmage["posteam"]]).mean()


def team_schedule(games: pd.DataFrame, plays: pd.DataFrame, team: str,
                  upcoming: pd.DataFrame | None = None) -> pd.DataFrame:
    """`team`'s games in `games` (whole games, for the final score), in
    order: Week, Opp ("vs BUF" / "@ BUF"), Result ("W 27–20"), its offense's
    EPA/play, what its defense allowed and Net (offense − defense), over
    `plays` (the same games, maybe filtered to some situations). `_off_pct`
    / `_def_pct` are each one's 0–100 percentile (100 = best) among every
    team-game in `plays`, `_game_id` the game (for its link). Then its games
    in `upcoming` (`League.upcoming`'s rows), with the kickoff date as Result
    and no EPA or `_game_id`."""
    mine = games[(games["home_team"] == team) | (games["away_team"] == team)]
    cols = ["Week", "Opp", "Result", "Off EPA/play", "Def EPA/play", "Net", "_off_pct", "_def_pct",
            "_game_id"]
    rows = _played_rows(mine, plays, team) if not mine.empty else []
    if upcoming is not None and not upcoming.empty:
        ahead = upcoming[((upcoming["home_team"] == team) | (upcoming["away_team"] == team))
                         & ~upcoming["game_id"].isin(mine["game_id"])]
        for r in ahead.itertuples(index=False):
            home = r.home_team == team
            day = pd.to_datetime(r.game_date, errors="coerce")
            rows.append([
                str(r.week_label).removeprefix("Week "),
                f"{'vs' if home else '@'} {r.away_team if home else r.home_team}",
                "" if pd.isna(day) else f"{day:%a %b} {day.day}",
                np.nan, np.nan, np.nan, np.nan, np.nan, None,
            ])
    return pd.DataFrame(rows, columns=cols)


def _played_rows(mine: pd.DataFrame, plays: pd.DataFrame, team: str) -> list:
    """`team_schedule`'s rows for the games in `mine`."""
    g = mine.groupby("game_id").agg(
        week=("week", "first"), postseason=("postseason", "first"),
        home_team=("home_team", "first"), away_team=("away_team", "first"),
        home_pts=("total_home_score", "max"), away_pts=("total_away_score", "max"),
    ).reset_index().sort_values(["postseason", "week", "game_id"], kind="stable")
    epa = game_epa(plays)
    dist = np.sort(epa.dropna().to_numpy())
    rows = []
    for r in g.itertuples(index=False):
        home = r.home_team == team
        opp = r.away_team if home else r.home_team
        pts, opp_pts = (r.home_pts, r.away_pts) if home else (r.away_pts, r.home_pts)
        pts, opp_pts = int(pts or 0), int(opp_pts or 0)
        wlt = "W" if pts > opp_pts else "L" if pts < opp_pts else "T"
        off = epa.get((r.game_id, team), np.nan)
        def_ = epa.get((r.game_id, opp), np.nan)
        def_pct = percentile_of(def_, dist)
        rows.append([
            f"{int(r.week)}" + (" (post)" if r.postseason else ""),
            f"{'vs' if home else '@'} {opp}", f"{wlt} {pts}–{opp_pts}",
            off, def_, off - def_,
            percentile_of(off, dist), 100.0 - def_pct if pd.notna(def_pct) else np.nan,
            r.game_id,
        ])
    return rows


def faced(strength: pd.DataFrame, games: pd.DataFrame, teams) -> pd.DataFrame:
    """Each team's average opponent strength over its `games`."""
    s = strength.reindex(games["opp"]).set_axis(games["team"].to_numpy())
    return s.groupby(level=0).mean().reindex(teams).fillna(0.0)


def apply_strength(raw: pd.DataFrame, strength: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """`raw` (teams as rows) less the average strength of the opponents each
    team met in `games`, in the columns `strength` has: an `opponent_adjust`
    on a subset of games (a venue) with strengths from all of them. The
    subset's mean is kept."""
    cols = [c for c in strength.columns if c in raw.columns]
    out = raw.copy()
    adj = raw[cols].astype(float) - faced(strength[cols], games, raw.index)
    out[cols] = adj + (raw[cols].astype(float).mean() - adj.mean())
    return _total_epa_of_parts(out)


def _total_epa_of_parts(df: pd.DataFrame) -> pd.DataFrame:
    """An adjusted offense table with Total EPA made the sum of its parts
    again: Off. EPA is adjusted, special teams and penalty EPA aren't."""
    if {"Total EPA", *EPA_PARTS} <= set(df.columns):
        df["Total EPA"] = df[list(EPA_PARTS)].sum(axis=1, min_count=1)
    return df


def opponent_adjust(off: pd.DataFrame, def_: pd.DataFrame, games: pd.DataFrame,
                    skip: set = SEASON_ADJUST_SKIP):
    """Opponent-adjusted copies of a season's offense table `off` (what each
    team produced) and defense table `def_` (what each allowed), teams as
    rows, over the schedule `games` (`season_games`). Columns in both tables
    and not in `skip` are adjusted; the rest are left as they are. Returns
    (off_adj, def_adj, off_strength, def_strength); a strength is how far a
    team pushes its opponents' numbers, already shrunk."""
    cols = [c for c in off.columns if c in def_.columns and c not in skip
            and pd.api.types.is_numeric_dtype(off[c])]
    o, d = off[cols].astype(float), def_[cols].astype(float)
    m_off, m_def = o.mean(), d.mean()
    n = games.groupby("team").size()

    def _weight(idx) -> pd.Series:
        g = n.reindex(idx).fillna(0)
        return g / (g + SHRINK_GAMES)

    w_off, w_def = _weight(o.index), _weight(d.index)

    o_adj, d_adj = o.copy(), d.copy()
    for _ in range(ADJUST_MAX_PASSES):
        o_str = (o_adj - m_off).mul(w_off, axis=0)
        d_str = (d_adj - m_def).mul(w_def, axis=0)
        o_new = o - faced(d_str, games, o.index)
        d_new = d - faced(o_str, games, d.index)
        delta = max(float(np.nanmax(np.abs((o_new - o_adj).to_numpy()), initial=0)),
                    float(np.nanmax(np.abs((d_new - d_adj).to_numpy()), initial=0)))
        o_adj, d_adj = o_new, d_new
        if delta < ADJUST_TOL:
            break
    # Keep the league's mean where it was: adjusting moves teams, not the league.
    o_adj += m_off - o_adj.mean()
    d_adj += m_def - d_adj.mean()
    off_out, def_out = off.copy(), def_.copy()
    off_out[cols], def_out[cols] = o_adj, d_adj
    off_out = _total_epa_of_parts(off_out)
    return (off_out, def_out, (o_adj - m_off).mul(w_off, axis=0),
            (d_adj - m_def).mul(w_def, axis=0))


# What a season value can be. The adjustment is additive, so a team or player
# seen on a few plays (one situation or quarter, a back with two carries) can
# be pushed past either end of its stat's range: a success rate of -18% or
# 121%, -0.3 turnovers a game, more rushes and completions than plays, fewer
# QB hits than sacks (hits include sacks). Adjusted tables keep the nearest
# possible value.
SEASON_RATES = {"CMP%", "Pass SR", "Rush SR", "SR", "ED SR", "1st Down %", "3rd Down %", "RZ TD%",
                "Explosive %", "RZ Trip TD%", "Havoc %", "Avail Yds %",
                *(set(LINE_ROWS) - LINE_COUNT_ROWS), *CHART_RATES}  # fractions, 0–1
SEASON_PERCENTS = {"SR%", "Pass SR%", "Rush SR%"}     # players' and situations', 0–100
# Per game (Pts/Drive, Plays/Drive and Pts/Opp per drive), never below 0. Rush+Comp also lies between the row's Rush Plays and
# Plays, which stay as played; turnovers and lost possessions have no ceiling (a special-teams fumble
# isn't on a play from scrimmage).
SEASON_COUNTS = {"Rush+Comp", "Turnovers", "Lost Poss.", "Pts/Drive", "Plays/Drive", "Scoring Opps",
                 "Pts/Opp"}


def possible_values(df: pd.DataFrame) -> pd.DataFrame:
    """A season team table, `season_situational()` table (columns
    (situation, metric)) or season players table with each value moved into
    its stat's range (`SEASON_RATES`, `SEASON_PERCENTS`, `SEASON_COUNTS`) and,
    in a team table, into the range its row allows: Rush+Comp between Rush
    Plays and Plays, QB Hit % at least Sack %. Other stats, EPA among them,
    have none."""
    out = df.copy()
    for col in df.columns:
        stat = col[1] if isinstance(col, tuple) else col
        if stat in SEASON_RATES:
            out[col] = out[col].clip(0.0, 1.0)
        elif stat in SEASON_PERCENTS:
            out[col] = out[col].clip(0.0, 100.0)
        elif stat in SEASON_COUNTS:
            out[col] = out[col].clip(lower=0.0)
    if {"Rush+Comp", "Rush Plays", "Plays"} <= set(out.columns):
        out["Rush+Comp"] = out["Rush+Comp"].clip(out["Rush Plays"], out["Plays"], axis=0)
    if {"QB Hit %", "Sack %"} <= set(out.columns):
        out["QB Hit %"] = out["QB Hit %"].clip(lower=out["Sack %"], axis=0)
    return out


def adjust_players(df: pd.DataFrame, pbp: pd.DataFrame, kind: str,
                   def_strength: pd.DataFrame) -> pd.DataFrame:
    """A `season_players()` table with its rates (`PLAYER_ADJUST`) less the
    average strength of the defenses each player's plays came against,
    weighted by his plays against each."""
    if df.empty:
        return df
    name = PLAYER_NAME_COL[kind]
    plays = _player_plays(pbp, kind)
    per_def = plays.groupby(["posteam", name, "defteam"]).size().rename("n").reset_index()
    out = df.copy()
    key = pd.MultiIndex.from_arrays([out["Team"], out["Player"]])
    for col, (team_col, scale) in PLAYER_ADJUST[kind].items():
        if col not in out.columns or team_col not in def_strength.columns:
            continue
        s = per_def.assign(_s=per_def["defteam"].map(def_strength[team_col]).fillna(0.0) * scale)
        faced = (s["_s"] * s["n"]).groupby([s["posteam"], s[name]]).sum() / \
            s.groupby(["posteam", name])["n"].sum()
        out[col] = (out[col] - faced.reindex(key).fillna(0.0).to_numpy()).round(
            1 if col == "SR%" else 2)
        if col == "EPA/play" and "Total EPA" in out.columns:
            # The total less the strength of each defense, once per play against it.
            faced_sum = (s["_s"] * s["n"]).groupby([s["posteam"], s[name]]).sum()
            out["Total EPA"] = (out["Total EPA"]
                                - faced_sum.reindex(key).fillna(0.0).to_numpy()).round(1)
    return out


def season_player_distributions(players: dict[str, pd.DataFrame],
                                min_plays: dict[str, int]) -> dict[str, dict[str, np.ndarray]]:
    """The leaders' rates (`PLAYER_RATE_COLS`) over the season tables'
    players with at least `min_plays[kind]` plays: `player_distributions()`'s
    shape, for `style_player_table`."""
    out = {}
    for kind, df in players.items():
        if df.empty:
            out[kind] = {}
            continue
        q = df[df[PLAYER_VOLUME_COL[kind]] >= min_plays[kind]]
        out[kind] = {c: np.sort(q[c].dropna().to_numpy(dtype=float))
                     for c in [*PLAYER_RATE_COLS[kind], *NGS_RATE_COLS.get(kind, [])]
                     if c in q.columns}
        if kind == "passing" and "Scr" in q.columns:
            enough = q[q["Scr"] >= SCRAMBLE_MIN_PLAYS]
            out[kind].update({c: np.sort(enough[c].dropna().to_numpy(dtype=float))
                              for c in SCRAMBLE_RATE_COLS})
    return out


# ---------- Next Gen Stats (NFL) ----------
# The NFL's player-tracking stats, as nflverse publishes them: one row per
# player and week, and week 0 for the regular season. A week lists only the
# players who met NGS's minimum that game (about 15 attempts, 10 carries or 5
# targets), so
# summing weeks misses a backup's games; week 0 counts every snap.
# Columns added to the Player stats leaderboards, in order: passing keeps to
# time to throw and air yards (aDOT is the table's own, so NGS's intended air
# yards would repeat it); receiving and rushing take every NGS rate (their
# counts are the table's Tgt/Rec/Yds/TD and Att/Yds/TD already). NGS's
# rushing lists running backs only, from 10 carries a game.
NGS_COLS = {
    "passing": ["TTT", "CAY", "AYD", "AYTS", "Long CAD"],
    "rushing": ["Eff", "8+D%", "TLOS", "YPC", "xYPC", "RYOE", "RYOE/att", "ROE%"],
    "receiving": ["Cush", "Sep", "IAY", "TAY%", "Catch%", "YAC/R", "xYAC/R", "+YAC/R"],
}
# The leaderboards' own columns, for the players chart's captions.
PLAYER_GLOSSARY = {
    "passing": {
        "G": "games", "Att": "dropbacks (sacks included)", "Yds": "passing yards",
        "TD": "touchdown passes", "INT": "interceptions",
        "aDOT": "average depth of target (air yards per attempt)", "Sacks": "sacks taken",
        "Hits": "QB hits taken", "SR%": "success rate (share of plays with EPA > 0)",
        "EPA/play": "expected points added per play", "Total EPA": "EPA added over all his plays",
        "Scr": "scrambles", "Scr SR%": "success rate on his scrambles",
        "Scr EPA/play": "expected points added per scramble",
    },
    "rushing": {
        "G": "games", "Att": "carries (no kneels)", "Yds": "rushing yards",
        "TD": "rushing touchdowns", "Stuffed": "carries for no gain or a loss",
        "SR%": "success rate (share of carries with EPA > 0)",
        "EPA/play": "expected points added per carry", "Total EPA": "EPA added over all his carries",
    },
    "receiving": {
        "G": "games", "Tgt": "targets", "Rec": "receptions", "Yds": "receiving yards",
        "YAC": "yards after catch", "aDOT": "average depth of target (air yards per target)",
        "TD": "touchdown catches", "Exp": "catches of 20+ yards",
        "EPA/play": "expected points added per target", "Total EPA": "EPA added over all his targets",
    },
}
# Which way is good for the players chart's colors; the rest are style or
# volume, not good or bad.
SCATTER_HIGHER_IS_BETTER = {*SCRAMBLE_RATE_COLS, "EPA/play", "Total EPA", "SR%", "Yds", "TD", "Cmp%", "CPOE",
                            "Rec", "YAC", "Exp", "Sep", "Catch%", "YAC/R", "+YAC/R",
                            "YPC", "RYOE", "RYOE/att", "ROE%"}
SCATTER_LOWER_IS_BETTER = {"INT", "Sacks", "Hits", "Stuffed"}
# NGS numbers the Player stats chart can plot but the leaderboard
# doesn't show (passing keeps to time to throw and air yards there).
NGS_CHART_COLS = {"passing": ["Cmp%", "xCmp%", "CPOE", "Aggr%"]}
# What each column is, for captions.
NGS_GLOSSARY = {
    "Cmp%": "completion % (NGS)",
    "xCmp%": "expected completion % (NGS's model)",
    "CPOE": "completion % over expected (NGS)",
    "Aggr%": "aggressiveness (share of throws into tight windows)",
    "TTT": "time to throw (s, snap to release)",
    "CAY": "completed air yards per completion",
    "AYD": "air yards differential (CAY less intended air yards per attempt)",
    "AYTS": "air yards to the sticks (intended air yards past the first-down line)",
    "Long CAD": "longest completed air distance (yds the ball flew)",
    "Cush": "cushion (yds to the nearest defender at the snap)",
    "Sep": "separation (yds to the nearest defender at the catch or incompletion)",
    "IAY": "intended air yards per target",
    "TAY%": "share of the team's intended air yards",
    "Catch%": "catches per target",
    "YAC/R": "yards after catch per reception",
    "xYAC/R": "expected YAC per reception",
    "+YAC/R": "YAC over expected per reception",
    "Eff": "efficiency (yds run per yard gained; lower is more north-south)",
    "8+D%": "share of carries against 8+ defenders in the box",
    "TLOS": "time to the line of scrimmage (s)",
    "YPC": "yards per carry (NGS)",
    "xYPC": "expected yards per carry (NGS's model)",
    "RYOE": "rushing yards over expected (NGS's model, not the team tables' RYOE)",
    "RYOE/att": "rushing yards over expected per carry (NGS)",
    "ROE%": "share of carries that beat their expected yards",
}
# The ones that are better higher, colored like the leaders' rates.
NGS_RATE_COLS = {"receiving": ["Sep", "Catch%", "+YAC/R"], "rushing": ["RYOE/att", "ROE%"]}
NGS_FORMATS = {"Cmp%": "{:.1f}%", "xCmp%": "{:.1f}%", "CPOE": "{:+.1f}", "Aggr%": "{:.1f}%",
               "TTT": "{:.2f}", "CAY": "{:.1f}", "AYD": "{:+.1f}", "AYTS": "{:+.1f}",
               "Long CAD": "{:.1f}", "Cush": "{:.1f}", "Sep": "{:.1f}", "IAY": "{:.1f}",
               "TAY%": "{:.1f}%", "Catch%": "{:.1f}%", "YAC/R": "{:.1f}", "xYAC/R": "{:.1f}",
               "+YAC/R": "{:+.1f}", "Eff": "{:.2f}", "8+D%": "{:.1f}%", "TLOS": "{:.2f}",
               "YPC": "{:.1f}", "xYPC": "{:.1f}", "RYOE": "{:+.0f}", "RYOE/att": "{:+.2f}",
               "ROE%": "{:.1f}%"}
# NGS's team abbreviations where nflverse play-by-play's differ.
NGS_TEAM_FIX = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS"}


def _wmean(x: pd.Series, w: pd.Series) -> pd.Series:
    """`x` averaged with weights `w` per (gsis_id, team) of their index's
    rows; NaN where the weights add to 0."""
    keys = [x.index.get_level_values(0), x.index.get_level_values(1)]
    num = (x.fillna(0.0) * w).where(w > 0, 0.0).groupby(keys).sum()
    den = w.where(w > 0, 0.0).groupby(keys).sum()
    return num / den.where(den > 0)


def _ngs_columns(rows: pd.DataFrame, kind: str, team_iay: pd.Series | None = None) -> pd.DataFrame:
    """NGS rows (weeks, or a week-0 season row) → one row per (gsis_id,
    team) with `NGS_COLS[kind]`: averages weighted by the plays behind them,
    so a single row comes back as it was. TAY% is the player's intended air
    yards over `team_iay[team]` (the team's in the same games); without it,
    the rows' own share (a season row's)."""
    r = rows.set_index(["player_gsis_id", "team"])
    keys = [r.index.get_level_values(0), r.index.get_level_values(1)]
    if kind == "passing":
        att, comp = r["attempts"].astype(float), r["completions"].astype(float)
        out = pd.DataFrame({
            "TTT": _wmean(r["avg_time_to_throw"], att),
            "CAY": _wmean(r["avg_completed_air_yards"], comp),
            "AYTS": _wmean(r["avg_air_yards_to_sticks"], att),
            "Long CAD": r["max_completed_air_distance"].groupby(keys).max(),
        })
        out.insert(2, "AYD", out["CAY"] - _wmean(r["avg_intended_air_yards"], att))
        out["Cmp%"] = comp.groupby(keys).sum() / att.groupby(keys).sum().where(lambda v: v > 0) * 100
        out["xCmp%"] = _wmean(r["expected_completion_percentage"], att)
        out["CPOE"] = out["Cmp%"] - out["xCmp%"]
        out["Aggr%"] = _wmean(r["aggressiveness"], att)
    elif kind == "rushing":
        att = r["rush_attempts"].astype(float)
        car = att.groupby(keys).sum().where(lambda v: v > 0)
        out = pd.DataFrame({
            "Eff": _wmean(r["efficiency"], att),
            "8+D%": _wmean(r["percent_attempts_gte_eight_defenders"], att),
            "TLOS": _wmean(r["avg_time_to_los"], att),
            "YPC": _wmean(r["avg_rush_yards"], att),
            "xYPC": r["expected_rush_yards"].groupby(keys).sum() / car,
            "RYOE": r["rush_yards_over_expected"].groupby(keys).sum(),
            "RYOE/att": _wmean(r["rush_yards_over_expected_per_att"], att),
            "ROE%": _wmean(r["rush_pct_over_expected"], att) * 100,
        })
    else:
        tgt, rec = r["targets"].astype(float), r["receptions"].astype(float)
        yac, xyac = _wmean(r["avg_yac"], rec), _wmean(r["avg_expected_yac"], rec)
        if team_iay is None:
            tay = _wmean(r["percent_share_of_intended_air_yards"], tgt)
        else:
            own = (r["avg_intended_air_yards"].fillna(0.0) * tgt).groupby(keys).sum()
            tay = own / own.index.get_level_values(1).map(team_iay).to_numpy() * 100
        out = pd.DataFrame({
            "Cush": _wmean(r["avg_cushion"], tgt),
            "Sep": _wmean(r["avg_separation"], tgt),
            "IAY": _wmean(r["avg_intended_air_yards"], tgt),
            "TAY%": tay,
            "Catch%": rec.groupby(keys).sum() / tgt.groupby(keys).sum().where(lambda s: s > 0) * 100,
            "YAC/R": yac, "xYAC/R": xyac, "+YAC/R": yac - xyac,
        })
    return out.rename_axis(["gsis_id", "team"])


def team_games(pbp: pd.DataFrame, venue: str | None = None) -> pd.DataFrame:
    """One row per team and game in `pbp`: team, week, postseason; each
    team's home (venue "home_team") or away ("away_team") games only, or all."""
    g = pbp.groupby("game_id").agg(week=("week", "first"), postseason=("postseason", "first"),
                                   home_team=("home_team", "first"), away_team=("away_team", "first"))
    sides = [s for s in ("home_team", "away_team") if venue in (None, s)]
    return pd.concat([g.rename(columns={s: "team"})[["team", "week", "postseason"]] for s in sides],
                     ignore_index=True)


def ngs_season(ngs: pd.DataFrame, kind: str, games: pd.DataFrame, post_weeks,
               whole_season: bool) -> pd.DataFrame:
    """NGS's `kind` stats per (gsis_id, team) over the team-games `games`
    (`team_games()`) as `NGS_COLS[kind]` plus the chart's `NGS_CHART_COLS`. With `whole_season` (the selection
    is every regular-season week, all venues) a player's week-0 row stands,
    since the weeks leave out his games under NGS's minimum; otherwise, and
    for a player traded during it (week 0 is both teams'), his weeks in the
    selection. `post_weeks`: the play-by-play's postseason weeks, which NGS
    numbers without the Pro Bowl's; they're matched in order."""
    if ngs.empty or kind not in NGS_COLS:
        return pd.DataFrame(columns=NGS_COLS.get(kind, []) + NGS_CHART_COLS.get(kind, []))
    n = ngs.assign(team=ngs["team_abbr"].replace(NGS_TEAM_FIX),
                   postseason=ngs["season_type"] == "POST")
    weekly = n[n["week"] > 0]
    ngs_post = sorted(weekly.loc[weekly["postseason"], "week"].unique())
    to_pbp = dict(zip(ngs_post, sorted(post_weeks)))
    weekly = weekly.assign(week=np.where(weekly["postseason"], weekly["week"].map(to_pbp),
                                         weekly["week"]))
    games = games[["team", "week", "postseason"]].drop_duplicates()
    picked = weekly.merge(games, on=["team", "week", "postseason"])
    team_iay = None
    if kind == "receiving":
        # TAY% is of the team's intended air yards in all its games, the ones a
        # player isn't listed in too, as NGS's season share is. A team's in a
        # week is any listed receiver's over his share of it.
        share = weekly["percent_share_of_intended_air_yards"] / 100
        own = weekly["avg_intended_air_yards"].fillna(0.0) * weekly["targets"]
        week_iay = ((own / share.where(share != 0))
                    .groupby([weekly["team"], weekly["week"], weekly["postseason"]]).median()
                    .rename("iay").reset_index())
        team_iay = week_iay.merge(games, on=["team", "week", "postseason"]).groupby("team")["iay"].sum()
    out = (_ngs_columns(picked, kind, team_iay) if not picked.empty
           else pd.DataFrame(columns=NGS_COLS[kind] + NGS_CHART_COLS.get(kind, [])))
    if whole_season:
        reg = weekly[~weekly["postseason"]]
        traded = set(reg.loc[reg.groupby("player_gsis_id")["team"].transform("nunique") > 1,
                             "player_gsis_id"])
        season = n[(n["week"] == 0) & ~n["postseason"] & ~n["player_gsis_id"].isin(traded)]
        if not season.empty:
            whole = _ngs_columns(season, kind)
            out = pd.concat([whole, out[~out.index.get_level_values(0).isin(
                whole.index.get_level_values(0))]])
    return out[NGS_COLS[kind] + NGS_CHART_COLS.get(kind, [])]


def with_nextgen(df: pd.DataFrame, ngs: pd.DataFrame, ids: pd.DataFrame) -> pd.DataFrame:
    """A `season_players()` table with `ngs`'s columns (`ngs_season()`)
    appended, matched by gsis id through `ids` (`player_ids()`); NaN for a
    player NGS doesn't list."""
    if df.empty or ngs.empty or ids.empty:
        return df
    gsis = df.merge(ids.rename(columns={"team": "Team", "name": "Player"}),
                    on=["Team", "Player"], how="left")["gsis_id"]
    key = pd.MultiIndex.from_arrays([gsis, df["Team"]])
    vals = ngs.reindex(key)
    if vals.notna().sum().sum() == 0:
        return df
    return pd.concat([df.reset_index(drop=True), vals.reset_index(drop=True)], axis=1).set_axis(
        df.index)


# ---------- Season comparison ----------
# The Team stats and Player stats pages set the season against
# earlier ones (NFL): the same selection (games, weeks, situation, venue,
# Raw / Opponent-adjusted) taken over each picked season.
# How a change is written: relative to the earlier value, or as the difference.
COMPARE_MODES = {"%": "pct", "Normal": "abs"}
# Franchises that moved: today's abbreviation → the one in older seasons' data.
FRANCHISE_MOVES = {"LV": "OAK", "LAC": "SD", "LA": "STL"}
# A change this large (relative) gets the strongest green or red.
COMPARE_FULL_PCT = 25.0
# Per leaderboard, the columns where less is better, for the colors (a
# passer's interceptions are bad, a defender's good).
PLAYER_LOWER_IS_BETTER = {"passing": {"INT", "Sacks", "Hits"}, "rushing": {"Stuffed"},
                          "receiving": set(), "defenders": set(), "kicking": set(),
                          "punting": {"TB", "Blk"}}
# Player columns a change in isn't good or bad.
PLAYER_COMPARE_STYLE = {"G", "Scr", "aDOT", "Att", "Tgt", "Car", "Punts", "FGA", "TTT", "CAY", "AYD", "AYTS",
                        "Long CAD", "Cush", "IAY", "TAY%", "8+D%", "TLOS", "Eff"}


def variation(cur, prev, mode: str = "pct"):
    """`cur` against `prev`: their difference (`mode` "abs"), or the change
    as a percent of |prev| ("pct"; NaN where prev is 0). Scalars or Series."""
    cur, prev = pd.to_numeric(cur, errors="coerce"), pd.to_numeric(prev, errors="coerce")
    diff = cur - prev
    if mode == "abs":
        return diff
    base = abs(prev)
    if np.ndim(base):
        return (diff / base.where(base > 0)) * 100
    return diff / base * 100 if base > 0 else np.nan


def compare_team(team: str, table: pd.DataFrame) -> str | None:
    """`team` as it's named in an earlier season's `table` (a moved franchise
    under its old abbreviation), or None if it isn't there."""
    for t in (team, FRANCHISE_MOVES.get(team)):
        if t is not None and t in table.index:
            return t
    return None


def team_season_compare(current: pd.Series, earlier: dict[int, pd.Series | None], season: int,
                        mode: str = "pct") -> pd.DataFrame:
    """One team's season (`current`, a `season_team_table` row) against the
    same team's `earlier` seasons ({season: row, or None if it has none}):
    one row per stat, a column for `season`'s value, then per earlier season
    (newest first) its value and the change from it (`variation`), named
    "{year}" and "Δ {year}" ("Δ% {year}" in "pct" mode)."""
    out = pd.DataFrame({str(season): pd.to_numeric(current, errors="coerce")})
    tag = "Δ%" if mode == "pct" else "Δ"
    for year in sorted(earlier, reverse=True):
        row = earlier[year]
        prev = (pd.to_numeric(row, errors="coerce").reindex(out.index) if row is not None
                else pd.Series(np.nan, index=out.index))
        out[str(year)] = prev
        out[f"{tag} {year}"] = variation(out[str(season)], prev, mode)
    out.index.name = "Stat"
    return out


# Stats that sit near 0 or below it, where a relative change says little: a
# comparison is colored by the difference instead, strongest at this much
# (Total EPA is a player's season total; a team's per game comes out muted).
COMPARE_ABS_FULL = {"EPA/play": 0.15, "CPOE": 4.0, "RYOE/att": 0.5, "Total EPA": 30.0,
                    "FG EPA": 5.0, "Punt EPA": 10.0, "Off. EPA": 6.0, "ST EPA": 2.0,
                    "Penalty EPA": 2.0, "M8 Pts": 2.0, "M8 Margin": 2.0,
                    "TO Luck": 0.3, "Luck Pts": 1.5}


def compare_strength(stat: str, cur, prev) -> float:
    """How strongly a comparison cell is colored, −1 … 1 (the sign is the
    direction of the change, not better or worse): the difference over
    `COMPARE_ABS_FULL` for stats near 0 (any "… EPA/play"), else the
    relative change over `COMPARE_FULL_PCT`. NaN without both values."""
    full = COMPARE_ABS_FULL.get("EPA/play" if stat.endswith("EPA/play") else stat)
    v = (variation(cur, prev, "abs") / full if full
         else variation(cur, prev, "pct") / COMPARE_FULL_PCT)
    return float(np.clip(v, -1, 1)) if pd.notna(v) else np.nan


def teams_season_compare(current: pd.DataFrame, earlier: dict[int, pd.DataFrame], stats: list[str],
                         season: int, mode: str = "pct") -> pd.DataFrame:
    """Every team in `current` (a `season_team_table`, in its order) against
    its own `earlier` seasons ({season: that season's table}): per stat its
    value this season and, per earlier season (newest first), that season's
    value ("{stat} '{yy}") and the change ("Δ '{yy}" or "Δ% '{yy}",
    `variation`); NaN where the team has no row that season (a moved
    franchise is found under its old abbreviation, `compare_team`).
    `_`-prefixed columns carry each change's `compare_strength`."""
    out = pd.DataFrame(index=current.index)
    tag = "Δ%" if mode == "pct" else "Δ"
    years = sorted(earlier, reverse=True)
    prev_rows = {}
    for y in years:
        table = earlier[y]
        names = [compare_team(t, table) for t in current.index]
        prev_rows[y] = pd.DataFrame([table.loc[n] if n else pd.Series(dtype=float) for n in names],
                                    index=current.index).reindex(columns=table.columns)
    for stat in stats:
        cur = pd.to_numeric(current[stat], errors="coerce")
        out[stat] = cur
        for y in years:
            prev = prev_rows[y]
            pv = (pd.to_numeric(prev[stat], errors="coerce") if stat in prev.columns
                  else pd.Series(np.nan, index=out.index))
            yy = f"'{y % 100:02d}"
            out[f"{stat} {yy}"] = pv
            out[f"{stat} {tag} {yy}"] = variation(cur, pv, mode)
            out[f"_pct {stat} {yy}"] = [compare_strength(stat, c, v) for c, v in zip(cur, pv)]
    return out


def _player_keys(df: pd.DataFrame, ids: pd.DataFrame | None) -> pd.Series:
    """Each leaderboard row's identity across seasons: its gsis id where
    `ids` (`player_ids`) has one, else "name:{Player}"."""
    names = "name:" + df["Player"].astype(str)
    if ids is None or ids.empty or df.empty:
        return names.set_axis(df.index)
    gsis = df.merge(ids.rename(columns={"team": "Team", "name": "Player"}),
                    on=["Team", "Player"], how="left")["gsis_id"].set_axis(df.index)
    return gsis.where(gsis.notna(), names)


def _earlier_rows(df: pd.DataFrame, prev: pd.DataFrame, cur_ids, prev_ids, volume: str | None):
    """`prev`'s row for each of `df`'s players (NaN where none): by gsis id
    where he has one; without an id by name, where one player in all of
    `prev` has it, else the same team's (a moved franchise's old
    abbreviation counts); a traded player's busiest row."""
    if prev.empty:
        return pd.DataFrame(index=df.index, columns=prev.columns)
    prev = prev.assign(_key=_player_keys(prev, prev_ids))
    if volume in prev.columns:
        prev = prev.sort_values(volume, ascending=False, kind="stable")
    by_key = prev.drop_duplicates("_key").set_index("_key")
    unique_names = prev["Player"].value_counts()
    unique_names = set(unique_names.index[unique_names == 1])
    by_team = prev.drop_duplicates(["Team", "Player"]).set_index(["Team", "Player"])
    keys = _player_keys(df, cur_ids)
    rows = []
    for idx, key in keys.items():
        name, team = df.at[idx, "Player"], df.at[idx, "Team"]
        by_id = not str(key).startswith("name:")
        hit = by_key.loc[key] if by_id and key in by_key.index else None
        if hit is None and not by_id and name in unique_names:
            hit = prev[prev["Player"] == name].iloc[0]
        if hit is None:  # a shared name: the same team's (with no id of its own there)
            for t in (team, FRANCHISE_MOVES.get(team)):
                if t is not None and (t, name) in by_team.index:
                    row = by_team.loc[(t, name)]
                    if not by_id or str(row["_key"]).startswith("name:"):
                        hit = row
                    break
        rows.append(hit if hit is not None else pd.Series(dtype=object))
    return pd.DataFrame(rows, index=df.index).reindex(columns=prev.columns)


def player_season_compare(df: pd.DataFrame, earlier: dict[int, pd.DataFrame], stats: list[str],
                          season: int, mode: str = "pct", ids: dict | None = None,
                          volume: str | None = None) -> pd.DataFrame:
    """A leaderboard's players (`df`, `season_players` / `season_defenders` /
    `season_kickers` / `season_punters` rows) against their own `earlier`
    seasons ({season: that season's same leaderboard}): Player, Team, then
    per stat its value this season and, per earlier season (newest first),
    that season's value ("{stat} '{yy}") and the change ("Δ '{yy}" or
    "Δ% '{yy}", `variation`). A player is found by gsis id (`ids`, {season:
    `player_ids`}) where there is one, else by name (`_earlier_rows`); NaN
    where he has no row that season. `_`-prefixed columns carry each
    change's `compare_strength` for the colors."""
    ids = ids or {}
    out = df[["Player", "Team"]].copy()
    tag = "Δ%" if mode == "pct" else "Δ"
    years = sorted(earlier, reverse=True)
    prev_rows = {y: _earlier_rows(df, earlier[y], ids.get(season), ids.get(y), volume) for y in years}
    for stat in stats:
        cur = pd.to_numeric(df[stat], errors="coerce") if stat in df.columns else np.nan
        out[stat] = cur
        for y in years:
            prev = prev_rows[y]
            pv = (pd.to_numeric(prev[stat], errors="coerce") if stat in prev.columns
                  else pd.Series(np.nan, index=df.index))
            yy = f"'{y % 100:02d}"
            out[f"{stat} {yy}"] = pv
            out[f"{stat} {tag} {yy}"] = variation(out[stat], pv, mode)
            out[f"_pct {stat} {yy}"] = [compare_strength(stat, c, p)
                                        for c, p in zip(out[stat], pv)]
    return out


# ---------- Matchup ----------
# The Matchup page sets two teams' season tables (season_team_table, ranked
# among the season's teams) against each other for a game not played yet.
# Head to head compares like with like (offense with offense, defense with
# defense); a matchup sets one team's offense against the other's defense.
MATCHUP_ROWS = ["EPA/play", "Pass EPA/play", "Rush EPA/play", "Pass SR", "Rush SR", "ED SR", "CMP%",
                "CPOE", "aDoT", "RYOE/att", "Yds/Play", "Explosive %", "1st Down %", "3rd Down %", "RZ TD%",
                "Pts/Drive", "RZ Trip TD%", "Turnovers", "Lost Poss.", "Sack %", "QB Hit %",
                "Stuff %", "Explosive Run %", "Power Success %", "Total Yds", "Pass Yds", "Rush Yds", "Plays"]


def matchup_stats(table: pd.DataFrame, missing=frozenset()) -> list[str]:
    """`MATCHUP_ROWS` less what the league's data can't fill: QB Hit % where
    the feed has no QB hits (`missing`, it would only repeat Sack %), and
    any stat with no value for any team in `table` (college's CPOE)."""
    return [r for r in MATCHUP_ROWS
            if not (r == "QB Hit %" and "QB Hits" in missing)
            and not (r in table.columns and table[r].isna().all())]


# The Matchup page's Charting table (FTN's, NFL 2022 on): each call next to how
# the offense does on it, then the throws, then the rest of the offense's style.
MATCHUP_CHART_ROWS = ["PA %", "PA EPA/play", "Blitz %", "Blitz EPA/play", "Rushers", "8+ Box %",
                      "Catchable %", "Drop %", "INT-worthy %", "Motion %", "Under C %",
                      "No-huddle %", "RPO %", "Screen %"]


def matchup_chart_stats(table: pd.DataFrame) -> list[str]:
    """`MATCHUP_CHART_ROWS` that `table` has values for: none without FTN's
    charting (college, NFL before 2022, or not published yet)."""
    return [r for r in MATCHUP_CHART_ROWS if r in table.columns and table[r].notna().any()]


# Shown but never given an edge: how much a team plays and how deep it
# throws are its style, not good or bad.
MATCHUP_STYLE = SEASON_VOLUME | {"aDoT"}
EDGE_EVEN = 5  # percentile points: a smaller edge is shown as even
# How much of the offense's and the defense's distance from the league
# average Proj. keeps. tools/validate_matchup.py fits how far games landed
# from the average, per stat, against the unshrunk sum: 0.23–0.67 in 2024
# and 2025 for every stat but 2025's turnovers (0.06) and lost possessions
# (0.18); EPA/play 0.50 and 0.63. Half, for every stat.
PROJ_SHRINK = 0.5
# The order the down-and-distance rows are shown in, and the plays each side
# needs in a situation for it to get an edge.
MATCHUP_SITUATIONS = ["Early · Short", "Early · Medium", "Early · Long", "Early · Total",
                      "Late · Short", "Late · Medium", "Late · Long", "Late · Total"]
SITUATION_MIN_PLAYS = 10


def edge_label(edge: float, plus: str, minus: str) -> str:
    """An edge in percentile points as who has it: "KC 25" (`plus` when
    above 0, `minus` below), "Even" under `EDGE_EVEN`, "" for none."""
    if pd.isna(edge):
        return ""
    if abs(edge) < EDGE_EVEN:
        return "Even"
    return f"{plus if edge > 0 else minus} {abs(edge):.0f}"


def _place(places: pd.DataFrame, team: str, col: str) -> str:
    p = places.at[team, col] if col in places.columns else np.nan
    return "" if pd.isna(p) else _ordinal(int(p))


def _matchup_place(table: pd.DataFrame, places: pd.DataFrame, team: str, stat: str) -> str:
    """A matchup table's place: "5th" (1 = best), "4th highest" for the
    charting's choices (`style_place`), none for the other style stats."""
    if stat in CHART_STYLE:
        return style_place(table[stat], team)
    return "" if stat in MATCHUP_STYLE else _place(places, team, stat)


def head_to_head(table: pd.DataFrame, away: str, home: str, side: str = "posteam",
                 rows: list[str] = MATCHUP_ROWS) -> pd.DataFrame:
    """Two teams' rows of a season team table (`side` posteam: offenses,
    defteam: what each defense allowed), one row per stat in `rows` that
    the table has: Away and Home (values), their places among the table's
    teams ("5th"), Δ (away − home, in the stat's units) and `_away_pct` /
    `_home_pct` (percentile among the teams, 100 = best; NaN for style
    stats, `MATCHUP_STYLE`)."""
    lower = season_lower_is_better(side)
    pct, places = season_ranks(table, lower), season_places(table, lower)
    out = []
    for stat in [r for r in rows if r in table.columns]:
        a, h = table.at[away, stat], table.at[home, stat]
        style = stat in MATCHUP_STYLE
        out.append({"Stat": stat, "Away": a, "Away rank": _matchup_place(table, places, away, stat),
                    "Home": h, "Home rank": _matchup_place(table, places, home, stat),
                    "Δ": a - h,
                    "_away_pct": np.nan if style else pct.at[away, stat],
                    "_home_pct": np.nan if style else pct.at[home, stat]})
    return pd.DataFrame(out).set_index("Stat")


def matchup_table(off: pd.DataFrame, def_: pd.DataFrame, offense: str, defense: str,
                  rows: list[str] = MATCHUP_ROWS, lineup: pd.Series | None = None) -> pd.DataFrame:
    """`offense`'s offense (a row of the season offense table `off`)
    against `defense`'s defense (a row of `def_`, what each defense
    allowed), one row per stat in `rows` both tables have: Offense and
    Defense (values), their places among the tables' teams, League (the
    average of both tables' teams), Edge (the offense's percentile less the
    defense's, both 100 = best: above 0 the offense has the edge; NaN for
    style stats, `MATCHUP_STYLE`, whose places are none or, for the
    charting's choices, "4th highest") and Proj. (the league average plus the
    offense's and the defense's distances from it, times `PROJ_SHRINK`: a
    guess at the stat in this game), plus `_off_pct` / `_def_pct`. With
    `lineup` (`lineup_adjustment()`), also "w/ lineup": Proj. plus it, for
    the stats it has (NaN for the rest)."""
    off_lower, def_lower = season_lower_is_better("posteam"), season_lower_is_better("defteam")
    off_pct, def_pct = season_ranks(off, off_lower), season_ranks(def_, def_lower)
    off_places, def_places = season_places(off, off_lower), season_places(def_, def_lower)
    out = []
    for stat in [r for r in rows if r in off.columns and r in def_.columns]:
        o, d = off.at[offense, stat], def_.at[defense, stat]
        league = (off[stat].mean() + def_[stat].mean()) / 2
        style = stat in MATCHUP_STYLE
        p_off = np.nan if style else off_pct.at[offense, stat]
        p_def = np.nan if style else def_pct.at[defense, stat]
        out.append({"Stat": stat, "Offense": o, "Off rank": _matchup_place(off, off_places, offense, stat),
                    "Defense": d, "Def rank": _matchup_place(def_, def_places, defense, stat),
                    "League": league, "Edge": p_off - p_def,
                    "Proj.": league + PROJ_SHRINK * ((o - league) + (d - league)),
                    "_off_pct": p_off, "_def_pct": p_def})
    out = pd.DataFrame(out).set_index("Stat")
    if lineup is not None:
        out.insert(out.columns.get_loc("Proj.") + 1, "w/ lineup", out["Proj."] + lineup.reindex(out.index))
    return out


def _situation_counts(plays: pd.DataFrame, team: str, side: str) -> dict[str, dict[str, int]]:
    """`team`'s pass and run plays (as `_situation_row` counts them) in
    each situation: its offense's, or with side="defteam" those its defense
    faced."""
    td = plays[plays[side] == team]
    out = {}
    for label, downs, (d_min, d_max) in SR_SITUATIONS + SR_SUBTOTALS:
        r = _situation_row(td[_situation_mask(td, downs, d_min, d_max)])
        out[label] = {"Pass": r["_pass"], "Rush": r["_rush"]}
    return out


def situational_matchup(off_sit: pd.DataFrame, def_sit: pd.DataFrame, offense: str, defense: str,
                        plays: pd.DataFrame,
                        metrics: tuple[str, ...] = ("Pass SR%", "Rush SR%")) -> pd.DataFrame:
    """Down and distance for one offense against one defense, from the
    `season_situational` tables of offenses (`off_sit`) and of what
    defenses allowed (`def_sit`) and the season's `plays` they came from: a
    row per situation (`MATCHUP_SITUATIONS`), and per metric "<metric> O"
    (the offense's), "<metric> D" (what the defense allowed) and "<metric>
    edge" (percentiles as `matchup_table`'s; NaN unless both sides have
    `SITUATION_MIN_PLAYS`), with `_`-prefixed percentiles and play counts
    ("_<metric> O pct", "_<metric> O n", …)."""
    off_pct = season_ranks(off_sit)
    def_pct = season_ranks(def_sit, set(def_sit.columns))  # allowing less is better
    off_n, def_n = _situation_counts(plays, offense, "posteam"), _situation_counts(plays, defense, "defteam")
    rows = {}
    for sit in MATCHUP_SITUATIONS:
        row = {}
        for m in metrics:
            key, kind = (sit, m), m.split()[0]
            has_o, has_d = key in off_sit.columns, key in def_sit.columns
            p_off = off_pct.at[offense, key] if has_o else np.nan
            p_def = def_pct.at[defense, key] if has_d else np.nan
            no, nd = off_n[sit][kind], def_n[sit][kind]
            enough = min(no, nd) >= SITUATION_MIN_PLAYS
            row.update({f"{m} O": off_sit.at[offense, key] if has_o else np.nan,
                        f"{m} D": def_sit.at[defense, key] if has_d else np.nan,
                        f"{m} edge": p_off - p_def if enough else np.nan,
                        f"_{m} O pct": p_off, f"_{m} D pct": p_def, f"_{m} O n": no, f"_{m} D n": nd})
        rows[sit] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "Situation"
    return out


# ---------- Availability ----------
# Who's hurt and how much they play, for the Matchup page and the Season stats
# Team tab: nflverse's weekly injury reports (the NFL's own, one row per player
# and week: a game status on the final report before the game, practice
# participation all week) and PFR's snap counts per player and game, linked by
# gsis id. Snap counts are whole games: a page's quarter, garbage-time and
# clutch filters don't apply to them.
INJURY_STATUSES = ["Out", "Doubtful", "Questionable"]  # most serious first
LIKELY_OUT = {"Out", "Doubtful"}  # a doubtful player rarely plays
PRACTICE = {"Did Not Participate In Practice": "DNP", "Limited Participation in Practice": "Limited",
            "Full Participation in Practice": "Full"}
SNAP_PHASES = {"Off": "offense", "Def": "defense", "ST": "st"}
# The injury reports' and PFR's positions, by unit, in the order units are shown.
UNITS = {"QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
         "T": "OL", "G": "OL", "C": "OL", "OL": "OL",
         "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL", "LB": "LB", "ILB": "LB", "OLB": "LB",
         "MLB": "LB", "CB": "DB", "S": "DB", "FS": "DB", "SS": "DB", "DB": "DB",
         "K": "ST", "P": "ST", "LS": "ST"}
UNIT_ORDER = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "DB", "ST"]
# The phase each unit's snaps are counted in.
UNIT_PHASE = {**{u: "Off" for u in ("QB", "RB", "WR", "TE", "OL")},
              **{u: "Def" for u in ("DL", "LB", "DB")}, "ST": "ST"}


def player_ids(pbp: pd.DataFrame) -> pd.DataFrame:
    """(team, name, gsis_id) for every passer, rusher and receiver in `pbp`, as
    the play-by-play names them ("D.Maye"); a name two players share on one
    team is left out. Empty without ids (live NFL and college games)."""
    frames = [pbp[["posteam", f"{k}_player_name", f"{k}_player_id"]]
              .set_axis(["team", "name", "gsis_id"], axis=1) for k in ("passer", "rusher", "receiver")]
    ids = pd.concat(frames).dropna().drop_duplicates()
    return ids[~ids.duplicated(["team", "name"], keep=False)].reset_index(drop=True)


# ---------- Class year (college) ----------
# A roster's year (1–4) as the leaders tables show it.
CLASS_YEARS = {1: "Fr", 2: "So", 3: "Jr", 4: "Sr"}
CLASS_COL = "Yr"
_NAME_SUFFIX = re.compile(r"\b(?:jr|sr|ii|iii|iv)\b\.?")


def player_key(name) -> str:
    """A name reduced to its letters, lower case, without Jr/Sr/II/III/IV,
    so the feed's spellings meet a roster's: 'D.J. McKinney' and 'DJ McKinney'
    → 'djmckinney', "J'Marion Burnette" and 'JMarion Burnette' alike."""
    if not isinstance(name, str):
        return ""
    return re.sub(r"[^a-z]", "", _NAME_SUFFIX.sub("", name.lower()))


def class_year_keys(roster: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(team, `player_key`) → class year ("Fr" … "Sr") from a roster with
    team, first_name, last_name and year. Each player goes in under his full
    name and as stat-crew text writes it ("D.Lee"); a key two players of a
    team share with different years is left out rather than guessed."""
    if roster.empty:
        return {}
    r = roster[roster["year"].isin(list(CLASS_YEARS))]
    first = r["first_name"].fillna("").astype(str).str.strip()
    last = r["last_name"].fillna("").astype(str).str.strip()
    yr = r["year"].map(CLASS_YEARS)
    rows = pd.concat([
        pd.DataFrame({"team": r["team"], "key": (first + " " + last).map(player_key), "yr": yr}),
        pd.DataFrame({"team": r["team"], "key": (first.str[:1] + "." + last).map(player_key), "yr": yr}),
    ])
    rows = rows[rows["key"] != ""].drop_duplicates()
    rows = rows[~rows.duplicated(["team", "key"], keep=False)]
    return {(t, k): y for t, k, y in zip(rows["team"], rows["key"], rows["yr"])}


def with_class_year(df: pd.DataFrame, years: dict, team: str | None = None) -> pd.DataFrame:
    """A leaders table with a `CLASS_COL` column after Player, where `years`
    (`class_year_keys`) knows any of its players. The team is `team`, or
    each row's Team column (the Season stats page's league-wide tables)."""
    if not years or df.empty or "Player" not in df.columns:
        return df
    teams = df["Team"] if team is None and "Team" in df.columns else [team] * len(df)
    yr = [years.get((t, player_key(p)), "") for t, p in zip(teams, df["Player"])]
    if not any(yr):
        return df
    out = df.copy()
    out.insert(out.columns.get_loc("Player") + 1, CLASS_COL, yr)
    return out


# ---------- NFL draft prospects (college) ----------
# A round tag after the name of a player ("D.Lee · R2") on next year's draft boards or mocks
# (ESPN's big board, Tankathon's big board and mock draft), by the round his
# best board rank or mock pick projects to: (last pick of the band, badge,
# label), best first. A board rank is read as a pick number; past the last
# band (seven rounds, 32 picks each plus compensatory picks) no badge.
DRAFT_TIERS = [
    (32, "R1", "1st round"),
    (64, "R2", "2nd round"),
    (100, "R3", "3rd round"),
    (257, "R4+", "rounds 4–7"),
]
DRAFT_BADGES = [badge for _, badge, _ in DRAFT_TIERS]


def draft_badge(best) -> str:
    """The `DRAFT_TIERS` badge for a best board rank or mock pick; "" past
    the last band or without one."""
    if pd.isna(best):
        return ""
    for last, badge, _ in DRAFT_TIERS:
        if best <= last:
            return badge
    return ""


def draft_note(season: int) -> str:
    """The leaders and roster tables' caption for the draft badges."""
    bands = " · ".join(f"{badge} {label}" for _, badge, label in DRAFT_TIERS)
    return (f"Projected round in the {int(season) + 1} NFL draft, from the best rank on ESPN's "
            f"or Tankathon's big board or pick in Tankathon's mock draft: {bands}")


def draft_keys(board: pd.DataFrame, roster_keys=None) -> dict[tuple[str, str], str]:
    """(team, `player_key`) → a `DRAFT_TIERS` badge from the boards
    (`cfb_feed.DRAFT_COLS` with team, `cfb_feed.board_teams()`), by his best
    board rank or mock pick; players past the last band are left out. A player is one
    (team, full name) across the boards. Each goes in under his full name
    and, where `roster_keys` (`class_year_keys`, whose keys two teammates
    never share) has it, as stat-crew text writes it ("D.Lee"): without the
    roster a "D.Lee" could be a teammate who isn't on any board."""
    if board.empty:
        return {}
    b = board.dropna(subset=["team"]).copy()
    b["key"] = (b["first_name"].fillna("") + " " + b["last_name"].fillna("")).map(player_key)
    b["crew"] = (b["first_name"].fillna("").str[:1] + "." + b["last_name"].fillna("")).map(player_key)
    b = b[b["key"] != ""]
    b["best"] = np.fmin(pd.to_numeric(b["rank"], errors="coerce"),
                        pd.to_numeric(b["mock_pick"], errors="coerce"))
    out = {}
    tier = {badge: i for i, badge in enumerate(DRAFT_BADGES)}
    for (team, key), g in b.groupby(["team", "key"], sort=False):
        badge = draft_badge(g["best"].min())
        if not badge:
            continue
        out[(team, key)] = badge
        crew = g["crew"].iloc[0]
        if roster_keys and (team, crew) in roster_keys:
            out[(team, crew)] = min(out.get((team, crew), badge), badge, key=tier.get)
    return out


def with_draft(df: pd.DataFrame, draft: dict, team: str | None = None) -> pd.DataFrame:
    """A leaders table with the draft badge (`draft_keys`) after the Player
    of each prospect it knows; `team` as in `with_class_year`. Call it last:
    the badge changes the name, so name lookups go first."""
    if not draft or df.empty or "Player" not in df.columns:
        return df
    teams = df["Team"] if team is None and "Team" in df.columns else [team] * len(df)
    badges = [draft.get((t, player_key(p)), "") for t, p in zip(teams, df["Player"])]
    if not any(badges):
        return df
    out = df.copy()
    out["Player"] = [f"{p} · {b}" if b else p for p, b in zip(df["Player"], badges)]
    return out


def _phase_totals(s: pd.DataFrame) -> pd.DataFrame:
    """One team's snaps per game and phase (game_id × `SNAP_PHASES` labels),
    read off its fullest-playing player in each (snaps ÷ share)."""
    out = {}
    for label, phase in SNAP_PHASES.items():
        pct = s[f"{phase}_pct"]
        fullest = (s.assign(_n=s[f"{phase}_snaps"], _p=pct)[pct > 0].sort_values("_p")
                   .groupby("game_id").tail(1).set_index("game_id"))
        out[label] = (fullest["_n"] / fullest["_p"]).round()
    return pd.DataFrame(out).reindex(s["game_id"].unique()).fillna(0.0)


def team_snaps(snaps: pd.DataFrame, team: str, games=None) -> pd.DataFrame:
    """`team`'s snap counts over `games` (game ids; every game if None), one
    row per player, indexed by gsis id (PFR's id where nflverse has none):
    Player, Pos, G (games he took a snap in) and, per phase (`SNAP_PHASES`),
    his snaps and their share of the team's ("Off", "Off %", "Def", …),
    most offensive and defensive snaps first. A team's snaps in a game are
    read off its fullest-playing player (snaps ÷ share), exact when he played
    them all and within PFR's rounding of the share otherwise."""
    cols = ["Player", "Pos", "G"] + [c for p in SNAP_PHASES for c in (p, f"{p} %")]
    if snaps.empty:  # a league without snap counts
        return pd.DataFrame(columns=cols)
    s = snaps[snaps["team"] == team]
    if games is not None:
        s = s[s["game_id"].isin(set(games))]
    if s.empty:
        return pd.DataFrame(columns=cols)
    g = s.groupby(s["gsis_id"].fillna(s["pfr_player_id"]))
    out = pd.DataFrame({"Player": g["player"].last(), "Pos": g["position"].last(),
                        "G": g["game_id"].nunique()})
    totals = _phase_totals(s).sum()
    for label, phase in SNAP_PHASES.items():
        out[label] = g[f"{phase}_snaps"].sum().astype(int)
        out[f"{label} %"] = out[label] / totals[label] if totals[label] else np.nan
    out.index.name = "gsis_id"
    out = out.assign(_both=out["Off"] + out["Def"]).sort_values(["_both", "ST"], ascending=False,
                                                               kind="stable")
    return out[cols]


def weekly_snaps(snaps: pd.DataFrame, team: str, phase: str, games=None) -> pd.DataFrame:
    """`team`'s snap shares by week in one phase ("Off", "Def" or "ST",
    `SNAP_PHASES`) over `games` (every game if None): one row per player who
    took a snap in it, most snaps first, Player, Pos, a "Wk N" column per
    week (PFR's share of the team's snaps that game, NaN if he took none)
    and Total (his share over those games, as `team_snaps()`)."""
    col = SNAP_PHASES[phase]
    if snaps.empty:
        return pd.DataFrame(columns=["Player", "Pos", "Total"])
    s = snaps[snaps["team"] == team]
    if games is not None:
        s = s[s["game_id"].isin(set(games))]
    s = s.assign(_id=s["gsis_id"].fillna(s["pfr_player_id"]))
    total = team_snaps(snaps, team, games)
    shown = total[total[phase] > 0]
    if s.empty or shown.empty:
        return pd.DataFrame(columns=["Player", "Pos", "Total"])
    pct = (s[s[f"{col}_snaps"] > 0].pivot_table(index="_id", columns="week", values=f"{col}_pct",
                                                 aggfunc="sum")
           .reindex(columns=sorted(s["week"].unique())))
    pct.columns = [f"Wk {int(w)}" for w in pct.columns]
    shown = shown.sort_values([phase, "Player"], ascending=[False, True], kind="stable")
    out = shown[["Player", "Pos"]].join(pct).assign(Total=shown[f"{phase} %"])
    return out.reset_index(drop=True)


def snap_roles(df: pd.DataFrame) -> list[str]:
    """The units (`UNITS`, in `UNIT_ORDER`) of the players in a `team_snaps()`
    or `weekly_snaps()` table: the Snap counts' role filter's options."""
    have = set(df["Pos"].map(UNITS).dropna()) if "Pos" in df else set()
    return [u for u in UNIT_ORDER if u in have]


def by_roles(df: pd.DataFrame, roles) -> pd.DataFrame:
    """The rows of a snap table whose position is in one of `roles` (units of
    `UNITS`); every row when none is picked."""
    if not roles:
        return df
    return df[df["Pos"].map(UNITS).isin(set(roles))]


def _snap_label(row) -> tuple[float, str]:
    """A player's share in the phase he plays most: (0.89, "89% O")."""
    shares = {"O": row.get("Off %"), "D": row.get("Def %"), "ST": row.get("ST %")}
    shares = {k: v for k, v in shares.items() if pd.notna(v)}
    if not shares:
        return np.nan, ""
    phase = max(shares, key=shares.get)
    return shares[phase], f"{shares[phase]:.0%} {phase}"


def injury_report(injuries: pd.DataFrame, team: str, week: int, snaps: pd.DataFrame | None = None,
                  starters: pd.Series | None = None) -> pd.DataFrame:
    """`team`'s injury report for `week`, one row per listed player: Player,
    Pos, Unit (`UNITS`), Status (the game status, "" before the final report),
    Snaps (his share of the team's snaps this season in the phase he plays
    most, from `team_snaps()` output `snaps`), Starter (his slot on the
    latest depth chart, `starters`: gsis id → slot), Practice ("DNP",
    "Limited", "Full") and Injury, most serious status first, then most
    snaps; with gsis_id, `_share` (that share) and `_unit_share` (his share
    in his unit's phase, `UNIT_PHASE`)."""
    cols = ["Player", "Pos", "Unit", "Status", "Snaps", "Starter", "Practice", "Injury"]
    r = injuries[(injuries["team"] == team) & (injuries["week"] == week)] if not injuries.empty else injuries
    if r.empty:
        return pd.DataFrame(columns=cols + ["_share", "_unit_share", "gsis_id"])
    injury = r["report_primary_injury"].fillna(r["practice_primary_injury"])
    second = r["report_secondary_injury"].fillna(r["practice_secondary_injury"])
    out = pd.DataFrame({
        "Player": r["full_name"], "Pos": r["position"], "Unit": r["position"].map(UNITS).fillna(""),
        "Status": r["report_status"].where(r["report_status"].isin(INJURY_STATUSES), ""),
        "Injury": [", ".join(x for x in (a, b) if isinstance(x, str) and x) for a, b in zip(injury, second)],
        "Practice": r["practice_status"].map(PRACTICE).fillna(r["practice_status"]).fillna(""),
        "gsis_id": r["gsis_id"]})
    shares = (snaps.reindex(out["gsis_id"]).apply(_snap_label, axis=1, result_type="expand")
              if snaps is not None and not snaps.empty else None)
    out["_share"] = shares[0].to_numpy() if shares is not None else np.nan
    out["Snaps"] = shares[1].fillna("").to_numpy() if shares is not None else ""
    if snaps is not None and not snaps.empty:
        phase = snaps.reindex(out["gsis_id"])
        out["_unit_share"] = [phase.iloc[i].get(f"{UNIT_PHASE[u]} %", np.nan) if u in UNIT_PHASE else np.nan
                              for i, u in enumerate(out["Unit"])]
    else:
        out["_unit_share"] = np.nan
    out["Starter"] = (out["gsis_id"].map(starters).fillna("") if starters is not None and not starters.empty
                      else "")
    rank = out["Status"].map({s: i for i, s in enumerate(INJURY_STATUSES)}).fillna(len(INJURY_STATUSES))
    out = out.assign(_rank=rank).sort_values(["_rank", "_share"], ascending=[True, False],
                                             na_position="last").drop(columns="_rank")
    return out[cols + ["_share", "_unit_share", "gsis_id"]].reset_index(drop=True)


def availability_summary(report: pd.DataFrame) -> pd.DataFrame:
    """An `injury_report()` by unit (`UNIT_ORDER`, units with a game status
    only): Out or doubtful (how many, and how many starters), Questionable,
    and Snaps out: the out-or-doubtful players' shares of the unit's phase
    (`UNIT_PHASE`: a DB's defensive snaps, not his special-teams ones) added
    up, so 1.0 is one full-time player's worth."""
    listed = report[report["Status"] != ""]
    rows = []
    for unit in UNIT_ORDER:
        u = listed[listed["Unit"] == unit]
        if u.empty:
            continue
        out = u[u["Status"].isin(LIKELY_OUT)]
        starters = int((out["Starter"] != "").sum())
        rows.append({"Unit": unit,
                     "Out or doubtful": f"{len(out)}" + (f" ({starters} starting)" if starters else ""),
                     "Questionable": int((u["Status"] == "Questionable").sum()),
                     "Snaps out": round(float(out["_unit_share"].fillna(0).sum()), 1)})
    return pd.DataFrame(rows, columns=["Unit", "Out or doubtful", "Questionable", "Snaps out"])


def status_by_name(report: pd.DataFrame, team: str, ids: pd.DataFrame,
                   short_names: pd.Series | None = None) -> dict[str, str]:
    """{name as the season tables write it: game status} for `team`'s
    players with one on `report` (`injury_report()`). Passers, rushers and
    receivers are matched by gsis id through `ids` (`player_ids()`); anyone
    else (defenders) by his short name ("T.Edwards", `short_names`: gsis id →
    name), unless that name belongs to a teammate with touches."""
    listed = report[report["Status"] != ""]
    team_ids = ids[ids["team"] == team] if not ids.empty else ids
    by_id = dict(zip(team_ids["gsis_id"], team_ids["name"])) if not team_ids.empty else {}
    taken = set(by_id.values())
    out = {}
    for gid, status in zip(listed["gsis_id"], listed["Status"]):
        name = by_id.get(gid)
        if name is None and short_names is not None and not short_names.empty:
            name = short_names.get(gid)
            if name in taken:
                continue
        if isinstance(name, str) and name:
            out[name] = status
    return out


# How a team's lineup for a game differs from the one behind its season
# numbers. The numbers were built by whoever played those games, so a starter
# out now takes away only the share of their snaps he had (half, if he missed
# half of them), and one coming back adds the share he plays when he does,
# less what he had. Who's gone: Out or Doubtful on the week's injury report,
# or not available on the week's roster (nflverse's weekly rosters: a player
# on a reserve list, injured or otherwise, drops off the injury report). The
# roster's game-day inactive status is set 90 minutes before kickoff, too
# late for a preview, so it counts as available, as does the practice squad
# (a player there can be elevated).
AVAILABLE_ROSTER = {"ACT", "INA", "DEV"}
ROSTER_WHY = {"RES": "Reserve", "PUP": "Reserve", "NWT": "Reserve", "RSN": "Reserve",
              "SUS": "Suspended", "CUT": "Released", "TRD": "Traded", "TRT": "Traded",
              "RET": "Retired", "EXE": "Exempt"}
LINEUP_COLS = ["Player", "Pos", "Unit", "Why", "Was", "Now", "Change"]
# The units the Matchup page's injury adjustment groups players into.
LINEUP_GROUPS = {"QB": ["QB"], "OL": ["OL"], "Skill": ["RB", "WR", "TE"],
                 "Front": ["DL", "LB"], "DB": ["DB"]}
LINEUP_SHOWN = 0.1  # full-time players: smaller lineup changes count in the totals only
# Each team's season leaders a matchup preview shows: (kind, how many).
MATCHUP_LEADERS = [("passing", 2), ("rushing", 3), ("receiving", 4), ("defenders", 5)]


def lineup_change(snaps: pd.DataFrame, injuries: pd.DataFrame, roster: pd.DataFrame,
                  team: str, week: int, games) -> pd.DataFrame:
    """The players who make `team`'s lineup for `week` differ from the one
    behind its season numbers, the snap counts over `games` (its earlier
    games), each in his unit's phase (`UNIT_PHASE`): Why ("Out", "Doubtful"
    on the week's injury report, "Reserve", "Released", "Traded", … or "Not
    on roster" on the week's roster; "Back" for one listed Out or off the
    roster in one of those weeks who's available now), Was (his share of
    those games' snaps), Now (0 if gone; if back, his share in the games he
    played) and Change (Now − Was: −1.0 is a full-time player fewer than the
    numbers had). Players without a gsis id, or who never played the phase,
    are left out. `roster` is nflverse's weekly rosters (team, week,
    gsis_id, status): the week's, or the team's latest before it (early in
    a week the new one may not be out yet); none at all, and it isn't used."""
    if snaps.empty:
        return pd.DataFrame(columns=LINEUP_COLS)
    s = snaps[(snaps["team"] == team) & snaps["game_id"].isin(set(games))]
    if s.empty:
        return pd.DataFrame(columns=LINEUP_COLS)
    totals = _phase_totals(s)
    s = s.dropna(subset=["gsis_id"])
    weeks = set(s["week"])
    inj = injuries[injuries["team"] == team] if not injuries.empty else injuries
    now_status = dict(zip(inj.loc[inj["week"] == week, "gsis_id"],
                          inj.loc[inj["week"] == week, "report_status"])) if not inj.empty else {}
    out_before = set(inj.loc[inj["week"].isin(weeks) & (inj["report_status"] == "Out"), "gsis_id"]) \
        if not inj.empty else set()
    ros = roster[roster["team"] == team] if not roster.empty else roster
    ros_week = ros.loc[ros["week"] <= week, "week"].max() if not ros.empty else np.nan
    ros_now = (dict(zip(ros.loc[ros["week"] == ros_week, "gsis_id"], ros.loc[ros["week"] == ros_week, "status"]))
               if pd.notna(ros_week) else None)
    gone_before = (set(ros.loc[ros["week"].isin(weeks) & ~ros["status"].isin(AVAILABLE_ROSTER), "gsis_id"])
                   if not ros.empty else set())
    rows = []
    for gid, p in s.groupby("gsis_id"):
        unit = UNITS.get(p["position"].iloc[-1])
        if unit is None:
            continue
        label = UNIT_PHASE[unit]
        n = p.set_index("game_id")[f"{SNAP_PHASES[label]}_snaps"]
        if n.sum() <= 0:
            continue
        was = n.sum() / totals[label].sum()
        played = n.index[n > 0]
        status = now_status.get(gid)
        if status in LIKELY_OUT:
            why, now = status, 0.0
        elif ros_now is not None and ros_now.get(gid) not in AVAILABLE_ROSTER:
            why = ROSTER_WHY.get(ros_now.get(gid), "Not on roster" if gid not in ros_now else "Unavailable")
            now = 0.0
        elif gid in out_before or gid in gone_before:
            why, now = "Back", n.sum() / totals.loc[played, label].sum()
        else:
            continue
        if abs(now - was) < 0.005:
            continue
        rows.append({"Player": p["player"].iloc[-1], "Pos": p["position"].iloc[-1], "Unit": unit,
                     "Why": why, "Was": was, "Now": now, "Change": now - was})
    return pd.DataFrame(rows, columns=LINEUP_COLS).sort_values("Change", kind="stable").reset_index(drop=True)


def lineup_groups(change: pd.DataFrame, part: str = "net") -> pd.Series:
    """A `lineup_change()` summed by `LINEUP_GROUPS`, in full-time players:
    the net change in each group's snaps (−1.4: 1.4 fewer than the numbers
    had), or with `part` "lost" only the players gone, "back" only those
    back."""
    c = change["Change"]
    c = c.clip(upper=0) if part == "lost" else c.clip(lower=0) if part == "back" else c
    return pd.Series({g: float(c[change["Unit"].isin(units)].sum()) for g, units in LINEUP_GROUPS.items()})


# How far each full-time player gone (lineup_groups(change, "lost")) has moved
# a stat from Proj., on average: the offense's own QB, OL and skill players
# lower it, the defense's front seven and secondary raise it. Fitted by
# tools/validate_injuries.py on 2016–2025's offense-games from week 4 on
# (4,194, opponent-adjusted Proj.), whoever filled in. Players back aren't
# counted: fitted apart, they moved nothing measurable, and adding them made
# no projection better. Only the stats where the adjustment came closer to
# the game, a season at a time out of sample (RMSE): EPA/play 0.1839 → 0.1814
# (0.1946 → 0.1828 in the 471 games with the QB half a player or more off),
# pass EPA/play 0.2990 → 0.2954, pass success rate 0.0938 → 0.0927. Run EPA
# and sack rate didn't move.
LINEUP_EFFECTS = {
    "EPA/play": {"QB": -0.0918, "OL": -0.0194, "Skill": -0.0175, "Front": 0.0167, "DB": 0.0183},
    "Pass EPA/play": {"QB": -0.1398, "OL": -0.0296, "Skill": -0.0222, "Front": 0.0296, "DB": 0.026},
    "Pass SR": {"QB": -0.0406, "OL": -0.0088, "Skill": -0.0085, "Front": 0.0089, "DB": 0.0096},
}


def lineup_adjustment(offense: pd.DataFrame, defense: pd.DataFrame) -> pd.Series:
    """How far the players gone move an offense's Proj., per stat in
    `LINEUP_EFFECTS`: its own QB, OL and skill players (`offense`, its
    `lineup_change()`) and the defense's front and secondary (`defense`,
    the other team's)."""
    own, opp = lineup_groups(offense, "lost"), lineup_groups(defense, "lost")
    gone = {g: -(own[g] if UNIT_PHASE[units[0]] == "Off" else opp[g]) for g, units in LINEUP_GROUPS.items()}
    return pd.Series({stat: sum(e * gone[g] for g, e in eff.items()) for stat, eff in LINEUP_EFFECTS.items()})


# ---------- Drives ----------
def _drive_outcome(drive_plays: pd.DataFrame) -> str:
    """Determine how a drive ended from its plays."""
    if drive_plays["touchdown"].fillna(0).astype(bool).any():
        return "TD"
    fg = drive_plays[drive_plays["play_type"] == "field_goal"]
    if not fg.empty:
        r = fg["field_goal_result"].dropna()
        if not r.empty:
            v = r.iloc[-1]
            return "FG" if v == "made" else ("FG Blocked" if v == "blocked" else "FG Miss")
    if drive_plays["interception"].fillna(0).astype(bool).any():
        return "Interception"
    if drive_plays["fumble_lost"].fillna(0).astype(bool).any():
        return "Fumble"
    if (drive_plays["play_type"] == "punt").any():
        return "Punt"
    if drive_plays["fourth_down_failed"].fillna(0).astype(bool).any():
        return "Downs"
    if drive_plays["safety"].fillna(0).astype(bool).any():
        return "Safety"
    return "EOH/EOG"

def drive_chart(revealed: pd.DataFrame) -> pd.DataFrame:
    """One row per drive: team, plays, pass/run split, yards, first downs, outcome."""
    if revealed.empty or "drive" not in revealed.columns:
        return pd.DataFrame()
    rows = []
    for drive_num, grp in revealed.groupby("drive", sort=True):
        off = grp[grp["posteam"].notna()]
        if off.empty:
            continue
        posteam = off["posteam"].dropna().iloc[0]
        qtr_start = int(off["qtr"].dropna().iloc[0]) if off["qtr"].notna().any() else ""
        _special = {"kickoff", "extra_point", "no_play"}
        yl_series = off[~off["play_type"].isin(_special)]["yardline_100"].dropna()
        if yl_series.empty:
            yl_series = off["yardline_100"].dropna()
        if not yl_series.empty:
            y = int(yl_series.iloc[0])
            start = f"OWN {100 - y}" if y > 50 else ("50" if y == 50 else f"OPP {y}")
        else:
            start = ""
        p_mask = off["pass_attempt"].fillna(0) == 1
        r_mask = off["rush_attempt"].fillna(0) == 1
        sc = off[p_mask | r_mask]
        rows.append({
            "Drive": int(drive_num),
            "Team": posteam,
            "Qtr": qtr_start,
            "Start": start,
            "Plays": len(sc),
            "Pass": int(p_mask.sum()),
            "Run": int(r_mask.sum()),
            "Yards": int(sc["yards_gained"].fillna(0).sum()),
            "1st Downs": int(sc["first_down"].fillna(0).sum()),
            "Outcome": _drive_outcome(grp),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Drive", ascending=False).reset_index(drop=True)

_FIELD_PLAYS = {"pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play"}

def yl_label(y: float) -> str:
    """yardline_100 → 'OWN 25' / '50' / 'OPP 3'."""
    y = int(round(y))
    return f"OWN {100 - y}" if y > 50 else ("50" if y == 50 else f"OPP {y}")

# Play categories that colour the drive bars: (legend label, colour), in legend order.
PLAY_CATS = {
    "pass_early": ("Pass · 1st/2nd down", "#2a78d6"),
    "pass_late": ("Pass · 3rd/4th down", "#4a3aa7"),
    "run_early": ("Run · 1st/2nd down", "#e34948"),
    "run_late": ("Run · 3rd/4th down", "#a8327a"),
    "penalty": ("Penalty", "#eda100"),
}

def _play_category(r) -> str | None:
    """Drive-bar category of a play; None for plays that don't get a segment
    (punts, field goals, timeouts and other no_play rows without a penalty).
    Scrambles count as runs and sacks as passes, as in nflfastR's play_type."""
    pt = r["play_type"]
    if pt == "no_play":
        return "penalty" if r.get("penalty") == 1 else None
    late = pd.notna(r["down"]) and r["down"] >= 3
    if pt in ("pass", "qb_spike"):
        return "pass_late" if late else "pass_early"
    if pt in ("run", "qb_kneel"):
        return "run_late" if late else "run_early"
    return None

def drive_field_spots(revealed: pd.DataFrame) -> pd.DataFrame:
    """Start and end spot (yardline_100 of the offense) for every revealed drive.

    The end spot is where the ball was when the drive ended: the goal line for
    a TD, the line of scrimmage for a punt, FG or interception, and the spot
    after the last play otherwise (including the drive in progress)."""
    if revealed.empty or "drive" not in revealed.columns:
        return pd.DataFrame()
    # Time of possession runs until the next drive starts, since the final
    # punt, kick or scoring play takes clock too. That only holds within a
    # half: the clock resets at halftime and again in overtime.
    groups = list(revealed.groupby("drive", sort=True))
    nxt_start = {}
    for (d, grp), (_, nxt) in zip(groups, groups[1:]):
        a = grp[["game_seconds_remaining", "qtr"]].dropna()
        b = nxt[["game_seconds_remaining", "qtr"]].dropna()
        if a.empty or b.empty:
            continue
        qa, qb = int(a["qtr"].iloc[-1]), int(b["qtr"].iloc[0])
        if qa < 5 and qb < 5 and (qa <= 2) == (qb <= 2):
            nxt_start[d] = float(b["game_seconds_remaining"].iloc[0])
    rows = []
    for drive_num, grp in groups:
        gsr = grp["game_seconds_remaining"].dropna()
        top = None
        if not gsr.empty:
            top = max(0.0, float(gsr.max()) - nxt_start.get(drive_num, float(gsr.min())))
        off = grp[grp["posteam"].notna()]
        plays = off[
            off["play_type"].isin(_FIELD_PLAYS)
            & off["two_point_conv_result"].isna()
            & off["yardline_100"].notna()
        ]
        if plays.empty:
            continue  # e.g. only the kickoff is revealed so far
        posteam = plays["posteam"].iloc[0]
        start = float(plays["yardline_100"].iloc[0])
        last = plays.iloc[-1]
        los = float(last["yardline_100"])
        turnover = bool(
            plays["interception"].fillna(0).astype(bool).any()
            or plays["fumble_lost"].fillna(0).astype(bool).any()
        )
        if last["play_type"] in ("punt", "field_goal") or last.get("interception") == 1:
            end = los
        elif last.get("safety") == 1:
            end = 100.0
        elif last.get("touchdown") == 1 and not turnover:
            end = 0.0
        else:
            gained = 0.0 if pd.isna(last["yards_gained"]) else float(last["yards_gained"])
            if last["play_type"] == "no_play" and last.get("penalty") == 1:
                pen = 0.0 if pd.isna(last["penalty_yards"]) else float(last["penalty_yards"])
                gained = -pen if last["penalty_team"] == posteam else pen
            end = los - gained
        end = min(max(end, 0.0), 100.0)
        # One segment per play, from its line of scrimmage to the next play's
        # (the drive's end spot for the last one).
        nxt_spot = plays["yardline_100"].astype(float).tolist()[1:] + [end]
        segments = []
        for (_, p), to in zip(plays.iterrows(), nxt_spot):
            cat = _play_category(p)
            if cat is None:
                continue
            frm = float(p["yardline_100"])
            desc = str(p["desc"] or "")
            dd = down_distance(p)
            segments.append({
                "cat": cat, "from": frm, "to": to,
                "hover": (f"<b>{PLAY_CATS[cat][0]}</b>"
                          + f"<br>{dd + ' · ' if dd else ''}{yl_label(frm)} · {frm - to:+.0f} yds"
                          + f"<br>{desc[:90] + '…' if len(desc) > 90 else desc}"),
            })
        sc = off[(off["pass_attempt"].fillna(0) == 1) | (off["rush_attempt"].fillna(0) == 1)]
        rows.append({
            "drive": int(drive_num),
            "team": posteam,
            "qtr": int(off["qtr"].dropna().iloc[0]) if off["qtr"].notna().any() else None,
            "start": start,
            "end": end,
            "plays": len(sc),
            "yards": int(sc["yards_gained"].fillna(0).sum()),
            "top": top,
            "outcome": _drive_outcome(grp),
            "segments": segments,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # The last revealed drive hasn't necessarily ended: label it as in progress
    # unless the last revealed row is itself an end-of-quarter/half/game marker.
    last_desc = str(revealed["desc"].iloc[-1] or "")
    if df["outcome"].iloc[-1] == "EOH/EOG" and not last_desc.upper().startswith("END "):
        df.loc[df.index[-1], "outcome"] = "In progress"
    return df


# ---------- Scoring and key plays ----------
def scoring_timeline(revealed: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """Every scoring play in revealed: TD, FG, Safety, XP, 2PT."""
    if revealed.empty:
        return pd.DataFrame()
    mask = (
        (revealed["touchdown"].fillna(0) == 1) |
        (revealed["field_goal_result"] == "made") |
        (revealed["safety"].fillna(0) == 1) |
        (revealed["extra_point_result"] == "good") |
        (revealed["two_point_conv_result"] == "success")
    )
    plays = revealed[mask].copy()
    if plays.empty:
        return pd.DataFrame()
    # Whose points they are: the team whose score went up, since a returned
    # interception, fumble or kick scores for the team without the ball.
    up_h = revealed["total_home_score"].ffill().fillna(0).diff()
    up_a = revealed["total_away_score"].ffill().fillna(0).diff()
    plays["_scorer"] = np.select([(up_h > 0) & ~(up_a > 0), (up_a > 0) & ~(up_h > 0)], [home, away], "")[mask]

    def _score_type(r) -> str:
        if r["safety"] == 1:
            return "Safety"
        if r["field_goal_result"] == "made":
            return "FG"
        if r["extra_point_result"] == "good":
            return "XP"
        if r["two_point_conv_result"] == "success":
            return "2PT"
        return "TD"

    plays["Type"] = plays.apply(_score_type, axis=1)
    plays["Team"] = plays.apply(
        lambda r: r["_scorer"] or (r["defteam"] if r["safety"] == 1 else r["posteam"]), axis=1
    )
    plays["Score"] = plays.apply(
        lambda r: f"{away} {int(r['total_away_score'] or 0)} — {int(r['total_home_score'] or 0)} {home}",
        axis=1,
    )
    plays["Q"] = plays["qtr"].apply(lambda x: str(int(x)) if pd.notna(x) else "")
    return plays[["Q", "time", "Team", "Type", "Score", "desc"]].rename(
        columns={"time": "Clock", "desc": "Description"}
    ).reset_index(drop=True)

PLAY_KINDS = ["Pass", "Run", "Special teams", "Penalty"]


def play_kind(r) -> str | None:
    """Filter category of a play, from nflfastR's play_type: scrambles count as
    runs and sacks as passes, as on the drive chart; Penalty is an accepted
    penalty with no play. None for timeouts and period markers."""
    pt = r["play_type"]
    if pt in ("pass", "qb_spike"):
        return "Pass"
    if pt in ("run", "qb_kneel"):
        return "Run"
    if pt in ("punt", "field_goal", "extra_point", "kickoff"):
        return "Special teams"
    if pt == "no_play" and r.get("penalty") == 1:
        return "Penalty"
    return None


def filter_plays(plays: pd.DataFrame, downs=(), kinds=(), teams=()) -> pd.DataFrame:
    """The rows of `plays` on any of `downs` (1-4), of any of `kinds`
    (PLAY_KINDS) and run by any of `teams` (posteam). An empty selection
    keeps everything for that filter."""
    mask = pd.Series(True, index=plays.index)
    if downs:
        mask &= plays["down"].isin(list(downs))
    if kinds:
        mask &= plays.apply(play_kind, axis=1).isin(list(kinds))
    if teams:
        mask &= plays["posteam"].isin(list(teams))
    return plays[mask]


def explosive_plays(revealed: pd.DataFrame, min_pass_yds: int = 15, min_rush_yds: int = 10) -> pd.DataFrame:
    """Passing plays >= min_pass_yds yards or rushing plays >= min_rush_yds yards, sorted by yards desc."""
    if revealed.empty:
        return pd.DataFrame()
    pass_mask = (revealed["pass_attempt"].fillna(0) == 1) & (revealed["passing_yards"].fillna(0) >= min_pass_yds)
    rush_mask = (revealed["rush_attempt"].fillna(0) == 1) & (revealed["rushing_yards"].fillna(0) >= min_rush_yds)
    return revealed[pass_mask | rush_mask].sort_values("yards_gained", ascending=False)

TOP_PLAY_MODES = ("Win probability", "EPA")  # the replay's Top plays toggle


def _top_play_frame(revealed: pd.DataFrame) -> pd.DataFrame:
    """The revealed rows with `_wpa`, the play's change in home win
    probability (home_wp of the row after it, less its own; NaN for the last
    revealed row, whose next row isn't revealed), and `_epa`."""
    df = revealed.copy().reset_index(drop=True)
    df["_wpa"] = df["home_wp"].shift(-1) - df["home_wp"]
    df["_epa"] = pd.to_numeric(df["epa"], errors="coerce")
    return df


def top_plays(revealed: pd.DataFrame, home: str, away: str, by: str = "Win probability",
              n: int = 25) -> pd.DataFrame:
    """Top n plays by the size of their win probability added (`by` "Win
    probability", `top_plays_wpa()`) or of their EPA (`by` "EPA"): one by the
    swing in the game, the other by the play's own value, whatever the score.
    For EPA, For is the team the play helped: the offense for positive EPA,
    the defense for negative. Kickoffs and other rows without a posteam have
    no EPA to rank by."""
    if by != "EPA":
        return top_plays_wpa(revealed, home, away, n)
    if revealed.empty:
        return pd.DataFrame()
    df = _top_play_frame(revealed)
    df["_abs_epa"] = df["_epa"].abs()
    plays = df[df["_abs_epa"].notna() & (df["_abs_epa"] > 0) & df["posteam"].notna()
               ].nlargest(n, "_abs_epa").copy()
    if plays.empty:
        return pd.DataFrame()
    plays["For"] = [o if e > 0 else d for o, d, e in zip(plays["posteam"], plays["defteam"], plays["_epa"])]
    return _top_play_table(plays, home, away)


def _top_play_table(plays: pd.DataFrame, home: str, away: str) -> pd.DataFrame:
    """The Top plays table's columns for the picked rows, in their order."""
    plays["Q"] = plays["qtr"].apply(lambda x: str(int(x)) if pd.notna(x) else "")
    plays["Score"] = plays.apply(
        lambda r: f"{away} {int(r['total_away_score'] or 0)}–{int(r['total_home_score'] or 0)} {home}", axis=1
    )
    plays["D&D"] = plays.apply(down_distance, axis=1)
    plays["WPA"] = plays["_wpa"].round(3)
    plays["EPA"] = plays["_epa"].round(2)
    return plays[["Q", "time", "posteam", "D&D", "Score", "For", "desc", "EPA", "WPA"]].rename(
        columns={"time": "Clock", "posteam": "Off", "desc": "Description"}
    ).reset_index(drop=True)


def top_plays_wpa(revealed: pd.DataFrame, home: str, away: str, n: int = 25) -> pd.DataFrame:
    """Top n plays by absolute win probability added, computed from home_wp shifts."""
    if revealed.empty:
        return pd.DataFrame()
    df = _top_play_frame(revealed)
    wpa = df["_wpa"]
    df["_abs_wpa"] = wpa.abs()
    plays = df[df["_abs_wpa"].notna() & (df["_abs_wpa"] > 0)].nlargest(n, "_abs_wpa").copy()
    if plays.empty:
        return pd.DataFrame()
    plays["For"] = plays["_wpa"].apply(lambda x: home if x > 0 else away)
    return _top_play_table(plays, home, away).assign(_abs_wpa=plays["_abs_wpa"].to_numpy())

def wp_crossings(revealed: pd.DataFrame, elapsed_min: pd.Series) -> list[float]:
    """Elapsed minutes at which the revealed home win probability crosses 50%.
    `elapsed_min` is each revealed play's place on the play timeline."""
    d = revealed[["home_wp"]].assign(t=elapsed_min).dropna()
    if len(d) < 2:
        return []
    t = d["t"].to_numpy()
    w = d["home_wp"].to_numpy() - 0.5
    out = []
    for i in range(1, len(w)):
        if w[i - 1] * w[i] < 0:
            out.append(float(t[i - 1] + (t[i] - t[i - 1]) * w[i - 1] / (w[i - 1] - w[i])))
        elif w[i] == 0 and w[i - 1] != 0:
            out.append(float(t[i]))
    return out


# ---------- Game management ----------
# Where the game stands for the clock: timeouts left, the next snap, and what
# the end of a half could look like from here: if the offense goes
# three-and-out, how much time the other team gets the ball back with; whether
# the leader can kneel it out. All of it is estimated from the plays revealed
# so far, never from the play after them, which isn't revealed.

# Clock runoff, from 2024 NFL plays: a leading offense's run in the 4th
# quarter to its next snap takes 41s (median), kneel to kneel 37s, a punt's
# snap to the next snap 9s.
RUN_SECS = 5        # snap to whistle, a run in bounds
KNEEL_SECS = 2
PUNT_SECS = 9
FG_SECS = 11        # the kick and the kickoff after it
KICKOFF_SECS = 6
RUNOFF_SECS = 37    # whistle to the next snap with the clock running
TWO_MINUTES = 120
SCENARIO_SECS = 360  # the scenarios show in the last 6 minutes of each half
FG_RANGE = 37       # yardline_100 a three-and-out kicks a field goal from (a 54-yarder)
NET_PUNT = 42
TIMEOUTS_PER_HALF = 3

_TIMEOUT = re.compile(r"\s*Timeout\b", re.I)
_HALF_END = re.compile(r"\s*END (QUARTER 2|HALF)\b|\s*End of (the )?(2nd Quarter|1st Half|Half)\b", re.I)
_GAME_END = re.compile(r"\s*END (QUARTER 4|GAME|OVERTIME)\b|\s*End of (4th Quarter|Game|Regulation|Overtime)\b", re.I)
_OOB = re.compile(r"\b(ran|pushed|run|sacked|forced) ob\b|out of bounds", re.I)
# The spot a kick or turnover ends at: "... to the ARI 30", "pushed ob at BUF 45".
_SPOT = re.compile(r"\b(?:to|at) (?:the )?([A-Z][A-Za-z&]{1,5}) ?(\d{1,2})\b")


@dataclass(frozen=True)
class ClockRules:
    """The league's clock rules the game-management estimates follow."""
    two_minute_from: int            # first season the clock stops at 2:00 of each half
    oob_stop_secs: tuple[int, int]  # out of bounds stops the clock inside this much of the 1st / 2nd half
    first_down_stop_secs: int       # a first down stops the clock inside this much of a half
    touchbacks: tuple[tuple[int, int], ...]  # (from season, yardline_100) of a kickoff touchback
    missed_fg_back: int             # a missed field goal goes back to the kick's spot, this far behind the line

    def two_minute(self, season) -> bool:
        return pd.notna(season) and int(season) >= self.two_minute_from

    def touchback(self, season) -> int:
        s = int(season) if pd.notna(season) else 9999
        return [yl for start, yl in self.touchbacks if s >= start][-1]


# NFL: out of bounds stops the clock inside 2:00 of the 1st half and 5:00 of
# the 2nd; kickoff touchbacks to the 25, then the 30 (2024), the 35 (2025).
NFL_CLOCK = ClockRules(0, (120, 300), 0, ((0, 75), (2024, 70), (2025, 65)), 7)
# College: out of bounds always stops it, first downs inside 2:00 of a half
# (2023 on), the two-minute timeout came in 2024. Missed kicks go back to the
# line of scrimmage.
CFB_CLOCK = ClockRules(2024, (1800, 1800), 120, ((0, 75),), 0)


@dataclass
class Snap:
    """The next snap, estimated from the plays revealed so far."""
    posteam: str
    defteam: str
    qtr: int
    half_secs: float | None     # clock left in the half (in OT, the period); None if untimed
    running: bool               # the clock is running into this snap
    down: int
    ydstogo: float
    yardline_100: float
    timeouts: dict              # team → timeouts left (None if unknown)
    score: dict                 # team → points
    kickoff: bool               # the offense first receives a kickoff (after a score)
    season: float
    home: str
    receives_2h: str | None     # who receives the 2nd-half kickoff


def timeouts_left(revealed: pd.DataFrame, home: str, away: str) -> dict:
    """Each team's timeouts left after the last revealed play: the feed's
    count on the last row that has one, 3 each at the start of a half. None
    for a team when it isn't known (no rows yet, or overtime about to start)."""
    if revealed.empty:
        return {home: TIMEOUTS_PER_HALF, away: TIMEOUTS_PER_HALF}
    last = str(revealed["desc"].iloc[-1] or "")
    if _HALF_END.match(last):
        return {home: TIMEOUTS_PER_HALF, away: TIMEOUTS_PER_HALF}
    if _GAME_END.match(last):
        return {home: None, away: None}
    t = revealed[["home_timeouts_remaining", "away_timeouts_remaining"]].dropna()
    if t.empty:
        return {home: TIMEOUTS_PER_HALF, away: TIMEOUTS_PER_HALF}
    h, a = t.iloc[-1]
    return {home: int(h), away: int(a)}


def _end_spot(desc: str, team: str, other: str) -> float | None:
    """Where `desc`'s play ended, as yardline_100 for `team`, from its last
    "to/at TEAM NN" spot; None if the text names none."""
    spots = _SPOT.findall(desc or "")
    if not spots:
        return None
    side, n = spots[-1][0].upper(), int(spots[-1][1])
    if n == 50:
        return 50.0
    if side == team.upper():
        return float(100 - n)
    if side == other.upper():
        return float(n)
    return None


def next_snap(revealed: pd.DataFrame, rules: ClockRules) -> Snap | None:
    """The next snap's offense, down, distance, spot and clock, estimated from
    the last revealed play (its result, a timeout or a quarter break after it).
    After a score it is the receiving team's first snap after the kickoff, at
    a touchback. None before any play, once the half or game is over, or when
    the last play leaves it unclear."""
    if revealed.empty:
        return None
    desc = revealed["desc"].fillna("").astype(str)
    if _HALF_END.match(desc.iloc[-1]) or _GAME_END.match(desc.iloc[-1]):
        return None
    snaps = revealed["play_type"].notna() & revealed["posteam"].notna() & ~desc.str.match(_TIMEOUT)
    if not snaps.any():
        return None
    pos = int(np.flatnonzero(snaps.to_numpy())[-1])
    s = revealed.iloc[pos]
    home, away = s["home_team"], s["away_team"]
    off, dfn = s["posteam"], s["defteam"]
    if pd.isna(dfn):
        dfn = away if off == home else home
    season = s["season"]
    scores = revealed[["total_home_score", "total_away_score"]].ffill().fillna(0)
    score = {home: int(scores["total_home_score"].iloc[-1]), away: int(scores["total_away_score"].iloc[-1])}
    before = scores.iloc[pos - 1] if pos > 0 else pd.Series({"total_home_score": 0, "total_away_score": 0})
    gained = {home: score[home] - before["total_home_score"], away: score[away] - before["total_away_score"]}
    first_def = revealed["defteam"].dropna()
    receives_2h = first_def.iloc[0] if not first_def.empty else None

    ptype = s["play_type"]
    yl = float(s["yardline_100"]) if pd.notna(s["yardline_100"]) else 75.0
    desc_s = desc.iloc[pos]
    flag = lambda c: pd.notna(s.get(c)) and float(s.get(c)) == 1  # noqa: E731
    secs = {"run": RUN_SECS, "pass": RUN_SECS, "qb_kneel": KNEEL_SECS, "qb_spike": 1,
            "punt": PUNT_SECS, "field_goal": 5, "kickoff": KICKOFF_SECS}.get(ptype, 0)
    gsr = s["game_seconds_remaining"]
    if pd.isna(gsr):
        half = None   # untimed college overtime
    else:
        g = float(gsr) - secs
        half = g - 1800 if s["qtr"] <= 2 else g
        if half <= 0:
            return None
    two_min = rules.two_minute(season) and s["qtr"] in (2, 4)
    stopped_after = pos < len(revealed) - 1   # a timeout or a quarter break since

    def change(team, other, yardline, extra=0.0, kickoff=False):
        h = None if half is None else max(half - extra, 1.0)
        return team, other, 1, 10.0, yardline, h, False, kickoff

    tb = float(rules.touchback(season))
    scorer = home if gained[home] > 0 else (away if gained[away] > 0 else None)
    try_row = ptype == "extra_point" or pd.notna(s.get("two_point_conv_result"))
    if scorer is not None and (flag("touchdown") or try_row or flag("safety")
                               or s.get("field_goal_result") == "made"):
        # The scorer kicks off (after a safety, the team scored on does).
        recv = scorer if flag("safety") else (away if scorer == home else home)
        res = change(recv, home if recv == away else away, tb, KICKOFF_SECS, kickoff=True)
    elif flag("touchdown") or try_row:
        return None   # the score isn't in yet
    elif ptype == "kickoff":
        recv, kick = (dfn, off) if flag("fumble_lost") else (off, dfn)
        spot = _end_spot(desc_s, recv, kick)
        res = change(recv, kick, spot if spot is not None else tb)
    elif ptype == "punt":
        recv, kick = (off, dfn) if flag("fumble_lost") else (dfn, off)
        spot = _end_spot(desc_s, recv, kick)
        if spot is None:
            spot = 80.0 if yl - NET_PUNT < 20 else 100 - (yl - NET_PUNT)
        res = change(recv, kick, spot)
    elif flag("interception") or flag("fumble_lost"):
        spot = _end_spot(desc_s, dfn, off)
        res = change(dfn, off, spot if spot is not None else 100 - yl)
    elif ptype == "field_goal":
        res = change(dfn, off, 100 - max(yl + rules.missed_fg_back, 20))
    else:
        if pd.isna(s["down"]) or pd.isna(s["ydstogo"]):
            return None
        down, togo = int(s["down"]), float(s["ydstogo"])
        if ptype == "no_play":
            pen = float(s["penalty_yards"]) if pd.notna(s.get("penalty_yards")) else 0.0
            yards = pen if s.get("penalty_team") == dfn else (-pen if s.get("penalty_team") == off else 0.0)
            new_down = 1 if flag("first_down") else down
        else:
            yards = float(s["yards_gained"]) if pd.notna(s["yards_gained"]) else 0.0
            new_down = 1 if flag("first_down") else down + 1
        new_yl = min(max(yl - yards, 1.0), 99.0)
        if new_down > 4:   # turned over on downs
            res = change(dfn, off, 100 - new_yl)
        else:
            new_togo = min(10.0, new_yl) if new_down == 1 else max(togo - yards, 1.0)
            incomplete = (ptype == "pass" and not flag("complete_pass") and not flag("sack")
                          and not flag("interception"))
            oob = bool(_OOB.search(desc_s)) and half is not None and \
                half <= rules.oob_stop_secs[0 if s["qtr"] <= 2 else 1]
            first = new_down == 1 and half is not None and half <= rules.first_down_stop_secs
            at_warning = two_min and half is not None and half + secs > TWO_MINUTES >= half
            running = not (incomplete or ptype in ("qb_spike", "no_play") or oob or first
                           or flag("penalty") or at_warning or stopped_after or half is None)
            res = (off, dfn, new_down, new_togo, new_yl, half, running, False)
    team, other, down, togo, yardline, h, running, kickoff = res
    qtr = int(s["qtr"])
    if h is not None and qtr <= 4:
        qtr = (1 if h > 900 else 2) if qtr <= 2 else (3 if h > 900 else 4)
    return Snap(team, other, qtr, h, running and not stopped_after, int(down), float(togo),
                float(yardline), timeouts_left(revealed, home, away), score, kickoff,
                season, home, receives_2h)


# How often an offense passes (a pass play: attempts and sacks; scrambles
# count as runs, as in nflfastR's play_type) by down, distance, its score
# margin, the clock and the field zone: a trailing team throws more, the later
# it gets (in the last 2:00 of the 4th, 2019-2025 NFL: 83-91% trailing, 71%
# tied, 11-20% leading), and offenses run more near either goal line (1st down
# inside the opponent's 20 or backed up inside their own 10).
# tools/build_pass_rate_table.py fits it into models/pass_rate.csv, one table
# per league. Without the zone, a cell is shrunk toward its down × distance ×
# phase rate (and that toward down × distance) by PASS_SHRINK plays; the zone
# then moves it by one shift in log odds per down × distance × zone (prior sd
# PASS_ZONE_SD), and the cell's own plays in the zone count against that by
# PASS_ZONE_SHRINK plays.
PASS_DIST_BINS = [0, 2, 6, 10, 99]                  # ydstogo: 1-2, 3-6, 7-10, 11+
PASS_MARGIN_BINS = [-99, -9, -4, -1, 0, 3, 8, 99]   # down 9+, 4-8, 1-3, tied, up 1-3, 4-8, 9+
PASS_PHASES = ["1st half", "last 2:00 of the 1st half", "3rd quarter", "4th, 15:00-10:00",
               "4th, 10:00-5:00", "4th, 5:00-2:00", "4th, last 2:00"]
# yardline_100: the opponent's 1-5, its 6-20, its 21 to midfield, the offense's
# own 49-10, its own 9-5, its own 4-1
PASS_ZONE_BINS = [0, 5, 20, 50, 90, 95, 100]
PASS_ZONES = ["opp 1–5", "opp 6–20", "opp 21–50", "own 10–49", "own 5–9", "own 1–4"]
PASS_ZONE_UNKNOWN = 3                               # a play without a spot: own 49-10, the most common
PASS_BASE_KEYS = ["down", "dist_bin", "margin_bin", "phase"]
PASS_KEYS = [*PASS_BASE_KEYS, "zone"]
PASS_SHRINK = 30
PASS_ZONE_SHRINK = 60
PASS_ZONE_SD = 0.5


def pass_phase(qtr, half_secs) -> int:
    """`PASS_PHASES` index of a snap in `qtr` with `half_secs` left in the
    half (in overtime, the period; None if untimed: like the 4th's last 5:00)."""
    if qtr > 4:
        return 6 if half_secs is not None and pd.notna(half_secs) and half_secs <= TWO_MINUTES else 5
    if qtr <= 2:
        return int(qtr == 2 and pd.notna(half_secs) and half_secs <= TWO_MINUTES)
    if qtr == 3:
        return 2
    if pd.isna(half_secs):
        return 5
    return 3 if half_secs > 600 else 4 if half_secs > 300 else 5 if half_secs > TWO_MINUTES else 6


def pass_zones(yardline_100) -> np.ndarray:
    """`PASS_ZONES` index of each spot (`PASS_ZONE_UNKNOWN` without one)."""
    zone = pd.cut(np.asarray(yardline_100, dtype=float), PASS_ZONE_BINS, labels=False)
    return np.where(np.isnan(zone), PASS_ZONE_UNKNOWN, zone).astype(float)


def _pass_bins(down, togo, margin, phase, yardline_100) -> pd.DataFrame:
    return pd.DataFrame({
        "down": np.asarray(down, dtype=float),
        "dist_bin": pd.cut(np.asarray(togo, dtype=float), PASS_DIST_BINS, labels=False),
        "margin_bin": pd.cut(np.asarray(margin, dtype=float), PASS_MARGIN_BINS, labels=False),
        "phase": np.asarray(phase, dtype=float),
        "zone": pass_zones(yardline_100)})


def pass_calls(pbp: pd.DataFrame) -> pd.DataFrame:
    """`pbp`'s passes and runs on downs (no kneels or spikes), binned
    (`PASS_KEYS`) with `pass` 1 for a pass play. `pbp` must hold whole games,
    in order (the margin is the score before the snap)."""
    margin = pre_play_margin(pbp)
    margin = margin.where(pbp["posteam"] == pbp["home_team"], -margin)
    gsr = pbp["game_seconds_remaining"]
    half = gsr.where(pbp["qtr"] > 2, gsr - 1800)
    phase = [pass_phase(q, h) for q, h in zip(pbp["qtr"], half)]
    out = _pass_bins(pbp["down"], pbp["ydstogo"], margin, phase, pbp["yardline_100"]).set_index(pbp.index)
    out["pass"] = (pbp["play_type"] == "pass").astype(float)
    keep = (pbp["play_type"].isin(["pass", "run"]) & pbp["down"].between(1, 4)
            & (pbp["qb_kneel"].fillna(0) != 1) & (pbp["qb_spike"].fillna(0) != 1))
    return out[keep].dropna(subset=PASS_KEYS)


def fit_pass_rate(pbp: pd.DataFrame) -> pd.DataFrame:
    """The pass-rate table (`PASS_KEYS`, rate, plays) over every cell, from
    `pass_calls(pbp)` (or `pbp` already binned)."""
    calls = pbp if "pass" in pbp.columns and "phase" in pbp.columns else pass_calls(pbp)
    grid = pd.MultiIndex.from_product(
        [[1, 2, 3, 4], range(len(PASS_DIST_BINS) - 1), range(len(PASS_MARGIN_BINS) - 1),
         range(len(PASS_PHASES)), range(len(PASS_ZONE_BINS) - 1)], names=PASS_KEYS).to_frame(index=False).astype(float)
    overall = calls["pass"].mean()

    def level(keys, prior):
        g = calls.groupby(keys)["pass"].agg(["sum", "size"]).reset_index()
        t = grid[keys].drop_duplicates().merge(g, on=keys, how="left").fillna({"sum": 0, "size": 0})
        if prior is None:
            t["rate"] = (t["sum"] + PASS_SHRINK * overall) / (t["size"] + PASS_SHRINK)
        else:
            t = t.merge(prior[[*prior_keys(prior), "rate"]].rename(columns={"rate": "_p"}),
                        on=prior_keys(prior), how="left")
            t["rate"] = (t["sum"] + PASS_SHRINK * t["_p"]) / (t["size"] + PASS_SHRINK)
        return t

    def prior_keys(t):
        return [k for k in PASS_KEYS if k in t.columns]

    t = level(["down", "dist_bin"], None)
    t = level(["down", "dist_bin", "phase"], t)
    t = level(PASS_BASE_KEYS, t)[[*PASS_BASE_KEYS, "rate"]]
    # The zone's shift in log odds per down × distance (Newton steps, shrunk to 0).
    cells = (grid.merge(t, on=PASS_BASE_KEYS, how="left")
             .merge(calls.groupby(PASS_KEYS)["pass"].agg(["sum", "size"]).reset_index(), on=PASS_KEYS, how="left")
             .fillna({"sum": 0, "size": 0}))
    logit = np.log(cells["rate"] / (1 - cells["rate"]))
    where = [cells[k] for k in ("down", "dist_bin", "zone")]
    shift = pd.Series(0.0, index=cells.index)
    for _ in range(8):
        p = 1 / (1 + np.exp(-(logit + shift)))
        grad = (cells["sum"] - cells["size"] * p).groupby(where).transform("sum") - shift / PASS_ZONE_SD ** 2
        hess = (cells["size"] * p * (1 - p)).groupby(where).transform("sum") + 1 / PASS_ZONE_SD ** 2
        shift = shift + grad / hess
    p = 1 / (1 + np.exp(-(logit + shift)))
    cells["rate"] = (cells["sum"] + PASS_ZONE_SHRINK * p) / (cells["size"] + PASS_ZONE_SHRINK)
    return cells.rename(columns={"size": "plays"})[[*PASS_KEYS, "rate", "plays"]]


def pass_rate(table: pd.DataFrame | None, down, togo, margin, qtr, half_secs,
              yardline_100=np.nan) -> float | None:
    """The share of offenses that pass in this down, distance, score margin
    (the offense's), clock and spot, from `table` (fit_pass_rate()); None
    without one."""
    if table is None or table.empty or pd.isna(down) or pd.isna(togo):
        return None
    key = _pass_bins([min(max(down, 1), 4)], [max(togo, 1)], [margin], [pass_phase(qtr, half_secs)],
                     [yardline_100])
    hit = key.merge(table, on=PASS_KEYS, how="left")["rate"]
    return None if hit.isna().all() else float(hit.iloc[0])


def add_expected_pass(pbp: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """Each of `pass_calls(pbp)`'s plays' pass rate from `table`."""
    calls = pass_calls(pbp)
    r = calls.reset_index().merge(table[[*PASS_KEYS, "rate"]], on=PASS_KEYS, how="left").set_index("index")
    return r["rate"]


# A play the clock stops after, late in a half, in a series that doesn't
# convert (2019-2025 NFL, last 6:00 of the 2nd and 4th): 58% of passes
# (incomplete, out of bounds, a flag), 4% of runs.
PASS_STOP_SHARE = 0.58
RUN_STOP_SHARE = 0.04
# Whistle to the next snap with the clock running, last 6:00 of the 4th
# (2019-2025 NFL, snap to snap less the play): a leading offense milks it, a
# trailing one hurries, by its margin (`PASS_MARGIN_BINS`' edges): down 9+,
# down 1-8, tied, ahead.
RUNOFF_BY_MARGIN = ((-9, 23), (-1, 31), (0, 34))


def runoff_secs(margin: int) -> int:
    """Whistle to the next snap with the clock running, for an offense
    `margin` points ahead (behind if negative)."""
    for upto, secs in RUNOFF_BY_MARGIN:
        if margin <= upto:
            return secs
    return RUNOFF_SECS


def _burn(secs_left: float, running: bool, stop_tos: int, plays: list[float],
          two_min: bool, stops: list[bool] | None = None,
          runoff: float = RUNOFF_SECS) -> tuple[float, int]:
    """Clock left after the offense snaps `plays` (each play's seconds) and
    lets the clock run between them (`runoff`), while the other side spends
    up to `stop_tos` timeouts stopping it, and the two-minute warning stops it
    once if `two_min`. `stops` marks the plays the clock stops after on its
    own (an incomplete pass, out of bounds). Returns (seconds left after the
    last play, timeouts spent)."""
    h, used = secs_left, 0
    for i, p in enumerate(plays):
        if running:
            if used < stop_tos:
                used += 1
            else:
                nxt = h - runoff
                h = TWO_MINUTES if two_min and h > TWO_MINUTES >= nxt else nxt
        if h <= 0:
            return 0.0, used
        start, h = h, h - p
        running = not (two_min and start > TWO_MINUTES >= h) and not (stops and stops[i])
        if h <= 0:
            return 0.0, used
    return h, used


def _expected_burn(secs_left: float, running: bool, stop_tos: int, plays: list[float],
                   two_min: bool, stop_probs: list[float], runoff: float) -> tuple[float, float, float, float]:
    """`_burn()` over every way the clock could stop or run after each play,
    weighted by `stop_probs`. Returns the expected clock left, the expected
    timeouts spent, and the clock's 10th and 90th percentiles."""
    out = []
    for stops in product((False, True), repeat=len(plays)):
        w = float(np.prod([q if s else 1 - q for s, q in zip(stops, stop_probs)]))
        if w > 0:
            out.append((*_burn(secs_left, running, stop_tos, plays, two_min, list(stops), runoff), w))
    left, used, w = (np.array(c, dtype=float) for c in zip(*out))
    w = w / w.sum()
    order = np.argsort(left)
    cum = np.cumsum(w[order])
    pct = lambda q: float(left[order][np.searchsorted(cum, q)])  # noqa: E731
    return float(left @ w), float(used @ w), pct(0.1), pct(0.9)


def series_calls(snap: Snap, pass_rates: pd.DataFrame | None, plays: int) -> list[float]:
    """The pass rate of each of the offense's next `plays` snaps if none of
    them gains (the down goes up, the distance and spot stay), from `pass_rates`; 0
    (runs) without a table."""
    margin = snap.score[snap.posteam] - snap.score[snap.defteam]
    out = []
    for i in range(plays):
        p = pass_rate(pass_rates, snap.down + i, snap.ydstogo, margin, snap.qtr, snap.half_secs,
                      snap.yardline_100)
        out.append(0.0 if p is None else p)
    return out


def three_and_out(snap: Snap, rules: ClockRules, pass_rates: pd.DataFrame | None = None,
                  go_for_it: bool = False) -> pd.DataFrame:
    """If the offense doesn't gain a first down on the downs left before 4th
    and then kicks (a punt, or a field goal in range), when the other team
    gets the ball back, one row per number of timeouts it's willing to spend
    stopping the clock, most first. Each down is a pass or a run as often as
    offenses call one there (`pass_rates`, by the score, clock and spot: a trailing
    team throws, and an incomplete pass stops the clock); without a table,
    every down is a run. With `go_for_it`, the offense also runs a 4th down
    and turns it over on downs at the spot.
    In field-goal range late in a half (`milks_for_kick()`) every down is a
    run with the whole play clock used, and the kick comes even when the
    clock would run out first (the offense's own timeout, the half's last play).
    Columns: Timeouts used and Timeouts left (expected), Ball back with
    (expected seconds), Low / High (its 10th / 90th percentiles), Kicked last
    (the field goal is the half's last play), Pass rate (the
    downs' mean), Plays (about how many the other team can run then,
    `plays_left()`); plus the other team's state then for a win probability
    model (`wp_state`)."""
    if snap.half_secs is None or snap.down > 4:
        return pd.DataFrame()
    fg = snap.yardline_100 <= FG_RANGE and not go_for_it
    # In range late in the 4th, it runs and uses the play clock to kick last.
    milk = fg and milks_for_kick(snap)
    downs = max((5 if go_for_it else 4) - snap.down, 0)
    calls = [0.0] * downs if milk else series_calls(snap, pass_rates, downs)
    stop_probs = [p * PASS_STOP_SHARE + (1 - p) * RUN_STOP_SHARE for p in calls]
    margin = snap.score[snap.posteam] - snap.score[snap.defteam]
    two_min = rules.two_minute(snap.season) and snap.qtr in (2, 4)
    tos = snap.timeouts.get(snap.defteam) or 0
    # A defense still ahead after the kick doesn't stop the clock for the offense.
    spend = 0 if margin + (3 if fg else 0) < 0 else tos
    plays = [RUN_SECS] * downs + ([] if go_for_it else [FG_SECS if fg else PUNT_SECS])
    probs = stop_probs + ([] if go_for_it else [1.0])   # a kick changes possession: the clock stops
    rows, seen = [], set()
    for k in range(spend, -1, -1):
        left, used, low, high = _expected_burn(snap.half_secs, snap.running, k, plays, two_min, probs,
                                               RUNOFF_SECS if milk else runoff_secs(margin))
        key = (round(left), round(used, 1))
        if key in seen:
            continue
        seen.add(key)
        back = int(round(tos - used))   # for the models, which read whole timeouts
        if left <= 0 and not milk:   # the clock runs out first: no kick
            yl, lead = 75.0, 0
        elif go_for_it:
            yl, lead = 100 - snap.yardline_100, 0
        elif fg:
            yl, lead = float(rules.touchback(snap.season)), 3
        else:
            yl = 80.0 if snap.yardline_100 - NET_PUNT < 20 else 100 - (snap.yardline_100 - NET_PUNT)
            lead = 0
        rows.append({"Timeouts used": used, "Ball back with": left, "Low": low, "High": high,
                     "Kicked last": milk and left < 0.5,
                     "Timeouts left": tos - used, "Pass rate": float(np.mean(calls)) if calls else np.nan,
                     "Plays": plays_left(left, clock_stops(snap, snap.defteam, left, back, rules)),
                     **wp_state(snap, snap.defteam, left, back,
                                snap.timeouts.get(snap.posteam), yl, -lead)})
    return pd.DataFrame(rows)


def milks_for_kick(snap: Snap) -> bool:
    """An offense in field-goal range late in a half runs the ball and lets
    the play clock run, to kick with as little time left for the other team
    as it can: in the 2nd quarter whatever the score, in the 4th when a field
    goal ties or keeps it ahead."""
    if snap.half_secs is None or snap.qtr not in (2, 4) or snap.kickoff or snap.down > 4:
        return False
    if snap.qtr == 4 and snap.score[snap.posteam] - snap.score[snap.defteam] < -3:
        return False
    return snap.yardline_100 <= FG_RANGE


def first_downs_to_kick_last(snap: Snap, rules: ClockRules, max_first_downs: int = 3) -> int | None:
    """How many more first downs an offense in field-goal range needs to run
    the clock out and kick on the last play: running every down and using
    the play clock, the defense spending all its timeouts, the kick snapped
    on 4th down (its own timeout stops the clock for it). 0 if the downs it
    has are enough; None if it would need more than `max_first_downs`."""
    if snap.half_secs is None or snap.down > 4:
        return None
    two_min = rules.two_minute(snap.season) and snap.qtr in (2, 4)
    tos = snap.timeouts.get(snap.defteam) or 0
    for n in range(max_first_downs + 1):
        # Runs to convert each first down (on 3rd down), then three more and the kick's snap.
        runs = max(4 - snap.down, 0) if n == 0 else max(4 - snap.down, 1) + 3 * (n - 1) + 3
        if _burn(snap.half_secs, snap.running, tos, [RUN_SECS] * runs + [0], two_min,
                 runoff=RUNOFF_SECS)[0] <= 0:
            return n
    return None


def after_three_and_out(snap: Snap, row: dict) -> Snap:
    """The other team's first snap after `three_and_out()`'s `row`: 1st & 10
    at the row's spot with its clock (stopped: the ball changed hands) and
    timeouts."""
    tos = dict(snap.timeouts)
    tos[snap.defteam] = int(row["_posteam_timeouts_remaining"]) \
        if pd.notna(row["_posteam_timeouts_remaining"]) else None
    return replace(snap, posteam=snap.defteam, defteam=snap.posteam, half_secs=float(row["Ball back with"]),
                   running=False, down=1, ydstogo=10.0, yardline_100=float(row["_yardline_100"]),
                   timeouts=tos, kickoff=False)


# A trailing offense's pace late in a half, from 2024 NFL plays (trailing by
# 1-16, last 5:00 of the 4th or 2:00 of the 2nd): 44% of its plays stop the
# clock (incomplete, out of bounds, spike, flag) and take ~6s snap to snap; a
# play with the clock running takes 24s, or ~7s when a timeout stops it.
HURRY_PLAY_SECS = 6
HURRY_RUNOFF_SECS = 18
HURRY_STOP_SHARE = 0.44


def plays_left(half_secs: float, stops: int) -> int:
    """About how many snaps a hurrying offense gets in `half_secs` with
    `stops` clock stoppages of its own (timeouts, the two-minute warning):
    each saves the runoff after one play the clock would run on. Never more
    than if every play stopped the clock."""
    if half_secs is None or half_secs <= 0:
        return 0
    per_play = HURRY_PLAY_SECS + (1 - HURRY_STOP_SHARE) * HURRY_RUNOFF_SECS
    n = min((half_secs + stops * HURRY_RUNOFF_SECS) / per_play, half_secs / HURRY_PLAY_SECS)
    return max(int(n), 1)


def clock_stops(snap: Snap, team: str, half_secs: float, tos: int | None, rules: ClockRules) -> int:
    """`team`'s clock stoppages with `half_secs` left: its timeouts, plus the
    two-minute warning while it's still to come."""
    warn = rules.two_minute(snap.season) and snap.qtr in (2, 4) and half_secs > TWO_MINUTES
    return (tos or 0) + int(warn)


def first_downs_to_kneel(snap: Snap, rules: ClockRules, max_first_downs: int = 3) -> int | None:
    """How many more first downs the offense needs before it can kneel out
    the half: 0 if it can kneel now, with the defense spending all its
    timeouts. None if it would need more than `max_first_downs`."""
    if snap.half_secs is None:
        return None
    two_min = rules.two_minute(snap.season) and snap.qtr in (2, 4)
    tos = snap.timeouts.get(snap.defteam) or 0
    for n in range(max_first_downs + 1):
        # Runs to convert each first down (on 3rd down), then kneels on 1st to 4th.
        plays = [KNEEL_SECS] * (5 - snap.down) if n == 0 else \
            [RUN_SECS] * (max(4 - snap.down, 1) + 3 * (n - 1)) + [KNEEL_SECS] * 4
        if _burn(snap.half_secs, snap.running, tos, plays, two_min)[0] <= 0:
            return n
    return None


def scores_needed(behind: int) -> str:
    """What it takes to tie or win, `behind` points down."""
    if behind <= 0:
        return ""
    if behind <= 2:
        return "a field goal wins it"
    if behind == 3:
        return "a field goal ties, a touchdown wins"
    if behind <= 6:
        return "needs a touchdown"
    if behind == 7:
        return "a touchdown ties, with a two-point try to win"
    if behind == 8:
        return "a touchdown and a two-point try tie it"
    n = int(np.ceil(behind / 8))
    return f"needs {n} scores"


def wp_state(snap: Snap, team: str, half_secs: float, tos: int | None, opp_tos: int | None,
             yardline_100: float, diff_change: int = 0) -> dict:
    """`team` with the ball 1st & 10 at `yardline_100` with `half_secs` left,
    as the columns nflfastR's win probability model reads (prefixed `_`, so a
    table can carry them hidden). `diff_change` adds to its score margin."""
    other = next(t for t in snap.score if t != team)
    first_half = snap.qtr <= 2
    game = half_secs + (1800 if first_half else 0) if snap.qtr <= 4 else np.nan
    return {"_posteam": team, "_home": float(team == snap.home), "_qtr": snap.qtr,
            "_half_seconds_remaining": half_secs, "_game_seconds_remaining": game,
            "_score_differential": snap.score[team] - snap.score[other] + diff_change,
            "_down": 1.0, "_ydstogo": 10.0, "_yardline_100": yardline_100,
            "_posteam_timeouts_remaining": tos, "_defteam_timeouts_remaining": opp_tos,
            "_receive_2h_ko": float(first_half and team == snap.receives_2h)}


def snap_wp_state(snap: Snap) -> dict:
    """The next snap itself, as `wp_state()` columns."""
    st = wp_state(snap, snap.posteam, snap.half_secs if snap.half_secs is not None else np.nan,
                  snap.timeouts.get(snap.posteam), snap.timeouts.get(snap.defteam), snap.yardline_100)
    st.update({"_down": float(snap.down), "_ydstogo": snap.ydstogo})
    return st


def fmt_clock(secs: float | None) -> str:
    if secs is None or pd.isna(secs):
        return "—"
    s = int(round(max(secs, 0)))
    return f"{s // 60}:{s % 60:02d}"


# ---------- Play labels ----------
def start_label(v) -> str:
    """Avg Start (yards from the offense's own goal line) as a spot: "Own
    28", "50", "Opp 45"."""
    if pd.isna(v):
        return "—"
    v = round(float(v))
    return f"Own {v}" if v < 50 else ("50" if v == 50 else f"Opp {100 - v}")


def field_pos_label(r) -> str:
    yl = r["yardline_100"]
    if pd.isna(yl):
        return ""
    yl = int(yl)
    if yl > 50:
        return f"OWN {100 - yl}"
    elif yl == 50:
        return "50"
    else:
        return f"OPP {yl}"

def play_type_label(r) -> str:
    down = r["down"]
    is_pass = r["pass_attempt"] == 1
    is_run = r["rush_attempt"] == 1
    icon = "🏈 " if is_pass else ("🏃 " if is_run else "")
    play_kind = f"{icon}Pass" if is_pass else (f"{icon}Run" if is_run else "")
    if pd.notna(down) and down in (3, 4):
        prefix = "3rd" if down == 3 else "4th"
        return f"{prefix} & {play_kind}" if play_kind else prefix
    return play_kind

def down_distance(r) -> str:
    if pd.notna(r["down"]) and pd.notna(r["ydstogo"]):
        return f"{int(r['down'])} & {int(r['ydstogo'])}"
    return ""

def success_emoji(r) -> str:
    if pd.notna(r["epa"]) and r["epa"] > 0:
        return "✅"
    return ""


# ---------- 4th-down decisions ----------
# Go for it, kick a field goal or punt: the offense's win probability after
# each, nflfastR's WP model on the state each outcome leaves (a simpler cousin
# of nflverse's nfl4th). NFL regulation only, the WP model's range.
# models/fourth_down.csv (tools/build_fourth_down_table.py, `fit_fourth_down()`)
# holds what the model doesn't: how often a 3rd or 4th down converts by
# distance and how far past the marker a conversion goes, and where a punt
# leaves the other team by the punting spot.
FOURTH_TOGO_BINS = [0, 1, 2, 3, 4, 5, 7, 10, 15, 99]  # ydstogo cells (a, b]
FOURTH_PUNT_BINS = list(range(30, 101, 5))             # yardline_100 cells (a, b]
FOURTH_TD_BINS = list(range(0, 101, 5))                # yardline_100 cells (a, b] of the "td" rows
FOURTH_OPTIONS = ("Go", "FG", "Punt")
FOURTH_PLAY_SECS = 6     # a snap's runoff, for every option, as nfl4th takes it
FG_LEVELS = (0.7, 0.8, 0.9)  # Game management: where a field goal becomes this likely
FG_SHOW_FROM = 50            # Game management shows the field goal's chance from the 50 in


def fg_spots(curve, levels=FG_LEVELS) -> dict:
    """For each make rate in `levels`, the farthest spot (yardline_100) from
    which a field goal is good at least that often, None where none is.
    `curve[i]` is the make rate from yardline_100 i + 1 (1..99)."""
    c = np.asarray(curve, dtype=float)
    out = {}
    for lv in levels:
        ok = np.flatnonzero(c >= lv)
        out[lv] = int(ok.max()) + 1 if ok.size else None
    return out


FOURTH_FG_MAX = 45       # no field goal option past the 45 (a 62-yarder)
FOURTH_PUNT_MIN = 30     # no punt option inside the 30
FOURTH_XP_PROB = 0.94    # a touchdown's try counted as an extra point
FOURTH_KICK_BACK = 7     # a field goal is kicked 7 yards behind the line
FOURTH_TOSS_UP = 0.01    # a call within 1 WP point of the best is "close"


def _fourth_bin(togo) -> np.ndarray:
    return pd.cut(np.asarray(togo, dtype=float), FOURTH_TOGO_BINS, labels=False)


def fit_fourth_down(pbp: pd.DataFrame) -> pd.DataFrame:
    """The 4th-down table from nflverse-layout plays: kind "go" per ydstogo
    cell (`FOURTH_TOGO_BINS`), with `rate` (3rd and 4th downs, passes and runs,
    that gained a first down or scored), `extra` (a conversion's mean yards
    past the marker) and `fail` (a failure's mean yards gained); kind "td" per
    spot (`FOURTH_TD_BINS`), `rate` the snap's own touchdown; kind "punt"
    per spot (`FOURTH_PUNT_BINS`), with `opp_yl` (the receiving team's mean
    yardline_100 on its first snap after the punt). `plays` counts each."""
    df = pbp.reset_index(drop=True)
    snap = (df["down"].isin([3, 4]) & df["play_type"].isin(["pass", "run"])
            & (df["qb_kneel"].fillna(0) == 0) & (df["qb_spike"].fillna(0) == 0)
            & (df.get("no_play", pd.Series(0, index=df.index)).fillna(0) == 0)
            & (df["qtr"] <= 4))
    s = df[snap]
    conv = ((s["first_down"].fillna(0) == 1) | (s["pass_touchdown"].fillna(0) == 1)
            | (s["rush_touchdown"].fillna(0) == 1))
    gained = s["yards_gained"].fillna(0)
    g = pd.DataFrame({"bin": _fourth_bin(s["ydstogo"]), "conv": conv,
                      "extra": (gained - s["ydstogo"]).where(conv), "fail": gained.where(~conv)})
    go = g.groupby("bin").agg(rate=("conv", "mean"), extra=("extra", "mean"),
                              fail=("fail", "mean"), plays=("conv", "size")).reset_index()
    go.insert(0, "kind", "go")
    # The offense's touchdown on the snap itself, by the spot: what going for it
    # is worth when the clock runs out on the play.
    tdg = pd.DataFrame({"bin": pd.cut(s["yardline_100"], FOURTH_TD_BINS, labels=False),
                        "td": ((s["pass_touchdown"].fillna(0) == 1) | (s["rush_touchdown"].fillna(0) == 1))})
    td = tdg.groupby("bin").agg(rate=("td", "mean"), plays=("td", "size")).reset_index()
    td.insert(0, "kind", "td")

    # The first snap after a punt: the next row of the game with a down.
    downs = df[df["down"].notna()]
    nxt = downs[["game_id", "posteam", "yardline_100"]].shift(-1)
    pidx = df.index[(df["play_type"] == "punt") & (df["qtr"] <= 4)]
    rows = []
    for i in pidx:
        later = downs.index.searchsorted(i, side="right")
        if later >= len(downs):
            continue
        n = downs.iloc[later]
        if n["game_id"] != df.at[i, "game_id"] or n["posteam"] != df.at[i, "defteam"]:
            continue  # a return touchdown, a muff the kicking team kept, the half's end
        rows.append((df.at[i, "yardline_100"], n["yardline_100"]))
    p = pd.DataFrame(rows, columns=["yl", "opp_yl"])
    p["bin"] = pd.cut(p["yl"], FOURTH_PUNT_BINS, labels=False)
    punt = p.groupby("bin").agg(opp_yl=("opp_yl", "mean"), plays=("opp_yl", "size")).reset_index()
    punt.insert(0, "kind", "punt")
    return pd.concat([go, td, punt], ignore_index=True)[["kind", "bin", "rate", "extra", "fail",
                                                    "opp_yl", "plays"]]


def fourth_situations(pbp: pd.DataFrame) -> pd.DataFrame:
    """The 4th downs of `pbp` (whole games in order, nflverse layout) the
    decision model takes: regulation, a pass, run, punt or field goal try not
    wiped out by a penalty. Columns: the model's state (`posteam`, `home`,
    `qtr`, half and game seconds left, `score_differential`, `ydstogo`,
    `yardline_100`, both timeouts, `receive_2h_ko`, `season`, `roof`,
    `spread_line`) plus `choice` (Go / FG / Punt), the row's index in `pbp`
    as `row`, and `week` / `postseason` where `pbp` has them."""
    df = pbp.reset_index(drop=True)
    kind = df["play_type"].map({"pass": "Go", "run": "Go", "field_goal": "FG", "punt": "Punt"})
    no_play = df["desc"].astype(str).str.contains(r"\bNo Play\b", case=False, regex=True)
    keep = ((df["down"] == 4) & kind.notna() & (df["qtr"] <= 4) & ~no_play
            & df["posteam"].notna() & df["yardline_100"].notna() & df["ydstogo"].notna()
            & df["game_seconds_remaining"].notna())
    if not keep.any():
        return pd.DataFrame()
    margin = pre_play_margin(df)
    first_def = df.groupby("game_id")["defteam"].transform(
        lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    d = df[keep]
    home = (d["posteam"] == d["home_team"])
    is_home = home.to_numpy()
    ht, at = d["home_timeouts_remaining"], d["away_timeouts_remaining"]
    gsr = d["game_seconds_remaining"].astype(float)
    return pd.DataFrame({
        "row": d.index, "game_id": d["game_id"].to_numpy(), "posteam": d["posteam"].to_numpy(),
        "defteam": d["defteam"].to_numpy(), "home": is_home.astype(float),
        "qtr": d["qtr"].to_numpy(),
        "half_seconds_remaining": np.where(d["qtr"] <= 2, gsr - 1800, gsr),
        "game_seconds_remaining": gsr.to_numpy(),
        "score_differential": np.where(is_home, margin[keep], -margin[keep]),
        "ydstogo": d["ydstogo"].astype(float).to_numpy(),
        "yardline_100": d["yardline_100"].astype(float).to_numpy(),
        "posteam_timeouts_remaining": np.where(is_home, ht, at).astype(float),
        "defteam_timeouts_remaining": np.where(is_home, at, ht).astype(float),
        "receive_2h_ko": ((d["qtr"] <= 2) & (d["posteam"] == first_def[keep])).astype(float).to_numpy(),
        "season": d["season"].astype(float).to_numpy() if "season" in d.columns else np.nan,
        "week": d["week"].astype(float).to_numpy() if "week" in d.columns else np.nan,
        "postseason": d["postseason"].astype(bool).to_numpy() if "postseason" in d.columns else False,
        "roof": d["roof"].to_numpy() if "roof" in d.columns else None,
        "spread_line": (d["spread_line"].astype(float).to_numpy()
                        if "spread_line" in d.columns else np.nan),
        "coach": (np.where(is_home, d["home_coach"], d["away_coach"])
                  if {"home_coach", "away_coach"} <= set(d.columns) else None),
        "choice": kind[keep].to_numpy(),
    }).reset_index(drop=True)


def last_play(snap: Snap | None) -> bool:
    """The next snap is the half's last: the clock runs out on it, whatever the
    down (`FOURTH_PLAY_SECS`), at the end of the 2nd or 4th quarter."""
    return (snap is not None and not snap.kickoff and snap.half_secs is not None
            and snap.qtr in (2, 4) and snap.half_secs <= FOURTH_PLAY_SECS)


def snap_fourth_situation(snap: Snap, roof=None, spread_line=np.nan) -> pd.DataFrame:
    """The next snap as a one-row `fourth_situations()` frame, without
    `choice`: a 4th down in regulation, or any down on the half's last play
    (`last_play()`); empty otherwise. `spread_line`: the game's pregame
    spread, home favored positive."""
    if (snap is None or snap.qtr > 4 or snap.half_secs is None or snap.kickoff
            or (snap.down != 4 and not last_play(snap))):
        return pd.DataFrame()
    other = snap.defteam
    game = snap.half_secs + (1800 if snap.qtr <= 2 else 0)
    return pd.DataFrame([{
        "row": -1, "posteam": snap.posteam, "defteam": other, "home": float(snap.posteam == snap.home),
        "qtr": snap.qtr, "half_seconds_remaining": snap.half_secs, "game_seconds_remaining": game,
        "score_differential": snap.score[snap.posteam] - snap.score[other],
        "ydstogo": float(snap.ydstogo), "yardline_100": float(snap.yardline_100),
        "posteam_timeouts_remaining": snap.timeouts.get(snap.posteam),
        "defteam_timeouts_remaining": snap.timeouts.get(other),
        "receive_2h_ko": float(snap.qtr <= 2 and snap.posteam == snap.receives_2h),
        "season": snap.season, "roof": roof, "spread_line": spread_line}])


# The state a WP model gets. `spread_line` (home favored positive, so it
# needs no flip when the ball changes hands) is for college's model, which
# reads the pregame spread; nflfastR's non-spread model ignores it.
_WP_STATE_COLS = ["receive_2h_ko", "home", "half_seconds_remaining", "game_seconds_remaining",
                  "score_differential", "down", "ydstogo", "yardline_100",
                  "posteam_timeouts_remaining", "defteam_timeouts_remaining", "spread_line"]


def _after(s: pd.DataFrame, yl, diff_change, flip: bool) -> pd.DataFrame:
    """1st & 10 (or goal) at `yl` one snap after the situations `s`, for the
    offense (`flip` False) or the other team (True), the offense's margin
    changed by `diff_change` first."""
    out = s.copy()
    yl = np.clip(np.asarray(yl, dtype=float), 1, 99)
    secs = FOURTH_PLAY_SECS
    out["half_seconds_remaining"] = (s["half_seconds_remaining"] - secs).clip(lower=0)
    out["game_seconds_remaining"] = (s["game_seconds_remaining"] - secs).clip(lower=0)
    diff = s["score_differential"] + diff_change
    if flip:
        out["home"] = 1 - s["home"]
        out["score_differential"] = -diff
        out["posteam_timeouts_remaining"] = s["defteam_timeouts_remaining"]
        out["defteam_timeouts_remaining"] = s["posteam_timeouts_remaining"]
        out["receive_2h_ko"] = np.where(s["qtr"] <= 2, 1 - s["receive_2h_ko"], 0.0)
    else:
        out["score_differential"] = diff
    out["down"] = 1.0
    out["yardline_100"] = yl
    out["ydstogo"] = np.minimum(10.0, yl)
    return out


def _half_over_wp(s: pd.DataFrame, pts, wp, kickoff_yl) -> np.ndarray:
    """The offense's win probability once the half ends with its margin
    changed by `pts`: at the end of the game 1, 0 or ½ (a tie goes to
    overtime); at halftime, the 2nd half's first snap after its kickoff, by
    whoever receives it."""
    diff = (s["score_differential"] + pts).to_numpy(float)
    out = np.where(diff > 0, 1.0, np.where(diff < 0, 0.0, 0.5))
    half = (s["qtr"] == 2).to_numpy()
    if half.any():
        h = s[half].copy()
        recv = h["receive_2h_ko"].to_numpy() == 1  # the offense receives
        h["home"] = np.where(recv, h["home"], 1 - h["home"])
        h["score_differential"] = np.where(recv, diff[half], -diff[half])
        h["half_seconds_remaining"] = 1800.0
        h["game_seconds_remaining"] = 1800.0
        h["posteam_timeouts_remaining"] = 3.0
        h["defteam_timeouts_remaining"] = 3.0
        h["receive_2h_ko"] = 0.0
        h["down"], h["ydstogo"] = 1.0, 10.0
        h["yardline_100"] = np.asarray(kickoff_yl(h), dtype=float)
        p = np.asarray(wp(h[_WP_STATE_COLS]), dtype=float)
        out[half] = np.where(recv, p, 1 - p)
    return out


def fourth_down_wp(sits: pd.DataFrame, table: pd.DataFrame, wp, fg_prob, kickoff_yl,
                   xp_prob: float = FOURTH_XP_PROB, kick_back: float = FOURTH_KICK_BACK) -> pd.DataFrame:
    """The offense's win probability after going for it, kicking and punting
    on each of `sits` (`fourth_situations()` rows): columns Go, FG, Punt (NaN
    where the option is off: no field goal past `FOURTH_FG_MAX`, no punt
    inside `FOURTH_PUNT_MIN`), Conv % (the chance of converting), FG % and
    Best (the option with the highest). `wp(states)` is the WP model on
    `_WP_STATE_COLS` (the offense's), `fg_prob(sits)` the make chance per row,
    `kickoff_yl(sits)` where the receiving team starts after a kickoff,
    `xp_prob` how often a touchdown's try is worth 7, `kick_back` how far
    behind the line a missed field goal gives the ball back (the NFL's spot of
    the kick; 0 in college, which gives it back at the line). On the half's
    last play also TD % (a touchdown on the snap) and Last."""
    out = pd.DataFrame(index=sits.index, columns=["Go", "FG", "Punt", "Conv %", "FG %"], dtype=float)
    if sits.empty or table is None or table.empty:
        out["Best"] = None
        return out
    s = sits.reset_index(drop=True)
    yl, togo = s["yardline_100"].to_numpy(), s["ydstogo"].to_numpy()
    go = table[table["kind"] == "go"].set_index("bin")
    b = pd.Series(_fourth_bin(togo)).fillna(len(FOURTH_TOGO_BINS) - 2).astype(int)
    rate = go["rate"].reindex(b).to_numpy()
    extra = go["extra"].reindex(b).fillna(0).to_numpy()
    fail = go["fail"].reindex(b).fillna(0).to_numpy()
    kick = np.asarray(kickoff_yl(s), dtype=float)

    def wp_off(states, flip):
        p = np.asarray(wp(states[_WP_STATE_COLS]), dtype=float)
        return 1 - p if flip else p

    def after_td(pts):  # the other team's kickoff after the offense scores
        return wp_off(_after(s, kick, pts, True), True)

    td_wp = xp_prob * after_td(7) + (1 - xp_prob) * after_td(6)
    new_yl = yl - togo - extra
    td = (yl <= togo) | (new_yl <= 0)
    first = wp_off(_after(s, np.maximum(new_yl, 1), 0, False), False)
    success = np.where(td, td_wp, first)
    failed = wp_off(_after(s, 100 - (yl - fail), 0, True), True)
    out_go = rate * success + (1 - rate) * failed

    pfg = np.asarray(fg_prob(s), dtype=float)
    make = wp_off(_after(s, kick, 3, True), True)
    miss = wp_off(_after(s, np.minimum(100 - (yl + kick_back), 80), 0, True), True)
    out_fg = np.where(yl <= FOURTH_FG_MAX, pfg * make + (1 - pfg) * miss, np.nan)

    punt = table[table["kind"] == "punt"].set_index("bin")["opp_yl"]
    pb = pd.Series(pd.cut(yl, FOURTH_PUNT_BINS, labels=False))
    opp = punt.reindex(pb.fillna(0).astype(int)).to_numpy()
    out_punt = np.where(yl > FOURTH_PUNT_MIN, wp_off(_after(s, opp, 0, True), True), np.nan)

    # The clock runs out on the play: the game's over (the 4th quarter) or the
    # 2nd half's kickoff is next (the 2nd), whatever the WP model would make of
    # a state at 0:00. Going for it then pays only with a touchdown on the snap.
    end = (s["half_seconds_remaining"] <= FOURTH_PLAY_SECS).to_numpy() & (s["qtr"] <= 4).to_numpy()
    p_td_all = np.full(len(s), np.nan)
    if end.any():
        e = s[end]
        tdr = table[table["kind"] == "td"].set_index("bin")["rate"]
        p_td = tdr.reindex(pd.Series(pd.cut(e["yardline_100"], FOURTH_TD_BINS, labels=False))
                           .fillna(0).astype(int)).fillna(0).to_numpy()
        after = lambda pts: _half_over_wp(e, pts, wp, kickoff_yl)
        td_end = xp_prob * after(7) + (1 - xp_prob) * after(6)
        none = after(0)
        out_go[end] = p_td * td_end + (1 - p_td) * none
        out_fg[end] = np.where(yl[end] <= FOURTH_FG_MAX, pfg[end] * after(3) + (1 - pfg[end]) * none, np.nan)
        out_punt[end] = np.where(yl[end] > FOURTH_PUNT_MIN, none, np.nan)
        p_td_all[end] = p_td

    res = pd.DataFrame({"Go": out_go, "FG": out_fg, "Punt": out_punt, "Conv %": rate,
                        "FG %": np.where(yl <= FOURTH_FG_MAX, pfg, np.nan),
                        "TD %": p_td_all, "Last": end})
    res["Best"] = res[list(FOURTH_OPTIONS)].idxmax(axis=1)
    res.index = sits.index
    return res


def fourth_down_calls(sits: pd.DataFrame, wps: pd.DataFrame) -> pd.DataFrame:
    """`sits` with `wps` and the grade of each choice: `chosen` (its WP),
    `best_wp`, `lost` (WP points the choice gave up, ≥ 0) and Verdict:
    "Right call", "Close" (within `FOURTH_TOSS_UP`) or "Should have …"."""
    df = pd.concat([sits, wps], axis=1)
    opts = df[list(FOURTH_OPTIONS)]
    df["best_wp"] = opts.max(axis=1)
    if "choice" in df.columns:
        df["chosen"] = [r[c] if c in FOURTH_OPTIONS else np.nan
                        for c, (_, r) in zip(df["choice"], opts.iterrows())]
        df["lost"] = (df["best_wp"] - df["chosen"]).clip(lower=0)
        df["Verdict"] = np.select(
            [df["choice"] == df["Best"], df["lost"] < FOURTH_TOSS_UP],
            ["Right call", "Close"],
            "Should " + df["Best"].map({"Go": "go", "FG": "kick", "Punt": "punt"}).fillna("?"))
    return df


def _fourth_label(r) -> str:
    togo = "goal" if r["yardline_100"] <= r["ydstogo"] else f"{int(r['ydstogo'])}"
    return f"4th & {togo} at {field_pos_label(r)}"


def fourth_down_table(calls: pd.DataFrame, coach_model: dict | None = None,
                      compare: str | None = None, usual_label: str = "Coach usually") -> pd.DataFrame:
    """The replay's 4th-down decisions table: one row per call, Q, Clock,
    Team, Situation, Score (the offense's margin), the WP of each option,
    Call (the best), Choice, Verdict and WP lost; with `coach_model`, Coach
    usually (the team's coach's likeliest choice there, `coach_probs()`; a
    `fit_fourth_choice()` model gives the league's usual call, under
    `usual_label`) and, for a `compare` coach, "<coach> would" (his likeliest
    choice there)."""
    if calls.empty:
        return pd.DataFrame()
    usual = other = None
    if coach_model and compare:
        probs = coach_probs(calls, coach_model, compare)
        other = [f"{o} {p:.0%}" for o, p in zip(probs.idxmax(axis=1), probs.max(axis=1))]
    if coach_model and "coach" in calls.columns:
        parts = [coach_probs(g, coach_model, name if isinstance(name, str) else None)
                 for name, g in calls.groupby(calls["coach"].fillna(""), sort=False)]
        probs = pd.concat(parts).reindex(calls.index)
        usual = [f"{o} {p:.0%}" for o, p in zip(probs.idxmax(axis=1), probs.max(axis=1))]
    rows = []
    for i, (_, r) in enumerate(calls.iterrows()):
        secs = r["half_seconds_remaining"] - (900 if r["qtr"] in (1, 3) else 0)
        m = int(r["score_differential"])
        rows.append({
            "Q": period_label(r["qtr"]), "Clock": fmt_clock(secs), "Team": r["posteam"],
            "Situation": _fourth_label(r), "Score": "Tied" if m == 0 else f"{m:+d}",
            "Go": r["Go"], "FG": r["FG"], "Punt": r["Punt"], "Call": r["Best"],
            "Choice": r.get("choice"), "Verdict": r.get("Verdict"), "WP lost": r.get("lost"),
            **({usual_label: usual[i]} if usual else {}),
            **({f"{compare} would": other[i]} if other else {})})
    return pd.DataFrame(rows)


def fourth_choice_table(sits: pd.DataFrame, model: dict) -> pd.DataFrame:
    """The replay's 4th downs without a WP model (college): one row per 4th
    down, Q, Clock, Team, Situation, Score, how often teams go, kick or punt
    there (`coach_probs()` on `fit_fourth_choice()`'s model), Usually (the
    likeliest) and Choice. Not a grade: what teams do, not what's best."""
    if sits.empty:
        return pd.DataFrame()
    probs = coach_probs(kick_options(sits), model)
    rows = []
    for (_, r), (_, p) in zip(sits.iterrows(), probs.iterrows()):
        secs = r["half_seconds_remaining"] - (900 if r["qtr"] in (1, 3) else 0)
        m = int(r["score_differential"])
        rows.append({
            "Q": period_label(r["qtr"]), "Clock": fmt_clock(secs), "Team": r["posteam"],
            "Situation": _fourth_label(r), "Score": "Tied" if m == 0 else f"{m:+d}",
            "Go": p["Go"], "FG": p["FG"], "Punt": p["Punt"], "Usually": p.idxmax(), "Choice": r["choice"]})
    return pd.DataFrame(rows)


def fourth_down_summary(calls: pd.DataFrame) -> pd.DataFrame:
    """Per team: 4th downs, Go % (how often it went), Model go % (how often
    the model says go), Agree %, Should go (stayed off the field when the
    model, past `FOURTH_TOSS_UP`, said go), WP lost (summed, in WP points),
    sorted by WP lost per call, best first."""
    if calls.empty:
        return pd.DataFrame()
    c = calls.dropna(subset=["Best"])
    g = c.groupby("posteam")
    out = pd.DataFrame({
        "4th downs": g.size(),
        "Go %": g["choice"].apply(lambda s: (s == "Go").mean()),
        "Model go %": g["Best"].apply(lambda s: (s == "Go").mean()),
        "Agree %": g.apply(lambda d: (d["choice"] == d["Best"]).mean(), include_groups=False),
        "Should go": g.apply(lambda d: int(((d["Best"] == "Go") & (d["choice"] != "Go")
                                            & (d["lost"] >= FOURTH_TOSS_UP)).sum()),
                             include_groups=False),
        "WP lost": g["lost"].sum() * 100,
    })
    out["WP lost/call"] = out["WP lost"] / out["4th downs"]
    out.index.name = "Team"
    return out.sort_values("WP lost/call")



# ---------- Coach profiles (4th downs) ----------
# What a coach usually does on 4th down: a league model of how often teams go
# for it (and, when they don't, kick rather than punt) in the same spot, plus
# each coach's own lean, shrunk toward the league by his number of 4th downs.
# The spot is described by what the decision model sees (the WP the go option
# gains over the best kick, the distance, the field, the score and clock), so a
# coach's lean is how much more or less he goes than coaches in the same spots.
# models/fourth_coaches.json (tools/build_coach_table.py, `fit_coach_model()`).
COACH_ZONES = {"own": (50, 100), "mid": (35, 50), "score": (0, 35)}  # yardline_100 (a, b]
COACH_ZONE_LABELS = {"own": "Own half", "mid": "Opp 50–36", "score": "Opp 35 in"}
COACH_SHRINK = 0.25      # prior sd of a coach's overall lean (logit; tools/build_coach_table.py picks it); zone leans get half
COACH_MIN_DOWNS = 50     # coaches with fewer 4th downs aren't listed


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _logit_fit(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 50) -> np.ndarray:
    """Logistic regression coefficients by Newton's method, a small ridge
    penalty on every coefficient but the first (the intercept)."""
    w = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], l2)
    pen[0] = 0.0
    for _ in range(iters):
        p = _sigmoid(X @ w)
        g = X.T @ (y - p) - pen * w
        h = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(h, g)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return w


def _offset_fit(eta: np.ndarray, y: np.ndarray, sd: float) -> float:
    """The one shift of the logits `eta` that best fits `y`, with a normal
    prior of sd `sd` around 0 (so few plays pull it toward 0)."""
    b = 0.0
    for _ in range(30):
        p = _sigmoid(eta + b)
        g = (y - p).sum() - b / sd ** 2
        h = (p * (1 - p)).sum() + 1 / sd ** 2
        b += g / h
        if abs(g / h) < 1e-8:
            break
    return float(b)


GO_FEATURES = ["const", "gain", "gain_pos", "log_togo", "short", "yl", "yl2", "diff", "late",
               "late_diff", "last", "season"]
FG_FEATURES = ["const", "yl", "yl2", "log_togo", "fg_prob", "diff", "late", "late_diff", "last", "season"]


def coach_features(calls: pd.DataFrame) -> pd.DataFrame:
    """The coach model's inputs per 4th down (`fourth_down_calls()` rows)."""
    kick = calls[["FG", "Punt"]].max(axis=1)
    gain = ((calls["Go"] - kick) * 100).clip(-30, 30).fillna(0)
    yl = calls["yardline_100"] / 100
    diff = (calls["score_differential"] / 8).clip(-3, 3)
    late = ((calls["qtr"] == 4) & (calls["half_seconds_remaining"] <= 300)).astype(float)
    last = (calls["half_seconds_remaining"] <= 20).astype(float)  # the half's last snap or two
    return pd.DataFrame({
        "const": 1.0, "gain": gain, "gain_pos": gain.clip(lower=0),
        "log_togo": np.log1p(calls["ydstogo"].clip(1, 30)), "short": (calls["ydstogo"] <= 1).astype(float),
        "yl": yl, "yl2": yl ** 2, "diff": diff, "late": late, "late_diff": late * diff, "last": last,
        "season": (calls["season"].fillna(2025) - 2022) / 3,
        "fg_prob": calls["FG %"].fillna(0),
        # the half's last snap, where a field goal is enough (tied or down 3 or fewer; any lead at halftime)
        "last_kick": last * ((calls["score_differential"] >= -3) | (calls["qtr"] <= 2)).astype(float),
    }, index=calls.index)


def _zone(yl: pd.Series) -> pd.Series:
    out = pd.Series("own", index=yl.index)
    for name, (a, b) in COACH_ZONES.items():
        out[(yl > a) & (yl <= b)] = name
    return out


def fit_coach_model(calls: pd.DataFrame, coach_sd: float = COACH_SHRINK) -> dict:
    """The league go and field-goal models and each coach's leans, from graded
    4th downs (`fourth_down_calls()` rows with `coach` and `choice`)."""
    c = calls.dropna(subset=["Go", "choice"]).copy()
    X = coach_features(c)
    go = (c["choice"] == "Go").to_numpy(float)
    w_go = _logit_fit(X[GO_FEATURES].to_numpy(), go)
    kick = c["choice"] != "Go"
    fg = (c.loc[kick, "choice"] == "FG").to_numpy(float)
    w_fg = _logit_fit(X.loc[kick, FG_FEATURES].to_numpy(), fg)
    eta_go = X[GO_FEATURES].to_numpy() @ w_go
    eta_fg = X[FG_FEATURES].to_numpy() @ w_fg
    zone = _zone(c["yardline_100"]).to_numpy()
    coaches = {}
    for name, idx in c.groupby("coach").indices.items():
        if not isinstance(name, str):
            continue
        b = _offset_fit(eta_go[idx], go[idx], coach_sd)
        zones = {}
        for z in COACH_ZONES:
            m = idx[zone[idx] == z]
            zones[z] = _offset_fit(eta_go[m] + b, go[m], coach_sd / 2) if len(m) else 0.0
        k = idx[kick.to_numpy()[idx]]
        kpos = np.searchsorted(np.flatnonzero(kick.to_numpy()), k)
        b_fg = _offset_fit(eta_fg[kpos], fg[kpos], coach_sd / 2) if len(k) else 0.0
        sub = c.iloc[idx]
        coaches[name] = {
            "go": b, **{f"go_{z}": v for z, v in zones.items()}, "fg": b_fg,
            "downs": int(len(idx)), "seasons": sorted({int(v) for v in sub["season"].dropna()}),
            "go_rate": float(go[idx].mean()), "league_go": float(_sigmoid(eta_go[idx]).mean()),
            "model_go": float((sub["Best"] == "Go").mean()),
            "agree": float((sub["Best"] == sub["choice"]).mean()),
            "wp_lost": float(sub["lost"].mean() * 100),
        }
    return {"go_features": GO_FEATURES, "go": w_go.tolist(), "fg_features": FG_FEATURES,
            "fg": w_fg.tolist(), "coaches": coaches}


def coach_probs(calls: pd.DataFrame, model: dict, coach: str | None = None) -> pd.DataFrame:
    """P(Go), P(FG), P(Punt) on each 4th down for `coach` (his leans on the
    league model), or the league's average coach with None or one the model
    doesn't know. No field goal past `FOURTH_FG_MAX`, no punt inside
    `FOURTH_PUNT_MIN`, as the decision model has them."""
    X = coach_features(calls)
    eta_go = X[model["go_features"]].to_numpy() @ np.asarray(model["go"])
    eta_fg = X[model["fg_features"]].to_numpy() @ np.asarray(model["fg"])
    lean = model["coaches"].get(coach) if coach else None
    if lean:
        zone = _zone(calls["yardline_100"])
        eta_go = eta_go + lean["go"] + zone.map(lambda z: lean.get(f"go_{z}", 0.0)).to_numpy()
        eta_fg = eta_fg + lean["fg"]
    p_go = _sigmoid(eta_go)
    p_fg = _sigmoid(eta_fg)
    no_fg = calls["FG"].isna().to_numpy()
    no_punt = calls["Punt"].isna().to_numpy()
    p_fg = np.where(no_fg, 0.0, np.where(no_punt, 1.0, p_fg))
    return pd.DataFrame({"Go": p_go, "FG": (1 - p_go) * p_fg, "Punt": (1 - p_go) * (1 - p_fg)},
                        index=calls.index)


# Leagues without a 4th-down WP model (college): the same go / field goal /
# punt logits on the spot alone (distance, field, score, clock), no "what
# going gains" and no coach leans. models/fourth_choice.json, per league
# (tools/build_fourth_choice.py, `fit_fourth_choice()`); `coach_probs()` reads it.
CHOICE_GO_FEATURES = ["const", "log_togo", "short", "yl", "yl2", "diff", "late", "late_diff", "last", "last_kick"]
CHOICE_FG_FEATURES = ["const", "yl", "yl2", "log_togo", "diff", "late", "late_diff", "last", "last_kick"]


def kick_options(sits: pd.DataFrame) -> pd.DataFrame:
    """`sits` (`fourth_situations()` rows) with placeholder Go / FG / Punt
    columns for `coach_probs()` without a WP model: FG NaN past
    `FOURTH_FG_MAX`, Punt NaN inside `FOURTH_PUNT_MIN`, as the decision model
    leaves them out."""
    yl = sits["yardline_100"]
    return sits.assign(Go=np.nan, FG=np.where(yl > FOURTH_FG_MAX, np.nan, 0.0),
                       Punt=np.where(yl <= FOURTH_PUNT_MIN, np.nan, 0.0), **{"FG %": np.nan})


def fit_fourth_choice(sits: pd.DataFrame) -> dict:
    """The go and field-goal logits of `CHOICE_*_FEATURES` from 4th downs with
    `choice` (`fourth_situations()` rows), in `coach_probs()`'s format."""
    c = kick_options(sits.dropna(subset=["choice"]))
    X = coach_features(c)
    go = (c["choice"] == "Go").to_numpy(float)
    kick = (c["choice"] != "Go").to_numpy()
    w_go = _logit_fit(X[CHOICE_GO_FEATURES].to_numpy(), go)
    # Where only one kick is open, the choice between them isn't fit.
    both = kick & c["FG"].notna().to_numpy() & c["Punt"].notna().to_numpy()
    w_fg = _logit_fit(X.loc[both, CHOICE_FG_FEATURES].to_numpy(), (c.loc[both, "choice"] == "FG").to_numpy(float))
    return {"go_features": CHOICE_GO_FEATURES, "go": w_go.tolist(), "fg_features": CHOICE_FG_FEATURES,
            "fg": w_fg.tolist(), "coaches": {}}


def coach_lean_label(lean: dict | None, zone: str | None = None) -> str:
    """A coach's lean in words: his odds of going for it against the average
    coach's in the same spots ("at 1.9× the average coach's odds")."""
    if not lean:
        return "no profile"
    b = lean["go"] + (lean.get(f"go_{zone}", 0.0) if zone else 0.0)
    r = float(np.exp(b))
    if 0.95 <= r <= 1.05:
        return "about as often as the average coach"
    return f"at {r:.1f}× the average coach's odds"


COACH_PICK_MIN_DOWNS = 300  # the Compare a coach pickers: enough 4th downs to trust the lean
COACH_PICK_LEAN = 1.2       # ... and a lean at least this far from the average (×, or 1/× below it)


def coach_picks(model: dict) -> list[str]:
    """The coaches the Compare a coach pickers offer: `COACH_PICK_MIN_DOWNS`+
    4th downs and odds of going for it at least `COACH_PICK_LEAN`× the
    average coach's, or 1/that below them; most aggressive first."""
    out = []
    for name, c in model["coaches"].items():
        r = float(np.exp(c["go"]))
        if c["downs"] >= COACH_PICK_MIN_DOWNS and (r >= COACH_PICK_LEAN or r <= 1 / COACH_PICK_LEAN):
            out.append((r, name))
    return [n for _, n in sorted(out, reverse=True)]


def coach_pick_label(model: dict, name: str) -> str:
    """A picker option: "Dan Campbell · goes for it 1.9×"."""
    c = model["coaches"].get(name)
    return name if not c else f"{name} · goes for it {np.exp(c['go']):.1f}×"


def coach_table(model: dict, min_downs: int = COACH_MIN_DOWNS) -> pd.DataFrame:
    """Every coach with `min_downs`+ 4th downs: Seasons, 4th downs, Go %,
    Expected go % (the league model in his spots), Go odds × (his lean),
    by field zone, Model go %, Agree % and WP lost/call, most aggressive first."""
    rows = []
    for name, c in model["coaches"].items():
        if c["downs"] < min_downs:
            continue
        yrs = c["seasons"]
        rows.append({"Coach": name, "Seasons": f"{yrs[0]}–{yrs[-1]}" if len(yrs) > 1 else str(yrs[0]),
                     "4th downs": c["downs"], "Go %": c["go_rate"], "Expected go %": c["league_go"],
                     "Go odds ×": float(np.exp(c["go"])),
                     **{f"{COACH_ZONE_LABELS[z]} ×": float(np.exp(c["go"] + c[f"go_{z}"])) for z in COACH_ZONES},
                     "Model go %": c["model_go"], "Agree %": c["agree"], "WP lost/call": c["wp_lost"]})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("Coach").sort_values("Go odds ×", ascending=False)
