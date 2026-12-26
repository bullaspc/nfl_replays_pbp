"""Referee crews: the flags each NFL crew throws, by penalty type, down and
distance and the importance of the moment, against what a baseline expects.

A crew goes by its referee's name (nflverse's `officials` release: every
game's eight officials; the schedule's `referee` column lags mid-season).
Flags are read from the play text (`parse_flags()`), which also has the ones
nflverse's penalty columns leave out: declined, offsetting and superseded,
and a play's second flag. A flag counts for the team it was called on.

The expected flags are always the crew's own snaps at a baseline's rate per
snap (`expected()`), so a crew that saw more 3rd-and-longs, close finishes or
overtimes is expected to throw more flags there. `BASELINES` are the rates:
the teams it officiated (how often each one is flagged, and its opponents
are, in the games other crews called), the league this season (other crews'
games) or last, or the same crew last season.

Several seasons can count as one (`together()`) for a bigger sample, or be
set side by side (`by_season()`). Together, each season is still held against
its own teams' and league's rates, and only then added up: teams, rules and
the league's flag rate change from year to year.

Importance is the moment's leverage: how much a snap in that situation (clock,
win probability, down) usually moves the win probability, as a multiple of the
average snap (models/leverage.csv, tools/build_leverage_table.py). It's known
before the flag, so a crew isn't credited for how a call turned out; `Swing`
is that: the win probability the call itself moved.

A separate module on purpose, like rosters.py: it isn't in
`leagues._CODE_FILES`, so a change here doesn't make the season store rebuild.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import nflreadpy
import numpy as np
import pandas as pd
import streamlit as st

import leagues
from replay_core import PASS_PHASES, pass_phase, period_label

# The first season shown: the one before it is a baseline.
FIRST_SEASON = 2010

# ---------- Penalty types ----------
# The gamebooks' names for one foul changed over the years.
_SAME_TYPE = {
    "Defensive 12 On-field": "Defensive Too Many Men on Field",
    "Offensive 12 On-field": "Offensive Too Many Men on Field",
    "Lowering the Head to Initiate Contact": "Lowering the Head",
    "Lowering the Head to Make Forcible Contact": "Lowering the Head",
    "Kick Catch Interference": "Interference with Opportunity to Catch",
    "Player Out of Bounds on Punt": "Player Out of Bounds on Kick",
}
# Follows another foul rather than being a flag of its own, unless the text
# names no other: then it's that foul.
EJECTION = "Disqualification"

OTHER = "Other"
FAMILIES: dict[str, tuple[str, ...]] = {
    "Off. holding": ("Offensive Holding",),
    "False start": ("False Start",),
    "Off. pre-snap": ("Delay of Game", "Illegal Formation", "Illegal Shift", "Illegal Motion", "Offensive Offside",
                      "Offensive Too Many Men on Field", "Illegal Substitution"),
    "Def. pre-snap": ("Defensive Offside", "Neutral Zone Infraction", "Encroachment",
                      "Defensive Too Many Men on Field", "Defensive Delay of Game"),
    "DPI": ("Defensive Pass Interference",),
    "Def. holding / contact": ("Defensive Holding", "Illegal Contact"),
    "OPI": ("Offensive Pass Interference",),
    "Roughing passer": ("Roughing the Passer",),
    "Personal fouls": ("Unnecessary Roughness", "Face Mask", "Horse Collar Tackle", "Lowering the Head",
                       "Hip Drop Tackle", EJECTION),
    "Unsportsmanlike": ("Unsportsmanlike Conduct", "Taunting"),
    "Blocks / hands": ("Illegal Use of Hands", "Illegal Block Above the Waist", "Illegal Blindside Block", "Chop Block",
                       "Low Block", "Tripping", "Clipping", "Illegal Crackback", "Illegal Peelback",
                       "Illegal Double-Team Block", "Illegal Wedge"),
    "Kicking game": ("Running Into the Kicker", "Roughing the Kicker", "Offside on Free Kick",
                     "Player Out of Bounds on Kick", "Fair Catch Interference", "Illegal Touch Kick",
                     "Ineligible Downfield Kick", "Leverage", "Leaping", "Interference with Opportunity to Catch",
                     "Invalid Fair Catch Signal", "Kickoff Out of Bounds", "Kickoff Short of Landing Zone",
                     "Delay of Kickoff", "Short Free Kick"),
    OTHER: (),  # intentional grounding, ineligible downfield, illegal forward or touch pass, bats, …
}
_FAMILY = {t: f for f, types in FAMILIES.items() for t in types}

# "PENALTY on KC-74-J.Taylor, Offensive Holding, 10 yards, enforced at …",
# "Penalty on LV, Defensive Too Many Men on Field, declined."
_FLAG = re.compile(r"\bpenalty on ([A-Z]{2,3})(?:-(?:\d+-)?([^,]+?))?\s*, ([^,]+?), "
                   r"(declined|offsetting|superseded|-?\d+ yards?|enforced|placed)", re.I)
ACCEPTED = "accepted"


def parse_flags(desc: str) -> list[tuple[str, str, str, str]]:
    """The flags in one play's text: (team, player, type, how), how one of
    accepted, declined, offsetting, superseded. A play a review reversed
    is told again after "REVERSED": only the last telling counts."""
    if not isinstance(desc, str):
        return []
    text = desc[max(desc.rfind("REVERSED"), 0):]
    out = []
    for team, player, kind, how in _FLAG.findall(text):
        kind = re.sub(r"\s*\(\d+ Yards?\)", "", kind.strip())
        kind = _SAME_TYPE.get(kind, kind)
        how = how.lower()
        out.append((team.upper(), player, kind,
                    how if how in ("declined", "offsetting", "superseded") else ACCEPTED))
    return [f for f in out if f[2] != EJECTION] or out[:1]


# ---------- Down and distance ----------
KICKS = "Kicks & tries"
SITUATIONS = ["1st down", "2nd · 1–3", "2nd · 4–6", "2nd · 7+", "3rd/4th · 1–3", "3rd/4th · 4–6", "3rd/4th · 7+",
              KICKS]
_KICK_PLAYS = ("kickoff", "punt", "field_goal", "extra_point")


def situations(snaps: pd.DataFrame) -> pd.Series:
    """Each snap's `SITUATIONS` row. Kicks are the plays, the ones a flag
    wiped out (by their text) and tries, two-point ones too (no down)."""
    text = snaps["desc"].fillna("")
    kick = (snaps["play_type"].isin(_KICK_PLAYS) | snaps["down"].isna()
            | text.str.contains(r"\((?:Punt|Field Goal|Kick) formation\)| punts | field goal is |extra point is ",
                                case=False, regex=True))
    togo = snaps["ydstogo"].clip(lower=1)
    dist = np.select([togo <= 3, togo <= 6], ["1–3", "4–6"], "7+")
    down = np.where(snaps["down"] == 2, "2nd · ", "3rd/4th · ")
    out = pd.Series(np.char.add(down.astype(str), dist.astype(str)), index=snaps.index, dtype=object)
    return out.mask(snaps["down"] == 1, "1st down").mask(kick, KICKS)


# ---------- Importance ----------
LEVERAGE_TABLE = Path(__file__).parent / "models" / "leverage.csv"
LEVERAGE_KEYS = ["phase", "wp_bin", "down"]
# Edges of the offense's win probability, and the leverage where each level starts.
WP_EDGES = [0.05, 0.15, 0.3, 0.45, 0.55, 0.7, 0.85, 0.95]
IMPORTANCE = {"Low": 0.0, "Medium": 0.5, "High": 1.5, "Critical": 3.0}
IMPORTANT = ("High", "Critical")
LEVERAGE_SHRINK = 50


def leverage_cells(snaps: pd.DataFrame) -> pd.DataFrame:
    """Each snap's leverage cell (`LEVERAGE_KEYS`): the clock's phase
    (replay_core.PASS_PHASES), the offense's win probability bin (-1
    unknown) and the down (0: a kickoff or try)."""
    half = snaps["half_seconds_remaining"]
    return pd.DataFrame({
        "phase": [pass_phase(q, h) for q, h in zip(snaps["qtr"], half)],
        "wp_bin": np.where(snaps["wp"].isna(), -1, np.digitize(snaps["wp"].fillna(0.5), WP_EDGES)),
        "down": snaps["down"].fillna(0).astype(int),
    }, index=snaps.index)


def fit_leverage(snaps: pd.DataFrame) -> pd.DataFrame:
    """The leverage table: the mean |WPA| of the snaps in each cell, shrunk
    toward the same clock and win probability on any down by
    `LEVERAGE_SHRINK` snaps, over every snap's mean."""
    d = leverage_cells(snaps).assign(w=snaps["wpa"].abs()).dropna(subset=["w"])
    mean = d["w"].mean()
    grid = pd.MultiIndex.from_product([range(len(PASS_PHASES)), range(-1, len(WP_EDGES) + 1), range(5)],
                                      names=LEVERAGE_KEYS).to_frame(index=False)

    def level(keys: list[str], prior) -> pd.Series:
        g = grid.merge(d.groupby(keys)["w"].agg(["sum", "size"]).reset_index(), on=keys, how="left").fillna(0)
        return (g["sum"] + LEVERAGE_SHRINK * prior) / (g["size"] + LEVERAGE_SHRINK)

    m = level(LEVERAGE_KEYS, level(["phase", "wp_bin"], level(["phase"], mean)))
    n = grid.merge(d.groupby(LEVERAGE_KEYS).size().rename("n").reset_index(), on=LEVERAGE_KEYS, how="left")["n"]
    return grid.assign(leverage=(m / mean).round(3), snaps=n.fillna(0).astype(int))


def leverage(snaps: pd.DataFrame, table: pd.DataFrame) -> pd.Series:
    """How much each snap's situation usually moves the win probability, as a
    multiple of the average snap (1.0 where the table has no such cell)."""
    lev = leverage_cells(snaps).merge(table, on=LEVERAGE_KEYS, how="left")["leverage"]
    return pd.Series(lev.fillna(1.0).to_numpy(), index=snaps.index)


def importance(lev: pd.Series) -> pd.Series:
    """The `IMPORTANCE` level of each leverage."""
    names, starts = list(IMPORTANCE), list(IMPORTANCE.values())
    return pd.Series(np.array(names, dtype=object)[np.digitize(lev, starts[1:])], index=lev.index)


@st.cache_resource
def leverage_table() -> pd.DataFrame | None:
    """models/leverage.csv, or None if it isn't there."""
    try:
        return pd.read_csv(LEVERAGE_TABLE)
    except OSError:
        return None


# ---------- One season's flags and snaps ----------
# What the flags need of nflverse's play-by-play. The first two lines are
# the columns leagues.nflverse_pbp() works on.
SOURCE_COLS = ["passer_player_name", "rusher_player_name", "receiver_player_name",
               "game_id", "play_type", "desc",
               "season", "week", "season_type", "play_id", "home_team", "away_team", "posteam", "qtr", "time",
               "half_seconds_remaining", "down", "ydstogo", "wp", "wpa"]


@dataclass
class SeasonFlags:
    """A season reduced to what the crews' tables count."""
    flags: pd.DataFrame  # one row per flag (FLAG_COLS)
    snaps: pd.DataFrame  # game_id, Situation, Importance → n snaps
    games: pd.DataFrame  # by game_id: season, week, postseason, home, away, crew


_NOT_A_SNAP = r"Timeout|END |GAME|Two-Minute|\*\* |The game has been"
FLAG_COLS = ["game_id", "play_id", "team", "player", "Type", "Family", "How", "Situation", "Importance", "leverage",
             "swing", "stood", "qtr", "time", "down", "ydstogo", "posteam", "desc"]


def snap_rows(pbp: pd.DataFrame) -> pd.DataFrame:
    """The plays of `pbp` a flag can fall on: every snap and kick, not the
    timeouts and quarter ends. A row with a flag in its text always is."""
    text = pbp["desc"].fillna("")
    flagged = text.str.contains("penalty on ", case=False, regex=False)
    return pbp[flagged | (pbp["play_type"].notna() & ~text.str.match(_NOT_A_SNAP))].reset_index(drop=True)


def season_flags(pbp: pd.DataFrame, crews: pd.Series, table: pd.DataFrame) -> SeasonFlags:
    """`pbp` (SOURCE_COLS) as a `SeasonFlags`; `crews`: game id → referee.
    A flag's `swing` is how far its play moved the win probability, where
    that's the call's alone: accepted, and the down replayed. Where the play
    `stood`, its own gain is in the number too, so it's left blank."""
    p = snap_rows(pbp)
    p["Situation"] = situations(p)
    p["leverage"] = leverage(p, table)
    p["Importance"] = importance(p["leverage"])

    hit = p[p["desc"].fillna("").str.contains("penalty on ", case=False, regex=False)]
    rows = [(i, *flag) for i, d in zip(hit.index, hit["desc"]) for flag in parse_flags(d)]
    f = pd.DataFrame(rows, columns=["_i", "team", "player", "Type", "How"])
    f = f.join(p.drop(columns=["season", "week", "season_type"]), on="_i")
    f["Family"] = f["Type"].map(_FAMILY).fillna(OTHER)
    f["stood"] = f["play_type"].ne("no_play")
    # One swing per play, on its first accepted flag.
    alone = f["How"].eq(ACCEPTED) & ~f["stood"]
    first = alone & ~f["_i"].where(alone).duplicated()
    f["swing"] = f["wpa"].abs().where(first)

    games = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), season_type=("season_type", "first"),
                                     home=("home_team", "first"), away=("away_team", "first"))
    games["postseason"] = games.pop("season_type").eq("POST")
    games["crew"] = crews.reindex(games.index)
    snaps = p.groupby(["game_id", "Situation", "Importance"]).size().rename("n").reset_index()
    return SeasonFlags(f[FLAG_COLS].reset_index(drop=True), snaps, games)


def select(s: SeasonFlags, weeks: tuple[int, int] | None = None, accepted_only: bool = False,
           families: tuple[str, ...] = ()) -> SeasonFlags:
    """The regular season's `weeks` (None: all) of games with a known crew,
    and the flags to count. No postseason: its crews are put together from
    several, and its games have about a quarter fewer flags."""
    g = s.games[s.games["crew"].notna() & ~s.games["postseason"]]
    if weeks is not None:
        g = g[g["week"].between(*weeks)]
    f = s.flags[s.flags["game_id"].isin(g.index)]
    if accepted_only:
        f = f[f["How"] == ACCEPTED]
    if families:
        f = f[f["Family"].isin(families)]
    return SeasonFlags(f, s.snaps[s.snaps["game_id"].isin(g.index)], g)


def together(seasons: list[SeasonFlags]) -> SeasonFlags:
    """Several seasons (`select()`) as one; `_expected()` still holds each
    against its own rates."""
    if len(seasons) == 1:
        return seasons[0]
    return SeasonFlags(pd.concat([s.flags for s in seasons], ignore_index=True),
                       pd.concat([s.snaps for s in seasons], ignore_index=True),
                       pd.concat([s.games for s in seasons]))


# ---------- Expected flags ----------
TOTAL = "All flags"
DIMENSIONS = {"Penalty type": "Family", "Down and distance": "Situation", "Importance": "Importance"}
CELLS = {"Family": list(FAMILIES), "Situation": SITUATIONS, "Importance": list(IMPORTANCE)}
TEAMS, LEAGUE, LEAGUE_LAST, CREW_LAST = ("Teams officiated", "League this season", "League last season",
                                         "Same crew last season")
BASELINES = [TEAMS, LEAGUE, LEAGUE_LAST, CREW_LAST]
FROM_LAST = (LEAGUE_LAST, CREW_LAST)  # the ones that need the season before
# How many expected flags at the league's rate a team's own count is blended
# with, by dimension (None: every flag): teams differ far less than their raw
# counts look like. And how much more a game's flags vary than independent
# ones would (variance ÷ mean). Both measured on 2015-2025 by
# tools/validate_referees.py.
TEAM_PRIOR_FLAGS = {None: 250.0, "Family": 35.0, "Type": 35.0, "Situation": 105.0, "Importance": 50.0}
DISPERSION = {None: 1.25}
CELL_DISPERSION = 1.1
MIN_GAMES = 3       # crews with fewer aren't compared (a stand-in referee)
MIN_EXPECTED = 5.0  # fewer flags than this expected: too few to judge
CLEAR_Z, LEAN_Z = 2.0, 1.0


@dataclass
class _Counts:
    """Flags per game, side called on (0 home, 1 away) and cell, and snaps
    per game and cell."""
    games: pd.DataFrame
    flags: np.ndarray   # games × 2 × cells
    snaps: np.ndarray   # games × cells


def _counts(s: SeasonFlags, col: str | None, cells: list[str]) -> _Counts:
    gi = pd.Index(s.games.index)
    n = np.zeros((len(gi), 2, len(cells)))
    f = s.flags
    if len(f):
        g = gi.get_indexer(f["game_id"])
        side = (f["team"].to_numpy() != s.games["home"].to_numpy()[g]).astype(int)
        c = np.zeros(len(f), int) if col is None else pd.Index(cells).get_indexer(f[col])
        ok = c >= 0
        np.add.at(n, (g[ok], side[ok], c[ok]), 1)
    e = np.zeros((len(gi), len(cells)))
    g = gi.get_indexer(s.snaps["game_id"])
    if col in ("Situation", "Importance"):  # the snaps in that situation
        np.add.at(e, (g, pd.Index(cells).get_indexer(s.snaps[col])), s.snaps["n"].to_numpy())
    else:                                   # a type can be called on any snap
        np.add.at(e, g, s.snaps["n"].to_numpy()[:, None])
    return _Counts(s.games, n, e)


def _rate(flags: np.ndarray, snaps: np.ndarray) -> np.ndarray:
    return np.divide(flags, snaps, out=np.zeros_like(flags, dtype=float), where=snaps > 0)


def _team_expected(now: _Counts, mine: np.ndarray, prior: float) -> tuple[np.ndarray, np.ndarray]:
    """(expected flags per game, side and cell in the games `mine`, a bool
    per game, and the flags the rates come from): the other games' league
    rate, times how much more or less each team there is flagged, and its
    opponent draws flags, than the league, both blended with `prior` flags
    at the league's rate."""
    rest = ~mine
    rate = _rate(now.flags[rest].sum((0, 1)), 2 * now.snaps[rest].sum(0))  # per team and snap
    home, away = now.games["home"].to_numpy(), now.games["away"].to_numpy()
    teams = pd.Index(sorted(set(home) | set(away)))
    h, a = teams.get_indexer(home), teams.get_indexer(away)
    called, drawn, exp = (np.zeros((len(teams), now.snaps.shape[1])) for _ in range(3))
    np.add.at(called, h[rest], now.flags[rest, 0])
    np.add.at(called, a[rest], now.flags[rest, 1])
    np.add.at(drawn, a[rest], now.flags[rest, 0])
    np.add.at(drawn, h[rest], now.flags[rest, 1])
    np.add.at(exp, h[rest], now.snaps[rest] * rate)
    np.add.at(exp, a[rest], now.snaps[rest] * rate)
    fc, fd = (called + prior) / (exp + prior), (drawn + prior) / (exp + prior)
    per = now.snaps[mine] * rate
    return np.stack([per * fc[h[mine]] * fd[a[mine]], per * fc[a[mine]] * fd[h[mine]]], axis=1), \
        now.flags[rest].sum((0, 1))


def _expected(cur: _Counts, prev: _Counts | None, baseline: str, crew: str, col: str | None):
    """(expected flags per game, side and cell in `crew`'s games, the
    variance per cell that the baseline's own rate brings to their sum) for
    any of `BASELINES`; None where it can't say: no last season, or no such
    crew in it. With several seasons in `cur` (`together()`), the ones that
    use this season's other games take each season's own."""
    def rate_var(exp: np.ndarray, base: np.ndarray) -> np.ndarray:
        # A rate from `base` flags is off by 1 / base of its square.
        return np.divide(exp.sum((0, 1)) ** 2, base, out=np.zeros(len(base)), where=base > 0)

    mine = cur.games["crew"].to_numpy() == crew
    if baseline in FROM_LAST:
        if prev is None:
            return None
        rows = (prev.games["crew"].to_numpy() == crew if baseline == CREW_LAST
                else np.ones(len(prev.games), bool))
        if rows.sum() < (MIN_GAMES if baseline == CREW_LAST else 1):
            return None
        base = prev.flags[rows].sum((0, 1))
        per = cur.snaps[mine] * _rate(base, prev.snaps[rows].sum(0)) / 2
        exp = np.stack([per, per], axis=1)
        return exp, rate_var(exp, base)

    season = cur.games["season"].to_numpy()
    exp, var = np.zeros((mine.sum(), *cur.flags.shape[1:])), np.zeros(cur.flags.shape[2])
    for y in np.unique(season[mine]):
        s = season == y
        one, m = _Counts(cur.games[s], cur.flags[s], cur.snaps[s]), mine[s]
        if m.all():
            return None
        if baseline == TEAMS:
            e, base = _team_expected(one, m, TEAM_PRIOR_FLAGS[col])
        else:
            base = one.flags[~m].sum((0, 1))
            per = one.snaps[m] * _rate(base, one.snaps[~m].sum(0)) / 2
            e = np.stack([per, per], axis=1)
        exp[season[mine] == y] = e
        var += rate_var(e, base)
    return exp, var


COMPARE_COLS = ["Crew", "Cell", "Games", "Flags", "Snaps", "Expected", "SE", "z", "Diff %"]


def compare(now: SeasonFlags, last: SeasonFlags | None, baseline: str, col: str | None = None,
            cells: list[str] | None = None) -> pd.DataFrame:
    """Every crew's flags against `baseline`, one row per crew and cell of
    `col` (a `SeasonFlags.flags` column; None: every flag, `TOTAL`): Games,
    Flags, Snaps, Expected, SE (the difference chance alone gives, in flags:
    the crew's own count and the baseline's), z (the difference ÷ SE) and
    Diff %. NaN where the baseline can't say."""
    cells = [TOTAL] if col is None else (cells or CELLS[col])
    cur, prev = _counts(now, col, cells), _counts(last, col, cells) if last is not None else None
    crews = cur.games["crew"].to_numpy()
    phi = DISPERSION.get(col, CELL_DISPERSION)
    out = []
    for crew in sorted(set(crews)):
        mine = crews == crew
        obs = cur.flags[mine].sum((0, 1))
        got = _expected(cur, prev, baseline, crew, col)
        if got is None:
            exp = se = np.full(len(cells), np.nan)
        else:
            # The crew's count at the expected rate, plus the rate's own error.
            exp = got[0].sum((0, 1))
            se = np.sqrt(phi * (exp + got[1]))
        ok = se > 0
        out.append(pd.DataFrame({
            "Crew": crew, "Cell": cells, "Games": int(mine.sum()), "Flags": obs, "Snaps": cur.snaps[mine].sum(0),
            "Expected": exp, "SE": se,
            "z": np.divide(obs - exp, se, out=np.full(len(cells), np.nan), where=ok),
            "Diff %": np.divide(obs - exp, exp, out=np.full(len(cells), np.nan), where=ok)}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COMPARE_COLS)


TOGETHER = "Together"


def by_season(parts: dict[int, tuple[SeasonFlags, SeasonFlags | None]], pooled: SeasonFlags | None, baseline: str,
              col: str | None = None, cells: list[str] | None = None) -> pd.DataFrame:
    """`compare()` a season at a time (`parts`: season → its flags and the
    season's before), with a Season column, newest first, then `pooled`
    (None: left out) as `TOGETHER`. A crew's season of fewer than
    `MIN_GAMES` games is left out."""
    out = [compare(now, last, baseline, col, cells).assign(Season=str(y))
           for y, (now, last) in sorted(parts.items(), reverse=True)]
    if pooled is not None:
        out.append(compare(pooled, None, baseline, col, cells).assign(Season=TOGETHER))
    d = pd.concat(out, ignore_index=True)
    return d[d["Games"] >= MIN_GAMES].reset_index(drop=True)


def verdict(z: float, expected: float) -> str:
    """The difference in words."""
    if pd.isna(z):
        return "—"
    if expected < MIN_EXPECTED:
        return "Too few to say"
    if abs(z) < LEAN_Z:
        return "As expected"
    word = "more" if z > 0 else "fewer"
    return f"Clearly {word}" if abs(z) >= CLEAR_Z else f"A bit {word}"


# ---------- The page's tables ----------
def judged_z(d: pd.DataFrame) -> pd.Series:
    """`compare()`'s z where there are enough flags to judge, else NaN: what
    the tables color by."""
    return d["z"].where(d["Expected"] >= MIN_EXPECTED)


def chance_note(d: pd.DataFrame) -> tuple[int, int, float]:
    """(cells past `CLEAR_Z`, cells judged, how many chance alone would put
    there) of a `compare()` table."""
    z = judged_z(d).dropna()
    return int((z.abs() >= CLEAR_Z).sum()), len(z), 0.0455 * len(z)


def crew_table(now: SeasonFlags, last: SeasonFlags | None, baseline: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per crew: its flags per game, the expected, the difference,
    the same for the important moments (`IMPORTANT`), how important its
    flags' moments were on average and the win probability its calls moved
    per game; the z behind each colored column), most flags over expected first."""
    d = compare(now, last, baseline).set_index("Crew")
    imp = compare(now, last, baseline, "Importance")
    imp = imp[imp["Cell"].isin(IMPORTANT)].groupby("Crew").agg(
        Flags=("Flags", "sum"), Expected=("Expected", lambda x: x.sum(min_count=1)),
        var=("SE", lambda x: (x ** 2).sum(min_count=1)))
    f = now.flags.assign(crew=now.flags["game_id"].map(now.games["crew"]))
    by = f.groupby("crew")
    t = pd.DataFrame({
        "G": d["Games"], "Flags/G": d["Flags"] / d["Games"], "Exp/G": d["Expected"] / d["Games"],
        "Diff %": d["Diff %"], "Verdict": [verdict(z, e) for z, e in zip(d["z"], d["Expected"])],
        "Imp. flags/G": imp["Flags"] / d["Games"], "Imp. exp/G": imp["Expected"] / d["Games"],
        "Imp. diff %": imp["Flags"] / imp["Expected"] - 1,
        "Avg importance": by["leverage"].mean().reindex(d.index),
        "WP swing/G": 100 * by["swing"].sum().reindex(d.index).fillna(0) / d["Games"],
    })
    iz = ((imp["Flags"] - imp["Expected"]) / np.sqrt(imp["var"])).where(imp["Expected"] >= MIN_EXPECTED)
    z = pd.DataFrame({"Diff %": judged_z(d), "Imp. diff %": iz})
    order = t.sort_values("Diff %", ascending=False, na_position="last").index
    return t.loc[order], z.loc[order]


MATRIX_VIEWS = {"Difference %": "Diff %", "Flags per game": "per game", "Expected per game": "expected"}


def crew_matrix(d: pd.DataFrame, view: str, rows: str = "Crew",
                columns: str = "Cell") -> tuple[pd.DataFrame, pd.DataFrame]:
    """`compare()` as crews × cells, (the `MATRIX_VIEWS` numbers, the z that
    color them), the crews most over their expected flags first. `rows` and
    `columns` swap in Season for `by_season()`: one cell's crews × seasons, or
    one crew's cells × seasons, which keep their order."""
    cells = list(dict.fromkeys(d[columns]))
    v = {"Diff %": d["Diff %"], "per game": d["Flags"] / d["Games"], "expected": d["Expected"] / d["Games"]}[
        MATRIX_VIEWS[view]]
    wide = d.assign(v=v, zz=judged_z(d))
    if rows == "Crew":
        tot = d.dropna(subset=["Expected"]).groupby("Crew")[["Flags", "Expected"]].sum()
        order = (tot["Flags"] / tot["Expected"].where(tot["Expected"] > 0)).reindex(
            d["Crew"].unique()).sort_values(ascending=False).index
    else:
        order = list(dict.fromkeys(d[rows]))
    v, z = (wide.pivot(index=rows, columns=columns, values=c).loc[order, cells].rename_axis(columns=None)
            for c in ("v", "zz"))
    return v, z


RARE = "Rarer fouls"


def fold_rare(parts: list[tuple[SeasonFlags, SeasonFlags | None]]) -> tuple[list, list[str]]:
    """`parts` ((flags, the season's before) pairs) with the fouls a crew
    sees less than half of `MIN_EXPECTED` of in one, on average, as one
    `RARE` type; and the types left, the most called first."""
    n = pd.concat([now.flags["Type"] for now, _ in parts]).value_counts()
    crews = sum(now.games["crew"].nunique() for now, _ in parts)
    keep = list(n.index[n >= MIN_EXPECTED / 2 * max(crews, 1)])

    def fold(s: SeasonFlags | None) -> SeasonFlags | None:
        return s and replace(s, flags=s.flags.assign(Type=s.flags["Type"].where(s.flags["Type"].isin(keep), RARE)))
    return [(fold(now), fold(last)) for now, last in parts], keep + ([RARE] if len(n) > len(keep) else [])


def crew_detail(d: pd.DataFrame, crews: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One or two crews' `compare()` rows side by side, cells as rows: Flags,
    per game, expected per game, Diff % and the verdict, per crew; and the
    z that color Diff %. Two-level columns with two crews."""
    parts, zs = {}, {}
    for crew in crews:
        c = d[d["Crew"] == crew].set_index("Cell")
        parts[crew] = pd.DataFrame({
            "Flags": c["Flags"].astype(int), "Per game": c["Flags"] / c["Games"], "Expected": c["Expected"] / c["Games"],
            "Diff %": c["Diff %"], "Verdict": [verdict(z, e) for z, e in zip(c["z"], c["Expected"])]})
        zs[crew] = pd.DataFrame({"Diff %": judged_z(c)})
    if len(crews) == 1:
        return parts[crews[0]], zs[crews[0]]
    short = {c: c.split()[-1] for c in crews}
    short = {c: s if list(short.values()).count(s) == 1 else c for c, s in short.items()}  # two Hochulis
    flat = lambda t: pd.concat([p.add_suffix(f" · {short[c]}") for c, p in t.items()], axis=1)  # noqa: E731
    return flat(parts), flat(zs)


def _one_season(now: SeasonFlags) -> bool:
    return now.games["season"].nunique() <= 1


def crew_games(now: SeasonFlags, last: SeasonFlags | None, baseline: str, crew: str) -> pd.DataFrame:
    """The games a crew worked, in order: flags against the expected, on each
    team, in important moments, and the win probability its calls moved.
    Several seasons: newest first, with a Season column."""
    cur = _counts(now, None, [TOTAL])
    prev = _counts(last, None, [TOTAL]) if last is not None else None
    mine = cur.games["crew"].to_numpy() == crew
    g, n = cur.games[mine], cur.flags[mine][:, :, 0]
    got = _expected(cur, prev, baseline, crew, None)
    f = now.flags[now.flags["game_id"].isin(g.index)]
    out = pd.DataFrame({
        "Season": g["season"].astype(int), "Wk": g["week"].astype(int), "Game": g["away"] + " @ " + g["home"],
        "Flags": n.sum(1).astype(int), "Expected": np.nan if got is None else got[0][:, :, 0].sum(1),
        "On away": n[:, 1].astype(int), "On home": n[:, 0].astype(int),
        "Important": f["Importance"].isin(IMPORTANT).groupby(f["game_id"]).sum().reindex(g.index).fillna(0).astype(int),
        "WP swing": 100 * f.groupby("game_id")["swing"].sum().reindex(g.index).fillna(0),
    }).sort_values(["Season", "Wk", "Game"], ascending=[False, True, True]).reset_index(drop=True)
    return out.drop(columns="Season") if _one_season(now) else out


CALL_SORTS = {"Win probability swing": "swing", "Importance of the moment": "leverage"}


def biggest_calls(now: SeasonFlags, crew: str | None, sort: str, n: int = 15) -> pd.DataFrame:
    """A crew's (None: every crew's) flags with the largest swing, or at the
    most important moments."""
    f = now.flags.join(now.games[["season", "week", "home", "away", "crew"]], on="game_id")
    if crew is not None:
        f = f[f["crew"] == crew]
    f = f.dropna(subset=[CALL_SORTS[sort]]).nlargest(n, CALL_SORTS[sort])
    down = [f"{int(d)} & {int(t)}" if pd.notna(d) else "—" for d, t in zip(f["down"], f["ydstogo"])]
    out = pd.DataFrame({
        "Season": f["season"].astype(int), "Wk": f["week"].astype(int), "Game": f["away"] + " @ " + f["home"], "Crew": f["crew"],
        "Clock": [f"{period_label(int(q))} {t}" if isinstance(t, str) else period_label(int(q))
                  for q, t in zip(f["qtr"], f["time"])],
        "Down": down, "Flag on": f["team"], "Penalty": f["Type"], "Result": f["How"].str.capitalize(),
        "Importance": f["leverage"], "WP swing": 100 * f["swing"], "Description": f["desc"],
    }).reset_index(drop=True)
    return out.drop(columns="Season") if _one_season(now) else out


# ---------- Crews ----------
# The officials file spells a few referees more than one way.
_REFEREE_NAMES = {"Ronald Torbert": "Ron Torbert", "Bradley Rogers": "Brad Rogers", "Carl Chetters": "Carl Cheffers",
                  "Walt Coleman IV": "Walt Coleman", "John Perry": "John Parry"}


def crews_by_game(officials: pd.DataFrame, sched: pd.DataFrame) -> pd.Series:
    """Game id → referee, from nflverse's officials, else the schedule's
    `referee` for a game they don't have."""
    out = pd.Series(dtype=object)
    if not sched.empty and "referee" in sched.columns:
        out = sched.dropna(subset=["referee"]).set_index("game_id")["referee"]
    if not officials.empty:
        o = officials[officials["position"] == "Referee"].drop_duplicates("game_id")
        out = o.set_index("game_id")["official_name"].combine_first(out)
    return out.replace(_REFEREE_NAMES)


POSITIONS = ["Umpire", "Down Judge", "Line Judge", "Field Judge", "Side Judge", "Back Judge", "Replay Official"]


def crew_members(officials: pd.DataFrame, game_ids) -> list[tuple[str, str]]:
    """(position, name) of the official who worked each position most often in
    `game_ids`."""
    if officials.empty:
        return []
    o = officials[officials["game_id"].isin(game_ids)]
    o = o.assign(position=o["position"].replace({"Head Linesman": "Down Judge"}))
    top = o.groupby("position")["official_name"].agg(lambda x: x.value_counts().index[0])
    return [(p, top[p]) for p in POSITIONS if p in top.index]


# ---------- Loading ----------
@st.cache_data(max_entries=1, show_spinner=False)
def _read_officials(stamp: str) -> pd.DataFrame:
    return leagues._nflverse_read(lambda: nflreadpy.load_officials().to_pandas())


def load_officials() -> pd.DataFrame:
    """nflverse's officials, one row per game and official; empty while they
    can't be read (tried again a couple of minutes later)."""
    return leagues._side_load(_read_officials, leagues.nflverse_stamp("officials"), empty=pd.DataFrame)


# Every season the page can show, and the one before the first: about 1 MB each.
@st.cache_data(max_entries=20, show_spinner=False)
def _season(season: int, stamp: str, officials_stamp: str, _officials: pd.DataFrame,
            _table: pd.DataFrame) -> SeasonFlags:
    pbp = leagues.nflverse_pbp_retry(season, SOURCE_COLS)
    return season_flags(pbp, crews_by_game(_officials, leagues.load_schedule(season)), _table)


def load_season(season: int, stamp: str) -> SeasonFlags:
    """The season's flags, snaps and crews, kept until nflverse rebuilds
    either file (a finished season's for good: several can be on the page).
    Raises leagues.GameLoadError. Without the officials file, the schedule's
    referees stand in, and that isn't kept once it's back."""
    officials = load_officials()
    final = leagues.NFL.season_final(season)
    stamp = "final" if final else stamp
    have = "none" if officials.empty else "final" if final else leagues.nflverse_stamp("officials")
    try:
        return _season(season, stamp, have, officials, leverage_table())
    except leagues.SeasonNotPublished as e:
        raise leagues.GameLoadError(leagues._unpublished_message(season)) from e
    except leagues.DownloadFailed as e:
        raise leagues.GameLoadError(leagues._download_message(season, leagues._reason(e.__cause__ or e)),
                                    transient=True) from e
