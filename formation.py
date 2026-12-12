"""The Matchup page's **Formation** section: one team's offense against the
other's defense on a field, each spot filled from the team's latest ESPN depth
chart (nflverse's `depth_charts` release, its daily charts since 2025). A
starter who is Out or Doubtful on the game week's injury report, or off the
roster (`replay_core.AVAILABLE_ROSTER`), gives his spot to the next healthy
player at it; a Questionable one keeps it, ringed.

The offense lines up in shotgun in a personnel package (`PACKAGES`: 11, 12,
13, 21, 22, 10), the extra TEs, backs and receivers the chart's next ones;
the defense in its chart's 4-3 or 3-4 front with 4, 5 or 6 DBs (`FRONTS`:
Base, Nickel, Dime; a dime back is the first healthy backup CB or NB). The
pickers put each team's most used first, by last season's participation data
(`load_personnel()`). Outside
`leagues._CODE_FILES` like rosters.py, so changing it doesn't rebuild the
season store.
"""

from html import escape

import nflreadpy
import pandas as pd
import streamlit as st

from leagues import _nflverse_read, _side_load, nflverse_stamp
from replay_core import AVAILABLE_ROSTER, LIKELY_OUT, ROSTER_WHY, team_snaps

CHART_COLS = ["team", "gsis_id", "player_name", "pos_grp", "pos_abb", "pos_slot", "pos_rank"]

# Where each spot lines up, in the drawing's pixels (`_W` × `_H`, the line of
# scrimmage at `_LOS_Y`): a schematic, wider than scale so names fit, seen from
# behind the offense, always in shotgun. A spot is (label, pool, k, x, y,
# low): its player is the k-th of the pool's depth list (`_pools()`): a TE2 is
# the TE list's second, a fourth receiver the fourth WR overall. `low` drops
# its labels a row, for neighbours on the line. A defense's "left" is its own,
# the offense's right.
_OL = [("LT", "LT", 0, 300, 355, False), ("LG", "LG", 0, 400, 355, True),
       ("C", "C", 0, 500, 355, False), ("RG", "RG", 0, 600, 355, True),
       ("RT", "RT", 0, 700, 355, False), ("QB", "QB", 0, 500, 545, False)]
_TE, _TE2 = ("TE", "TE", 0, 795, 360, False), ("TE", "TE", 1, 205, 360, True)
_X, _Z, _SLOT = ("WR", "WR1", 0, 55, 355, False), ("WR", "WR2", 0, 945, 355, False), ("WR", "WR8", 0, 180, 385, False)
_RB, _RB_R, _FB = ("RB", "RB", 0, 395, 545, False), ("RB", "RB", 0, 605, 545, False), ("FB", "FB", 0, 395, 545, False)
# Personnel by its usual name: running backs (FB included), then tight ends;
# the rest are receivers.
PACKAGES = {
    "11": _OL + [_RB, _TE, _X, _SLOT, _Z],
    "12": _OL + [_RB, _TE, _TE2, _X, _Z],
    "13": _OL + [_RB, _TE, _TE2, ("TE", "TE", 2, 875, 410, False), _X],
    "21": _OL + [_FB, _RB_R, _TE, _X, _Z],
    "22": _OL + [_FB, _RB_R, _TE, _TE2, _X],
    "10": _OL + [_RB, _X, _SLOT, _Z, ("WR", "WR", 3, 820, 385, False)],
}
PACKAGE_NOTES = {"11": "1 RB, 1 TE, 3 WR", "12": "1 RB, 2 TE, 2 WR", "13": "1 RB, 3 TE, 1 WR",
                 "21": "2 RB, 1 TE, 2 WR", "22": "2 RB, 2 TE, 1 WR", "10": "1 RB, 0 TE, 4 WR"}
FRONTS = ["Base", "Nickel", "Dime"]  # 4, 5 and 6 defensive backs
_DB = [("LCB", "LCB", 0, 945, 240, False), ("RCB", "RCB", 0, 55, 240, False),
       ("SS", "SS", 0, 680, 90, False), ("FS", "FS", 0, 320, 80, False)]
_NB, _DIME = ("NB", "NB", 0, 180, 205, False), ("DB", "DIME", 0, 820, 215, False)
_FOUR3 = [("LDE", "LDE", 0, 735, 300, False), ("LDT", "LDT", 0, 565, 300, False),
          ("RDT", "RDT", 0, 435, 300, False), ("RDE", "RDE", 0, 265, 300, False)]
_THREE4 = [("LDE", "LDE", 0, 625, 300, False), ("RDE", "RDE", 0, 375, 300, False),
           ("SLB", "SLB", 0, 780, 300, False), ("WLB", "WLB", 0, 220, 300, False)]
_NT = ("NT", "NT", 0, 500, 300, False)
DEFENSES = {
    "Base 4-3 D": {
        "Base": _FOUR3 + [("SLB", "SLB", 0, 700, 190, False), ("MLB", "MLB", 0, 500, 180, False),
                          ("WLB", "WLB", 0, 330, 190, False)] + _DB,
        "Nickel": _FOUR3 + [("MLB", "MLB", 0, 585, 185, False), ("WLB", "WLB", 0, 415, 185, False), _NB] + _DB,
        "Dime": _FOUR3 + [("MLB", "MLB", 0, 500, 180, False), _NB, _DIME] + _DB,
    },
    "Base 3-4 D": {
        "Base": _THREE4 + [_NT, ("LILB", "LILB", 0, 585, 185, False), ("RILB", "RILB", 0, 415, 185, False)] + _DB,
        "Nickel": _THREE4 + [("LILB", "LILB", 0, 585, 185, False), ("RILB", "RILB", 0, 415, 185, False), _NB] + _DB,
        "Dime": _THREE4 + [("LILB", "LILB", 0, 500, 180, False), _NB, _DIME] + _DB,
    },
}
FRONT_NOTES = {"Base": "4 DBs", "Nickel": "5 DBs: the nickel back for a linebacker (a 3-4's nose tackle)",
               "Dime": "6 DBs: the nickel back and a dime back, the first healthy backup CB or NB, "
                       "for two front players"}


@st.cache_data(max_entries=8)
def _read_depth_chart(season: int, stamp: str, before: str | None = None) -> pd.DataFrame:
    def read():
        dc = nflreadpy.load_depth_charts([season])
        if not set(CHART_COLS + ["dt"]) <= set(dc.columns):
            return pd.DataFrame(columns=CHART_COLS)  # the weekly charts before 2025
        if before:  # ISO strings: "2025-09-07T…" sorts after "2025-09-07"
            dc = dc.filter(dc["dt"] < before)
        return dc.select(CHART_COLS + ["dt"]).to_pandas()
    dc = _nflverse_read(read)
    if dc.empty:
        return pd.DataFrame(columns=CHART_COLS)
    latest = dc[dc["dt"] == dc.groupby("team")["dt"].transform("max")]
    return latest[CHART_COLS].reset_index(drop=True)


@st.cache_data(ttl=86400)
def _read_players() -> pd.DataFrame:
    return _nflverse_read(lambda: nflreadpy.load_players().select(
        ["gsis_id", "jersey_number", "rookie_season"]).to_pandas()).dropna(subset=["gsis_id"])


def _players() -> pd.DataFrame:
    return _side_load(_read_players, empty=lambda: pd.DataFrame(
        columns=["gsis_id", "jersey_number", "rookie_season"]))


def load_jerseys() -> pd.Series:
    """gsis id → current jersey number, from nflverse's players file (a day's cache)."""
    p = _players().dropna(subset=["jersey_number"])
    return pd.Series(p["jersey_number"].astype(int).astype(str).to_numpy(), index=p["gsis_id"].to_numpy())


def load_rookies(season: int) -> set:
    """gsis ids of the players whose first NFL season is `season` (nflverse's
    `rookie_season`)."""
    p = _players()
    return set(p.loc[p["rookie_season"] == season, "gsis_id"])


def load_depth_chart(season: int, before: str | None = None) -> pd.DataFrame:
    """Each team's latest depth chart, every player at every spot
    (`CHART_COLS`), or its last one dated before `before` (an ISO date: the
    replay's game day, so nothing from the game or after it shows); empty
    before 2025 or while it can't be read."""
    return _side_load(_read_depth_chart, season, nflverse_stamp("depth_charts"), before,
                      empty=lambda: pd.DataFrame(columns=CHART_COLS))


def unavailable(injuries: pd.DataFrame, roster: pd.DataFrame, team: str, week: int) -> dict:
    """gsis id → why he won't play (`week`'s report: Out, Doubtful; the
    roster: Reserve, Released, …) and → "Questionable" for one who may."""
    why = {}
    if not roster.empty:
        r = roster[(roster["team"] == team) & (roster["week"] <= week)]
        if not r.empty:
            r = r[r["week"] == r["week"].max()]
            gone = r[~r["status"].isin(AVAILABLE_ROSTER)]
            why.update({g: ROSTER_WHY.get(s, "Not on roster") for g, s in zip(gone["gsis_id"], gone["status"])})
    if not injuries.empty:
        rep = injuries[(injuries["team"] == team) & (injuries["week"] == week)]
        why.update({g: s for g, s in zip(rep["gsis_id"], rep["report_status"])
                    if s in LIKELY_OUT or s == "Questionable"})
    return why


def short_name(name: str) -> str:
    """"Patrick Mahomes" → "P.Mahomes"; suffixes kept off ("Kenneth Walker III" → "K.Walker")."""
    parts = [p for p in str(name).split() if p.rstrip(".") not in {"Jr", "Sr", "II", "III", "IV", "V"}]
    if len(parts) < 2:
        return str(name)
    return f"{parts[0][0]}.{' '.join(parts[1:])}"


_EXTRA_POOLS = {"FB", "DIME", "WR"}


def _pools(c: pd.DataFrame, side: str) -> dict[str, pd.DataFrame]:
    """Each pool's depth list (best first) from one team's chart rows."""
    c = c.sort_values("pos_rank")
    pools = {k: g for k, g in c.groupby("pos_abb", sort=False)}
    if side == "offense":
        wr = c[c["pos_abb"] == "WR"]
        pools.update({f"WR{int(sl)}": g for sl, g in wr.groupby("pos_slot", sort=False)})
        if "RB" in pools:  # the fullbacks, then the backup running backs
            pools["FB"] = pd.concat([pools.get("FB", c.iloc[:0]), pools["RB"].iloc[1:]])
    else:
        backups = c[c["pos_abb"].isin(["NB", "LCB", "RCB"]) & (c["pos_rank"] > 1)]
        pools["DIME"] = backups.assign(_nb=backups["pos_abb"] != "NB").sort_values(["pos_rank", "_nb"])
    return pools


def lineup(chart: pd.DataFrame, team: str, side: str, why: dict, package: str = "11",
           jerseys: pd.Series | None = None, snaps: pd.DataFrame | None = None,
           rookies: set | None = None) -> pd.DataFrame:
    """`team`'s 11 on `side` ("offense"/"defense") in `package` (a `PACKAGES`
    key, or for a defense a `FRONTS` name): one row per spot with pos, x, y,
    low, player, jersey ("" if unknown), share (his share of the team's snaps
    on that side this season, `replay_core.team_snaps()` output `snaps`; NaN if
    he has none), status (Questionable or "") and, where the player the chart
    puts there can't play, `for_player` and `for_why`; `front` is the
    defense's chart ("Base 4-3 D"). Each spot takes its chart player if he's
    healthy and not in another spot, else the first healthy player of its pool
    left."""
    c = chart[chart["team"] == team]
    if side == "offense":
        c = c[c["pos_grp"].str.contains("WR", na=False)]
        grp, spots = None, PACKAGES[package]
    else:
        c = c[c["pos_grp"].str.endswith(" D", na=False)]
        grp = c["pos_grp"].iloc[0] if not c.empty else None
        spots = DEFENSES.get(grp, DEFENSES["Base 4-3 D"])[package]
    if c.empty:
        return pd.DataFrame()
    pools = _pools(c, side)
    ok = lambda r: why.get(r["gsis_id"]) in (None, "Questionable")
    nominal = [pools[pool].iloc[k] if pool in pools and k < len(pools[pool]) else None
               for _, pool, k, *_ in spots]
    used, players = set(), [None] * len(spots)
    # Healthy chart starters first, then the extra spots (a TE2, a fullback, a
    # dime back), so a backup listed at two spots goes where he's needed.
    extra = lambda i: spots[i][2] > 0 or spots[i][1] in _EXTRA_POOLS
    for i in sorted(range(len(spots)), key=extra):
        n = nominal[i]
        if n is not None and ok(n) and n["gsis_id"] not in used:
            used.add(n["gsis_id"])
            players[i] = n
    for i in sorted(range(len(spots)), key=extra):
        pool = spots[i][1]
        if players[i] is None and pool in pools:
            players[i] = next((r for _, r in pools[pool].iterrows() if ok(r) and r["gsis_id"] not in used), None)
            if players[i] is not None:
                used.add(players[i]["gsis_id"])
    jerseys = jerseys if jerseys is not None else pd.Series(dtype=object)
    share_col = "Off %" if side == "offense" else "Def %"
    shares = (snaps[share_col] if snaps is not None and share_col in snaps.columns
              else pd.Series(dtype=float))
    out = []
    for (label, _, _, x, y, low), p, n in zip(spots, players, nominal):
        replaced = n is not None and not ok(n)
        out.append({
            "pos": label, "x": x, "y": y, "low": low,
            "player": short_name(p["player_name"]) if p is not None else "—",
            "jersey": jerseys.get(p["gsis_id"], "") if p is not None else "",
            "rookie": p is not None and p["gsis_id"] in (rookies or ()),
            "share": shares.get(p["gsis_id"], float("nan")) if p is not None else float("nan"),
            "status": "Questionable" if p is not None and why.get(p["gsis_id"]) == "Questionable" else "",
            "for_player": short_name(n["player_name"]) if replaced else "",
            "for_why": why.get(n["gsis_id"], "") if replaced else ""})
    return pd.DataFrame(out).assign(front=grp)


# Last season's personnel, from nflverse's participation data (FTN's charting,
# released after a season ends): each team's share of offensive snaps in each
# package, and of defensive snaps with 4, 5 and 6+ defensive backs.
_DB_POS = ("CB", "FS", "SS", "S", "DB")


def _count(personnel: str, positions) -> int:
    n = 0
    for part in str(personnel).split(","):
        num, _, pos = part.strip().partition(" ")
        if pos in positions and num.isdigit():
            n += int(num)
    return n


@st.cache_data(max_entries=4)
def _read_personnel(season: int, stamp: str, earlier: bool = False) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    p, used = None, None
    # This season's comes out after it ends; `earlier`: never this season's.
    for s in ((season - 1,) if earlier else (season, season - 1)):
        try:
            p = _nflverse_read(lambda: nflreadpy.load_participation([s]).select(
                ["nflverse_game_id", "possession_team", "offense_personnel", "defense_personnel"]).to_pandas())
            used = s
            break
        except Exception:
            continue
    if p is None:
        raise RuntimeError(f"no participation data for {season} or {season - 1}")
    p = p.dropna(subset=["offense_personnel", "defense_personnel"])
    p = p[p["offense_personnel"].str.contains("QB") & ~p["offense_personnel"].str.contains(r"\b(?:K|P|LS)\b")]
    rb = p["offense_personnel"].map(lambda x: _count(x, ("RB", "FB", "HB")))
    te = p["offense_personnel"].map(lambda x: _count(x, ("TE",)))
    off = pd.crosstab(p["possession_team"], rb.astype(str) + te.astype(str), normalize="index")
    teams = p["nflverse_game_id"].str.split("_")
    defteam = [h if a == t else a for (_, _, a, h), t in zip(teams, p["possession_team"])]
    dbs = p["defense_personnel"].map(lambda x: _count(x, _DB_POS)).clip(4, 6)
    front = dbs.map({4: "Base", 5: "Nickel", 6: "Dime"})
    def_ = pd.crosstab(pd.Series(defteam, index=p.index, name="team"), front, normalize="index")
    return used, off, def_


def load_personnel(season: int, earlier: bool = False) -> tuple[int | None, pd.DataFrame, pd.DataFrame]:
    """(the season it's from, offense shares team × package, defense shares
    team × `FRONTS`); this season's once published, else last season's
    (always last season's with `earlier`: the replay, which mustn't use the
    games after the one watched)."""
    return _side_load(_read_personnel, season, nflverse_stamp("pbp_participation"), earlier,
                      empty=lambda: (None, pd.DataFrame(), pd.DataFrame()))


def ordered_options(options, shares: pd.DataFrame, team: str) -> tuple[list, dict]:
    """`options` most used first by `team` (by `shares`, else as given), and
    each one's share (NaN where unknown)."""
    row = shares.loc[team] if not shares.empty and team in shares.index else pd.Series(dtype=float)
    share = {o: float(row.get(o, float("nan"))) for o in options}
    if row.empty:
        return list(options), share
    return sorted(options, key=lambda o: -(share[o] if share[o] == share[o] else -1)), share


# The drawing: the offense's backfield at the bottom, the defense above.
_W, _H = 1000, 660
_LOS_Y = 328
_YD = 18.5  # px per yard down the field (the yard lines)
_CHIP_FONT = 15
# Snap share → its color on the chip: full-time, regular, part-time, none.
_SHARE_COLORS = [(0.8, "#7CFC8A"), (0.5, "#FFE066"), (0.0, "#FFB066")]


def _share_color(share: float) -> str:
    if pd.isna(share):
        return "#c8c8c8"
    return next(c for t, c in _SHARE_COLORS if share >= t)


_STATUS_RING = {"Out": "#d62839", "Doubtful": "#fd7e14", "Questionable": "#ffc107"}


def field_svg(offense: pd.DataFrame, defense: pd.DataFrame, off_color: str, def_color: str,
              off_name: str, def_name: str) -> str:
    """Both lineups (`lineup()` rows) on a field, as one scalable SVG."""
    els = [f"<rect width='{_W}' height='{_H}' fill='#2e7d32'/>"]
    # Yard lines every 5 yards from the line of scrimmage, hash marks each yard.
    for yd in range(-15, 20):
        y = _LOS_Y + yd * _YD
        if not 0 <= y <= _H:
            continue
        if yd % 5 == 0 and yd:
            els.append(f"<line x1='0' x2='{_W}' y1='{y:.0f}' y2='{y:.0f}' stroke='#fff' stroke-opacity='.35' stroke-width='2'/>")
        for x in (0, 440, 560, _W):
            els.append(f"<line x1='{x - 8:.0f}' x2='{x + 8:.0f}' y1='{y:.0f}' y2='{y:.0f}' "
                       "stroke='#fff' stroke-opacity='.35' stroke-width='2'/>")
    els.append(f"<line x1='0' x2='{_W}' y1='{_LOS_Y}' y2='{_LOS_Y}' stroke='#4fa3ff' stroke-width='3'/>")
    els.append(f"<text x='12' y='28' fill='#fff' font-size='22' font-weight='700'>{escape(def_name)} defense</text>")
    els.append(f"<text x='12' y='{_H - 14}' fill='#fff' font-size='22' font-weight='700'>{escape(off_name)} offense</text>")
    for df, color, below in ((offense, off_color, True), (defense, def_color, False)):
        for i, r in enumerate(df.itertuples()):
            cx, cy = r.x, r.y
            ring = _STATUS_RING.get(r.status) or (_STATUS_RING["Out"] if r.for_player else None)
            stroke = f"stroke='{ring}' stroke-width='5'" if ring else "stroke='#fff' stroke-width='2'"
            shape = (f"<circle cx='{cx:.0f}' cy='{cy:.0f}' r='19' fill='{color}' {stroke}/>" if below else
                     f"<rect x='{cx - 18:.0f}' y='{cy - 18:.0f}' width='36' height='36' rx='5' fill='{color}' {stroke}/>")
            els.append(shape)
            # The jersey number on the marker; the position where there's none.
            mark = r.jersey or r.pos
            els.append(f"<text x='{cx:.0f}' y='{cy + 6:.0f}' fill='#fff' "
                       f"font-size='{17 if r.jersey else 13}' font-weight='700' "
                       f"text-anchor='middle'>{escape(str(mark))}</text>")
            if getattr(r, "rookie", False):  # a gold "R" badge on the corner away from the labels
                bx, by = cx + 17, (cy - 17 if below else cy + 17)
                els.append(f"<circle cx='{bx:.0f}' cy='{by:.0f}' r='10' fill='#f5c518' "
                           "stroke='#1b4d1e' stroke-width='2'/>")
                els.append(f"<text x='{bx:.0f}' y='{by + 5:.0f}' fill='#1b1b1b' font-size='13' "
                           "font-weight='800' text-anchor='middle'>R</text>")
            share = f"{r.share:.0%}" if pd.notna(r.share) else "no snaps"
            # The spot and snap share as one chip: the share colored by how
            # much he plays, so starters and part-timers tell apart at a glance.
            chip = (f"<tspan fill='#e8f5e9'>{escape(r.pos)}</tspan>"
                    f"<tspan fill='{_share_color(r.share)}' font-weight='700' dx='6'>{share}</tspan>")
            lines = [(escape(r.player) + (" (Q)" if r.status else ""), 17, "#fff", 600),
                     (chip, _CHIP_FONT, "#fff", 600, len(r.pos) + len(share) + 1)]
            if r.for_player:
                lines.append((f"for {escape(r.for_player)} ({escape(r.for_why)})", 14, "#ffd0d5", 500))
            # Offense labels run down from the marker, the guards' a row lower
            # so linemen side by side don't overlap; the defense's run up to it.
            if below:
                y0 = cy + 40 + (66 if r.low else 0)
                ys = [y0 + 22 * j for j in range(len(lines))]
            else:
                ys = [cy - 28 - 22 * (len(lines) - 1 - j) for j in range(len(lines))]
                lines = [lines[-1]] + lines[:-1] if r.for_player else lines
            for line, ty in zip(lines, ys):
                text, size, fill, weight = line[:4]
                if len(line) == 5:  # the chip: a dark pill behind it
                    w = line[4] * size * 0.62 + 14
                    els.append(f"<rect x='{cx - w / 2:.0f}' y='{ty - size + 1:.0f}' width='{w:.0f}' "
                               f"height='{size + 6}' rx='{(size + 6) / 2:.0f}' fill='#0b2a0e' "
                               "fill-opacity='.82'/>")
                    els.append(f"<text x='{cx:.0f}' y='{ty:.0f}' font-size='{size}' font-weight='{weight}' "
                               f"text-anchor='middle'>{text}</text>")
                    continue
                els.append(f"<text x='{cx:.0f}' y='{ty:.0f}' fill='{fill}' font-size='{size}' "
                           f"font-weight='{weight}' text-anchor='middle' paint-order='stroke' "
                           f"stroke='#1b4d1e' stroke-width='4'>{text}</text>")
    return (f"<div style='overflow-x:auto'><svg viewBox='0 0 {_W} {_H}' "
            f"style='display:block;width:100%;min-width:620px;max-width:780px;height:auto;margin:0 auto;border-radius:6px' "
            f"xmlns='http://www.w3.org/2000/svg' font-family='sans-serif' role='img' "
            f"aria-label='{escape(off_name)} offense against {escape(def_name)} defense'>"
            + "".join(els) + "</svg></div>")


def section(chart: pd.DataFrame, avail, season: int, away: str, home: str, week: int, name, tints: dict,
            personnel: tuple, key: str, snap_games: dict | None = None,
            chart_note: str = "latest", snaps_note: str = "this season", **widget) -> None:
    """The Formation section: an offense picker (`away`'s first), its
    personnel and the other team's front (each team's most used first, with
    `personnel`'s shares), and the field. `avail` is the league's
    `Availability`, `week` the report week, `name` team → display name,
    `tints` team → color, `key` the widgets' key prefix, `snap_games` team →
    the game ids its snap shares cover (every game if None); `chart_note` /
    `snaps_note` say which chart and which games in the caption. `widget`
    goes to each picker (the replay passes persist_state="page")."""
    off = st.segmented_control("Offense", (away, home), format_func=lambda t: f"{name(t)} offense",
                               default=away, required=True, key=f"{key}_off", **widget)
    def_ = home if off == away else away
    used, off_use, def_use = personnel
    pkgs, pkg_share = ordered_options(PACKAGES, off_use, off)
    fronts, front_share = ordered_options(FRONTS, def_use, def_)
    pct = lambda x: f" · {x:.0%}" if x == x else ""
    c1, c2 = st.columns([3, 2])
    with c1:
        pkg = st.segmented_control(f"{name(off)} personnel", pkgs,
                                   format_func=lambda k: k + pct(pkg_share[k]),
                                   default=pkgs[0], required=True, key=f"{key}_pkg_{off}", **widget)
    with c2:
        front = st.segmented_control(f"{name(def_)} defense", fronts,
                                     format_func=lambda k: k + pct(front_share[k]),
                                     default=fronts[0], required=True, key=f"{key}_front_{def_}",
                                     **widget)
    jerseys, rookies = load_jerseys(), load_rookies(season)
    games = snap_games or {}
    o = lineup(chart, off, "offense", unavailable(avail.injuries, avail.roster, off, week), pkg,
               jerseys=jerseys, snaps=team_snaps(avail.snaps, off, games.get(off)), rookies=rookies)
    d = lineup(chart, def_, "defense", unavailable(avail.injuries, avail.roster, def_, week), front,
               jerseys=jerseys, snaps=team_snaps(avail.snaps, def_, games.get(def_)), rookies=rookies)
    if o.empty or d.empty:
        st.caption("No depth chart for one of the teams yet.")
        return
    st.markdown(field_svg(o, d, tints[off], tints[def_], name(off), name(def_)), unsafe_allow_html=True)
    st.caption(
        f"Each team's {chart_note} ESPN depth chart (via nflverse), in shotgun: **{pkg} personnel** "
        f"({PACKAGE_NOTES[pkg]}; extra tight ends, backs and receivers are the chart's next ones, a "
        f"fullback or else the backup running back) against the "
        f"{d['front'].iloc[0].removeprefix('Base ').removesuffix(' D')} front in **{front.lower()}** "
        f"({FRONT_NOTES[front]}). "
        + (f"The pickers put each team's most used first, with its share of snaps in {used} "
           "(nflverse's participation data, FTN's charting, published after a season ends). "
           if used else "")
        + f"A starter **Out** or **Doubtful** on the week {week} report, or off the roster "
        "(reserve lists, releases), is replaced by the next healthy player at his spot (red ring, "
        "\"for …\" under the name); a yellow ring and (Q) mark a Questionable player. On each marker "
        "the player's jersey number (today's), with a gold **R** for a rookie; under his name his spot and his share of the team's "
        f"offensive or defensive snaps {snaps_note} (PFR's snap counts; \"no snaps\" for one who "
        "hadn't played that side for the team): green 80%+ (full-time), yellow 50–80%, orange under "
        "50%. A schematic: where each spot lines up, not the teams' own alignments.")
