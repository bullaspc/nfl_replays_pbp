"""The Matchup page's **Formation** section: one team's offense against the
other's defense on a field, each spot filled from the team's latest ESPN depth
chart (nflverse's `depth_charts` release, its daily charts since 2025). A
starter who is Out or Doubtful on the game week's injury report, or off the
roster (`replay_core.AVAILABLE_ROSTER`), gives his spot to the next healthy
player at it; a Questionable one keeps it, ringed.

The offense is the chart's 11 personnel (3 WR, 1 TE, 1 RB; the FB left out),
lined up in shotgun; the defense its base 4-3 or 3-4 front, in nickel by
default (the NB in for the SLB, or for the NT in a 3-4). Outside
`leagues._CODE_FILES` like rosters.py, so changing it doesn't rebuild the
season store.
"""

from html import escape

import nflreadpy
import pandas as pd
import streamlit as st

from leagues import _nflverse_read, _side_load, nflverse_stamp
from replay_core import AVAILABLE_ROSTER, LIKELY_OUT, ROSTER_WHY

CHART_COLS = ["team", "gsis_id", "player_name", "pos_grp", "pos_abb", "pos_slot", "pos_rank"]
FRONTS = ["Nickel", "Base"]

# Where each spot lines up, in the drawing's pixels (`_W` × `_H`, the line of
# scrimmage at `_LOS_Y`): a schematic, wider than scale so names fit, seen from
# behind the offense. A defense's "left" is its own, the offense's right. WR
# spots are keyed by the chart's pos_slot: 1 split left, 8 the slot (inside
# him, off the line), 2 split right: a 2x2 set.
OFFENSE_SPOTS = {
    ("LT", None): (300, 355), ("LG", None): (400, 355), ("C", None): (500, 355),
    ("RG", None): (600, 355), ("RT", None): (700, 355), ("TE", None): (795, 360),
    ("WR", 1): (55, 355), ("WR", 8): (180, 385), ("WR", 2): (945, 355),
    ("QB", None): (500, 545), ("RB", None): (395, 545),
}
DEFENSE_SPOTS = {
    # 4-3
    "LDE": (735, 300), "LDT": (565, 300), "RDT": (435, 300), "RDE": (265, 300),
    "SLB": (700, 190), "MLB": (500, 180), "WLB": (330, 190),
    # 3-4
    "NT": (500, 300), "LILB": (585, 185), "RILB": (415, 185),
    # both
    "NB": (180, 205), "LCB": (945, 240), "RCB": (55, 240),
    "SS": (680, 90), "FS": (320, 80),
}
# In a 3-4 the outside linebackers are the edge, on the line, the ends inside them.
_THREE_FOUR = {"LDE": (625, 300), "RDE": (375, 300), "SLB": (780, 300), "WLB": (220, 300)}
NICKEL_OUT = {"Base 4-3 D": "SLB", "Base 3-4 D": "NT"}


@st.cache_data(max_entries=2)
def _read_depth_chart(season: int, stamp: str) -> pd.DataFrame:
    def read():
        dc = nflreadpy.load_depth_charts([season])
        if not set(CHART_COLS + ["dt"]) <= set(dc.columns):
            return pd.DataFrame(columns=CHART_COLS)  # the weekly charts before 2025
        return dc.select(CHART_COLS + ["dt"]).to_pandas()
    dc = _nflverse_read(read)
    if dc.empty:
        return pd.DataFrame(columns=CHART_COLS)
    latest = dc[dc["dt"] == dc.groupby("team")["dt"].transform("max")]
    return latest[CHART_COLS].reset_index(drop=True)


@st.cache_data(ttl=86400)
def _read_jerseys() -> pd.Series:
    p = _nflverse_read(lambda: nflreadpy.load_players().select(["gsis_id", "jersey_number"]).to_pandas())
    p = p.dropna()
    return pd.Series(p["jersey_number"].astype(int).astype(str).to_numpy(), index=p["gsis_id"].to_numpy())


def load_jerseys() -> pd.Series:
    """gsis id → current jersey number, from nflverse's players file (a day's cache)."""
    return _side_load(_read_jerseys, empty=lambda: pd.Series(dtype=object))


def load_depth_chart(season: int) -> pd.DataFrame:
    """Each team's latest depth chart, every player at every spot
    (`CHART_COLS`); empty before 2025 or while it can't be read."""
    return _side_load(_read_depth_chart, season, nflverse_stamp("depth_charts"),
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


def lineup(chart: pd.DataFrame, team: str, side: str, why: dict, front: str = "Nickel",
           jerseys: pd.Series | None = None, snaps: pd.DataFrame | None = None) -> pd.DataFrame:
    """`team`'s 11 on `side` ("offense"/"defense"): one row per spot with
    pos, x, y, player, jersey ("" if unknown), share (his share of the
    team's snaps on that side this season, `replay_core.team_snaps()` output
    `snaps`; NaN if he has none), status (Questionable or "") and, where the
    starter can't play, `for_player` and `for_why`. Each spot takes its first healthy
    player not already in another spot, starters placed first."""
    c = chart[chart["team"] == team]
    if side == "offense":
        c = c[c["pos_grp"].str.contains("WR", na=False)]
        spots = OFFENSE_SPOTS
        key = lambda r: (r["pos_abb"], int(r["pos_slot"]) if r["pos_abb"] == "WR" else None)
        grp = None
    else:
        c = c[c["pos_grp"].str.endswith(" D", na=False)]
        grp = c["pos_grp"].iloc[0] if not c.empty else None
        spots = {**DEFENSE_SPOTS, **(_THREE_FOUR if grp == "Base 3-4 D" else {})}
        if front == "Nickel":
            spots = {k: v for k, v in spots.items() if k != NICKEL_OUT.get(grp)}
        else:
            spots = {k: v for k, v in spots.items() if k != "NB"}
        key = lambda r: r["pos_abb"]
    if c.empty:
        return pd.DataFrame()
    c = c.assign(_key=[key(r) for _, r in c.iterrows()]).sort_values("pos_rank")
    depth = {k: g for k, g in c.groupby("_key", sort=False) if k in spots}
    used, rows = set(), {}
    # Healthy starters first, so a backup listed at two spots goes where he's needed.
    for k, g in depth.items():
        top = g.iloc[0]
        if why.get(top["gsis_id"]) in (None, "Questionable") and top["gsis_id"] not in used:
            used.add(top["gsis_id"])
            rows[k] = (top, None)
    for k, g in depth.items():
        if k in rows:
            continue
        top = g.iloc[0]
        sub = next((r for _, r in g.iloc[1:].iterrows()
                    if why.get(r["gsis_id"]) in (None, "Questionable") and r["gsis_id"] not in used), None)
        if sub is not None:
            used.add(sub["gsis_id"])
        rows[k] = (sub, top)
    jerseys = jerseys if jerseys is not None else pd.Series(dtype=object)
    share_col = "Off %" if side == "offense" else "Def %"
    shares = (snaps[share_col] if snaps is not None and share_col in snaps.columns
              else pd.Series(dtype=float))
    out = []
    for k, (x, y) in spots.items():
        if k not in rows:
            continue
        p, starter = rows[k]
        out.append({
            "pos": k[0] if isinstance(k, tuple) else k, "x": x, "y": y,
            "player": short_name(p["player_name"]) if p is not None else "—",
            "jersey": jerseys.get(p["gsis_id"], "") if p is not None else "",
            "share": shares.get(p["gsis_id"], float("nan")) if p is not None else float("nan"),
            "status": "Questionable" if p is not None and why.get(p["gsis_id"]) == "Questionable" else "",
            "for_player": short_name(starter["player_name"]) if starter is not None else "",
            "for_why": why.get(starter["gsis_id"], "") if starter is not None else ""})
    return pd.DataFrame(out).assign(front=grp)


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
                y0 = cy + 40 + (66 if r.pos in {"LG", "RG"} else 0)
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
            f"style='width:100%;min-width:620px;height:auto;border-radius:6px' "
            f"xmlns='http://www.w3.org/2000/svg' font-family='sans-serif' role='img' "
            f"aria-label='{escape(off_name)} offense against {escape(def_name)} defense'>"
            + "".join(els) + "</svg></div>")
