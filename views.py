"""
Presentation helpers for the app: table styling, the drive field figure, the
play tables, the time bar, the other-games ticker and the screen wake lock.
They turn replay_core's DataFrames into what Streamlit draws; no data loading
here.
"""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from replay_core import (MIX_TOTAL, DRAFT_BADGES, draft_note as _draft_tags_note, CHART_LOWER_IS_BETTER, CHART_STYLE, chart_label, PLAYER_COMPARE_STYLE, compare_strength, EDGE_EVEN, GAME_TOTAL_ROWS, LINE_COUNT_ROWS, LINE_LOWER_IS_BETTER, LOWER_IS_BETTER, PLAY_CATS,
                         PLAY_SPLIT_GROUPS, NGS_FORMATS, NGS_RATE_COLS, PLAYER_MIN_PLAYS, PLAYER_RATE_COLS, PLAYER_VOLUME_COL, SCRAMBLE_MIN_PLAYS, SCRAMBLE_RATE_COLS, SEASON_PER_GAME, SEASON_VOLUME, season_lower_is_better,
                         SR_METRICS, SR_SUBTOTALS, down_distance, edge_label,
                         field_pos_label, fmt_top, percentile_of, period_label, play_type_label, start_label,
                         EPA_PARTS, cumulative_epa,
                         SCATTER_HIGHER_IS_BETTER, SCATTER_LOWER_IS_BETTER, success_emoji, yl_label)
from scoreboard import TickerGame, TickerTeam


# ---------- Stat tables ----------
def smap(styled, func, **kwargs):
    try:
        return styled.map(func, **kwargs)
    except AttributeError:
        return styled.applymap(func, **kwargs)

def percentile_color(pct: float) -> str:
    """CSS string for a red→white→green diverging color at the given percentile."""
    if pd.isna(pct):
        return ""
    # Red(190,35,55) → White(255,255,255) → Green(25,135,60)
    if pct <= 50:
        t = pct / 50.0
        r = int(190 + t * (255 - 190))
        g = int(35  + t * (255 - 35))
        b = int(55  + t * (255 - 55))
    else:
        t = (pct - 50) / 50.0
        r = int(255 + t * (25  - 255))
        g = int(255 + t * (135 - 255))
        b = int(255 + t * (60  - 255))
    # Text: white as soon as it reads on the cell (3:1, in semibold), so the
    # darker reds and greens never carry black text; near-black on light cells.
    def _lin(c: int) -> float:
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    text = "#ffffff; font-weight: 600" if 1.05 / (lum + 0.05) >= 3 else "#212529"
    return f"background-color: #{r:02x}{g:02x}{b:02x}; color: {text}"

def style_sr_table(df: pd.DataFrame,
                    baselines: dict[str, dict[str, np.ndarray]] | None = None,
                    counts: dict | None = None) -> object:
    _b = baselines or {}
    _c = counts or {}

    def _color_cell(val, situation: str, metric: str) -> str:
        if pd.isna(val):
            return ""
        sit_bl = _b.get(situation, {})
        arr = sit_bl.get(metric)
        if arr is not None and len(arr) > 0:
            return percentile_color(percentile_of(float(val), arr))
        # fallback: fixed thresholds
        if metric == "Pass SR%" or metric == "Rush SR%":
            if val >= 55:
                return "background-color: #d4edda; color: #155724"
            if val <= 40:
                return "background-color: #f8d7da; color: #721c24"
            return ""
        if val > 0:
            return "background-color: #d4edda; color: #155724"
        if val < 0:
            return "background-color: #f8d7da; color: #721c24"
        return ""

    styled = df.style
    for col in df.columns:
        metric = next((m for m in SR_METRICS if col.endswith(m)), None)
        if metric is None:
            continue
        team_part = col[: -len(metric)].strip()
        play_type = "Pass" if "Pass" in metric else "Rush"
        for sit in df.index:
            n = _c.get((sit, team_part), {}).get(play_type)
            if "SR%" in metric:
                fmt_fn = lambda v, c=n: ("—" if pd.isna(v) else (f"{v:.0f}% ({c})" if c is not None else f"{v:.0f}%"))
            elif metric in _OE_FORMATS:  # no count: the play counts are on the SR% cells
                fmt_fn = lambda v, f=_OE_FORMATS[metric]: "—" if pd.isna(v) else f.format(v)
            else:
                fmt_fn = lambda v, c=n: ("—" if pd.isna(v) else (f"{v:+.2f} ({c})" if c is not None else f"{v:+.2f}"))
            styled = smap(
                styled,
                lambda v, s=sit, m=metric: _color_cell(v, s, m),
                subset=pd.IndexSlice[sit, col],
            ).format(fmt_fn, subset=pd.IndexSlice[sit, col])
    subtotals = [lbl for lbl, _, _ in SR_SUBTOTALS if lbl in df.index]
    if subtotals:
        styled = styled.set_properties(subset=pd.IndexSlice[subtotals, :],
                                       **{"font-weight": "bold"})
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


def _pct_cell(arr) -> object:
    """A cell styler coloring a value by its percentile in sorted `arr`."""
    def _cell(val):
        if pd.isna(val) or arr is None or len(arr) == 0:
            return ""
        return percentile_color(percentile_of(float(val), arr))
    return _cell


def _center(styled):
    return (styled.set_properties(**{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "center"),
                                                            ("font-weight", "bold")]}]))


def style_series_table(df: pd.DataFrame, baselines: dict | None = None):
    """A `replay_core.series_success` table: each team's SCR colored by
    percentile vs `baselines` (team-games, by row), series counts plain."""
    baselines = baselines or {}
    styled = df.style.format("{:.0f}", subset=[c for c in df.columns if c.endswith(" #")])
    for col in [c for c in df.columns if c.endswith(" SCR")]:
        styled = styled.format("{:.1%}", subset=[col], na_rep="—")
        for row in df.index:
            styled = smap(styled, _pct_cell(baselines.get(row)), subset=pd.IndexSlice[row, col])
    return _center(styled)


def style_play_splits(df: pd.DataFrame, baselines: dict | None = None):
    """A `replay_core.play_splits` table: EPA/play, SR and 1st% colored by
    percentile vs `baselines` (team-games, by row and rate); the down-group
    rows bold."""
    baselines = baselines or {}
    styled = (df.style.format("{:+.2f}", subset=["EPA/play"], na_rep="—")
              .format("{:.0f}%", subset=["SR", "1st%"], na_rep="—")
              .format("{:.0f}", subset=["Plays"]))
    for row in df.index:
        for col in ("EPA/play", "SR", "1st%"):
            styled = smap(styled, _pct_cell(baselines.get(row, {}).get(col)),
                          subset=pd.IndexSlice[row, col])
    groups = [r for r in PLAY_SPLIT_GROUPS if r in df.index]
    styled = styled.set_properties(subset=pd.IndexSlice[groups, :], **{"font-weight": "bold"})
    return _center(styled)


# Over-expected stats: CPOE in percentage points, RYOE in yards per run.
_OE_FORMATS = {"CPOE": "{:+.1f}", "RYOE/att": "{:+.2f}", "Pass CPOE": "{:+.1f}",
               "Rush RYOE": "{:+.2f}"}
_EPA_ROWS        = {"Pass EPA/play", "Rush EPA/play", "EPA/play"}
# EPA summed over the game (or per game in a season table), with its sign.
_EPA_TOTAL_ROWS  = {"Total EPA", *EPA_PARTS}
_RATE_ROWS       = {"CMP%", "Pass SR", "Rush SR", "SR", "ED SR", "1st Down %", "3rd Down %", "RZ TD%",
                    "Explosive %", "RZ Trip TD%", "Havoc %", "Avail Yds %"}
_PCT_FORMAT_ROWS = _RATE_ROWS
_EPA_FORMAT_ROWS = _EPA_ROWS
_ONE_DECIMAL_ROWS = {"aDoT", "Yds/Play", "Yds/Dropback", "Plays/Drive", "Yds/Drive"}
_TWO_DECIMAL_ROWS = {"Pts/Drive", "Pts/Opp"}


def style_stat_table(df: pd.DataFrame, away: str, home: str,
                     baselines: dict | None = None, final: bool = False):
    """Return a pandas Styler with percentile-based diverging colors and EPA
    coloring. The game totals (`GAME_TOTAL_ROWS`) are colored only once the
    game is `final`."""
    if baselines is None:
        baselines = {}

    def _color_epa(val):
        if pd.isna(val):
            return ""
        if val > 0:
            return "background-color: #d4edda; color: #155724"
        if val < 0:
            return "background-color: #f8d7da; color: #721c24"
        return ""

    styled = df.style

    for row in df.index:
        if row == "TOP":
            styled = styled.format(fmt_top, subset=pd.IndexSlice[row, :])
            continue
        if row == "Avg Start":
            styled = styled.format(start_label, subset=pd.IndexSlice[row, :])
            continue
        if row in _PCT_FORMAT_ROWS:
            fmt_str = "{:.1%}"
        elif row in _EPA_FORMAT_ROWS:
            fmt_str = "{:+.2f}"
        elif row in _EPA_TOTAL_ROWS:
            fmt_str = "{:+.1f}"
        elif row in _OE_FORMATS:
            fmt_str = _OE_FORMATS[row]
        elif row in _ONE_DECIMAL_ROWS:
            fmt_str = "{:.1f}"
        elif row in _TWO_DECIMAL_ROWS:
            fmt_str = "{:.2f}"
        else:
            fmt_str = "{:.0f}"
        styled = styled.format(fmt_str, subset=pd.IndexSlice[row, :], na_rep="—")

    # EPA is colored by its sign: above or below the average play.
    for row in _EPA_ROWS | _EPA_TOTAL_ROWS:
        if row in df.index:
            styled = smap(styled, _color_epa, subset=pd.IndexSlice[row, :])

    for row in df.index:
        if row in _EPA_ROWS or row in _EPA_TOTAL_ROWS or (row in GAME_TOTAL_ROWS and not final):
            continue
        arr   = baselines.get(row, np.array([]))
        lower = row in LOWER_IS_BETTER

        def _cell(val, _arr=arr, _lower=lower):
            if pd.isna(val):
                return ""
            pct = percentile_of(float(val), _arr)
            if pd.isna(pct):
                return ""
            if _lower:
                pct = 100.0 - pct
            return percentile_color(pct)

        styled = smap(styled, _cell, subset=pd.IndexSlice[row, :])

    styled = styled.set_properties(**{"text-align": "center"})
    styled = styled.set_table_styles(
        [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
    )
    return styled


def style_line_table(df: pd.DataFrame, baselines: dict | None = None):
    """Line play table: rates colored by percentile vs `baselines` (flipped
    where lower is better), counts plain."""
    baselines = baselines or {}
    styled = df.style
    for row in df.index:
        if row in LINE_COUNT_ROWS:
            styled = styled.format("{:.0f}", subset=pd.IndexSlice[row, :], na_rep="—")
            continue
        styled = styled.format("{:.1%}", subset=pd.IndexSlice[row, :], na_rep="—")

        def _cell(val, _arr=baselines.get(row, np.array([])), _lower=row in LINE_LOWER_IS_BETTER):
            pct = percentile_of(float(val), _arr) if pd.notna(val) else float("nan")
            if pd.isna(pct):
                return ""
            return percentile_color(100.0 - pct if _lower else pct)

        styled = smap(styled, _cell, subset=pd.IndexSlice[row, :])
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


_PLAYER_FORMATS = {"SR%": "{:.1f}%", "aDOT": "{:.1f}", "EPA/play": "{:.2f}",
                   "Total EPA": "{:+.1f}", "Scr SR%": "{:.1f}%", "Scr EPA/play": "{:+.2f}", **NGS_FORMATS}
def style_defense_table(df: pd.DataFrame):
    """A defensive leaders table: counts, shown as 1 or 0.5 (half sacks and
    half TFLs) rather than 1.0; the season's Tkl % as a percent."""
    nums = [c for c in df.select_dtypes("number").columns if c != "Tkl %"]
    styled = df.style.format("{:g}", subset=nums)
    return styled.format("{:.1%}", subset=["Tkl %"], na_rep="—") if "Tkl %" in df.columns else styled


_KICK_FORMATS = {"EPA": "{:+.2f}", "FG%": "{:.1f}", "Long": "{:.0f}", "Avg": "{:.1f}", "Net": "{:.1f}",
                 "FG EPA": "{:+.1f}", "Punt EPA": "{:+.1f}", "G": "{:.0f}", "FGA": "{:.0f}",
                 "Pts": "{:.0f}", "Punts": "{:.0f}", "Yds": "{:.0f}", "In20": "{:.0f}",
                 "TB": "{:.0f}", "Blk": "{:.0f}", "In20%": "{:.1f}"}


def style_kick_log(df: pd.DataFrame):
    """The Kicking section's list of field goal tries and punts: Result
    tinted green for a good field goal or a punt inside the 20, red for a
    miss or a block."""
    def _tint(v):
        if v == "Good" or "In20" in str(v):
            return "background-color: #d4edda; color: #155724"
        if v in ("No good", "Blocked"):
            return "background-color: #f8d7da; color: #721c24"
        return ""
    fmt = {c: f for c, f in {**_KICK_FORMATS, "Yds": "{:.0f}"}.items() if c in df.columns}
    return smap(df.style.format(fmt, na_rep="—"), _tint, subset=["Result"])


_GOOD = "background-color: #d4edda; color: #155724"
_BAD = "background-color: #f8d7da; color: #721c24"



def _sign_tint(v) -> str:
    """Green above 0, red below: EPA and luck, which have a natural zero."""
    if pd.isna(v) or v == 0:
        return ""
    return _GOOD if v > 0 else _BAD


def _centered(styled):
    return (styled.set_properties(**{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "center"),
                                                            ("font-weight", "bold")]}]))


_MIDDLE8_FORMATS = {"EPA/play": "{:+.2f}", "SR": "{:.1%}", "Yds/Play": "{:.1f}"}


def style_middle8_table(df: pd.DataFrame):
    """replay_core.middle8_table(): counts whole, EPA/play green or red by
    its sign (a few plays: no percentile)."""
    styled = df.style
    for row in df.index:
        styled = styled.format(_MIDDLE8_FORMATS.get(row, "{:.0f}"),
                               subset=pd.IndexSlice[row, :], na_rep="—")
    styled = smap(styled, _sign_tint, subset=pd.IndexSlice["EPA/play", :])
    return _centered(styled)


_LUCK_FORMATS = {"Exp. lost": "{:.1f}", "Exp. INTs": "{:.2f}", "Exp. turnovers": "{:.2f}",
                 "Luck (TO)": "{:+.2f}", "Luck (pts)": "{:+.1f}"}


def style_luck_table(df: pd.DataFrame):
    """replay_core.turnover_luck(): counts whole, expected ones with
    decimals, the luck rows green for the luckier team."""
    styled = df.style
    for row in df.index:
        styled = styled.format(_LUCK_FORMATS.get(row, "{:.0f}"),
                               subset=pd.IndexSlice[row, :], na_rep="—")
    styled = smap(styled, _sign_tint, subset=pd.IndexSlice[["Luck (TO)", "Luck (pts)"], :])
    return _centered(styled)


_SHARE_BAR = "rgba(43, 181, 148, 0.35)"  # the theme's teal (#2bb594), faint: reads on light and dark


def _share_bars(col: pd.Series) -> list[str]:
    """Each share as a bar filling the cell from the left, the column's top
    one full (a tackler's 16% would barely show against 100%)."""
    top = pd.to_numeric(col, errors="coerce").max()
    out = []
    for v in col:
        if pd.isna(v) or not top or top <= 0:
            out.append("")
            continue
        w = max(0.0, min(1.0, float(v) / top)) * 100
        out.append(f"background: linear-gradient(90deg, {_SHARE_BAR} {w:.0f}%, transparent {w:.0f}%)")
    return out


_USAGE_FORMATS = {"Opp/G": "{:.1f}", "Opp %": "{:.0%}", "Tgt %": "{:.0%}", "FD+TD %": "{:.0%}", "Expl %": "{:.0%}",
                  "EPA/opp": "{:+.2f}", "Share": "{:.0%}"}


def style_usage_table(df: pd.DataFrame, dists: dict | None = None,
                      qualified: pd.Series | None = None):
    """replay_core.usage_table() / defense_usage_table() / season_usage():
    shares drawn as bars against the column's largest; EPA/opp green or red
    by its sign, or with `dists` ({column: sorted values}, the Season stats
    leaderboard) those columns colored by percentile on the `qualified`
    rows."""
    styled = df.style.format({c: f for c, f in _USAGE_FORMATS.items() if c in df.columns},
                             na_rep="—")
    bars = [c for c in ("Opp %", "Tgt %", "Share") if c in df.columns]
    if bars:
        styled = styled.apply(_share_bars, subset=bars)
    cols = [c for c in (dists or {}) if c in df.columns]
    if cols:
        ok = (pd.Series(True, index=df.index) if qualified is None
              else qualified.reindex(df.index, fill_value=False))

        def _colors(col):
            arr = dists[col.name]
            return [percentile_color(percentile_of(float(v), arr)) if q and pd.notna(v) and len(arr)
                    else "" for v, q in zip(col, ok)]

        return styled.apply(_colors, subset=cols)
    if "EPA/opp" in df.columns:
        styled = smap(styled, _sign_tint, subset=["EPA/opp"])
    return styled
_CLOSE = "background-color: #fff3cd; color: #856404"


def style_fourth_downs(df: pd.DataFrame):
    """The 4th-down decisions (replay_core.fourth_down_table()): each
    option's win probability, the best one bold (fourth_choice_table(): how
    often teams choose each, the usual one bold); Verdict green for the right
    call, amber for a close one, red otherwise; WP lost in points."""
    opts = [c for c in ("Go", "FG", "Punt") if c in df.columns]
    fmt = {c: "{:.1%}" for c in opts}
    if "WP lost" in df.columns:
        fmt["WP lost"] = lambda v: "—" if pd.isna(v) else ("0.0" if v < 0.0005 else f"{v * 100:.1f}")
    styled = df.style.format(fmt, na_rep="—")

    # The best option (Call), or without a WP model the usual one (Usually).
    call = "Call" if "Call" in df.columns else "Usually" if "Usually" in df.columns else None

    def _best(row):
        return ["font-weight: bold; text-decoration: underline" if call and c == row.get(call) else ""
                for c in row.index]
    styled = styled.apply(_best, axis=1, subset=[*opts, call] if call else opts)

    def _verdict(v):
        return _GOOD if v == "Right call" else _CLOSE if v == "Close" else _BAD if str(v).startswith("Should") else ""
    if "Verdict" in df.columns:
        styled = smap(styled, _verdict, subset=["Verdict"])
    return styled



def style_play_mix(df: pd.DataFrame):
    """A `replay_core.play_mix()` table (situations as rows) or
    `play_mix_summary()` (stats as rows): rates as percentages, EPA lost
    amber where the Call isn't Balanced, Call green when balanced, red
    otherwise; the all-downs row bold."""
    rows_are_stats = "Call" in df.index
    pct = ["Open %", "Pass %", "Usual %", "Best %"]
    epa = ["Pass EPA", "Run EPA"]

    def _css(rule: str) -> dict:
        return dict(p.split(": ") for p in rule.split("; "))

    def _call(v):
        return _GOOD if v == "Balanced" else _BAD if isinstance(v, str) and v else ""

    if rows_are_stats:
        fmt = lambda row: (lambda v: "—" if pd.isna(v) else  # noqa: E731
                           f"{v:.0%}" if row in pct else f"{v:.1f}" if row == "EPA lost" else str(v))
        styled = df.style
        for row in df.index:
            styled = styled.format(fmt(row), subset=pd.IndexSlice[[row], :])
        if "EPA lost" in df.index:
            for team in df.columns:
                if df.at["Call", team] != "Balanced":
                    styled = styled.set_properties(subset=pd.IndexSlice[["EPA lost"], [team]],
                                                   **_css(_CLOSE))
        return _center(smap(styled, _call, subset=pd.IndexSlice[["Call"], :]))
    fmt = {**{c: "{:.0%}" for c in pct}, **{c: "{:+.2f}" for c in epa},
           "EPA lost": "{:.1f}", "Lost/100": "{:.2f}", "Calls": "{:.0f}"}
    styled = df.style.format({k: v for k, v in fmt.items() if k in df.columns}, na_rep="—")
    styled = styled.apply(lambda r: ["" if r["Call"] == "Balanced" else _CLOSE for _ in r],
                          axis=1, subset=[c for c in ("EPA lost", "Lost/100", "Call") if c in df.columns])
    styled = smap(styled, _call, subset=["Call"])
    if MIX_TOTAL in df.index:
        styled = styled.set_properties(subset=pd.IndexSlice[[MIX_TOTAL], :], **{"font-weight": "bold"})
    return _center(styled)

def style_coach_table(df: pd.DataFrame):
    """The 4th-down coach profiles (replay_core.coach_table()): rates as
    percentages, leans as odds multiples, green above 1 and red below."""
    fmt = {c: "{:.0%}" for c in df.columns if c.endswith("%")}
    fmt.update({c: "{:.2f}×" for c in df.columns if c.endswith("×")})
    fmt["WP lost/call"] = "{:.2f}"

    def _lean(v):
        if pd.isna(v) or 0.95 <= v <= 1.05:
            return ""
        return _GOOD if v > 1 else _BAD
    styled = df.style.format({k: v for k, v in fmt.items() if k in df.columns}, na_rep="—")
    return smap(styled, _lean, subset=[c for c in df.columns if c.endswith("×")])


def style_fourth_summary(df: pd.DataFrame):
    """Teams' 4th-down decisions (replay_core.fourth_down_summary())."""
    fmt = {"Go %": "{:.0%}", "Model go %": "{:.0%}", "Agree %": "{:.0%}",
           "WP lost": "{:.1f}", "WP lost/call": "{:.2f}"}
    return df.style.format({k: v for k, v in fmt.items() if k in df.columns}, na_rep="—")


def style_kicking_table(df: pd.DataFrame, dists: dict | None = None,
                        qualified: pd.Series | None = None):
    """A kicking or punting table (replay_core.top_kickers / top_punters,
    season_kickers / season_punters). With `dists` ({column: sorted values}),
    those columns are colored by percentile, only on the `qualified` rows
    (all if None); lower is better for none of them."""
    styled = df.style.format({c: f for c, f in _KICK_FORMATS.items() if c in df.columns},
                             na_rep="—")
    cols = [c for c in (dists or {}) if c in df.columns]
    if not cols:
        return styled
    ok = pd.Series(True, index=df.index) if qualified is None else qualified.reindex(df.index, fill_value=False)

    def _colors(col):
        arr = dists[col.name]
        return [percentile_color(percentile_of(float(v), arr)) if q and pd.notna(v) and len(arr) else ""
                for v, q in zip(col, ok)]

    return styled.apply(_colors, subset=cols)


def style_player_table(df: pd.DataFrame, kind: str, baselines: dict | None = None,
                       min_plays: int | None = None):
    """A passing/rushing/receiving leaders table: its rates (`PLAYER_RATE_COLS`,
    and the Next Gen Stats ones in `NGS_RATE_COLS` where the Season stats
    page adds them) colored by percentile vs `baselines[kind]`; players with fewer than
    `min_plays` (default `PLAYER_MIN_PLAYS`, the baseline's) stay plain."""
    arrs = (baselines or {}).get(kind, {})
    min_plays = PLAYER_MIN_PLAYS[kind] if min_plays is None else min_plays
    qualified = df[PLAYER_VOLUME_COL[kind]] >= min_plays

    def _colors(col):
        arr = arrs.get(col.name, np.array([]))
        return [percentile_color(percentile_of(float(v), arr)) if q else ""
                for v, q in zip(col, qualified)]

    styled = df.style.format({c: f for c, f in _PLAYER_FORMATS.items() if c in df.columns},
                             na_rep="—")
    rate_cols = [c for c in [*PLAYER_RATE_COLS[kind], *NGS_RATE_COLS.get(kind, [])]
                 if c in df.columns]
    if rate_cols:
        styled = styled.apply(_colors, subset=rate_cols)
    if "Scr" in df.columns:  # on their own minimum; no baseline (a single game): plain
        enough = qualified & (df["Scr"] >= SCRAMBLE_MIN_PLAYS)
        styled = styled.apply(
            lambda col: [percentile_color(percentile_of(v, arrs.get(col.name, np.array([])))) if q else ""
                         for v, q in zip(col, enough)], subset=SCRAMBLE_RATE_COLS)
    return styled


def scramble_table(df: pd.DataFrame):
    """Player and `SCRAMBLE_COLS` as the replay shows them under Passing,
    uncolored: a game has only a few."""
    return df.style.format({c: _PLAYER_FORMATS[c] for c in SCRAMBLE_RATE_COLS})


def style_season_table(df: pd.DataFrame, ranks: pd.DataFrame):
    """The Season stats team table (teams as rows, replay_core.SEASON_COLS
    as columns): formatted as Team stats and Line play are, every cell
    colored by its rank among the table's teams (`ranks`, 0–100, 100 =
    best) except the volumes (`SEASON_VOLUME`)."""
    # Team / Season columns (the page's multi-season table) are labels.
    fmt = {col: _season_format(col) for col in df.columns if col not in ("Team", "Season")}
    styled = df.style.format(fmt, na_rep="—")
    colored = [c for c in df.columns if c not in SEASON_VOLUME and c in ranks.columns]
    if colored:
        styled = styled.apply(lambda col: [percentile_color(p) for p in ranks.loc[col.index, col.name]],
                              subset=colored)
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


def style_team_season(values: pd.Series, ranks: pd.Series, places: pd.Series):
    """One team's column of the season table as a card: rows are the stats,
    Value formatted and colored as `style_season_table` does, and Rank its
    place among the teams ("5th of 32")."""
    shown = pd.DataFrame({"Value": [_season_format(c)(v) for c, v in values.items()],
                          "Rank": places.reindex(values.index).fillna("")},
                         index=pd.Index(values.index, name="Stat"))
    colors = ["" if c in SEASON_VOLUME else percentile_color(ranks.get(c, np.nan))
              for c in values.index]
    return (
        shown.style
        .apply(lambda col: colors, subset=["Value"])
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


def style_team_schedule(df: pd.DataFrame):
    """A `replay_core.team_schedule` table: one row per game, the offense's
    and defense's EPA/play colored by their percentile among the
    selection's team-games, Net green or red by its sign, and Result
    green for a win, red for a loss (a tie or a game to come stays plain)."""
    shown = df.drop(columns=["_off_pct", "_def_pct", "_game_id"])
    pcts = {"Off EPA/play": df["_off_pct"], "Def EPA/play": df["_def_pct"]}
    styled = (shown.style.format({c: "{:+.2f}" for c in ["Off EPA/play", "Def EPA/play", "Net"]},
                                 na_rep="—")
              .apply(lambda col: [percentile_color(p) for p in pcts[col.name]],
                     subset=list(pcts))
              # Full strength at ±0.5 EPA/play.
              .apply(lambda col: [_change_tint(2 * v) for v in col], subset=["Net"])
              .apply(lambda col: [_result_tint(v) for v in col], subset=["Result"]))
    return _centered(styled)


def style_chart_games(df: pd.DataFrame, shades: pd.DataFrame):
    """A `replay_core.team_chart_games` table (stats as rows, a column per
    game, then Season): each value formatted as the season tables' are, the
    results colored by their percentile among the selection's team-games
    (`shades`; the calls and Season stay plain), Season in bold."""
    shown = pd.DataFrame([[_season_format(stat)(v) for v in df.loc[stat]] for stat in df.index],
                         index=df.index, columns=df.columns)
    colors = pd.DataFrame([[percentile_color(p) for p in shades.loc[stat]] for stat in df.index],
                          index=df.index, columns=df.columns)
    styled = (shown.style.apply(lambda _: colors, axis=None)
              .set_properties(subset=["Season"], **{"font-weight": "bold"}))
    return _centered(styled)


def style_chart_table(df: pd.DataFrame, baselines: dict | None = None,
                      ranks: dict[str, pd.Series] | None = None, side: str = "Offense"):
    """The replay's Charting table (`replay_core.chart_view`: stats as rows,
    a column per team's offense or, with `side` "Defense", per team's
    defense): each value formatted as the season tables' are, the results
    colored by percentile against single games of the baseline seasons
    (flipped where lower is better, and again for a defense: what it
    allowed), the calls (`CHART_STYLE`) plain; rows labelled by
    `chart_label()`. `ranks` (team → stat → "3rd of 17",
    `replay_core.game_ranks`) adds a "<team> rank" column after each team's:
    the game among that team's own."""
    baselines = baselines or {}
    shown = pd.DataFrame([[_season_format(stat)(v) for v in df.loc[stat]] for stat in df.index],
                         index=df.index, columns=df.columns)

    def _color(stat: str, v) -> str:
        arr = baselines.get(stat)
        if stat in CHART_STYLE or arr is None or not len(arr) or pd.isna(v):
            return ""
        pct = percentile_of(float(v), arr)
        flip = (stat in CHART_LOWER_IS_BETTER) != (side == "Defense")
        return percentile_color(100.0 - pct if flip else pct)

    colors = pd.DataFrame([[_color(stat, v) for v in df.loc[stat]] for stat in df.index],
                          index=df.index, columns=df.columns)
    if ranks is not None:
        order = []
        for team in df.columns:
            rank_col = f"{team} rank"
            shown[rank_col] = [ranks.get(team, pd.Series(dtype=object)).get(stat, "")
                               for stat in df.index]
            colors[rank_col] = colors[team]
            order += [team, rank_col]
        shown, colors = shown[order], colors[order]
    labels = [chart_label(stat, side) for stat in df.index]
    shown.index = colors.index = pd.Index(labels, name=df.index.name)
    return _centered(shown.style.apply(lambda _: colors, axis=None))


def style_team_chart(df: pd.DataFrame, team: str):
    """A `replay_core.team_chart_summary`: the team's offense and defense,
    each value with its place ("18th", "4th highest" for the calls) and the
    results colored by percentile among the teams; League plain."""
    off_col, def_col = f"{team} offense", f"{team} defense"
    shown = pd.DataFrame({
        off_col: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Offense"], df["Off rank"])],
        def_col: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Defense"], df["Def rank"])],
        "League": [_season_format(s)(v) for s, v in zip(df.index, df["League"])],
    }, index=df.index)
    pcts = {off_col: df["_off_pct"], def_col: df["_def_pct"]}
    return _centered(shown.style.apply(
        lambda col: [percentile_color(p) for p in pcts[col.name]] if col.name in pcts
        else [""] * len(col)))


def _result_tint(result: str) -> str:
    """Green for a win ("W 27–20"), red for a loss, nothing for a tie or a
    game still to play ("Wed Nov 5")."""
    rgb = {"W ": _GAIN, "L ": _LOSS}.get(result[:2])
    return "" if rgb is None else "background-color: rgba({}, {}, {}, 0.35); font-weight: bold".format(*rgb)


# Per game, around 0: the middle eight's margin and turnover luck.
_SEASON_SIGNED = {"M8 Margin": "{:+.1f}", "TO Luck": "{:+.2f}", "Luck Pts": "{:+.1f}"}


def _season_format(col: str):
    """A formatter for one season table column, as `style_season_table`'s."""
    if col == "TOP":
        return fmt_top
    if col == "Avg Start":
        return start_label
    if col in _SEASON_SIGNED:
        f = _SEASON_SIGNED[col]
        return lambda v: "—" if pd.isna(v) else f.format(v)
    if col in _RATE_ROWS or (col.endswith("%") and col not in LINE_COUNT_ROWS):
        f = "{:.1%}"
    elif col in _EPA_ROWS or col.endswith("EPA/play"):  # the charting's PA / Blitz EPA/play too
        f = "{:+.2f}"
    elif col in _EPA_TOTAL_ROWS:
        f = "{:+.1f}"
    elif col in _OE_FORMATS:
        f = _OE_FORMATS[col]
    elif col in _ONE_DECIMAL_ROWS or col == "Rushers" or col in SEASON_PER_GAME:
        f = "{:.1f}"
    elif col in _TWO_DECIMAL_ROWS:
        f = "{:.2f}"
    else:
        f = "{:.0f}"
    return lambda v: "—" if pd.isna(v) else f.format(v)


# ---------- Season comparison ----------
def _change_color(strength: float, lower_is_better: bool) -> str:
    """Green for a change for the better, red for worse, by its
    `compare_strength` (−1 … 1)."""
    if pd.isna(strength):
        return ""
    return percentile_color(50 - 50 * strength if lower_is_better else 50 + 50 * strength)


def _signed(fmt, v) -> str:
    """`fmt`(|v|) with a + or − in front."""
    if pd.isna(v):
        return "—"
    s = fmt(abs(v)).lstrip("+")
    return s if v == 0 else ("+" if v > 0 else "−") + s


def _team_delta_format(stat: str, mode: str):
    """A team stat's change: "+12.3%" relative, else in the stat's own
    format with a sign (a rate's in percentage points, "+3.1 pp")."""
    if mode == "pct":
        return lambda v: _signed(lambda x: f"{x:.1f}%", v)
    if stat in _RATE_ROWS or (stat.endswith("%") and stat not in LINE_COUNT_ROWS):
        return lambda v: _signed(lambda x: f"{x * 100:.1f} pp", v)
    if stat == "Avg Start":  # yards further up (or back down) the field
        return lambda v: _signed(lambda x: f"{x:.1f} yds", v)
    return lambda v: _signed(_season_format(stat), v)


def style_team_compare(df: pd.DataFrame, lower: set, mode: str):
    """A `replay_core.team_season_compare` table: values formatted as the
    season cards are, each change ("Δ …") green for the better and red for
    the worse by its `compare_strength` (`lower` = the side's
    lower-is-better stats), volumes (`SEASON_VOLUME`) plain."""
    deltas = [c for c in df.columns if str(c).startswith("Δ")]
    cur = df[df.columns[0]]
    shown = pd.DataFrame(index=df.index)
    for c in df.columns:
        fmt = (lambda st_: _team_delta_format(st_, mode)) if c in deltas else _season_format
        shown[c] = [fmt(stat)(v) for stat, v in df[c].items()]
    styled = shown.style
    for c in deltas:
        prev = df[c.split(" ", 1)[1]]
        cc = ["" if stat in SEASON_VOLUME else
              _change_color(compare_strength(stat, cur[stat], prev[stat]), stat in lower)
              for stat in df.index]
        styled = styled.apply(lambda _col, cc=cc: cc, subset=[c])
    return (styled.set_properties(**{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "center"),
                                                            ("font-weight", "bold")]}]))


def style_teams_compare(df: pd.DataFrame, stats: list[str], mode: str, lower: set):
    """A `replay_core.teams_season_compare` table: values formatted as the
    season tables are, each change green for the better and red for the
    worse by its `compare_strength` (`lower` = the side's lower-is-better
    stats), volumes (`SEASON_VOLUME`) plain."""
    shown = df[[c for c in df.columns if not c.startswith("_")]]
    fmt, colors = {}, {}
    for stat in stats:
        for c in shown.columns:
            if c != stat and not c.startswith(stat + " "):
                continue
            rest = c[len(stat):].strip()
            if not rest.startswith("Δ"):  # this season's or an earlier one's value
                fmt[c] = _season_format(stat)
                continue
            fmt[c] = _team_delta_format(stat, mode)
            pct = df.get(f"_pct {stat} {rest.split(' ', 1)[1]}")
            if pct is not None and stat not in SEASON_VOLUME:
                colors[c] = [_change_color(p, stat in lower) for p in pct]
    styled = shown.style.format(fmt)
    for c, cc in colors.items():
        styled = styled.apply(lambda _col, cc=cc: cc, subset=[c])
    return (styled.set_properties(**{"text-align": "center"})
            .set_table_styles([{"selector": "th", "props": [("text-align", "center"),
                                                            ("font-weight", "bold")]}]))


def _player_format(stat: str):
    f = {**_KICK_FORMATS, **_PLAYER_FORMATS}.get(stat)
    if f is not None:
        return lambda v: "—" if pd.isna(v) else f.format(v)
    return lambda v: "—" if pd.isna(v) else f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


def style_player_compare(df: pd.DataFrame, stats: list[str], mode: str, lower: set = frozenset()):
    """A `replay_core.player_season_compare` table over `stats`: each stat
    and its earlier values in the leaderboard's format, each change green
    for the better and red for the worse by its `compare_strength` (`lower`, the
    leaderboard's `PLAYER_LOWER_IS_BETTER`, the other way round;
    `PLAYER_COMPARE_STYLE` stays plain)."""
    shown = df[[c for c in df.columns if not c.startswith("_")]]
    fmt, colors = {}, {}
    for stat in stats:
        base = _player_format(stat)
        for c in shown.columns:
            if c == stat or not c.startswith(stat + " "):
                if c == stat:
                    fmt[c] = base
                continue
            rest = c[len(stat) + 1:]
            if not rest.startswith("Δ"):  # an earlier season's value
                fmt[c] = base
                continue
            fmt[c] = ((lambda v: _signed(lambda x: f"{x:.1f}%", v)) if mode == "pct"
                      else (lambda v, b=base: _signed(b, v)))
            pct = df.get(f"_pct {stat} {rest.split(' ', 1)[1]}")
            if pct is not None and stat not in PLAYER_COMPARE_STYLE:
                colors[c] = [_change_color(p, stat in lower) for p in pct]
    styled = shown.style.format(fmt)
    for c, cc in colors.items():
        styled = styled.apply(lambda _col, cc=cc: cc, subset=[c])
    return styled.set_properties(**{"text-align": "center"})

# ---------- Matchup ----------
# The Matchup page's tables are drawn as text: each value carries its place
# ("+0.04 (10th)"), colored by percentile like the season tables, and the
# Δ / Edge cell is tinted in the hue of the team with the edge. One hue per
# side of the game, the replay charts' fallbacks: they show on both themes
# and never look alike, as two teams' own colors can (two navies).
MATCHUP_TINTS = ("#ff7f0e", "#1f77b4")  # away, home


def _tint(color: str | None, edge: float) -> str:
    """A background in `color`, stronger with the `edge` (percentile
    points), light enough for either theme's text."""
    h = hex_or_none(color)
    if h is None or len(h) != 7 or pd.isna(edge) or abs(edge) < EDGE_EVEN:
        return ""
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    return f"background-color: rgba({r}, {g}, {b}, {0.15 + 0.45 * min(abs(edge) / 100, 1.0):.2f})"


def _ranked(stat: str, v, place: str) -> str:
    s = _season_format(stat)(v)
    return f"{s} ({place})" if place and s != "—" else s


def _delta_format(stat: str, v) -> str:
    """A difference in `stat`'s units, signed: rates in points of percent."""
    if pd.isna(v):
        return "—"
    if stat in _RATE_ROWS or (stat.endswith("%") and stat not in LINE_COUNT_ROWS):
        s = f"{v:+.1%}"
    else:
        s = f"{v:+.2f}" if stat in _EPA_ROWS or stat == "RYOE/att" else f"{v:+.1f}"
    return s.lstrip("+-") if float(s.rstrip("%")) == 0 else s  # no "-0.0"


def _centered(styled):
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


def style_head_to_head(df: pd.DataFrame, away: str, home: str, tints: dict):
    """A `replay_core.head_to_head` table: each team's value and place,
    colored by its percentile among the season's teams, and Δ (away − home)
    tinted in the hue (`tints`, team → color) of the team that ranks
    better (none for style stats or a gap under `EDGE_EVEN`)."""
    shown = pd.DataFrame({
        away: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Away"], df["Away rank"])],
        home: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Home"], df["Home rank"])],
        "Δ": [_delta_format(s, v) for s, v in zip(df.index, df["Δ"])],
    }, index=df.index)
    gap = df["_away_pct"] - df["_home_pct"]

    def _colors(col):
        if col.name == "Δ":
            return [_tint(tints.get(away if g > 0 else home), g) for g in gap]
        return [percentile_color(p) for p in df["_away_pct" if col.name == away else "_home_pct"]]

    return _centered(shown.style.apply(_colors))


def style_matchup_table(df: pd.DataFrame, offense: str, defense: str, tints: dict):
    """A `replay_core.matchup_table`: the offense's value and what the
    defense allowed, each with its place and colored by its percentile,
    Edge ("KC 25": who ranks better, by how many percentile points) tinted
    in that team's hue (`tints`), and Proj. (and w/ lineup, blank for the
    stats it doesn't adjust) and League as plain values."""
    off_col, def_col = f"{offense} offense", f"{defense} defense"
    shown = pd.DataFrame({
        off_col: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Offense"], df["Off rank"])],
        def_col: [_ranked(s, v, p) for s, v, p in zip(df.index, df["Defense"], df["Def rank"])],
        "Edge": [edge_label(e, offense, defense) for e in df["Edge"]],
        "Proj.": [_season_format(s)(v) for s, v in zip(df.index, df["Proj."])],
        **({"w/ lineup": ["" if pd.isna(v) else _season_format(s)(v)
                          for s, v in zip(df.index, df["w/ lineup"])]} if "w/ lineup" in df else {}),
        "League": [_season_format(s)(v) for s, v in zip(df.index, df["League"])],
    }, index=df.index)

    def _colors(col):
        if col.name == off_col:
            return [percentile_color(p) for p in df["_off_pct"]]
        if col.name == def_col:
            return [percentile_color(p) for p in df["_def_pct"]]
        if col.name == "Edge":
            return [_tint(tints.get(offense if e > 0 else defense), e) for e in df["Edge"]]
        return [""] * len(col)

    return _centered(shown.style.apply(_colors))


# ---------- Projected spreads ----------
# Points at which a spread cell's color is at its strongest: a game's spread and
# its parts, and the any-two-teams grid (best at home against worst: 15–20).
SPREAD_FULL, SPREAD_GRID_FULL = 10.0, 16.0


def spread_text(mu: float, home: str, away: str, decimals: int = 1) -> str:
    """"49ers by 17.3" from the home team's expected margin; "Even" where it
    rounds to nothing."""
    if pd.isna(mu):
        return ""
    v = f"{abs(mu):.{decimals}f}"
    return "Even" if float(v) == 0 else f"{home if mu > 0 else away} by {v}"


def _spread_tint(mu: float, full: float = SPREAD_FULL) -> str:
    """A spread cell: the home team's hue when it's ahead, else the away
    team's (MATCHUP_TINTS), stronger with the points up to `full`;
    translucent, so it reads on either theme."""
    if pd.isna(mu) or abs(mu) < 0.05:
        return ""
    r, g, b = _hex_rgb(MATCHUP_TINTS[1 if mu > 0 else 0])
    return f"background-color: rgba({r}, {g}, {b}, {0.08 + 0.62 * min(abs(mu) / full, 1.0):.2f})"


def style_spread_board(games: pd.DataFrame, parts: list[str], picked: str | None = None):
    """A week's projected spreads as a heat map: a game per row, its
    projected margin and betting line, then what the projection is made of
    (`parts`), each cell naming the team it favors and by how many points
    ("SF 9.1"), tinted in the home (blue) or away (orange) hue. `picked` (a
    game_id) is in bold."""
    g = games.reset_index(drop=True)
    cols = {"Proj.": "mu", "Line": "line", **{p: p for p in parts}}

    def cell(v, h, a):
        return "" if pd.isna(v) else "Even" if round(abs(v), 1) == 0 else f"{h if v > 0 else a} {abs(v):.1f}"

    shown = pd.DataFrame({
        "Game": [f"{a} @ {h}" + (" (N)" if n else "") for a, h, n in zip(g["away"], g["home"], g["neutral"])],
        **{c: [cell(v, h, a) for v, h, a in zip(g[k], g["home"], g["away"])] for c, k in cols.items()},
    })
    shown.insert(3, "Win %", [f"{h if p >= 0.5 else a} {max(p, 1 - p):.0%}"
                              for p, h, a in zip(g["p_home"], g["home"], g["away"])])
    bold = ["font-weight: bold" if i == picked else "" for i in g["game_id"]]

    def _colors(col):
        tints = [_spread_tint(v) for v in g[cols[col.name]]] if col.name in cols else [""] * len(g)
        return [f"{t}; {b}".strip("; ") for t, b in zip(tints, bold)]

    return _centered(shown.style.apply(_colors))


def style_spread_grid(pairs: pd.DataFrame, hfa: float):
    """Any two teams as a heat map: the row team at home against the column
    team, by how many whole points it's favored (negative: the visitor is),
    strongest teams first."""
    v = pairs + hfa
    for t in v.index:
        v.loc[t, t] = np.nan
    styled = v.style.format(lambda x: "" if pd.isna(x) else "0" if round(x) == 0 else f"{x:+.0f}".replace("-", "−"))
    return _centered(smap(styled, _spread_tint, full=SPREAD_GRID_FULL))


def spread_parts_html(parts: pd.Series, home: str, away: str) -> str:
    """What one game's projected spread is made of: a chip per part,
    biggest first, in the heat map's colors."""
    chips = "".join(
        f"<span style='display:inline-block;padding:0.2rem 0.6rem;margin:0 0.35rem 0.35rem 0;border-radius:0.3rem;"
        f"white-space:nowrap;{_spread_tint(v) or 'border:1px solid rgba(128,128,128,0.4)'}'>"
        f"{escape(p)}: <b>{escape(spread_text(v, home, away).replace(' by ', ' '))}</b></span>"
        for p, v in parts.reindex(parts.abs().sort_values(ascending=False).index).items() if abs(v) >= 0.05)
    return f"<div>{chips}</div>"


def style_spread_check(rows: dict[str, dict], head: str):
    """tools/validate_spread.py's scores, a row each: the average miss in
    points, the share of games within a touchdown and of winners picked
    (and the betting line's, in the by-season rows)."""
    cols = {"games": ("Games", "{:,.0f}"), "MAE": ("Avg miss", "{:.1f}"), "line MAE": ("Line's", "{:.1f}"),
            "within 7": ("Within 7 pts", "{:.0%}"), "picked": ("Winners", "{:.1%}"), "line picked": ("Line's winners", "{:.1%}")}
    d = pd.DataFrame(rows).T
    shown = {k: v for k, v in cols.items() if k in d.columns}
    d = d[list(shown)].rename(columns={k: n for k, (n, _) in shown.items()}).rename_axis(head).reset_index()
    return _centered(d.style.format({n: f for n, f in shown.values()}))


def style_situational_matchup(df: pd.DataFrame, offense: str, defense: str, tints: dict,
                              metrics: tuple[str, ...] = ("Pass SR%", "Rush SR%")):
    """A `replay_core.situational_matchup`: per metric the offense's value
    ("O") and what the defense allowed ("D"), each with its plays in
    brackets and colored by percentile, then the edge as in
    `style_matchup_table` ("—": too few plays for one). Success rates are
    shown as "45%", EPA/play as "+0.12"."""
    shown, colors_by_col = {}, {}
    for m in metrics:
        kind = "Run" if m.startswith("Rush") else "Pass"
        fmt = "{:+.2f}" if "EPA" in m else "{:.0f}%"
        for side, team in (("O", offense), ("D", defense)):
            col = f"{kind} {side}"
            shown[col] = ["—" if pd.isna(v) else f"{fmt.format(v)} ({int(n)})"
                          for v, n in zip(df[f"{m} {side}"], df[f"_{m} {side} n"])]
            colors_by_col[col] = [percentile_color(p) for p in df[f"_{m} {side} pct"]]
        edges = df[f"{m} edge"]
        shown[f"{kind} edge"] = [edge_label(e, offense, defense) or "—" for e in edges]
        colors_by_col[f"{kind} edge"] = [_tint(tints.get(offense if e > 0 else defense), e)
                                         for e in edges]
    shown = pd.DataFrame(shown, index=df.index)
    styled = shown.style.apply(lambda col: colors_by_col[col.name])
    subtotals = [lbl for lbl, _, _ in SR_SUBTOTALS if lbl in shown.index]
    if subtotals:
        styled = styled.set_properties(subset=pd.IndexSlice[subtotals, :], **{"font-weight": "bold"})
    return _centered(styled)


# ---------- Availability ----------
# Game statuses, most serious first, as translucent tints (the page's own text
# color stays readable on both themes) and as badges for a player's name.
STATUS_TINTS = {"Out": "rgba(190, 35, 55, 0.38)", "Doubtful": "rgba(253, 126, 20, 0.38)",
                "Questionable": "rgba(255, 193, 7, 0.38)"}
STATUS_BADGES = {"Out": "🔴 Out", "Doubtful": "🟠 Doubtful", "Questionable": "🟡 Questionable"}


def status_badge(status: str | None) -> str:
    return STATUS_BADGES.get(status, "")


def style_injury_report(df: pd.DataFrame):
    """A `replay_core.injury_report` without its helper columns (Unit,
    `_share`, gsis_id), the Status cell tinted by how serious it is."""
    shown = df.drop(columns=[c for c in df.columns if c.startswith("_") or c in ("gsis_id", "Unit")])
    return _centered(shown.style.apply(
        lambda col: [f"background-color: {STATUS_TINTS[v]}" if v in STATUS_TINTS else "" for v in col],
        subset=["Status"]))


def style_availability_summary(df: pd.DataFrame):
    """A `replay_core.availability_summary` table: Snaps out to one decimal."""
    return _centered(df.style.format({"Snaps out": "{:.1f}"}))


_LOSS, _GAIN = (190, 35, 55), (25, 135, 60)


def _change_tint(v: float) -> str:
    """Red for players fewer than the season numbers had, green for more,
    stronger up to one full-time player."""
    if pd.isna(v) or abs(v) < 0.05:
        return ""
    r, g, b = _LOSS if v < 0 else _GAIN
    return f"background-color: rgba({r}, {g}, {b}, {0.12 + 0.33 * min(abs(v), 1.0):.2f})"


def style_lineup_groups(groups: pd.Series):
    """A `replay_core.lineup_groups` as a one-row table: each group's net
    change in full-time players, signed and tinted."""
    df = groups.to_frame().T
    return _centered(smap(df.style.format(lambda v: "0.0" if abs(v) < 0.05 else f"{v:+.1f}"),
                          _change_tint))


def style_lineup_change(df: pd.DataFrame):
    """A `replay_core.lineup_change` table: Was and Now as shares, Change
    signed and tinted (without the Unit column)."""
    shown = df.drop(columns=[c for c in ("Unit",) if c in df.columns])
    return _centered(smap(shown.style.format({"Was": "{:.0%}", "Now": "{:.0%}", "Change": "{:+.2f}"}),
                          _change_tint, subset=["Change"]))


def style_snap_table(df: pd.DataFrame, phase: str):
    """One phase ("Off", "Def" or "ST", `replay_core.SNAP_PHASES`) of a
    `replay_core.team_snaps` table: the players who took a snap in it, most
    first, with snaps as a count and the share as a percent (both text, so
    no column falls back to a raw float)."""
    share = f"{phase} %"
    shown = df[df[phase] > 0].sort_values([phase, "Player"], ascending=[False, True], kind="stable")
    shown = pd.DataFrame({"Player": shown["Player"], "Pos": shown["Pos"], "G": shown["G"],
                          "Snaps": shown[phase].map(lambda v: f"{int(v):,}"),
                          "%": shown[share].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")})
    return _centered(shown.style)


def style_weekly_snaps(df: pd.DataFrame):
    """A `replay_core.weekly_snaps` table: each share as a percent, shaded
    green with it, blank in a week the player took no snap in that phase."""
    pcts = [c for c in df.columns if c.startswith("Wk ") or c == "Total"]

    def _shade(v):
        if pd.isna(v):
            return ""
        return f"background-color: rgba({_GAIN[0]}, {_GAIN[1]}, {_GAIN[2]}, {0.1 + 0.5 * min(v, 1.0):.2f})"

    styled = df.style.format(lambda v: "" if pd.isna(v) else f"{v:.0%}", subset=pcts)
    return _centered(smap(styled, _shade, subset=pcts))


# ---------- Drives ----------
_FIELD_GREEN = "#2f7a3b"
_FIELD_GREEN_ALT = "#2a6f35"


# ---------- Tendencies ----------
# EPA/play on the percentile tables' red → white → green, white at 0.
_EPA_SCALE = [[0.0, "#be2337"], [0.5, "#ffffff"], [1.0, "#19873c"]]
_EPA_RANGE = 0.8  # ± EPA/play at the scale's ends
# The Tendencies charts' text: the app's font (Inter, .streamlit/config.toml)
# and larger than Plotly's 12px default, which read small and thin on a phone.
_TEND_FONT = dict(family="Inter, 'Source Sans Pro', sans-serif", size=14)
_TEND_CELL_FONT = dict(family=_TEND_FONT["family"], size=15)


def _vs_league(base: pd.DataFrame | None, key) -> tuple[float, float]:
    """(league share, league EPA/play) for `key`, NaN without a baseline."""
    if base is None or key not in base.index:
        return float("nan"), float("nan")
    return base.at[key, "Share"], base.at[key, "EPA/play"]


def run_tendency_figure(runs: pd.DataFrame, base: pd.DataFrame | None = None) -> go.Figure:
    """One bar per gap (or side), left to right as the offense sees it: height
    is the share of runs, color EPA/play, the dash the league's share. Each
    label carries the runs there and their yards per carry."""
    league = [_vs_league(base, k) for k in runs.index]
    share = runs["Share"].fillna(0) * 100
    fig = go.Figure(go.Bar(
        x=list(runs.index), y=share,
        marker=dict(color=runs["EPA/play"].fillna(0), colorscale=_EPA_SCALE,
                    cmin=-_EPA_RANGE, cmax=_EPA_RANGE,
                    line=dict(color="rgba(128,128,128,0.6)", width=1)),
        customdata=[[r["Plays"], r["Yds/Play"], r["SR%"], r["EPA/play"], ls * 100, le]
                    for (_, r), (ls, le) in zip(runs.iterrows(), league)],
        hovertemplate=("<b>%{x}</b><br>%{customdata[0]} runs · %{y:.0f}% of runs "
                       "(league %{customdata[4]:.0f}%)<br>%{customdata[1]:.1f} yds/carry · "
                       "SR %{customdata[2]:.0%}<br>EPA/play %{customdata[3]:+.2f} "
                       "(league %{customdata[5]:+.2f})<extra></extra>"),
    ))
    for i, (ls, _) in enumerate(league):
        if pd.notna(ls):
            fig.add_shape(type="line", x0=i - 0.45, x1=i + 0.45, y0=ls * 100, y1=ls * 100,
                          line=dict(width=2, color="rgba(128,128,128,0.9)"))
    top = max([*share, *[ls * 100 for ls, _ in league if pd.notna(ls)], 10])
    fig.update_layout(
        height=260, margin=dict(l=10, r=10, t=10, b=10), showlegend=False, bargap=0.15,
        font=_TEND_FONT,
        xaxis=dict(fixedrange=True, tickangle=0, tickvals=list(runs.index), tickfont=_TEND_FONT,
                   automargin=True,
                   # carries and yds/carry on lines of their own, so seven
                   # gaps' labels don't run together at phone width
                   ticktext=[f"{k}<br><b>{n}</b>" + (f"<br>{y:.1f}" if n else "<br> ")
                             for k, n, y in zip(runs.index, runs["Plays"], runs["Yds/Play"])]),
        yaxis=dict(range=[0, top * 1.15], ticksuffix="%", fixedrange=True, showgrid=False,
                   automargin=True),
    )
    return fig


# The players chart's neutral color scale, for metrics that aren't good or bad.
_STYLE_SCALE = "Viridis"
# Names drawn on the players chart at most (the rest show on hover).
SCATTER_MAX_LABELS = 30


def _metric_text(col: str, v) -> str:
    """A players chart value as the leaderboard writes it."""
    if pd.isna(v):
        return "—"
    fmt = _PLAYER_FORMATS.get(col)
    if fmt:
        return fmt.format(v)
    return f"{v:,.0f}" if float(v).is_integer() else f"{v:,.2f}"


def player_scatter_figure(df: pd.DataFrame, x: str, y: str, color: str | None = None,
                          size: str | None = None, labels: dict | None = None,
                          glossary: dict | None = None, label_by: str | None = None,
                          max_labels: int = SCATTER_MAX_LABELS, name_col: str = "Player",
                          sub_col: str | None = "Team", higher: set | None = None,
                          lower: set | None = None, fmt=None, pct: set = frozenset(),
                          reverse: set = frozenset()) -> go.Figure:
    """A leaderboard's players as a scatter of any two of its columns, with a
    third as the color and a fourth as the size (None for neither). Dotted
    lines mark the plotted players' medians. Colors run red → green where
    higher is better (`SCATTER_HIGHER_IS_BETTER`), reversed where lower is
    (`SCATTER_LOWER_IS_BETTER`), and on a neutral scale for style and volume;
    sizes run from the smallest value to the largest. `labels` renames
    columns on the axes and hover ("EPA/play (adj.)"); `glossary` (column →
    description) spells out the axis titles. With more than `max_labels`
    players only the ones highest in `label_by` (their volume) are named, so
    the names stay readable; the rest show on hover. Fixed axes, no drag, so
    a swipe over it scrolls the page. The Teams tab reuses it for teams:
    `name_col` labels the points, `sub_col` follows the name on hover,
    `higher` / `lower` replace the players' good-direction sets, `fmt(col, v)`
    writes a value, `pct` columns (0–1 rates) get percent axes and `reverse`
    columns (lower is better) axes that run backwards, saying so."""
    labels, glossary = labels or {}, glossary or {}
    higher = SCATTER_HIGHER_IS_BETTER if higher is None else higher
    lower = SCATTER_LOWER_IS_BETTER if lower is None else lower
    fmt = fmt or _metric_text
    name = lambda c: labels.get(c, c)
    title = lambda c: (name(c) + (f" · {glossary[c].split(' (')[0]}" if c in glossary else "")
                       + (" · lower is better" if c in reverse else ""))
    cols = [c for c in dict.fromkeys([x, y, color, size]) if c]
    d = df.dropna(subset=cols)
    marker = dict(line=dict(color="rgba(80,80,80,0.8)", width=1), opacity=0.9)
    if size:
        v = d[size].astype(float)
        marker["size"] = (8 + 20 * (v - v.min()) / (v.max() - v.min())) if v.max() > v.min() else 14
    else:
        marker["size"] = 12
    if color:
        v = d[color].astype(float)
        if color in higher or color in lower:
            scale = _EPA_SCALE if color in higher else _EPA_SCALE[::-1]
            if color in lower:
                scale = [[1 - p, c] for p, c in scale]
            half = max(float((v - v.median()).abs().max()), 1e-9)
            marker.update(cmin=float(v.median()) - half, cmax=float(v.median()) + half)
        else:
            scale = _STYLE_SCALE
        marker.update(color=v, colorscale=scale, colorbar=dict(
            title=dict(text=name(color), side="top"), orientation="h", x=0.5, xanchor="center",
            y=-0.18, yanchor="top", thickness=8, len=0.5))
    else:
        marker["color"] = "rgba(0,150,136,0.8)"
    hover = []
    for _, r in d.iterrows():
        head = f"<b>{r[name_col]}</b>" + (f" · {r[sub_col]}" if sub_col else "")
        lines = [head]  # hover names everyone
        lines += [f"{name(c)} {fmt(c, r[c])}" for c in cols]
        hover.append("<br>".join(lines))
    names = d[name_col]
    if label_by in d.columns and len(d) > max_labels:
        top = d[label_by].astype(float).rank(method="first", ascending=False) <= max_labels
        names = names.where(top, "")
    fig = go.Figure(go.Scatter(
        x=d[x], y=d[y], mode="markers+text", text=names, textposition="top center",
        textfont=dict(size=10), cliponaxis=False, marker=marker, hovertext=hover,
        hovertemplate="%{hovertext}<extra></extra>", showlegend=False))
    for med, axis in [(d[x].median(), "x"), (d[y].median(), "y")]:
        if pd.notna(med):
            line = dict(dash="dot", color="rgba(128,128,128,0.6)", width=1)
            (fig.add_vline if axis == "x" else fig.add_hline)(med, line=line)
    fig.update_layout(
        height=540, margin=dict(l=50, r=20, t=20, b=110 if color else 50), dragmode=False,
        xaxis=dict(title=title(x), fixedrange=True, zeroline=False,
                   autorange="reversed" if x in reverse else True,
                   **({"tickformat": ".0%"} if x in pct else
                      {"ticksuffix": "%" if x.endswith("%") else ""})),
        yaxis=dict(title=title(y), fixedrange=True, zeroline=False,
                   autorange="reversed" if y in reverse else True,
                   **({"tickformat": ".0%"} if y in pct else
                      {"ticksuffix": "%" if y.endswith("%") else ""})),
    )
    return fig


# The teams chart's metrics are both sides' season columns, "Offense · EPA/play"
# and "Defense · EPA/play": the season tables' side of each.
TEAM_SCATTER_SIDES = {"Offense": "posteam", "Defense": "defteam"}


def team_scatter_stat(col: str) -> tuple[str, str]:
    """A teams chart metric's side and its season table column."""
    side, _, stat = col.partition(" · ")
    return side, stat


def team_scatter_frame(offense: pd.DataFrame, defense: pd.DataFrame) -> pd.DataFrame:
    """The two season tables side by side for the teams chart, a row per team
    in either, each column named by its side (`team_scatter_stat`); only the
    numeric ones with values."""
    both = pd.concat([t.drop(columns="Games", errors="ignore").add_prefix(f"{side} · ")
                      for side, t in zip(TEAM_SCATTER_SIDES, (offense, defense))], axis=1)
    return both[[c for c in both.columns
                 if pd.api.types.is_numeric_dtype(both[c]) and both[c].notna().any()]]


def team_scatter_figure(df: pd.DataFrame, x: str, y: str, color: str | None, size: str | None,
                        labels: dict | None = None, names: dict | None = None) -> go.Figure:
    """The Teams tab's teams (rows of `team_scatter_frame`, indexed by
    abbreviation) as `player_scatter_figure` draws players: every team named
    by its abbreviation (its name on hover, `names`), the color green for
    good by its side's `season_lower_is_better`, volumes and the charting's
    calls (`SEASON_VOLUME`) on the neutral scale, values and rate axes as the
    table writes them. An axis where lower is better runs backwards, so up
    and right is good whichever sides are picked."""
    d = df.copy()
    d.insert(0, "Team", d.index)
    d.insert(1, "Name", [(names or {}).get(t, t) for t in d.index])
    lower_by_side = {side: season_lower_is_better(key) for side, key in TEAM_SCATTER_SIDES.items()}
    stat = {c: team_scatter_stat(c) for c in df.columns}
    rated = [c for c in df.columns if stat[c][1] not in SEASON_VOLUME]
    lower = {c for c in rated if stat[c][1] in lower_by_side[stat[c][0]]}
    pct = {c for c in df.columns if _season_format(stat[c][1])(0.5) == "50.0%"}
    return player_scatter_figure(
        d, x, y, color, size, labels, label_by="Offense · Plays", max_labels=40, name_col="Team",
        sub_col="Name", higher=set(rated) - lower, lower=lower, reverse=lower,
        fmt=lambda c, v: _season_format(stat[c][1])(v), pct=pct)


def pass_tendency_figure(passes: pd.DataFrame, base: pd.DataFrame | None = None) -> go.Figure:
    """Depth × side grid as the quarterback sees it, deepest row on top: each
    cell's color is EPA/play, its text attempts, share and completions."""
    depths = list(dict.fromkeys(passes.index.get_level_values(0)))
    sides = list(dict.fromkeys(passes.index.get_level_values(1)))
    z, text, custom = [], [], []
    for d in depths:
        zr, tr, cr = [], [], []
        for sd in sides:
            r = passes.loc[(d, sd)]
            ls, le = _vs_league(base, (d, sd))
            n = int(r["Plays"])
            zr.append(r["EPA/play"] if n else None)
            tr.append(f"<b>{n}</b> · {r['Share']:.0%}<br>{r['Cmp%'] * n:.0f}/{n} · {r['EPA/play']:+.2f}"
                      if n else "—")
            cr.append([n, r["Share"] * 100 if n else 0, r["Cmp%"], r["Yds/Play"], r["SR%"],
                       r["EPA/play"], f" · aDOT {r['aDOT']:.1f}" if pd.notna(r["aDOT"]) else "", ls * 100, le])
        z.append(zr), text.append(tr), custom.append(cr)
    fig = go.Figure(go.Heatmap(
        z=z, x=sides, y=depths, text=text, texttemplate="%{text}", textfont=_TEND_CELL_FONT,
        customdata=custom,
        colorscale=_EPA_SCALE, zmin=-_EPA_RANGE, zmax=_EPA_RANGE, showscale=False,
        xgap=3, ygap=3, hoverongaps=False,
        hovertemplate=("<b>%{y} %{x}</b><br>%{customdata[0]} att · %{customdata[1]:.0f}% of "
                       "passes (league %{customdata[7]:.0f}%)<br>Cmp %{customdata[2]:.0%} · "
                       "%{customdata[3]:.1f} yds/att%{customdata[6]}<br>"
                       "SR %{customdata[4]:.0%} · EPA/play %{customdata[5]:+.2f} "
                       "(league %{customdata[8]:+.2f})<extra></extra>"),
    ))
    fig.update_layout(
        height=60 + 80 * len(depths), margin=dict(l=10, r=10, t=10, b=10), font=_TEND_FONT,
        xaxis=dict(fixedrange=True, side="bottom", showgrid=False, tickfont=_TEND_FONT,
                   automargin=True),
        yaxis=dict(fixedrange=True, autorange="reversed", showgrid=False, tickfont=_TEND_FONT,
                   automargin=True),
    )
    return fig


# Momentum line: a trailing average over this many snaps, each capped at
# ±MOMENTUM_EPA_CAP EPA (the bars keep the real value).
MOMENTUM_WINDOW = 5
MOMENTUM_EPA_CAP = 3.0


def momentum_figure(plays: pd.DataFrame, home: str, away: str, colors: dict[str, str],
                    names: dict[str, str], x_cap: float) -> go.Figure:
    """Momentum: one panel per offense (away on top), sharing the time axis.

    `plays` are the revealed rows with `_el_min` (their play timeline
    position in minutes); the lines use the passes and runs. Each panel has a
    faint bar per snap's EPA,
    the trailing 5-snap EPA/play (each snap capped at ±3) as a line, a dotted line with the game's drive
    number where each of the team's drives starts, and a star at its
    touchdowns, a diamond at its field goals.
    Solid lines across both panels mark the ends of quarters up to `x_cap`."""
    from plotly.subplots import make_subplots

    teams = [away, home]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        subplot_titles=[f"{names.get(t, t)} offense" for t in teams])
    fig.update_annotations(font_size=12, x=0, xanchor="left")  # the panel titles
    y_lim = 2.0
    for row, team in enumerate(teams, start=1):
        color = colors.get(team) or ("#ff7f0e" if team == away else "#1f77b4")
        own = plays[plays["posteam"] == team]
        td = own[(own["pass_attempt"].fillna(0) == 1) | (own["rush_attempt"].fillna(0) == 1)]
        if td.empty:
            continue
        epa = td["epa"].astype(float).fillna(0)
        # The line is the snap and the 4 before it (trailing, so a point
        # never borrows from later plays or moves as more are revealed), each
        # snap capped at ±MOMENTUM_EPA_CAP so one long touchdown can't spike
        # it; snaps missing at kickoff count as 0, the league average.
        rolling = (epa.clip(-MOMENTUM_EPA_CAP, MOMENTUM_EPA_CAP)
                   .rolling(MOMENTUM_WINDOW, min_periods=1).sum() / MOMENTUM_WINDOW)
        drive = pd.to_numeric(td["drive"], errors="coerce") if "drive" in td.columns \
            else pd.Series(np.nan, index=td.index)
        qtr = td["qtr"] if "qtr" in td.columns else pd.Series(np.nan, index=td.index)
        hover = [
            f"{period_label(q) if pd.notna(q) else ''}"
            f"{f' · Drive {int(d)}' if pd.notna(d) else ''}"
            f"<br>Play EPA {e:+.2f}<br>Last-5 avg {r:+.2f}"
            for q, d, e, r in zip(qtr, drive, epa, rolling)
        ]
        fig.add_trace(go.Bar(
            x=td["_el_min"], y=epa.clip(-y_lim, y_lim), marker_color=color, opacity=0.3,
            width=0.25, hoverinfo="skip", showlegend=False,
        ), row=row, col=1)
        # The line breaks between drives, so it doesn't run through the
        # other team's possessions; the rolling window still spans drives.
        xs, ys, texts = [], [], []
        prev = None
        for x, y, t, d in zip(td["_el_min"], rolling, hover, drive):
            if prev is not None and d != prev:
                xs.append(None); ys.append(None); texts.append(None)
            xs.append(x); ys.append(y); texts.append(t)
            prev = d
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", line=dict(color=color, width=2.5),
            marker=dict(size=4, color=color), connectgaps=False,
            name=team, text=texts, hovertemplate="%{text}<extra>" + team + "</extra>",
            showlegend=False,
        ), row=row, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5, row=row, col=1)

        # Drive starts: the first snap of each of this team's drives.
        starts = td.assign(_drive=drive).dropna(subset=["_drive"]).groupby("_drive")["_el_min"].min()
        # A label is skipped when it would overlap the last one drawn (about
        # 6% of the axis is a label's width on a phone); the line stays, and
        # hovering the drive's plays names it.
        min_gap = 0.06 * x_cap
        last_label = None
        for d, x in starts.items():
            fig.add_vline(x=float(x), line_dash="dot", line_color="gray", line_width=1,
                          opacity=0.6, row=row, col=1)
            if last_label is not None and x - last_label < min_gap:
                continue
            last_label = x
            fig.add_annotation(x=float(x), y=y_lim, text=f"D{int(d)}", showarrow=False,
                               xanchor="left", yanchor="top", font=dict(size=9, color="gray"),
                               row=row, col=1)

        # This offense's touchdowns and field goals (defensive scores and
        # safeties aren't the offense's momentum, so they get no mark).
        td_mask = own["touchdown"].fillna(0) == 1
        if "td_team" in own.columns:
            td_mask &= own["td_team"] == team
        fg_mask = own["field_goal_result"] == "made"
        scored = own[td_mask | fg_mask]
        if not scored.empty:
            # Shape tells the score apart (no text, which piled up on a phone).
            is_td = td_mask[scored.index]
            s_drive = pd.to_numeric(scored["drive"], errors="coerce") if "drive" in scored.columns \
                else pd.Series(np.nan, index=scored.index)
            fig.add_trace(go.Scatter(
                x=scored["_el_min"], y=[-y_lim * 0.8] * len(scored), mode="markers",
                marker=dict(symbol=["star" if t else "diamond" for t in is_td],
                            size=[12 if t else 9 for t in is_td], color=color,
                            line=dict(color="white", width=1)),
                text=[f"{'Touchdown' if t else 'Field goal'}"
                      f"{f' · Drive {int(d)}' if pd.notna(d) else ''}"
                      for t, d in zip(is_td, s_drive)],
                hovertemplate="%{text}<extra>" + team + "</extra>", showlegend=False,
            ), row=row, col=1)
        fig.update_yaxes(range=[-y_lim, y_lim], tickvals=[-2, -1, 0, 1, 2], row=row, col=1)

    # Quarter ends (and OT period ends) already reached: a solid line across
    # both panels, labelled on the time axis.
    ends = [15.0 * k for k in range(1, int(x_cap // 15) + 1) if 15.0 * k < x_cap]
    for x in ends:
        fig.add_vline(x=x, line_color="gray", line_width=1.5, opacity=0.8, row="all", col=1)
    labels = ["Half" if x == 30 else f"End {period_label(int(x // 15))}" for x in ends]
    fig.update_xaxes(range=[0, x_cap], tickvals=ends, ticktext=labels,
                     tickfont_size=10)
    fig.update_xaxes(showticklabels=True, row=1, col=1)
    fig.update_layout(height=480, margin=dict(l=30, r=20, t=30, b=30), bargap=0,
                      hovermode="closest")
    return fig


def _hex_rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def _rgba(h: str, alpha: float) -> str:
    r, g, b = _hex_rgb(h)
    return f"rgba({r}, {g}, {b}, {alpha})"


def team_pair_colors(away: str, home: str, colors: dict[str, str]) -> tuple[str, str]:
    """(away, home) colors for a chart with both teams on it: their own,
    unless one is missing, the two are hard to tell apart (two navies) or
    one nearly disappears into the page background (black on the dark
    theme, white on the light one); then the charts' orange and blue
    (`MATCHUP_TINTS`)."""
    a, h = hex_or_none(colors.get(away)), hex_or_none(colors.get(home))
    if a is None or h is None or len(a) != 7 or len(h) != 7:
        return MATCHUP_TINTS
    try:
        bg = hex_or_none(_page_bg())
    except Exception:  # outside a Streamlit run
        bg = None
    dist = lambda x, y: float(np.linalg.norm(np.subtract(_hex_rgb(x), _hex_rgb(y))))
    if dist(a, h) < 100 or (bg and len(bg) == 7 and min(dist(a, bg), dist(h, bg)) < 70):
        return MATCHUP_TINTS
    return a, h


def _quarter_axis(fig: go.Figure, x_cap: float) -> None:
    """The time axis up to `x_cap` minutes, ticked and lined at the quarter
    (and overtime period) ends already reached: End Q1, Half, …"""
    ends = [15.0 * k for k in range(1, int(x_cap // 15) + 1) if 15.0 * k < x_cap]
    for x in ends:
        fig.add_vline(x=x, line_color="gray", line_width=1, opacity=0.6)
    fig.update_xaxes(range=[0, x_cap], tickvals=ends, tickfont_size=10,
                     ticktext=["Half" if x == 30 else f"End {period_label(int(x // 15))}" for x in ends])


# The Total EPA chart's choices: which running total it draws.
EPA_FLOW_VIEWS = {"Total": "Total EPA", "Offense": "Off. EPA", "Special teams": "ST EPA",
                  "Penalties": "Penalty EPA"}
_ST_KINDS = {"kickoff": "Kickoff to", "punt": "Punt by", "field_goal": "Field goal by",
             "extra_point": "Extra point by"}


def epa_flow_figure(plays: pd.DataFrame, home: str, away: str, colors: dict[str, str],
                    names: dict[str, str], x_cap: float, part: str = "Total EPA") -> go.Figure:
    """Each team's running total of EPA (`replay_core.cumulative_epa`) as a
    step line over game time, one per team: Total EPA, or one of its parts
    (`EPA_FLOW_VIEWS`). `plays` are the revealed rows with `_el_min`; each
    line runs on to `x_cap` (the cursor) and no further. The legend carries
    each team's total so far."""
    ce = cumulative_epa(plays, [away, home])
    fig = go.Figure()
    label = {v: k for k, v in EPA_FLOW_VIEWS.items()}.get(part, part)
    for team, color in zip((away, home), team_pair_colors(away, home, colors)):
        d = ce[ce["team"] == team]
        if part != "Total EPA":
            d = d[d["part"] == part]
        rows = plays.loc[d.index]
        texts = []
        for (_, r), e, p, cum in zip(rows.iterrows(), d["epa"], d["part"], d[part]):
            when = (f"{period_label(r['qtr'])} {r['time'] if pd.notna(r['time']) else ''}".strip()
                    if pd.notna(r["qtr"]) else "")
            if p == "Off. EPA":
                kind = "Pass" if r["pass_attempt"] == 1 else "Run"
            elif p == "ST EPA":
                kind = f"{_ST_KINDS.get(r['play_type'], 'Kick')} {r['posteam']}"
            else:
                kind = f"Penalty, {r['posteam']} ball"
            texts.append(f"{when} · {kind}<br>Play {e:+.2f} · {label} {cum:+.1f}")
        last = float(d[part].iloc[-1]) if len(d) else 0.0
        xs = [0.0, *rows["_el_min"].astype(float), x_cap]
        ys = [0.0, *d[part].astype(float), last]
        texts = ["Kickoff", *texts, f"Now · {label} {last:+.1f}"]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines+markers", line=dict(color=color, width=2.5, shape="hv"),
            marker=dict(size=4, color=color), name=f"{names.get(team, team)} {last:+.1f}",
            text=texts, hovertemplate="%{text}<extra>" + team + "</extra>",
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    _quarter_axis(fig, x_cap)
    fig.update_yaxes(title_text=label, zeroline=False)
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title_text=""))
    return fig


def wp_area_figure(wp: pd.DataFrame, home: str, away: str, colors: dict[str, str],
                   x_cap: float, crossings: list[float] = ()) -> go.Figure:
    """Win probability as an area: the home team's chance as a line, the
    area between it and 50% filled in the color of the team that's ahead
    (home above, away below). `wp` has `elapsed` (minutes on the play
    timeline), `home_wp` and, for the hover, `qtr` and `time`. `crossings`
    (`replay_core.wp_crossings`) get a dashed line each."""
    a_c, h_c = team_pair_colors(away, home, colors)
    x = wp["elapsed"].to_numpy(dtype=float)
    y = wp["home_wp"].to_numpy(dtype=float)
    # The fill is split at 50%: where the line crosses it between two plays,
    # the crossing point is added so neither color spills past it.
    fx, fy = [], []
    for i in range(len(x)):
        if i and (y[i - 1] - 0.5) * (y[i] - 0.5) < 0:
            fx.append(x[i - 1] + (x[i] - x[i - 1]) * (0.5 - y[i - 1]) / (y[i] - y[i - 1]))
            fy.append(0.5)
        fx.append(x[i]); fy.append(y[i])
    fy = np.asarray(fy)
    fig = go.Figure()
    for side, color in ((np.maximum(fy, 0.5), h_c), (np.minimum(fy, 0.5), a_c)):
        fig.add_trace(go.Scatter(x=fx, y=[0.5] * len(fx), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=fx, y=side, mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_rgba(color, 0.45), hoverinfo="skip", showlegend=False))
    when = [f"{period_label(q)} {t if pd.notna(t) else ''}".strip() if pd.notna(q) else ""
            for q, t in zip(wp["qtr"], wp["time"])]
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines", line=dict(color="#8c8c8c", width=2), showlegend=False,
        text=[f"{w}<br>{home} {p:.0%} · {away} {1 - p:.0%}" for w, p in zip(when, y)],
        hovertemplate="%{text}<extra></extra>",
    ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
    for cx in crossings:
        fig.add_vline(x=cx, line_dash="dash", line_color="gray", opacity=0.5)
    _quarter_axis(fig, x_cap)
    # The y-axis reads as each team's chance: 100% at its own edge.
    fig.update_yaxes(range=[0, 1], tickvals=[0, 0.25, 0.5, 0.75, 1],
                     ticktext=["100%", "75%", "50%", "75%", "100%"])
    for team, color, yy, anchor in ((home, h_c, 0.97, "top"), (away, a_c, 0.03, "bottom")):
        fig.add_annotation(x=0, y=yy, xref="paper", text=f"<b>{escape(team)}</b>", showarrow=False,
                           xanchor="left", yanchor=anchor, font=dict(color=color, size=13))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), hovermode="closest")
    return fig


def drive_field_figure(spots: pd.DataFrame, home: str, away: str,
                       colors: dict[str, str], logos: dict[str, str],
                       nicknames: dict[str, str]) -> go.Figure:
    """Football field with one arrow per drive, latest drive on top.

    x is measured from the home team's goal line: the home team defends the
    left end zone and drives left → right; the away team drives right → left."""
    n = len(spots)
    fig = go.Figure()

    # Field: alternating 5-yard stripes, yard lines, end zones in team colors.
    shapes = []
    for i, x0 in enumerate(range(0, 100, 5)):
        shapes.append(dict(type="rect", x0=x0, x1=x0 + 5, y0=0, y1=1, yref="paper",
                           fillcolor=_FIELD_GREEN if i % 2 == 0 else _FIELD_GREEN_ALT,
                           line_width=0, layer="below"))
    for team, x0, x1 in [(home, -10, 0), (away, 100, 110)]:
        shapes.append(dict(type="rect", x0=x0, x1=x1, y0=0, y1=1, yref="paper",
                           fillcolor=colors.get(team, "#555555"),
                           line=dict(color="white", width=2), layer="below"))
    for x in range(5, 100, 5):
        shapes.append(dict(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper",
                           line=dict(color="rgba(255,255,255,%s)" % (0.7 if x % 10 == 0 else 0.3),
                                     width=2 if x == 50 else 1),
                           layer="below"))
    shapes.append(dict(type="rect", x0=-10, x1=110, y0=0, y1=1, yref="paper",
                       line=dict(color="white", width=2), layer="below"))

    # End zone branding: logo top and bottom, nickname written along the zone.
    images, annotations = [], []
    for team, xc, angle in [(home, -5, -90), (away, 105, 90)]:
        logo = logos.get(team)
        if logo:
            for yc in (0.86, 0.14):
                images.append(dict(source=logo, xref="x", yref="paper", x=xc, y=yc,
                                   sizex=8, sizey=0.2, xanchor="center", yanchor="middle",
                                   sizing="contain", layer="above"))
        annotations.append(dict(
            x=xc, y=0.5, xref="x", yref="paper", showarrow=False, textangle=angle,
            text=f"<b>{nicknames.get(team, team).upper()}</b>",
            font=dict(color="white", size=12), xanchor="center", yanchor="middle"))

    # Each drive is a bar of per-play segments coloured by play category, with
    # a tick at every snap so plays that gained nothing still show. Traces are
    # batched per category (None breaks the line between segments).
    seg_xy = {c: ([], []) for c in PLAY_CATS}
    snaps = {c: ([], [], []) for c in PLAY_CATS}
    ends = []
    for i, d in enumerate(spots.itertuples(index=False)):
        is_home = d.team == home
        to_x = (lambda y: 100 - y) if is_home else (lambda y: y)
        x0, x1 = to_x(d.start), to_x(d.end)
        # White underlay so the bar reads against the turf. It spans every
        # segment, since a loss can carry the ball behind the drive's start.
        span = [x0, x1] + [to_x(sg[k]) for sg in d.segments for k in ("from", "to")]
        fig.add_trace(go.Scatter(x=[min(span), max(span)], y=[i, i], mode="lines",
                                 line=dict(color="white", width=8),
                                 hoverinfo="skip", showlegend=False))
        for sgm in d.segments:
            xs, ys = seg_xy[sgm["cat"]]
            xs += [to_x(sgm["from"]), to_x(sgm["to"]), None]
            ys += [i, i, None]
            sx, sy, tx = snaps[sgm["cat"]]
            sx.append(to_x(sgm["from"]))
            sy.append(i)
            tx.append(sgm["hover"])
        ends.append((i, d, x0, x1, colors.get(d.team, "#1f77b4" if is_home else "#ff7f0e")))

    for cat, (label, color) in PLAY_CATS.items():
        xs, ys = seg_xy[cat]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=label, legendgroup=cat,
                                 line=dict(color=color, width=5), hoverinfo="skip"))
    for cat, (label, color) in PLAY_CATS.items():
        sx, sy, tx = snaps[cat]
        fig.add_trace(go.Scatter(
            x=sx, y=sy, mode="markers", name=label, legendgroup=cat, showlegend=False,
            marker=dict(symbol="line-ns", size=13, line=dict(color=color, width=3)),
            hovertext=tx, hovertemplate="%{hovertext}<extra></extra>"))

    for i, d, x0, x1, color in ends:
        hover = (f"<b>Drive {d.drive} · {d.team}</b>"
                 + (f" · Q{d.qtr}" if d.qtr else "")
                 + f"<br>{yl_label(d.start)} → {yl_label(d.end)}"
                 + f"<br>{d.plays} plays, {d.yards} yds, {fmt_top(d.top)}"
                 + f"<br>{d.outcome}")
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[i, i], mode="markers",
            marker=dict(symbol=["circle", "triangle-right" if x1 >= x0 else "triangle-left"],
                        size=[9, 13], color=color, line=dict(color="white", width=1.5)),
            hovertemplate=hover + "<extra></extra>", showlegend=False))
        annotations.append(dict(
            x=1.0, y=i, xref="paper", yref="y", xanchor="left", showarrow=False,
            text=f" {d.outcome}", font=dict(size=11)))

    tick = list(range(10, 100, 10))
    fig.update_layout(
        shapes=shapes, images=images, annotations=annotations,
        height=max(330, 100 + 26 * n),
        margin=dict(l=10, r=85, t=30, b=40),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=0, yanchor="top",
                    itemclick="toggle", itemdoubleclick="toggleothers"),
        plot_bgcolor=_FIELD_GREEN,
        hoverlabel=dict(align="left"),
        xaxis=dict(range=[-10, 110], tickvals=tick,
                   ticktext=[str(50 - abs(50 - t)) for t in tick],
                   side="top", showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[-0.7, n - 0.3], tickvals=list(range(n)),
                   ticktext=[f"Q{d.qtr} {d.team}" if d.qtr else d.team
                             for d in spots.itertuples(index=False)],
                   showgrid=False, zeroline=False, fixedrange=True),
    )
    return fig

def style_drive_chart(df: pd.DataFrame):
    def _outcome_color(val):
        if val == "TD":
            return "background-color: #d4edda; color: #155724; font-weight: bold"
        if val in ("Interception", "Fumble", "Downs", "Safety"):
            return "background-color: #f8d7da; color: #721c24"
        if val == "FG":
            return "background-color: #cce5ff; color: #004085"
        if val in ("FG Miss", "FG Blocked"):
            return "background-color: #fff3cd; color: #856404"
        if val == "Punt":
            return "background-color: #e2e3e5; color: #383d41"
        return ""
    styled = df.style
    if "Outcome" in df.columns:
        styled = smap(styled, _outcome_color, subset=["Outcome"])
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )

def style_scoring_timeline(df: pd.DataFrame):
    def _type_color(val):
        if val == "TD":
            return "background-color: #d4edda; color: #155724; font-weight: bold"
        if val == "FG":
            return "background-color: #cce5ff; color: #004085"
        if val == "Safety":
            return "background-color: #f8d7da; color: #721c24"
        if val in ("XP", "2PT"):
            return "background-color: #e2e3e5; color: #383d41"
        return ""

    styled = df.style
    if "Type" in df.columns:
        styled = smap(styled, _type_color, subset=["Type"])
    return (
        styled
        .set_properties(**{"text-align": "center"})
        .set_table_styles(
            [{"selector": "th", "props": [("text-align", "center"), ("font-weight", "bold")]}]
        )
    )


# ---------- Play tables ----------
def build_plays_df(raw: pd.DataFrame, hide_desc: bool, reverse: bool = True) -> pd.DataFrame:
    raw = raw.copy()
    raw["Type"] = raw.apply(play_type_label, axis=1)
    raw["D&D"] = raw.apply(down_distance, axis=1)
    raw["Success?"] = raw.apply(success_emoji, axis=1)
    raw["Q"] = raw["qtr"].apply(lambda x: str(int(x)) if pd.notna(x) else "")
    raw["Field"] = raw.apply(field_pos_label, axis=1)
    # On an empty frame apply() gives float columns, which .str rejects.
    labels = ["Type", "D&D", "Success?", "Field"]
    raw[labels] = raw[labels].astype(str)
    is_special = raw["play_type"].isin(["field_goal", "extra_point"])
    raw["_rz"] = (raw["yardline_100"].fillna(100) <= 20) & ~is_special
    # 4th-down attempts: the offense went for it (fakes included, as nflfastR
    # types them pass/run), not a punt, field goal or penalty-only snap.
    raw["_go4"] = (raw["down"] == 4) & raw["play_type"].isin(["pass", "run"])
    if hide_desc:
        cols_sel = ["Q", "time", "posteam", "Field", "_rz", "_go4", "Type", "D&D", "Success?", "yards_gained", "epa"]
        df = raw[cols_sel].copy()
        df.columns = ["Q", "Clock", "Off", "Field", "_rz", "_go4", "Type", "D&D", "Success?", "Yds", "EPA"]
    else:
        cols_sel = ["Q", "time", "posteam", "Field", "_rz", "_go4", "Type", "D&D", "Success?", "desc", "yards_gained", "epa"]
        df = raw[cols_sel].copy()
        df.columns = ["Q", "Clock", "Off", "Field", "_rz", "_go4", "Type", "D&D", "Success?", "Description", "Yds", "EPA"]
    df["Yds"] = pd.to_numeric(df["Yds"], errors="coerce").fillna(0).astype(int)
    df["EPA"] = pd.to_numeric(df["EPA"], errors="coerce").round(2)
    return df.iloc[::-1] if reverse else df

_PLAY_FLAGS = ["_rz", "_go4"]


def style_plays(df: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Cell styles for a play table: the row's colour from its down (4th-down
    attempt, then 3rd down), and the Field cell red inside the red zone.
    `flags` holds build_plays_df()'s _rz/_go4 columns, kept out of `df`
    because st.table shows every column it is given."""
    third = df["Type"].str.startswith("3rd")
    row_bg = pd.Series(
        np.select([flags["_go4"].astype(bool), third], ["#ffd0a6", "#ffeeba"], "#ffffff"),
        index=df.index)
    styles = pd.DataFrame(
        {c: "background-color: " + row_bg + "; color: #000000" for c in df.columns},
        index=df.index)
    if "Field" in styles.columns:
        styles.loc[flags["_rz"].astype(bool), "Field"] = (
            "background-color: #be2337; color: #ffffff")
    return styles


def _nowrap(v) -> str:
    """v with no line break opportunities: non-breaking spaces and hyphens, and
    word joiners around each dash ("ARI 20–10 NO")."""
    if pd.isna(v):
        return ""
    s = str(v).replace(" ", "\u00a0").replace("-", "\u2011")
    return s.replace("–", "\u2060–\u2060").replace("—", "\u2060—\u2060")


# The column that stays put while a wide table scrolls sideways on a phone.
PINNED_COL = "Player"
# Streamlit's page background, which the pinned cells need to hide the
# columns scrolling under them. Streamlit doesn't expose it to CSS, so it's
# read from .streamlit/config.toml's [theme.light] / [theme.dark], with
# Streamlit's defaults where those aren't set.
_PAGE_BG = {"light": "#ffffff", "dark": "#0e1117"}


def _page_bg() -> str:
    kind = st.context.theme.type if st.context.theme.type in _PAGE_BG else "light"
    try:
        configured = st.get_option(f"theme.{kind}.backgroundColor")
    except Exception:  # an older Streamlit without the per-mode sections
        configured = None
    return configured or st.get_option("theme.backgroundColor") or _PAGE_BG[kind]


def _pinned_props() -> list[tuple[str, str]]:
    """CSS that pins a column (header and cells) to the left edge, with an
    inset line as its border: a collapsed table border stays behind."""
    return [("position", "sticky"), ("left", "0"), ("z-index", "1"),
            ("background-color", _page_bg()),
            ("box-shadow", "inset -1px 0 0 rgba(128, 128, 128, 0.45)")]


# A draft prospect's name ("D.Lee · R2", replay_core.with_draft) is shaded
# amber, strongest for R1: one hue, apart from the tables' red/green
# percentiles and the teal accent. Opaque (blended over the page background),
# since the Player column is pinned and other columns scroll under it.
_DRAFT_TINT = (230, 160, 20)
_DRAFT_ALPHA = dict(zip(DRAFT_BADGES, (0.55, 0.38, 0.24, 0.12)))


def draft_note(season: int) -> str:
    """The captions' text for the draft tags (replay_core.draft_note) plus
    what the names' shading means (`_draft_shade`)."""
    return (f"{_draft_tags_note(season)} · the name is shaded amber, darker the earlier "
            "the projected round")


def _blend(rgb, alpha: float, bg: str) -> str:
    bg = bg.lstrip("#")
    base = [int(bg[i:i + 2], 16) for i in (0, 2, 4)] if len(bg) == 6 else [255, 255, 255]
    mixed = [round(alpha * c + (1 - alpha) * b) for c, b in zip(rgb, base)]
    return "#" + "".join(f"{c:02x}" for c in mixed)


def _draft_shade(v) -> str:
    if not isinstance(v, str) or " · " not in v:
        return ""
    alpha = _DRAFT_ALPHA.get(v.rsplit(" · ", 1)[1])
    # !important: the pinned column's own background (`#T_x .col0`) outranks
    # a cell's (`#T_x_row0_col0`).
    return f"background-color: {_blend(_DRAFT_TINT, alpha, _page_bg())} !important" if alpha else ""


def stat_table(table, hide_index: bool = False, pin: str | None = None,
               links: dict[str, list[str | None]] | None = None) -> None:
    """A table (DataFrame or Styler) as a static st.table: on a phone it
    scrolls with the page instead of catching swipes, its cells are tighter
    than st.dataframe's, and its columns can't be sorted or dragged. A
    Description column wraps, and the row labels stay at the left edge while
    the table scrolls sideways: the `pin` column, else a `PINNED_COL` column,
    else the index where it's shown (one level: Stat, Team, Situation; its
    header cell too). Only one, since each sticks at left 0. st.table drops white-space styles,
    so the other text columns ("ARI 3 — 0 NO", "OWN 26", "A.Davis-Gaither")
    are displayed with non-breaking spaces and hyphens to stay on one line.
    Only the display changes, so styles keyed on the values still match.
    `links`: text column → each row's URL (None: no link), written as
    Markdown, which st.table renders; they open in a new tab."""
    styled = table.style if isinstance(table, pd.DataFrame) else table
    df = styled.data
    text = [c for c in df.columns if c != "Description" and df[c].notna().any()
            and df[c].dropna().map(lambda v: isinstance(v, str)).all()]
    if text:
        styled = styled.format(_nowrap, subset=text)
    for c, urls in (links or {}).items():
        for i, url in zip(df.index, urls):
            if url:
                styled = styled.format(lambda v, url=url: f"[{_nowrap(v)}]({url})",
                                       subset=pd.IndexSlice[[i], [c]])
    if "Description" in df.columns:
        styled = styled.set_properties(
            subset=["Description"], **{"min-width": "260px", "text-align": "left"})
    if PINNED_COL in df.columns:  # draft prospects, shaded by projected round
        styled = smap(styled, _draft_shade, subset=[PINNED_COL])
    col = pin if pin in df.columns else PINNED_COL if PINNED_COL in df.columns else None
    if col is not None:
        styled = styled.set_table_styles(
            {col: [{"selector": "", "props": _pinned_props()}]}, overwrite=False)
    elif not hide_index and df.index.nlevels == 1:
        props = _pinned_props()
        styled = styled.set_table_styles(
            [{"selector": "th.row_heading", "props": props},
             {"selector": "th.blank", "props": props}], overwrite=False)
    st.table(styled, hide_index=hide_index)


def plays_table(df: pd.DataFrame) -> None:
    """A play table from build_plays_df(), as a static st.table: its columns
    can't be dragged out of order or sorted out of game order, and
    descriptions wrap to whatever height they need."""
    df = df.reset_index(drop=True)
    flags, shown = df[_PLAY_FLAGS], df.drop(columns=_PLAY_FLAGS)
    stat_table(
        shown.style.apply(style_plays, axis=None, flags=flags)
        .format({"EPA": "{:.2f}"}, na_rep=""),
        hide_index=True,
    )


# ---------- Header and time bar ----------
def hex_or_none(v):
    """A "#rrggbb" color, or None for blank/NaN cells."""
    return v if isinstance(v, str) and v.startswith("#") else None


# The play call's options, in the bar's order, with their colors.
CALL_COLORS = {"Pass": "#4C78A8", "Run": "#F58518", "FG": "#54A24B", "Punt": "#8C8C8C"}


def call_bar_html(shares: dict) -> str:
    """The play call as one stacked bar: each option's share of offenses
    (`CALL_COLORS` order), labelled inside when it's wide enough."""
    parts = [(k, float(shares.get(k, 0) or 0)) for k in CALL_COLORS]
    parts = [(k, v) for k, v in parts if v >= 0.005]
    segs = "".join(
        f'<div title="{k} {v:.0%}" style="flex:{v:.4f} 0 0;background:{CALL_COLORS[k]};color:#fff;'
        f'font-size:12px;line-height:22px;text-align:center;overflow:hidden;white-space:nowrap">'
        f'{f"{k} {v:.0%}" if v >= 0.14 else ""}</div>' for k, v in parts)
    return f'<div style="display:flex;height:22px;border-radius:4px;overflow:hidden;margin:2px 0 6px">{segs}</div>'


def timeout_pips(n: int | None, total: int = 3) -> str:
    """Timeouts left as dots, filled for each one left: ●●○."""
    if n is None:
        return "—"
    return "●" * n + "○" * max(total - n, 0)


def logo_img(team: str, logos: dict[str, str]) -> str:
    url = logos.get(team)
    return f"<img src='{url}' alt='{team}' style='height:clamp(36px,9vw,64px);width:auto'>" if url else ""


def scoreboard_html(away: str, home: str, away_score: int, home_score: int,
                    names: dict[str, str], logos: dict[str, str], records: dict[str, str],
                    record_tip: str, status: str, ball: str | None = None) -> str:
    """The replay dock's scoreboard: each team's logo, name and record around
    the score, the period and clock (or Final) under the score, and 🏈 by the
    team with the ball next. One flex row, the score centered; on a phone the
    names give way to abbreviations (`_MOBILE_CSS`), so it stays one line.
    `records`: team → its record line (records.record_line())."""
    def side(team: str, is_home: bool) -> str:
        ball_html = "<span class='sb-ball' title='Has the ball next'>🏈</span>" if team == ball else ""
        name = (f"<span class='sb-full'>{escape(names.get(team, team))}</span>"
                f"<span class='sb-abbr'>{escape(team)}</span>")
        name = f"<div class='sb-name'>{ball_html + name if is_home else name + ball_html}</div>"
        rec = (f"<div class='sb-rec' title='{escape(record_tip, quote=True)}'>{escape(records[team])}</div>"
               if team in records else "")
        url = logos.get(team)
        img = f"<img class='sb-logo' src='{escape(url, quote=True)}' alt='{escape(team)}'>" if url else ""
        text = f"<div class='sb-team'>{name}{rec}</div>"
        return (f"<div class='sb-side sb-{'home' if is_home else 'away'}'>"
                f"{text + img if is_home else img + text}</div>")
    return (f"<div class='sb'>{side(away, False)}<div class='sb-mid'>"
            f"<div class='sb-score'>{away_score}<span class='sb-dash'>–</span>{home_score}</div>"
            f"<div class='sb-status'>{escape(status)}</div></div>{side(home, True)}</div>")


def time_bar_html(frac: float, fill: str, in_ot: bool) -> str:
    """Track showing position within the game. Nothing past `frac` is drawn:
    no scoring marks, no play density, no total play count — any of those would
    give away what the viewer hasn't watched yet."""
    pct = min(max(float(frac), 0.0), 1.0) * 100.0
    ticks = "".join(
        f'<div style="position:absolute;left:{q}%;top:0;bottom:0;width:1px;'
        f'background:rgba(128,128,128,0.55)"></div>'
        for q in (25, 50, 75)
    )
    ot_track = ot_label = ""
    if in_ot:
        ot_track = (f'<div style="flex:0 0 12%;height:12px;border-radius:6px;'
                    f'background:{fill};margin-left:4px"></div>')
        ot_label = '<div style="flex:0 0 12%;margin-left:4px;text-align:center">OT</div>'
    return f"""
<div class="tb" style="display:flex;align-items:center;margin:0.2rem 0 0.2rem 0">
  <div style="flex:1 1 auto;position:relative;height:12px;border-radius:6px;
              background:rgba(128,128,128,0.22);overflow:hidden">
    <div style="position:absolute;left:0;top:0;bottom:0;width:{pct:.3f}%;
                background:{fill}"></div>
    {ticks}
  </div>{ot_track}
</div>
<div class="tb-labels" style="display:flex;font-size:0.72rem;opacity:0.6;margin-bottom:0.2rem">
  <div style="flex:1 1 auto;display:flex">
    <div style="flex:1">Q1</div><div style="flex:1">Q2</div>
    <div style="flex:1">Q3</div><div style="flex:1">Q4</div>
  </div>{ot_label}
</div>
"""

# ---------- Other games ticker ----------
_LIVE_RED = "#d62728"


def _ticker_team(t: TickerTeam, dim: bool) -> str:
    logo = (f'<img src="{escape(t.logo)}" alt="" style="height:16px;width:16px;object-fit:contain">'
            if t.logo else '<span style="width:16px"></span>')
    rank = f'<span style="font-size:0.65rem;opacity:0.7">{t.rank}</span>' if t.rank else ""
    ball = '<span style="font-size:0.62rem" title="Has the ball">🏈</span>' if t.has_ball else ""
    return (f'<div style="display:flex;align-items:center;gap:4px;{"opacity:0.55;" if dim else ""}">'
            f'{logo}{rank}<span style="font-weight:600">{escape(t.abbr)}</span>{ball}'
            f'<span style="margin-left:auto;font-weight:700;font-variant-numeric:tabular-nums">'
            f'{escape(t.score)}</span></div>')


def _ticker_card(g: TickerGame) -> str:
    live, final = g.state == "in", g.state == "post"
    head = (f'<div style="display:flex;gap:6px;font-size:0.68rem;white-space:nowrap">'
            f'<span style="{f"color:{_LIVE_RED};font-weight:700" if live else "opacity:0.7"}">'
            f'{"● " if live else ""}{escape(g.status)}</span>'
            f'<span style="margin-left:auto;opacity:0.6">{escape(g.network or "")}</span></div>')
    # A final dims the loser.
    teams = _ticker_team(g.away, final and g.home.winner) + _ticker_team(g.home, final and g.away.winner)
    sit = ""
    if live and (g.down_distance or g.spot):
        text = " · ".join(x for x in (g.down_distance, g.spot and f"at {g.spot}") if x)
        sit = (f'<div style="font-size:0.68rem;white-space:nowrap;'
               f'{f"color:{_LIVE_RED};font-weight:600" if g.red_zone else "opacity:0.85"}">'
               f'{escape(text)}</div>')
    if live and g.to_goal is not None:
        # The offense's drive so far: its own goal line on the left, the one
        # it's going for on the right, the red zone tinted, a tick at midfield.
        offense = g.home if g.home.has_ball else g.away
        sit += (f'<div style="position:relative;height:4px;margin-top:3px;border-radius:2px;'
                f'background:rgba(128,128,128,0.25)">'
                f'<div style="position:absolute;right:0;top:0;bottom:0;width:20%;'
                f'background:rgba(214,39,40,0.3);border-radius:0 2px 2px 0"></div>'
                f'<div style="position:absolute;left:0;top:0;bottom:0;width:{100 - g.to_goal}%;'
                f'background:{offense.color or "#4c78a8"};border-radius:2px"></div>'
                f'<div style="position:absolute;left:50%;top:-1px;bottom:-1px;width:1px;'
                f'background:rgba(128,128,128,0.7)"></div></div>')
    title = f' title="{escape(g.last_play)}"' if live and g.last_play else ""
    border = _LIVE_RED if live and g.red_zone else "rgba(128,128,128,0.35)"
    return (f'<div{title} style="flex:0 0 auto;width:8.5rem;border:1px solid {border};'
            f'border-radius:6px;padding:3px 7px 4px;font-size:0.78rem;line-height:1.35">'
            f'{head}{teams}{sit}</div>')


def ticker_html(games: list[TickerGame]) -> str:
    """The league's other games as a row of ESPN-style cards that scrolls
    sideways: clock, score, who has the ball (🏈), down and distance, and a
    bar of the offense's drive toward the goal. Hovering a live card shows its
    last play. One line, no blank lines, so st.markdown keeps it raw HTML."""
    cards = "".join(_ticker_card(g) for g in games)
    return (f'<div style="display:flex;gap:6px;overflow-x:auto;padding:2px 0 6px;'
            f'margin-bottom:0.25rem;-webkit-overflow-scrolling:touch;scrollbar-width:thin">'
            f'{cards}</div>')


# Narrow-screen rules. They target keyed containers, whose key Streamlit adds
# as an `st-key-<key>` class:
# - page_head (title + tagline): on a phone (640px, where Streamlit stacks
#   columns too), a smaller title and no tagline, so the score and time bar
#   show on the first screen;
# - stepbar (the replay's step buttons, one row with wrap=False, in the
#   dock's right column): its columns lose Streamlit's 8rem minimum, which
#   would push the row past a phone's edge, and below 540px of its own width
#   (a phone, a tablet, a narrow window with the sidebar open) the buttons
#   show their icons alone;
# - row_* (other wrap=False rows: the Recent plays pager, Game management's
#   two team cards): no narrower than their content instead of 8rem, so they
#   stay one row on a phone. Streamlit gives a wrap=False row overflow:auto,
#   and its last caption runs a few pixels past the row's box, which made the
#   row a scroll area of its own (a swipe over the win probability cards
#   scrolled inside them, not the page), so these rows don't clip or scroll.
# - .secnav (section_nav()'s links): its element sticks under Streamlit's
#   header, and a section it scrolls to stops below it (scroll-margin).
# - dock (the replay's scoreboard, time bar, step buttons and area switcher):
#   sticks under Streamlit's header on the page's background, so the buttons
#   are always at hand. The keyed block sits in a layout wrapper exactly as
#   tall as itself, which a sticky child couldn't move in, so the wrapper is
#   what sticks (or the block itself, should a Streamlit version render it
#   without the wrapper). On a phone the scoreboard (scoreboard_html()) shows
#   abbreviations, the time bar drops its quarter labels and the area
#   switcher its icons, to keep the dock short.
_MOBILE_CSS = """<style>
[data-testid="stElementContainer"]:has(.secnav) { position: sticky; top: 3.75rem; z-index: 99; }
[data-testid="stMain"] [id] { scroll-margin-top: 6.5rem; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
  .st-key-page_head h1 { font-size: 1.6rem; padding: 0.25rem 0 0; }
  .st-key-page_head [data-testid="stCaptionContainer"] { display: none; }
}
.st-key-stepbar { container-type: inline-size; }
.st-key-stepbar [data-testid="stColumn"] { min-width: 0; }
[class*="st-key-row_"] [data-testid="stColumn"] { min-width: min-content; }
.st-key-stepbar [data-testid="stHorizontalBlock"],
[class*="st-key-row_"] [data-testid="stHorizontalBlock"] { overflow: visible; }
@container (max-width: 540px) {
  .st-key-stepbar button [data-testid="stMarkdownContainer"] { display: none; }
  .st-key-stepbar button { padding-left: 0; padding-right: 0; min-width: 0; }
}
[data-testid="stLayoutWrapper"]:has(> .st-key-dock),
[data-testid="stVerticalBlock"] > .st-key-dock {
  position: sticky; top: 3.75rem; z-index: 99; background: __PAGE_BG__;
  padding: 0.2rem 0 0.5rem; border-bottom: 1px solid rgba(128, 128, 128, 0.3);
}
.st-key-dock, .st-key-dock [data-testid="stHorizontalBlock"] { gap: 0.4rem; }
.st-key-dock [data-testid="stVerticalBlock"] { gap: 0.4rem; }
.st-key-dock [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.sb { display: flex; align-items: center; justify-content: center; gap: 0.6rem; }
.sb-side { flex: 1 1 0; min-width: 0; display: flex; align-items: center; gap: 0.5rem; }
.sb-away { justify-content: flex-end; text-align: right; }
.sb-home { justify-content: flex-start; text-align: left; }
.sb-logo { height: 2.6rem; width: auto; flex: 0 0 auto; }
.sb-name { font-size: 1.2rem; font-weight: 700; line-height: 1.15; }
.sb-abbr { display: none; }
.sb-ball { font-size: 0.75em; margin: 0 0.3em; }
.sb-rec { font-size: 0.75rem; opacity: 0.7; white-space: nowrap; }
.sb-mid { flex: 0 0 auto; text-align: center; }
.sb-score { font-size: 1.9rem; font-weight: 700; line-height: 1.1; white-space: nowrap;
            font-variant-numeric: tabular-nums; }
.sb-dash { opacity: 0.45; margin: 0 0.25em; }
.sb-status { font-size: 0.8rem; opacity: 0.75; white-space: nowrap; }
@media (max-width: 640px) {
  .sb-full { display: none; }
  .sb-abbr { display: inline; }
  .sb-logo { height: 1.9rem; }
  .sb-name { font-size: 1rem; }
  .sb-score { font-size: 1.5rem; }
  .sb-rec { font-size: 0.68rem; }
  .st-key-dock .tb { margin: 0.1rem 0 0 !important; }
  .st-key-dock .tb > div { height: 6px !important; }
  .st-key-dock .tb-labels { display: none !important; }
  .st-key-stepbar button { min-height: 2.25rem; }
  .st-key-_area span:has(> [data-testid="stIconMaterial"]) { display: none; }
  .st-key-_area button { padding-left: 0.3rem; padding-right: 0.3rem; }
}
</style>"""


def section_nav(links: list[tuple[str, str]]) -> None:
    """A row of links to the page's sections, (label, anchor) each: one line
    that scrolls sideways on a phone, sticky under the header (_MOBILE_CSS),
    on the page's background so the content scrolls under it."""
    chip = ("display:inline-block;padding:0.15rem 0.7rem;margin-right:0.35rem;"
            "border:1px solid rgba(128,128,128,0.4);border-radius:1rem;"
            "text-decoration:none;color:inherit;font-size:0.85rem")
    items = "".join(f"<a href='#{a}' target='_self' style='{chip}'>{escape(t)}</a>"
                    for t, a in links)
    st.markdown(f"<nav class='secnav' style='white-space:nowrap;overflow-x:auto;"
                f"scrollbar-width:none;padding:0.4rem 0;background:{_page_bg()}'>{items}</nav>",
                unsafe_allow_html=True)


# Amazon Silk on a Fire TV: the remote's cursor scrolls the page, but Streamlit's
# page is exactly one screen tall and its content scrolls inside stMain, so
# nothing moved. Here the document itself scrolls: the containers grow with the
# content, the header sticks, and an open sidebar scrolls along with the page (its
# height and position are inline styles, hence !important), except where Streamlit
# lays it over the page (narrow screens), where it keeps a scroll of its own.
# A dialog scrolls inside its overlay too, and a TV is about 540px tall: the
# welcome's Start button was past the edge, so dialogs shrink to fit the tallest
# one (the welcome's Just the numbers, 750px). By transform, not zoom, which
# older Chromium leaves out of the positions the select menus are placed by.
_SILK_CSS = """<style>
[data-testid="stApp"], [data-testid="stAppViewContainer"] {
  position: relative; overflow: visible; height: auto; min-height: 100vh;
}
[data-testid="stAppViewContainer"] > div:has(> [data-testid="stMain"]) { height: auto; min-width: 0; }
[data-testid="stMain"] { position: relative; overflow: visible; height: auto; }
[data-testid="stHeader"] { position: sticky; top: 0; }
[data-testid="stSidebar"][data-collapsed="true"] { height: 0 !important; overflow: hidden; }
@media (max-width: 768px) {
  [data-testid="stSidebar"][data-collapsed="false"] {
    position: fixed !important; top: 0; height: 100vh !important;
  }
}
@media (max-height: 800px) {
  [data-testid="stDialog"] { padding-top: 0; padding-bottom: 0; }
  [data-testid="stDialog"] > div { transform: scale(0.9) !important; transform-origin: top center; }
}
@media (max-height: 700px) { [data-testid="stDialog"] > div { transform: scale(0.78) !important; } }
@media (max-height: 600px) { [data-testid="stDialog"] > div { transform: scale(0.67) !important; } }
@media (max-height: 520px) { [data-testid="stDialog"] > div { transform: scale(0.6) !important; } }
</style>"""


def _is_silk() -> bool:
    """The browser is Amazon Silk (Fire TV, Fire tablet, Echo Show): every one
    of its user agents, the desktop one too, has "Silk/<version>"."""
    return "Silk/" in (st.context.headers.get("User-Agent") or "")


def mobile_css() -> None:
    """The phone layout's CSS (`_MOBILE_CSS`), and Silk's (`_SILK_CSS`) in that
    browser; takes no space on the page."""
    st.html(_MOBILE_CSS.replace("__PAGE_BG__", _page_bg()))
    if _is_silk():
        st.html(_SILK_CSS)


def keep_screen_awake(enabled: bool) -> None:
    """Hold (or release) a Screen Wake Lock so a phone doesn't dim or lock mid-game.

    st.iframe runs the HTML in a same-origin iframe, so the script requests the lock on
    the parent (top-level) document -- iframes need a permissions-policy grant that
    Streamlit doesn't give. The sentinel lives on the parent window so reruns reuse
    it, and it's re-acquired on visibilitychange because the browser drops the lock
    whenever the tab is hidden. Needs HTTPS (or localhost); iOS Safari 16.4+.
    """
    st.iframe(f"""
<script>
(function () {{
  const w = window.parent, nav = w.navigator, doc = w.document;
  const want = {str(enabled).lower()};
  w.__nflWakeWanted = want;
  if (!("wakeLock" in nav)) return;
  async function acquire() {{
    if (!w.__nflWakeWanted || doc.visibilityState !== "visible") return;
    if (w.__nflWakeLock && !w.__nflWakeLock.released) return;
    try {{ w.__nflWakeLock = await nav.wakeLock.request("screen"); }}
    catch (e) {{ console.warn("Wake lock not granted:", e); }}
  }}
  if (!w.__nflWakeListener) {{
    w.__nflWakeListener = true;
    doc.addEventListener("visibilitychange", acquire);
  }}
  if (want) acquire();
  else if (w.__nflWakeLock) {{ w.__nflWakeLock.release(); w.__nflWakeLock = null; }}
}})();
</script>
""", height="content")


# ---------- Season simulation ----------
def prob_text(p) -> str:
    """A share of the simulation's runs as a percent: "—" for none, "<1%" and
    ">99%" just short of none and all (a rounded 0% or 100% would read as
    certain), "100%" only for every run."""
    if pd.isna(p):
        return ""
    if p <= 0:
        return "—"
    if p >= 1:
        return "100%"
    if p < 0.0095:  # under what rounds to 1%
        return "<1%"
    if p > 0.9905:
        return "\u2060>99%"  # the word joiner keeps st.table's markdown from reading a blockquote
    return f"{p:.0%}"


def _prob_tint(p) -> str:
    """Green, stronger the likelier; nothing for none. Translucent, so it
    reads on either theme."""
    if pd.isna(p) or p <= 0:
        return ""
    r, g, b = _GAIN
    return f"background-color: rgba({r}, {g}, {b}, {0.06 + 0.5 * min(float(p), 1.0):.2f})"


CALL_TINTS = {"In": _GAIN, "Likely": _GAIN, "Unlikely": _LOSS, "Out": _LOSS}


def _call_tint(v: str) -> str:
    key = str(v).split(" ")[-1] if isinstance(v, str) else ""
    rgb = CALL_TINTS.get(key)
    alpha = 0.4 if key in ("In", "Out") else 0.2
    return "" if rgb is None else "background-color: rgba({}, {}, {}, {})".format(*rgb, alpha)


def style_sim_table(df: pd.DataFrame, probs: list[str], decimals: dict | None = None):
    """A Season simulation table: the `probs` columns (shares of runs) as
    `prob_text` tinted green by how likely, `decimals` columns with that many
    decimals, a Call column tinted (in/likely green, unlikely/out red)."""
    fmt = {c: prob_text for c in probs if c in df.columns}
    fmt.update({c: f"{{:.{d}f}}" for c, d in (decimals or {}).items() if c in df.columns})
    styled = df.style.format(fmt, na_rep="")
    styled = smap(styled, _prob_tint, subset=[c for c in probs if c in df.columns])
    if "Call" in df.columns:
        styled = smap(styled, _call_tint, subset=["Call"])
    return _centered(styled)


def style_seed_odds(df: pd.DataFrame):
    """A season_sim.seed_table: each seed's share of runs, tinted."""
    return _centered(smap(df.style.format(prob_text), _prob_tint))


def bracket_html(seeds: list[tuple[int, str, str, float]], games: list[tuple[int, int, float]],
                 byes: list[int], logos: dict[str, str]) -> str:
    """The projected first round of one conference: the bye team(s), then each
    wild-card game, `seeds` (seed, team, name, the share of runs at that
    seed) and `games` (home seed, away seed, home team's chance to win)."""
    by = {s: (t, n, p) for s, t, n, p in seeds}

    def line(seed: int, p_game: float | None) -> str:
        t, n, p = by[seed]
        logo = logos.get(t)
        img = (f"<img src='{escape(logo)}' style='height:1.3em;width:1.3em;object-fit:contain;"
               f"vertical-align:middle;margin-right:0.35em'>" if logo else "")
        right = (f"<b>{prob_text(p_game)}</b>" if p_game is not None else "<i>bye</i>")
        return (f"<div style='display:flex;justify-content:space-between;align-items:center;"
                f"gap:0.5em;padding:0.15em 0'><span><b>{seed}</b>&nbsp;{img}{escape(n)}"
                f"<span style='opacity:0.6;font-size:0.8em'>&nbsp;{prob_text(p)} at {seed}</span></span>"
                f"{right}</div>")

    box = ("border:1px solid rgba(128,128,128,0.4);border-radius:0.4rem;padding:0.35rem 0.6rem;"
           "margin-bottom:0.45rem")
    parts = [f"<div style='{box}'>{line(s, None)}</div>" for s in byes]
    for h, a, p in games:
        parts.append(f"<div style='{box}'>{line(h, p)}{line(a, 1 - p)}</div>")
    return "<div>" + "".join(parts) + "</div>"


def full_bracket_html(rounds: list[list[dict]], names: dict[str, str], logos: dict[str, str],
                      shares: dict[str, float] | None = None) -> str:
    """The playoff from the first round to the final, a column per round
    (cfp_sim.bracket_games), scrolling sideways on a phone: each side's score
    once played (the loser dimmed), else its chance to win; a game whose
    teams aren't both known yet has a dashed border. `shares`: each team's
    share of runs at its seed, written by its name where it first plays."""
    shown: set[str] = set()

    def line(side: tuple[int, str], right: str, lost: bool) -> str:
        seed, t = side
        logo = logos.get(t)
        img = (f"<img src='{escape(logo)}' style='height:1.3em;width:1.3em;object-fit:contain;"
               f"vertical-align:middle;margin-right:0.35em'>" if logo else "")
        share = ""
        if shares and t in shares and t not in shown:
            share = f"<span style='opacity:0.6;font-size:0.8em'>&nbsp;{prob_text(shares[t])} at {seed}</span>"
        shown.add(t)
        return (f"<div style='display:flex;justify-content:space-between;align-items:center;gap:0.5em;"
                f"padding:0.1em 0;{'opacity:0.5;' if lost else ''}'><span><b>{seed}</b>&nbsp;{img}"
                f"{escape(names.get(t, t))}{share}</span><b>{right}</b></div>")

    cols = []
    for title, games in zip(("First round", "Quarterfinals", "Semifinals", "National championship"), rounds):
        boxes = []
        for g in games:
            sc = g["score"]
            right = [f"{x}" for x in sc] if sc else [prob_text(g["p_home"]), prob_text(1 - g["p_home"])]
            note = " · ".join(x for x in (g["bowl"], g["date"]) if x) if g["set"] else "If the favorites win"
            boxes.append(
                f"<div style='border:1px {'solid' if g['set'] else 'dashed'} rgba(128,128,128,0.4);"
                "border-radius:0.4rem;padding:0.3rem 0.6rem;margin:0.25rem 0'>"
                f"<div style='opacity:0.6;font-size:0.75em'>{escape(note) or '&nbsp;'}</div>"
                f"{line(g['home'], right[0], bool(sc) and sc[0] < sc[1])}"
                f"{line(g['away'], right[1], bool(sc) and sc[1] < sc[0])}</div>")
        cols.append("<div style='flex:1 0 14.5rem;display:flex;flex-direction:column'>"
                    f"<div style='font-weight:600;font-size:0.85em'>{title}</div>"
                    "<div style='flex:1;display:flex;flex-direction:column;justify-content:space-around'>"
                    + "".join(boxes) + "</div></div>")
    return "<div style='display:flex;gap:0.75rem;overflow-x:auto'>" + "".join(cols) + "</div>"


# ---------- Referee crews ----------
# More flags than expected in orange, fewer in blue (neither is good or bad),
# stronger with how far past chance the difference is; none within chance.
CREW_MORE, CREW_FEWER = MATCHUP_TINTS


def _crew_tint(z) -> str:
    """The background of a difference `z` standard errors from expected;
    grey text where there's too little to judge (NaN)."""
    if pd.isna(z):
        return "color: #8a8f8d"
    if abs(z) < 1:
        return ""
    h = CREW_MORE if z > 0 else CREW_FEWER
    r, g, b = _hex_rgb(h)
    bold = "; font-weight: 600" if abs(z) >= 2 else ""
    return f"background-color: rgba({r}, {g}, {b}, {0.12 + 0.2 * min(abs(z) - 1, 2):.2f}){bold}"


def _crew_format(col: str):
    base = col.split(" · ")[0]
    if base.endswith("iff %"):
        return lambda v: "—" if pd.isna(v) else f"{v:+.0%}".replace("-0%", "0%").replace("+0%", "0%")
    if base in ("G", "Season", "Wk", "Flags", "On away", "On home", "Important"):
        return lambda v: "—" if pd.isna(v) else f"{v:.0f}"
    if base in ("Avg importance", "Importance"):
        return lambda v: "—" if pd.isna(v) else f"{v:.2f}×"
    return lambda v: "—" if pd.isna(v) else f"{v:.1f}"


def style_crew_table(df: pd.DataFrame, z: pd.DataFrame | None = None, crews: bool = False):
    """Any of the referee crews' tables: numbers by their column's name, the
    columns `z` has tinted by it. `crews`: the rows are crews."""
    nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if crews:  # st.table ignores format_index, so the names themselves
        df = df.rename(index=_nowrap)
    styled = _centered(df.style).format({c: _crew_format(c) for c in nums})
    for c in (z.columns if z is not None else ()):
        styled = styled.apply(lambda s, zc=z[c]: [_crew_tint(v) for v in zc], subset=[c])
    return styled


def style_crew_matrix(df: pd.DataFrame, z: pd.DataFrame, percent: bool):
    """Crews × penalty types, downs, importance or seasons, or a crew's
    seasons side by side (referees.crew_matrix)."""
    fmt = _crew_format("Diff %" if percent else "Per game")
    return (_centered(df.rename(index=_nowrap).style).format(fmt)
            .apply(lambda s: [_crew_tint(v) for v in z[s.name]], axis=0))


def crew_deviation_figure(d: pd.DataFrame) -> go.Figure:
    """Each crew's difference from its expected flags as a dot on the range
    chance alone would give it (±2 standard errors), most flags over first.
    `d`: referees.compare() rows of one cell."""
    d = d.dropna(subset=["Diff %"]).sort_values("Diff %")
    band = 2 * d["SE"] / d["Expected"]
    past = d["z"].abs() >= 2
    color = np.where(~past, "#8a8f8d", np.where(d["z"] > 0, CREW_MORE, CREW_FEWER))
    hover = [f"<b>{escape(c)}</b><br>{n:.0f} flags in {g} games, {e:.1f} expected<br>{p:+.0%} "
             f"(chance: ±{b:.0%})" for c, n, g, e, p, b in
             zip(d["Crew"], d["Flags"], d["Games"], d["Expected"], d["Diff %"], band)]
    fig = go.Figure()
    fig.add_bar(y=d["Crew"], x=2 * band, base=-band, orientation="h", width=0.5, name="What chance alone gives",
                marker=dict(color="rgba(138, 143, 141, 0.22)", line_width=0), hoverinfo="skip")
    fig.add_scatter(y=d["Crew"], x=d["Diff %"], mode="markers", name="Crew", showlegend=False,
                    marker=dict(size=11, color=color), hovertext=hover, hoverinfo="text")
    # The legend's dots, in the reading order of the axis.
    for name, c in (("Clearly fewer", CREW_FEWER), ("Within chance", "#8a8f8d"), ("Clearly more", CREW_MORE)):
        fig.add_scatter(y=[None], x=[None], mode="markers", name=name, marker=dict(size=11, color=c))
    fig.add_vline(x=0, line=dict(color="rgba(138, 143, 141, 0.8)", width=1))
    span = 1.08 * max(float(band.max()), float(d["Diff %"].abs().max()), 0.1) if len(d) else 1
    fig.update_xaxes(range=[-span, span], tickformat="+.0%", title="Flags vs expected", fixedrange=True,
                     zeroline=False)
    fig.update_yaxes(fixedrange=True, showgrid=False)
    fig.update_layout(height=110 + 25 * len(d), margin=dict(l=8, r=8, t=8, b=8), dragmode=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None))
    return fig


_SEASON_DOT = "#1f9e89"  # one hue, stronger the newer the season: more or fewer flags is the axis


def crew_seasons_figure(d: pd.DataFrame, together: str) -> go.Figure:
    """Each crew's difference from its expected flags a season at a time, a
    dot per season, on the range chance alone would give one season (±2
    standard errors, its seasons' average). `d`: referees.by_season() rows of
    one cell; its `together` rows are drawn as a bar across. Most flags over
    first. No legend entry for the range (the caption says): a long one stacks
    the seasons' on a phone."""
    d = d.dropna(subset=["Diff %"]).assign(band=lambda x: 2 * x["SE"] / x["Expected"])
    one, pooled = d[d["Season"] != together], d[d["Season"] == together]
    tot = (pooled if len(pooled) else one).groupby("Crew")[["Flags", "Expected"]].sum()
    order = list((tot["Flags"] / tot["Expected"]).sort_values().index)
    band = one.groupby("Crew")["band"].mean().reindex(order)
    hover = lambda x: [f"<b>{escape(c)}</b> · {s}<br>{n:.0f} flags in {g} games, {e:.1f} expected<br>{p:+.0%} "  # noqa: E731
                       f"(chance: ±{b:.0%})" for c, s, n, g, e, p, b in
                       zip(x["Crew"], x["Season"], x["Flags"], x["Games"], x["Expected"], x["Diff %"], x["band"])]
    fig = go.Figure()
    fig.add_bar(y=order, x=2 * band, base=-band, orientation="h", width=0.5, showlegend=False,
                marker=dict(color="rgba(138, 143, 141, 0.22)", line_width=0), hoverinfo="skip")
    seasons = sorted(one["Season"].unique())
    r, g, b = _hex_rgb(_SEASON_DOT)
    for i, s in enumerate(seasons):  # oldest first, so the newest is on top
        x = one[one["Season"] == s]
        alpha = 0.4 + 0.6 * (i / (len(seasons) - 1) if len(seasons) > 1 else 1)
        fig.add_scatter(y=x["Crew"], x=x["Diff %"], mode="markers", name=s, hovertext=hover(x), hoverinfo="text",
                        marker=dict(size=10, color=f"rgba({r}, {g}, {b}, {alpha:.2f})"))
    if len(pooled):
        fig.add_scatter(y=pooled["Crew"], x=pooled["Diff %"], mode="markers", name=together, hovertext=hover(pooled),
                        hoverinfo="text", marker=dict(symbol="line-ns", size=17,
                                                      line=dict(width=3, color=CREW_MORE)))
    fig.add_vline(x=0, line=dict(color="rgba(138, 143, 141, 0.8)", width=1))
    span = 1.08 * max(float(band.max()), float(d["Diff %"].abs().max()), 0.1) if len(d) else 1
    fig.update_xaxes(range=[-span, span], tickformat="+.0%", title="Flags vs expected", fixedrange=True,
                     zeroline=False)
    fig.update_yaxes(fixedrange=True, showgrid=False, categoryorder="array", categoryarray=order)
    fig.update_layout(height=130 + 25 * len(order), margin=dict(l=8, r=8, t=8, b=8), dragmode=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, title=None))
    return fig
