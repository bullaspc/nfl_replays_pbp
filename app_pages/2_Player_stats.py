"""
The Player stats page: the replay's player stats over a whole season (or some
of its weeks), league-wide, for every season a league has published: passing,
rushing, receiving, usage, defense, kicking and punting leaderboards, each
with a minimum volume, a chart and a comparison with earlier seasons. The
teams' numbers are the Team stats page's.

Unlike the replay this page shows results; there is no play cursor here.
No data loading or stat logic of its own: season_view.py draws the sidebar it
shares with Team stats, leagues.py loads and caches, replay_core computes,
views styles.
"""

import numpy as np
import pandas as pd
import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import leagues
import season_view
from replay_core import (
    USAGE_GLOSSARY, USAGE_MIN_PER_GAME, USAGE_RATE_COLS, CLASS_COL, PLAYER_LOWER_IS_BETTER,
    NGS_CHART_COLS, NGS_COLS, NGS_GLOSSARY, NGS_RATE_COLS, PLAYER_GLOSSARY, SCRAMBLE_FIRST_SEASON,
    SCRAMBLE_MIN_PLAYS, SCATTER_HIGHER_IS_BETTER, SCATTER_LOWER_IS_BETTER, PLAYER_MIN_PLAYS,
    PLAYER_VOLUME_COL, FG_BANDS, KICK_GLOSSARY, KICK_MIN_PER_GAME, KICK_RATE_COLS, KICK_VOLUME_COL,
    PUNT_GLOSSARY, PUNT_TOUCHBACK_YDS, season_player_distributions, with_class_year, with_draft,
    with_nextgen, player_season_compare,
)
from views import (
    draft_note, style_usage_table, mobile_css, player_scatter_figure, stat_table,
    SCATTER_MAX_LABELS, style_defense_table, style_kicking_table, style_player_table,
    style_player_compare,
)

st.set_page_config(page_title="Player Stats", layout="wide", page_icon="🏃")
mobile_css()

sel = season_view.select("player")
league, season, stamp = sel.league, sel.season, sel.stamp
weeks, part, venue = sel.weeks, sel.part, sel.venue
tables, sel_note, adjusted, shown_teams = sel.tables, sel.note, sel.adjusted, sel.shown_teams
class_years, draft_board = sel.class_years, sel.draft_board

PLAYER_KINDS = {"Passing": "passing", "Rushing": "rushing", "Receiving": "receiving",
                "Usage": "usage", "Defense": "defenders", "Kicking": "kicking",
                "Punting": "punting"}
# Compare with earlier seasons: the stats it starts with.
COMPARE_DEFAULTS = {"passing": ["EPA/play", "Yds"], "rushing": ["EPA/play", "Yds"],
                    "receiving": ["EPA/play", "Yds"], "defenders": ["Tackles", "Sacks"],
                    "kicking": ["FG%", "FG EPA"], "punting": ["Net", "Punt EPA"]}


def _stacked(kind: str, base: pd.DataFrame, ngs_for=None) -> pd.DataFrame:
    """A leaderboard's rows over the season (`base`) and `more_tables`, with
    a Season column after Team; earlier seasons' teams filtered as the
    season's are (moved franchises under their old abbreviation)."""
    frames = []
    for y, df in [(season, base), *((y, t.get(kind, pd.DataFrame())) for y, t in sel.more_tables.items())]:
        if df.empty:
            continue
        if ngs_for is not None and y != season:
            df = ngs_for(y, df)
        df = df[df["Team"].map(season_view.current_team).isin(shown_teams)].copy()
        df.insert(df.columns.get_loc("Team") + 1, "Season", y)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else base


def _with_badges(df: pd.DataFrame) -> pd.DataFrame:
    """College class years and draft badges on a leaderboard, each row's from
    its own season's roster and draft board when several seasons are shown."""
    if not sel.multi or "Season" not in df.columns:
        return with_draft(with_class_year(df, class_years), draft_board)
    parts = []
    for y, rows in df.groupby("Season", sort=False):
        years = class_years if y == season else league.class_years(int(y), stamp)
        board = draft_board if y == season else league.draft_board(int(y), stamp)
        parts.append(with_draft(with_class_year(rows, years), board))
    out = pd.concat(parts).loc[df.index]
    if CLASS_COL in out.columns:  # after Player, as with_class_year puts it
        cols = [c for c in out.columns if c != CLASS_COL]
        cols.insert(cols.index("Player") + 1, CLASS_COL)
        out = out[cols].fillna({CLASS_COL: ""})
    return out


def _special_leaderboard(kind: str, c2, c3) -> None:
    """The kicking or punting leaderboard: every kicker or
    punter over a minimum of field goal tries or punts, as played."""
    df = tables.get(kind, pd.DataFrame())
    if sel.multi:
        df = _stacked(kind, df)
    if df.empty:
        st.info("No kicks in this selection." if kind == "kicking" else "No punts in this selection.")
        return
    df = df[df["Team"].map(season_view.current_team).isin(shown_teams)]
    vol = KICK_VOLUME_COL[kind]
    default = sel.default_min(kind, KICK_MIN_PER_GAME[kind])
    min_n = int(c2.number_input(f"Min {'FG tries' if kind == 'kicking' else 'punts'}",
                                min_value=0, value=default, step=1,
                                key=f"_ss_min_{kind}_{default}"))
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(df[c])]
    first = "Pts" if kind == "kicking" else "Net"
    sort_by = c3.selectbox("Sort by", numeric, index=numeric.index(first), key=f"_ss_psort_{kind}")
    base = df if sel.multi else tables[kind]
    qualified_all = base[base[vol] >= min_n]
    dists = {c: np.sort(qualified_all[c].dropna().to_numpy(float)) for c in KICK_RATE_COLS[kind]}
    df = df[df[vol] >= min_n]
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    df = _with_badges(df)
    df.index = df.index + 1
    if df.empty:
        st.info(f"No one has {min_n}+ {'field goal tries' if kind == 'kicking' else 'punts'} "
                "in this selection.")
        return
    stat_table(style_kicking_table(df, dists))
    if not sel.multi:
        _player_compare(kind, df)
    glossary = KICK_GLOSSARY if kind == "kicking" else PUNT_GLOSSARY
    shown = [c for c in df.columns if c in glossary]
    st.caption(f"Season totals ({sel_note.replace(' · opponent-adjusted', '')}), as played: "
               "no opponent adjustment. "
               + "; ".join(f"**{c}** {glossary[c]}" for c in shown) + ". "
               + f"{' and '.join(KICK_RATE_COLS[kind])} colors rank each "
               f"{'kicker' if kind == 'kicking' else 'punter'} among those with {min_n}+ "
               f"{'field goal tries' if kind == 'kicking' else 'punts'} · green = top · red = bottom."
               + (" Yr is the class year on the season's roster." if class_years else "")
               + (f" {draft_note(season)}." if draft_board else ""))


def _usage_leaderboard(c2, c3) -> None:
    """The Usage leaderboard: who gets the ball, every ball
    carrier and target over a minimum of opportunities, as played."""
    df = tables.get("usage", pd.DataFrame())
    if sel.multi:
        df = _stacked("usage", df)
    if df.empty:
        st.info("No carries or targets in this selection.")
        return
    df = df[df["Team"].map(season_view.current_team).isin(shown_teams)]
    default = sel.default_min("usage", USAGE_MIN_PER_GAME)
    min_n = int(c2.number_input("Min opportunities", min_value=0, value=default, step=5,
                                key=f"_ss_min_usage_{default}"))
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(df[c])]
    sort_by = c3.selectbox("Sort by", numeric, index=numeric.index("Opp"), key="_ss_psort_usage")
    df = df[df["Opp"] >= min_n]
    dists = {c: np.sort(df[c].dropna().to_numpy(float)) for c in USAGE_RATE_COLS}
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    if df.empty:
        st.info(f"No one has {min_n}+ opportunities in this selection.")
        return
    df = _with_badges(df)
    df.index = df.index + 1
    stat_table(style_usage_table(df, dists))
    st.caption(f"Season totals ({sel_note.replace(' · opponent-adjusted', '')}), as played: no "
               "opponent adjustment. **G** games with an opportunity, **Opp/G** per game; "
               + "; ".join(f"**{c}** {v}" for c, v in USAGE_GLOSSARY.items()) + " (shares of his "
               "team's over the same plays: a traded player has a row per team). "
               f"{', '.join(USAGE_RATE_COLS)} colors rank each player among those with {min_n}+ "
               "opportunities · green = top · red = bottom."
               + (" Yr is the class year on the season's roster." if class_years else "")
               + (f" {draft_note(season)}." if draft_board else ""))


def _leaderboard(kind: str, c2, c3) -> None:
    """The `kind` leaderboard, with its minimum and sort controls."""
    if kind == "usage":
        _usage_leaderboard(c2, c3)
        return
    if kind in KICK_VOLUME_COL:
        _special_leaderboard(kind, c2, c3)
        return
    df = tables[kind]
    if df.empty:
        st.info("No players in this selection.")
        return
    df = df[df["Team"].isin(shown_teams)]
    ngs = nextgen.get(kind)
    if ngs is not None:
        df = with_nextgen(df, ngs, leagues.season_player_ids(league, season, stamp))
    if sel.multi:
        df = _stacked(kind, df, _ngs_for(kind) if ngs is not None else None)
    has_ngs = any(c in df.columns for c in NGS_COLS.get(kind, []))
    if kind == "defenders":
        min_plays = None
    else:
        vol = PLAYER_VOLUME_COL[kind]
        min_plays = int(c2.number_input(
            f"Min {'dropbacks' if kind == 'passing' else 'carries' if kind == 'rushing' else 'targets'}",
            min_value=0, value=sel.default_min(kind), step=5,
            key=f"_ss_min_{kind}_{sel.default_min(kind)}"))
        df = df[df[vol] >= min_plays]
    qualified = df  # every player over the minimum, for the passers chart
    # Next Gen Stats only the chart plots stay out of the table.
    df = df.drop(columns=[c for c in NGS_CHART_COLS.get(kind, []) if c in df.columns])
    numeric = [c for c in df.columns if c not in ("Player", "Team", "Season", CLASS_COL)]
    sort_by = c3.selectbox("Sort by", numeric,
                           index=numeric.index("Yds" if "Yds" in numeric else numeric[0]),
                           key=f"_ss_psort_{kind}")
    top_n = st.slider("Show", 10, 200, 50, step=10, key="_ss_topn")
    df = df.sort_values(sort_by, ascending=False, kind="stable").head(top_n).reset_index(drop=True)
    df = _with_badges(df)
    df.index = df.index + 1
    if kind == "defenders":
        stat_table(style_defense_table(df))
        if not sel.multi:
            _player_compare(kind, df)
        if "Tackles" in df.columns and league.season_group_label == "Conference":
            st.caption("College tackles, TFLs and hurries come from the play text's stat-crew "
                       "notes, which only some games have, so season totals undercount.")
    else:
        base = tables[kind]
        if has_ngs:
            base = with_nextgen(base, ngs, leagues.season_player_ids(league, season, stamp))
        if sel.multi:
            base = qualified  # every picked season's, already stacked
        dists = season_player_distributions({kind: base}, {kind: min_plays})
        stat_table(style_player_table(df, kind, dists, min_plays))
        st.caption(f"Season totals ({sel_note}); dropbacks include sacks. SR%, aDOT and "
                   f"EPA/play colors rank each player among those with {min_plays}+ "
                   f"{PLAYER_VOLUME_COL[kind].lower()} · green = top · red = bottom. A traded "
                   "player has a row per team."
                   + (" Yr is the class year on the season's roster." if class_years else "")
                   + (f" {draft_note(season)}." if draft_board else "")
                   + (" SR% and EPA/play are adjusted for the defenses each player's plays "
                      "came against; counts and aDOT are as played." if adjusted else "")
                   + (" Every picked season is listed, a row per player, team and season; "
                      "colors rank among all of them." if sel.multi else ""))
        if "Scr" in df.columns:
            st.caption("**Scr** scrambles, **Scr SR%** and **Scr EPA/play** their success rate and "
                       "EPA per play, as played (ones a penalty wiped out count in the rates, not in Scr). They count as carries in Rushing, not in the "
                       f"passing numbers; colored from {SCRAMBLE_MIN_PLAYS} scrambles.")
        if has_ngs:
            st.caption(_ngs_note(kind))
        if sel.multi:
            # One point per player and season: the season in the name.
            qualified = qualified.assign(
                Player=qualified["Player"] + " '" + (qualified["Season"] % 100).map("{:02d}".format))
        else:
            _player_compare(kind, df)
        _player_scatter(kind, qualified, min_plays)


def _player_compare(kind: str, df: pd.DataFrame) -> None:
    """The leaderboard's shown players (`df`) against their own earlier
    seasons (NFL): the picked stats, each season's value and the change."""
    if not sel.can_compare or df.empty:
        return
    st.markdown("**Compare with earlier seasons**")
    years, mode = sel.compare_controls("players")
    base = tables[kind]
    numeric = [c for c in base.columns if c not in ("Player", "Team", CLASS_COL)
               and pd.api.types.is_numeric_dtype(base[c])]
    defaults = [c for c in COMPARE_DEFAULTS[kind] if c in numeric] or numeric[:2]
    stats = st.multiselect("Stats to compare", numeric, default=defaults,
                           max_selections=season_view.COMPARE_STATS_MAX, key=f"_ss_cmp_stats_{kind}")
    if not years or not stats:
        st.caption(f"Pick up to {season_view.COMPARE_MAX} earlier seasons and up to {season_view.COMPARE_STATS_MAX} stats "
                   "to set the players shown above against their own earlier seasons.")
        return
    prev = sel.earlier_tables(years)
    ids = {y: leagues.season_player_ids(league, y, stamp) for y in [season, *prev]}
    volume = PLAYER_VOLUME_COL.get(kind, KICK_VOLUME_COL.get(kind))
    cmp = player_season_compare(df, {y: t.get(kind, pd.DataFrame()) for y, t in prev.items()},
                                stats, season, mode, ids, volume)
    stat_table(style_player_compare(cmp, stats, mode, PLAYER_LOWER_IS_BETTER[kind]))
    st.caption(sel.compare_note(mode) + " The players are the leaderboard's above, in its order; "
               "each one's earlier row is his own (by gsis id where the play-by-play has one, "
               "else by name), whatever team he was on, his busiest if he was traded. Counts "
               "are season totals over the selection.")


# The players chart's starting picks per leaderboard: with Next Gen Stats
# where the season has them, else from the leaderboard's own columns.
# Color and size can be "None".
SCATTER_DEFAULTS = {
    "passing": {"ngs": {"x": "TTT", "y": "CAY", "color": "EPA/play", "size": "Cmp%"},
                "pbp": {"x": "aDOT", "y": "SR%", "color": "EPA/play", "size": "Att"}},
    "receiving": {"ngs": {"x": "aDOT", "y": "Sep", "color": "EPA/play", "size": "Tgt"},
                  "pbp": {"x": "aDOT", "y": "Yds", "color": "EPA/play", "size": "Tgt"}},
    "rushing": {"ngs": {"x": "8+D%", "y": "RYOE/att", "color": "EPA/play", "size": "Att"},
                "pbp": {"x": "SR%", "y": "Yds", "color": "EPA/play", "size": "Att"}},
}
SCATTER_NOUNS = {"passing": "Passers", "rushing": "Rushers", "receiving": "Receivers"}
_NONE = "None"


def _player_scatter(kind: str, qualified: pd.DataFrame, min_plays: int) -> None:
    """A leaderboard's players over the minimum as a scatter
    (`player_scatter_figure`): the viewer picks the metric on each axis, the
    color and the size from the leaderboard's columns and its chart-only
    Next Gen Stats ones."""
    metrics = [c for c in qualified.columns if c not in ("Player", "Team", "Season", CLASS_COL)
               and pd.api.types.is_numeric_dtype(qualified[c]) and qualified[c].notna().any()]
    if len(qualified) < 3 or len(metrics) < 2:
        return
    noun = SCATTER_NOUNS[kind]
    st.markdown(f"**{noun} chart**")
    # Keyed by the options too: a season with Next Gen Stats offers more.
    tag = "ngs" if any(c in metrics for c in NGS_COLS.get(kind, [])) else "pbp"
    defaults = SCATTER_DEFAULTS[kind][tag]
    picks = {}
    for col, (part, label) in zip(st.columns(4), [("x", "X axis"), ("y", "Y axis"),
                                                  ("color", "Color"), ("size", "Size")]):
        options = metrics if part in ("x", "y") else [_NONE, *metrics]
        default = defaults[part] if defaults[part] in metrics else options[0]
        if part == "y" and default == picks.get("x"):
            default = next(m for m in metrics if m != picks["x"])
        picks[part] = col.selectbox(label, options, index=options.index(default),
                                    key=f"_ss_scatter_{kind}_{part}_{tag}")
    color = None if picks["color"] == _NONE else picks["color"]
    size = None if picks["size"] == _NONE else picks["size"]
    chosen = list(dict.fromkeys(c for c in [picks["x"], picks["y"], color, size] if c))
    shown = qualified.dropna(subset=chosen)
    if len(shown) < 3:
        st.caption(f"Too few {noun.lower()} over the minimum have all of these metrics in this "
                   "selection.")
        return
    adj = {c: f"{c} (adj.)" for c in ("SR%", "EPA/play", "Total EPA")} if adjusted else {}
    glossary = {**PLAYER_GLOSSARY[kind], **NGS_GLOSSARY}
    vol_col = PLAYER_VOLUME_COL[kind]
    st.plotly_chart(player_scatter_figure(shown, picks["x"], picks["y"], color, size, adj, glossary,
                                          label_by=vol_col),
                    width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
    what = "; ".join(f"**{c}** {glossary[c]}" for c in chosen if c in glossary)
    if color in SCATTER_HIGHER_IS_BETTER or color in SCATTER_LOWER_IS_BETTER:
        tint = f"Color: {color}, green good, red bad, white at the median of these {noun.lower()}. "
    elif color:
        tint = f"Color: {color}, which isn't good or bad, from dark (low) to yellow (high). "
    else:
        tint = ""
    vol = {"passing": "dropbacks", "rushing": "carries", "receiving": "targets"}[kind]
    st.caption(f"{len(shown)} {noun.lower()} with {min_plays}+ {vol} and every metric picked. "
               + (f"{what}. " if what else "") + tint
               + (f"Size: {size}, smallest to largest. " if size else "")
               + "The dotted lines are the medians. "
               + (f"Names on the {SCATTER_MAX_LABELS} with the most {vol}; tap or hover any point "
                  "for his name and numbers." if len(shown) > SCATTER_MAX_LABELS
                  else "Tap or hover a point for his numbers.")
               + (" SR% and EPA are opponent-adjusted; the rest are as played." if adjusted else ""))


def _ngs_note(kind: str) -> str:
    """The caption on its Next Gen Stats columns."""
    cols = ", ".join(f"**{c}** {NGS_GLOSSARY[c]}" for c in NGS_COLS[kind])
    colored = NGS_RATE_COLS.get(kind)
    partial = not nextgen[kind].attrs.get("whole_season")
    return (f"Next Gen Stats (the NFL's player tracking, via nflverse): {cols}. "
            + (f"{', '.join(colored)} are colored like the rates; the rest are style, not "
               "good or bad. " if colored else "Uncolored: they're style, not good or bad. ")
            + "Whole games, as played: the situation filters and opponent adjustment don't "
              "apply to them. "
            + ("Here they add up NGS's weekly lines (the selection isn't the whole regular "
               "season, or NGS hasn't published its last week yet), which list a player only "
               "in games he met NGS's minimum; a part-time player's are from his bigger games. "
               if partial else
               "NGS's own season line; a player traded in-season, or under its season "
               "minimum, adds up his weekly lines, which list only games he met NGS's minimum. ")
            + {"receiving": "NGS lists wide receivers and tight ends only. ",
               "rushing": "NGS lists running backs only. "}.get(kind, "")
            + "A dash: NGS doesn't list him.")


# Next Gen Stats for the leaderboards (NFL, 2016 on): whole games in the
# selection's weeks, games and venue.
nextgen = leagues.season_nextgen(league, season, stamp, weeks, part, venue)


def _ngs_for(kind: str):
    """Adds an earlier season's Next Gen Stats to its `kind` leaderboard."""
    def add(y: int, df: pd.DataFrame) -> pd.DataFrame:
        ngs_y = leagues.season_nextgen(league, y, stamp, weeks, part, venue).get(kind)
        if ngs_y is None or df.empty:
            return df
        return with_nextgen(df, ngs_y, leagues.season_player_ids(league, y, stamp))
    return add


# ---------- Page ----------
# A row of its own: beside the other controls its last options were cut off.
kind_label = st.segmented_control("Leaderboard", list(PLAYER_KINDS), default="Passing",
                                  key="_ss_kind") or "Passing"
_leaderboard(PLAYER_KINDS[kind_label], *st.columns(2))

# ---------- Methodology ----------
_college = league.season_group_label == "Conference"
st.divider()
with st.expander("Methodology", expanded=False, key="_ss_exp_method_players"):
    st.markdown(f"""
{season_view.method_data(league)}

**Players.** Season totals for the selection; a traded player has a row per team. Rates (SR%,
aDOT, EPA/play) are colored only for players above the minimum, by default the per-game
minimum ({PLAYER_MIN_PLAYS["passing"]} dropbacks, {PLAYER_MIN_PLAYS["rushing"]} carries,
{PLAYER_MIN_PLAYS["receiving"]} targets) times the most games a team played. A
passer's scrambles (Scr, NFL from {SCRAMBLE_FIRST_SEASON}: college text doesn't tell them from other
runs) are his carries the play text calls scrambles; they stay as played. Kicking and
punting are as played: field goals made/attempted overall and by distance
({", ".join(b for b, _, _ in FG_BANDS)} yds, the kick's length), extra points, and FG EPA, the
expected points his field goal tries added (a make from 50 is worth more than one from 25, a miss
costs); punts with gross and net average (net takes off the return and {PUNT_TOUCHBACK_YDS} yards a
touchback), punts that left the receiver inside his 20, touchbacks, blocks and Punt EPA, the
expected points his punts added (higher is better). Their default minimum is
{KICK_MIN_PER_GAME["kicking"]} field goal try or {KICK_MIN_PER_GAME["punting"]} punts per game
times the most games a team played.{" College tackles, "
"TFLs and hurries need the stat-crew play text, which only some games have, so they undercount."
if _college else ""}
{"" if _college else '''
**Next Gen Stats** (2016 on). The NFL's player-tracking numbers as nflverse publishes
them, matched to the leaderboards by gsis id. Passers get time to throw and air yards: TTT,
completed air yards (CAY), the air yards differential (CAY less intended air yards; the table's
aDOT already gives the intended depth), air yards to the sticks and the longest completed air
distance. Receivers get all of NGS's rates: cushion, separation, intended air yards, share of the
team's intended air yards, catch %, YAC, expected YAC and YAC over expected per reception
(separation, catch % and YAC over expected are colored). Rushers get all of NGS's rates too:
efficiency (yards run per yard gained), the share of carries against 8+ defenders in the box,
time to the line of scrimmage, yards per carry, expected yards per carry, rushing yards over
expected (total and per carry; NGS's model, not the Team stats page's RYOE) and the share of carries
that beat their expected yards (the last two colored). NGS lists receiving for wide receivers and
tight ends only and rushing for running backs only. They're whole games and as played, so the
situation filters and the opponent adjustment don't apply. Over the whole regular season they're
NGS's own season line; over some of the weeks, the postseason or one venue they're NGS's weekly
lines added up, weighted by attempts, completions, carries, targets or receptions. NGS lists a
player in a week only when he met its minimum that game, so those totals leave out a part-time
player's smaller games.

**Players charts** (under each leaderboard). The players over the minimum, plotted on any two of
the leaderboard's numbers, with a third as the color and a fourth as the size (the passers' chart
can also use NGS's completion %, expected completion %, completion % over expected and
aggressiveness). Colors run red to green where higher is better, reversed for interceptions,
sacks, hits and stuffs, with white at the plotted players' median; numbers that are style or
volume rather than good or bad get a neutral scale. The dotted lines are the medians.'''}

{season_view.METHOD_ADJUST}

{season_view.METHOD_FILTERS}

{season_view.METHOD_LIMITS}
""")
