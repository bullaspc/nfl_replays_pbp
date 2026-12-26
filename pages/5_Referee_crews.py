"""
The Referee crews page (NFL): how many flags each crew throws, by penalty
type, down and distance and the importance of the moment, against what a
baseline expects from the same snaps: the teams it officiated, the league
this season or last, or the same crew last season. Earlier seasons can be
added, counted together (a bigger sample) or split (side by side).

No data loading or stat logic of its own: referees.py loads, counts and
compares, views styles. Regular season only.
"""
from datetime import date

import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import leagues
import referees as ref
import spoilers
from views import (crew_deviation_figure, crew_seasons_figure, mobile_css, section_nav, stat_table, style_crew_matrix,
                   style_crew_table)

st.set_page_config(page_title="Referee crews", layout="wide", page_icon="🏁")
mobile_css()  # the section links' sticky row

_TODAY = date.today()
# A season is named for the year it starts in; before September it's last year's.
LATEST_SEASON = _TODAY.year if _TODAY.month >= 9 else _TODAY.year - 1
MORE_SEASONS = 9
OVERVIEW = "Overview"
league = leagues.NFL

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Referee crews")
    season = int(st.number_input("Season", min_value=ref.FIRST_SEASON, max_value=LATEST_SEASON,
                                 value=LATEST_SEASON, key="_rc_season"))
    more = []
    if season > ref.FIRST_SEASON:
        more = st.multiselect(
            "Add seasons", list(range(season - 1, ref.FIRST_SEASON - 1, -1)), max_selections=MORE_SEASONS,
            placeholder="Earlier seasons", key=f"_rc_more_{season}",
            help="More games per crew, so less of what you see is chance. A crew is its referee: about "
                 "half of the other officials change crews each year.")
    split = bool(more) and st.radio(
        "Seasons", [ref.TOGETHER, "Split"], horizontal=True, key="_rc_seasons",
        help="Together: all of them as one sample, each season still held against its own teams' and "
             "league's rates. Split: a column per season, to see whether a crew does it every year.") == "Split"
    st.caption("NFL only: the college data doesn't name the officials.")



def _title(ys: list[int]) -> str:
    run = len(ys) > 1 and ys == list(range(ys[0], ys[-1] + 1))
    return f"🏁 {f'{ys[0]}–{ys[-1]}' if run else ', '.join(map(str, ys))} NFL referee crews"


years = sorted([season, *more])
title = _title(years)
stamp = league.stamp()
if ref.leverage_table() is None:
    st.title(title)
    st.error("The importance table (models/leverage.csv) is missing: run tools/build_leverage_table.py.")
    st.stop()


def _load(y: int, what: str = "") -> ref.SeasonFlags:
    """The season's flags, or a message and the end of the page."""
    try:
        with st.spinner(f"Reading the {y} season's flags…"):
            return ref.load_season(y, stamp)
    except leagues.GameLoadError as e:
        st.title(title)
        st.warning(f"{what}{e}")
        st.stop()


full = {y: _load(y) for y in years}

with st.sidebar:
    spoiler_week = spoilers.picker(league, season, stamp, "crews")


def _weeks(y: int) -> list[int]:
    """The season's regular-season weeks with a listed crew, before its
    spoiler line (an earlier season's: set on another page)."""
    line = spoiler_week if y == season else st.session_state["_spoiler"].get((league.key, y))
    g = full[y].games
    return sorted(int(w) for w in g.loc[~g["postseason"] & g["crew"].notna(), "week"].unique()
                  if line is None or w < line)


weeks_of = {y: _weeks(y) for y in years}
if not weeks_of[season]:
    st.title(title)
    st.info("No games with a listed crew yet" if spoiler_week is None else
            f"No games before {spoilers.label(league, season, stamp, spoiler_week)} (Hide results from).")
    st.stop()
hidden = [y for y in years if not weeks_of[y]]
years = [y for y in years if weeks_of[y]]
title, several = _title(years), len(years) > 1
split = split and several
reg_weeks = sorted(set().union(*weeks_of.values()))

with st.sidebar:
    weeks = (reg_weeks[0], reg_weeks[-1])
    if len(reg_weeks) > 1:
        weeks = st.select_slider("Regular-season weeks", options=reg_weeks, value=weeks,
                                 key=f"_rc_weeks_{season}_{reg_weeks[-1]}")
    baseline = st.radio(
        "Compare with", ref.BASELINES, key="_rc_baseline",
        help="What a crew's flags are set against, always over its own snaps. Teams officiated: the "
             "rate in other crews' games, adjusted for how often each team it worked is flagged and "
             "draws flags. League this season: the same without the teams. Last season's: the same "
             "weeks of last season, every crew's or this referee's own; with several seasons "
             "together, the one before the first of them.")
    counted = st.radio("Flags counted", ["All thrown", "Accepted only"], horizontal=True, key="_rc_counted",
                       help="All thrown adds the declined and offsetting ones: whether a flag is "
                            "accepted is the other team's choice, not the crew's.")
    families = st.multiselect("Penalty types", list(ref.FAMILIES), key="_rc_families", placeholder="All",
                              help="Count only these, in every table: e.g. DPI by down and distance.")

pick = dict(accepted_only=counted == "Accepted only", families=tuple(families))
picked_weeks = {y: (weeks[0], min(weeks[1], weeks_of[y][-1])) for y in years}
by_year = {y: ref.select(full[y], picked_weeks[y], **pick) for y in years}
now = ref.together(list(by_year.values()))
from_last = baseline in ref.FROM_LAST


def _before(y: int, upto: int) -> ref.SeasonFlags | None:
    """The season before `y` over the same weeks, for the baselines that use it."""
    if not from_last:
        return None
    return ref.select(_load(y - 1, "The baseline season couldn't be read: "), (weeks[0], upto), **pick)


last = _before(years[0], max(w for _, w in picked_weeks.values()))
# Split: each season with the one before it.
parts = {y: (by_year[y], _before(y, picked_weeks[y][1])) for y in years} if split else {}
games_by_crew = now.games["crew"].value_counts()
crews = sorted(c for c, n in games_by_crew.items() if n >= ref.MIN_GAMES)
few = sorted(c for c, n in games_by_crew.items() if n < ref.MIN_GAMES)
missing = sum(int(full[y].games.loc[~full[y].games["postseason"] & full[y].games["week"].between(*picked_weeks[y]),
                                    "crew"].isna().sum()) for y in years)


def _compared(col: str | None, cells: list[str] | None = None, of=None):
    d = ref.compare(*(of or (now, last)), baseline, col, cells)
    return d[d["Crew"].isin(crews)].reset_index(drop=True)


def _split(col: str | None, cells: list[str] | None = None, of=None):
    """`_compared()` a season at a time, with the seasons together at the end
    where they share the baseline (last season's are each season's own)."""
    each = dict(zip(parts, of)) if of else parts
    d = ref.by_season(each, None if from_last else ref.together([n for n, _ in each.values()]), baseline, col, cells)
    return d[d["Crew"].isin(crews)].reset_index(drop=True)


# ---------- Header ----------
st.title(title)
span = f"weeks {weeks[0]}–{weeks[1]}" if weeks[0] != weeks[1] else f"week {weeks[0]}"
st.caption(
    f"{len(now.games)} games, {span} · {len(now.flags) / max(len(now.games), 1):.1f} "
    f"{'accepted ' if counted == 'Accepted only' else ''}flags a game"
    + (f" ({', '.join(families)} only)" if families else "")
    + (f" · {missing} game{'s' if missing != 1 else ''} without a listed crew yet left out" if missing else "")
    + (f" · not listed, fewer than {ref.MIN_GAMES} games: {', '.join(few)}" if few and crews else "")
    + (f" · {', '.join(map(str, hidden))} left out (Hide results from)" if hidden else ""))
if not crews:
    st.info(f"No crew has worked {ref.MIN_GAMES} games in these weeks: pick more of them.")
    st.stop()
section_nav([("Crews compared", "crews"), ("One crew", "crew"), ("Biggest calls", "calls"),
             ("Games", "games"), ("How to read this", "how")])

_BEFORE = "the season before each" if split else str(years[0] - 1)
WHAT = {
    ref.TEAMS: "the teams it officiated",
    ref.LEAGUE: "other crews' games " + ("in the same season" if several else "this season"),
    ref.LEAGUE_LAST: f"the league in the same weeks of {_BEFORE}",
    ref.CREW_LAST: f"the same referee's games in the same weeks of {_BEFORE}",
}[baseline]
JUDGED = (f"Orange: more flags than expected, blue: fewer; no color within one standard error, grey where fewer "
          f"than {ref.MIN_EXPECTED:.0f} flags are expected. ")


def _chance(d) -> str:
    past, judged, chance = ref.chance_note(d)
    return (f"**{past} of the {judged} cells with enough flags are clearly off (bold); chance alone would give "
            f"about {chance:.0f}.**" if judged else "")

# ---------- Crews compared ----------
st.subheader("Crews compared", anchor="crews")
by = st.segmented_control("Compare by", [OVERVIEW, *ref.DIMENSIONS], default=OVERVIEW, key="_rc_by",
                          label_visibility="collapsed") or OVERVIEW
total = _compared(None)


def _drift(d) -> str:
    """Last season's baselines: how far all the crews together are from it."""
    if not from_last:
        return ""
    s = d.dropna(subset=["Expected"]).groupby("Season", sort=False)[["Flags", "Expected"]].sum()
    off = s["Flags"] / s["Expected"] - 1
    if not (off.abs() >= 0.03).any():
        return ""
    return (" All crews together are at " + ", ".join(f"{round(100 * v):+d}%" + (f" in {y}" if y else "") for y, v in off.items())
            + " against this baseline: that much of each one's difference is the league's, not the crew's.")


_plotly = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def _view(key: str) -> str:
    return st.segmented_control("Show", list(ref.MATRIX_VIEWS), default="Difference %", key=key,
                                label_visibility="collapsed") or "Difference %"


if split:
    # One kind of flag at a time, crews × seasons.
    col = ref.DIMENSIONS.get(by)
    cell = ref.TOTAL
    if col:
        cells = [c for c in ref.CELLS[col] if col != "Family" or not families or c in families]
        cell = st.selectbox(by, cells, key=f"_rc_cell_{by}")
    d = _split(col, [cell] if col else None)
    view = _view("_rc_view")
    m, z = ref.crew_matrix(d, view, columns="Season")
    stat_table(style_crew_matrix(m, z, view == "Difference %"))
    each = d[d["Season"] != ref.TOGETHER]
    st.caption(f"{cell}, against {WHAT}, over the same snaps. {JUDGED}{_chance(each)}"
               + (f" A season alone has few of these per crew: Together has more to go on."
                  if col and each["Expected"].median() < 2 * ref.MIN_EXPECTED else "") + _drift(each))
elif by == OVERVIEW:
    table, z = ref.crew_table(now, last, baseline)
    table, z = table.loc[table.index.isin(crews)], z.loc[z.index.isin(crews)]
    stat_table(style_crew_table(table, z, crews=True))
    st.caption(
        f"Expected: the crew's own snaps at the rate of {WHAT}. **Imp.**: flags at moments of high or "
        "critical importance. **Avg importance**: how much a snap in the flags' situations usually moves the "
        "win probability, 1× = an average snap. **WP swing/G**: win probability points moved by the "
        "accepted flags that replayed the down, per game." + _drift(total.assign(Season="")))
    choices = {ref.TOTAL: total}
else:
    col = ref.DIMENSIONS[by]
    cells = [f for f in ref.FAMILIES if not families or f in families] if col == "Family" else None
    d = _compared(col, cells)
    view = _view("_rc_view")
    m, z = ref.crew_matrix(d, view)
    stat_table(style_crew_matrix(m, z, view == "Difference %"))
    st.caption(f"Against {WHAT}, over the same snaps. {JUDGED}{_chance(d)}" + _drift(total.assign(Season="")))
    choices = {ref.TOTAL: total, **{c: d[d["Cell"] == c] for c in dict.fromkeys(d["Cell"])}}

with st.expander("Chart: how far each crew is from expected", expanded=True, key="_rc_exp_chart",
                 on_change="ignore"):
    if split:
        if d["Diff %"].notna().any():
            st.plotly_chart(crew_seasons_figure(d, ref.TOGETHER), width="stretch", key="_rc_chart_split",
                            config=_plotly)
            st.caption(f"{cell}: a dot per season, stronger the newer"
                       + ("" if from_last else "; the orange line is all of them together")
                       + ". Grey is what chance alone gives in one season (95%): a crew that really differs has "
                         "its dots on the same side year after year.")
        else:
            st.caption("Nothing to compare with in this selection.")
    else:
        cell = ref.TOTAL
        if len(choices) > 1:
            cell = st.selectbox("Flags", list(choices), key=f"_rc_cell_{by}")
        rows = choices[cell]
        if rows["Diff %"].notna().any():
            st.plotly_chart(crew_deviation_figure(rows), width="stretch", key="_rc_chart", config=_plotly)
            st.caption("Each dot is a crew's flags against its expected ones. A dot inside its grey bar is within "
                       "what chance alone gives in that many games (95%).")
        else:
            st.caption("Nothing to compare with in this selection.")

# ---------- One crew ----------
st.subheader("One crew", anchor="crew")
with st.container(key="row_rc_crew"):
    c1, c2 = st.columns(2)
    top = total.sort_values("Diff %", ascending=False)["Crew"].iloc[0]
    crew = c1.selectbox("Crew", crews, index=crews.index(top), key=f"_rc_crew_{season}")
    other = c2.selectbox("Next to", ["—"] + [c for c in crews if c != crew], key=f"_rc_other_{season}")
picked = [crew] + ([other] if other != "—" else [])
totals = _split(None) if split else None
for c in picked:
    r = total[total["Crew"] == c].iloc[0]
    line = f"**{c}** · {r['Games']} games · {r['Flags'] / r['Games']:.1f} flags a game"
    if split:
        mine = totals[totals["Crew"] == c].dropna(subset=["Diff %"])
        line += " · " + (", ".join(f"{y}: {p:+.0%}" for y, p in zip(mine["Season"], mine["Diff %"])) or "no baseline")
    elif r["Expected"] == r["Expected"]:
        line += (f", {r['Expected'] / r['Games']:.1f} expected from {WHAT} ({r['Diff %']:+.0%}: "
                 f"{ref.verdict(r['z'], r['Expected']).lower()})")
    else:
        line += f" · no baseline: {c} didn't lead a crew in {years[0] - 1}"
    st.markdown(line)
    worked = now.games[now.games["crew"] == c]
    newest = int(worked["season"].max())
    members = ref.crew_members(ref.load_officials(), worked.index[worked["season"] == newest])
    if members:
        st.caption((f"{newest} crew · " if several else "") + " · ".join(f"{p}: {n}" for p, n in members))

crew_view = _view("_rc_crew_view") if split else None
for tab, (name, col) in zip(st.tabs(list(ref.DIMENSIONS)), ref.DIMENSIONS.items()):
    with tab:
        # Every single foul, the most called first, the rare ones in one row.
        of, cells = ref.fold_rare(list(parts.values()) if split else [(now, last)]) if col == "Family" else (None, None)
        kind = "Type" if col == "Family" else col
        if split:
            d = _split(kind, cells, of)
            for c, place in zip(picked, st.columns(len(picked))):
                m, z = ref.crew_matrix(d[d["Crew"] == c], crew_view, rows="Cell", columns="Season")
                m.index.name = None
                with place:
                    if other != "—":
                        st.markdown(f"**{c}**")
                    stat_table(style_crew_matrix(m, z, crew_view == "Difference %"))
        else:
            t, z = ref.crew_detail(_compared(kind, cells, of[0] if of else None), picked)
            t.index.name = None
            stat_table(style_crew_table(t, z))
if split:
    st.caption(f"Against {WHAT}. {JUDGED}Bold: 2+ standard errors from expected. A foul that's off the same way "
               "every season is a habit; off in one season, most likely chance.")
else:
    st.caption(f"Per game, against {WHAT}. “Clearly”: 2+ standard errors from expected; “a bit”: 1 to 2. "
               "With this many rows about one is off by chance.")

# ---------- Biggest calls ----------
st.subheader("Biggest calls", anchor="calls")
c1, c2 = st.columns(2)
whose = c1.segmented_control("Whose", [crew, "Every crew"], default=crew, key=f"_rc_whose_{crew}",
                             label_visibility="collapsed") or crew
sort = c2.segmented_control("Ranked by", list(ref.CALL_SORTS), default="Win probability swing", key="_rc_sort",
                            label_visibility="collapsed") or "Win probability swing"
calls = ref.biggest_calls(now, None if whose == "Every crew" else crew, sort)
if calls.empty:
    st.caption("No flags in this selection.")
else:
    if whose != "Every crew":
        calls = calls.drop(columns="Crew")
    stat_table(style_crew_table(calls), hide_index=True)
    st.caption("**WP swing**: win probability points the call moved, for accepted flags that replayed the down. "
               "Where the play stood (a late hit after a catch), its own gain can't be told from the flag's, so "
               "it's blank; a wiped-out touchdown isn't counted either.")

# ---------- Games ----------
st.subheader(f"{crew}'s games", anchor="games")
stat_table(style_crew_table(ref.crew_games(now, last, baseline, crew)), hide_index=True)
st.caption("Important: flags at moments of high or critical importance. WP swing: win probability points moved by "
           "the flags that replayed the down.")

# ---------- How to read this ----------
st.subheader("How to read this", anchor="how")
with st.expander("Baselines, importance and what's signal", key="_rc_exp_how", on_change="ignore"):
    st.markdown(f"""
**Flags** are read from the play text, so declined and offsetting ones count too, and a play's second flag.
A crew goes by its referee; the usual official at each other position works 92–95% of the crew's games, and about
half of them change crews the next season. Regular season only: playoff crews are put together from several, and playoff games have fewer flags.

**Expected** is always the crew's own snaps at the baseline's rate per snap, in that situation or at that
importance, so a crew that saw more 3rd-and-longs or close finishes is expected to throw more flags there.

- *Teams officiated*: other crews' games this season, adjusted for how often each team is flagged and draws
  flags. Teams differ little once chance is taken out, so in 2015–2025 this moved a crew's expected flags by
  only about 0.6% from the league's (1.7% at most; by penalty type 1.4%, 5.5% at most): which teams a crew gets
  explains little of its difference.
- *League this season*: the same without the teams.
- *League last season*: the same weeks of last season (flags fall by about a quarter from September to January).
  If the whole league throws more this year, nearly every crew shows as over.
- *Same crew last season*: the referee's own rate. It rests on one crew's games, so its chance range is wider.

**Several seasons.** *Together* adds them up after holding each against its own season's teams and league (last
season's baselines use the one before the first of them, so the league's drift since then is in every crew's
number). More games narrow the chance range: about ±15% on a crew's total flags for one season, ±9% for three,
±7% for five. *Split* shows whether a crew does it every year. A crew here is its referee: about half of the
others change crews each year, so many seasons together say more about the referee than about this year's crew.

**Importance** is the moment's, not the outcome's: how much a snap with that clock, win probability and down
usually moves the win probability, as a multiple of the average snap (2015–2025). Low is under 0.5×,
Medium 0.5–1.5×, High 1.5–3×, Critical 3× or more (1.5% of snaps, mostly late in close games).
**WP swing** is what the call itself did.

**What's signal.** Over 2015–2025 crews differed from expected by about 10% in total flags, where chance
alone gives about 7%. Some of it is there again the next season under the same referee (correlation 0.35),
most for offensive holding (0.39), roughing the passer (0.36), unsportsmanlike conduct (0.31) and OPI (0.28).
For DPI (−0.05) and false starts (0.06) nothing carries over: treat those differences as chance. By situation,
1st down (0.23), 3rd- or 4th-and-short (0.18) and 2nd-and-long (0.18) carry over; by importance, medium (0.27) and high (0.18), while critical
moments are too few to tell.
More seasons help where there's something to find: a referee's last five together say more about the next one than
the last alone does (total flags 0.51 against 0.42, offensive holding 0.60 against 0.50, roughing the passer 0.42 against 0.33; 2010–2025), but five seasons
of DPI (−0.02) or false starts (−0.08) still say nothing. More flags isn't better or worse officiating. Measured by
`tools/validate_referees.py`.
""")
