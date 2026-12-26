"""
The Referee crews page (NFL): how many flags each crew throws, by penalty
type, down and distance and the importance of the moment, against what a
baseline expects from the same snaps: the teams it officiated, the league
this season or last, or the same crew last season.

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
from views import (crew_deviation_figure, mobile_css, section_nav, stat_table, style_crew_matrix,
                   style_crew_table)

st.set_page_config(page_title="Referee crews", layout="wide", page_icon="🏁")
mobile_css()  # the section links' sticky row

_TODAY = date.today()
# A season is named for the year it starts in; before September it's last year's.
LATEST_SEASON = _TODAY.year if _TODAY.month >= 9 else _TODAY.year - 1
OVERVIEW = "Overview"
league = leagues.NFL

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Referee crews")
    season = int(st.number_input("Season", min_value=ref.FIRST_SEASON, max_value=LATEST_SEASON,
                                 value=LATEST_SEASON, key="_rc_season"))
    st.caption("NFL only: the college data doesn't name the officials.")

title = f"🏁 {season} NFL referee crews"
stamp = league.stamp()
if ref.leverage_table() is None:
    st.title(title)
    st.error("The importance table (models/leverage.csv) is missing: run tools/build_leverage_table.py.")
    st.stop()
try:
    with st.spinner(f"Reading the {season} season's flags…"):
        full = ref.load_season(season, stamp)
except leagues.GameLoadError as e:
    st.title(title)
    st.warning(str(e))
    st.stop()

with st.sidebar:
    spoiler_week = spoilers.picker(league, season, stamp, "crews")
reg = full.games[~full.games["postseason"]]
reg_weeks = sorted(int(w) for w in reg.loc[reg["crew"].notna(), "week"].unique()
                   if spoiler_week is None or w < spoiler_week)
if not reg_weeks:
    st.title(title)
    st.info("No games with a listed crew yet" if spoiler_week is None else
            f"No games before {spoilers.label(league, season, stamp, spoiler_week)} (Hide results from).")
    st.stop()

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
             "weeks of last season, every crew's or this referee's own.")
    counted = st.radio("Flags counted", ["All thrown", "Accepted only"], horizontal=True, key="_rc_counted",
                       help="All thrown adds the declined and offsetting ones: whether a flag is "
                            "accepted is the other team's choice, not the crew's.")
    families = st.multiselect("Penalty types", list(ref.FAMILIES), key="_rc_families", placeholder="All",
                              help="Count only these, in every table: e.g. DPI by down and distance.")

last_full = None
if baseline in (ref.LEAGUE_LAST, ref.CREW_LAST):
    try:
        with st.spinner(f"Reading the {season - 1} season's flags…"):
            last_full = ref.load_season(season - 1, stamp)
    except leagues.GameLoadError as e:
        st.title(title)
        st.warning(f"The baseline season couldn't be read: {e}")
        st.stop()

pick = dict(accepted_only=counted == "Accepted only", families=tuple(families))
now = ref.select(full, weeks, **pick)
last = ref.select(last_full, weeks, **pick) if last_full is not None else None
games_by_crew = now.games["crew"].value_counts()
crews = sorted(c for c, n in games_by_crew.items() if n >= ref.MIN_GAMES)
few = sorted(c for c, n in games_by_crew.items() if n < ref.MIN_GAMES)
missing = int(reg.loc[reg["week"].between(*weeks), "crew"].isna().sum())


def _compared(col: str | None, cells: list[str] | None = None, of=None):
    d = ref.compare(*(of or (now, last)), baseline, col, cells)
    return d[d["Crew"].isin(crews)].reset_index(drop=True)


# ---------- Header ----------
st.title(title)
span = f"weeks {weeks[0]}–{weeks[1]}" if weeks[0] != weeks[1] else f"week {weeks[0]}"
st.caption(
    f"{len(now.games)} games, {span} · {len(now.flags) / max(len(now.games), 1):.1f} "
    f"{'accepted ' if counted == 'Accepted only' else ''}flags a game"
    + (f" ({', '.join(families)} only)" if families else "")
    + (f" · {missing} game{'s' if missing != 1 else ''} without a listed crew yet left out" if missing else "")
    + (f" · not listed, fewer than {ref.MIN_GAMES} games: {', '.join(few)}" if few and crews else ""))
if not crews:
    st.info(f"No crew has worked {ref.MIN_GAMES} games in these weeks: pick more of them.")
    st.stop()
section_nav([("Crews compared", "crews"), ("One crew", "crew"), ("Biggest calls", "calls"),
             ("Games", "games"), ("How to read this", "how")])

WHAT = {
    ref.TEAMS: "the teams it officiated",
    ref.LEAGUE: "other crews' games this season",
    ref.LEAGUE_LAST: f"the league in the same weeks of {season - 1}",
    ref.CREW_LAST: f"the same referee's games in the same weeks of {season - 1}",
}[baseline]

# ---------- Crews compared ----------
st.subheader("Crews compared", anchor="crews")
by = st.segmented_control("Compare by", [OVERVIEW, *ref.DIMENSIONS], default=OVERVIEW, key="_rc_by",
                          label_visibility="collapsed") or OVERVIEW
total = _compared(None)
if by == OVERVIEW:
    table, z = ref.crew_table(now, last, baseline)
    table, z = table.loc[table.index.isin(crews)], z.loc[z.index.isin(crews)]
    stat_table(style_crew_table(table, z, crews=True))
    st.caption(
        f"Expected: the crew's own snaps at the rate of {WHAT}. **Imp.**: flags at moments of high or "
        "critical importance. **Avg importance**: how much a snap in the flags' situations usually moves the "
        "win probability, 1× = an average snap. **WP swing/G**: win probability points moved by the "
        "accepted flags that replayed the down, per game.")
    choices = {ref.TOTAL: total}
else:
    col = ref.DIMENSIONS[by]
    cells = [f for f in ref.FAMILIES if not families or f in families] if col == "Family" else None
    d = _compared(col, cells)
    view = st.segmented_control("Show", list(ref.MATRIX_VIEWS), default="Difference %", key="_rc_view",
                                label_visibility="collapsed") or "Difference %"
    m, z = ref.crew_matrix(d, view)
    stat_table(style_crew_matrix(m, z, view == "Difference %"))
    past, judged, chance = ref.chance_note(d)
    st.caption(
        f"Against {WHAT}, over the same snaps. Orange: more flags than expected, blue: fewer; no color within "
        f"one standard error, grey where fewer than {ref.MIN_EXPECTED:.0f} flags are expected. "
        + (f"**{past} of the {judged} cells with enough flags are clearly off (bold); chance alone would give "
           f"about {chance:.0f}.**" if judged else ""))
    choices = {ref.TOTAL: total, **{c: d[d["Cell"] == c] for c in dict.fromkeys(d["Cell"])}}

with st.expander("Chart: how far each crew is from expected", expanded=True, key="_rc_exp_chart",
                 on_change="ignore"):
    cell = ref.TOTAL
    if len(choices) > 1:
        cell = st.selectbox("Flags", list(choices), key=f"_rc_cell_{by}")
    rows = choices[cell]
    if rows["Diff %"].notna().any():
        st.plotly_chart(crew_deviation_figure(rows), width="stretch", key="_rc_chart",
                        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False})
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
for c in picked:
    r = total[total["Crew"] == c].iloc[0]
    line = f"**{c}** · {r['Games']} games · {r['Flags'] / r['Games']:.1f} flags a game"
    if r["Expected"] == r["Expected"]:
        line += (f", {r['Expected'] / r['Games']:.1f} expected from {WHAT} ({r['Diff %']:+.0%}: "
                 f"{ref.verdict(r['z'], r['Expected']).lower()})")
    else:
        line += f" · no baseline: {c} didn't lead a crew in {season - 1}"
    st.markdown(line)
    members = ref.crew_members(ref.load_officials(), now.games.index[now.games["crew"] == c])
    if members:
        st.caption(" · ".join(f"{p}: {n}" for p, n in members))

for tab, (name, col) in zip(st.tabs(list(ref.DIMENSIONS)), ref.DIMENSIONS.items()):
    with tab:
        if col == "Family":
            # Every single foul, the most called first, the rare ones in one row.
            *folded, types = ref.fold_rare(now, last)
            d = _compared("Type", types, folded)
        else:
            d = _compared(col)
        t, z = ref.crew_detail(d, picked)
        t.index.name = None
        stat_table(style_crew_table(t, z))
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

**Importance** is the moment's, not the outcome's: how much a snap with that clock, win probability and down
usually moves the win probability, as a multiple of the average snap (2015–2025). Low is under 0.5×,
Medium 0.5–1.5×, High 1.5–3×, Critical 3× or more (1.5% of snaps, mostly late in close games).
**WP swing** is what the call itself did.

**What's signal.** Over 2015–2025 crews differed from expected by about 10% in total flags, where chance
alone gives about 7%. Some of it is there again the next season under the same referee (correlation 0.35),
most for offensive holding (0.39), roughing the passer (0.36), unsportsmanlike conduct (0.31) and OPI (0.28).
For DPI (−0.05) and false starts (0.06) nothing carries over: treat those differences as chance. By situation,
1st down (0.23), 3rd- or 4th-and-short (0.18) and 2nd-and-long (0.18) carry over; by importance, medium (0.27) and high (0.18), while critical
moments are too few to tell. More flags isn't better or worse officiating. Measured by
`tools/validate_referees.py`.
""")
