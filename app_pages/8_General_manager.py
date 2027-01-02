"""
The General manager page (NFL): what a team's cap hits buy in snaps and EPA,
by player and by how it got him, next to its contracts, free agents, draft
picks and trades.

No data loading or stat logic of its own: general_manager.py reads the
contracts, trades and picks and computes the value numbers.
"""
from datetime import date

import pandas as pd
import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import general_manager as gm
import leagues
import spoilers
from views import mobile_css, percentile_color, player_scatter_figure, section_nav, smap, stat_table

st.set_page_config(page_title="General manager", layout="wide", page_icon="💼")
mobile_css()  # the section links' sticky row

league = leagues.NFL
_TODAY = date.today()
# The league year starts in March: from then on the cap hits are the new season's.
LATEST = _TODAY.year if _TODAY.month >= 3 else _TODAY.year - 1
CAP_YEARS = 4  # seasons of cap hits in the contracts table
TOP_ROWS = 15
_name = lambda t: gm.NICKNAMES.get(t, t)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("General manager")
    team = st.selectbox("Team", sorted(gm.NICKNAMES, key=_name), format_func=_name, key="_gm_team")
    season = int(st.number_input("Season", min_value=gm.FIRST_SEASON, max_value=LATEST, value=LATEST,
                                 key="_gm_season"))
    st.caption("NFL only: there is no contract data for college.")
    stamp = league.stamp()
    spoiler_week = spoilers.picker(league, season, stamp, "gm")

st.title(f"💼 {_name(team)}: general manager")
with st.spinner("Reading contracts and trades…"):
    players, deals, caps = gm.load_contracts()
if deals.empty:
    st.error("nflverse's contracts can't be read right now. Try again in a couple of minutes.")
    st.stop()
bio, picks = gm.load_bio(), gm.load_picks()
trades, last_file_trade, espn_ok = gm.load_trades(players, deals)

try:
    reg_weeks = [w for w in leagues.season_index(league, season, stamp).reg_weeks
                 if spoiler_week is None or w < spoiler_week]
except leagues.GameLoadError:
    reg_weeks = []
weeks = (reg_weeks[0], reg_weeks[-1]) if reg_weeks else None
value = None
try:
    with st.spinner(f"Matching {season}'s snaps and EPA to the cap hits…"):
        value = gm.load_value(season, stamp, weeks)
except Exception as e:  # snap counts or tables that can't be read: the rest of the page stands
    print(f"General manager value {season}: {e!r}", flush=True)

st.caption((f"Snaps and EPA: {season} regular season, weeks {weeks[0]}–{weeks[1]}. " if weeks else
            f"No {season} games counted yet. ")
           + "Contracts: Over The Cap via nflverse, as they stand today.")
section_nav([("Value", "value"), ("Players", "players"), ("Contracts", "contracts"), ("Free agents", "free-agents"),
             ("Signings", "signings"), ("Draft", "draft"), ("Trades", "trades"), ("Every team", "every-team"),
             ("How it works", "how")])


# ---------- Formats ----------
def _money(v) -> str:
    return "—" if pd.isna(v) else f"${v:.1f}M"


def _pct(v) -> str:
    return "—" if pd.isna(v) else f"{v:.0%}"


def _signed(v) -> str:
    return "—" if pd.isna(v) else f"{v:+.1f}"


def _points(v) -> str:
    """A difference of shares, in percentage points."""
    return "—" if pd.isna(v) else f"{v * 100:+.0f}"


def _place(v) -> str:
    return "—" if pd.isna(v) else f"{v:.0f}"


def _whole(v) -> str:
    return "—" if pd.isna(v) else f"{int(v)}"


def _gap_color(full: float):
    """Green above 0, red below, strongest at ±`full`."""
    return lambda v: "" if pd.isna(v) else percentile_color(50 + 50 * max(-1.0, min(1.0, v / full)))


def _bar(v) -> str:
    """A share as a bar behind its number."""
    if pd.isna(v):
        return ""
    pct = max(0.0, min(1.0, float(v))) * 100
    return f"background:linear-gradient(90deg, rgba(20,150,140,0.35) {pct:.0f}%, transparent {pct:.0f}%)"


def _more(df: pd.DataFrame, key: str, n: int = TOP_ROWS) -> pd.DataFrame:
    """The table's first `n` rows, or all of them with its checkbox on."""
    if len(df) <= n or st.checkbox(f"Show all {len(df)}", key=key):
        return df
    return df.head(n)


SHARE_FULL = 0.40  # snap-share gap with the strongest color
EPA_FULL = 50.0

# ---------- Value ----------
st.subheader("Value by acquisition", anchor="value")
mine = value[value["team"] == team] if value is not None else pd.DataFrame()
if value is None:
    st.warning("Snap counts can't be read right now, so the value tables are missing. Try again in a few minutes.")
elif mine.empty:
    st.info("No cap hits listed for this season.")
else:
    a, every = gm.by_acquisition(mine), gm.by_acquisition(value)
    table = pd.DataFrame({
        "Acquired": a.index, "Players": a["players"], "Cap hits": a["cap"], "Cap %": a["cap_share"],
        "Snap %": a["snap_share"], "League cap %": every["cap_share"].reindex(a.index),
        "League snap %": every["snap_share"].reindex(a.index), "Total EPA": a["epa"]}).reset_index(drop=True)
    if weeks is None:
        table = table.drop(columns=["Snap %", "League snap %", "Total EPA"])
    shares = [c for c in table.columns if c.endswith("%")]
    styled = table.style.format({"Cap hits": _money, "Total EPA": _signed} | {c: _pct for c in shares},
                                subset=[c for c in table.columns if c in ("Cap hits", "Total EPA", *shares)])
    stat_table(smap(styled, _bar, subset=[c for c in ("Cap %", "Snap %") if c in table]), hide_index=True,
               pin="Acquired")
    st.caption("Cap %: share of the cap hits listed here; Snap %: share of the offense's and defense's snaps. Drafted "
               "players are cheap by rule, so more snaps than cap is normal there: compare with the League columns. Total EPA adds passers, rushers and receivers, so a completion counts for both ends.")

# ---------- Players ----------
if len(mine):
    st.subheader("Players: cap hit against snaps and EPA", anchor="players")
    left, right = st.columns([2, 1])
    with left:
        present = [g for g in gm.GROUP_ORDER if (mine["group"] == g).any()]
        groups = st.pills("Positions", present, selection_mode="multi", key="_gm_groups")
    with right:
        order = st.selectbox("Sort by", ["Cap hit", "Snaps vs peers", "Snap %", "Total EPA", "EPA/game"],
                             key="_gm_sort")
    rows = mine[mine["group"].isin(groups)] if groups else mine
    rows = rows[(rows["snaps"] > 0) | (rows["cap"] >= 1) | (rows["share"] > 0)]
    t = pd.DataFrame({
        "Player": rows["player"], "Pos": rows["position"], "Acquired": rows["how"].fillna("—"),
        "Deal": rows["rookie"].map({True: "Rookie", False: "Veteran"}), "Cap hit": rows["cap"], "G": rows["G"],
        "Snap %": rows["share"], "Snaps vs peers": rows["share_gap"], "Total EPA": rows["epa"],
        "EPA pctl": rows["epa_pct"], "EPA/game": rows["epa_g"], "EPA/game pctl": rows["epa_g_pct"],
        "EPA vs peers": rows["epa_gap"],
    }).sort_values(order, ascending=False, na_position="last").reset_index(drop=True)
    if weeks is None:
        t = t[["Player", "Pos", "Acquired", "Deal", "Cap hit"]]
    shown = _more(t, "_gm_all_players", 25)
    fmt = {"Cap hit": _money, "G": _whole, "Snap %": _pct, "Snaps vs peers": _points, "Total EPA": _signed,
           "EPA pctl": _place, "EPA/game": _signed, "EPA/game pctl": _place, "EPA vs peers": _signed}
    styled = shown.style.format({c: f for c, f in fmt.items() if c in shown})
    if weeks is not None:
        styled = smap(styled, _bar, subset=["Snap %"])
        styled = smap(styled, percentile_color, subset=["EPA pctl", "EPA/game pctl"])
        styled = smap(styled, _gap_color(SHARE_FULL), subset=["Snaps vs peers"])
        styled = smap(styled, _gap_color(EPA_FULL), subset=["EPA vs peers"])
    stat_table(styled, hide_index=True)
    st.caption(f"Snap %: share of his unit's snaps in all the team's games, missed games included. Percentiles: "
               f"against the league's players at his position with {gm.QUALIFY_SHARE:.0%}+ of their offense's snaps. "
               f"vs peers: against the {gm.PEERS} players at his position, on the same kind of deal (rookie or "
               f"veteran), with the nearest cap hits; snaps in percentage points. Linemen and defenders have no EPA.")
    if weeks is not None:
        with st.expander("Chart: cap hit and snap %", key="_gm_exp_chart", on_change="ignore"):
            c = pd.DataFrame({"Player": rows["player"], "Team": rows["how"].fillna("—"), "Cap hit ($M)": rows["cap"],
                              "Snap %": rows["share"], "Snaps vs peers": rows["share_gap"] * 100})
            c = c[c["Snap %"] > 0].dropna()
            if len(c) > 1:
                st.plotly_chart(player_scatter_figure(
                    c, "Cap hit ($M)", "Snap %", color="Snaps vs peers", label_by="Cap hit ($M)", max_labels=20,
                    higher={"Snaps vs peers"}, lower=set(), pct={"Snap %"},
                    fmt=lambda col, v: f"{v:.0%}" if col == "Snap %" else f"{v:+.0f}" if "peers" in col
                    else f"{v:.1f}"), width="stretch", config={"displayModeBar": False}, key="_gm_chart")
                st.caption("Top left: a lot of snaps for little money. Bottom right: money on the bench or injured. "
                           "Dotted lines: the team's medians.")

# ---------- Contracts ----------
active = gm.active_contracts(players, deals, caps, bio, LATEST)
st.subheader("Contracts", anchor="contracts")
his = active[active["team"] == team]
years = [y for y in range(LATEST, LATEST + CAP_YEARS) if y in his.columns]
t = pd.DataFrame({
    "Player": his["player"], "Pos": his["position"], "Age": his["age"], "Acquired": his["how"].fillna("—"),
    "Since": his["since"], "Signed": his["year_signed"], "Per year": his["apy"], "Guaranteed": his["guarantees"],
    "Through": his["end"].astype(str), **{f"Cap {y}": his[y] for y in years}}).reset_index(drop=True)
shown = _more(t, "_gm_all_contracts")
stat_table(shown.style.format({"Age": _whole, "Since": _whole, "Signed": _whole, "Per year": _money,
                               "Guaranteed": _money} | {f"Cap {y}": _money for y in years}), hide_index=True)
totals = " · ".join(f"{y}: ${his[y].sum():.0f}M for {int(his[y].notna().sum())} players" for y in years)
st.caption(f"Today's deals, practice squad left out. Cap hits under contract: {totals}. Money still counted for "
           f"players who left (dead money) isn't in the data, so this isn't the team's whole cap. Per year is the "
           f"deal's new money a season; Through is the last season that pays him, void years left out.")

# ---------- Free agents ----------
st.subheader("Free agents to be", anchor="free-agents")
left, mid, right = st.columns([2, 1, 2])
ends = sorted(int(e) for e in active["end"].unique())
with left:
    spring = st.segmented_control("Free agent in", [e + 1 for e in ends[:5]], default=ends[0] + 1, required=True,
                                  key="_gm_fa_year")
with mid:
    whole = st.segmented_control("Who", ["Team", "League"], default="Team", required=True, key="_gm_fa_who")
with right:
    fa_groups = st.pills("Positions", gm.GROUP_ORDER, selection_mode="multi", key="_gm_fa_groups")
fa = active[active["end"] == spring - 1]
fa = fa if whole == "League" else fa[fa["team"] == team]
fa = fa[fa["group"].isin(fa_groups)] if fa_groups else fa
if fa.empty:
    st.info("No contract ends there.")
else:
    v = value.dropna(subset=["gsis_id"]).set_index(["gsis_id", "team"]) if value is not None else None
    key = pd.MultiIndex.from_frame(fa[["gsis_id", "team"]])
    t = pd.DataFrame({"Player": fa["player"], "Team": fa["team"], "Pos": fa["position"], "Age": fa["age"],
                      "Type": fa["fa_type"].replace("", "—"), "Per year": fa["apy"],
                      "Acquired": fa["how"].fillna("—")})
    if v is not None and weeks is not None:
        t[f"{season} snap %"] = v["share"].reindex(key).to_numpy()
        t["Total EPA"], t["EPA pctl"] = v["epa"].reindex(key).to_numpy(), v["epa_pct"].reindex(key).to_numpy()
    t = t.drop(columns="Team") if whole == "Team" else t
    shown = _more(t.reset_index(drop=True), "_gm_all_fa", 25)
    styled = shown.style.format({k: f for k, f in {"Age": _whole, "Per year": _money, f"{season} snap %": _pct,
                                                   "Total EPA": _signed, "EPA pctl": _place}.items() if k in shown})
    if "EPA pctl" in shown:
        styled = smap(styled, percentile_color, subset=["EPA pctl"])
        styled = smap(styled, _bar, subset=[f"{season} snap %"])
    stat_table(styled, hide_index=True)
    st.caption("Players whose deal runs out the season before, as of today. Type is an estimate from his seasons in "
               "the league: UFA free to sign anywhere (4+), RFA (3) and ERFA (under 3) the team can keep with a "
               "tender. First-round picks may have a 5th-year option that isn't listed until it's used.")

# ---------- Signings ----------
st.subheader("Signings and departures", anchor="signings")
signed_years = list(range(LATEST, gm.FIRST_SEASON - 1, -1))
year = st.selectbox("Year", signed_years, index=signed_years.index(season), key=f"_gm_sign_{season}")
moves = gm.signings(deals, players, year)
in_, kept = (moves[(moves["team"] == team) & moves["from_team"].notna()],
             moves[(moves["team"] == team) & moves["from_team"].isna()])
gone = moves[moves["from_team"] == team]
share = (value.dropna(subset=["gsis_id"]).drop_duplicates(["gsis_id", "team"]).set_index(["gsis_id", "team"])["share"]
         if value is not None and weeks is not None and year == season else None)


def _moves(df: pd.DataFrame, other: str | None, key: str) -> None:
    if df.empty:
        st.caption("None.")
        return
    t = pd.DataFrame({"Player": df["player"], "Pos": df["position"]})
    if other:
        t["From" if other == "from_team" else "To"] = df[other]  # abbreviations: three tables side by side
    t["Yrs"], t["Per yr"] = df["yrs"], df["apy"]
    if share is not None:
        t["Snap %"] = share.reindex(pd.MultiIndex.from_frame(df[["gsis_id", "team"]])).to_numpy()
    shown = _more(t.reset_index(drop=True), key, 10)
    styled = shown.style.format({"Per yr": _money} | ({"Snap %": _pct} if "Snap %" in shown else {}))
    stat_table(smap(styled, _bar, subset=["Snap %"]) if "Snap %" in shown else styled, hide_index=True)


for col, (head, df, other, key) in zip(st.columns(3), [
        ("Signed from other teams", in_, "from_team", "in"), ("Left for other teams", gone, "team", "out"),
        ("Re-signed or extended", kept, None, "kept")]):
    with col:
        st.markdown(f"**{head}**")
        _moves(df, other, f"_gm_all_{key}")
st.caption("Players already in the league who signed that year, highest pay first; trades and waiver claims aren't "
           "here. Snap %: with the team he signed for, shown when the year is the sidebar's season.")

# ---------- Draft ----------
st.subheader("Draft picks", anchor="draft")
if picks.empty:
    st.warning("nflverse's draft picks can't be read right now.")
else:
    last_draft = int(picks["season"].max())
    newest = min(season, last_draft)
    drafts = st.multiselect("Drafts", list(range(last_draft, 1999, -1)), default=list(range(newest, newest - 4, -1)),
                            key=f"_gm_drafts_{season}")
    now = active.dropna(subset=["gsis_id"]).set_index("gsis_id")["team"].to_dict()
    t = gm.team_picks(picks, value if value is not None else pd.DataFrame(
        columns=["gsis_id", "snaps", "share", "epa", "epa_pct"]), now, team, drafts)
    if t.empty:
        st.info("No picks in these drafts.")
    else:
        t["Team now"] = t["Team now"].fillna("—")
        t = t.rename(columns={"Share": f"{season} snap %", "EPA": f"{season} EPA", "EPA pct": "EPA pctl"})
        if weeks is None:
            t = t.drop(columns=[f"{season} snap %", f"{season} EPA", "EPA pctl"])
        styled = t.style.format({k: f for k, f in {f"{season} snap %": _pct, f"{season} EPA": _signed,
                                                   "EPA pctl": _place, "G": _whole, "AV": _whole}.items() if k in t},
                                na_rep="—")
        if weeks is not None:
            styled = smap(smap(styled, _bar, subset=[f"{season} snap %"]), percentile_color, subset=["EPA pctl"])
        stat_table(styled, hide_index=True)
        st.caption("G and AV: career games and Approximate Value (Pro Football Reference), whichever team. Team now: "
                   "where he has a contract today, practice squads left out.")
    if not trades.empty:
        st.markdown(f"**Traded picks in the drafts to come** ({last_draft + 1} on)")
        f = gm.future_picks(trades, team, last_draft)
        if f.empty:
            st.caption("None in the trades listed.")
        else:
            stat_table(f, hide_index=True)
            st.caption("In: picks that came from that team; Out: picks sent there. A pick that came and went is in "
                       "both. Read from the trades below, so one they miss is missing here too.")

# ---------- Trades ----------
st.subheader("Trades", anchor="trades")
if trades.empty:
    st.warning("nflverse's trades can't be read right now.")
else:
    every_trade = gm.team_trades(trades, team)
    trade_years = sorted(every_trade["Season"].unique(), reverse=True)
    default = [season] if season in trade_years else trade_years[:1]
    picked = st.multiselect("Years", trade_years, default=default, key=f"_gm_trades_{team}_{season}")
    t = every_trade[every_trade["Season"].isin(picked)]
    if season not in trade_years:
        st.caption(f"No {season} trade listed for the {_name(team)}.")
    if len(t):
        stat_table(pd.DataFrame({"Date": t["Date"].astype(str), "With": t["With"], "Got": t["Got"], "Gave": t["Gave"],
                                 "Source": t["source"]}).reset_index(drop=True), hide_index=True, pin="Date")
    st.caption(f"R1 is a first-round pick; the player in brackets is who it became. cond.: conditional. nflverse's "
               f"file ends on {last_file_trade}; "
               + ("later trades are read from ESPN's transactions, which miss some, draft-day pick swaps above all."
                  if espn_ok else "ESPN's transactions, which have the later ones, can't be read right now."))

# ---------- Every team ----------
if value is not None and weeks is not None:
    st.subheader("Every team", anchor="every-team")
    s = gm.team_summary(value).sort_values("share_gap", ascending=False)
    t = s.reset_index().rename(columns={"team": "Team", "share_gap": "Snaps vs peers", "epa_gap": "EPA vs peers"})
    t["Team"] = t["Team"].map(_name)
    t = t[["Team", "Snaps vs peers", "EPA vs peers", *gm.ACQUIRED]]
    styled = t.style.format({"Snaps vs peers": _signed, "EPA vs peers": _signed} | {c: _pct for c in gm.ACQUIRED})
    for c in ("Snaps vs peers", "EPA vs peers"):
        ranks = t[c].rank(pct=True) * 100
        styled = styled.apply(lambda _, r=ranks: [percentile_color(x) for x in r], subset=[c])
    styled = smap(styled, _bar, subset=gm.ACQUIRED)
    stat_table(styled, hide_index=True, pin="Team")
    st.caption(f"{season}, weeks {weeks[0]}–{weeks[1]}. Snaps vs peers: the sum of its players' gaps, in full-time "
               "players: +2.0 is two more full-time players than the league gets for the same money. Injuries weigh "
               "on it. The other columns are each acquisition's share of the team's snaps.")

st.markdown("<span id='how'></span>", unsafe_allow_html=True)
with st.expander("How it works", key="_gm_exp_how", on_change="ignore"):
    st.markdown(f"""
- **Cap hits** are what each player counts against the cap that season, from Over The Cap through nflverse. Players
  who left during or before the season can be missing, and dead money always is.
- **Acquired** is how this team got him for his current stay: drafted, undrafted, signed as a free agent, traded for
  or claimed off waivers. A player who left and came back counts as a free agent.
- **Peers** are the {gm.PEERS} players at the same position with the nearest cap hits that season (everyone tied with
  the last one counts too). Rookie deals are compared only with rookie deals, whose pay is set by the draft slot, so a
  first-rounder is held against other first-rounders and not against veterans who cost ten times as much.
- **EPA** is the Player stats page's Total EPA: passes, runs and targets added up, as played. **EPA/game** divides it
  by the games with a snap on offense. Percentiles are within the position, since a quarterback's EPA isn't on a
  receiver's scale.
- **Snaps measure availability and trust, not quality.** For linemen and defenders they're the only measure here.
- **Trades after nflverse's last one** come from ESPN's text. On 2024 and 2025, where nflverse has every trade, this
  found 98 of the 119 trades with a player in them, with the right players each way in 97 and the right rounds in 75
  (`tools/validate_trades.py`).
""")
