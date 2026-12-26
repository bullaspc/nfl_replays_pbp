"""
The Mock draft page: the next NFL draft's consensus, rounds 1 to 3, from
every analyst's latest mock, each weighed by reputation and age: a player's
pick, round and likeliest team, with his school and class.

No data loading or stat logic of its own: mock_drafts.py reads the stored
mocks (models/mock_drafts.csv, no calls to the sites) and combines them.
"""
from datetime import datetime, timezone

import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import mock_drafts as md
from views import mobile_css, section_nav, stat_table

st.set_page_config(page_title="Mock draft", layout="wide", page_icon="📋")
mobile_css()  # the section links' sticky row


@st.cache_data(show_spinner=False)
def _archive(changed: float):
    """The stored mocks, read again when the file changes."""
    return md.read_archive()


archive = _archive(md.ARCHIVE.stat().st_mtime if md.ARCHIVE.exists() else 0.0)
if archive.empty:
    st.title("📋 NFL mock draft consensus")
    st.error("No stored mocks (models/mock_drafts.csv): run tools/build_mock_drafts.py.")
    st.stop()
today = datetime.now(timezone.utc).date()

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Mock draft")
    drafts = sorted(archive["draft_year"].unique(), reverse=True)
    draft_year = int(st.selectbox("Draft", drafts, key="_md_draft"))
    mocks = md.latest_mocks(archive, draft_year)
    # A past draft's mocks keep the ages they had when last read.
    as_of = min(today, datetime.fromisoformat(mocks["as_of"].max()).date()) if draft_year < max(drafts) else today
    everyone = md.mock_list(mocks, as_of)
    out = st.multiselect("Leave out mocks", list(everyone["label"]), key=f"_md_out_{draft_year}",
                         placeholder="None")
    reputation = st.checkbox("Weigh by reputation", True, key="_md_reputation",
                             help="Off: every mock counts the same.")
    recency = st.checkbox("Newer mocks count more", True, key="_md_recency",
                          help=f"A mock's weight halves every {md.HALF_LIFE_DAYS} days.")
labels = [md.mock_label(s, a) for s, a in zip(mocks["source"], mocks["author"])]
mocks = mocks[[label not in out for label in labels]].reset_index(drop=True)
listed = md.mock_list(mocks, as_of, reputation, recency)
used = listed[listed["weight"] > 0]
board = md.consensus(mocks, as_of, reputation, recency)

st.title(f"📋 {draft_year} NFL mock draft consensus")
if board.empty:
    st.info(f"No mock to count: all are left out or older than {md.MAX_AGE_DAYS} days.")
    st.stop()
deep = [int((used["rounds"] >= r).sum()) for r in (2, 3)]
st.caption(f"{len(used)} mocks, updated {used['published'].min()} to {used['published'].max()} · "
           f"{deep[0]} go past round 1 and {deep[1]} into round 3, so later rounds rest on fewer opinions")
section_nav([("Consensus", "consensus"), ("By team", "teams"), ("Every mock", "mocks"),
             ("Weights", "weights"), ("How it works", "how")])


def _team(abbr) -> str:
    return md.NICKNAMES.get(abbr, abbr or "—")


def _bar(share) -> str:
    """A share as a bar behind its number."""
    pct = max(0.0, min(1.0, float(share))) * 100
    return f"background:linear-gradient(90deg, rgba(20,150,140,0.35) {pct:.0f}%, transparent {pct:.0f}%)"


# ---------- Consensus ----------
st.subheader("Consensus", anchor="consensus")
left, right = st.columns([1, 2])
with left:
    rounds = st.segmented_control("Rounds", [1, 2, 3], default=[1], selection_mode="multi", key="_md_rounds",
                                  format_func=lambda r: f"Round {r}")
with right:
    positions = st.multiselect("Positions", sorted(board["Pos"].dropna().unique()), key="_md_pos", placeholder="All")
shown = board[board["Rd"].isin(rounds or [1, 2, 3])]
if positions:
    shown = shown[shown["Pos"].isin(positions)]
if shown.empty:
    st.info("Nobody at these positions in these rounds.")
else:
    table = shown.assign(
        Team=shown["Team"].map(_team), Class=shown["Class"].fillna("—"),
        Range=[f"{a}–{b}" if a != b else str(a) for a, b in zip(shown["High"], shown["Low"])],
        Mocks=[f"{n} of {k}" for n, k in zip(shown["Mocks"], shown["Of"])],
    )[["Pick", "Rd", "Player", "Pos", "School", "Class", "Team", "Team %", "Also", "Avg", "Range", "R1 %", "Mocks"]]
    stat_table(table.style.format({"Team %": "{:.0%}", "R1 %": "{:.0%}", "Avg": "{:.1f}"})
               .map(_bar, subset=["Team %", "R1 %"]), hide_index=True)
st.caption("Pick: his place in the consensus, and Rd its round. Team: the one most of the mocks' weight sends "
           "him to, Team % its share among the mocks that list him, Also the next one. Avg: his average pick. "
           "Range: his highest and lowest pick in any mock. R1 %: the weight of the mocks that have him in "
           "round 1. Class: as this season's roster lists it, so redshirts aren't marked.")

# ---------- By team ----------
st.subheader("By team", anchor="teams")
targets = md.team_targets(mocks, as_of, reputation, recency)
team = st.selectbox("Team", sorted(targets["Team"].unique(), key=_team), format_func=_team, key="_md_team")
his = targets[targets["Team"] == team]
for col, rnd in zip(st.columns(3), (1, 2, 3)):
    with col:
        st.markdown(f"**Round {rnd}**")
        rows = his[his["Rd"] == rnd].head(8)
        if rows.empty:
            st.caption("No pick here in these mocks.")
        else:
            stat_table(rows[["Player", "Pos", "School", "Share"]].style.format({"Share": "{:.0%}"})
                       .map(_bar, subset=["Share"]), hide_index=True)
st.caption("Share: the weight of the mocks covering that round that give him to this team in it. A team with "
           "two picks in a round can add up to more than 100%.")

# ---------- Every mock ----------
st.subheader("Every mock", anchor="mocks")
with st.expander("Where each mock takes the players above", key="_md_exp_mocks", on_change="ignore"):
    if not shown.empty:
        stat_table(md.pick_matrix(mocks, shown, as_of, reputation, recency), hide_index=True)
        st.caption("Pick and team in each mock, heaviest first; blank: he isn't in it.")

# ---------- Weights ----------
st.subheader("Mocks and weights", anchor="weights")
weights = listed.assign(Mock=listed["label"], Updated=listed["published"], Picks=listed["picks"],
                        Reputation=listed["reputation"], Weight=listed["share"],
                        Why=listed["reputation"].map(md.WEIGHT_NOTES).fillna(""))
stat_table(weights[["Mock", "Updated", "Picks", "Reputation", "Weight", "Why"]].style
           .format({"Reputation": "{:.2f}", "Weight": "{:.1%}"}).map(_bar, subset=["Weight"]),
           hide_index=True, pin="Mock")
st.markdown("Read them: " + " · ".join(f"[{r.label}]({r.url})" for r in listed.itertuples()))

st.markdown("<span id='how'></span>", unsafe_allow_html=True)
with st.expander("How it works", key="_md_exp_how", on_change="ignore"):
    st.markdown(f"""
- **Weight** = reputation × age: it halves every {md.HALF_LIFE_DAYS} days, and past {md.MAX_AGE_DAYS} days a mock
  isn't counted. At most {md.PER_SOURCE_MAX} writers per site count ({md.PER_SOURCE["CBS Sports"]} for CBS Sports).
- **Reputation is a judgement**, not a measured accuracy: national analysts who grade the class on film count most,
  mocks a program fills in from a big board least. Turn it off in the sidebar to see what it changes.
- **Players are ranked by their average pick.** A mock that doesn't list a player only says he goes after its last
  pick: it counts as {md.MISS_FACTOR:.2f} × that pick, or as the deeper mocks' average if that's later.
- **The team is the likeliest one player by player**, so two players can share a team and a team can be missing;
  it isn't a mock draft of its own. The draft order still changes every week of the season.
- **Not included**: sites that turn automated readers away (ESPN, Yahoo, Bleacher Report, Pro Football Network,
  NFL Mock Draft Database) and paywalled mocks (The Athletic).
- The mocks are read once a week and stored, so this page makes no calls to those sites.
""")
