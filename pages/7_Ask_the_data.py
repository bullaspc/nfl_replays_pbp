"""
The Ask the data page: a question about football history in plain words,
answered by an agent (Kimi by default) that queries the published datasets
with SQL, with the table and the queries behind the answer.

No data loading or agent logic of its own: ask_data.py has the tables, the
sandbox and the prompt. The flow is the AI summary's: a callback records the
question, the first run to get here hands it to a worker thread, and a
polling fragment collects the answer, so no rerun can drop it.
"""
import os
import time

import streamlit as st

import fresh  # reload modules a hot update left stale, before importing from them
fresh.reload_stale()
import ask_data
import game_summary
import leagues
import spoilers
from views import mobile_css

st.set_page_config(page_title="Ask the data", layout="wide", page_icon="🔎")
mobile_css()

_POLL_SECS = 2
_KEPT = 30  # questions kept on the page
EXAMPLES = {
    "NFL": ["What was Tom Brady's worst game by total EPA?",
            "Which team blew the biggest halftime lead in the playoffs?",
            "Best rushing games ever by a quarterback",
            "Which undrafted players have the most career receiving yards?",
            "Biggest upsets by point spread since 1999",
            "Who has made the most field goals of 55+ yards?"],
    "CFB": ["Joe Burrow's best games by total EPA in 2019",
            "Highest-scoring games between FBS teams since 2004",
            "Most rushing yards in a game last season",
            "Biggest upsets of a top-5 team by an unranked one",
            "Which teams had the best EPA per pass last season?"],
}


def _setting(name: str) -> str | None:
    """A setting from .streamlit/secrets.toml, else the environment."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # no secrets.toml
        pass
    return os.environ.get(name) or None


latest = ask_data.latest_season()
job = st.session_state.get("_ask_job")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Ask the data")
    league = leagues.LEAGUES[st.radio("League", list(leagues.LEAGUES), horizontal=True, key="_ask_league")]
    # The answers can name any finished game, so the season under way has its
    # spoiler line here too; lines set for other seasons on other pages count.
    spoilers.picker(league, latest, league.stamp(), "ask")
hidden = {s: w for (key, s), w in st.session_state["_spoiler"].items() if key == league.key and w is not None}

talks = st.session_state.setdefault("_ask_talks", {})
talk: list[ask_data.Exchange] = talks.get(league.key, [])

st.title("🔎 Ask the data")
st.caption(
    (f"NFL since {ask_data.FIRST_SEASON['NFL']}: every player's and team's games, play-by-play, scores and betting "
     "lines, draft, combine, contracts, injuries, snap counts, Next Gen Stats and charting"
     if league is leagues.NFL else
     f"College football since {ask_data.FIRST_SEASON['CFB']}: play-by-play, players' games, scores and rankings, "
     f"up to {ask_data.CFB_MAX_SEASONS} seasons of plays at a time")
    + ". The answers count every finished game"
    + (" except the ones you've hidden." if hidden else ": hide the weeks you haven't watched in the sidebar."))

providers = game_summary.configured_providers(_setting)


def _request(text: str) -> None:
    if text and text.strip():
        st.session_state["_ask_requested"] = (league.key, text.strip())


def _clear() -> None:
    st.session_state["_ask_talks"] = {**st.session_state["_ask_talks"], league.key: []}
    st.session_state.pop("_ask_error", None)


def _exchange(e: ask_data.Exchange, n: int) -> None:
    with st.chat_message("user", avatar="🗣️"):
        st.markdown(e.question)
    with st.chat_message("assistant", avatar="🔎"):
        st.markdown(e.answer)
        for r in e.shown():
            st.markdown(f"**{r.title}**")
            st.dataframe(r.df, hide_index=True, width="stretch")
            if r.more:
                st.caption(f"The first {ask_data.SHOWN_ROWS} rows.")
        if e.results:
            with st.expander(f"How it was found ({len(e.results)} "
                             f"{'query' if len(e.results) == 1 else 'queries'})", key=f"_ask_sql_{league.key}_{n}"):
                for r in e.results:
                    st.caption(f"{r.title} · {len(r.df)}{'+' if r.more else ''} rows")
                    st.code(r.sql, language="sql", wrap_lines=True)
        st.caption(e.model)


if not providers:
    st.info("Add `MOONSHOT_API_KEY` (Kimi) or `ANTHROPIC_API_KEY` (Claude) to "
            "`.streamlit/secrets.toml` or the environment to ask questions.")
    st.stop()

# A question sent while another is out, or for the other league, is dropped.
req = st.session_state.get("_ask_requested")
if req and job is None and req[0] == league.key:
    future, progress = ask_data.submit(req[1], league.key, next(iter(providers.values())), earlier=list(talk),
                                       hidden=hidden, post_week=spoilers.POSTSEASON)
    st.session_state["_ask_job"] = {"future": future, "progress": progress, "league": league.key,
                                    "question": req[1], "started": time.time()}
    st.session_state.pop("_ask_error", None)
    del st.session_state["_ask_requested"]
    st.rerun()  # redraw the inputs as busy, and start the fragment polling
st.session_state.pop("_ask_requested", None)

if not talk and job is None:
    st.markdown("Ask in plain words, in any language. For example:")
    with st.container(horizontal=True):
        for i, q in enumerate(EXAMPLES[league.key]):
            st.button(q, key=f"_ask_ex_{league.key}_{i}", on_click=_request, args=(q,))
for i, e in enumerate(talk):
    _exchange(e, i)


@st.fragment(run_every=_POLL_SECS if job is not None else None)
def _answer() -> None:
    """The question being answered, or why it failed."""
    job = st.session_state.get("_ask_job")
    if job and job["future"].done():
        try:
            res = job["future"].result()
        except Exception as e:  # SummaryError, or anything the worker didn't expect
            st.session_state["_ask_error"] = {
                "league": job["league"], "question": job["question"],
                "text": str(e) if isinstance(e, game_summary.SummaryError) else f"The question failed: {e}"}
        else:
            talks = st.session_state["_ask_talks"]
            st.session_state["_ask_talks"] = {
                **talks, job["league"]: (talks.get(job["league"], []) + [res])[-_KEPT:]}
        del st.session_state["_ask_job"]
        st.rerun()  # a full run: the inputs free up, and polling stops
    if job and job["league"] == league.key:
        with st.chat_message("user", avatar="🗣️"):
            st.markdown(job["question"])
        p = job["progress"]
        with st.status(f"🔎 {p.status}… ({time.time() - job['started']:.0f}s)", state="running", expanded=True):
            for step in list(p.steps):
                st.markdown(f"✓ {step}")
            st.caption("The first question on a dataset takes longer: its seasons are downloaded.")
    elif job:
        st.caption(f"Still answering a question about {'the NFL' if job['league'] == 'NFL' else 'college football'}.")
    err = st.session_state.get("_ask_error")
    if err and err["league"] == league.key:
        with st.chat_message("user", avatar="🗣️"):
            st.markdown(err["question"])
        st.error(err["text"])


_answer()

if talk and job is None:
    st.button("New conversation", on_click=_clear, help="Clears the questions above.")
st.chat_input("Ask about any player, team, game or season", key="_ask_box",
              max_chars=ask_data.QUESTION_MAX_CHARS, disabled=job is not None,
              on_submit=lambda: _request(st.session_state.get("_ask_box") or ""))
st.caption("An AI writes the queries and the answer, so check the table and the SQL when it matters. Data: nflverse, "
           "with FTN Data's charting (CC-BY-SA 4.0), Pro Football Reference's and Over The Cap's tables."
           if league is leagues.NFL else
           "An AI writes the queries and the answer, so check the table and the SQL when it matters. "
           "Data: sportsdataverse, from ESPN's feed.")
