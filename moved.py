"""The app moved to Google Cloud Run, at a custom domain. This stub keeps the old Streamlit
Community Cloud address working: every page here links to the same page at
the new address, with the old link's query string (league, season, game,
saved position, ...) passed along, so bookmarks open where they were."""
import urllib.parse

import streamlit as st

NEW_URL = "https://football.statsonacouch.uk"


def show(page: str = "") -> None:
    st.set_page_config(page_title="NFL Replay has moved", page_icon="🏈")
    qs = urllib.parse.urlencode(st.query_params.to_dict())
    target = f"{NEW_URL}/{page}" + (f"?{qs}" if qs else "")
    st.title("🏈 The app has moved")
    st.write("NFL Replay now lives at a new address. Please update your bookmark.")
    st.link_button("Open the new app", target, type="primary")
    st.code(NEW_URL, language=None)
    if qs:
        st.caption("The button opens the same game and position you had saved.")
