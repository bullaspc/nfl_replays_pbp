"""The app's entrypoint: the page menu in the top bar, over the replay
(nfl_replay_app.py) and the pages in app_pages/.

Run with:
    streamlit run app.py

The folder isn't called pages/ on purpose: Streamlit lists a folder of that
name in the sidebar by itself, and a server just started would open a link to
/Team_stats that way, without this menu. URLs stay the ones of the file names
("1_Team_stats.py" -> /Team_stats), which serve.py's routes and sitemap use.
On a phone Streamlit moves the same menu into the sidebar.
"""

from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent

# Menu heading -> its pages (file, name, icon). The pages under "" are links
# of their own, the other headings open a list: nine links side by side
# wouldn't fit a laptop.
MENU = {
    "": [
        ("nfl_replay_app.py", "Replay", "sports_football"),
        ("app_pages/7_Ask_the_data.py", "Ask the data", "search"),
    ],
    "Stats": [
        ("app_pages/1_Team_stats.py", "Team stats", "bar_chart"),
        ("app_pages/2_Player_stats.py", "Player stats", "person"),
        ("app_pages/5_Referee_crews.py", "Referee crews", "sports"),
    ],
    "Forecasts": [
        ("app_pages/3_Matchup.py", "Matchup", "compare_arrows"),
        ("app_pages/4_Season_simulation.py", "Season simulation", "casino"),
    ],
    "Front office": [
        ("app_pages/8_General_manager.py", "General manager", "work"),
        ("app_pages/6_Mock_draft.py", "Mock draft", "format_list_numbered"),
    ],
}


def menu() -> dict[str, list]:
    """MENU as st.navigation takes it, plus any app_pages/ file it leaves out
    (under "More"), so a new page is never unreachable."""
    pages = {section: [st.Page(HERE / file, title=title, icon=f":material/{icon}:",
                               default=file == "nfl_replay_app.py")
                       for file, title, icon in items]
             for section, items in MENU.items()}
    listed = {HERE / file for items in MENU.values() for file, _, _ in items}
    more = [st.Page(f) for f in sorted((HERE / "app_pages").glob("*.py")) if f not in listed]
    return pages | ({"More": more} if more else {})


st.navigation(menu(), position="top").run()
