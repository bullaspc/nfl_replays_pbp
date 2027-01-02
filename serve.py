"""Cloud Run entrypoint: the replay app plus /sitemap.xml, /robots.txt and a
real <title> and meta description on each page.

`streamlit run serve.py` serves nfl_replay_app.py (and pages/) exactly as
`streamlit run nfl_replay_app.py` does; st.App only adds routes, which a plain
Streamlit app can't serve at the site's root. Streamlit sends every page the
same index.html ("<title>Streamlit</title>") and fills it in with JavaScript,
so each page in PAGES gets that file with its own title, description,
canonical URL and Open Graph tags, which search engines and link previews
read without running the app. Local runs can keep using nfl_replay_app.py.
SITE_URL (e.g. https://football.example.com) fixes the URLs written; without
it they follow the request's host and scheme (Cloud Run sends
X-Forwarded-Proto: https).
"""

import os
import re
from functools import lru_cache
from html import escape as html_escape
from pathlib import Path
from xml.sax.saxutils import escape

import streamlit as st
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route
from streamlit import file_util

HERE = Path(__file__).parent

# URL path -> (title, meta description). Descriptions stay under ~160
# characters, what search results show.
PAGES = {
    "/": (
        "Spoiler-free NFL & college football replays with live stats",
        "Replay NFL and college football games play by play without spoilers: "
        "the box score, EPA, win probability and drive charts unlock as you watch.",
    ),
    "/Team_stats": (
        "NFL & college football team stats: EPA, success rate, rankings",
        "Team season stats for the NFL and college football: EPA per play, success "
        "rate, opponent-adjusted rankings, schedules, charting and 4th-down decisions.",
    ),
    "/Player_stats": (
        "NFL & college football player stats: EPA leaders, Next Gen Stats",
        "Season leaderboards for every NFL and college football passer, rusher, receiver, "
        "defender, kicker and punter: EPA per play, usage and Next Gen Stats.",
    ),
    "/Matchup": (
        "NFL & college football matchup previews by the numbers",
        "Preview upcoming NFL and college football games: each offense against the "
        "other defense, injuries and lineups, down-and-distance splits and key players.",
    ),
    "/Season_simulation": (
        "NFL & college football playoff odds and season simulation",
        "The rest of the NFL and college football season simulated 10,000 times: "
        "playoff and title odds, projected standings, brackets and draft order.",
    ),
    "/Referee_crews": (
        "NFL referee crew stats: penalties by type, down and importance",
        "How many flags each NFL referee crew throws by penalty type, down and "
        "distance and importance, against the league, last season or the teams it had.",
    ),
    "/Mock_draft": (
        "2027 NFL mock draft consensus: rounds 1 to 3 from every analyst",
        "The 2027 NFL draft by consensus: each prospect's projected pick, round and "
        "likeliest team from many mock drafts, weighted by the analyst's reputation.",
    ),
    "/General_manager": (
        "NFL general manager: contracts, free agents, trades and draft value",
        "Every NFL team's contracts, free agents, trades and draft picks, and what its cap "
        "hits buy in snaps and EPA by player and by draft, free agency or trade.",
    ),
    "/Ask_the_data": (
        "Ask the data: NFL & college football history, answered with stats",
        "Ask any football question in plain words, from Tom Brady's worst game by EPA "
        "to the biggest upsets, and get the answer from decades of play-by-play data.",
    ),
}


# Pages that moved, so old links and search results still land: the season
# stats were one page, now Team stats and Player stats.
MOVED = {"/Season_stats": "/Team_stats"}


def page_paths() -> list[str]:
    """The site's page URLs: / and one per pages/ file, named as Streamlit
    names them ("1_Team_stats.py" -> "/Team_stats")."""
    paths = ["/"]
    for f in sorted((HERE / "pages").glob("*.py")):
        paths.append("/" + re.sub(r"^\d+_", "", f.stem))
    return paths


def _base(request) -> str:
    site = os.environ.get("SITE_URL")
    if site:
        return site.rstrip("/")
    # Read Cloud Run's forwarded scheme here: uvicorn trusts the header only
    # from localhost, so request.url says http behind Cloud Run's front end.
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    return f"{scheme}://{request.url.netloc}"


@lru_cache(maxsize=1)
def _index_html() -> str:
    return (Path(file_util.get_static_dir()) / "index.html").read_text(encoding="utf-8")


def page_head(title: str, description: str, url: str) -> str:
    t, d, u = (html_escape(x, quote=True) for x in (title, description, url))
    return (f"<title>{t}</title>\n"
            f'    <meta name="description" content="{d}" />\n'
            f'    <link rel="canonical" href="{u}" />\n'
            f'    <meta property="og:type" content="website" />\n'
            f'    <meta property="og:title" content="{t}" />\n'
            f'    <meta property="og:description" content="{d}" />\n'
            f'    <meta property="og:url" content="{u}" />')


def _page(path: str):
    title, description = PAGES[path]

    async def handler(request):
        html = _index_html()
        head = page_head(title, description, _base(request) + path)
        if "<title>Streamlit</title>" in html:
            html = html.replace("<title>Streamlit</title>", head, 1)
        else:  # a Streamlit release that changed its <title>
            html = html.replace("</head>", head + "\n  </head>", 1)
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    return Route(path, handler, methods=["GET", "HEAD"])


def _moved(old: str, new: str):
    async def handler(request):
        query = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(new + query, status_code=301)

    return Route(old, handler, methods=["GET", "HEAD"])


async def sitemap(request):
    base = _base(request)
    urls = "".join(f"  <url><loc>{escape(base + p)}</loc></url>\n" for p in page_paths())
    xml = ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
           f"{urls}</urlset>\n")
    return Response(xml, media_type="application/xml")


async def robots(request):
    return PlainTextResponse(f"User-agent: *\nAllow: /\n\nSitemap: {_base(request)}/sitemap.xml\n")


app = st.App(HERE / "nfl_replay_app.py", routes=[
    Route("/sitemap.xml", sitemap),
    Route("/robots.txt", robots),
    *(_page(p) for p in PAGES),
    *(_moved(old, new) for old, new in MOVED.items()),
])
