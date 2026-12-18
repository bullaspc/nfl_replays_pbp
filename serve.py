"""Cloud Run entrypoint: the replay app plus /sitemap.xml and /robots.txt.

`streamlit run serve.py` serves nfl_replay_app.py (and pages/) exactly as
`streamlit run nfl_replay_app.py` does; st.App only adds the two routes, which
a plain Streamlit app can't serve at the site's root. Local runs can keep
using nfl_replay_app.py. SITE_URL (e.g. https://football.example.com) fixes
the URLs written; without it they follow the request's host and scheme
(Cloud Run sends X-Forwarded-Proto: https).
"""

import os
import re
from pathlib import Path
from xml.sax.saxutils import escape

import streamlit as st
from starlette.responses import PlainTextResponse, Response
from starlette.routing import Route

HERE = Path(__file__).parent


def page_paths() -> list[str]:
    """The site's page URLs: / and one per pages/ file, named as Streamlit
    names them ("2_Season_stats.py" -> "/Season_stats")."""
    paths = ["/"]
    for f in sorted((HERE / "pages").glob("*.py")):
        paths.append("/" + re.sub(r"^\d+_", "", f.stem))
    return paths


def _base(request) -> str:
    return (os.environ.get("SITE_URL") or str(request.base_url)).rstrip("/")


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
])
