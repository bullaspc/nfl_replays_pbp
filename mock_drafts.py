"""
NFL mock drafts and their consensus, for the Mock draft page. No Streamlit.

The readers fetch each site's latest mock for a draft (its first
`MAX_PICK` picks, three rounds at most) into `MOCK_COLS`; they are for
tools/build_mock_drafts.py, which keeps every version of every mock in
models/mock_drafts.csv, so the app itself makes no calls to those sites.
`consensus()` weighs the mocks by `WEIGHTS` (the analyst's reputation) and by
age, and gives each player a consensus pick, round and likeliest team.

Sites whose robots.txt turns AI agents away (NFL Mock Draft Database, Yahoo,
Bleacher Report, Sporting News, ESPN's as the ABC stations carry them), that
block bots (Pro Football Network) or are paywalled (The Athletic) are left
out on purpose. A mock published as an article with one heading per pick
("1. Miami Dolphins: QB Drew Mestemaker, Oklahoma State") needs only an
`ARTICLES` entry.

Outside leagues._CODE_FILES, so changing it doesn't rebuild the season store.
"""
from __future__ import annotations

import difflib
import html
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests

import cfb_feed
from replay_core import CLASS_YEARS, player_key

ARCHIVE = Path(__file__).resolve().parent / "models" / "mock_drafts.csv"
# One row per pick of a mock. published: the day the site says the mock was
# last updated (as_of, the day it was read, where it doesn't say).
MOCK_COLS = ["source", "author", "published", "url", "pick", "nfl_team", "name", "pos", "school", "class"]
ARCHIVE_COLS = ["draft_year", "as_of", *MOCK_COLS]
# The last pick of rounds 1–3 (the third's compensatory picks come to about 100).
ROUND_ENDS = (32, 64, 100)
MAX_PICK = ROUND_ENDS[-1]
# A page with fewer picks than this isn't a mock (a layout the reader no longer knows).
MIN_PICKS = 20
# At least this share of the picks up to the last one read must have parsed:
# a player lost to a parsing hole would count as one the mock passed on.
MIN_COMPLETE = 0.9
# Mocks counted per outlet, the newest ones (CBS's page has four analysts):
# a site with a dozen writers mustn't outvote the others.
PER_SOURCE, PER_SOURCE_MAX = {"CBS Sports": 4}, 2

# ---------- reputation ----------
# How much each mock counts, by (source, author), else by source, else
# DEFAULT_WEIGHT. A judgement, not a fit: 1.0 for national analysts who grade
# the class on film and talk to teams, less for independent sites, least for
# a mock a program fills in from a big board and team needs.
WEIGHTS = {
    ("CBS Sports", "Ryan Wilson"): 1.0,
    ("CBS Sports", "Mike Renner"): 1.0,
    "PFF": 1.0,
    "CBS Sports": 0.85,
    ("Walter Football", "Charlie Campbell"): 0.8,
    "Walter Football": 0.7,
    "Tankathon": 0.6,
    "Footballguys": 0.6,
    "Sports Illustrated": 0.6,
    "A to Z Sports": 0.5,
    "NFL Mocks": 0.4,
    "NFL Spin Zone": 0.4,
    "Drafttek": 0.4,
}
DEFAULT_WEIGHT = 0.5
WEIGHT_NOTES = {
    1.0: "National analyst: grades the class on film, talks to teams",
    0.85: "National outlet's other analysts",
    0.8: "Independent, with league sources",
    0.7: "Long-running independent mock",
    0.6: "Specialist site or national outlet's contributors",
    0.5: "Smaller outlet",
    0.4: "Fan network, or filled in by a program",
}
# A mock's weight halves every HALF_LIFE_DAYS since it was updated, and past
# MAX_AGE_DAYS it isn't counted.
HALF_LIFE_DAYS = 30
MAX_AGE_DAYS = 75
# A mock that doesn't list a player counts as a pick this far past its own
# last pick (32 → 40, 100 → 125), or where the deeper mocks have him if later.
MISS_FACTOR = 1.25

_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/126.0 Safari/537.36"}

# ---------- NFL teams ----------
# nflverse's abbreviations (the rest of the app's), found by nickname, by the
# city where a site writes only that, or by the site's own abbreviation.
_NICKS = {
    "cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR",
    "bears": "CHI", "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN",
    "lions": "DET", "packers": "GB", "texans": "HOU", "colts": "IND", "jaguars": "JAX",
    "chiefs": "KC", "rams": "LA", "chargers": "LAC", "raiders": "LV", "dolphins": "MIA",
    "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG", "jets": "NYJ",
    "eagles": "PHI", "steelers": "PIT", "seahawks": "SEA", "49ers": "SF", "buccaneers": "TB",
    "titans": "TEN", "commanders": "WAS",
}
_CITIES = {
    "arizona": "ARI", "atlanta": "ATL", "baltimore": "BAL", "buffalo": "BUF", "carolina": "CAR",
    "chicago": "CHI", "cincinnati": "CIN", "cleveland": "CLE", "dallas": "DAL", "denver": "DEN",
    "detroit": "DET", "green bay": "GB", "houston": "HOU", "indianapolis": "IND",
    "jacksonville": "JAX", "kansas city": "KC", "la rams": "LA", "la chargers": "LAC",
    "las vegas": "LV", "miami": "MIA", "minnesota": "MIN", "new england": "NE",
    "new orleans": "NO", "ny giants": "NYG", "ny jets": "NYJ", "philadelphia": "PHI",
    "pittsburgh": "PIT", "seattle": "SEA", "san francisco": "SF", "tampa bay": "TB",
    "tennessee": "TEN", "washington": "WAS",
}
_ABBRS = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "GNB": "GB", "KAN": "KC", "NWE": "NE", "NOR": "NO",
          "SFO": "SF", "TAM": "TB", "LVR": "LV", **{a: a for a in _NICKS.values()}}
_TEAM_WORD = re.compile("|".join(sorted(map(re.escape, [*_NICKS, *_CITIES]), key=len, reverse=True)))


NICKNAMES = {abbr: nick.capitalize() for nick, abbr in _NICKS.items()}


def nfl_abbr(text) -> str | None:
    """The NFL team a text names first ("New York Jets (from Colts)" → NYJ,
    "LA Chargers" → LAC, "lar" → LA); None if it names none."""
    if not isinstance(text, str) or not text.strip():
        return None
    if text.strip().upper() in _ABBRS:
        return _ABBRS[text.strip().upper()]
    m = _TEAM_WORD.search(text.lower())
    return (_NICKS.get(m.group(0)) or _CITIES[m.group(0)]) if m else None


# ---------- positions and classes ----------
_POS = {"DE": "EDGE", "ED": "EDGE", "DE/OLB": "EDGE", "OLB/DE": "EDGE", "EDGE/OLB": "EDGE",
        "DT": "DL", "IDL": "DL", "DI": "DL", "NT": "DL", "T": "OT", "OL": "OT", "OG": "G",
        "IOL": "G", "OC": "C", "HB": "RB", "ILB": "LB", "OLB": "LB", "FS": "S", "SS": "S",
        "SAF": "S", "DB": "CB"}
_POS_KNOWN = {"QB", "RB", "FB", "WR", "TE", "OT", "G", "C", "EDGE", "DL", "LB", "CB", "S", "K", "P",
              "ATH", *_POS}
_CLASS = {"fr": "Fr", "fresh": "Fr", "freshman": "Fr", "so": "So", "soph": "So", "sophomore": "So",
          "jr": "Jr", "junior": "Jr", "sr": "Sr", "senior": "Sr"}


def norm_pos(pos) -> str:
    """A position as the consensus groups it: "Edge", "DE" → EDGE; "DL3T",
    "DT" → DL; "OLB" → LB."""
    if not isinstance(pos, str):
        return ""
    p = re.sub(r"\s+", "", pos.upper())
    p = re.sub(r"^DL\d.*$", "DL", p)
    p = {"3-4OLB": "EDGE", "3-4DE": "DL", "4-3DE": "EDGE", "4-3OLB": "LB"}.get(p, p)
    if p not in _POS and "/" in p:  # "OT/IOL": the first one
        p = p.split("/")[0]
    return _POS.get(p, p)


def norm_class(text) -> str | None:
    """A class year as the app writes it (Fr/So/Jr/Sr); "RS Soph" → So."""
    if not isinstance(text, str):
        return None
    word = re.sub(r"[^a-z ]", "", text.lower()).replace("rs", " ").replace("redshirt", " ").split()
    return _CLASS.get(word[-1]) if word else None


_SCHOOLS = {"Miami (FL)": "Miami", "Miami (Fla.)": "Miami", "Miami (Fla)": "Miami", "Miami FL": "Miami",
            "Miss State": "Mississippi State", "Miss. State": "Mississippi State", "Cal": "California",
            "Pitt": "Pittsburgh", "Mississippi": "Ole Miss", "USF": "South Florida"}


def norm_school(name) -> str:
    """A school under one name however a site writes it ("Arizona St." →
    Arizona State, "Miami (Fla.)" → Miami)."""
    if not isinstance(name, str):
        return ""
    name = re.sub(r"\bSt\.?$", "State", name.strip())
    return _SCHOOLS.get(name, name)


# Players some sites list under another first name, as `player_key`s.
_SAME_PLAYER = {"samuelomosigho": "sammyomosigho", "taejohnson": "brauntaejohnson"}
# Names this alike (difflib) from one school at one position are one player
# misspelled ("Kyngstonn Villiamu-Asa", "Will Heidt").
_ALIKE = 0.88


def one_name_each(mocks: pd.DataFrame) -> pd.DataFrame:
    """The mocks with every player under one spelling, the one most mocks use."""
    key = mocks["name"].map(player_key).replace(_SAME_PLAYER)
    who = pd.DataFrame({"key": key, "school": mocks["school"], "pos": mocks["pos"]})
    seen = who["key"].value_counts()
    same = {}
    for _, g in who.drop_duplicates().groupby(["school", "pos"]):
        kept = []
        for k in sorted(set(g["key"]), key=lambda k: (-seen[k], k)):
            match = next((o for o in kept if difflib.SequenceMatcher(None, k, o).ratio() >= _ALIKE), None)
            if match:
                same[k] = match
            else:
                kept.append(k)
    key = key.replace(same)
    spelled = mocks["name"].str.replace("’", "'").groupby(key).agg(lambda s: s.value_counts().index[0])
    return mocks.assign(name=key.map(spelled))


def round_of(pick) -> int | None:
    """The round a pick number is in (1–3; None past `MAX_PICK`)."""
    if pd.isna(pick):
        return None
    for rnd, end in enumerate(ROUND_ENDS, 1):
        if pick <= end:
            return rnd
    return None


# ---------- reading the sites ----------
def _get(url: str, timeout: float = 30) -> str:
    r = requests.get(url, headers=_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.content.decode("utf-8", "replace")


def _text(markup: str) -> str:
    """The text of a piece of HTML, on one line."""
    markup = re.sub(r"(?s)<(script|style)[^>]*>.*?</\1>", " ", markup)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", markup))).strip()


def _no_mock() -> pd.DataFrame:
    return pd.DataFrame(columns=MOCK_COLS)


def _mock(rows: list[dict], source: str, author: str, published, url: str) -> pd.DataFrame:
    """The picks read from one mock as `MOCK_COLS`: the first of each pick
    number up to `MAX_PICK`; empty under `MIN_PICKS` picks."""
    df = pd.DataFrame(rows)
    if df.empty:
        return _no_mock()
    df = df.dropna(subset=["pick", "name"])
    df = df[(df["pick"] >= 1) & (df["pick"] <= MAX_PICK) & (df["name"].str.strip() != "")]
    df = df.drop_duplicates("pick").sort_values("pick")
    if len(df) < MIN_PICKS or len(df) < MIN_COMPLETE * df["pick"].max():
        return _no_mock()
    df = df.assign(source=source, author=author, published=published, url=url,
                   school=df["school"].map(norm_school))
    for col in MOCK_COLS:
        if col not in df.columns:
            df[col] = None
    return df[MOCK_COLS].reset_index(drop=True)


def _day(text, today: date) -> str | None:
    """A site's date as YYYY-MM-DD: an ISO timestamp, "12/21/26" or a bare
    "12/23", which is the latest such day not after `today`."""
    if not isinstance(text, str):
        return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        return m.group(0)
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text)
    if not m:
        return None
    month, day = int(m.group(1)), int(m.group(2))
    try:
        if m.group(3):
            year = int(m.group(3))
            return date(year + 2000 if year < 100 else year, month, day).isoformat()
        d = date(today.year, month, day)
        return (d if d <= today else date(today.year - 1, month, day)).isoformat()
    except ValueError:
        return None


_PICK_NUMBER = re.compile(r"^(?:Pick\s*)?(?:No\.\s*)?(\d{1,3})\s*(?:[.):]|[-—–]\s)\s*(.+)$", re.I)
_SEP = r"[:\-—–]"
# The team a line opens with, any note on how it got the pick, the separator.
_LEAD_TEAM = re.compile(
    rf"^(?:\W*(?:projected\s+)?trade\W*)?((?:[A-Z][\w.]*\s+){{0,2}}?(?:{'|'.join(n.title() for n in _NICKS)}))\b"
    rf"(?:\s*\([^)]*\)|\s+(?:from|via)\s[^:—–]*?(?=\s*{_SEP}))?\s*{_SEP}?\s*", re.I)


def parse_pick_line(text: str) -> dict | None:
    """A pick written on one line, as mock articles head each one: "1. Miami
    Dolphins: QB Drew Mestemaker, Oklahoma State", "3. Tennessee Titans (from
    NYJ) — Colin Simmons, EDGE, Texas" or "Pick 1 - Jeremiah Smith, WR, Ohio
    State, Miami Dolphins"; None for any other line."""
    m = _PICK_NUMBER.match(text.strip())
    if not m:
        return None
    lead = _LEAD_TEAM.match(m.group(2))
    rest = m.group(2)[lead.end():] if lead else m.group(2)
    parts = [p.strip() for p in rest.split(",") if p.strip()]
    team = nfl_abbr(lead.group(1)) if lead else None
    if team is None and len(parts) >= 4:
        team = nfl_abbr(parts.pop())
    if team is None or len(parts) < 2:
        return None
    if len(parts) >= 3 and norm_pos(parts[1]) in _POS_KNOWN:
        name, pos, school = parts[0], parts[1], parts[2]
    else:
        first, _, name = parts[0].partition(" ")
        if norm_pos(first) not in _POS_KNOWN or not name:
            return None
        pos, school = first, parts[1]
    school = re.sub(r"\s*(?:\((?!FL|OH).*|\*.*)$", "", school).strip()
    return {"pick": int(m.group(1)), "nfl_team": team, "name": name.strip(), "pos": norm_pos(pos),
            "school": school}


def table_picks(markup: str) -> list[dict]:
    """The picks an article lists in tables: pick, team, player, position, school."""
    rows = []
    for tr in re.findall(r"(?s)<tr[^>]*>(.*?)</tr>", markup):
        cells = [_text(c) for c in re.findall(r"(?s)<t[dh][^>]*>(.*?)</t[dh]>", tr)]
        if len(cells) < 5 or not re.fullmatch(r"\d{1,3}\.?", cells[0]):
            continue
        team = nfl_abbr(cells[1])
        if team and norm_pos(cells[3]) in _POS_KNOWN:
            rows.append({"pick": int(cells[0].rstrip(".")), "nfl_team": team, "name": cells[2],
                         "pos": norm_pos(cells[3]), "school": cells[4]})
    return rows


def read_tankathon(draft_year: int, today: date) -> pd.DataFrame:
    """Tankathon's mock draft (three rounds), only while the site is on `draft_year`."""
    rows = []
    for pick, _alt, src, name, pos_school in cfb_feed._tankathon_rows(
            _get(cfb_feed.TANKATHON_MOCK_URL), draft_year):
        nfl = re.search(r"/nfl/([a-z]+)\.svg", src)
        pos, _, school = (s.strip() for s in pos_school.partition("|"))
        rows.append({"pick": int(pick), "nfl_team": nfl_abbr(nfl.group(1)) if nfl else None,
                     "name": name, "pos": norm_pos(pos), "school": school})
    return _mock(rows, "Tankathon", "", today.isoformat(), cfb_feed.TANKATHON_MOCK_URL)


WALTER_URL = "https://walterfootball.com/draft{year}{who}{page}.php"
_WALTER_PICK = re.compile(r'(?s)class="player-info[^"]*"\s+data-number="(\d+)"[^>]*>(.*?)</strong>')
_CHARLIE_PICK = re.compile(r'(?s)class="pick-number">\s*(\d+)\.?\s*</span>(.*?)</tr>')


def _walter_pages(draft_year: int, who: str) -> list[str]:
    """The mock's pages (round 1 in two, then a page per round) until one is missing."""
    pages = []
    for suffix in ("", "_1", "_2", "_3"):
        try:
            pages.append(_get(WALTER_URL.format(year=int(draft_year), who=who, page=suffix)))
        except requests.RequestException:
            break
    return pages


def read_walter(draft_year: int, today: date) -> pd.DataFrame:
    """Walt's mock on Walter Football."""
    pages = _walter_pages(draft_year, "")
    rows = []
    for page in pages:
        for number, block in _WALTER_PICK.findall(page):
            line = parse_pick_line(f"{number}. {_text(block)}")
            if line:
                rows.append(line)
    updated = re.search(r"by\s*<strong>Walt</strong>[^<]*Updated\s*([\d/]+)", pages[0]) if pages else None
    return _mock(rows, "Walter Football", "Walt", _day(updated.group(1), today) if updated else None,
                 WALTER_URL.format(year=int(draft_year), who="", page=""))


def read_charlie(draft_year: int, today: date) -> pd.DataFrame:
    """Charlie Campbell's mock on Walter Football."""
    pages = _walter_pages(draft_year, "charlie")
    rows = []
    for page in pages:
        for number, block in _CHARLIE_PICK.findall(page):
            line = parse_pick_line(f"{number}. {_text(block)}")
            if line:
                rows.append(line)
    updated = (re.search(rf"(?s){int(draft_year)} Mock Draft[^<]*</div>\s*<div[^>]*>[^<]*Updated\s*([\d/]+)", pages[0])
               or re.search(r"Charlie Campbell.{0,400}?Updated\s*([\d/]+)", pages[0], re.S)) if pages else None
    return _mock(rows, "Walter Football", "Charlie Campbell",
                 _day(updated.group(1), today) if updated else None,
                 WALTER_URL.format(year=int(draft_year), who="charlie", page=""))


DRAFTTEK_URL = "https://www.drafttek.com/{year}-NFL-Mock-Draft/{year}-NFL-Mock-Draft-Round-{page}.asp"
_DRAFTTEK_PICK = re.compile(
    r'(?s)class="pick-num">\s*(\d+)\s*<.*?class="pick-team-name[^"]*">([^<]*)<'
    r'.*?class="pick-player-name[^"]*">([^<]*)<.*?class="pick-school-pos">\s*<span>([^<]*)</span>'
    r'.*?<span>([^<]*)</span>\s*</div>')


def read_drafttek(draft_year: int, today: date) -> pd.DataFrame:
    """Drafttek's mock, which its simulator fills in from its big board and
    team needs (round 1, then rounds 2–3 on one page)."""
    rows = []
    for page in ("1", "2"):
        try:
            markup = _get(DRAFTTEK_URL.format(year=int(draft_year), page=page))
        except requests.RequestException:
            break
        cards = [_DRAFTTEK_PICK.search(card) for card in re.split(r'class="pick-card', markup)[1:]]
        for pick, team, name, school, pos in (m.groups() for m in cards if m):
            rows.append({"pick": int(pick), "nfl_team": nfl_abbr(team), "name": html.unescape(name).strip(),
                         "pos": norm_pos(pos), "school": html.unescape(school).strip()})
    return _mock(rows, "Drafttek", "", today.isoformat(), DRAFTTEK_URL.format(year=int(draft_year), page="1"))


CBS_URL = "https://www.cbssports.com/nfl/draft/mock-draft/"
_CBS_ROW = re.compile(
    r'(?s)<td[^>]*cell-rank[^>]*>\s*(\d+)\s*</td>(.*?)Player Names\|[^"]*">([^<]*)</a>'
    r'.*?College Team Names\|[^"]*">([^<]*)</a>\s*,?\s*([^<]*)<.*?</td>\s*<td[^>]*>\s*([^<]*?)\s*</td>')


def read_cbs(draft_year: int, today: date) -> list[pd.DataFrame]:
    """Each CBS Sports analyst's first round, from its mock drafts page
    (which also gives the players' classes)."""
    page = _get(CBS_URL, timeout=60)
    if f"{int(draft_year)} NFL Mock Draft" not in page:
        return []
    mocks = []
    for column in page.split('class="MockDraft-column"')[1:]:
        author = re.search(r'HeadshotAndName-link">([^<]*)<', column)
        updated = re.search(r"Updated:\s*([\d/]+)", column)
        link = re.search(r'MockDraft-analysis">\s*<a href="([^"]+)"', column)
        rows = []
        for pick, cells, name, school, cls, pos in _CBS_ROW.findall(column):
            team = re.search(r"/nfl/teams/([A-Z]+)/", cells)
            rows.append({"pick": int(pick), "nfl_team": nfl_abbr(team.group(1)) if team else None,
                         "name": html.unescape(name).strip(), "pos": norm_pos(pos),
                         "school": html.unescape(school).strip(), "class": norm_class(cls)})
        mocks.append(_mock(rows, "CBS Sports", author.group(1).strip() if author else "",
                           _day(updated.group(1), today) if updated else None,
                           urljoin(CBS_URL, link.group(1)) if link else CBS_URL))
    return mocks


# Mocks published as articles: the newest links on `index` matching `link`
# ({year} is the draft's) are read with `parse_pick_line` over their
# headings, plus any table of picks. One that copies another analyst's mock
# or covers one team doesn't count (`_NOT_OWN`, `MIN_PICKS`).
ARTICLES = [
    {"source": "PFF", "index": "https://www.pff.com/draft",
     "link": r"/news/draft-(?:[a-z0-9]+-)*?mock-draft-[a-z0-9-]*"},
    {"source": "Sports Illustrated", "index": "https://www.si.com/nfl/draft/onsi/mock-drafts",
     "link": r"https://www\.si\.com/nfl/draft/onsi/[a-z-]+/[a-z0-9-]*{year}-nfl-mock-draft[a-z0-9-]*"},
    {"source": "Footballguys", "index": "https://www.footballguys.com/articles",
     "link": r"https://www\.footballguys\.com/article/{year}-nfl-draft-[a-z0-9-]*mock[a-z0-9-]*"},
    {"source": "A to Z Sports", "index": "https://atozsports.com/nfl-draft/",
     "link": r"https://atozsports\.com/nfl-draft/[a-z0-9-]*{year}-nfl-mock-draft[a-z0-9-]*/"},
    {"source": "NFL Mocks", "index": "https://nflmocks.com/mock-drafts",
     "link": r"https://nflmocks\.com/{year}-nfl-mock-draft[a-z0-9-]*"},
    {"source": "NFL Spin Zone", "index": "https://nflspinzone.com/nfl-draft",
     "link": r"https://nflspinzone\.com/{year}-nfl-mock-draft[a-z0-9-]*"},
]
ARTICLES_READ = 6
_NOT_OWN = re.compile(r"simulator|fields-yates|mel-kiper|jordan-reid|daniel-jeremiah")
_HEADING = re.compile(r"(?s)<(h[2-4]|strong|b)\b[^>]*>(.*?)</\1>")


def _author(markup: str) -> str:
    for block in re.findall(r'(?s)<script[^>]*application/ld\+json[^>]*>(.*?)</script>', markup):
        try:
            data = json.loads(block)
        except ValueError:
            continue
        for item in (data.get("@graph", [data]) if isinstance(data, dict) else data):
            author = item.get("author") if isinstance(item, dict) else None
            author = author[0] if isinstance(author, list) and author else author
            if isinstance(author, dict) and author.get("name"):
                return str(author["name"])
    m = re.search(r'<meta name="author" content="([^"]+)"', markup)
    return html.unescape(m.group(1)) if m else ""


def _one_article(source: str, url: str, draft_year: int, today: date) -> pd.DataFrame:
    try:
        page = _get(url, timeout=60)
    except requests.RequestException:
        return _no_mock()
    title = re.search(r"(?s)<title[^>]*>(.*?)</title>", page)
    if not title or str(int(draft_year)) not in title.group(1):
        return _no_mock()
    rows = [line for line in (parse_pick_line(_text(h)) for _tag, h in _HEADING.findall(page)) if line]
    published = (re.search(r'"datePublished"\s*:\s*"([^"]+)"', page)
                 or re.search(r'published_time"[^>]*content="([^"]+)"', page)
                 or re.search(r"(?i)(?:published|updated|posted)[^<>\d]{0,20}(\d{1,2}/\d{1,2}(?:/\d{2,4})?)", page))
    return _mock(rows + table_picks(page), source, _author(page),
                 _day(published.group(1), today) if published else None, url)


def read_article(entry: dict, draft_year: int, today: date) -> list[pd.DataFrame]:
    """Each author's newest mock among the `ARTICLES_READ` newest an
    `ARTICLES` entry's index page links to."""
    index = _get(entry["index"], timeout=60)
    links = dict.fromkeys(urljoin(entry["index"], m.group(0))
                          for m in re.finditer(entry["link"].format(year=int(draft_year)), index))
    links = [u for u in links if not _NOT_OWN.search(u)][:ARTICLES_READ]
    with ThreadPoolExecutor(3) as pool:
        mocks = list(pool.map(lambda u: _one_article(entry["source"], u, draft_year, today), links))
    mocks = sorted((m for m in mocks if not m.empty), key=lambda m: m["published"].iloc[0] or "", reverse=True)
    newest = {}
    for m in mocks:
        newest.setdefault(m["author"].iloc[0], m)
    return list(newest.values())


def read_all(draft_year: int, today: date | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Every site's latest mock for `draft_year` (`MOCK_COLS`), and what went
    wrong per site that gave none."""
    today = today or datetime.now(timezone.utc).date()
    readers = {"Tankathon": read_tankathon, "Walter Football (Walt)": read_walter,
               "Walter Football (Charlie Campbell)": read_charlie, "Drafttek": read_drafttek,
               "CBS Sports": read_cbs,
               **{e["source"]: (lambda y, t, e=e: read_article(e, y, t)) for e in ARTICLES}}
    mocks, failed = [], {}

    def run(reader):
        try:
            return reader(draft_year, today)
        except Exception as e:  # a site down or redesigned mustn't lose the others
            return e

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(run, readers.values()))
    for label, got in zip(readers, results):
        if isinstance(got, Exception):
            failed[label] = f"{type(got).__name__}: {got}"
            continue
        got = [m for m in (got if isinstance(got, list) else [got]) if not m.empty]
        if not got:
            failed[label] = "no mock found"
        mocks += got
    for m in mocks:
        m["published"] = m["published"].fillna(today.isoformat())
    rows = [r for m in mocks for r in m.to_dict("records")]
    return one_name_each(pd.DataFrame(rows, columns=MOCK_COLS)), failed


def add_classes(mocks: pd.DataFrame, draft_year: int) -> pd.DataFrame:
    """The mocks with each player's class from the season's college rosters
    (CFBD's, `cfb_feed.ROSTER_URL`: the season before the draft), by school
    and name; a site's own class is kept where the roster doesn't know him."""
    try:
        roster = pd.read_parquet(io.BytesIO(cfb_feed._get(cfb_feed.ROSTER_URL.format(int(draft_year) - 1))),
                                 columns=cfb_feed.ROSTER_COLS)
    except Exception:
        return mocks
    roster = roster[roster["year"].isin(list(CLASS_YEARS))]
    keys = pd.DataFrame({
        "school": roster["team"].map(cfb_feed.school_key),
        "name": (roster["first_name"].fillna("") + " " + roster["last_name"].fillna("")).map(player_key),
        "yr": roster["year"].map(CLASS_YEARS)}).drop_duplicates()
    keys = keys[~keys.duplicated(["school", "name"], keep=False)]
    known = {(s, n): y for s, n, y in zip(keys["school"], keys["name"], keys["yr"])}
    found = [known.get((cfb_feed.school_key(s), player_key(n))) for s, n in zip(mocks["school"], mocks["name"])]
    return mocks.assign(**{"class": pd.Series(found, index=mocks.index).fillna(mocks["class"])})


# ---------- the archive ----------
def read_archive(path: Path = ARCHIVE) -> pd.DataFrame:
    """Every stored version of every mock (`ARCHIVE_COLS`); empty without the file."""
    try:
        a = pd.read_csv(path, dtype={c: str for c in ARCHIVE_COLS if c not in ("draft_year", "pick")},
                        keep_default_na=False, na_values=[""])
    except Exception:
        return pd.DataFrame(columns=ARCHIVE_COLS)
    a["author"] = a["author"].fillna("")
    return a[ARCHIVE_COLS]


def latest_mocks(archive: pd.DataFrame, draft_year: int) -> pd.DataFrame:
    """Each analyst's newest stored mock for `draft_year`, the newest
    `PER_SOURCE` of each outlet."""
    a = archive[archive["draft_year"] == int(draft_year)]
    if a.empty:
        return a.reset_index(drop=True)
    newest = a.groupby(["source", "author"])["as_of"].transform("max")
    a = a[a["as_of"] == newest]
    each = a.drop_duplicates(["source", "author"]).sort_values("published", ascending=False)
    each = each[each.groupby("source").cumcount() < each["source"].map(PER_SOURCE).fillna(PER_SOURCE_MAX)]
    keep = pd.MultiIndex.from_frame(each[["source", "author"]])
    return a[pd.MultiIndex.from_frame(a[["source", "author"]]).isin(keep)].reset_index(drop=True)


def changed_mocks(snapshot: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """The mocks of a snapshot that differ (picks or date) from the same
    analyst's newest stored version, so the archive keeps one copy of each."""
    def picks(df):
        return {k: (g["published"].iloc[0], *zip(g["pick"].astype(int), g["name"], g["nfl_team"].fillna("")))
                for k, g in df.sort_values("pick").groupby(["source", "author"])}
    old = picks(stored)
    keep = [k for k, v in picks(snapshot).items() if old.get(k) != v]
    idx = pd.MultiIndex.from_frame(snapshot[["source", "author"]])
    return snapshot[idx.isin(keep)].reset_index(drop=True)


# ---------- consensus ----------
def base_weight(source: str, author: str) -> float:
    """A mock's reputation weight (`WEIGHTS`)."""
    return WEIGHTS.get((source, author), WEIGHTS.get(source, DEFAULT_WEIGHT))


def mock_label(source: str, author: str) -> str:
    return f"{source} · {author}" if author else source


def mock_list(mocks: pd.DataFrame, today: date, reputation: bool = True, recency: bool = True) -> pd.DataFrame:
    """One row per mock: label, source, author, published, url, picks,
    rounds, age (days), reputation, weight (reputation × recency; 0 past
    `MAX_AGE_DAYS`) and share (its part of all the weight), heaviest first."""
    cols = ["label", "source", "author", "published", "url", "picks", "rounds", "age", "reputation",
            "weight", "share"]
    if mocks.empty:
        return pd.DataFrame(columns=cols)
    out = (mocks.groupby(["source", "author"], as_index=False)
           .agg(published=("published", "first"), url=("url", "first"), picks=("pick", "max")))
    out["label"] = [mock_label(s, a) for s, a in zip(out["source"], out["author"])]
    out["rounds"] = out["picks"].map(round_of)
    day = pd.to_datetime(out["published"], errors="coerce")
    out["age"] = (pd.Timestamp(today) - day).dt.days.clip(lower=0).fillna(0).astype(int)
    out["reputation"] = [base_weight(s, a) for s, a in zip(out["source"], out["author"])]
    weight = out["reputation"] if reputation else pd.Series(1.0, index=out.index)
    if recency:
        weight = weight * 0.5 ** (out["age"] / HALF_LIFE_DAYS)
    out["weight"] = weight.where(out["age"] <= MAX_AGE_DAYS, 0.0)
    total = out["weight"].sum()
    out["share"] = out["weight"] / total if total else 0.0
    return out.sort_values(["weight", "picks"], ascending=False)[cols].reset_index(drop=True)


def _top(values: pd.Series, weights: pd.Series):
    """The value with the most weight (None for none)."""
    ok = values.notna() & (values.astype(str) != "")
    if not ok.any():
        return None
    return weights[ok].groupby(values[ok]).sum().idxmax()


def consensus(mocks: pd.DataFrame, today: date, reputation: bool = True, recency: bool = True) -> pd.DataFrame:
    """The mocks' consensus, one row per player, best first.

    Each mock counts by its `mock_list()` weight. A player's expected pick is
    the weighted mean of his picks. A mock that doesn't list him only says he
    goes after its last pick: it counts as `MISS_FACTOR` × that pick, or as
    the mean of the deeper mocks where that's later (so a first-round mock
    neither sinks nor lifts a player the others take in the 50s).
    Players are ranked by it: Pick is the rank, Rd its round. Team is the NFL
    team that takes him in the most weight of the mocks listing him, with
    that share, and Also the next one. R1 % is the weight of the mocks with
    him in the first round. Columns: Pick, Rd, Player, Pos, School, Class,
    Team, Team %, Also, Avg, High, Low, R1 %, Mocks (listing him), Of (mocks
    counted)."""
    cols = ["Pick", "Rd", "Player", "Pos", "School", "Class", "Team", "Team %", "Also", "Avg", "High",
            "Low", "R1 %", "Mocks", "Of"]
    ml = mock_list(mocks, today, reputation, recency)
    ml = ml[ml["weight"] > 0]
    if ml.empty:
        return pd.DataFrame(columns=cols)
    m = mocks.merge(ml[["source", "author", "weight", "picks"]], on=["source", "author"])
    m["key"] = m["name"].map(player_key)
    m = m[m["key"] != ""].drop_duplicates(["source", "author", "key"])
    total, depth, weight = ml["weight"].sum(), ml["picks"].to_numpy(float), ml["weight"].to_numpy(float)
    who = list(zip(ml["source"], ml["author"]))
    deepest_first = np.argsort(-depth, kind="stable")
    rows = []
    for _key, g in m.groupby("key", sort=False):
        g = g.sort_values("pick")
        w, pick = g["weight"].to_numpy(float), g["pick"].to_numpy(float)
        his = dict(zip(zip(g["source"], g["author"]), pick))
        got = np.array([his.get(k, np.nan) for k in who])
        for i in deepest_first:
            if np.isnan(got[i]):
                deeper = depth > depth[i]
                mean = np.average(got[deeper], weights=weight[deeper]) if deeper.any() else 0
                got[i] = max(depth[i] * MISS_FACTOR, mean)
        expected = np.average(got, weights=weight)
        teams = g.dropna(subset=["nfl_team"]).groupby("nfl_team")["weight"].sum().sort_values(ascending=False)
        rows.append({
            "Player": _top(g["name"], g["weight"]), "Pos": _top(g["pos"].map(norm_pos), g["weight"]),
            "School": _top(g["school"], g["weight"]),
            "Class": _top(g["class"], g["weight"]),
            "Team": teams.index[0] if len(teams) else None,
            "Team %": teams.iloc[0] / w.sum() if len(teams) else np.nan,
            "Also": f"{teams.index[1]} {teams.iloc[1] / w.sum():.0%}" if len(teams) > 1 else "",
            "Avg": expected, "High": int(pick.min()), "Low": int(pick.max()),
            "R1 %": w[pick <= ROUND_ENDS[0]].sum() / total, "Mocks": len(g), "Of": len(ml)})
    out = pd.DataFrame(rows).sort_values(["Avg", "High"], kind="stable").head(MAX_PICK).reset_index(drop=True)
    out.insert(0, "Rd", [round_of(i) for i in range(1, len(out) + 1)])
    out.insert(0, "Pick", range(1, len(out) + 1))
    return out[cols]


def team_targets(mocks: pd.DataFrame, today: date, reputation: bool = True, recency: bool = True) -> pd.DataFrame:
    """Who the mocks give each NFL team, by round: Team, Rd, Player, Pos,
    School, Share (the weight of the mocks with that round that send him
    there in it), Mocks; each team's likeliest first."""
    cols = ["Team", "Rd", "Player", "Pos", "School", "Share", "Mocks"]
    ml = mock_list(mocks, today, reputation, recency)
    ml = ml[ml["weight"] > 0]
    if ml.empty:
        return pd.DataFrame(columns=cols)
    m = mocks.merge(ml[["source", "author", "weight"]], on=["source", "author"]).dropna(subset=["nfl_team"])
    m["key"], m["Rd"] = m["name"].map(player_key), m["pick"].map(round_of)
    by_round = {r: ml.loc[ml["rounds"] >= r, "weight"].sum() for r in range(1, len(ROUND_ENDS) + 1)}
    rows = []
    for (team, rnd, _key), g in m.groupby(["nfl_team", "Rd", "key"], sort=False):
        rows.append({"Team": team, "Rd": int(rnd), "Player": _top(g["name"], g["weight"]),
                     "Pos": _top(g["pos"].map(norm_pos), g["weight"]), "School": _top(g["school"], g["weight"]),
                     "Share": g["weight"].sum() / by_round[int(rnd)], "Mocks": len(g)})
    return (pd.DataFrame(rows, columns=cols)
            .sort_values(["Team", "Rd", "Share"], ascending=[True, True, False]).reset_index(drop=True))


def pick_matrix(mocks: pd.DataFrame, board: pd.DataFrame, today: date, reputation: bool = True,
                recency: bool = True) -> pd.DataFrame:
    """The consensus players as rows (in its order) and a column per mock,
    heaviest first: where each mock takes him ("3 TEN"), blank where it doesn't."""
    ml = mock_list(mocks, today, reputation, recency)
    ml = ml[ml["weight"] > 0]
    m = mocks.assign(key=mocks["name"].map(player_key),
                     label=[mock_label(s, a) for s, a in zip(mocks["source"], mocks["author"])])
    m["cell"] = m["pick"].astype(int).astype(str) + " " + m["nfl_team"].fillna("")
    wide = m.drop_duplicates(["label", "key"]).pivot(index="key", columns="label", values="cell")
    wide = wide.reindex(index=board["Player"].map(player_key), columns=list(ml["label"])).fillna("")
    wide.insert(0, "Player", list(board["Player"]))
    wide.insert(0, "Pick", list(board["Pick"]))
    return wide.reset_index(drop=True)
