"""
The season store: Season stats, precomputed and published as GitHub Release
assets, so the pages read a file of a megabyte or two instead of loading a
season's play-by-play (1.8 GB at peak for a college season) and computing for
10 s (NFL) to a minute (college).

    tools/build_season_store.py builds the files;
    .github/workflows/season_store.yml publishes the finished seasons' and
    .github/workflows/current_season_store.yml the season under way's;
    leagues.season_tables(), season_index(), season_plays() and the other
    season_*() functions read them.

Per (league, season):

- a manifest: the code it was built by, the season's games (`GAME_COLS`), its
  ranked teams and the selections kept;
- one bundle per selection (`stored_selections()`): regular-season weeks 1–k
  for every k, the whole season with the postseason, and the postseason alone.
  Each holds the tables as played ("raw") and opponent-adjusted ("adj"), plus
  the league-wide numbers the Team tab sets a team against ("extras"); the
  whole season's (`whole_season()`) also the opponent-adjusted tables without
  garbage time ("gt_adj": `GARBAGE`, the situation filter used most);
- a "season" bundle: what splits by game, so any weeks can be taken from it
  (each game's EPA/play and charting, every 4th down graded, the player ids);
- "pbp": the mapped play-by-play, from which the pages read one team's games.

Anything else (other situation filters, a venue, weeks from a later one) is
computed as before. Every file carries the hash of the code that built it
(`leagues._CODE_VERSION`), and the app only uses files from its own code.

The season under way changes with every rebuild of the league's release, so
its files also carry the data stamp and a build id in their names
(`build_id()`): a new build never overwrites the files the app is reading, and
the app moves to it once its manifest, uploaded last, names it.

Plain data only: parquet tables, arrays and JSON, no pickles from the network.
No Streamlit calls.
"""
import hashlib
import io
import json
import zipfile

import pandas as pd

import replay_core as core

FORMAT = 2
# What a variant's zip holds: its DataFrames by `_season_tables()` key,
# and the scalars beside them in meta.json.
TABLE_KEYS = ("offense", "defense", "passing", "rushing", "receiving", "defenders",
              "kicking", "punting", "usage", "situational_team", "situational_defense")
PARTS = {"Regular season": "reg", "Both": "both", "Postseason": "post"}
# One row per game in a manifest, enough to tell a selection's games and teams.
GAME_COLS = ["game_id", "week", "postseason", "home_team", "away_team"]
# The situation filter that's stored: garbage time left out at the pages'
# default cutoff (10%), opponent-adjusted.
GARBAGE = core.PlayFilter(garbage_wp=0.10)
VARIANTS = {"raw": (core.NO_FILTER, False), "adj": (core.NO_FILTER, True), "gt_adj": (GARBAGE, True)}
# The filters whose league-wide extras are stored, by their name in the files.
FILTERS = {"all": core.NO_FILTER, "gt": GARBAGE}


def variant(play_filter, venue, adjusted: bool) -> str | None:
    """The stored variant of a selection's tables, or None."""
    if venue:
        return None
    return next((k for k, (f, adj) in VARIANTS.items() if f == play_filter and adj == bool(adjusted)), None)


def filter_name(play_filter) -> str | None:
    """The stored extras for a situation filter, or None."""
    return next((k for k, f in FILTERS.items() if f == play_filter), None)


def selection_name(part: str, weeks: tuple[int, int] | None) -> str:
    """A stored selection's name: "reg_1-9", "both", "post"."""
    return f"reg_{weeks[0]}-{weeks[1]}" if part == "Regular season" else PARTS[part]


def stored_selections(reg_weeks: list[int], has_post: bool = True) -> list[tuple[str, tuple[int, int]]]:
    """(part, weeks) for every selection the store keeps: Both and Postseason
    only once there are postseason games (before, `lookup` answers Both with
    the whole regular season)."""
    first, last = reg_weeks[0], reg_weeks[-1]
    out = [("Regular season", (first, k)) for k in reg_weeks]
    return out + ([("Both", (first, last)), ("Postseason", (first, last))] if has_post else [])


def whole_season(part: str, weeks: tuple[int, int], reg_weeks: list[int]) -> bool:
    """Whether a selection runs from the season's first week to its last, with
    or without the postseason: the ones kept without garbage time too."""
    return part != "Postseason" and tuple(weeks) == (reg_weeks[0], reg_weeks[-1])


def lookup(reg_weeks: list[int], has_post: bool, weeks: tuple[int, int], part: str) -> str | None:
    """The stored selection with the same games as this one, or None: weeks
    from the season's first (the last clipped to the season's own: weeks
    1–18 of a 17-week season are all of it)."""
    if part not in PARTS or not reg_weeks:
        return None
    if part == "Postseason":
        return selection_name(part, None) if has_post else None
    lo, hi = int(weeks[0]), min(int(weeks[1]), reg_weeks[-1])
    if lo > reg_weeks[0] or hi < reg_weeks[0]:  # starts later than week 1: not stored
        return None
    if part == "Both" and has_post:
        return selection_name(part, None) if hi == reg_weeks[-1] else None
    return selection_name("Regular season", (reg_weeks[0], max(w for w in reg_weeks if w <= hi)))


def season_games(pbp: pd.DataFrame) -> pd.DataFrame:
    """`GAME_COLS`, a row per game of a season's play-by-play."""
    g = pbp.groupby("game_id", sort=True)[GAME_COLS[1:]].first().reset_index()
    return g[GAME_COLS].astype({"postseason": bool})


def build_id(code: str, *stamps: str) -> str:
    """Names one build of the season under way: its code and its data's stamps."""
    return hashlib.sha256("|".join((code, *stamps)).encode()).hexdigest()[:10]


def manifest(code: str, games: pd.DataFrame, teams: pd.Series, selections: list[str], **more) -> dict:
    """A season's manifest. `more`, for the season under way: season, stamp,
    chart_stamp and build."""
    cols = {c: games[c].tolist() for c in GAME_COLS}
    return {"format": FORMAT, "code": code, "games": cols,
            "teams": {str(k): v for k, v in teams.items()}, "selections": selections, **more}


def asset_name(league: str, season: int, what: str, build: str = "") -> str:
    """"NFL_2023_reg_1-9.zip", "NFL_2023_manifest.json"; the season under
    way's carry their build: "NFL_2026_3f9c0a1b2c_reg_1-9.zip" (its manifest doesn't)."""
    if what == "manifest":
        return f"{league.replace(' ', '_')}_{season}_manifest.json"
    return "_".join(x for x in (league.replace(" ", "_"), str(season), build, what) if x) + ".zip"


def pack_bundle(members: dict[str, bytes], code: str, stamp: str | None = None) -> bytes:
    """Packed files (`pack_tables`, `pack_tree`) in one zip, by name."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # the members are compressed already
        for name, data in members.items():
            z.writestr(name, data)
        z.writestr("meta.json", json.dumps({"format": FORMAT, "code": code, "stamp": stamp}))
    return buf.getvalue()


def valid(data: bytes, code: str, stamp: str | None = None) -> bool:
    """Whether a downloaded zip was built by `code` (from the data `stamp`)."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return _current(json.loads(z.read("meta.json")), code, stamp)
    except (zipfile.BadZipFile, KeyError, ValueError):
        return False


def member(data: bytes, name: str) -> bytes | None:
    """One of `pack_bundle()`'s files, None if it isn't there."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        return z.read(name) if name in z.namelist() else None


def _parquet(df: pd.DataFrame, **kw) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, **kw)
    return buf.getvalue()


def pack_tables(tables: dict, code: str, stamp: str | None = None) -> bytes:
    """A `_season_tables()` dict as a zip: one parquet per table plus
    meta.json (the scalars, the code hash and, for the current season, the
    data stamp)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:  # parquet is compressed already
        for key in TABLE_KEYS:
            z.writestr(f"{key}.parquet", _parquet(tables[key]))
        z.writestr("meta.json", json.dumps({
            "format": FORMAT, "code": code, "stamp": stamp, "missing": sorted(tables["missing"]),
            "play_share": float(tables["play_share"]),
            "charted": [int(x) for x in tables["charted"]]}))
    return buf.getvalue()


def _current(meta: dict, code: str, stamp: str | None) -> bool:
    """Whether a file's meta.json says it was built by `code` (and, when a
    stamp is asked for, from that data)."""
    return (meta.get("format") == FORMAT and meta.get("code") == code
            and (stamp is None or meta.get("stamp") == stamp))


def unpack_tables(data: bytes, code: str, stamp: str | None = None) -> dict | None:
    """`pack_tables()`'s zip back as the `_season_tables()` dict, or None if
    it was built by other code (or another format, or from other data than
    `stamp`)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        meta = json.loads(z.read("meta.json"))
        if not _current(meta, code, stamp):
            return None
        tables = {key: pd.read_parquet(io.BytesIO(z.read(f"{key}.parquet"))) for key in TABLE_KEYS}
    tables["situational"] = core.situational_distributions_from(tables["situational_team"])
    tables["missing"] = frozenset(meta["missing"])
    tables["play_share"] = meta["play_share"]
    tables["charted"] = tuple(meta["charted"])
    return tables


ROW_GROUP = 10_000


def frame_file(df: pd.DataFrame) -> bytes:
    """A season's play-by-play as a parquet file, in groups of `ROW_GROUP`
    rows: reading one team's games then doesn't hold the whole season."""
    return _parquet(df, row_group_size=ROW_GROUP)


def pack_frame(df: pd.DataFrame, code: str, stamp: str | None = None) -> bytes:
    """One DataFrame (a season's play-by-play) with the code hash and the
    data stamp."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        z.writestr("data.parquet", frame_file(df))
        z.writestr("meta.json", json.dumps({"format": FORMAT, "code": code, "stamp": stamp}))
    return buf.getvalue()


def frame_bytes(data: bytes, code: str, stamp: str | None = None) -> bytes | None:
    """`pack_frame()`'s parquet file, or None if it was built by other code
    or from other data."""
    return member(data, "data.parquet") if valid(data, code, stamp) else None


# ---------- Percentile baselines ----------
# The replay's percentile colors come from a league's earlier seasons
# (`leagues.compute_baselines`): nested dicts of arrays and a few small
# DataFrames. Building them means loading those seasons' play-by-play, which
# for college peaked over a gigabyte, so they're published here too.
import numpy as np  # noqa: E402


def pack_tree(tree, code: str) -> bytes:
    """Nested dicts (string keys) of numpy arrays, DataFrames and plain
    values as a zip: tree.json for the shape, a .npy or .parquet per leaf.
    Raises TypeError on anything else (object arrays included), so a build
    fails rather than publishing something the app can't read back."""
    files = {}

    def enc(o):
        if isinstance(o, dict):
            if not all(isinstance(k, str) for k in o):
                raise TypeError("only string keys can be stored")
            return {"t": "dict", "v": {k: enc(v) for k, v in o.items()}}
        if isinstance(o, np.ndarray):
            name = f"{len(files)}.npy"
            buf = io.BytesIO()
            np.save(buf, o, allow_pickle=False)
            files[name] = buf.getvalue()
            return {"t": "array", "f": name}
        if isinstance(o, pd.DataFrame):
            name = f"{len(files)}.parquet"
            files[name] = _parquet(o)
            return {"t": "frame", "f": name}
        if isinstance(o, (np.integer, np.floating, np.bool_)):
            return {"t": "value", "v": o.item()}
        if o is None or isinstance(o, (bool, int, float, str)):
            return {"t": "value", "v": o}
        raise TypeError(f"can't store a {type(o).__name__}")

    shape = enc(tree)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr("tree.json", json.dumps({"format": FORMAT, "code": code, "tree": shape}))
    return buf.getvalue()


def unpack_tree(data: bytes, code: str):
    """`pack_tree()`'s zip back as the nested dicts, or None if it was built
    by other code (or another format)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        meta = json.loads(z.read("tree.json"))
        if meta.get("format") != FORMAT or meta.get("code") != code:
            return None

        def dec(node):
            t = node["t"]
            if t == "dict":
                return {k: dec(v) for k, v in node["v"].items()}
            if t == "array":
                return np.load(io.BytesIO(z.read(node["f"])), allow_pickle=False)
            if t == "frame":
                return pd.read_parquet(io.BytesIO(z.read(node["f"])))
            return node["v"]

        return dec(meta["tree"])
