"""The General manager page's data (NFL): contracts, free agents, trades and
draft picks by team, and what each player's snaps and EPA say about his cap hit
and about how his team got him.

Sources, all nflverse releases: `contracts` (Over The Cap: every deal a player
signed, and his cap hit and cash by season, future ones included), `trades`
(Lee Sharpe's file), `draft_picks`, `players`, `snap_counts`. The trades file
is updated by hand and can be months behind, so trades after its last one are
read from ESPN's transactions feed (`parse_trades()`: free text, each team
telling its own side). EPA comes from the Season stats tables
(`leagues.season_tables`), so it's the Player stats page's.

Three things to know about the contracts:
- signing year + length isn't when a deal ends: an extension's years are added
  to the ones left. `contract_end()` is the last season that still pays cash,
  which also leaves void years out.
- a traded player's deal keeps its original signing year under the new team.
- money still counted for players who left (dead money) isn't in the data, so
  a team's cap hits here don't add up to its whole cap.

A separate module on purpose, like rosters.py: it isn't in
`leagues._CODE_FILES`, so a change here doesn't make the season store rebuild.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

import nflreadpy
import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

import leagues
import live_feed
from replay_core import _phase_totals, player_key

FIRST_SEASON = 2016  # the season store's first: earlier ones would be computed

# ---------- Teams ----------
NICKNAMES = {
    "ARI": "Cardinals", "ATL": "Falcons", "BAL": "Ravens", "BUF": "Bills", "CAR": "Panthers", "CHI": "Bears",
    "CIN": "Bengals", "CLE": "Browns", "DAL": "Cowboys", "DEN": "Broncos", "DET": "Lions", "GB": "Packers",
    "HOU": "Texans", "IND": "Colts", "JAX": "Jaguars", "KC": "Chiefs", "LA": "Rams", "LAC": "Chargers",
    "LV": "Raiders", "MIA": "Dolphins", "MIN": "Vikings", "NE": "Patriots", "NO": "Saints", "NYG": "Giants",
    "NYJ": "Jets", "PHI": "Eagles", "PIT": "Steelers", "SEA": "Seahawks", "SF": "49ers", "TB": "Buccaneers",
    "TEN": "Titans", "WAS": "Commanders",
}
_BY_NICK = {n: a for a, n in NICKNAMES.items()} | {"Redskins": "WAS", "Washington": "WAS", "Oilers": "TEN"}
_CITIES = {
    "Arizona": "ARI", "Atlanta": "ATL", "Baltimore": "BAL", "Buffalo": "BUF", "Carolina": "CAR", "Chicago": "CHI",
    "Cincinnati": "CIN", "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN", "Detroit": "DET", "Green Bay": "GB",
    "Houston": "HOU", "Indianapolis": "IND", "Jacksonville": "JAX", "Kansas City": "KC", "Las Vegas": "LV",
    "Oakland": "LV", "Miami": "MIA", "Minnesota": "MIN", "New England": "NE", "New Orleans": "NO",
    "Philadelphia": "PHI", "Pittsburgh": "PIT", "Seattle": "SEA", "San Francisco": "SF", "Tampa Bay": "TB",
    "Tennessee": "TEN", "Washington": "WAS",
}  # New York and Los Angeles alone don't name a team
# Every source's codes → today's nflverse abbreviation (moved franchises too).
_CODES = {
    "GNB": "GB", "KAN": "KC", "LAR": "LA", "LVR": "LV", "OAK": "LV", "NOR": "NO", "NWE": "NE", "SDG": "LAC",
    "SD": "LAC", "SFO": "SF", "STL": "LA", "TAM": "TB", "WSH": "WAS", "JAC": "JAX",
}


def today_team(code):
    """A team's abbreviation today from any source's code for it."""
    return _CODES.get(code, code)


# ---------- Contracts ----------
POSITION_GROUPS = {
    "QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "LT": "OL", "LG": "OL", "C": "OL", "RG": "OL",
    "RT": "OL", "ED": "Edge", "IDL": "DL", "LB": "LB", "CB": "CB", "S": "S", "K": "ST", "P": "ST", "LS": "ST",
}
GROUP_ORDER = ["QB", "RB", "WR", "TE", "OL", "Edge", "DL", "LB", "CB", "S", "ST"]
EPA_GROUPS = ("QB", "RB", "WR", "TE")  # whose plays carry an EPA of their own

# How a team got a player.
ACQUIRED = ["Draft", "Undrafted", "Free agent", "Trade", "Waivers"]
ROOKIE_DEALS = ("Drafted", "UDFA")
_FREE_AGENT_DEALS = ("UFA", "SFA", "RFA")
_PRACTICE = "Practice"


def _unnest(c: pl.DataFrame, col: str) -> pd.DataFrame:
    """A contract column of histories as one row per entry, in order, with
    the player's `otc_id` and the team's abbreviation today."""
    df = c.select("otc_id", col).explode(col).drop_nulls(col).unnest(col).to_pandas()
    df["team"] = df["team"].map(_BY_NICK)
    return df.dropna(subset=["team"])


def contract_tables(c: pl.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """nflverse's contracts as (players, deals, caps): one row per player
    (Over The Cap's id), per deal he signed, and per season he counts."""
    # Each of a player's rows (one per deal) carries his whole history.
    c = c.sort("year_signed", maintain_order=True).unique("otc_id", keep="last", maintain_order=True)
    players = c.select("otc_id", "player", "position", "gsis_id").to_pandas()
    players["group"] = players["position"].map(POSITION_GROUPS)
    deals = _unnest(c, "contract_history").dropna(subset=["year_signed"])
    deals = deals[deals["contract_type"] != _PRACTICE].reset_index(drop=True)
    deals["year_signed"] = deals["year_signed"].astype(int)
    deals["yrs"] = deals["yrs"].fillna(1).astype(int)
    caps = _unnest(c, "season_history")
    caps["year"] = pd.to_numeric(caps["year"], errors="coerce")
    caps = caps.dropna(subset=["year"]).astype({"year": int})[["otc_id", "year", "team", "cap_number", "cash_paid"]]
    return players, add_stints(deals), caps.reset_index(drop=True)


def add_stints(deals: pd.DataFrame) -> pd.DataFrame:
    """`deals` (one row per deal, each player's in order) with `stint` (a run
    of deals with one team), `how` the team got him for it (`ACQUIRED`, None
    where the data doesn't say) and `from_team`, the one before."""
    d = deals.copy()
    by = d.groupby("otc_id")
    prev_team, prev_status = by["team"].shift(), by["status"].shift()
    d["stint"] = (d["team"] != prev_team).groupby(d["otc_id"]).cumsum()
    how = np.select(
        [prev_status.eq("Traded"), prev_status.eq("Claimed"), d["contract_type"].eq("Drafted"),
         d["contract_type"].eq("UDFA"), d["contract_type"].isin(_FREE_AGENT_DEALS)],
        ["Trade", "Waivers", "Draft", "Undrafted", "Free agent"], "")
    first = ~d.duplicated(["otc_id", "stint"])
    d["first"] = first
    d["how"] = pd.Series(how, index=d.index).where(first).groupby([d["otc_id"], d["stint"]]).transform("first")
    d["how"] = d["how"].replace("", None)
    d["from_team"] = prev_team.where(first).groupby([d["otc_id"], d["stint"]]).transform("first")
    return d


def contract_end(deals: pd.DataFrame, caps: pd.DataFrame) -> pd.Series:
    """The last season each of `deals` (active ones) covers: the last one
    that pays cash, else signing year + length."""
    paid = caps[caps["cash_paid"].fillna(0) > 0].groupby("otc_id")["year"].max()
    return deals["otc_id"].map(paid).fillna(deals["year_signed"] + deals["yrs"] - 1).astype(int)


def free_agent_type(rookie_season, end: int) -> str:
    """UFA / RFA / ERFA from the seasons since he came in, an estimate:
    the rule counts accrued seasons (six games on the roster)."""
    if pd.isna(rookie_season):
        return ""
    n = end - int(rookie_season) + 1
    return "UFA" if n >= 4 else "RFA" if n == 3 else "ERFA"


def active_contracts(players: pd.DataFrame, deals: pd.DataFrame, caps: pd.DataFrame, bio: pd.DataFrame,
                     season: int) -> pd.DataFrame:
    """The deals in force now (`season` is the league's current one), one row
    per player, practice squads left out: team, player, position, group, age,
    how, since, signed, apy, guarantees, end (last season), fa_type, and a
    cap hit per season from `season` on (columns are the years)."""
    a = deals[deals["status"] == "Active"].drop_duplicates("otc_id", keep="last").merge(players, on="otc_id")
    a["end"] = contract_end(a, caps)
    a = a.merge(bio, on="gsis_id", how="left")
    # Players out of the league whose deal stays listed.
    a = a[(a["end"] >= season) & ~(a["last_season"] < season - 1)]
    since = deals[deals["first"]].drop_duplicates(["otc_id", "team"], keep="last").set_index(["otc_id", "team"])
    key = pd.MultiIndex.from_frame(a[["otc_id", "team"]])
    a["since"] = since["year_signed"].reindex(key).to_numpy()
    # A traded deal keeps its first signing year: the first season of his
    # current run of cap hits here instead (he may have been here before).
    c = caps.sort_values(["otc_id", "year"])
    run = (c["team"] != c.groupby("otc_id")["team"].shift()).groupby(c["otc_id"]).cumsum()
    here = (c.assign(run=run).groupby(["otc_id", "team", "run"])["year"].min()
            .groupby(level=["otc_id", "team"]).last().reindex(key))
    a["since"] = np.where(a["how"].eq("Trade") & here.notna().to_numpy(), here, a["since"])
    a["age"] = (pd.Timestamp(date.today()) - pd.to_datetime(a["birth_date"], errors="coerce")).dt.days // 365.25
    a["fa_type"] = [free_agent_type(r, e) for r, e in zip(a["rookie_season"], a["end"])]
    hits = caps[caps["year"] >= season].pivot_table(index=["otc_id", "team"], columns="year", values="cap_number",
                                                    aggfunc="sum")
    a = a.merge(hits.reset_index(), on=["otc_id", "team"], how="left")
    for y in hits.columns:  # void years carry bonus money, not a contract
        a[y] = a[y].where(a["end"] >= y)
    return a.sort_values("apy", ascending=False).reset_index(drop=True)


def signings(deals: pd.DataFrame, players: pd.DataFrame, year: int) -> pd.DataFrame:
    """Every deal signed in `year` by a player already in the league: team,
    from_team (None when he stayed), player, position, type, yrs, total, apy.
    Trades, waiver claims and rookies aren't signings."""
    d = deals[(deals["year_signed"] == year) & ~deals["contract_type"].isin(ROOKIE_DEALS)
              & (~deals["first"] | deals["how"].isin(["Free agent"]))].copy()
    d["from_team"] = d["from_team"].where(d["first"])
    # A traded deal is listed again under its new team with its old year.
    d = d.sort_values("apy", ascending=False).drop_duplicates(["otc_id", "team"])
    return d.merge(players, on="otc_id").reset_index(drop=True)


# ---------- Value ----------
PEERS = 12  # players with the nearest cap hits a player is set against
MIN_PEERS = 6
QUALIFY_SHARE = 0.20  # of the offense's snaps, to have an EPA percentile


def snap_shares(snaps: pd.DataFrame) -> pd.DataFrame:
    """Per player and team: G, snaps (offense + defense), share of his
    unit's snaps over all the team's games (games he missed count: that is
    the participation the money bought), off_g games with an offensive snap."""
    cols = ["gsis_id", "team", "name", "G", "off_g", "snaps", "off_share", "share"]
    if snaps.empty:
        return pd.DataFrame(columns=cols)
    s = snaps[snaps["gsis_id"].notna()].copy()
    totals = pd.DataFrame({t: _phase_totals(g).sum() for t, g in snaps.groupby("team")}).T
    s["_on"] = s[["offense_snaps", "defense_snaps", "st_snaps"]].sum(axis=1) > 0
    s["_off"] = s["offense_snaps"] > 0
    g = s.groupby(["gsis_id", "team"], as_index=False).agg(
        name=("player", "last"), pos=("position", "last"), G=("_on", "sum"), off_g=("_off", "sum"),
        off=("offense_snaps", "sum"), def_=("defense_snaps", "sum"), stm=("st_snaps", "sum"))
    for col, phase in (("off", "Off"), ("def_", "Def"), ("stm", "ST")):
        g[f"{col}_share"] = g[col] / g["team"].map(totals[phase]).replace(0, np.nan)
    g["snaps"] = g["off"] + g["def_"]
    g["share"] = np.where(g["pos"].isin(["K", "P", "LS"]), g["stm_share"], g[["off_share", "def__share"]].max(axis=1))
    g["team"] = g["team"].map(today_team)
    return g[cols]


def player_epa(tables: dict, ids: pd.DataFrame) -> pd.Series:
    """Total EPA per (gsis_id, team): passes, runs and targets added up, from
    the Season stats leaderboards."""
    parts = [tables[k][["Team", "Player", "Total EPA"]] for k in ("passing", "rushing", "receiving")
             if k in tables and not tables[k].empty]
    if not parts or ids.empty:
        return pd.Series(dtype=float)
    d = pd.concat(parts).merge(ids, left_on=["Team", "Player"], right_on=["team", "name"])
    return d.assign(team=d["team"].map(today_team)).groupby(["gsis_id", "team"])["Total EPA"].sum().astype(float)


def _peer_gap(cap: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Each value less the mean of the `PEERS` players with the nearest cap
    hits (by ratio; everyone tied with the last one counts, so minimum deals
    are set against all of them)."""
    out = np.full(len(cap), np.nan)
    ok = (cap > 0) & ~np.isnan(values)
    idx = np.flatnonzero(ok)
    if len(idx) <= MIN_PEERS:
        return out
    x, v = np.log(cap[idx]), values[idx]
    for j, i in enumerate(idx):
        gap = np.abs(x - x[j])
        gap[j] = np.inf
        near = gap <= np.sort(gap)[min(PEERS, len(idx) - 1) - 1] + 1e-9
        out[i] = v[j] - v[near].mean()
    return out


def value_table(players: pd.DataFrame, deals: pd.DataFrame, caps: pd.DataFrame, shares: pd.DataFrame,
                epa: pd.Series, season: int) -> pd.DataFrame:
    """Every player with a cap hit or a snap in `season`, one row per team he
    was on: cap, how the team got him, rookie (still on his first deal), G,
    snaps, share, epa, epa_g and their percentiles among the league's
    `QUALIFY_SHARE`+ players of his position (epa_pct, epa_g_pct), and
    share_gap / epa_gap against `PEERS` players of his position and kind of
    deal with the nearest cap hits."""
    cap = (caps[(caps["year"] == season) & (caps["cap_number"] > 0)]
           .merge(players, on="otc_id").rename(columns={"cap_number": "cap"}))
    with_id, without = cap[cap["gsis_id"].notna()], cap[cap["gsis_id"].isna()]
    v = with_id[["otc_id", "gsis_id", "team", "cap"]].drop_duplicates(["gsis_id", "team"]).merge(
        shares, on=["gsis_id", "team"], how="outer")
    who = players.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id", keep="last").set_index("gsis_id")
    v["otc_id"] = v["otc_id"].fillna(v["gsis_id"].map(who["otc_id"]))
    v = pd.concat([v, without[["otc_id", "gsis_id", "team", "cap"]]], ignore_index=True)
    v = v.merge(players[["otc_id", "player", "position", "group"]], on="otc_id", how="left")
    v["player"] = v["player"].fillna(v["name"])

    signed = deals[deals["year_signed"] <= season]
    got = signed.drop_duplicates(["otc_id", "team"], keep="last").set_index(["otc_id", "team"])
    key = pd.MultiIndex.from_frame(v[["otc_id", "team"]])
    v["how"] = got["how"].reindex(key).to_numpy()
    v["rookie"] = got["contract_type"].reindex(key).isin(ROOKIE_DEALS).to_numpy()
    v[["G", "off_g", "snaps", "share", "off_share"]] = v[["G", "off_g", "snaps", "share", "off_share"]].fillna(0)

    skill = v["group"].isin(EPA_GROUPS)
    v["epa"] = epa.reindex(pd.MultiIndex.from_frame(v[["gsis_id", "team"]])).to_numpy() if len(epa) else np.nan
    if len(epa):
        v.loc[skill, "epa"] = v.loc[skill, "epa"].fillna(0.0)
    v["epa"] = v["epa"].where(skill)
    v["epa_g"] = v["epa"] / v["off_g"].replace(0, np.nan)
    plays = skill & (v["off_share"] >= QUALIFY_SHARE)
    for col in ("epa", "epa_g"):
        v[f"{col}_pct"] = v[plays].groupby("group")[col].rank(pct=True, method="average") * 100
    v["share_gap"] = v["epa_gap"] = np.nan
    for _, rows in v.groupby(["group", "rookie"]):
        for col, out in (("share", "share_gap"), ("epa", "epa_gap")):
            v.loc[rows.index, out] = _peer_gap(rows["cap"].to_numpy(float), rows[col].to_numpy(float))
    return v


def by_acquisition(v: pd.DataFrame) -> pd.DataFrame:
    """`value_table()` rows by how the team got the player: players, cap,
    cap_share, snap_share (offense + defense), epa. Unknowns are "Other"."""
    how = v["how"].fillna("Other")
    g = v.groupby(how).agg(players=("player", "size"), cap=("cap", "sum"), snaps=("snaps", "sum"),
                           epa=("epa", "sum"))
    g["cap_share"] = g["cap"] / g["cap"].sum()
    g["snap_share"] = g["snaps"] / g["snaps"].sum() if g["snaps"].sum() else np.nan
    return g.reindex([h for h in [*ACQUIRED, "Other"] if h in g.index])


def team_summary(v: pd.DataFrame) -> pd.DataFrame:
    """One row per team: each acquisition's share of its snaps, and the sums
    of its players' share_gap (in full-time players) and epa_gap."""
    s = v.assign(how=v["how"].fillna("Other")).pivot_table(index="team", columns="how", values="snaps",
                                                           aggfunc="sum", fill_value=0)
    out = s.div(s.sum(axis=1).replace(0, np.nan), axis=0).reindex(columns=ACQUIRED, fill_value=0.0)
    g = v.groupby("team")
    return out.assign(share_gap=g["share_gap"].sum(), epa_gap=g["epa_gap"].sum())


# ---------- Trades ----------
# One row per thing that changed hands, as nflverse's file has them.
TRADE_COLS = ["trade_id", "date", "season", "gave", "received", "player", "pick_season", "pick_round", "pick_number",
              "conditional", "source"]
_ROUNDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7}
_ROUND = "|".join(_ROUNDS)
# A new sentence starts with a verb: "… Jr. Waived" is one, "Jr. Smith" isn't.
_SENTENCE = re.compile(r"\.\s+(?=(?:[A-Z][a-z/-]+ed|Waiving|Acquire|Trade)\b)")
_TRADE = re.compile(r"^(?P<verb>Acquired?|Received?|Traded?)\s+(?P<first>.+?)"
                    r"(?:\s+(?:in exchange )?for\s+(?P<second>.+))?$", re.I)
_TEAM = "|".join(sorted(map(re.escape, [
    *(f"{c} {n}" for c, a in _CITIES.items() for n in [NICKNAMES[a]]),
    *(f"{c} {n}" for c in ("New York", "N.Y.") for n in ("Jets", "Giants")),
    *(f"{c} {n}" for c in ("Los Angeles", "L.A.") for n in ("Rams", "Chargers")),
    *_BY_NICK, *_CITIES, "New York", "Los Angeles"]), key=len, reverse=True))
_PARTNER = re.compile(rf",?\s+(?:from|to)\s+(?:a\s+)?(?:trade with\s+)?(?:the\s+)?(?P<team>{_TEAM})\b", re.I)
_PICK = re.compile(rf"(?P<year>20\d\d)|(?P<cond>conditional)|\b(?P<round>{_ROUND})\b", re.I)
_POS = re.compile(r"^(?:(?:[A-Z]{1,3}|LN|OL|DL)(?:/[A-Z]{1,3})*s?)\s+(?=[A-Z])")
SAME_TRADE_DAYS = 10  # two tellings of one trade are at most this far apart


def _text_team(text: str) -> str | None:
    """The team a place or name in ESPN's text is; None for "New York"."""
    for nick, a in _BY_NICK.items():
        if nick.lower() in text.lower():
            return a
    return next((a for c, a in _CITIES.items() if c.lower() == text.lower()), None)


def _items(text: str | None) -> list[dict]:
    """The players and picks a side of ESPN's sentence lists: "QB X and a
    conditional 2027 fifth- and 2028 second-round pick"."""
    if not text:
        return []
    text = re.sub(r"\([^)]*\)|,?\s*pending a physical", "", text).strip(" .")
    out, year = [], None
    for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", text):
        part = part.strip()
        found = list(_PICK.finditer(part))
        if any(m["round"] for m in found) and not _POS.match(part):
            cond = any(m["cond"] for m in found)
            for m in found:
                year = int(m["year"]) if m["year"] else year
                if m["round"]:
                    out.append({"pick_season": year, "pick_round": _ROUNDS[m["round"].lower()], "conditional": cond})
        elif re.search(r"\b(?:picks?|considerations|cash)\b", part, re.I):
            continue
        else:
            name = _POS.sub("", part).strip()
            if re.match(r"[A-Z][\w.'’-]*\s+\S", name):
                out.append({"player": name})
    return out


def parse_trades(moves: pd.DataFrame) -> list[dict]:
    """Trades in ESPN's transactions (`date`, `team`, `text`), each team's
    telling on its own: date, team, partner (None where the text doesn't
    say), got and gave (`_items()`)."""
    out = []
    for m in moves.itertuples():
        for sentence in _SENTENCE.split(m.text):
            s = sentence.strip().rstrip(".")
            if not re.match(r"(?:Acquired?|Received|Traded?)\b", s) or "waivers" in s:
                continue
            s = re.sub(r"\([^)]*\)", "", s)
            # The partner comes out first, wherever it stands, so the two sides are left.
            p = _PARTNER.search(s)
            partner = _text_team(p["team"]) if p else None
            if p:
                s = s[:p.start()] + s[p.end():]
            t = _TRADE.match(re.sub(r"\s+", " ", s))
            if not t:
                continue
            first, second = _items(t["first"]), _items(t["second"])
            if not first and not second:
                continue
            got, gave = (first, second) if not t["verb"].lower().startswith("trad") else (second, first)
            out.append({"date": m.date, "team": m.team, "partner": None if partner == m.team else partner,
                        "got": got, "gave": gave})
    return out


def _names(t: dict) -> set[str]:
    return {player_key(i["player"]) for i in t["got"] + t["gave"] if "player" in i}


def _picks(t: dict) -> set[tuple]:
    return {(i["pick_season"], i["pick_round"]) for i in t["got"] + t["gave"] if "pick_round" in i}


def merge_tellings(told: list[dict], last_team: dict[str, set[str]] | None = None) -> list[dict]:
    """One entry per trade from both teams' tellings, and repeats days later:
    the one that lists the most. A partner no telling names is the team that
    traded one of the players away (`last_team`: `player_key` → teams),
    else the trade is left out."""
    groups: list[list[dict]] = []
    for t in sorted(told, key=lambda t: t["date"]):
        for g in groups:
            teams = {x for o in g for x in (o["team"], o["partner"]) if x}
            mine = {x for x in (t["team"], t["partner"]) if x}
            if (abs((t["date"] - g[-1]["date"]).days) <= SAME_TRADE_DAYS and len(teams | mine) <= 2
                    and (any(_names(t) & _names(o) for o in g) if _names(t) or any(map(_names, g))
                         else any(_picks(t) == _picks(o) for o in g))):
                g.append(t)
                break
        else:
            groups.append([t])
    out = []
    for g in groups:
        best = max(g, key=lambda t: (bool(t["got"]) and bool(t["gave"]), len(t["got"]) + len(t["gave"]),
                                     t["partner"] is not None))
        partner = best["partner"] or next((x for o in g for x in (o["team"], o["partner"])
                                           if x and x != best["team"]), None)
        if partner is None and last_team:
            away = {x for i in best["got"] if "player" in i for x in last_team.get(player_key(i["player"]), ())}
            away.discard(best["team"])
            partner = away.pop() if len(away) == 1 else None
        if partner:
            out.append({**best, "partner": partner, "date": min(o["date"] for o in g)})
    return out


def trade_rows(trades: list[dict], first_id: int) -> pd.DataFrame:
    """`merge_tellings()`' trades as `TRADE_COLS` rows."""
    rows = []
    for n, t in enumerate(trades, first_id):
        for gave, received, items in ((t["partner"], t["team"], t["got"]), (t["team"], t["partner"], t["gave"])):
            rows += [{"trade_id": n, "date": t["date"], "season": t["date"].year, "gave": gave,
                      "received": received, "source": "ESPN", **i} for i in items]
    return pd.DataFrame(rows, columns=TRADE_COLS)


def nflverse_trades(raw: pd.DataFrame) -> pd.DataFrame:
    """nflverse's trades file as `TRADE_COLS`; a used pick's `player` is who
    it became."""
    t = raw.rename(columns={"pfr_name": "player", "trade_date": "date"}).copy()
    t["date"] = pd.to_datetime(t["date"]).dt.date
    t["player"] = t["player"].where(t["player"].fillna("").ne(""))
    for c in ("gave", "received"):
        t[c] = t[c].map(today_team)
    return t.assign(source="nflverse", conditional=t["conditional"].eq(1))[TRADE_COLS]


def add_espn(known: pd.DataFrame, moves: pd.DataFrame, last_team: dict[str, set[str]]) -> pd.DataFrame:
    """nflverse's trades plus the ones ESPN has since its last, leaving out
    any the file already holds (ESPN posts some days later)."""
    last = known["date"].max()
    if moves.empty:
        return known
    new = merge_tellings(parse_trades(moves[moves["date"] >= last - timedelta(days=SAME_TRADE_DAYS)]), last_team)
    recent = known[known["date"] >= last - timedelta(days=3 * SAME_TRADE_DAYS)]
    held = {(frozenset((r.gave, r.received)), player_key(r.player))
            for r in recent[recent["pick_round"].isna()].itertuples()}
    new = [t for t in new if t["date"] >= last - timedelta(days=SAME_TRADE_DAYS)
           and not any((frozenset((t["team"], t["partner"])), n) in held for n in _names(t))
           and (_names(t) or t["date"] > last)]
    rows = trade_rows(new, int(known["trade_id"].max()) + 1)
    return pd.concat([known, rows], ignore_index=True) if len(rows) else known


def pick_text(r) -> str:
    """"2027 R2", "2024 R5 (#144, Player)", "cond." where it is."""
    out = f"{int(r.pick_season)} R{int(r.pick_round)}" if pd.notna(r.pick_season) else f"R{int(r.pick_round)}"
    more = [f"#{int(r.pick_number)}"] if pd.notna(r.pick_number) else []
    if isinstance(r.player, str):
        more.append(r.player)
    return out + (f" ({', '.join(more)})" if more else "") + (" cond." if r.conditional is True else "")


def team_trades(trades: pd.DataFrame, team: str) -> pd.DataFrame:
    """`team`'s trades, newest first: Season, Date, With, Got, Gave, source."""
    t = trades[(trades["gave"] == team) | (trades["received"] == team)]
    rows = []
    for _, g in t.groupby("trade_id"):
        what = [pick_text(r) if pd.notna(r.pick_round) else str(r.player) if isinstance(r.player, str) else "—"
                for r in g.itertuples()]
        got = [w for w, x in zip(what, g["received"] == team) if x]
        gave = [w for w, x in zip(what, g["gave"] == team) if x]
        others = sorted({*g["gave"], *g["received"]} - {team})
        rows.append({"Season": int(g["season"].iloc[0]), "Date": g["date"].iloc[0],
                     "With": ", ".join(NICKNAMES.get(o, o) for o in others),
                     "Got": " + ".join(got) or "—", "Gave": " + ".join(gave) or "—", "source": g["source"].iloc[0]})
    out = pd.DataFrame(rows, columns=["Season", "Date", "With", "Got", "Gave", "source"])
    return out.sort_values("Date", ascending=False, kind="stable").reset_index(drop=True)


def future_picks(trades: pd.DataFrame, team: str, after: int) -> pd.DataFrame:
    """`team`'s traded picks in the drafts after `after`: Draft, Rd, In
    (from whom) and Out (to whom). One it got and sent on is in both."""
    t = trades[(trades["pick_season"] > after) & trades["pick_round"].notna()]
    rows: dict[tuple[int, int], dict[str, list[str]]] = {}
    for r in t.sort_values("date").itertuples():
        side = "In" if r.received == team else "Out" if r.gave == team else None
        if side:
            other = NICKNAMES.get(r.gave if side == "In" else r.received, "?")
            rows.setdefault((int(r.pick_season), int(r.pick_round)), {"In": [], "Out": []})[side].append(
                other + (" (cond.)" if r.conditional is True else ""))
    return pd.DataFrame([{"Draft": y, "Rd": n, "In": ", ".join(v["In"]) or "—", "Out": ", ".join(v["Out"]) or "—"}
                         for (y, n), v in sorted(rows.items())], columns=["Draft", "Rd", "In", "Out"])


# ---------- Draft picks ----------
def team_picks(picks: pd.DataFrame, value: pd.DataFrame, now: dict[str, str], team: str,
               drafts: list[int]) -> pd.DataFrame:
    """`team`'s picks in `drafts`: Draft, Rd, Pick, Player, Pos, College,
    Share (his snaps in `value_table()`'s season, whichever team), EPA and its
    percentile, G and AV (career), Team now (`now`: gsis_id → team)."""
    p = picks[(picks["team"] == team) & picks["season"].isin(drafts)]
    v = (value.dropna(subset=["gsis_id"]).sort_values("snaps", ascending=False).drop_duplicates("gsis_id")
         .set_index("gsis_id"))
    return pd.DataFrame({
        "Draft": p["season"], "Rd": p["round"], "Pick": p["pick"], "Player": p["pfr_player_name"],
        "Pos": p["position"], "College": p["college"], "Share": p["gsis_id"].map(v["share"]),
        "EPA": p["gsis_id"].map(v["epa"]), "EPA pct": p["gsis_id"].map(v["epa_pct"]),
        "G": p["games"], "AV": p["w_av"], "Team now": p["gsis_id"].map(now).map(NICKNAMES),
    }).sort_values(["Draft", "Pick"], ascending=[False, True]).reset_index(drop=True)


# ---------- Loading ----------
_BIO_COLS = ["gsis_id", "birth_date", "rookie_season", "last_season"]
_PICK_COLS = ["season", "round", "pick", "team", "gsis_id", "pfr_player_name", "position", "college", "games", "w_av"]


@st.cache_data(max_entries=1, show_spinner=False)
def _read_contracts(stamp: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return contract_tables(leagues._nflverse_read(nflreadpy.load_contracts))


def load_contracts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`contract_tables()`, three empty frames while it can't be read."""
    return leagues._side_load(_read_contracts, leagues.nflverse_stamp("contracts"),
                              empty=lambda: (pd.DataFrame(),) * 3)


@st.cache_data(ttl=86400, show_spinner=False)
def _read_bio() -> pd.DataFrame:
    return leagues._nflverse_read(lambda: nflreadpy.load_players().select(_BIO_COLS).to_pandas()).dropna(
        subset=["gsis_id"]).drop_duplicates("gsis_id")


def load_bio() -> pd.DataFrame:
    """Birth date, first and last season per gsis id."""
    return leagues._side_load(_read_bio, empty=lambda: pd.DataFrame(columns=_BIO_COLS))


@st.cache_data(max_entries=1, show_spinner=False)
def _read_picks(stamp: str) -> pd.DataFrame:
    p = leagues._nflverse_read(lambda: nflreadpy.load_draft_picks().select(_PICK_COLS).to_pandas())
    return p.assign(team=p["team"].map(today_team))


def load_picks() -> pd.DataFrame:
    """Every draft pick with his career games and Approximate Value."""
    return leagues._side_load(_read_picks, leagues.nflverse_stamp("draft_picks"),
                              empty=lambda: pd.DataFrame(columns=_PICK_COLS))


ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/transactions"


def read_moves(season: int) -> pd.DataFrame:
    """A calendar year's transactions on ESPN: date, team, text."""
    rows, page, pages = [], 1, 1
    while page <= pages:
        d = live_feed.espn_get(ESPN_URL, {"season": season, "limit": 1000, "page": page}, timeout=30)
        pages = int(d.get("pageCount") or 1)
        rows += [(date.fromisoformat(t["date"][:10]), today_team((t.get("team") or {}).get("abbreviation")),
                  t.get("description") or "") for t in d.get("transactions", [])]
        page += 1
    return pd.DataFrame(rows, columns=["date", "team", "text"]).dropna(subset=["team"])


@st.cache_data(ttl=3600, show_spinner=False)
def _read_moves_since(year: int) -> pd.DataFrame:
    return pd.concat([read_moves(y) for y in range(year, date.today().year + 1)], ignore_index=True)


@st.cache_data(max_entries=1, show_spinner=False)
def _read_trades(stamp: str) -> pd.DataFrame:
    return nflverse_trades(leagues._nflverse_read(lambda: nflreadpy.load_trades().to_pandas()))


def traded_from(players: pd.DataFrame, deals: pd.DataFrame) -> dict[str, set[str]]:
    """`player_key` → the teams that traded him away, for `merge_tellings()`."""
    d = deals[deals["status"] == "Traded"].merge(players[["otc_id", "player"]], on="otc_id")
    d = d.drop_duplicates("otc_id", keep="last")
    return d.groupby(d["player"].map(player_key))["team"].agg(set).to_dict()


def load_trades(players: pd.DataFrame, deals: pd.DataFrame) -> tuple[pd.DataFrame, date | None, bool]:
    """(trades, nflverse's last one, whether ESPN's feed was read for the
    ones since)."""
    known = leagues._side_load(_read_trades, leagues.nflverse_stamp("trades"),
                               empty=lambda: pd.DataFrame(columns=TRADE_COLS))
    if known.empty:
        return known, None, False
    last = known["date"].max()
    moves = leagues._side_load(_read_moves_since, last.year, empty=pd.DataFrame)
    return add_espn(known, moves, traded_from(players, deals) if len(deals) else {}), last, not moves.empty


@st.cache_data(max_entries=6, show_spinner=False)
def _value(season: int, key: str, snap_stamp: str, contract_stamp: str, weeks: tuple[int, int] | None,
           _stamp: str) -> pd.DataFrame:
    players, deals, caps = _read_contracts(contract_stamp)
    shares, epa = snap_shares(pd.DataFrame()), pd.Series(dtype=float)
    if weeks is not None:
        snaps = leagues._read_snap_counts(season, snap_stamp)
        snaps = snaps[(snaps["game_type"] == "REG") & snaps["week"].between(*weeks)]
        shares = snap_shares(snaps)
        epa = player_epa(leagues.season_tables(leagues.NFL, season, _stamp, weeks, "Regular season"),
                         leagues.season_player_ids(leagues.NFL, season, _stamp))
    return value_table(players, deals, caps, shares, epa, season)


def load_value(season: int, stamp: str, weeks: tuple[int, int] | None) -> pd.DataFrame:
    """`value_table()` over the regular-season `weeks` (None: no games yet).
    Raises when a source can't be read, so nothing half empty is kept."""
    return _value(season, leagues.data_stamp(leagues.NFL, season, stamp), leagues.nflverse_stamp("snap_counts"),
                  leagues.nflverse_stamp("contracts"), weeks, stamp)
