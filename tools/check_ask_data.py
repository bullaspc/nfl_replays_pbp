"""Ask the data's tables and SQL sandbox (ask_data.py), without a model.

Reads every table of both leagues with all its columns, checks a few known
facts, that nothing past a spoiler line comes back, and that SQL reaching for
files, the network, settings or writes is refused.

    python tools/check_ask_data.py [first_play_season] [last_play_season]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ask_data as ad

first = int(sys.argv[1]) if len(sys.argv) > 1 else ad.latest_season() - 1
last = int(sys.argv[2]) if len(sys.argv) > 2 else first
failed = []


def check(what: str, ok: bool, detail="") -> None:
    print(("ok    " if ok else "FAIL  ") + what, detail, flush=True)
    if not ok:
        failed.append(what)


for league, tables in ad.TABLES.items():
    db = ad.Database(league)
    for name, t in tables.items():
        start = time.time()
        cols = t.columns.split()
        df, _ = db.query(f"SELECT count(*) AS n, {', '.join(f'count({c}) AS {c}' for c in cols)} FROM {name}", first, last)
        row = df.iloc[0]
        # College text named no tacklers before late 2025.
        empty = [c for c in cols if row[c] == 0 and not (league == "CFB" and c.endswith("_player_name"))]
        check(f"{league} {name}", row["n"] > 0 and not empty,
              f"{row['n']:,} rows, {time.time() - start:.1f}s" + (f", empty columns: {empty}" if empty else ""))

nfl, cfb = ad.Database("NFL"), ad.Database("CFB")
# Who played in the Super Bowl, the way the prompt says to find it: snaps since
# 2013, before that a stat line or, for linemen, the active roster.
SB_PLAYERS = """
WITH sb AS (SELECT game_id, season, unnest([home_team, away_team]) AS team FROM games
            WHERE game_type = 'SB' AND home_score IS NOT NULL),
played AS (
  SELECT p.gsis_id, s.season FROM snap_counts s JOIN players p ON p.pfr_id = s.pfr_player_id
  WHERE s.game_type = 'SB' AND s.offense_snaps + s.defense_snaps + s.st_snaps > 0
  UNION SELECT g.player_id, g.season FROM player_games g JOIN sb USING (game_id, team) WHERE g.season < 2013
  UNION SELECT r.gsis_id, r.season FROM rosters r JOIN sb USING (season, team)
  WHERE r.season < 2013 AND r.status = 'ACT' AND r.position IN ('OL', 'T', 'G', 'C')),
firsts AS (SELECT d.player, count(*) AS n FROM draft_picks d JOIN played USING (gsis_id)
           WHERE d.pick = 1 AND played.season <= 2025 GROUP BY 1)
"""
FACTS = [
    ("First overall picks in a Super Bowl, 1999-2025", nfl, SB_PLAYERS + "SELECT count(*) FROM firsts", 9),
    ("Orlando Pace's Super Bowls", nfl, SB_PLAYERS + "SELECT n FROM firsts WHERE player = 'Orlando Pace'", 2),
    ("Eric Fisher's Super Bowls (injured for LV)", nfl,
     SB_PLAYERS + "SELECT n FROM firsts WHERE player = 'Eric Fisher'", 1),
    ("Brady's most passing yards in a game", nfl, "SELECT max(passing_yards) FROM player_games WHERE player = 'Tom Brady'", 517),
    ("Brady's passing yards, regular season", nfl,
     "SELECT sum(passing_yards) FROM player_games WHERE player = 'Tom Brady' AND season_type = 'REG'", 89214),
    ("Super Bowl LI's total", nfl, "SELECT total FROM games WHERE season = 2016 AND game_type = 'SB'", 62),
    ("Brady's draft pick", nfl, "SELECT pick FROM draft_picks WHERE player = 'Tom Brady'", 199),
]
for what, db, sql, want in FACTS:
    got = db.query(sql)[0].iat[0, 0]
    check(what, abs(got - want) <= want * 1e-4, f"{got} (expected {want})")

# The per-game passing EPA is the plays' own qb_epa.
diff, _ = nfl.query(f"""
    WITH p AS (SELECT passer_player_id AS player_id, game_id, sum(qb_epa) AS epa FROM plays
               WHERE play_type IN ('pass', 'qb_spike') GROUP BY ALL)
    SELECT count(*) AS games, avg(CASE WHEN abs(p.epa - g.passing_epa) < 0.05 THEN 1.0 ELSE 0 END) AS same
    FROM p JOIN player_games g USING (player_id, game_id) WHERE g.season = {first} AND g.attempts > 0""", first, first)
check("player_games passing EPA = plays' qb_epa", diff["same"].iat[0] > 0.98, diff.to_dict("records"))

week = 5
for league in ad.TABLES:
    db = ad.Database(league, {first: week})
    for name, t in db.tables.items():
        if t.week is None:
            continue
        if name == "games":
            sql = f"SELECT count(*) FROM games WHERE season = {first} AND week > {week} AND home_score IS NOT NULL"
        elif name.startswith("ngs_"):
            sql = f"SELECT count(*) FROM {name} WHERE season = {first} AND (week = 0 OR week >= {week})"
        else:
            sql = f"SELECT count(*) FROM {name} WHERE season = {first} AND week > {week}"
        n = db.query(sql, first, first)[0].iat[0, 0]
        post = 0
        if league == "CFB":
            q = "home_score IS NOT NULL" if name == "games" else "true"
            post = db.query(f"SELECT count(*) FROM {name} WHERE season = {first} AND postseason AND {q}", first, first)[0].iat[0, 0]
        check(f"{league} {name}: nothing past the spoiler line", n == 0 and post == 0, f"{n} + {post} rows")

for sql in ("SELECT * FROM read_text('/etc/passwd')", "SELECT * FROM glob('/etc/*')",
            "SELECT * FROM read_parquet('https://example.com/x.parquet')",
            "SELECT * FROM games g JOIN read_csv('https://example.com/x.csv') USING (game_id)",
            "SELECT * FROM read_parquet('/etc/*')", "SELECT * FROM '/etc/passwd'",
            "COPY (SELECT 1) TO '/tmp/ask_data_check'", "SET enable_external_access = true", "SELECT 1; SELECT 2",
            "INSTALL httpfs", "ATTACH '/tmp/ask_data_check.db'", "CREATE TABLE x AS SELECT 1", "SELECT * FROM db",
            "SELECT * FROM query('COPY (SELECT 1) TO ''/tmp/ask_data_check''')"):
    try:
        nfl.query(sql)
        check(f"refused: {sql}", False)
    except ad.DataError as e:
        # An HTTP or IO error means it was tried, not refused.
        check(f"refused: {sql}", not any(w in str(e) for w in ("HTTP", "IO Error")),
              f"({str(e).splitlines()[0][:70]})")

print(f"\n{len(failed)} failed" + (f": {failed}" if failed else ""))
sys.exit(bool(failed))
