# NFL Tape-Delay Replay Boxscore

A spoiler-free Streamlit app for following NFL and college football games on tape delay. You tell the app when you started watching; it reveals only the plays, score, and stats up to your current viewing position — no accidental spoilers.

## Features

- **Spoiler-safe live stats** — score, boxscore, team stats, and player leaders are filtered to your exact viewing position
- **Team records** — the scoreboard at the top shows each team's record under its name, going into the game (NFL: regular season; college: overall and in conference games, "7-3, 5-2 Big Ten"), from the games played before it only; it counts this game once you've reached the final whistle
- **Three viewing modes** — wall-clock start time, broadcast minutes elapsed, or jump to a specific game clock
- **Auto-advance** — automatically progresses to the next play every 30 seconds so you can set it and forget it
- **Win probability chart** — an area chart filled in the color of the team that's ahead, x-axis capped at your current position so the chart shape itself can't spoil the ending
- **Total EPA chart** — each team's running total of EPA over the game, or one part of it: offense, special teams (kickoffs, punts, field goals, extra points, returns included) or penalties; special teams and penalties are net, so a return touchdown counts for the returning team
- **Team stats in Game on Paper's groups** — Overall (EPA/play, success rate, yards per dropback, havoc rate …), Drives (average starting field position, plays and yards per drive, available yards %, scoring opportunities inside the 40 and points per opportunity), Expected points (Total EPA = offense + special teams + penalty EPA) and Box score; the Line tab adds opportunity rate (designed runs of 4+ yards)
- **Middle 8 and turnover luck** — points and efficiency in the last 4 minutes of the 1st half and the first 4 of the 2nd; turnovers against the expected (half of fumbles lost, 19% of passes defensed intercepted), in turnovers and points
- **Usage** — who gets the ball: opportunities, target share, first downs, explosive plays, red-zone and late-down touches, target concentration (HHI), and each defense's tackle shares
- **Per-game play-by-play** — paginated recent plays list with current drive summary
- **Player leaders** — passing, rushing, receiving, and defensive stats per team
- **Team stats and Player stats pages** — the same stats over a whole season (any season, NFL 1999 on, college 2004 on), from the sidebar's page menu; the season and filters you pick carry over from one page to the other. Team stats: a league table of every team's offense or defense (per game, colored by rank among the season's teams), a chart of the teams over any of the offense's and defense's stats (axes, color and size), a team deep-dive (ranks, situational success, tendencies, leaders, every player's snap counts with his share of the team's offensive, defensive and special-teams snaps, and the latest injury report; NFL), with every game's result linked to its boxscore. Player stats: league-wide leaderboards. Both filtered by weeks, regular season / postseason, division or conference, home or away games, quarter, garbage time (by win probability) and clutch time. **Opponent-adjusted** stats take out the schedule: offenses are adjusted for the defenses they faced and defenses for the offenses, iterated like SRS (team tables, situational success and player rates). They show results, so they aren't spoiler-safe
- **Matchup page** — a preview of a game not played yet (the next week by default, NFL or college): each team's offense against the other's defense, stat by stat, with both sides' values and ranks among the season's teams, who has the **edge** (by how many percentile points) and a **projection** for the game; head-to-head deltas (offense vs offense, defense vs defense); success rates by down and distance; key players. Raw or opponent-adjusted, over any weeks, with or without garbage time. An **Availability** section shows each team's injury report for the week (NFL: the league's official reports via nflverse), with each listed player's share of the team's snaps and whether he starts, summed up by unit ("OL: 2 out, 2 starting, 1.4 players' worth of snaps"), and how far each lineup is from the players behind its season numbers (injured reserve, releases and trades included); Key players carry their status. The projections for EPA/play, pass EPA/play and pass success rate get a **w/ lineup** version that counts the players gone, by what such losses have done to games before: backtested on 2016–2025 with `tools/validate_injuries.py`, it comes closer to the games than the plain projection, most of all when a team changes quarterback. A **Projected spread** (NFL) turns it all into points with the Season simulation's game model: the expected margin next to the betting line, the win chance, and what it's made of (offense, defense, last season, players out, home field); the Team stats page's **Spreads** tab has every game's and any two teams' as heat maps. Checked on 2,880 games it hadn't seen (`tools/validate_spread.py`), it misses the final margin by 10.1 points on average and picks 64% of winners; the closing betting line, 9.7 and 67%. On request, **Kimi** (or Claude) writes a short preview from those tables and reports only. Backtested on the 2024 and 2025 NFL seasons with `tools/validate_matchup.py`
- **Season simulation page** (NFL and college football) — the rest of the season played out 10,000 times: each team's projected record with the range of wins at a confidence level you pick (80, 90 or 95%), its chances of the division, the playoffs, the top seed and each playoff round, the most likely bracket with each wild-card game's odds, the likeliest Super Bowls and the draft order its record earns. Each game's expected margin comes from the Matchup page's opponent-adjusted projections (EPA/play and points per drive) moved by the players gone on the injury reports and rosters, and early in a season blended with last season's ratings; each run draws a season-long error for every team as well as each game's own noise, and the standings follow the NFL's tiebreakers. A team view shows its win distribution, its playoff chances if it wins or loses each game left and the other games that matter most to it. **Simulate from** any earlier week of a season since 2016 shows what the runs said then next to what happened. The game model is fitted with `tools/build_sim_model.py` on 2016–2025 and the whole simulation backtested with `tools/validate_season_sim.py` (out of sample: its playoff chances land where they say, e.g. teams given 40–60% made it 51% of the time) **College football** (2024 on): the same runs through the conference title games (top two by conference record with the conferences' tiebreakers; Sun Belt division winners) and the 12-team College Football Playoff under each season's rules (2026: the four Power 4 champions and the top Group of 6 team in, seeds straight by the final ranking), with the committee's ranking played by a model fitted on its final rankings of 2016–2025 (`tools/build_cfb_sim_model.py`; checked with `tools/validate_cfb_sim.py`): each team's projected record, chances of its conference title, bowl eligibility, a bowl game and a bowl win, the playoff, a bye and each round, the most likely bracket and the committee's current ranking next to them. Bowls: the announced matchups once Selection Day has set them, before that each run fills the season's bowls with the eligible teams; bowls are played with their own, wider spread, since 2016 they've followed the ratings only about half as much as the season (players opting out)
- **Referee crews page** (NFL, 2010 on) — how many flags each crew throws by **penalty type**, **down and distance** and the **importance of the moment** (how much a snap in that situation usually moves the win probability), against what a baseline expects from the same snaps: the teams it officiated, the league this season or last, or the same crew last season. Every flag thrown counts, declined and offsetting ones too (or accepted only). Differences are colored only past what chance gives, two crews can be set side by side, and each crew's biggest calls and games are listed. **Add earlier seasons** (up to nine) and count them **together**, for a bigger sample, each season still held against its own teams and league, or **split**, a column per season, to see whether a crew does it every year. Checked on 2015–2025 with `tools/validate_referees.py`: crews do differ in total flags, offensive holding and roughing the passer, and stay different the next season; for DPI and false starts it's mostly chance
- **General manager page** (NFL, 2016 on) — what each team's cap hits buy: snaps, Total EPA and EPA per game (with percentiles at the position) for every player, next to the players who cost about the same, and by **how the team got him** (draft, undrafted, free agency, trade, waivers). Also its **contracts** with the cap hits to come, the **free agents** of each spring (team or league), signings and departures by year, **draft picks** and the picks it has traded, and its **trades** by year. Contracts are Over The Cap's through nflverse; dead money isn't in them. Trades newer than nflverse's file are read from ESPN's transactions (checked with `tools/validate_trades.py`)
- **Mock draft page** — the next NFL draft by **consensus**, rounds 1 to 3: each prospect's projected pick, round and likeliest team, with his school and class, from every analyst's latest mock weighted by reputation and age. Also each team's likeliest picks, every mock side by side, and the weights. Refreshed weekly by GitHub Actions (`tools/build_mock_drafts.py`)
- **Ask the data page** — a question about football history in plain words ("Tom Brady's worst game by total EPA"), answered by an AI agent (Kimi by default) that queries the published datasets with SQL: NFL games, players, play-by-play, draft, combine, contracts, injuries, Next Gen Stats and charting since 1999, college since 2004. Each answer comes with its table (sortable, downloadable as CSV) and follow-up questions work
- **Other games ticker** — while other games are on, an ESPN-style strip above the score shows each one's score and clock, who has the ball (🏈), down and distance, and a bar of how far the drive has gone. It refreshes every 30 s. The game you're watching is never in it, and **Hide other games' scores** in the sidebar turns it off

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

## Deploy on Google Cloud Run

Every push to `main` deploys automatically (`.github/workflows/deploy.yml`: build, push to
Artifact Registry, `gcloud run deploy` of the new image; GitHub signs in with Workload Identity
Federation, no key stored). The command below is for the first deploy or a manual one.

The `Dockerfile` runs the app on Cloud Run's `$PORT`:

```bash
gcloud run deploy nfl-replay --source . --region=europe-west1 \
  --allow-unauthenticated --memory=2Gi --max-instances=2 --timeout=3600 \
  --session-affinity --cpu-boost --set-env-vars=SEASON_CACHE_DIR=/tmp/season_cache
```

`--timeout=3600` and `--session-affinity` keep Streamlit's websocket on one instance for up to an
hour (the browser reconnects after that). Cloud Run's disk is in memory and starts empty, like
Community Cloud's, so the season store works the same way. For the AI summary, add
`MOONSHOT_API_KEY` (or `ANTHROPIC_API_KEY`) with `--set-secrets` or `--set-env-vars`.

### Share files between instances (optional)

With a private Cloud Storage bucket, what one instance downloaded or computed is copied by the next
one instead of made again ([bucket.py](bucket.py)): the Ask the data page's files, Season stats
selections that aren't in the season store, and the last good NFL play-by-play for when nflverse is
down. `.github/workflows/warm_bucket.yml` fills in the Ask the data files every three hours. Without
`DATA_BUCKET` the app works as before. To set it up once (Cloud Shell, bash):

```bash
PROJECT=tennis-predictor-appsimone REGION=europe-west1 BUCKET=$PROJECT-nfl-replay
gcloud config set project $PROJECT
gcloud storage buckets create gs://$BUCKET --location=$REGION \
  --uniform-bucket-level-access --public-access-prevention --soft-delete-duration=0
curl -sO https://raw.githubusercontent.com/bullaspc/nfl_replays_pbp/main/tools/bucket_lifecycle.json
gcloud storage buckets update gs://$BUCKET --lifecycle-file=bucket_lifecycle.json

# The app's service account and the GitHub job's may read and write this bucket only.
APP_SA=$(gcloud run services describe nfl-replay --region=$REGION --format='value(spec.template.spec.serviceAccountName)')
for SA in "$APP_SA" run-deployer@$PROJECT.iam.gserviceaccount.com; do
  gcloud storage buckets add-iam-policy-binding gs://$BUCKET \
    --member="serviceAccount:$SA" --role=roles/storage.objectUser
done

gcloud run services update nfl-replay --region=$REGION --update-env-vars=DATA_BUCKET=$BUCKET
```

Then add a GitHub repository variable (Settings → Secrets and variables → Actions → Variables) named
`DATA_BUCKET` with the bucket's name, and run the **Warm bucket** workflow once. Keep the bucket
private: the app trusts the files in it.

## Usage

1. **Select a season and game** from the sidebar
2. **Choose your viewing mode:**
   - *Started at* — pick the real-world date/time you pressed play; the app computes elapsed game time automatically
   - *X minutes in* — enter how many broadcast minutes you've watched
   - *Jump to game clock* — pick a quarter and MM:SS timestamp directly, or **Full game** to unlock every play of a game you've already watched
3. Use the **safety margin** slider to subtract extra seconds if you're worried about accidental spoilers
4. Enable **Auto-advance** to let the app tick forward in real time

## Requirements

| Package | Purpose |
|---|---|
| `streamlit` | Web UI framework |
| `nflreadpy` | NFL play-by-play, schedules, team colors, injury reports, snap counts and depth charts from nflverse (the successor to `nfl_data_py`) |
| `pandas`, `pyarrow` | Data manipulation, reading sportsdataverse parquet files |
| `numpy` | Numeric helpers |
| `plotly` | Win probability chart |
| `requests` | nflverse and sportsdataverse downloads, ESPN live feeds |
| `sportsdataverse` | Processes live college games (ESPN's feed with sportsdataverse's college EPA and win probability models) |
| `xgboost` | nflfastR's EP/WP models for live games |
| `duckdb` | Reads single college games from disk; runs the Ask the data page's SQL |
| `anthropic` | AI game summary, previews and the Ask the data agent (Kimi or Claude through the Messages API) |

## Architecture

| File | What it does |
|---|---|
| [app.py](app.py) | The entrypoint: the page menu in the top bar |
| [nfl_replay_app.py](nfl_replay_app.py) | The Streamlit page: sidebar, play cursor, sections |
| [app_pages/1_Team_stats.py](app_pages/1_Team_stats.py) | The Team stats page: every team's season, and one team in depth |
| [app_pages/2_Player_stats.py](app_pages/2_Player_stats.py) | The Player stats page: the season's player leaderboards |
| [season_view.py](season_view.py) | What those two pages share: sidebar, selection, comparison with earlier seasons |
| [app_pages/3_Matchup.py](app_pages/3_Matchup.py) | The Matchup page: two teams' season stats against each other for an upcoming game, and an AI preview |
| [app_pages/4_Season_simulation.py](app_pages/4_Season_simulation.py) | The Season simulation page: the rest of an NFL season played out 10,000 times |
| [app_pages/5_Referee_crews.py](app_pages/5_Referee_crews.py) | The Referee crews page: each NFL crew's flags against a baseline, from [referees.py](referees.py) |
| [app_pages/8_General_manager.py](app_pages/8_General_manager.py) | The General manager page: contracts, free agents, draft picks, trades and what the cap hits buy, from [general_manager.py](general_manager.py) |
| [app_pages/6_Mock_draft.py](app_pages/6_Mock_draft.py) | The Mock draft page: the next NFL draft's consensus, from [mock_drafts.py](mock_drafts.py) |
| [bucket.py](bucket.py) | Optional Cloud Storage bucket behind the disk caches, shared by every instance |
| [app_pages/7_Ask_the_data.py](app_pages/7_Ask_the_data.py) | The Ask the data page: questions answered by the SQL agent in [ask_data.py](ask_data.py) |
| [season_sim.py](season_sim.py) | The simulation: game margins, Monte Carlo runs, NFL tiebreakers, bracket, draft order (no Streamlit) |
| [spreads.py](spreads.py) | The NFL game model's inputs (shared with the simulation) and the projected spreads (Matchup page, Team stats' Spreads tab) |
| [cfp_sim.py](cfp_sim.py), [college_sim_view.py](college_sim_view.py) | College football's simulation: conference title games, the committee model and the CFP bracket; its page view |
| [leagues.py](leagues.py) | Where each league's games come from, behind one `League` interface |
| [replay_core.py](replay_core.py) | League-neutral logic: play timeline, cursor, every stat (no Streamlit) |
| [views.py](views.py) | Table styling, the drive field figure, the time bar, the other-games ticker |
| [scoreboard.py](scoreboard.py) | The league's other games from ESPN's scoreboard, for the ticker |
| [live_feed.py](live_feed.py), [nflfastr_models.py](nflfastr_models.py) | Live NFL games from ESPN with nflfastR's models |
| [cfb_feed.py](cfb_feed.py) | College play-by-play in the same layout as the NFL's |
| [game_summary.py](game_summary.py) | The AI game summary agent |

**Data flow:**
1. The league picked in the sidebar loads the selected game in nflfastR's column layout
2. `play_timeline()` gives each play its elapsed game seconds
3. Your quarter and clock (or **Full game**) set a play cursor; the time bar and ▶ buttons move it
4. Every displayed section reads from `revealed`, the plays up to the cursor, never from the full game data

**Broadcast-to-game-seconds mapping:** 190 broadcast minutes maps linearly to 3600 game seconds.

## Data Source

Play-by-play comes from [nflverse](https://nflverse.com/), meaning nflfastR's play-by-play, loaded through [nflreadpy](https://github.com/nflverse/nflreadpy). nflverse rebuilds it about once a day after games finish. The app checks nflverse's `timestamp.json` every minute and reloads as soon as a new build is out.

## College football

Pick **College football** under **League** in the sidebar. Everything works the same way as for the NFL, with a few differences:

- **Data:** [sportsdataverse](https://github.com/sportsdataverse/sportsdataverse-data)'s published college play-by-play (2004 onward). It is ESPN's play feed with sportsdataverse's own college EPA and win probability models, rebuilt about once a day.
- **Live games:** games with an FBS team that have kicked off today but aren't published yet show up with 🔴 live. So do games sportsdataverse published while they were still being played (its data is rebuilt during game days too, so it can hold the first quarter of a game in progress); they switch to the published data once a rebuild has them finished. They're read from ESPN's play feed and run through [sportsdataverse-py](https://github.com/sportsdataverse/sportsdataverse-py)'s own processing, the same that builds the published data, so EPA and win probability come from the same college models. Follow live and the play-by-play buttons work as for the NFL, and the game switches to the published data by itself once it's out. Player names come from the play text (e.g. "J.Smith") until then: the passer, rusher and receiver are read from it directly, which on counted plays matches the published names for 99% of passes and 96–97% of runs and catches (most of the rest differ only by a "Jr" or "III"). `tools/validate_cfb_live.py` runs the live path on published games rebuilt as ESPN feeds. On 2026 games it gets down, distance and possession right on every matched play, play types on 99.5%, and every final score. Its win probability is within 0.005 of the published value on a typical play (EPA within 0.02). A game cut off mid-way never shows a later play or score. ESPN's college feed sometimes keeps one clock on every play of a drive (about 5% of plays, in a fifth of games, and still so after the game in the published data); those plays get a clock estimated from when each was logged, between the drive's first snap and the next play with a real clock (or the scoreboard's clock, for the drive still going). `tools/validate_cfb_clock.py` makes clean games stale the same way: the estimate cuts the typical miss from 80–110 s to 20–35 s.
- **Game picker:** week, then an optional conference filter (there are 50+ games on a Saturday). AP ranks going into the game are shown.
- **Overtime** is untimed in college, so picking OT starts you at the end of regulation and you step through it with ▶ Next play. Every overtime period adds into one OT column in the boxscore.
- **Percentile colors** compare against last season's FBS-vs-FBS games.
- **Defensive leaders:** since late 2025, ESPN's college feed mostly uses the NCAA stat-crew play text ("(08:47) Shotgun #7 A.Powell rush middle for 2 yards gain to the NDSU09 (#51 G.Sell)"), which names the tacklers, QB hurries, pass breakups and fumble forcers. For those games (almost all 2026 games) the defense table has tackles, sacks, QB hurries, tackles for loss, INTs, pass breakups and forced fumbles, credited the college way: a shared tackle is an assist for each player, and a shared sack or TFL is a half for each. In both leagues Tackles is the official total, solo tackles plus assists, each assist counting as a full tackle. Older games' text names no tacklers, so their table shows only sacks, INTs, pass breakups and forced fumbles. College stats have no QB hits. Defenders are named as the play text writes them ("G.Sell"). Checked against ESPN's player box for 2026 games: sacks, pass breakups, QB hurries and INTs match exactly for 99% of players, TFLs 97%. Tackles are exact for 79% and within 1 for 95%, because ESPN's box also counts special teams tackles, which the table leaves out (as it does for the NFL).
- ESPN's college feed has glitches: plays listed after a later quarter, stale scores, and occasionally a mid-game row carrying the final score. The app repairs these (see `cfb_feed.py`). On 2026 data, 99.75% of games end on the official final score (2025: 99.2%), and team totals match ESPN's box score with a median difference of 0. `tools/validate_cfb_adapter.py` reports this for any season, plus the defensive stats against ESPN's player box.
- In under 1% of games the feed adds points that never happened, such as a phantom field goal late in the 4th quarter. The app can't catch those without looking at the final score, and that would be a spoiler.

## AI game summary

**🧠 Why the score is what it is** explains the score at your viewing position. It covers the factors and key plays behind it, with offense and defense for both teams. An agent reads the dashboard's own stats: team stats with percentiles, what each defense allowed, drives, situational success rates, player leaders and the plays with the biggest win-probability swings. It looks up what it needs with tools, then writes.

It only sees the plays you've unlocked. It runs only when you press the button. A summary stays hidden if you move back before the point it was written at.

It calls the model through the Anthropic Messages API, so any compatible endpoint works. Add a key to `.streamlit/secrets.toml` or the environment:

```toml
MOONSHOT_API_KEY = "..."      # Kimi, through Moonshot's Anthropic-compatible endpoint (default)
ANTHROPIC_API_KEY = "..."     # Claude
# Optional
SUMMARY_PROVIDER = "claude"   # which one comes first when both keys are set (default: kimi)
KIMI_MODEL = "kimi-k3"        # default; KIMI_BASE_URL defaults to https://api.moonshot.ai/anthropic
CLAUDE_MODEL = "claude-sonnet-5-5"
CLAUDE_EFFORT = "medium"      # Claude only
```

The **Matchup** page uses the same keys for its **Matchup preview**: one call with the page's tables (both matchups, down and distance, key players, the injury reports, the betting line), about 150–220 words on where the game will be decided. It's told to use only those numbers and reports (no news, and no injuries the reports don't list) and not to predict a score.

The **Ask the data** page uses the same keys too. The model writes DuckDB SQL over the published datasets, up to 10 calls a question. A query is a single read-only `SELECT` that can open only the tables it names (no network, no other files, no settings), with time, memory and row limits; `tools/check_ask_data.py` checks this and the tables. Datasets are downloaded the first time a question needs them and kept in `ASK_DATA_DIR` (default `~/.cache/nfl_replays_pbp/ask_data`; every NFL dataset with all play-by-play since 1999 takes about 160 MB). Weeks hidden with **Hide results from** are left out of every table. The page doesn't show the SQL, and the model is told not to.

With both keys set, a selector picks the model per summary. Claude requests also get prompt caching and, on Claude Sonnet 5.5 and newer, the server-side refusal fallback (`fallbacks: "default"`).

## Live NFL games

Games that have kicked off but aren't in nflverse yet show up in the game list with 🔴 live:

- **Plays** come from ESPN's public play-by-play feed, refreshed every 30 s. The NFL gamebook text is parsed the way nflfastR parses it, into play type, players, yards, results and defensive credits (tackles, sacks, INTs, pass breakups, QB hits, forced fumbles).
- **EP, EPA and win probability** come from nflfastR's own trained models, taken from [`nflverse/fastrmodels`](https://github.com/nflverse/fastrmodels) and run in Python with xgboost. No R is needed.
- **Switch to official data:** once nflverse publishes the game, the app moves to the official nflfastR pbp and keeps your viewing position.
- New plays arriving never reveal anything. They only become reachable with **▶ Next play** or auto-advance.

**Accuracy against published 2025 nflverse data:**

- **Model port:** reproduces nflfastR's `ep`/`epa` on 99.9% of plays and `wp` on 99.99%.
- **Live pipeline:** starting only from what the live feed provides (clock, down and distance, field position, score, play text), it matches official EPA on 99.8% of plays and `home_wp` on 99.6%.
- **Player credits:** 97–100% per column.

See `tools/validate_*.py`.
