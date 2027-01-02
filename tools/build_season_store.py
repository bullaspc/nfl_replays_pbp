"""
Build the season store's files (season_store.py) into a folder that the
workflows upload to a GitHub release.

Finished seasons (.github/workflows/season_store.yml, release season-store-v2):

    python tools/build_season_store.py 2016 2025 [out_dir] [league]

League defaults to NFL, out_dir to ./season_store_out. A season that isn't over
yet (`League.season_final`) is skipped. About 20 selections a season, each
built from scratch like the app builds it: as played and opponent-adjusted,
and for the whole season also opponent-adjusted without garbage time.

    python tools/build_season_store.py baselines 2015 2026 [out_dir] [league]

builds the replay's percentile baselines for each season instead
(`leagues.compute_baselines`, from the seasons before it; ~40 s, ~0.5 MB
each): the replay page then never loads those seasons' play-by-play. A season
without baseline data is skipped with a warning.

The season under way (.github/workflows/current_season_store.yml, release
season-store-current):

    python tools/build_season_store.py current plan [out_dir] [league] [--force]
    python tools/build_season_store.py current build <chunk> <chunks> <manifest> [out_dir] [league]
    python tools/build_season_store.py current stale <manifest> <assets.txt> [league]

`plan` writes the manifest and the play-by-play (named by the build:
`season_store.build_id()`) unless the store already has this data built by
this code, and sets the workflow outputs `build` and `chunks`; each `build`
job then computes every `chunks`-th selection of that manifest (the first also
what splits by game). A job fails if the data's stamp changes under it, so
nothing built from mixed data is published. `stale` prints which of the
release's files (one name a line) belong to neither this build nor the one it
replaces, so they can go.
"""
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import leagues  # noqa: E402
import season_store  # noqa: E402


def _name(league: leagues.League, season: int, what: str, build: str = "") -> str:
    return season_store.asset_name(league.name, season, what, build)


def _teams(league: leagues.League, season: int, stamp: str):
    teams = league.season_teams(season, stamp)
    if teams.empty or not any(teams):
        sys.exit(f"{league.name} {season}: the teams' {league.season_group_label.lower()}s couldn't be read")
    return teams


def build_selection(league: leagues.League, season: int, stamp: str, part: str, weeks: tuple[int, int],
                    reg_weeks: list[int], data_stamp: str | None = None) -> bytes:
    """One selection's bundle: its tables (`season_store.VARIANTS`) and its
    league-wide numbers (`season_store.FILTERS`), without garbage time only
    over the whole season."""
    filters = {k: f for k, f in season_store.FILTERS.items()
               if f == leagues.core.NO_FILTER or season_store.whole_season(part, weeks, reg_weeks)}
    code = leagues._CODE_VERSION
    members = {}
    # Both variants as played and adjusted come from one pass.
    for play_filter in filters.values():
        names = {adj: k for k, (f, adj) in season_store.VARIANTS.items() if f == play_filter}
        built = leagues._build_tables(league.name, season, stamp, weeks, part, play_filter, None, tuple(names))
        for adj, name in names.items():
            if not leagues._whole_tables(built[adj], league.name, season):
                sys.exit(f"{league.name} {season}: the teams or FTN's charting couldn't be read")
            members[name] = season_store.pack_tables(built[adj], code)
    for name, play_filter in filters.items():
        members[f"extras_{name}"] = season_store.pack_tree(
            leagues.season_extras(league, season, stamp, weeks, part, play_filter), code)
    return season_store.pack_bundle(members, code, data_stamp)


def build_by_game(league: leagues.League, season: int, stamp: str, data_stamp: str | None = None) -> bytes:
    """The season's bundle of what splits by game."""
    code = leagues._CODE_VERSION
    pbp = league.season_pbp(season, stamp)
    frames = {"ids": leagues.core.player_ids(pbp)}
    fourth = leagues.fourth_down_grades(league, pbp)
    if not fourth.empty:  # else its model couldn't be loaded here: the app tries itself
        frames["fourth"] = fourth
    weeks = (0, 99)
    for name, play_filter in season_store.FILTERS.items():
        plays = leagues.season_plays(league, season, stamp, weeks, "Both", play_filter)
        for what, df in leagues.season_by_game(plays, league.charting(season)).items():
            frames[f"{what}_{name}"] = df
    return season_store.pack_bundle({k: season_store.pack_tree({"df": df}, code) for k, df in frames.items()},
                                    code, data_stamp)


def build(league: leagues.League, season: int, out: Path) -> None:
    stamp = league.stamp()
    code = leagues._CODE_VERSION
    pbp = league.season_pbp(season, stamp)
    teams = _teams(league, season, stamp)
    games = season_store.season_games(pbp)
    index = leagues.SeasonIndex(games, teams)
    (out / _name(league, season, "pbp")).write_bytes(season_store.pack_frame(pbp, code))
    (out / _name(league, season, "season")).write_bytes(build_by_game(league, season, stamp))
    built = []
    for part, weeks in season_store.stored_selections(index.reg_weeks, index.has_post):
        t = time.time()
        name = season_store.selection_name(part, weeks)
        (out / _name(league, season, name)).write_bytes(
            build_selection(league, season, stamp, part, weeks, index.reg_weeks))
        built.append(name)
        print(f"{league.name} {season} {name}: {time.time() - t:.1f}s", flush=True)
    # Written last: the app only looks for the selections once it sees this.
    (out / _name(league, season, "manifest")).write_text(json.dumps(
        season_store.manifest(code, games, teams, built)))


def build_baselines(league: leagues.League, season: int, out: Path) -> None:
    t = time.time()
    tree = leagues.compute_baselines(league.name, season)
    if not any(tree.values()):
        print(f"::warning::{league.name} {season}: no baseline data, skipped", flush=True)
        return
    (out / _name(league, season, "baselines")).write_bytes(season_store.pack_tree(tree, leagues._CODE_VERSION))
    print(f"{league.name} {season} baselines: {time.time() - t:.1f}s", flush=True)


# ---------- The season under way ----------
# Parallel build jobs: ~20 selections each.
CHUNKS = {"NFL": 2, "College football": 6}


def _output(key: str, value: str) -> None:
    """A GitHub Actions step output (printed when run by hand)."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"{key}={value}\n")
    print(f"{key}={value}", flush=True)


def _fresh_stamps(league: leagues.League) -> tuple[str, str]:
    """The league's data stamp and its charting's, read now (their 60 s
    cache cleared)."""
    leagues.cfb_stamp.clear()
    leagues.nflverse_stamp.clear()
    return league.stamp(), leagues.nflverse_stamp("ftn_charting") if league.name == "NFL" else ""


def current_season(league: leagues.League) -> int | None:
    """The season under way (college and NFL seasons start in August or
    September and end in the new year), or None once it's over."""
    today = date.today()
    season = today.year if today.month >= 8 else today.year - 1
    return None if league.season_final(season) else season


def plan_current(league: leagues.League, out: Path, force: bool) -> None:
    season = current_season(league)
    stamp, chart_stamp = _fresh_stamps(league)
    if season is None or not stamp or "unknown" in (stamp[:7], chart_stamp[:7]):
        print(f"{league.name}: no season under way or no data stamp", flush=True)
        _output("build", "false")
        return
    code = leagues._CODE_VERSION
    published = leagues._read_manifest(league.name, season, leagues.CURRENT_STORE_URL) or {}
    build_name = season_store.build_id(code, stamp, chart_stamp)
    if not force and published.get("build") == build_name:
        print(f"{league.name} {season}: up to date (data {stamp})", flush=True)
        _output("build", "false")
        return
    t = time.time()
    try:
        pbp = league.season_pbp(season, stamp)
    except leagues.GameLoadError as e:
        if getattr(e, "transient", False):
            raise
        print(f"{league.name} {season}: {e}", flush=True)
        _output("build", "false")
        return
    games = season_store.season_games(pbp)
    teams = _teams(league, season, stamp)
    if _fresh_stamps(league) != (stamp, chart_stamp):
        sys.exit(f"{league.name} {season}: the data changed while loading; the next run builds it")
    index = leagues.SeasonIndex(games, teams)
    if not index.reg_weeks:
        print(f"{league.name} {season}: no regular-season games yet", flush=True)
        _output("build", "false")
        return
    names = [season_store.selection_name(*sel)
             for sel in season_store.stored_selections(index.reg_weeks, index.has_post)]
    (out / _name(league, season, "pbp", build_name)).write_bytes(season_store.pack_frame(pbp, code, stamp))
    (out / _name(league, season, "manifest")).write_text(json.dumps(season_store.manifest(
        code, games, teams, names, season=season, stamp=stamp, chart_stamp=chart_stamp, build=build_name)))
    print(f"{league.name} {season}: {len(names)} selections to build from data {stamp} "
          f"({time.time() - t:.1f}s)", flush=True)
    _output("build", "true")
    _output("chunks", json.dumps(list(range(min(CHUNKS[league.name], len(names))))))


def build_current(league: leagues.League, chunk: int, chunks: int, manifest_path: Path,
                  out: Path) -> None:
    m = json.loads(manifest_path.read_text())
    season, stamp = m["season"], m["stamp"]
    stamps = stamp, m["chart_stamp"]
    if m["code"] != leagues._CODE_VERSION:
        sys.exit("the manifest was built by other code")
    if _fresh_stamps(league) != stamps:
        sys.exit(f"{league.name} {season}: the data changed since the plan; the next run builds it")
    if chunk == 0:
        (out / _name(league, season, "season", m["build"])).write_bytes(
            build_by_game(league, season, stamp, stamp))
    index = leagues.SeasonIndex(leagues.pd.DataFrame(m["games"]), leagues.pd.Series(m["teams"]))
    by_name = {season_store.selection_name(*sel): sel
               for sel in season_store.stored_selections(index.reg_weeks, index.has_post)}
    # The longest (most weeks) first, dealt out in turn so the jobs take about as long.
    for name in sorted(m["selections"], key=lambda n: -by_name[n][1][1])[chunk::chunks]:
        t = time.time()
        (out / _name(league, season, name, m["build"])).write_bytes(
            build_selection(league, season, stamp, *by_name[name], index.reg_weeks, stamp))
        print(f"{league.name} {season} {name}: {time.time() - t:.1f}s", flush=True)
    if _fresh_stamps(league) != stamps:
        sys.exit(f"{league.name} {season}: the data changed during the build; the next run builds it")


def print_stale(league: leagues.League, manifest_path: Path, assets: Path) -> None:
    """The release's files of this season that belong to neither the new
    build nor the published one (pages that started on it finish on it).
    Run before the new manifest goes up."""
    m = json.loads(manifest_path.read_text())
    published = leagues._store_get(_name(league, m["season"], "manifest"), leagues.CURRENT_STORE_URL)
    keep = {m["build"], (json.loads(published) if published else {}).get("build")}
    own = _name(league, m["season"], "").removesuffix(".zip") + "_"
    for name in assets.read_text().split():
        if name.startswith(own) and name.endswith(".zip") and name.removeprefix(own).split("_")[0] not in keep:
            print(name)


def main() -> None:
    # The builder computes: it must not read the store it's rebuilding.
    leagues.CURRENT_STORE_LEAGUES, leagues.SEASON_STORE_FIRST = set(), {}
    args = [a for a in sys.argv[1:] if a != "--force"]

    def arg(i: int, default: str) -> str:
        return args[i] if len(args) > i else default

    if args[:2] == ["current", "stale"]:
        print_stale(leagues.LEAGUES[arg(4, "College football")], Path(args[2]), Path(args[3]))
        return
    at = {"plan": 2, "build": 5}[args[1]] if args[0] == "current" else 3 if args[0] == "baselines" else 2
    out = Path(arg(at, "season_store_out"))
    league = leagues.LEAGUES[arg(at + 1, "College football" if args[0] == "current" else "NFL")]
    out.mkdir(parents=True, exist_ok=True)
    if args[0] == "current":
        if args[1] == "plan":
            plan_current(league, out, "--force" in sys.argv)
        else:
            build_current(league, int(args[2]), int(args[3]), Path(args[4]), out)
        return
    first, last = (int(a) for a in args[at - 2:at])
    for season in range(first, last + 1):
        if args[0] == "baselines":
            build_baselines(league, season, out)
        elif not league.season_final(season):
            print(f"{league.name} {season}: not over yet, skipped")
        else:
            build(league, season, out)


if __name__ == "__main__":
    main()
