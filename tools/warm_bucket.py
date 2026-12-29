"""
Fill the app's bucket (bucket.py) with the Ask the data page's files, so no
visitor waits for them: a college season takes about 13 s to build.

Only what the bucket lacks is built: after the first run that's the season
under way, once its data is rebuilt, and college plays when cfb_feed.py
changes. .github/workflows/warm_bucket.yml runs it every few hours.

    DATA_BUCKET=name GCS_TOKEN=... python tools/warm_bucket.py [NFL|CFB] [chunk chunks]
"""
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if not os.environ.get("ASK_DATA_DIR"):
    os.environ["ASK_DATA_DIR"] = tempfile.mkdtemp(prefix="warm_bucket_")
import ask_data  # noqa: E402
import bucket  # noqa: E402

args = sys.argv[1:]
leagues = [args[0]] if args else list(ask_data.TABLES)
chunk, chunks = (int(args[1]), int(args[2])) if len(args) > 2 else (0, 1)
if not bucket.name():
    sys.exit("Set DATA_BUCKET.")

latest = ask_data.latest_season()
failed = []


def warm(src) -> str:
    """What happened to one file: there, built, unpublished or FAILED."""
    shared = src.paths()[1]
    if not shared:
        return "FAILED (its release's stamp can't be read)"
    if bucket.exists(shared):
        return "there"
    try:
        if ask_data._file(src) is None:
            return "unpublished"
    except Exception as e:
        return f"FAILED ({e})"
    # An upload that didn't work doesn't raise: look.
    return "built" if bucket.exists(shared) else "FAILED (not in the bucket)"


def one(src) -> str:
    t = time.time()
    what = warm(src)
    if what != "there":
        print(f"{src.name}: {what} ({time.time() - t:.0f} s)", flush=True)
    if what.startswith("FAILED"):
        failed.append(src.name)
    return what.split()[0]


files = [s for league in leagues for s in ask_data.sources(league, latest)]
if chunks > 1:  # by season, so a season's plays and player games stay together
    files = [s for s in files if (int(s.name[-4:]) if s.name[-4:].isdigit() else 0) % chunks == chunk]
with ThreadPoolExecutor(8) as pool:
    done = list(pool.map(one, files))
print({k: done.count(k) for k in sorted(set(done))})
sys.exit(bool(failed))
