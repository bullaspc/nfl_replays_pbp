"""
Add today's mock drafts to models/mock_drafts.csv, the archive the Mock draft
page reads (mock_drafts.read_archive()), so the app itself makes no calls to
the mock drafts' sites.

    python tools/build_mock_drafts.py          # the next draft
    python tools/build_mock_drafts.py 2027     # a given draft

It reads each site's latest mock (mock_drafts.read_all(): the first three
rounds at most), adds the players' classes from the season's college rosters,
and appends the mocks that changed since their last stored version
with draft_year and as_of (today, UTC); a rerun the same day replaces that
day's rows. GitHub Actions runs it with the draft boards
(.github/workflows/draft_boards.yml) and commits the file.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mock_drafts as md  # noqa: E402


def main() -> int:
    today = datetime.now(timezone.utc).date()
    draft_year = int(sys.argv[1]) if len(sys.argv) > 1 else (today.year + 1 if today.month >= 5 else today.year)
    as_of = today.isoformat()
    snap, failed = md.read_all(draft_year, today)
    for label, why in failed.items():
        print(f"  ! {label}: {why}")
    if snap.empty:
        print("Nothing read: the archive is left as it was.")
        return 1
    snap = md.add_classes(snap, draft_year)
    for (source, author), g in snap.groupby(["source", "author"]):
        print(f"  {md.mock_label(source, author)}: {len(g)} picks, updated {g['published'].iloc[0]}, "
              f"{g['class'].notna().sum()} with a class")
    old = md.read_archive()
    old = old[~((old["draft_year"] == draft_year) & (old["as_of"] == as_of))]
    stored = old[old["draft_year"] == draft_year]
    stored = stored[stored["as_of"] == stored.groupby(["source", "author"])["as_of"].transform("max")]
    new = md.changed_mocks(snap, stored)
    new = new.assign(draft_year=draft_year, as_of=as_of)[md.ARCHIVE_COLS]
    out = pd.DataFrame([*old.to_dict("records"), *new.to_dict("records")], columns=md.ARCHIVE_COLS)
    out["pick"] = pd.to_numeric(out["pick"]).astype("Int64")
    out = out.sort_values(["draft_year", "as_of", "source", "author", "pick"], kind="stable")
    out.to_csv(md.ARCHIVE, index=False)
    n = new.groupby(["source", "author"]).ngroups
    print(f"{draft_year} draft, {as_of}: {snap.groupby(['source', 'author']).ngroups} mocks read, "
          f"{n} new or changed; {md.ARCHIVE.name} has {len(out)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
