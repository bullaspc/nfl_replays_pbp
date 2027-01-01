#!/usr/bin/env bash
# Upload files to the $RELEASE release of $GITHUB_REPOSITORY, replacing the ones
# already there: what the season store workflows publish with. GitHub now and
# then answers HTTP 500 on one file, and `gh` then stops with the rest not
# uploaded, so the upload is tried again, up to 5 times over 2.5 minutes.
# Exits 1 if it never gets through, so a manifest uploaded after it isn't.
#
#     bash tools/upload_release.sh out/*.zip
set -u
tries=5
wait=${RETRY_SECS:-10}
for ((i = 1; i <= tries; i++)); do
  gh release upload "$RELEASE" -R "$GITHUB_REPOSITORY" --clobber "$@" && exit 0
  if ((i < tries)); then
    echo "::warning::Upload failed (try $i of $tries), trying again in ${wait}s"
    sleep "$wait"
    wait=$((wait * 2))
  fi
done
echo "::error::Upload failed $tries times"
exit 1
