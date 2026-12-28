"""
A Cloud Storage bucket behind the disk caches: what one Cloud Run instance
(or the warm-up job, tools/warm_bucket.py) downloaded or computed, the next
one copies instead of starting over. Cloud Run's disk is empty on every new
instance.

`DATA_BUCKET` names the bucket. Without it, or while the bucket can't be
reached, get() and exists() say no and put() does nothing, so the caches work
as they do on their own. Objects are whole files named by what they were built
from, never changed in place, under a folder that says how long they live
(the lifecycle rules in tools/bucket_lifecycle.json):

- `KEEP`: finished seasons' published files, for good;
- `CODE`: built by the app's own code, whose hash is in the name: 90 days;
- `RECENT`: the season under way, replaced at each rebuild of its data: 7 days.

The bucket must stay private and writable by the app and the job only: some
of its files are pickles (leagues.disk_cached), which run code when read.

The token comes from `GCS_TOKEN` (the job) or Cloud Run's metadata server.
No Streamlit calls, and nothing here raises.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests

KEEP, CODE, RECENT = "keep", "code", "recent"
API = "https://storage.googleapis.com"
METADATA = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
RETRY_AFTER_SECS = 120  # how long the bucket is left alone after an error

_log = logging.getLogger(__name__)
_lock = threading.Lock()
_token: tuple[float, str] = (0.0, "")  # (good until, token)
_down_until = 0.0


def name() -> str:
    """The bucket's name; "" when none is configured."""
    return os.environ.get("DATA_BUCKET", "").strip().removeprefix("gs://").strip("/")


def _bearer() -> str:
    global _token
    if os.environ.get("GCS_TOKEN"):
        return os.environ["GCS_TOKEN"]
    with _lock:
        if time.time() > _token[0]:
            r = requests.get(METADATA, headers={"Metadata-Flavor": "Google"}, timeout=3)
            r.raise_for_status()
            t = r.json()
            _token = (time.time() + int(t["expires_in"]) - 120, t["access_token"])
        return _token[1]


def _call(method: str, url: str, **kw) -> requests.Response | None:
    """The response, None on a 404 or any trouble; trouble rests the bucket."""
    global _down_until
    if not name() or time.time() < _down_until:
        return None
    try:
        r = requests.request(method, url, headers={"Authorization": f"Bearer {_bearer()}"}, **kw)
        if r.status_code == 404 and method == "GET":
            r.close()
            return None
        r.raise_for_status()
        return r
    except Exception as e:
        _trouble(e)
        return None


def _trouble(e: Exception) -> None:
    global _down_until
    _down_until = time.time() + RETRY_AFTER_SECS
    _log.warning("Bucket %s skipped for %d s: %s", name(), RETRY_AFTER_SECS, e)


def _object_url(obj: str) -> str:
    return f"{API}/storage/v1/b/{quote(name(), safe='')}/o/{quote(obj, safe='')}"


def exists(obj: str) -> bool:
    return _call("GET", _object_url(obj), params={"fields": "name"}, timeout=10) is not None


def get(obj: str, path: Path) -> bool:
    """The object copied to `path`, whole or not at all; False without one."""
    r = _call("GET", _object_url(obj), params={"alt": "media"}, timeout=(5, 60), stream=True)
    if r is None:
        return False
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with r:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            size = r.headers.get("Content-Length")
        if size is not None and tmp.stat().st_size != int(size):
            raise OSError(f"{obj} came through incomplete")
        os.replace(tmp, path)
        return True
    except Exception as e:
        _trouble(e)
        return False
    finally:
        tmp.unlink(missing_ok=True)


def put(path: Path, obj: str) -> bool:
    """`path` saved as the object, replacing one of that name."""
    if not name():
        return False
    try:
        with path.open("rb") as f:
            r = _call("POST", f"{API}/upload/storage/v1/b/{quote(name(), safe='')}/o",
                      params={"uploadType": "media", "name": obj}, data=f, timeout=(5, 120))
        return r is not None
    except OSError:
        return False
