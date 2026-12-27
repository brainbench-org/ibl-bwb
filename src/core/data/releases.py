"""Which build of each session belongs to each release of the dataset.

Every release has a table, ``release_<version>.csv``, listing all its sessions and the version of
each file. A release rebuilds only the sessions that changed, so ``file_version``, which is also
the ``derived_version`` stamped in the file, is the release that last rebuilt it. The bucket serves
the latest files, and keeps the ones they replaced under ``archive/<version>/``.
"""

import csv
import os
from pathlib import Path

ARCHIVE_BUCKET = "s3://brain-wide-bench/archive"

# oldest first
RELEASES: tuple[str, ...] = ("0.1.0", "1.0.0")
LATEST_RELEASE = RELEASES[-1]


def _read_release(version: str) -> dict[str, str]:
    """The file version of every session in one release."""
    with Path(__file__).with_name(f"release_{version}.csv").open(newline="") as f:
        return {row["session_id"]: row["file_version"] for row in csv.DictReader(f)}


_FILE_VERSIONS: dict[str, dict[str, str]] = {v: _read_release(v) for v in RELEASES}


def resolve_release(version: str | None) -> str:
    """The release to read: ``version``, else ``BWB_DATA_VERSION``, else the latest."""
    version = version or os.environ.get("BWB_DATA_VERSION") or LATEST_RELEASE
    if version not in RELEASES:
        raise ValueError(f"unknown dataset version {version!r}, choose from {', '.join(RELEASES)}")
    return version


def build_version(recording_id: str, release: str) -> str:
    """The release that last rebuilt this recording, as of ``release``."""
    return _FILE_VERSIONS[release][recording_id]


def in_release(recording_id: str, stamp: str, release: str) -> bool:
    """Whether a file stamped ``stamp`` holds what ``release`` does for this recording.

    A stamp later than the last rebuild also passes, for a user who rebuilt every recording.
    """
    if stamp not in RELEASES:
        return False
    first, last = build_version(recording_id, release), release
    return RELEASES.index(first) <= RELEASES.index(stamp) <= RELEASES.index(last)
