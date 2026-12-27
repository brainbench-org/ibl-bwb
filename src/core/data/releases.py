"""Which build of each recording belongs to each release of the dataset.

A release rebuilds only the recordings that changed, so the ``derived_version`` stamped in a
file is the release that last rebuilt it, not the release it is read as. The bucket serves the
latest build of every recording, and keeps the ones it replaced under ``archive/<version>/``.
"""

import os
from pathlib import Path

ARCHIVE_BUCKET = "s3://brain-wide-bench/archive"
FIRST_RELEASE = "0.1.0"

# the recordings each later release rebuilt, oldest release first
_REBUILT: dict[str, frozenset[str]] = {
    "1.0.0": frozenset(Path(__file__).with_name("rebuilt_1.0.0.txt").read_text().split()),
}
RELEASES: tuple[str, ...] = (FIRST_RELEASE, *_REBUILT)
LATEST_RELEASE = RELEASES[-1]


def resolve_release(version: str | None) -> str:
    """The release to read: ``version``, else ``BWB_DATA_VERSION``, else the latest."""
    version = version or os.environ.get("BWB_DATA_VERSION") or LATEST_RELEASE
    if version not in RELEASES:
        raise ValueError(f"unknown dataset version {version!r}, choose from {', '.join(RELEASES)}")
    return version


def build_version(recording_id: str, release: str) -> str:
    """The release that last rebuilt this recording, as of ``release``."""
    upto = RELEASES[: RELEASES.index(release) + 1]
    return next((v for v in reversed(upto) if recording_id in _REBUILT.get(v, ())), FIRST_RELEASE)


def in_release(recording_id: str, stamp: str, release: str) -> bool:
    """Whether a file stamped ``stamp`` holds what ``release`` does for this recording.

    A stamp later than the last rebuild also passes, for a user who rebuilt every recording.
    """
    if stamp not in RELEASES:
        return False
    first, last = build_version(recording_id, release), release
    return RELEASES.index(first) <= RELEASES.index(stamp) <= RELEASES.index(last)
