"""The unit and recording bookkeeping a build carries into every task suite."""

from .recording_ids import RecordingIdList, read_recording_ids
from .releases import (
    ARCHIVE_BUCKET,
    LATEST_RELEASE,
    RELEASES,
    build_version,
    in_release,
    resolve_release,
)
from .unit_filtering import (
    BuildUnitFiltering,
    UnitFiltering,
    UnitFilteringInfo,
    enforce_unit_filtering,
    read_build_unit_filtering,
)

__all__ = [
    "ARCHIVE_BUCKET",
    "LATEST_RELEASE",
    "RELEASES",
    "BuildUnitFiltering",
    "RecordingIdList",
    "UnitFiltering",
    "UnitFilteringInfo",
    "build_version",
    "enforce_unit_filtering",
    "in_release",
    "read_build_unit_filtering",
    "read_recording_ids",
    "resolve_release",
]

__api_ref__ = {
    "description": None,
    "sections": [
        {
            "title": "Unit filtering",
            "autosummary": [
                "UnitFilteringInfo",
                "BuildUnitFiltering",
                "read_build_unit_filtering",
                "enforce_unit_filtering",
            ],
        },
        {
            "title": "Recording ids",
            "autosummary": ["read_recording_ids"],
        },
        {
            "title": "Releases",
            "autosummary": ["resolve_release", "build_version", "in_release"],
        },
    ],
}
