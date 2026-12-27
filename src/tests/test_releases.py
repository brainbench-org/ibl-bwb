"""A version must read the files that release held, or say which ones are missing."""

import logging

import h5py
import numpy as np
import pytest
from torch_brain.data import ArrayDict, BrainsetDescription, Data, Interval

from core.data import build_version, in_release, read_recording_ids, resolve_release
from core.data.releases import _FILE_VERSIONS
from core.dataset import IBLBrainWideBench2026
from core.utils.exceptions import DatasetContractError

DIRNAME = "ibl_brain_wide_bench_2026"
REBUILT = next(r for r, v in _FILE_VERSIONS["1.0.0"].items() if v == "1.0.0")
UNCHANGED = next(r for r, v in _FILE_VERSIONS["1.0.0"].items() if v == "0.1.0")


def _write(folder, rid, stamp):
    path = folder / DIRNAME / "pretrain" / f"{rid}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    brainset = BrainsetDescription(
        id=DIRNAME,
        origin_version="0.0.1",
        derived_version=stamp,
        source="one-api",
        description="test",
    )
    with h5py.File(path, "w") as f:
        Data(
            brainset=brainset,
            session=Data(id=rid),
            subject=Data(id="mouse"),
            units=ArrayDict(id=np.array(["unit"])),
            probes=ArrayDict(id=np.array(["probe"])),
            domain=Interval(0.0, 1.0),
        ).to_hdf5(f)


def _read(root, **kwargs):
    return IBLBrainWideBench2026(
        root=str(root), split=None, recording_ids=[REBUILT, UNCHANGED], **kwargs
    )


def _stamp(dataset, rid):
    return str(dataset.get_recording(rid).brainset.derived_version)


@pytest.fixture(autouse=True)
def no_env_version(monkeypatch):
    monkeypatch.delenv("BWB_DATA_VERSION", raising=False)


@pytest.fixture
def root(tmp_path):
    """An up to date download, with the archive beside it."""
    _write(tmp_path, REBUILT, "1.0.0")
    _write(tmp_path, UNCHANGED, "0.1.0")
    _write(tmp_path / "archive" / "0.1.0", REBUILT, "0.1.0")
    return tmp_path


def test_every_release_lists_every_session():
    for files in _FILE_VERSIONS.values():
        assert sorted(files) == sorted(read_recording_ids("pretrain") + read_recording_ids("eval"))


def test_eval_files_never_changed():
    for files in _FILE_VERSIONS.values():
        assert {files[rid] for rid in read_recording_ids("eval")} == {"0.1.0"}


def test_latest_is_the_default(root):
    dataset = _read(root)
    assert dataset.dataset_version == "1.0.0"
    assert (_stamp(dataset, REBUILT), _stamp(dataset, UNCHANGED)) == ("1.0.0", "0.1.0")


@pytest.mark.parametrize("by_env", [False, True])
def test_older_version_reads_the_archive(root, monkeypatch, by_env):
    if by_env:
        monkeypatch.setenv("BWB_DATA_VERSION", "0.1.0")
    dataset = _read(root) if by_env else _read(root, version="0.1.0")
    assert dataset.dataset_version == "0.1.0"
    assert _stamp(dataset, REBUILT) == "0.1.0"
    assert dataset.recording_ids == sorted([REBUILT, UNCHANGED])


def test_older_version_without_the_archive_says_what_to_download(root):
    (root / "archive" / "0.1.0" / DIRNAME / "pretrain" / f"{REBUILT}.h5").unlink()
    with pytest.raises(DatasetContractError, match="aws s3 sync s3://brain-wide-bench/archive"):
        _read(root, version="0.1.0")


def test_outdated_files_warn_and_report_their_own_version(tmp_path, caplog):
    for rid in (REBUILT, UNCHANGED):
        _write(tmp_path, rid, "0.1.0")
    with caplog.at_level(logging.WARNING):
        dataset = _read(tmp_path)
    assert "1 of 2 pretrain recordings" in caplog.text
    assert dataset.dataset_version == "0.1.0"
    assert _read(tmp_path, version="0.1.0").dataset_version == "0.1.0"
    with pytest.raises(DatasetContractError):
        _read(tmp_path, version="1.0.0")


def test_a_full_rebuild_is_accepted():
    assert build_version(UNCHANGED, "1.0.0") == "0.1.0"
    assert in_release(UNCHANGED, "1.0.0", "1.0.0")
    assert not in_release(UNCHANGED, "1.0.0", "0.1.0")


def test_unknown_version():
    with pytest.raises(ValueError, match="choose from"):
        resolve_release("0.2.0")
