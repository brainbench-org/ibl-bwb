# How the published build was made

A record of what was run, not instructions to run it. To run the pipeline yourself, see
the [pipeline README](../README.md).

## The 0.1.0 build

Two passes over the same sessions from the root of the repository, differing only in unit
filtering and destination:

```shell
# all units, for TS1
brainsets prepare ./ibl_brain_wide_bench_2026 --local --processed-dir <data_root>/all_units

# selected units, for TS2 and TS3
brainsets prepare ./ibl_brain_wide_bench_2026 --local --processed-dir <data_root>/selected_units --unit-filter all
```

Both trees were then uploaded to `s3://brain-wide-bench/brainsets/`, under `all_units` and
`selected_units`. The LFP tier was built separately and sits alongside them under
`lfp/ibl_brain_wide_bench_2026/<version>/`. See the
[dataset guide](https://brainbench-org.github.io/ibl-bwb/guides/dataset.html) for how to
download any of them.

## The 1.0.0 build

Same two passes, restricted to the 33 sessions at `1.0.0` in `src/core/data/release_1.0.0.csv` with
`--list-sessions`. The files they replace were first copied to
`s3://brain-wide-bench/archive/0.1.0/<build>/ibl_brain_wide_bench_2026/pretrain/`.

## The split

`eid_split.py` produced `data/pretrain_eids.txt` and `data/eval_eids.txt`. It holds the
seed, the QC conditions a subject had to meet, and the three cerebellar subjects added by
hand to keep CB coverage in eval. It is kept as a record: rerunning it writes only
`splits.csv` beside itself and touches neither EID list.

## LFP

Each version was split out of a merged lfpack archive one recording at a time, keeping the
recordings whose session is in `data/pretrain_eids.txt` or `data/eval_eids.txt`, and each
recording was uploaded to `s3://brain-wide-bench/brainsets/lfp/ibl_brain_wide_bench_2026/<version>/<pid>.h5`.

- `v03/` (archived in 1.0.0): the lfpack mild-tier archive of the ephys-atlas recordings (688 recordings shipped,
  2026-09-05). Server-side copy of the original unversioned keys, removed 2026-11-23.
- `v05/`: `lf_compressed_v05_a2p5_fine_all_bwm.h5`, the BWM fine tier (alpha = 2.5) written by
  lfpack 1.2.0, from `s3://ibl-brain-wide-map-public/resources/ibl-agent-data/` (688
  recordings shipped, 2026-11-18). In 1.0.0, the sync knots of 22 recordings were replaced by the
  corrected ones registered in IBL's revisions `2026-12-14` and `2026-12-21`.
