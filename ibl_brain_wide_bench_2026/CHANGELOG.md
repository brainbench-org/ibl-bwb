# Brainset changelog

One entry per public `derived_version`, the literal in `pipeline.py` that every generated
`.h5` carries in its `brainset` metadata. The bucket is regenerated in place under the
same keys, so that field, not a filename or a download date, is what says which build
someone holds. Cache by ETag. A release only rebuilds the sessions it changes, and the files it
replaces are kept under `s3://brain-wide-bench/archive/<version>/`.

`0.1.0` is the first build released publicly. Everything before it was internal, was
never distributed, and is deliberately not described here.

This file records what changed between builds. What produced one specific file is a
different question, answered by the provenance block `get_provenance()` writes into it:
pipeline commit, tree cleanliness, arguments, timestamp, `ONE_REVISION_LAST_BEFORE`, and
the ONE-api, ibllib, iblatlas, numpy and scipy versions.

`origin_version` is the upstream IBL Brain Wide Map release, `0.0.1`.

## 1.0.0 (RELEASE_DATE)

33 of the 423 pretrain sessions are rebuilt, in both `all_units` and `selected_units`, and the
timing of 22 LFP recordings is corrected. The 29 eval sessions are unchanged, so models are
scored on the same data as with `0.1.0`. Retraining on `1.0.0` can move a score. The other 419 sessions keep their `0.1.0` files and label: the
loader knows which files make up each version.

To load the previous files, see *Versions* in the dataset guide.

### Fixed

- **Probe sync lag**, 17 sessions. The probe sync missed its first pulses, so all spikes were
  shifted against behavior by a multiple of 0.5 s
  ([details](https://github.com/int-brain-lab/iblalyx/issues/186)).

  | Session | Probe | Correction |
  |---|---|---|
  | `004d8fd5-41e7-4f1b-a45b-0d4ad76fe446` | probe00 | -0.5 s |
  | `11163613-a6c9-4975-9586-84dc00481547` | probe00 | -0.5 s |
  | `15b69921-d471-4ded-8814-2adad954bcd8` | probe00 | -0.5 s |
  | `35eeb752-8f4f-4040-9714-ba0f5b7ccdfe` | probe00 | -0.5 s |
  | `3f71aa98-08c6-4e79-b4c8-00eae4f03eff` | probe00 | -0.5 s |
  | `5ae68c54-2897-4d3a-8120-426150704385` | probe00 | -0.5 s |
  | `768a371d-7e88-47f8-bf21-4a6a6570dd6e` | probe00 | +1.0 s |
  | `7dd27c2f-9544-448d-918d-be0f9837b0e0` | probe00 | -0.5 s |
  | `8a3a0197-b40a-449f-be55-c00b23253bbf` | probe00 | +1.0 s |
  | `97c1d08d-57b4-4595-8052-91eb84ebfd74` | probe00 | -0.5 s |
  | `a1782f4f-86b0-480c-a7f2-3d8f1ab482ab` | probe00 | -0.5 s |
  | `a7eba2cf-427f-4df9-879b-e53e962eae18` | probe00 | -0.5 s |
  | `af55d16f-0e31-4073-bdb5-26da54914aa2` | probe00 | +3.0 s |
  | `b182b754-3c3e-4942-8144-6ee790926b58` | probe01 | +1.0 s |
  | `c46b8def-620d-4d70-9397-be5694255f73` | probe00 | +1.5 s |
  | `ca4ecb4c-4b60-4723-9b9e-2c54a6290a53` | probe00 | -0.5 s |
  | `ebce500b-c530-47de-8cb1-963c552703ea` | probe00 | -0.5 s |

- **Probe sync glitches**, 3 sessions. Spikes drifted from behavior after a glitch in the sync
  pulses ([details](https://github.com/int-brain-lab/lfpack/issues/8)).

  | Session | Probe | Correction |
  |---|---|---|
  | `8b1f4024-3d96-4ee7-95f9-8a1dfd4ce4ef` | probe00 | up to 13 ms |
  | `a4a74102-2af5-45dc-9e41-ef7f5aed88be` | probe00 | up to 3.2 s |
  | `a4a74102-2af5-45dc-9e41-ef7f5aed88be` | probe01 | up to 3.2 s |
  | `caa5dddc-9290-4e27-9f5e-575ba3598614` | probe00 | up to 2 ms |
  | `caa5dddc-9290-4e27-9f5e-575ba3598614` | probe01 | up to 2 ms |

- **Electrode positions**, 14 sessions. `0.1.0` missed the refined histology alignments IBL
  released in 2026-Q3. Unit locations and brain regions change: 5,042 of the
  14,042 units in these sessions get another Cosmos region. TS3 now has 41,799 pretrain units
  instead of 41,834, and 217 of them have another label.

  | Session | Probe | Largest move |
  |---|---|---|
  | `1eac875c-feaa-4a30-b148-059b954b11d8` | probe01 | 0.9 mm |
  | `27ef44c0-acb2-4220-b776-477d0d5abd35` | probe00 | 0.8 mm |
  | `3e6a97d3-3991-49e2-b346-6948cb4580fb` | probe01 | 1.2 mm |
  | `4546cd60-fa2a-4d20-a9b6-d091e01d16f2` | probe00 | 0.5 mm |
  | `7dd27c2f-9544-448d-918d-be0f9837b0e0` | probe00 | 1.5 mm |
  | `87ad026d-5b95-4022-8d59-c260870d830f` | probe00 | 1.0 mm |
  | `90e74228-fd1a-482f-bd56-05dbad132861` | probe00 | 1.2 mm |
  | `b887df2c-bb9c-44c9-a9c0-538da87b2cab` | probe01 | 0.3 mm |
  | `e0928e11-2b86-4387-a203-80c77fab5d52` | probe00 | 1.5 mm |
  | `e6043c7d-8f6e-4b66-8309-2ec0abac0f79` | probe00 | 0.9 mm |
  | `e6bdb1f4-b0bf-4451-8f23-4384f2102f91` | probe00 | 1.3 mm |
  | `f5591ac5-311d-4fa8-9bad-029d7be9c491` | probe00 | 1.0 mm |
  | `f8d5c8b0-b931-4151-b86c-c471e2e80e5d` | probe00 | 2.4 mm |
  | `f8d5c8b0-b931-4151-b86c-c471e2e80e5d` | probe01 | 0.2 mm |
  | `fd03d365-91df-41e2-ad81-9e0e4b9f5c7b` | probe00 | 1.0 mm |

- **LFP** (`v05`): the timing of the 22 probes with a sync lag or glitch above. The signals and
  electrode positions are unchanged.

### Changed

- LFP `v03` moved to the archive.
- `ONE_REVISION_LAST_BEFORE` is `2026-12-22`.

### Known issues

- In 4 eval probes, IBL's electrode positions differ by up to 91 µm between two public files.
  12 of the 3,222 units TS3 scores would get another Cosmos label with the more recent one.
  The labels are kept as they are until this is resolved upstream.

## 0.1.0 (2026-09-20)

The first public build: 452 sessions from the IBL Brain Wide Map, 423 for pretraining and
29 held out for evaluation, in two variants of 904 files in total.

- `all_units` keeps every unit the spike sorter returned. TS1 reports on this build.
- `selected_units` applies the quality filters, firing rate and unit QC throughout and
  probe QC on the eval sessions. TS2 and TS3 require it and refuse to run without it.

What each file contains, and the split and normalization conventions behind it, is in
[README.md](https://github.com/brainbench-org/ibl-bwb/blob/main/ibl_brain_wide_bench_2026/README.md)
and the dataset guide.
