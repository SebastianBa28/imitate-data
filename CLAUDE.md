# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Imitation-learning data pipeline: record demonstrations with Meta Project Aria Gen2 glasses, turn each
`.vrs` into 3D object-point and hand trajectories (AINA recipe, arXiv 2511.16661), then pack all
recordings into a LeRobot dataset on the Hugging Face Hub. A second pipeline (`scene_*.py`) does the same for
in-scene demos from fixed RGB-D cameras (two OAKs, recorded with `record_cams.py`; earlier demos D435 + OAK at
1080p, recorded with the old repo's `imitate_aria` branch `in-scene` recorder), fused into a ChArUco-calibrated table
frame. Since 2026-12-07 the OAKs run in the full-sensor 4:3 mode at 1344x1008 (bigger field of view). The current
calibration is `raw_data/calib/cams_dec11/` (2026-12-11, hand-eye run `handeye_dec11_1`; `oak` unit
`1844301041F9AC0F00` since 2026-12-10, both cameras at factory focus (lens 128 / 130, `focal_scale` 1), 7 mm board;
the cameras moved since `cams_dec10_1`: 36.5 mm / 7.1 deg relative to each other). Older calibrations were deleted in
both repos. It comes from the old repo's live still-capture tools `packages/calibrate/` (`imitate_aria`
branch `foundationpose`: `cd packages/deploy && pixi run calib-cams` / `calib-handeye`, focus and serials read from
its `config/station.yaml`); copy `cam_world_calib.json` + `session.json` from its `raw_data/calib/cams_<date>/` and
`world_base_calib.json` from `raw_data/calib/handeye_<date>/` into one folder here. This repo's own `scene_calib.py` /
`scene_handeye.py` are the earlier clip-based tools (no serial or focus in their output); not used for this setup.
`record_cams.py` pins the OAK serials (`MXIDS`, keep in step with `station.yaml` `cameras.mxid`), opens each camera
at the calibration's lens position and refuses to record if serial, lens, size or K differ from `--calib`;
`scene_process.py` refuses a demo whose size/K differ from its calibration. All code is in `packages/data/`.
Training lives in the separate repo `imitate-il`; robot deployment is still in the old `imitate_aria` repo (to be
split out). The contract with both is the LeRobot dataset on the Hub and the recording folder format. The deployed
policies there (Dec 10) were trained on FoundationPose object points, which nothing in this repo produces: object
points here are still DINO/SAM 2/CoTracker3 tracks lifted with depth.

## Commands

Environment is managed by uv (Python 3.12, CUDA 12.8 torch, versions pinned in `uv.lock`). No tests,
linter or build step exist; these are standalone scripts (`package = false`). Scripts import their
siblings and the shared core package directly (`from dataset_io import ...`, `from aina.track import ...`), so run
them by path from the repo root, as below. Relative
defaults (`output/`, `datasets/`, `sam2.1_l.pt`) resolve against the cwd.

```bash
bash scripts/setup.sh                      # once: uv sync + FoundationStereo (pinned commit, patched) + checkpoint into third_party/
uv run python packages/data/record_session.py --name demo23 --data-dir raw_data/wild   # record, ENTER to stop (default dir is data/)
uv run python packages/data/post_process.py --vrs raw_data/wild/demo23_nov24.vrs   # full pipeline
uv run python packages/data/post_process.py --vrs ... --stop 60                    # quick test on first 60 frames
uv run python packages/data/post_process.py --vrs ... --append-to [DIR] [--keep-output]  # also append to datasets/imitate-aria, delete output folder
uv run python packages/data/log.py --overwrite | --append FOLDER... | --push [--public]  # build / append / upload (Hub: SebastianBa28/imitate-aria)
# in-scene (raw_data/scene/<demo>/, one folder per recording):
uv run python packages/data/record_cams.py --name rubiks_insc --calib raw_data/calib/cams_dec11 [--cams oak_1] [--preview]  # ENTER stops; only one process may hold the OAKs (stop oak_node / calib tools)
uv run python packages/data/scene_pack.py raw_data/scene/* [--delete-frames]     # JPEG/PNG -> color.mp4 + lossless FFV1 depth.mkv
uv run python packages/data/scene_calib.py --make-board   # printable ChArUco board (PNG+PDF) into packages/data/assets/
uv run python packages/data/scene_calib.py raw_data/scene/calib_nov30 [--square-mm 36]   # ChArUco clip -> cam_world_calib.json (T_world_cam, depth correction)
#   other board: --squares 10x5 --dictionary DICT_6X6_250 --square-mm 25 --marker-mm 18 --board-z-mm 3 (screen, nov29)
uv run python packages/data/scene_calib_view.py raw_data/scene/calib_nov30 [--ply]  # check: depth clouds fused in the table frame
uv run python packages/data/scene_handeye.py raw_data/scene/handeye_nov30* [--tag-mm 80] [--dry-run]  # -> world_base_calib.json (T_base_world)
uv run python packages/data/scene_process.py raw_data/scene/rubiks_insc_nov30 [--stop 60] [--calib none --cams oak] [--append-to]
uv run python packages/data/log.py --overwrite --input output/scene --repo-id SebastianBa28/imitate-aria-scene
# Aria -> in-scene reference demo's table frame (AINA domain alignment), then a separate aligned dataset:
uv run python packages/data/align.py output/wild/* output/rubiks_nov30* [--ref output/scene/<demo>] [--rotation pointing|kabsch2d|aina]
uv run python packages/data/log.py --overwrite --input output/wild output/scene --robot-frame --trim   # (or --align: table frame)
# batch QA (latest: logs/batch_ziad_dec07/; edit SRC/ROOT/BAK paths in run_batch.sh first; ROOT still points into ../imitate_aria/datasets): post-process each VRS,
# one health row per npz, append the healthy ones (log.py --append ... --root DIR), never pushes
bash logs/batch_ziad_dec07/run_batch.sh
uv run python logs/batch_ziad_dec07/health.py output/<stem>/<stem>_aina.npz [--full]
uv run python logs/batch_ziad_dec07/summarize.py [OUT_DIR]   # stats.jsonl -> summary.md + seg_montage.jpg
```

Needs an NVIDIA GPU (developed on an 8 GB RTX 4060 Ti — keep memory use in mind; `--tracker online`
and `--scale` exist for this). First `post_process.py` run downloads SAM 2.1-L (`sam2.1_l.pt` into the
cwd), Grounding DINO (HF cache) and CoTracker3 (torch hub).

## Architecture

**Stages and their contracts** (each stage only reads the previous one's files):
1. `record_session.py` drives the `aria_gen2` CLI → `raw_data/<name>_<mon><day>.vrs`.
2. `post_process.py` (one file, all steps in `main()`) → `output/<stem>/`:
   auto-start (first frame with a VIO pose) → Grounding DINO boxes on **frame 0 only** (boxes over `--box-max-area` of the frame skipped: a hand over the
   cardboard box makes DINO box the whole table; if the cube is out of view or under the fingers, pass `--start`) → SAM 2
   masks → sample `N_POINTS` per mask on an even grid (`grid_sample`) → CoTracker3 tracks them through the clip (no re-detection) →
   rectify the two front SLAM cameras (`RectifiedStereo`) → FoundationStereo disparity → depth →
   project into RGB (`FastProjector`, z-buffered) → each tracked point reads depth in a
   `LIFT_RADIUS` window → VIO pose puts it in world. Hand landmarks come from on-device hand tracking
   (`read_hands`), wrist frames from landmarks 5/8/17 (`wrist_poses`).
   Main output is `<stem>_aina.npz`; its full schema is in the module docstring — keep that docstring
   and the README in sync when changing outputs.
3. `dataset_io.py` (`EpisodeWriter`) turns one output folder into one LeRobot episode (state/action =
   right-hand 5 fingertips + wrist + index/pinky knuckles = 24 values, action = next frame's state; object points; `*_valid` flags), creating the
   dataset from the first episode or reopening it with `LeRobotDataset.resume`. Used by both `log.py`
   and `post_process.py --append-to`; `meta/sources.json` (vrs stems) prevents duplicates,
   `meta/objects.json` holds the fixed per-object point-slot layout (`sum(N_POINTS)` slots).

**Shared core `packages/data/aina/`** (moved out of post_process.py, behaviour unchanged): `config.py` (PROMPTS,
N_POINTS, LIFT_RADIUS), `segment.py`, `track.py`, `lift.py` (window-median lift from a per-pixel 3D buffer),
`overlay.py`, `hands.py` (Aria landmark order, `openpose_to_aria`, `wrist_poses`), `geometry.py`, `scene_io.py`
(record_cams reader, raw or packed, frame pairing by `t_capture_s`, `find_calib`), `hands_wilor.py` (WiLoR +
`place_metric`).

**In-scene pipeline:** `scene_calib.py`: world = table frame from the board lying flat during the first `--flat-s`
seconds, then a joint least-squares fit over the frames both cameras see. `scene_process.py`: per camera seg/track/lift
with the aligned sensor depth (no FoundationStereo), `N_POINTS[k] // n_cams` points per camera, concatenated; WiLoR
hands triangulated across cameras or single view (metric shape + depth). Writes the Aria npz keys (plus per-camera
fields: `point_cam`, `T_world_cam`, `hand_uv` (C,T,...), `videos` JSON) to `output/scene/<demo>/`, so `dataset_io.py`
works unchanged. Scene episodes go into the Aria dataset (one camera, see Domain alignment) or a separate one. `scene_handeye.py` solves
`T_base_world` (robot base <- table) from hand-eye sessions (`record_handeye.py`, robot side, old repo branch `in-scene`, like `record_cams.py`: AprilTag on the flange, `poses.json`
with the ROS EE pose per still pose): loop `T_base_ee @ T_ee_tag = T_base_world @ T_world_cam @ T_cam_tag`,
`cv2.calibrateRobotWorldHandEye` init, then tag-corner reprojection least squares over all cameras; writes
`T_base_world` + a `handeye` block into `world_base_calib.json` next to the clip's `cam_world_calib.json` (written by
`scene_calib.py`), with the sha256 of the camera-world file it was solved against: after re-running `scene_calib.py`,
`load_calib` refuses the old `world_base_calib.json` until `scene_handeye.py` runs again (`load_calib(..., with_base=False)`
reads the camera part only). Clips from before the split have one `calib.json` with both, still read when
`cam_world_calib.json` is absent (`aina/scene_io.py`: `calib_file`, `load_calib`). The npz stays in the table frame; `log.py --robot-frame` applies `T_base_world`.
Git tracks only `raw_data/calib/*/*.json` and `output/scene/<demo>/` minus videos (`.gitignore` exceptions); the npz
stores `calib_file` as an absolute path.

**Domain alignment (`align.py`, AINA Sec. III-B3):** one rigid transform per Aria recording into the in-scene
reference demo's table frame: yaw about z from the right hand at the start, translation = reference object-point
centroid minus the rotated Aria centroid (first `--frames` frames). Writes `<stem>_align.json` (`T_ref_world` + checks)
next to the npz and `output/align_check.png`. `dataset_io.py` applies frames at write time (npz untouched): native,
`--align` (reference table frame) or `--robot-frame` (`T_base_world` of the episode's / reference's calibration on top);
`--trim` cuts each episode after the right hand last was in the workspace (`trim_end`). `meta/settings.json` records
these; mismatching episodes are refused. Videos are always written. An in-scene episode can join an Aria dataset: one camera (`--scene-cam`, default the first) stands in for the Aria videos, letterboxed (`log.py --input output/wild output/scene`, Aria folders first since the first episode sets the video features). AINA's own yaw (full 3D Kabsch on 21 keypoints, then the Euler z angle) failed on our data: the
reference hand is held sideways and the Aria hands palm-down, so Kabsch wanted 60–140° of tilt. The default is the hand's
pointing direction (wrist → middle knuckle, xy), which agrees with a yaw-only 2D Kabsch within ~20°. The object heading
(cube → box) is only a check: layouts differ between demos. WiLoR comes from git; its pinned requirements are replaced via
`[[tool.uv.dependency-metadata]]` in pyproject (they would downgrade torch). Its MANO pickle is rewritten once
without chumpy.

**Conventions that span files:**
- Missing data is **NaN** in the npz (never zero/filled). `dataset_io.py` converts NaN → 0 plus a `*_valid`
  flag because LeRobot stats can't handle NaN.
- `T_a_b` maps b-frame points into frame a. "world" = on-device VIO frame (gravity-aligned, Z up),
  only consistent within one `session_idx`; the Aria npz is never re-framed (table / robot frames are applied only at
  dataset write time, see Domain alignment).
- Row t of every per-frame array = frame t of every saved video (`_rgb`, `_overlay`, `_depth`).
- Objects tracked are set by the `PROMPTS` / `N_POINTS` constants in `aina/config.py` (not CLI
  flags). The first episode fixes prompts, `N_POINTS`, `--stride` and `--video-width` for the dataset;
  mismatching recordings are refused.
- Hand arrays have axis `(left, right)`; Aria landmark indices 0–4 are fingertips, 5 is wrist.
- `pyproject.toml` bans `opencv-python-headless` (pulled by lerobot) via `override-dependencies`;
  don't add xformers/flash-attn from FoundationStereo's environment (they downgrade torch).

## Status notes

Dated in-scene status, known calibration/depth problems and the calibration to-do list live in `STATUS.md`
(entries describe the state on the date written, mostly nov29–30: its data list and USB paths are outdated).
As of 2026-12-11: `raw_data/scene/` holds only the `rubiks_insc_dec11*` demos, recorded before the cameras moved
(`cams_dec10_1`, unprocessed; packed, bundled with `cams_dec10_1` as `scene_dec11.tar` for the cluster);
`output/scene/rubiks_insc_dec8_1` (`align.py` reference) and `rubiks_insc_dec9_4` are from the old setup and their
calibrations are gone, so `--robot-frame` and reprocessing fail for them until a new reference demo replaces them.
Hand-eye check: robot base origin 15.4 mm (`cams_dec10_1`) / 13.7 mm (`cams_dec11`) above the table (14 mm aluminium
slab, measured 14–15 mm).
