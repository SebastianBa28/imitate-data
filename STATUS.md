# Status notes

Dated working notes on the in-scene pipeline (moved out of CLAUDE.md). Check dates: entries describe the state when written.

## In-scene status (as of 2026-11-30)

- **Branches:** the recorders (`record_cams.py`, `record_handeye.py`) stay on `in-scene` (deploy, pixi env, shared
  with a collaborator); all processing is on `aina` (uv env), to be merged into `main`. The only contract between
  them is the recording folder format. `in-scene` already numbers OAKs by serial (`oak` = …AC0F00, `oak_1` = …9A2E00).
  IR dot projector on by default since `1397697` (`OAK_IR_MA = 800`, pushed 2026-11-30); worktree `../imitate_aria_in-scene`.
- **Data (`raw_data/scene/`, gitignored, calibration files included; until 2026-12-07 the calib files were tracked in the old `imitate_aria` repo):** `calib_screen_nov29` (calibration,
  ChArUco 10x5 DICT_6X6 shown on a laptop screen, 25 mm squares by ruler, screen 3 mm above the table; its
  `calib.json` holds `T_world_cam` for both OAKs and a provisional `T_base_world`), `handeye_nov29_1` (tag seen by
  `oak_1` only) and `_2` (`oak` only), 18 poses each, unpacked (`scene_pack.py` needs `frames.csv`, hand-eye sessions
  have none), and one demo `rubiks_insc_nov29_2` (cube into a cardboard box), cropped in place to its first 8 s (241 frames per
  camera; the tail showed the operator walking to the PC, noted in its `session.json`) and processed into
  `output/scene/` with `calib_nov30_1` (cameras unmoved since nov29: tilts within 0.35°). Its `session.json` has
  `"calib": "calib_nov30_1"`: `find_calib` uses a demo's `"calib"` field first, then the same-day rule. `calib_nov30_1` = printed
  board 7x5, 30 mm squares / 22 mm markers, 5 mm thick, projector on, with depth correction.
  Originals of everything on the USB (`/media/sebas/USB/scene_nov29/`, demo folders still named `cup_insc_*`).
  The nov27 scene demos were deleted (cameras moved since).
- **Tested on real data:** two-camera calibration, hand-eye solve, two-camera fusion in `scene_process.py`
  (objects tracked 92–97 % visible, right hand triangulated in 57 % of frames, 7.5 px median reprojection).
- **Next session (printed ChArUco board):** measure a square and the flange AprilTag (nominal 80 mm, never measured);
  check `ir_dot_projector_ma: 800` in `session.json`; calibration clip with more tilt through both views; hand-eye poses incl. some seen by
  both cameras; `scene_calib.py` → `scene_calib_view.py` → `scene_handeye.py --tag-mm <measured>` → reprocess demos.
- **Licence:** WiLoR downloads the MANO hand model (non-commercial licence).
- **Pending:** `log.py --push` of `datasets/imitate-aria` (public repo is fine) awaits the user's go-ahead.

## Known problems (observed 2026-11-29, nov29 data)

1. **Sensor depth vs calibration (largest):** OAK depth reads too far, 8.3 % (`oak`) / 4.3 % (`oak_1`) on the
   table, so with raw depth the table lands at −43 / −25 mm instead of z = 0, and lifted points sit too low and
   too far from each camera (demo cube at ~0.6 cm height, centre should be ~3 cm). At least partly stereo bias with
   the IR projector off (`ir_dot_projector_ma: 0`): the cameras disagree, a wrong board size would scale both alike.
   The projector (on in `calib_nov30_1`) did not remove it: still 1.076 / 1.031 on the table. Now corrected: see to-do 2.
2. **Camera ↔ camera mismatch ~1–2 cm:** bias-corrected depth clouds still offset ~1 cm (median NN 14 mm, ICP
   ~9 mm / 3.5°); hand-eye solved per camera gives robot bases 22 mm / 0.5° apart; demo cube centroid differs 3 cm
   between cameras (partly different faces seen). Cause: weak stage-1 board (screen with glare in `oak`, small
   squares, little tilt). Self-consistency checks looked perfect (0.19 px RMS, 0.06 mm triangulation) but cannot
   see this.
3. **Absolute scale uncertain:** square size from a ruler on the screen; the triangulation check is blind to it.
   Depth ratios would imply 26–27 mm squares (confounded by problem 1); the hand-eye scale check gives 25.5 mm
   (+1.9 %, confounded by problem 2). Needs a measured printed board and a measured tag.
4. **Hand-eye limited by problem 2:** both sessions jointly 9.2 px RMS / 4.9 mm median, each alone 2.9–3.9 px;
   no pose links the cameras (each session saw the tag in one camera); tag size unmeasured (80 mm fits best of
   78/80/82). `T_base_world` in `calib_screen_nov29/calib.json` is provisional (~1–2 cm).
5. **Pipeline bugs / data handling:** fixed: `scene_calib.py` paired frames after a per-camera stride, so cameras
   one frame apart never matched (now pairs first, then detects); board layout was hardcoded (now `--squares`,
   `--dictionary`, `--board-z-mm`). Open: `scene_pack.py` cannot pack hand-eye sessions (no `frames.csv`, ~900 MB
   raw); two recording folders vanished from the repo copy for an unknown reason (restored from the USB) — keep the
   USB originals.

## To do: calibration / solver

Done: table frame (`scene_calib.py`), OAK ids by serial (`in-scene`), hand-eye capture tool (`record_handeye.py`),
solver (`scene_handeye.py`, synthetic test: 0.12 mm / 0.01°, scale 1.06 recovered as 1.060).

1. **Serial check (`scene_process.py`):** refuse a camera whose `meta.json` `device.serial` differs from the calib
   clip's (today only K and size are compared, too weak for two same-model OAKs). Store the serial per camera in
   `calib.json` (`scene_calib.py`); `scene_handeye.py` already compares it when present.
2. **Depth correction per camera** (problem 1). Reference = the ChArUco calibration (PnP/triangulation, metric
   through the measured square size); sensor depth is corrected to it, never the calibration to the depth. In order:
   (a) remove the cause: projector on + printed, caliper-measured board, re-calibrate; (b) measure the residual bias
   in `scene_calib_view.py`: sensor depth vs PnP depth of the board corners over the moving part of the clip (many
   distances, not just the table); (c) only if it stays > ~1 %: per-camera correction in `calib.json`, applied to
   depth in `scene_process.py`, modelled in disparity, `1/z_true = a/z_meas + b` (stereo error is a disparity
   offset, so a pure scale fitted at table distance would be wrong nearer/farther). **Done (2026-11-30):**
   `scene_calib.py` fits it on every board corner (refined poses) → `cameras.<cam>.depth_correction` +
   `depth_fit.png`; `SceneCamera.depth_corr` / `correct_depth` (scene_io) apply it in `depth_to_points`;
   `scene_process.py` sets it (`--no-depth-correction`), stores it in the npz; `scene_calib_view.py` uses it.
   `calib_nov30_1`: oak 5.6–6.9 %, oak_1 2.3–3.2 % far over 0.66–0.90 m, board error 48→4 / 21→3 mm. Open: on
   bare table wood oak still reads ~2 % far after correction (board corners, also flat on the table, are exact):
   surface-dependent stereo bias, cause unknown. `calib_screen_nov29` has no correction (re-running scene_calib.py
   would drop its hand-eye block).
3. **Robot-frame dataset option (`dataset_io.py`):** done 2026-11-30 (`--robot-frame`, for scene and aligned Aria
   episodes). `calib_nov30_1` has `T_base_world` (nov29 hand-eye sessions, cameras unmoved; tag 80 mm fits best,
   scale check 1.0025; joint 5.2 px / 4.8 mm median; per-session robot bases 6–7 mm / 0.5° apart, was 22 mm).
4. **Pack hand-eye sessions** (or teach `scene_pack.py` the `poses.json` layout).
5. **Later:** retarget human hand keypoints (fingertips, wrist) to the robot hand (AINA-style) at policy/deploy time.
6. **Real-data validation with the printed board:** calib RMS < ~1 px, `calib_check.jpg`, `scene_calib_view.py`
   (table at z = 0 for both cameras, clouds overlapping), hand-eye per-session agreement within a few mm, scale
   check ≈ 1, cross-camera centroid gap in `_stats.json`; end-of-session calib clip to detect drift.
