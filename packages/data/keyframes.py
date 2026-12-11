#!/usr/bin/env python3
"""
Keyframes for a scripted pick-and-place, taken from a LeRobot dataset of human demos (log.py output, e.g.
RWR-Imitate/Rubiks-Pick-and-Place): where the right wrist is relative to the cube when grasping it, and relative to the
box when releasing it. The robot then only needs those two offsets plus fixed hand poses: no learned policy.

    uv run python packages/data/keyframes.py RWR-Imitate/Rubiks-Pick-and-Place      # Hub repo id (downloaded) ...
    uv run python packages/data/keyframes.py datasets/imitate-aria [--out output/keyframes] [--lower-m 0.05]  # ... or local

Per episode (dataset frame, robot base frame for a --robot-frame dataset; z must point up):
  - cube pose: aina/complete.py CubeTracker over the cube's point slots (right wrist + fingertips as the hand), i.e. an
    upright cube fit (centre + yaw), the same estimator the robot runs live.
  - grasp frame: the cube is lifted once it is --lift-detect-m higher than at the start; the grasp frame is the lowest
    right wrist within --window-s before that, with a fingertip within near_m (aina/config.py COMPLETE) of the cube.
    The cube pose for it is the last resting (FROZEN) one before the lift: the closing hand makes the point fit jitter,
    and the robot plans from the resting pose too.
  - release frame: the cube's final rest pose; it came to rest after the last frame it was more than still_m away from
    it; the release frame is the lowest wrist within --window-s before (half of it after) that. The cube must end
    inside the box footprint and at least --far-m from its start.
  - box frame: box points (median over the first --box-s seconds, before the cube is inside) -> T_base_box = centre of
    the xy bounding box (5-95 percentile) at the rim height (95th percentile of z), axes = base axes (no yaw: a box seen
    from one side gives no reliable heading; the box is assumed to stand roughly as in the demos).
  - wrist pose: aina/hands.py wrist_poses from the wrist and index / pinky knuckles (z: wrist -> knuckles, x: index ->
    pinky knuckle). "Heading" below = direction the hand points (wrist z) projected on the table, or wrist x turned by
    90 deg when the hand points straight down.
  - offsets: T_cube_wrist = inv(T_base_cube) T_base_wrist at the grasp frame, T_box_wrist likewise at release. A cube
    looks the same every 90 deg of yaw, so each episode's cube frame is turned by a multiple of 90 deg to put the
    wrist heading within +-45 deg of the cube's x axis; all episodes then agree on what "cube x" means.
Combined over episodes: median position, chordal mean rotation; episodes further than --max-dev-m / --max-dev-deg from
that are outliers (listed, then left out of the mean). Two different numbers come out of it:
  - spread: how far single episodes are from the mean. On RWR-Imitate/Rubiks-Pick-and-Place it is ~15 mm, and it is
    mostly measurement noise, not the demonstrator grasping differently: while the cube is held (carry phase, rigid in
    the hand) the fingertip-to-cube offset varies just as much between episodes (hand_cube_bias below).
  - ci95: bootstrap 95% interval of the mean offset itself (resampling episodes). This is what the robot gets; with
    ~40 episodes it is a few mm.
  - hand_cube_bias: what averaging cannot remove. Pinch point (mean of thumb, index, middle tip) minus cube centre
    while carried (cube clearly lifted, point fit with >= 20 inliers), base frame. A hand closed around the cube has its
    pinch point near the cube centre; a large mean here is a systematic offset between the hand landmarks and the
    object points of the dataset (hand tracking vs. stereo depth) and lands 1:1 in the grasp keyframe. Correct it on
    the robot with --grasp-shift-m (plan()) after a first try, not by guessing it here.

Writes to --out:
  keyframes.json   "grasp": T_cube_wrist (4x4, mean), base_heading_deg (median wrist heading in the base frame, picks
                   among the 4 cube yaws at run time), spread (position mm / rotation deg: median and max over inliers),
                   ci95 (mm / deg), n (episodes used), pinch_in_cube (pinch point at the grasp frame, cube frame);
                   "release": T_box_wrist, cube_in_box (where the cube was put, box frame), same stats;
                   "hand_cube_bias": median / std (mm, base frame) and n; "box": median size; "plan_check": plan() run
                   on every usable episode's resting cube and box vs. where the demonstrator's wrist was (tests the
                   4-yaw choice too); "params" (robot motion, see plan()); "episodes": per episode frames, times,
                   offsets, outlier flag or the reason it was skipped
  trajectories.json  per usable episode and frame (base frame, mm): right wrist pose, fingertips, cube pose, plus the
                   box frame and keyframe indices, for visualizations (e.g. an interactive 3D viewer)
  keyframes.png    top / side views of the wrist at grasp (cube frame) and release (box frame) for all episodes, and
                   wrist height around both keyframes

plan() turns keyframes.json plus a live cube pose and box pose into the robot's wrist targets; it is plain numpy so the
deployment code can import it (or copy it) unchanged.

------------------------------------------------------------------------------------------------------------------------
Deployment sketch (not in this repo; Franka arm + OrcaHand, cameras calibrated to the robot base with scene_handeye.py):

    kf = json.load(open("keyframes.json"))
    T_wrist_ee = ...            # once, by hand: human wrist frame (wrist_poses) -> Franka flange with the OrcaHand.
                                # Put the OrcaHand in its open pre-grasp pose and match its palm / knuckles to the
                                # human landmarks; without it the hand is placed where the human's wrist was, not
                                # in the same grasp.
    # perception, every frame, same as scene_process.py: DINO + SAM 2 on the cube and box, CoTracker, sensor depth ->
    # points in the table frame, T_base_world -> base frame
    trk = CubeTracker(CUBES["rubiks cube"], 200, fps)     # aina/complete.py, feed the cube points (and the robot hand)
    T_base_cube = trk.update(cube_pts, viewer=cam_positions, hand=T_base_hand, tips=robot_fingertips)["T"]
    T_base_box = box_frame(box_pts)                       # below, from the box points of the first frames
    wp = plan(kf, T_base_cube, T_base_box, T_wrist_ee)    # below: EE targets in the base frame
    # motion (franky / libfranka Cartesian motion or MoveIt), straight lines between waypoints:
    hand.set_joints(OPEN)                                 # hardcoded OrcaHand joint vectors
    arm.move_to(wp["pregrasp"]); arm.move_linear(wp["grasp"])    # down by lower_m
    hand.set_joints(GRASP); sleep(...)                    # hardcoded grasp, maybe close until fingertip current rises
    arm.move_linear(wp["lift"])                           # straight up by lift_m
    arm.move_to(wp["carry"]); arm.move_to(wp["preplace"]) # at a safe height over to the box
    arm.move_linear(wp["place"]); hand.set_joints(OPEN)   # down by lower_m, release
    arm.move_linear(wp["retreat"])
    # check before moving: IK reachable, pregrasp above the table, cube state FROZEN (not mid-move), and after the lift
    # that the cube moved with the hand (cube points / CubeTracker CARRIED or MOVING) before going to the box.
------------------------------------------------------------------------------------------------------------------------
"""
import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

from aina.complete import FROZEN, MOVING, CubeTracker
from aina.config import COMPLETE, CUBES, PROMPTS
from aina.geometry import inv
from aina.hands import wrist_poses

N_TIPS = 5
DEFAULTS = dict(lower_m=0.05, lift_m=0.12, retreat_m=0.10, carry_z_m=0.25,   # robot motion (plan())
                grasp_shift_m=[0.0, 0.0, 0.0], place_shift_m=[0.0, 0.0, 0.0])  # base-frame corrections, tuned on robot
CARRY_MIN_INLIERS = 20   # carry frames used for hand_cube_bias: point fit with at least this many agreeing points


# ---------------------------------------------------------------- geometry shared with deployment

def rotz(a):
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def wrap(a):
    """Angle into [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def heading(R):
    """Direction (rad, about base z) a wrist frame R (3,3) points on the table: its z axis (wrist -> knuckles) projected,
    or its x axis (index -> pinky knuckle, right hand) turned by +90 deg when the hand points nearly straight down."""
    z = R[:2, 2]
    if np.linalg.norm(z) > 0.3:
        return float(np.arctan2(z[1], z[0]))
    x = R[:2, 0]
    return float(wrap(np.arctan2(x[1], x[0]) + np.pi / 2))


def mean_rotation(Rs):
    """Chordal L2 mean of rotations (n,3,3)."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def rot_angle(R1, R2):
    """Angle (deg) between two rotations."""
    c = (np.trace(R1.T @ R2) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def box_frame(P):
    """T_base_box (4,4) and size (3,) from box points P (n,3) (NaN rows ignored): xy = centre of the 5-95 percentile
    bounding box, z = rim (95th percentile), axes = base axes."""
    P = P[np.isfinite(P).all(1)]
    lo, hi = np.percentile(P, 5, 0), np.percentile(P, 95, 0)
    T = np.eye(4)
    T[:3, 3] = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]]
    return T, hi - lo


def raise_z(T, dz):
    out = T.copy()
    out[2, 3] += dz
    return out


def plan(kf, T_base_cube, T_base_box, T_wrist_ee=np.eye(4), lower_m=None, lift_m=None, retreat_m=None, carry_z_m=None,
         grasp_shift_m=None, place_shift_m=None):
    """Robot targets (4,4 base-frame poses of the EE: wrist target @ T_wrist_ee) for one pick-and-place.

    kf: keyframes.json (dict); T_base_cube: upright cube pose (CubeTracker "T"); T_base_box: box_frame() of the box
    points. The cube's 4 equivalent yaws are tried and the one whose grasp heading is closest to the demos' is used.
    Returns {"pregrasp", "grasp", "lift", "carry", "preplace", "place", "retreat"} in execution order; grasp / place are
    the demonstrated keyframes, pregrasp / preplace lower_m straight above them, carry = preplace at carry_z_m (or
    higher) for the move over the box. grasp_shift_m / place_shift_m (3,) move the grasp / place keyframe in the base
    frame (all waypoints derived from them follow): the on-robot correction for hand_cube_bias and T_wrist_ee errors."""
    p = dict(kf.get("params", DEFAULTS))
    lower_m = p["lower_m"] if lower_m is None else lower_m
    lift_m = p["lift_m"] if lift_m is None else lift_m
    retreat_m = p["retreat_m"] if retreat_m is None else retreat_m
    carry_z_m = p["carry_z_m"] if carry_z_m is None else carry_z_m
    g_shift = np.asarray(p.get("grasp_shift_m", [0, 0, 0]) if grasp_shift_m is None else grasp_shift_m, float)
    p_shift = np.asarray(p.get("place_shift_m", [0, 0, 0]) if place_shift_m is None else place_shift_m, float)
    T_cw = np.asarray(kf["grasp"]["T_cube_wrist"])
    want = np.radians(kf["grasp"]["base_heading_deg"])
    cands = [T_base_cube @ rotz(k * np.pi / 2) @ T_cw for k in range(4)]
    grasp = min(cands, key=lambda T: abs(wrap(heading(T[:3, :3]) - want))).copy()
    grasp[:3, 3] += g_shift
    place = T_base_box @ np.asarray(kf["release"]["T_box_wrist"])
    place[:3, 3] += p_shift
    lift = raise_z(grasp, lift_m)
    preplace = raise_z(place, lower_m)
    carry = preplace.copy()
    carry[2, 3] = max(carry_z_m, lift[2, 3], preplace[2, 3])
    wp = dict(pregrasp=raise_z(grasp, lower_m), grasp=grasp, lift=lift, carry=carry, preplace=preplace, place=place,
              retreat=raise_z(place, retreat_m))
    return {k: v @ T_wrist_ee for k, v in wp.items()}


# ---------------------------------------------------------------- dataset

def load_dataset(src, cache_dir="datasets"):
    """Local LeRobot dataset folder or Hub repo id -> (root, info, objects, settings, sources, frames dict of arrays)."""
    import pyarrow.parquet as pq

    root = src
    if not os.path.isdir(src):
        from huggingface_hub import snapshot_download
        root = snapshot_download(src, repo_type="dataset", allow_patterns=["meta/*", "data/*"],
                                 local_dir=os.path.join(cache_dir, src.split("/")[-1]))
    meta = lambda name, default=None: (json.load(open(os.path.join(root, "meta", name)))
                                       if os.path.exists(os.path.join(root, "meta", name)) else default)
    info, objects = meta("info.json"), meta("objects.json")
    if objects is None:
        sys.exit(f"{root}: no meta/objects.json (not a log.py dataset)")
    files = sorted(glob.glob(os.path.join(root, "data", "*", "*.parquet")))
    if not files:
        sys.exit(f"{root}: no data/*/*.parquet")
    tables = [pq.read_table(f, columns=["observation.state", "observation.state_valid", "observation.object_points",
                                        "observation.object_points_valid", "episode_index", "frame_index", "index"])
              for f in files]

    n_pts = len(objects["point_object_id"])
    flat = {}
    for t in tables:   # nested lists (object_points is list<list<float>>): flatten until plain numbers
        for name in ("observation.state", "observation.state_valid", "observation.object_points",
                     "observation.object_points_valid"):
            c = t.column(name).combine_chunks()
            while hasattr(c, "flatten") and str(c.type).startswith(("list", "fixed_size_list", "large_list")):
                c = c.flatten()
            flat.setdefault(name, []).append(c.to_numpy(zero_copy_only=False))
    T = sum(t.num_rows for t in tables)
    d = dict(state=np.concatenate(flat["observation.state"]).reshape(T, 24).astype(np.float64),
             state_valid=np.concatenate(flat["observation.state_valid"]).reshape(T) > 0,
             points=np.concatenate(flat["observation.object_points"]).reshape(T, n_pts, 3).astype(np.float64),
             points_valid=np.concatenate(flat["observation.object_points_valid"]).reshape(T, n_pts) > 0,
             episode=np.concatenate([t.column("episode_index").to_numpy() for t in tables]),
             frame=np.concatenate([t.column("frame_index").to_numpy() for t in tables]))
    order = np.lexsort((d["frame"], d["episode"]))
    d = {k: v[order] for k, v in d.items()}
    return root, info, objects, meta("settings.json", {}), meta("sources.json", []), d


def episode_arrays(d, ep, cube_slots, box_slots):
    """One episode: tips (T,5,3), T_base_wrist (T,4,4), cube points (T,n,3), box points (T,m,3); NaN = missing."""
    s = d["episode"] == ep
    st = np.where(d["state_valid"][s, None], d["state"][s], np.nan).reshape(-1, 8, 3)
    lm = np.full((len(st), 21, 3), np.nan)
    lm[:, [0, 1, 2, 3, 4, 5, 8, 17]] = st                      # dataset_io.HAND_JOINTS order -> Aria landmarks
    P = np.where(d["points_valid"][s, :, None], d["points"][s], np.nan)
    return st[:, :N_TIPS], wrist_poses(lm), P[:, cube_slots], P[:, box_slots]


# ---------------------------------------------------------------- keyframes of one episode

class Skip(Exception):
    pass


def lowest_wrist(W, ok, lo, hi):
    """Frame in [lo, hi] (clipped) with the lowest valid wrist, among frames where ok; None if none."""
    lo, hi = max(lo, 0), min(hi, len(W) - 1)
    idx = [t for t in range(lo, hi + 1) if ok[t] and np.isfinite(W[t]).all()]
    return min(idx, key=lambda t: W[t][2, 3]) if idx else None


def episode_keyframes(tips, W, cube, box, edge, fps, args):
    """Grasp and release keyframes of one episode (see the module docstring). Raises Skip with the reason."""
    n = len(W)
    trk = CubeTracker(edge, cube.shape[1], fps)
    w0 = W[np.isfinite(W[:, 0, 0])][:1, :3, 3]
    viewer = None if args.viewer_up_m is None or not len(w0) else w0[0] + [0, 0, args.viewer_up_m]
    Tc, state, n_inl = np.full((n, 4, 4), np.nan), np.zeros(n, int), np.zeros(n, int)
    for t in range(n):
        r = trk.update(cube[t], viewer, W[t], tips[t])
        Tc[t], state[t], n_inl[t] = r["T"], r["state"], r["n_inliers"]
    C = Tc[:, :3, 3]
    fitted = np.nonzero(np.isfinite(C).all(1))[0]
    if not len(fitted):
        raise Skip("no cube fit")
    z0 = C[fitted[min(len(fitted) - 1, trk.n_init)], 2]
    up = np.nonzero(C[:, 2] - z0 > args.lift_detect_m)[0]
    if not len(up):
        raise Skip(f"cube never lifted more than {args.lift_detect_m * 100:.0f} cm")
    t_lift = up[0]
    rest = np.nonzero(state[:t_lift] == FROZEN)[0]
    if not len(rest):
        raise Skip("cube never at rest before the lift")
    # the cube's pose at rest before the lift (the hand closing on it makes the point fit jitter; the robot also
    # plans from the resting pose)
    t_move = rest[-1] + 1
    Tc0 = Tc[rest[-1]]
    c0 = Tc0[:3, 3]

    near = np.array([np.isfinite(tips[t]).all() and np.linalg.norm(tips[t] - c0, axis=1).min() < COMPLETE["near_m"]
                     for t in range(n)])
    win = int(round(args.window_s * fps))
    tg = lowest_wrist(W, near, t_lift - win, t_lift)
    if tg is None:
        raise Skip("no tracked right hand at the cube before it was lifted")

    c_end = C[-1]
    if np.linalg.norm(c_end - c0) < args.far_m:
        raise Skip("cube ended near its start (put back / not placed)")
    moving = np.nonzero(np.linalg.norm(C - c_end, axis=1) > COMPLETE["still_m"])[0]
    t_rest = moving[-1] + 1 if len(moving) else t_lift
    tr = lowest_wrist(W, np.ones(n, bool), t_rest - win, t_rest + win // 2)
    if tr is None:
        raise Skip("no tracked right hand when the cube was put down")

    nb = max(1, int(round(args.box_s * fps)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # box slots never seen
        Pb = np.nanmedian(box[:max(1, min(nb, t_move))], 0)
    if np.isfinite(Pb).all(1).sum() < 20:
        raise Skip("too few box points")
    Tb, size = box_frame(Pb)
    cube_in_box = inv(Tb) @ Tc[-1]
    inside = np.all(np.abs(cube_in_box[:2, 3]) < size[:2] / 2 + args.box_margin_m)

    # cube frame: the multiple of 90 deg yaw that puts the wrist heading within +-45 deg of cube x
    rel = wrap(heading(W[tg][:3, :3]) - np.arctan2(Tc0[1, 0], Tc0[0, 0]))
    Tc_g = Tc0 @ rotz(np.round(rel / (np.pi / 2)) * np.pi / 2)
    pinch = tips[:, :3].mean(1)                                   # thumb, index, middle tip
    carry = ((state == MOVING) & (C[:, 2] - z0 > args.lift_detect_m + 0.01) & (n_inl >= CARRY_MIN_INLIERS)
             & np.isfinite(pinch).all(1))
    carry[:t_lift] = False
    carry[t_rest:] = False
    bias = np.median(pinch[carry] - C[carry], 0) if carry.sum() >= 3 else None
    rec = dict(t_grasp=int(tg), t_move=int(t_move), t_lift=int(t_lift), t_release=int(tr), t_rest=int(t_rest),
               n_frames=n, cube_shift_at_grasp_mm=float(np.linalg.norm(C[tg] - c0) * 1000),
               cube_start=c0.tolist(), cube_end=c_end.tolist(), cube_in_box=bool(inside),
               T_cube_wrist=(inv(Tc_g) @ W[tg]).tolist(), T_base_wrist_grasp=W[tg].tolist(),
               base_heading_deg=float(np.degrees(heading(W[tg][:3, :3]))),
               T_base_cube=Tc0.tolist(), T_box_wrist=(inv(Tb) @ W[tr]).tolist(), T_base_wrist_release=W[tr].tolist(),
               T_base_box=Tb.tolist(), box_size=size.tolist(), cube_end_in_box=cube_in_box[:3, 3].tolist(),
               fit_rms_mm=float(trk.fit_rms * 1000),
               pinch_in_cube=(inv(Tc_g)[:3, :3] @ pinch[tg] + inv(Tc_g)[:3, 3]).tolist(),
               carry_bias=None if bias is None else bias.tolist(), carry_frames=int(carry.sum()),
               # per frame, for the plot / trajectories.json only (dropped from keyframes.json)
               _wrist_z=W[:, 2, 3], _W=W, _tips=tips, _Tc=Tc, _state=state)
    if not inside:
        rec["skip"] = "cube did not end inside the box footprint"
    return rec


def _run_episode(job):
    """Pool worker: (episode, source, arrays..., args) -> record."""
    ep, src, tips, W, cube, box, edge, fps, args = job
    try:
        r = episode_keyframes(tips, W, cube, box, edge, fps, args)
    except Skip as e:
        r = dict(skip=str(e))
    r.update(episode=int(ep), source=src)
    return r


def trajectories(used, fps):
    """Per-episode data for visualizations (mm, base frame, rounded)."""
    mm = lambda a: np.round(np.where(np.isfinite(a), a * 1000, np.nan), 1)
    out = []
    for r in used:
        W, Tc = r["_W"], r["_Tc"]
        out.append(dict(episode=r["episode"], source=r["source"], fps=fps,
                        t_grasp=r["t_grasp"], t_release=r["t_release"], t_lift=r["t_lift"], t_rest=r["t_rest"],
                        grasp_outlier=r["grasp_outlier"], release_outlier=r["release_outlier"],
                        wrist=mm(W[:, :3, 3]), wrist_R=np.round(W[:, :3, :3], 3), tips=mm(r["_tips"]),
                        cube=mm(Tc[:, :3, 3]), cube_yaw=np.round(np.arctan2(Tc[:, 1, 0], Tc[:, 0, 0]), 4),
                        cube_state=r["_state"], box=mm(np.asarray(r["T_base_box"])[:3, 3]),
                        box_size=mm(np.asarray(r["box_size"])), T_base_cube=np.asarray(r["T_base_cube"]),
                        T_cube_wrist=np.asarray(r["T_cube_wrist"]), T_box_wrist=np.asarray(r["T_box_wrist"]),
                        pinch_in_cube=np.asarray(r["pinch_in_cube"]), cube_end_in_box=np.asarray(r["cube_end_in_box"]),
                        carry_bias=None if r["carry_bias"] is None else np.asarray(r["carry_bias"]),
                        grasp_dev_mm=r["grasp_dev_mm"], release_dev_mm=r["release_dev_mm"]))
    return out


def _json_default(o):
    if isinstance(o, np.ndarray):
        return np.where(np.isfinite(o), o, None).tolist() if o.dtype.kind == "f" else o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# ---------------------------------------------------------------- combine

def combine(recs, key, max_dev_m, max_dev_deg, n_boot=500):
    """Mean offset T (4,4) over episodes, outlier flags and spread. key: "T_cube_wrist" or "T_box_wrist"."""
    Ts = np.array([r[key] for r in recs])
    p, R = Ts[:, :3, 3], Ts[:, :3, :3]
    ok = np.ones(len(Ts), bool)
    for _ in range(3):   # median / mean, drop outliers, again
        pm, Rm = np.median(p[ok], 0), mean_rotation(R[ok])
        dp = np.linalg.norm(p - pm, axis=1)
        dr = np.array([rot_angle(Rm, r) for r in R])
        ok = (dp < max_dev_m) & (dr < max_dev_deg)
        if ok.sum() < 3:
            ok = dp <= np.sort(dp)[min(2, len(dp) - 1)]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = mean_rotation(R[ok]), np.median(p[ok], 0)
    dp = np.linalg.norm(p - T[:3, 3], axis=1)
    dr = np.array([rot_angle(T[:3, :3], r) for r in R])
    spread = dict(pos_mm_median=float(np.median(dp[ok]) * 1000), pos_mm_max=float(dp[ok].max() * 1000),
                  pos_mm_std_xyz=(p[ok].std(0) * 1000).tolist(),
                  rot_deg_median=float(np.median(dr[ok])), rot_deg_max=float(dr[ok].max()))
    # uncertainty of the mean itself: bootstrap over the inlier episodes
    rng = np.random.default_rng(0)
    pi, Ri = p[ok], R[ok]
    bp, br = [], []
    for _ in range(n_boot):
        s = rng.integers(0, len(pi), len(pi))
        bp.append(np.median(pi[s], 0) - T[:3, 3])
        br.append(rot_angle(T[:3, :3], mean_rotation(Ri[s])))
    bp = np.array(bp)
    ci95 = dict(pos_mm=float(np.percentile(np.linalg.norm(bp, axis=1), 95) * 1000),
                pos_mm_xyz=(np.percentile(np.abs(bp), 95, 0) * 1000).tolist(), rot_deg=float(np.percentile(br, 95)))
    return T, ok, dp, dr, spread, ci95


# ---------------------------------------------------------------- plot

def plot(path, used, kf, fps, edge):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axs = plt.subplots(2, 3, figsize=(19, 11))
    h = edge / 2
    for row, (key, name, ref) in enumerate((("T_cube_wrist", "grasp", "cube"), ("T_box_wrist", "release", "box"))):
        Tm = np.asarray(kf[name][key])
        for col, (a, b, lab) in enumerate(((0, 1, "top view (x, y)"), (0, 2, "side view (x, z)"))):
            ax = axs[row, col]
            for r in used:
                T = np.asarray(r[key])
                c = "tab:red" if r[f"{name}_outlier"] else "tab:blue"
                ax.plot(T[a, 3] * 100, T[b, 3] * 100, "o", color=c, ms=5, alpha=0.7)
                ax.arrow(T[a, 3] * 100, T[b, 3] * 100, T[a, 2] * 3, T[b, 2] * 3, color=c, alpha=0.4, width=0.05)
            ax.plot(Tm[a, 3] * 100, Tm[b, 3] * 100, "k*", ms=16, label="mean offset")
            ax.arrow(Tm[a, 3] * 100, Tm[b, 3] * 100, Tm[a, 2] * 4, Tm[b, 2] * 4, color="k", width=0.12)
            if ref == "cube":
                ax.add_patch(Rectangle((-h * 100, -h * 100), edge * 100, edge * 100, fill=False, lw=2))
                if b == 2:
                    ax.plot([-15, 15], [-h * 100] * 2, "k-", lw=1)    # table
            else:
                sx, sy, sz = kf["box"]["size_m"]
                if b == 1:
                    ax.add_patch(Rectangle((-sx * 50, -sy * 50), sx * 100, sy * 100, fill=False, lw=2))
                else:
                    ax.add_patch(Rectangle((-sx * 50, -sz * 100), sx * 100, sz * 100, fill=False, lw=2))
                q = np.array([r["cube_end_in_box"] for r in used])
                ax.plot(q[:, a] * 100, q[:, b] * 100, "s", color="tab:green", ms=4, alpha=0.6, label="cube put down")
            ax.set(aspect="equal", xlabel="cm", ylabel="cm",
                   title=f"{name}: right wrist in the {ref} frame, {lab}\nblue used, red outlier, arrow = pointing "
                         "direction (wrist z)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        ax = axs[row, 2]
        tkey = "t_grasp" if name == "grasp" else "t_release"
        for r in used:
            t = (np.arange(r["n_frames"]) - r[tkey]) / fps
            ref_z = r["cube_start"][2] if name == "grasp" else r["T_base_box"][2][3]
            ax.plot(t, (r["_wrist_z"] - ref_z) * 100, color="tab:red" if r[f"{name}_outlier"] else "0.5", lw=0.8,
                    alpha=0.6)
        ax.axvline(0, color="k", lw=1)
        ax.axhline(kf["params"]["lower_m"] * 100 + Tm[2, 3] * 100, color="tab:orange", ls="--",
                   label=f"pre-{name} keyframe (lower_m above)")
        ax.axhline(Tm[2, 3] * 100, color="k", ls=":", label=f"{name} keyframe (mean)")
        ax.set(xlim=(-3, 3), xlabel=f"s from the {name} frame",
               ylabel=f"wrist height above the {'cube centre' if name == 'grasp' else 'box rim'} (cm)",
               title=f"wrist height around the {name} frame, all episodes")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    g, r = kf["grasp"]["spread"], kf["release"]["spread"]
    fig.suptitle(f"grasp: {kf['grasp']['n']} episodes, spread {g['pos_mm_median']:.0f} mm / {g['rot_deg_median']:.0f}"
                 f" deg (median);  release: {kf['release']['n']} episodes, spread {r['pos_mm_median']:.0f} mm / "
                 f"{r['rot_deg_median']:.0f} deg", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="local LeRobot dataset folder (log.py) or Hub repo id")
    ap.add_argument("--out", default=os.path.join("output", "keyframes"))
    ap.add_argument("--cache-dir", default="datasets", help="where a Hub dataset is downloaded to")
    ap.add_argument("--cube", default=PROMPTS[0], help="cube object name (meta/objects.json, aina/config.py CUBES)")
    ap.add_argument("--box", default=PROMPTS[1], help="box object name")
    ap.add_argument("--lift-detect-m", type=float, default=0.03, help="the cube counts as lifted once it is this much "
                                                                   "higher than at the start")
    ap.add_argument("--far-m", type=float, default=0.05, help="the cube must end at least this far from its start")
    ap.add_argument("--window-s", type=float, default=1.0, help="search window for the lowest wrist before the cube "
                                                                "was lifted / around when it came to rest")
    ap.add_argument("--box-s", type=float, default=1.0, help="box pose from the median of its first seconds")
    ap.add_argument("--box-margin-m", type=float, default=0.03, help="the cube must end within the box footprint + this")
    ap.add_argument("--viewer-up-m", type=float, default=0.4,
                    help="camera position for the cube's first fit (visibility check), guessed as this far above the "
                         "first right wrist (the head of the demonstrator); pass a negative value to disable")
    ap.add_argument("--max-dev-m", type=float, default=0.04, help="episodes further than this from the median are outliers")
    ap.add_argument("--max-dev-deg", type=float, default=40.0, help="... or rotated more than this from the mean")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v, nargs=3 if isinstance(v, list) else None,
                        help=f"stored for plan() (default {v})")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="episodes processed in parallel")
    args = ap.parse_args()
    if args.viewer_up_m is not None and args.viewer_up_m < 0:
        args.viewer_up_m = None

    root, info, objects, settings, sources, d = load_dataset(args.dataset, args.cache_dir)
    names, n_points = objects["object_names"], objects["n_points"]
    for nm in (args.cube, args.box):
        if nm not in names:
            sys.exit(f"'{nm}' is not one of the dataset's objects {names}")
    if args.cube not in CUBES:
        sys.exit(f"'{args.cube}' has no edge length in aina/config.py CUBES")
    if settings.get("complete"):
        print("  note: dataset built with --complete: the cube slots are already completed points")
    frame = settings.get("frame", "native")
    if frame != "robot":
        print(f"  note: dataset frame is '{frame}', not 'robot': keyframes are in that frame (z must point up)")
    off = np.r_[0, np.cumsum(n_points)]
    slots = lambda nm: np.arange(off[names.index(nm)], off[names.index(nm) + 1])
    fps, edge = float(info["fps"]), CUBES[args.cube]
    print(f"{root}: {len(np.unique(d['episode']))} episodes, {fps:g} fps, frame '{frame}'")

    jobs = [(int(ep), sources[ep] if ep < len(sources) else str(ep),
             *episode_arrays(d, ep, slots(args.cube), slots(args.box)), edge, fps, args)
            for ep in np.unique(d["episode"])]
    if args.jobs > 1:
        from multiprocessing import Pool
        with Pool(args.jobs) as pool:
            recs = pool.map(_run_episode, jobs)
    else:
        recs = [_run_episode(j) for j in jobs]
    for r in recs:
        ep, src = r["episode"], r["source"]
        if "t_grasp" in r:
            print(f"  ep {ep:3d} {src:32s} grasp {r['t_grasp'] / fps:5.1f} s  release {r['t_release'] / fps:5.1f} s  "
                  f"cube fit {r['fit_rms_mm']:.1f} mm" + (f"  SKIP: {r['skip']}" if "skip" in r else ""))
        else:
            print(f"  ep {ep:3d} {src:32s} SKIP: {r['skip']}")

    used = [r for r in recs if "skip" not in r]
    if len(used) < 3:
        sys.exit(f"only {len(used)} usable episodes")
    kf = dict(dataset=args.dataset, frame=frame, fps=fps, cube=args.cube, box=args.box, cube_edge_m=edge,
              params={k: getattr(args, k) for k in DEFAULTS})
    for name, key in (("grasp", "T_cube_wrist"), ("release", "T_box_wrist")):
        T, ok, dp, dr, spread, ci95 = combine(used, key, args.max_dev_m, args.max_dev_deg)
        for r, o, a, b in zip(used, ok, dp, dr):
            r[f"{name}_outlier"], r[f"{name}_dev_mm"], r[f"{name}_dev_deg"] = bool(not o), float(a * 1000), float(b)
        kf[name] = {key: T.tolist(), "n": int(ok.sum()), "spread": spread, "ci95": ci95}
    gok = [r for r in used if not r["grasp_outlier"]]
    hs = np.array([r["base_heading_deg"] for r in gok])
    kf["grasp"]["base_heading_deg"] = float(np.degrees(np.arctan2(np.sin(np.radians(hs)).mean(),
                                                                  np.cos(np.radians(hs)).mean())))
    kf["grasp"]["pinch_in_cube"] = np.median([r["pinch_in_cube"] for r in gok], 0).tolist()
    B = np.array([r["carry_bias"] for r in used if r["carry_bias"] is not None])
    kf["hand_cube_bias"] = dict(median_mm=(np.median(B, 0) * 1000).tolist() if len(B) else None,
                                std_mm=(B.std(0) * 1000).tolist() if len(B) else None, n=int(len(B)))
    rok = [r for r in used if not r["release_outlier"]]
    kf["release"]["cube_in_box"] = np.median([r["cube_end_in_box"] for r in rok], 0).tolist()
    kf["box"] = dict(size_m=np.median([r["box_size"] for r in used], 0).tolist())
    kf["episodes"] = [{k: v for k, v in r.items() if not k.startswith("_")} for r in recs]

    # check plan() as the robot would use it: from each episode's resting cube pose (raw yaw, any of the 4) and box,
    # how far are its grasp / place targets from where the demonstrator's wrist actually was
    err = []
    for r in used:
        wp = plan(kf, np.asarray(r["T_base_cube"]), np.asarray(r["T_base_box"]))
        err.append([np.linalg.norm(wp[k][:3, 3] - np.asarray(r[f"T_base_wrist_{n}"])[:3, 3]) * 1000
                    for k, n in (("grasp", "grasp"), ("place", "release"))]
                   + [rot_angle(wp["grasp"][:3, :3], np.asarray(r["T_base_wrist_grasp"])[:3, :3])])
    err = np.array(err)
    kf["plan_check"] = dict(grasp_mm_median=float(np.median(err[:, 0])), place_mm_median=float(np.median(err[:, 1])),
                            grasp_deg_median=float(np.median(err[:, 2])), grasp_deg_max=float(err[:, 2].max()))

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, "keyframes.json")
    with open(out, "w") as f:
        json.dump(kf, f, indent=1)
    plot(os.path.join(args.out, "keyframes.png"), used, kf, fps, edge)
    with open(os.path.join(args.out, "trajectories.json"), "w") as f:
        json.dump(dict(cube_edge_m=edge, keyframes={k: kf[k] for k in ("grasp", "release", "params", "box",
                                                                       "hand_cube_bias", "plan_check")},
                       episodes=trajectories(used, fps)), f, default=_json_default, separators=(",", ":"))

    print(f"\n{len(used)} of {len(recs)} episodes usable")
    for name, key in (("grasp", "T_cube_wrist"), ("release", "T_box_wrist")):
        T, s, c = np.asarray(kf[name][key]), kf[name]["spread"], kf[name]["ci95"]
        bad = [f"{r['episode']}" for r in used if r[f"{name}_outlier"]]
        print(f"  {name}: wrist at {np.round(T[:3, 3] * 100, 1)} cm in the {'cube' if name == 'grasp' else 'box'} "
              f"frame from {kf[name]['n']} episodes; mean known to {c['pos_mm']:.1f} mm / {c['rot_deg']:.1f} deg (95%);"
              f" single episodes {s['pos_mm_median']:.0f} mm / {s['rot_deg_median']:.0f} deg from it (median)"
              + (f"; outliers: episodes {', '.join(bad)}" if bad else ""))
    b = kf["hand_cube_bias"]
    if b["n"]:
        print(f"  hand vs. cube while carried (pinch point - cube centre, base frame, {b['n']} episodes): "
              f"median {np.round(b['median_mm']).astype(int)} mm, between-episode std {np.round(b['std_mm']).astype(int)}"
              " mm: a systematic part lands in the grasp keyframe as is (correct on the robot: --grasp-shift-m)")
    print(f"  grasp heading in the base frame {kf['grasp']['base_heading_deg']:.0f} deg; cube put down at "
          f"{np.round(np.asarray(kf['release']['cube_in_box']) * 100, 1)} cm in the box frame")
    c = kf["plan_check"]
    print(f"  plan() on each episode's cube and box: grasp target {c['grasp_mm_median']:.0f} mm / "
          f"{c['grasp_deg_median']:.0f} deg (max {c['grasp_deg_max']:.0f}) from the demonstrator's wrist, place target "
          f"{c['place_mm_median']:.0f} mm (medians, all usable episodes)")
    print(f"wrote {out}, keyframes.png and trajectories.json")


if __name__ == "__main__":
    main()
