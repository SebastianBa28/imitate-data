#!/usr/bin/env python3
"""
Complete the cube and the tray of processed recordings (aina/config.py SHAPES): points over the whole object instead
of only the parts seen (aina/complete.py).

Reads <stem>_aina.npz (post_process.py or scene_process.py; never changed) and writes next to it:
  <stem>_complete.npz
    object_names (K,)        completed objects (aina/config.py SHAPES present in the recording)
    shapes (JSON)            their SHAPES entries (size, wall, carry)
    points_world (T,M,3)     completed points, M = sum of the objects' n_points (same slot count as the dataset);
                             NaN before the first fit
    obj_id (M,)              index into object_names; template (M,3) the same points in the object's frame
    T_world_obj (T,K,4,4)    object pose (frame of the npz: VIO world or table); NaN before the first fit
    state (T,K)              0 none (no fit yet), 1 frozen, 2 moving, 3 held (moving, too few points this frame),
                             4 carried (too few points, moved with the right hand that holds it)
    hand_m (T,K)             right fingertips to the cube centre (m), NaN = hand not tracked
    n_obs, n_inliers (T,K)   cube points observed with 3D / agreeing with the rigid fit (0 while frozen at the start)
    err_m (T,K)              rms of the inliers to the fit, NaN without a fit this frame
    member (N,)              which of the npz's points were used (on the fitted surface); n_member (K,) per object
    fit_rms_m (K,)           rms distance of the first fit's cube points (member) to the cube surface
    params (JSON)            aina/config.py COMPLETE + fps
  <stem>_complete.png        check: cube centre over time (background = state), points used, and the observed vs
                             completed points at a few frames (top and side view)

    uv run python packages/data/complete.py output/wild/* output/scene/*     # output folders or *_aina.npz
    uv run python packages/data/log.py --overwrite --input output/scene --complete ...   # use them in a dataset

post_process.py and scene_process.py run this at the end. The right hand (T_world_wrist, fingertips of hand_landmarks_world) gates unfreezing and carries the cube while its
points are lost (aina/complete.py). An Aria recording's tracker restarts (new first fit) where
session_idx changes (new VIO world frame).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from aina.complete import STATE_NAMES, CubeTracker, Shape
from aina.config import COMPLETE, SHAPES

STATE_COLORS = {0: "white", 1: "#cfe3ff", 2: "#ffd9b3", 3: "#ffb3b3", 4: "#c8f0c8"}
RIGHT = 1   # hand axis: (left, right)


def viewers(d, sel):
    """Per frame camera position(s) the selected points were seen from: (T,3) Aria glasses, (T,n,3) per point for
    in-scene cameras, or None."""
    if "T_world_device" in d:
        return d["T_world_device"][:, :3, 3].astype(np.float64)
    if "T_world_cam" in d and "point_cam" in d:
        C = d["T_world_cam"][:, :3, 3].astype(np.float64)[d["point_cam"][sel]]   # (n,3), fixed cameras
        return np.broadcast_to(C, (len(d["rgb_ts"]),) + C.shape)
    return None


def complete_episode(d, params=None):
    """Run a CubeTracker per object of SHAPES in the npz d. Returns the dict saved as <stem>_complete.npz, or None if
    the recording has none."""
    names = [str(x) for x in d["object_names"]]
    n_points = [int(x) for x in d["n_points"]]
    fps = float(d["fps"])
    T = len(d["rgb_ts"])
    P_all = d["points_world"].astype(np.float64)
    session = d["session_idx"] if "session_idx" in d else np.zeros(T, int)
    cubes = [k for k, n in enumerate(names) if n in SHAPES]
    if not cubes:
        return None
    K = len(cubes)
    pts, obj_id, template = [], [], []
    poses = np.full((T, K, 4, 4), np.nan)
    state, n_obs, n_inl = (np.zeros((T, K), np.int32) for _ in range(3))
    err, hand_m = np.full((T, K), np.nan), np.full((T, K), np.nan)
    hand = d["T_world_wrist"][:, RIGHT].astype(np.float64) if "T_world_wrist" in d else None
    tips = d["hand_landmarks_world"][:, RIGHT, :5].astype(np.float64) if "hand_landmarks_world" in d else None
    member = np.zeros(P_all.shape[1], bool)
    fit_rms, n_member = np.full(K, np.nan), np.zeros(K, np.int32)
    for j, k in enumerate(cubes):
        sel = np.nonzero(d["obj_id"] == k)[0]
        V = viewers(d, sel)
        trk = CubeTracker(Shape(**SHAPES[names[k]]), n_points[k], fps, params)
        out_pts = np.full((T, n_points[k], 3), np.nan)
        last = None                                  # last valid session_idx (-1 = no VIO pose that frame)
        for t in range(T):
            if session[t] >= 0:
                if last is not None and session[t] != last:
                    trk.reset()
                last = session[t]
            r = trk.update(P_all[t, sel], None if V is None else V[t], None if hand is None else hand[t],
                           None if tips is None else tips[t])
            poses[t, j], state[t, j], n_obs[t, j], n_inl[t, j], err[t, j], hand_m[t, j] = (
                r["T"], r["state"], r["n_obs"], r["n_inliers"], r["err"], r["hand_m"])
            out_pts[t] = r["points"]
        if trk.member is not None:
            member[sel] = trk.member
            n_member[j] = trk.member.sum()
        fit_rms[j] = trk.fit_rms
        pts.append(out_pts)
        obj_id.append(np.full(n_points[k], j, np.int32))
        template.append(trk.template)
    return dict(object_names=np.array([names[k] for k in cubes]), shapes=np.array(json.dumps({names[k]: SHAPES[names[k]] for k in cubes})),
                points_world=np.concatenate(pts, 1).astype(np.float32), obj_id=np.concatenate(obj_id),
                template=np.concatenate(template).astype(np.float32), T_world_obj=poses, state=state,
                n_obs=n_obs, n_inliers=n_inl, err_m=err.astype(np.float32), hand_m=hand_m.astype(np.float32),
                member=member, n_member=n_member,
                fit_rms_m=fit_rms, params=np.array(json.dumps(dict(COMPLETE, **(params or {}), fps=fps))))


def summary(c, time_s):
    """One line per object: first fit, share of frames per state, number of moves."""
    lines = []
    for j, name in enumerate(c["object_names"]):
        s = c["state"][:, j]
        fitted = np.nonzero(s > 0)[0]
        first = f"first fit at {time_s[fitted[0]]:.2f} s (rms {c['fit_rms_m'][j] * 1000:.1f} mm)" if len(fitted) else "no fit"
        shares = ", ".join(f"{STATE_NAMES[v]} {np.mean(s == v):.0%}" for v in (1, 2, 4, 3))
        moves = int(np.sum((s[1:] > 1) & (s[:-1] == 1)))
        lines.append(f"  '{name}': {first}; {shares}; unfrozen {moves}x; "
                     f"{int(c['n_member'][j])} tracked points on its surface")
    return lines


def plot(path, d, c, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = d["time_s"].astype(np.float64)
    T = len(t)
    picks = sorted({int(i) for i in np.linspace(0, T - 1, 4)})
    K = len(c["object_names"])
    shapes = json.loads(str(c["shapes"]))
    fig = plt.figure(figsize=(20, 9 * K))
    for j, name in enumerate(str(x) for x in c["object_names"]):   # two rows per object
        side = 2.1 * max(shapes[name]["size"])   # side view drawn next to the top view
        s = c["state"][:, j]
        ax = fig.add_subplot(2 * K, 3, (6 * j + 1, 6 * j + 2))
        edges = np.r_[0, np.nonzero(np.diff(s))[0] + 1, T]
        for a, b in zip(edges[:-1], edges[1:]):
            ax.axvspan(t[a], t[min(b, T - 1)], color=STATE_COLORS[int(s[a])], lw=0)
        centre = c["T_world_obj"][:, j, :3, 3]
        for i, lab in enumerate("xyz"):
            ax.plot(t, centre[:, i] - np.nanmedian(centre[:5, i]), label=f"centre {lab} - start")
        ax.set(xlabel="time (s)", ylabel="m", title=f"{stem}: '{c['object_names'][j]}' completed pose (background: "
                                                      "white none, blue frozen, orange moving, green carried, red held)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax2 = fig.add_subplot(2 * K, 3, 6 * j + 3)
        ax2.plot(t, c["n_obs"][:, j], label="points observed")
        ax2.plot(t, c["n_inliers"][:, j], label="agreeing with the rigid fit")
        ax2.set(xlabel="time (s)", title="points per frame (0 = not evaluated: first fit)")
        ax2.legend(fontsize=8, loc="upper left")
        ax3 = ax2.twinx()
        ax3.plot(t, c["hand_m"][:, j] * 100, "k--", lw=1, label="right fingertips to its centre (cm)")
        ax3.axhline(json.loads(str(c["params"]))["near_m"] * 100, color="k", lw=0.5, ls=":")
        ax3.set(ylabel="cm", ylim=(0, 40))
        ax3.legend(fontsize=8, loc="upper right")
        ax2.grid(alpha=0.3)
        sel = d["obj_id"] == [str(x) for x in d["object_names"]].index(str(c["object_names"][j]))
        mem = c["member"][sel]
        for p, f in enumerate(picks[:3]):
            axp = fig.add_subplot(2 * K, 3, 6 * j + 4 + p)
            P = d["points_world"][f, sel].astype(np.float64)
            Q = c["points_world"][f, c["obj_id"] == j]
            ref = np.nanmedian(Q, 0) if np.isfinite(Q).any() else np.nanmedian(P, 0)
            for (a, b), off, lab in (((0, 1), 0.0, "top x-y"), ((0, 2), side, "side x-z, shifted")):
                axp.plot(Q[:, a] - ref[a] + off, Q[:, b] - ref[b], ".", color="0.6", ms=3)
                axp.plot(P[mem, a] - ref[a] + off, P[mem, b] - ref[b], ".", color="tab:green", ms=4)
                axp.plot(P[~mem, a] - ref[a] + off, P[~mem, b] - ref[b], "x", color="tab:red", ms=4)
            axp.set(aspect="equal", title=f"t = {t[f]:.1f} s ({STATE_NAMES[int(s[f])]}): left top view, right side view\n"
                                          "grey completed, green observed points on it, red dropped")
            axp.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def complete_folder(folder_or_npz, make_plot=True, params=None):
    """Complete one recording; writes <stem>_complete.npz (+ .png). Returns its path, or None without an object from
    SHAPES."""
    npz = folder_or_npz
    if os.path.isdir(npz):
        hits = sorted(glob.glob(os.path.join(npz, "*_aina.npz")))
        if len(hits) != 1:
            raise FileNotFoundError(f"{folder_or_npz}: expected one *_aina.npz, found {len(hits)}")
        npz = hits[0]
    stem = os.path.basename(npz)[: -len("_aina.npz")]
    d = np.load(npz)
    c = complete_episode(d, params)
    if c is None:
        print(f"  {stem}: no object from SHAPES {list(SHAPES)}, nothing to complete")
        return None
    out = os.path.join(os.path.dirname(npz), f"{stem}_complete.npz")
    np.savez_compressed(out, **c)
    print(f"  {stem}: wrote {out}")
    for line in summary(c, d["time_s"].astype(np.float64)):
        print(line)
    if make_plot:
        png = out[: -len(".npz")] + ".png"
        plot(png, d, c, stem)
        print(f"  wrote {png}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="output folders (post_process.py / scene_process.py) or *_aina.npz")
    ap.add_argument("--no-plot", dest="plot", action="store_false", help="skip <stem>_complete.png")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help=f"override a COMPLETE setting (aina/config.py), e.g. move_m=0.02; keys: {', '.join(COMPLETE)}")
    args = ap.parse_args()
    params = {}
    for kv in args.set:
        k, _, v = kv.partition("=")
        if k not in COMPLETE:
            ap.error(f"unknown setting {k!r}")
        params[k] = type(COMPLETE[k])(v)
    done = 0
    for path in args.inputs:
        try:
            done += complete_folder(path, args.plot, params) is not None
        except FileNotFoundError as e:
            print(f"  skip: {e}")
    if not done:
        sys.exit("nothing completed")


if __name__ == "__main__":
    main()
