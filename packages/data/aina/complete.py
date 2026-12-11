"""Complete a partly seen cube: fit a cube of known size to its tracked points and give points on all 6 faces.

Only 2-3 faces of the cube are seen, so the tracked points (post_process.py / scene_process.py) cover those faces
only. CubeTracker turns them into a fixed set of points spread evenly over the whole cube (cube_template), posed by:
  1. first fit (the first init_s seconds): the cube stands upright and still, so its pose is 4 numbers (centre x, y,
     z and yaw about the vertical; the world z axis is up in both the Aria VIO and the table frame). The per-point
     median over those frames is fitted to the surface of the box (robust least squares on the box SDF, several
     starts), keeping only fits where the points lie on faces turned towards the viewer. Points further than
     member_m from the fitted surface are dropped as not on the cube (mask bleed onto the table or box).
  2. every tracked cube point gets fixed coordinates in the cube frame (CoTracker keeps the identity of each point).
  3. per frame, a RANSAC rigid fit (Kabsch) of those cube coordinates to where the points are now gives a candidate
     pose. State machine:
       FROZEN  the pose is held, whatever the points do, until a candidate supported by enough agreeing points is
               more than move_m away for move_s, or move_hand_s while the hand is at the cube (the hand covers the cube
               while grasping it: hidden points and tracks drifting onto the fingers do not move a frozen cube)
       MOVING  the pose follows the candidates
       CARRIED moving, too few agreeing points this frame, but the hand holds the cube: the cube moves with the hand
       HELD    moving, too few agreeing points and no hand holding it: the last pose is kept
     MOVING/CARRIED/HELD go back to FROZEN after still_s without moving more than still_m (or without being seen),
     but not while the hand still holds the cube. Candidates with a corner more than below_table_m under the table
     (the first fit's bottom face) are rejected: few, noisy points can otherwise put the cube inside the table.
  4. the hand (optional: update(..., hand=T_world_hand, tips=fingertips); the human right wrist here, the robot hand
     at deploy time): it is "near" when a fingertip is within near_m of the cube centre.
       - while frozen, near, and the points confirm the cube is still at rest (min_inlier_frac of the observed points
         where the frozen pose puts them), the grasp offset T_hand_cube = inv(T_world_hand) T_world_cube is kept up to
         date (not after: the hand lifting the cube must not be absorbed into the offset); it stays usable for
         grasp_s after the hand was last near (a carry takes the hand away from the resting spot)
       - a frozen cube only unfreezes from the points while the hand is near, was near within grasp_s, or is not
         tracked: points creeping while the hand is elsewhere do not move it. A point fit more than relocate_m away
         unfreezes it anyway (carried while hidden, seen again where it was put down)
       - a frozen cube also unfreezes when the points say it left (fewer than min_inlier_frac of the observed points
         still where the frozen pose puts them) and the hand-carried pose T_world_hand T_hand_cube is more than move_m
         away, for move_s: the carry is followed even when the tracks smear over the hand
       - moving: a good point fit refreshes the grasp offset; without one the cube is CARRIED. The grasp ends when
         the tracked hand is no longer near the cube (released).

Causal (each frame uses only the past), so the same class can run live on a robot and give what the dataset has.
"""
import warnings

import numpy as np
from scipy.optimize import least_squares

from aina.config import COMPLETE
from aina.geometry import inv

NONE, FROZEN, MOVING, HELD, CARRIED = 0, 1, 2, 3, 4
STATE_NAMES = {NONE: "none", FROZEN: "frozen", MOVING: "moving", HELD: "held", CARRIED: "carried"}
_YAW_STARTS = np.radians([0, 15, 30, 45, 60, 75])   # a cube repeats every 90 deg


def farthest_point_sample(P, n):
    """n rows of P (M,3) spread evenly (greedy farthest point, starting at row 0, deterministic)."""
    idx = np.zeros(n, int)
    d = np.linalg.norm(P - P[0], axis=1)
    for i in range(1, n):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(P - P[idx[i]], axis=1))
    return P[idx]


def cube_template(n, edge, dense=24):
    """(n,3) points evenly over the 6 faces of a cube of this edge length, centred at the origin, faces axis-aligned.
    The order is fixed (it is the dataset's slot order)."""
    h = edge / 2
    g = (np.arange(dense) + 0.5) / dense * edge - h
    a, b = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    faces = []
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        for s in (-h, h):
            F = np.empty((len(a), 3))
            F[:, axis], F[:, u], F[:, v] = s, a, b
            faces.append(F)
    return farthest_point_sample(np.concatenate(faces), n)


def box_sdf(P, h):
    """Signed distance of points P (n,3) in the cube frame to a cube of half edge h (negative inside)."""
    q = np.abs(P) - h
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def box_normals(P, h):
    """Outward normal of the face closest to each point P (n,3), cube frame."""
    q = np.abs(P) - h
    ax = np.argmax(q, 1)
    N = np.zeros_like(P)
    N[np.arange(len(P)), ax] = np.sign(P[np.arange(len(P)), ax])
    return N


def upright_pose(x, y, z, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = x, y, z
    return T


def to_cube(T, P):
    """World points P (n,3) into the frame of pose T_world_cube."""
    return (P - T[:3, 3]) @ T[:3, :3]


def fit_upright(P, edge, viewer=None, f_scale=0.004):
    """Pose T_world_cube (4,4) of an upright cube from points P (n,3) on its visible faces, and the robust rms (m).
    viewer: (3,) or (n,3) camera position(s) the points were seen from (None: no visibility check); used to start
    the centre behind the points and to reject fits with the points on faces turned away from the camera."""
    h = edge / 2
    z0 = np.percentile(P[:, 2], 95) - h           # the top face is the highest one seen
    c = np.median(P[:, :2], 0)
    away = np.zeros(2)
    if viewer is not None:
        V = np.broadcast_to(np.asarray(viewer, float), P.shape)
        d = c - np.median(V[:, :2], 0)
        away = d / max(np.linalg.norm(d), 1e-9)
    best = None
    for shift in ((0.0, 0.5, 1.0) if viewer is not None else (0.0,)):
        for yaw0 in _YAW_STARTS:
            x0 = np.r_[c + shift * h * away, z0, yaw0]
            r = least_squares(lambda p: box_sdf(to_cube(upright_pose(*p), P), h), x0, loss="soft_l1",
                              f_scale=f_scale)
            T = upright_pose(*r.x)
            if viewer is not None:   # the points must lie on faces that face the camera
                Pc = to_cube(T, P)
                facing = np.einsum("ij,ij->i", box_normals(Pc, h), to_cube(T, V) - Pc) > 0
                if facing.mean() < 0.7:
                    continue
            if best is None or r.cost < best[1]:
                best = (T, r.cost)
    if best is None:
        return None, np.inf
    T = best[0]
    return T, float(np.sqrt(np.mean(box_sdf(to_cube(T, P), h) ** 2)))


def kabsch(A, B):
    """T (4,4) with B ~ R A + t (least squares, proper rotation)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    T = np.eye(4)
    T[:3, :3] = Vt.T @ D @ U.T
    T[:3, 3] = cb - T[:3, :3] @ ca
    return T


def ransac_rigid(A, B, thr, rng, iters=64):
    """Robust T with B ~ T A from correspondences A, B (n,3). Returns (T, inlier mask)."""
    n = len(A)
    S = np.array([rng.choice(n, 3, replace=False) for _ in range(iters)])   # (iters,3) minimal samples
    a, b = A[S], B[S]                                                       # (iters,3,3)
    ok = np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) >= 1e-5   # not (near) collinear
    ca, cb = a.mean(1, keepdims=True), b.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.swapaxes(a - ca, 1, 2) @ (b - cb))          # all hypotheses at once (as kabsch)
    V, Ut = np.swapaxes(Vt, 1, 2), np.swapaxes(U, 1, 2)
    D = np.zeros((iters, 3, 3))
    D[:, 0, 0] = D[:, 1, 1] = 1
    D[:, 2, 2] = np.sign(np.linalg.det(V @ Ut))
    R = V @ D @ Ut
    t = cb[:, 0] - np.einsum("kij,kj->ki", R, ca[:, 0])
    inl = np.linalg.norm(np.einsum("nj,kij->kni", A, R) + t[:, None] - B, axis=2) < thr   # (iters,n)
    cnt = np.where(ok, inl.sum(1), 0)
    best = inl[int(np.argmax(cnt))] if cnt.max() > 0 else np.zeros(n, bool)   # first best, as the loop it replaced
    if best.sum() < 3:
        return None, best
    for _ in range(2):       # refit on the inliers
        T = kabsch(A[best], B[best])
        best = np.linalg.norm(A @ T[:3, :3].T + T[:3, 3] - B, axis=1) < thr
        if best.sum() < 3:
            return None, best
    return T, best


class CubeTracker:
    """Online pose of one cube from its tracked points, frame by frame.

        trk = CubeTracker(edge=0.057, n_template=200, fps=30)
        for P in frames:               # P (n,3): this cube's tracked points, same order every frame, NaN = unseen
            out = trk.update(P, viewer, hand, tips)   # viewer: camera position(s) (3,) or (n,3), for the first fit;
                                          # hand: T_world_hand (4,4) of the grasping hand, tips (k,3) its fingertips
                                          # (both optional, NaN = not tracked)
            out["T"], out["points"]       # T_world_cube (4,4) and the completed (n_template,3) points; NaN before
                                          # the first fit; out["state"] in NONE / FROZEN / MOVING / HELD / CARRIED
    """

    def __init__(self, edge, n_template, fps, params=None, seed=0):
        self.edge, self.p = edge, dict(COMPLETE, **(params or {}))
        self.template = cube_template(n_template, edge)
        self.corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * edge / 2
        frames = lambda s: max(1, int(round(s * fps)))
        self.n_init, self.n_move, self.n_move_hand, self.n_still, self.n_grasp = (
            frames(self.p[k]) for k in ("init_s", "move_s", "move_hand_s", "still_s", "grasp_s"))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        """Forget everything (e.g. the world frame changed): the next frames make a new first fit."""
        self.T, self.state, self.hist, self.vhist = None, NONE, [], []
        self.cube_xyz = self.member = None
        self.move_count = self.still_count = self.init_count = 0
        self.fit_rms = np.nan
        self.anchor = self.grasp = None
        self.grasp_age = np.inf                        # frames since a fingertip was last near the frozen cube

    def disp(self, T1, T2):
        """Mean distance the 8 corners move between two poses (m)."""
        return float(np.mean(np.linalg.norm(self.corners @ (T1[:3, :3] - T2[:3, :3]).T + T1[:3, 3] - T2[:3, 3], axis=1)))

    def _first_fit(self, P, viewer):
        self.hist.append(P)
        self.vhist.append(np.broadcast_to(np.asarray(viewer, float), P.shape) if viewer is not None else None)
        self.hist, self.vhist = self.hist[-self.n_init:], self.vhist[-self.n_init:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns: points not seen yet
            Pm = np.nanmedian(np.stack(self.hist), 0)
        ok = np.isfinite(Pm).all(1)
        if ok.sum() < self.p["min_init_points"]:
            return
        V = None
        if all(v is not None for v in self.vhist):
            V = np.mean(np.stack(self.vhist), 0)[ok]
        T, rms = fit_upright(Pm[ok], self.edge, V)
        if T is None:
            return
        self.T, self.state = T, FROZEN
        self.floor_z = T[2, 3] - self.edge / 2          # upright on the table: its bottom face is the table
        member = np.zeros(len(P), bool)
        sdf = box_sdf(to_cube(T, Pm[ok]), self.edge / 2)
        member[ok] = np.abs(sdf) < self.p["member_m"]
        self.fit_rms = float(np.sqrt(np.mean(sdf[np.abs(sdf) < self.p["member_m"]] ** 2))) if member.any() else np.nan
        self.member = member
        self.cube_xyz = np.where(member[:, None], to_cube(T, np.where(ok[:, None], Pm, 0.0)), np.nan)
        self.init_count = len(self.hist)

    def _low(self, T):
        """Height of the lowest corner of pose T."""
        return (self.corners @ T[:3, :3].T + T[:3, 3])[:, 2].min()

    def update(self, P, viewer=None, hand=None, tips=None):
        P = np.asarray(P, float)
        hand = None if hand is None or not np.isfinite(hand).all() else np.asarray(hand, float)
        if tips is not None:
            tips = np.asarray(tips, float).reshape(-1, 3)
            tips = tips[np.isfinite(tips).all(1)]
            tips = tips if len(tips) else None
        n_ok = n_inl = 0
        err = hand_d = np.nan
        if self.init_count < self.n_init:
            self._first_fit(P, viewer)             # the pose is refined each frame until n_init frames are in
        else:
            ok = self.member & np.isfinite(P).all(1)
            n_ok = int(ok.sum())
            T_c = None
            if n_ok >= self.p["min_points"]:
                T_c, inl = ransac_rigid(self.cube_xyz[ok], P[ok], self.p["inlier_m"], self.rng)
                n_inl = int(inl.sum())
                enough = (n_inl >= max(self.p["min_points"], self.p["min_inlier_frac"] * n_ok)
                          or n_inl >= max(self.p["min_inliers_many"], self.p["min_inlier_frac_many"] * n_ok))
                if T_c is not None and enough and self._low(T_c) >= self.floor_z - self.p["below_table_m"]:
                    R = self.cube_xyz[ok][inl] @ T_c[:3, :3].T + T_c[:3, 3] - P[ok][inl]
                    err = float(np.sqrt(np.mean(np.sum(R ** 2, 1))))
                else:
                    T_c = None
            T_h = None                                 # pose if the cube moved with the hand since it was grasped
            if self.grasp is not None and hand is not None:
                T_h = hand @ self.grasp
                if self._low(T_h) < self.floor_z - self.p["below_table_m"]:
                    T_h = None

            def near(T):                               # None = hand not tracked
                return None if tips is None else bool(np.linalg.norm(tips - T[:3, 3], axis=1).min() < self.p["near_m"])

            if self.state == FROZEN:
                nr = near(self.T)
                self.grasp_age = 0 if nr else self.grasp_age + 1
                if self.grasp_age > self.n_grasp:
                    self.grasp, T_h = None, None
                engaged = nr is not False or self.grasp is not None
                d_c = self.disp(T_c, self.T) if T_c is not None else 0.0
                pt_move = d_c > self.p["move_m"] and (engaged or d_c > self.p["relocate_m"])
                stay = None                            # share of the observed points still at the frozen pose
                if n_ok >= self.p["min_points"]:
                    res = np.linalg.norm(self.cube_xyz[ok] @ self.T[:3, :3].T + self.T[:3, 3] - P[ok], axis=1)
                    stay = float(np.mean(res < self.p["inlier_m"]))
                gone = (T_h is not None and stay is not None and stay < self.p["min_inlier_frac"]
                        and self.disp(T_h, self.T) > self.p["move_m"])   # points left, the hand moved off with it
                self.move_count = self.move_count + 1 if pt_move or gone else 0
                at_rest = stay is not None and stay >= self.p["min_inlier_frac"]
                if self.move_count == 0 and hand is not None and nr and at_rest:   # hand on the resting cube
                    self.grasp = inv(hand) @ self.T
                hand_on = nr is True or (self.grasp is not None and self.grasp_age <= self.n_grasp)
                if self.move_count >= (self.n_move_hand if hand_on else self.n_move):
                    T_new, st = (T_c, MOVING) if pt_move else (T_h, CARRIED)
                    self.T, self.state, self.anchor, self.still_count = T_new, st, T_new, 0
            else:
                if T_c is not None:
                    self.T, self.state = T_c, MOVING
                elif T_h is not None:
                    self.T, self.state = T_h, CARRIED
                else:
                    self.state = HELD
                nr = near(self.T)
                if nr is False:
                    self.grasp = None                  # released
                elif T_c is not None and hand is not None and self.grasp is not None:
                    self.grasp = inv(hand) @ T_c  # follow the grip as the points see it
                if self.state != HELD and self.disp(self.T, self.anchor) >= self.p["still_m"]:
                    self.anchor, self.still_count = self.T, 0
                elif not (self.grasp is not None and nr):   # still (or unseen), and not in the hand
                    self.still_count += 1
                if self.still_count >= self.n_still:
                    self.state, self.move_count, self.grasp_age = FROZEN, 0, np.inf
            if tips is not None:
                hand_d = float(np.linalg.norm(tips - self.T[:3, 3], axis=1).min())
        T = self.T if self.T is not None else np.full((4, 4), np.nan)
        return dict(T=T, state=self.state, points=self.template @ T[:3, :3].T + T[:3, 3],
                    n_obs=n_ok, n_inliers=n_inl, err=err, hand_m=hand_d)
