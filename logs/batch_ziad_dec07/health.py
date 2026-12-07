"""Per-recording health stats from a post_process _aina.npz -> one JSON row."""
import json, sys, numpy as np

def runs(mask):
    r, c = [], 0
    for m in mask:
        if m: c += 1
        elif c: r.append(c); c = 0
    if c: r.append(c)
    return r

def stats(path):
    d = np.load(path, allow_pickle=True)
    T = len(d['rgb_ts']); fps = float(d['fps'])
    out = dict(rec=str(d['vrs_path']).split('/')[-1][:-4], frames=T, dur_s=round(T / fps, 2), start=int(d['start']),
               pose_pct=round(100 * float(np.isfinite(d['T_world_device'][:, 0, 0]).mean()), 1),
               sessions=int(len(np.unique(d['session_idx'][d['session_idx'] >= 0]))),
               no_pose_frames=[int(i) for i in np.where(~np.isfinite(d['T_world_device'][:, 0, 0]))[0]])
    lm = d['hand_landmarks_world']
    for h, name in enumerate(['left', 'right']):
        ok = np.isfinite(lm[:, h]).all(axis=(1, 2)); idx = np.where(ok)[0]
        mid = runs(~ok[idx[0]:idx[-1] + 1]) if len(idx) else []
        out[f'{name}_pct'] = round(100 * float(ok.mean()), 1)
        out[f'{name}_gaps'] = len(mid); out[f'{name}_longest_gap'] = max(mid, default=0)
        if name == 'right' and len(idx) > 1:
            v = np.linalg.norm(np.diff(lm[:, h, :5], axis=0), axis=-1) * fps
            vv = v[ok[1:] & ok[:-1]]
            out['right_tip_speed_max'] = round(float(np.nanmax(vv)), 2) if len(vv) else None
            out['right_jumps_gt2ms'] = int((vv.max(1) > 2).sum()) if len(vv) else None
    vis, pw, oid = d['vis'].astype(bool), d['points_world'], d['obj_id']
    for k, n in enumerate(d['object_names']):
        m = oid == k; has3d = np.isfinite(pw[:, m, 0]); key = str(n).split()[-1]
        out[f'{key}_vis_pct'] = round(100 * float(vis[:, m].mean()), 1)
        out[f'{key}_3d_pct'] = round(100 * float(has3d.mean()), 1)
        pose = np.isfinite(d['T_world_device'][:, 0, 0])[:, None]; vp = vis[:, m] & pose
        out[f'{key}_3d_given_vis_pct'] = round(100 * float((has3d & vp).sum() / max(vp.sum(), 1)), 1)
        out[f'{key}_bad_frames'] = int((has3d.mean(1) < 0.2).sum())
        # strays: points whose distance to the object's median changed >5 cm between the first and last frame
        # with 3D (the object is treated as rigid, so a point that left it shows up here)
        both = has3d[0] & has3d[-1]
        if both.sum() > 3:
            p0, p1 = pw[0, m][both], pw[-1, m][both]
            r0 = np.linalg.norm(p0 - np.median(p0, 0), axis=1); r1 = np.linalg.norm(p1 - np.median(p1, 0), axis=1)
            out[f'{key}_strays'] = int((np.abs(r1 - r0) > 0.05).sum())
        else:
            out[f'{key}_strays'] = None
        out[f'{key}_depth_m'] = round(float(np.nanmedian(d['depth'][:, m])), 2)
    return out

if __name__ == '__main__' and len(sys.argv) == 2:
    print(json.dumps(stats(sys.argv[1])))


# ---- dec07 additions: segmentation checks + a healthy/flagged verdict
import cv2

def seg_stats(d):
    out = {}
    H, W = d['frame_hw']
    for k, n in enumerate(d['object_names']):
        key = str(n).split()[-1]
        m = d['masks0'][k].astype(np.uint8)
        out[f'{key}_mask_pct'] = round(100 * float(m.mean()), 3)
        ncomp, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        areas = sorted(st[1:, cv2.CC_STAT_AREA], reverse=True)
        # second-largest piece as a share of the mask: a split mask (two objects, or a hand cut through it)
        out[f'{key}_mask_split_pct'] = round(100 * float(areas[1] / max(sum(areas), 1)), 1) if len(areas) > 1 else 0.0
        b = d['boxes0'][k]
        if np.isfinite(b).all():
            x0, y0, x1, y1 = b
            out[f'{key}_box_pct'] = round(100 * float((x1 - x0) * (y1 - y0) / (H * W)), 2)
            box = np.zeros_like(m); box[int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 1
            out[f'{key}_mask_fill_pct'] = round(100 * float(m.sum() / max(box.sum(), 1)), 1)  # mask share of its box
        else:
            out[f'{key}_box_pct'] = None; out[f'{key}_mask_fill_pct'] = None
    return out

# thresholds; nov27 + first Ziad runs: cube mask ~0.23 %, box ~3.3 % of the frame
def verdict(r):
    f = []
    if r['pose_pct'] < 95: f.append(f"VIO pose only {r['pose_pct']}%")
    if r['sessions'] != 1: f.append(f"{r['sessions']} VIO sessions")
    if r['right_pct'] < 90: f.append(f"right hand tracked {r['right_pct']}%")
    if r['right_longest_gap'] >= 5: f.append(f"right-hand gap {r['right_longest_gap']} frames")
    if (r.get('right_jumps_gt2ms') or 0) > 2: f.append(f"{r['right_jumps_gt2ms']} fingertip jumps >2 m/s")
    for key, lo, hi, n in [('cube', 0.05, 1.0, r['n_cube']), ('box', 1.0, 10.0, r['n_box'])]:
        mp = r.get(f'{key}_mask_pct')
        if mp is None or mp == 0: f.append(f"{key}: no mask"); continue
        if not lo <= mp <= hi: f.append(f"{key} mask {mp}% of frame (expected {lo}-{hi}%)")
        if r[f'{key}_mask_split_pct'] > 10: f.append(f"{key} mask split ({r[f'{key}_mask_split_pct']}% in 2nd piece)")
        if (r.get(f'{key}_mask_fill_pct') or 100) < 30: f.append(f"{key} mask fills only {r[f'{key}_mask_fill_pct']}% of its box")
        if r[f'{key}_3d_given_vis_pct'] < 90: f.append(f"{key} depth only {r[f'{key}_3d_given_vis_pct']}% of visible")
        if (r.get(f'{key}_strays') or 0) > 0.05 * n: f.append(f"{key} strays {r[f'{key}_strays']}/{n}")
    if r['cube_vis_pct'] < 50: f.append(f"cube visible {r['cube_vis_pct']}%")
    return f

def full(path):
    d = np.load(path, allow_pickle=True)
    r = stats(path); r.update(seg_stats(d))
    r['n_cube'], r['n_box'] = [int(x) for x in d['n_points']]
    r['flags'] = verdict(r); r['healthy'] = not r['flags']
    return r

if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] == '--full':
    print(json.dumps(full(sys.argv[1])))
