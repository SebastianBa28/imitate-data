"""stats.jsonl -> summary.md (batch medians, flagged recordings, per-recording table) + seg_montage.jpg."""
import glob, json, os, sys, cv2, numpy as np
D = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else "output/ziad_batch"
rows = [json.loads(l) for l in open(os.path.join(D, "stats.jsonl"))]
# reruns (stats_rerun.jsonl, e.g. --box-thr 0.15) replace the first attempt of the same recording
if os.path.exists(os.path.join(D, "stats_rerun.jsonl")):
    re_ = {r["rec"]: r for r in map(json.loads, open(os.path.join(D, "stats_rerun.jsonl")))}
    rows = [re_.get(r["rec"], r) for r in rows]
COLS = 10  # montage tiles per row (wide sheet)
failed = [l.strip() for l in open(os.path.join(D, "failed.txt"))] if os.path.exists(os.path.join(D, "failed.txt")) else []
added = [l.strip() for l in open(os.path.join(D, "appended.txt"))] if os.path.exists(os.path.join(D, "appended.txt")) else []
cols = ["rec", "frames", "pose_pct", "right_pct", "right_longest_gap", "right_jumps_gt2ms", "left_pct", "cube_mask_pct",
        "box_mask_pct", "cube_vis_pct", "cube_3d_given_vis_pct", "cube_strays", "box_vis_pct", "box_3d_given_vis_pct",
        "box_strays", "healthy"]
def agg(c):
    v = np.array([r[c] for r in rows if r.get(c) is not None], float)
    return f"median {np.median(v):g} (min {v.min():g}, max {v.max():g})" if len(v) else "-"
summ = [f"{len(rows)} processed, {len(failed)} failed, {sum(r['healthy'] for r in rows)} healthy, "
        f"{len(added)} appended to the dataset; {sum(r['frames'] for r in rows)} frames, {sum(r['dur_s'] for r in rows):.0f} s"]
summ += [f"{c}: {agg(c)}" for c in ["frames", "pose_pct", "right_pct", "right_longest_gap", "left_pct", "cube_mask_pct",
                                    "box_mask_pct", "cube_vis_pct", "cube_3d_given_vis_pct", "cube_strays",
                                    "box_vis_pct", "box_3d_given_vis_pct", "box_strays"]]
flags = [f"- **{r['rec']}**: " + "; ".join(r['flags']) for r in rows if r['flags']]
tab = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
tab += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
md = ("# Batch health: Ziad recordings (dec06)\n\n## Summary\n" + "\n".join("- " + s for s in summ) +
      "\n\n## Failed (post_process error, see runs/<rec>.log)\n" + ("\n".join("- " + f for f in failed) or "none") +
      "\n\n## Flagged (not appended; full output kept for review)\n" + ("\n".join(flags) or "none") +
      "\n\n## Per recording\n" + "\n".join(tab) +
      "\n\n_Thresholds (health.py verdict): VIO pose <95%, right hand <90% or gap >=5 frames or >2 fingertip jumps >2 m/s; "
      "masks: cube 0.05-1% / box 1-10% of the frame, split (2nd piece >10%), fill <30% of its DINO box; "
      "depth <90% of visible points; strays >5% of points; cube visible <50%._\n")
open(os.path.join(D, "summary.md"), "w").write(md)
# montage of every frame-0 segmentation, 6 per row, labelled
tiles = []
for r in rows:
    p = os.path.join(OUT, r['rec'], f"{r['rec']}_seg.jpg")
    im = cv2.imread(p)
    if im is None: continue
    im = cv2.resize(im, (384, 288))
    lab = r['rec'].split('_2026')[0] + ("" if r['healthy'] else " FLAG")
    cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(im, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255) if r['healthy'] else (0, 0, 255), 2)
    tiles.append(im)
if tiles:
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % COLS)
    cv2.imwrite(os.path.join(D, "seg_montage.jpg"), np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)]))
print("\n".join(summ)); print(); print("\n".join(flags))
