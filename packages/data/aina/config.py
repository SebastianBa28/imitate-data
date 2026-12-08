"""Settings shared by both pipelines. The first episode of a dataset fixes PROMPTS and N_POINTS for it."""
PROMPTS = ["rubiks cube", "cardboard box"]  # objects to track (Grounding DINO text prompts), in obj_id order
N_POINTS = [200, 300]                # points sampled per object, same order as PROMPTS
LIFT_RADIUS = 7              # px window (2r+1)^2 around a tracked point to read its depth

# Objects completed by complete.py (aina/complete.py): prompt -> outer size (x, y, z) in m with z up, wall = wall and
# floor thickness of an open box without a lid (None: a solid box), carry = the hand may pick it up and carry it. The
# dataset can then use the completed points (log.py --complete): n_points[k] points spread evenly over the whole
# surface, posed by a fit.
SHAPES = {
    "rubiks cube": dict(size=(0.057, 0.057, 0.057), wall=None, carry=True),
    "cardboard box": dict(size=(0.296, 0.195, 0.075), wall=0.004, carry=False),   # the tray, measured
}
COMPLETE = dict(            # CubeTracker settings (times in seconds, converted with the clip's fps)
    init_s=0.2,             # the cube is assumed upright and still this long from the first frame: pose fitted then
    min_init_points=10,     # observed points needed for the first fit
    member_m=0.012,         # points further than this from the fitted cube surface are not cube points (mask bleed)
    min_points=10,          # cube points (observed, with 3D) needed to estimate a motion
    min_inlier_frac=0.5,    # ... and the share of them that must agree on one rigid motion
    min_inliers_many=30,    # ... or at least this many agreeing points and min_inlier_frac_many of them (many tracks
    min_inlier_frac_many=0.3,  # smeared over the hand, but a large consistent set still shows where the cube is)
    inlier_m=0.012,         # RANSAC inlier distance
    move_m=0.015,           # frozen cube unfreezes when a rigid fit is this far away (mean over the 8 corners) ...
    move_s=0.2,             # ... for this long (at least 2 frames: one noisy fit must not unfreeze it)
    move_hand_s=0.1,        # ... or this long while the hand is at the cube (the hand gate already rules out creep)
    still_m=0.01,           # moving cube freezes again after it stays within this of one pose (or is unseen) ...
    still_s=0.5,            # ... for this long
    near_m=0.12,            # the hand is at the cube when a fingertip is this close to its centre (gates unfreezing, grasp)
    grasp_s=1.0,            # a frozen cube counts as in the hand this long after a fingertip was last near it
    below_table_m=0.02,     # poses with a corner lower than this under the first fit's table height are rejected
    max_fix_m_s=0.3,        # a point fit moves the pose away from the expected one (still, or with the hand) at most
    max_fix_deg_s=90,       # ... this fast: noisy fits from a few points no longer make it jump or spin (Ziad
)                           # 1-6: 110 -> 8 jumps > 3 cm / 15 deg per frame, none > 8 cm, end error ~5 mm everywhere
