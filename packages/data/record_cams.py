#!/usr/bin/env python3
"""Record an in-scene human demonstration with the station's two OAK-D Pros at once: colour + depth aligned to
colour, per camera. Camera only, no robot: in AINA (arXiv 2511.16661) the in-scene demo is done by a person without
the robot and anchors the Aria demos in the table / robot frame.

Ported from the old repo (imitate_aria: packages/deploy/tools/record_cams.py, branch in-scene), with the camera mode
of the station since 2026-12-07 (deploy/hw/oak.py) that the calibration (old repo packages/calibrate, branch
foundationpose, e.g. raw_data/calib/cams_dec11) was made in, so the intrinsics match it:
  colour: the IMX378's 2x2-binned full-sensor mode 1352x1012 (4:3, ~63 x 50 deg; the 16:9 1080p mode used before
          cut it to ~38 deg vertically), resized on the host to 1344x1008, autofocus off and the lens held at the
          calibration's position for that camera (cam_world_calib.json "lens"; K = factory K x "focal_scale" when
          refocused; since 2026-12-10 both cameras at their factory position; the factory position without --calib);
  depth:  the 640x400 mono pair, aligned to colour on the camera at 1344x1008; IR dot projector 800 mA.
Recording in another mode gives other intrinsics: scene_process.py refuses the demo against that calibration.

    uv run python packages/data/record_cams.py --name rubiks_insc --calib raw_data/calib/cams_dec11   # ENTER stops
    uv run python packages/data/record_cams.py --name rubiks_insc --calib raw_data/calib/cams_dec11 --preview

The cameras must be free: stop oak_node (deploy) first.

Output: raw_data/scene/<name>_<mon><day>[_N]/ (the folder format aina/scene_io.py reads, scene_pack.py packs)
    session.json                 cameras, note, start time, "calib" (--calib, relative to the demo's parent folder)
    <cam>/color/000000.jpg ...   colour, JPEG quality --jpeg-quality    (<cam> = oak, oak_1)
    <cam>/depth/000000.png ...   uint16 millimetres aligned to colour (same pixel = same point), 0 = none
    <cam>/frames.csv             index, frame numbers, t_capture_s, t_host_s
    <cam>/meta.json              device, modes, colour intrinsics + distortion (14 rational coefficients), results
Camera names are pinned to units by MxId (--mxid, as in the station's station.yaml), so a name always means the
same camera as in the calibration. Within a camera, frame i of color/ and depth/ is row i of frames.csv. Across
cameras, pair frames by t_capture_s (host wall-clock seconds at capture): not hardware-synced, pairs can be up to
~half a frame (17 ms) apart. OAK colour is distorted: undistort with meta.intrinsics.coeffs before unprojecting.
"""
import argparse
import csv
import datetime
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WIDTH, HEIGHT = 1344, 1008  # deploy/hw/oak.py MAX_W x MAX_H: the calibration size (packages/calibrate/live.py SIZE)
OAK_IR_MA = 800             # IR dot projector: with it off, depth on the plain table read 4-8 % too far (nov29)
MXIDS = {"oak": "1844301041F9AC0F00", "oak_1": "19443010914B9A2E00"}   # station.yaml cameras.mxid
WARMUP_FRAMES = 90          # ~3 s: auto-exposure and the stereo depth settle (with 30, depth on the plain table was
                            # patchy for ~8 frames and the exposure still moving for ~25: rubiks_insc_dec8)
MAX_IN_FLIGHT = 60          # frames per camera held for the writer threads (~2 s)
PREVIEW_SIZE = (640, 480)


def out_dir(data_dir, name):
    today = datetime.date.today()
    base = f"{name}_{today.strftime('%b').lower()}{today.day}"
    target, i = data_dir / base, 0
    while target.exists():
        i += 1
        target = data_dir / f"{base}_{i}"
    return target


def open_oak(mxid, fps, ir_ma, lens=None, focal_scale=1.0):
    """Open one OAK in the calibration mode (deploy/hw/oak.py OakCamera at 1344x1008). lens: fixed focus position
    (None = the factory one); focal_scale: the focal length at `lens` / at the factory position (the calibration's
    per-camera "lens" / "focal_scale", from the old repo's tools/focus_probe.py): K = factory K with fx, fy scaled,
    and the camera gets that K for the depth alignment too. Returns (device, queue of synced groups "rgb"/"depth",
    meta dict, summary text)."""
    import depthai as dai
    # depthai 2.32 needs a DeviceInfo from a device search, not one built from the MxId
    info = next((d for d in dai.Device.getAllAvailableDevices() if d.getMxId() == mxid), None)
    if info is None:
        raise RuntimeError(f"OAK {mxid} not found (unplugged, or open in another program such as oak_node?)")
    device = dai.Device(info, maxUsbSpeed=dai.UsbSpeed.SUPER)
    usb = str(device.getUsbSpeed()).rsplit(".", 1)[-1]
    calib = device.readCalibration()
    a = dai.CameraBoardSocket.CAM_A
    lens_factory = calib.getLensPosition(a)
    lens = int(lens) if lens is not None else lens_factory
    if not 0 <= (lens or 0) <= 255:
        raise ValueError(f"OAK {mxid}: lens position {lens} outside 0..255")

    p = dai.Pipeline()
    focal_scale = float(focal_scale)
    if focal_scale != 1.0:   # refocused lens: the scaled colour intrinsics, also for the on-camera depth alignment
        K0, w0, h0 = calib.getDefaultIntrinsics(a)
        K0[0][0] *= focal_scale
        K0[1][1] *= focal_scale
        calib.setCameraIntrinsics(a, K0, w0, h0)
        calib.setLensPosition(a, lens)
        p.setCalibrationData(calib)
    rgb = p.create(dai.node.ColorCamera)
    rgb.setBoardSocket(a)
    rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1352X1012)
    rgb.setFps(fps)
    if lens:   # autofocus would change the intrinsics: hold the lens where it was calibrated
        rgb.initialControl.setManualFocus(lens)
    monos = []
    for sock in (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C):
        m = p.create(dai.node.MonoCamera)
        m.setBoardSocket(sock)
        m.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        m.setFps(fps)
        monos.append(m)
    st = p.create(dai.node.StereoDepth)
    st.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    st.initialConfig.setMedianFilter(dai.StereoDepthProperties.MedianFilter.KERNEL_7x7)
    st.setLeftRightCheck(True)       # fewer wrong depths at occlusion edges (fingers)
    st.setExtendedDisparity(False)   # True halves the min depth (~35 -> ~20 cm) but costs fps and the median filter
    st.setSubpixel(True)
    st.setDepthAlign(a)
    st.setOutputSize(WIDTH, HEIGHT)  # the colour's field of view at this size (width: multiple of 16)
    monos[0].out.link(st.left)
    monos[1].out.link(st.right)
    sync = p.create(dai.node.Sync)   # pairs colour and depth by capture time on the camera
    sync.setSyncThreshold(datetime.timedelta(milliseconds=17))
    rgb.isp.link(sync.inputs["rgb"])
    st.depth.link(sync.inputs["depth"])
    xout = p.create(dai.node.XLinkOut)
    xout.setStreamName("sync")
    sync.out.link(xout.input)
    device.startPipeline(p)
    if ir_ma:
        device.setIrLaserDotProjectorBrightness(float(ir_ma))
    queue = device.getOutputQueue("sync", maxSize=8, blocking=False)

    K = np.array(calib.getCameraIntrinsics(a, WIDTH, HEIGHT))
    name = calib.getEepromData().productName or "OAK"
    meta = {
        "device": {"name": name, "serial": mxid, "usb": usb, "lens_position": lens, "lens_factory": lens_factory,
                   "focal_scale": focal_scale,
                   "sensors": {str(k).rsplit(".", 1)[-1]: v for k, v in device.getCameraSensorNames().items()}},
        "fps": fps, "color_size": [WIDTH, HEIGHT], "color_mode": "THE_1352X1012 (2x2 binned full sensor), resized",
        "depth_sensor_size": [640, 400],
        "depth": {"unit": "mm", "dtype": "uint16", "aligned_to": "color", "invalid": 0,
                  "aligned_on_device_at": [WIDTH, HEIGHT]},
        "intrinsics": {"width": WIDTH, "height": HEIGHT, "fx": K[0, 0], "fy": K[1, 1], "ppx": K[0, 2], "ppy": K[1, 2],
                       "model": "opencv_rational (k1,k2,p1,p2,k3,k4,k5,k6,s1..s4,tx,ty)",
                       "coeffs": list(calib.getDistortionCoefficients(a))},
        "ir_dot_projector_ma": ir_ma,
    }
    summary = f"{name} {mxid} colour 1352x1012 -> {WIDTH}x{HEIGHT}, depth 640x400 stereo aligned to colour " \
              f"@ {fps} fps, USB {usb}, lens {lens}" + \
              ("" if lens == lens_factory else f" (factory {lens_factory}, focal x{focal_scale:.5f})")
    return device, queue, meta, summary


class Oak(threading.Thread):
    """One camera: opens in __init__, warms up in run(), records between `go` and `stop`."""

    def __init__(self, cam_id, mxid, root, args, pool, go, stop, lens=None, focal_scale=1.0):
        super().__init__(daemon=True, name=cam_id)
        self.cam_id, self.dir, self.args, self.pool, self.go, self.stop = cam_id, root / cam_id, args, pool, go, stop
        self.ready = threading.Event()
        self.slots = threading.BoundedSemaphore(MAX_IN_FLIGHT)
        self.rows, self.nums, self.errors, self.fatal = [], [], [], None
        self.preview = None
        self.jpeg = [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]
        self.png = [cv2.IMWRITE_PNG_COMPRESSION, 1]   # fast; PNG is lossless at any level
        self.device, self.queue, meta, self.summary = open_oak(mxid, args.fps, args.oak_ir_ma, lens, focal_scale)
        if meta["device"]["usb"] not in ("SUPER", "SUPER_PLUS"):
            print(f"WARNING: {cam_id} on USB {meta['device']['usb']}: use a USB 3 port/cable", flush=True)
        self.clock_offset = time.time() - time.monotonic()   # depthai timestamps are host steady_clock
        self.meta = {"camera": cam_id, "kind": "oak", **meta, "stride": args.stride}

    def prepare_dirs(self):
        (self.dir / "color").mkdir(parents=True)
        (self.dir / "depth").mkdir()

    def write(self, i, frame, depth):
        bgr = frame.getCvFrame()
        if bgr.shape[:2] != (HEIGHT, WIDTH):   # the camera sends 1352x1012: same field of view, K is for 1344x1008
            bgr = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        if depth.shape[:2] != (HEIGHT, WIDTH):
            depth = cv2.resize(depth, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(self.dir / "color" / f"{i:06d}.jpg"), bgr, self.jpeg)
        cv2.imwrite(str(self.dir / "depth" / f"{i:06d}.png"), depth, self.png)
        if self.args.preview and i % 3 == 0:
            self.preview = cv2.resize(bgr, PREVIEW_SIZE)

    def submit(self, *a):
        self.slots.acquire()

        def job():
            try:
                self.write(*a)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"frame {a[0]}: {e}")
            finally:
                self.slots.release()
        self.pool.submit(job)

    def run(self):
        try:
            self.loop()
        except Exception as e:  # noqa: BLE001  (unplugged, driver error): reported at the end
            self.fatal = f"{type(e).__name__}: {e}"
            self.ready.set()

    def loop(self):
        got = 0
        while got < WARMUP_FRAMES:
            if self.queue.get() is not None:
                got += 1
        self.ready.set()
        self.go.wait()
        self.queue.tryGetAll()   # drop what queued while the other camera warmed up
        seen = 0
        while not self.stop.is_set():
            group = self.queue.get()
            seen += 1
            if (seen - 1) % self.args.stride:
                continue
            c, d = group["rgb"], group["depth"]
            host = time.time()
            t_cap = c.getTimestamp().total_seconds() + self.clock_offset
            i = len(self.rows)
            self.rows.append((i, c.getSequenceNum(), d.getSequenceNum(), round(t_cap, 6), round(host, 6)))
            self.nums.append(c.getSequenceNum())
            self.submit(i, c, d.getFrame())

    def finish(self):
        with open(self.dir / "frames.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "color_frame_number", "depth_frame_number", "t_capture_s", "t_host_s"])
            w.writerows(self.rows)
        nums = self.nums
        expected = (nums[-1] - nums[0]) // self.args.stride + 1 if nums else 0
        dropped = max(0, expected - len(nums))
        duration = self.rows[-1][3] - self.rows[0][3] if len(self.rows) > 1 else 0.0
        self.meta.update({"n_frames": len(self.rows), "dropped_frames": dropped, "duration_s": round(duration, 2),
                          "write_errors": self.errors[:20], "fatal_error": self.fatal})
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=2))
        rate = (len(self.rows) - 1) / duration if duration > 0 else 0.0
        return f"{self.cam_id}: {len(self.rows)} frames, {duration:.1f} s, {rate:.1f} fps, {dropped} dropped" + \
            (f", {len(self.errors)} write errors" if self.errors else "") + (f", FAILED: {self.fatal}" if self.fatal else "")

    def close(self):
        try:
            self.device.close()
        except Exception:  # noqa: BLE001
            pass


def calib_cameras(calib_dir, names):
    """The calibration clip's per-camera entries (cam_world_calib.json "cameras") for these names."""
    path = os.path.join(calib_dir, "cam_world_calib.json")
    if not os.path.isfile(path):
        sys.exit(f"--calib {calib_dir}: no cam_world_calib.json")
    with open(path) as f:
        cc = json.load(f)["cameras"]
    missing = [n for n in names if n not in cc]
    if missing:
        sys.exit(f"--calib {calib_dir}: no camera {', '.join(missing)} in it (has {', '.join(cc)})")
    return {n: cc[n] for n in names}


def check_calib(cc, cams, path):
    """Refuse to record if the calibration clip's cameras differ from these (unit, lens position, size, intrinsics):
    the demo would be refused by scene_process.py later anyway."""
    for c in cams:
        ref, intr = cc[c.cam_id], c.meta["intrinsics"]
        K = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1]])
        problems = []
        if ref.get("mxid") and ref["mxid"] != c.meta["device"]["serial"]:
            problems.append(f"unit {c.meta['device']['serial']} vs {ref['mxid']}")
        if ref.get("lens") is not None and ref["lens"] != c.meta["device"]["lens_position"]:
            problems.append(f"lens position {c.meta['device']['lens_position']} vs {ref['lens']}")
        if tuple(ref["size"]) != (intr["width"], intr["height"]):
            problems.append(f"size {intr['width']}x{intr['height']} vs {ref['size'][0]}x{ref['size'][1]}")
        elif not np.allclose(ref["K"], K, atol=0.5):
            problems.append("intrinsics differ")
        if problems:
            sys.exit(f"{c.cam_id}: does not match the calibration {path}: {'; '.join(problems)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="demo name, e.g. rubiks_insc")
    ap.add_argument("--calib", default=None,
                    help="calibration clip folder these cameras were calibrated in (e.g. raw_data/calib/cams_dec11): each camera "
                         "is focused at its calibrated lens position (\"lens\", \"focal_scale\"; else the factory one), checked "
                         "against it (unit, lens, size, K), and the folder is saved as \"calib\" in session.json for "
                         "scene_process.py. Without it: factory focus and K, no check")
    ap.add_argument("--cams", default=",".join(MXIDS), help=f"cameras to record (default {','.join(MXIDS)})")
    ap.add_argument("--mxid", nargs="*", default=[], metavar="NAME=MXID",
                    help="pin a camera name to another unit (default: " +
                         ", ".join(f"{k}={v}" for k, v in MXIDS.items()) + ")")
    ap.add_argument("--data-dir", default=str(REPO_ROOT / "raw_data" / "scene"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stride", type=int, default=1, help="save every Nth frame (3 = 10 Hz, AINA's rate)")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--oak-ir-ma", type=int, default=OAK_IR_MA,
                    help=f"IR dot projector current (mA, 0 = off, max 1200; default {OAK_IR_MA}, as calibrated)")
    ap.add_argument("--note", default="", help="free text saved in session.json")
    ap.add_argument("--preview", action="store_true", help="show small live colour windows")
    args = ap.parse_args()

    mxids = dict(MXIDS)
    for kv in args.mxid:
        k, _, v = kv.partition("=")
        mxids[k.strip()] = v.strip()
    names = [k.strip() for k in args.cams.split(",") if k.strip()]
    unknown = [n for n in names if n not in mxids]
    if unknown:
        sys.exit(f"no MxId for {', '.join(unknown)}: pass --mxid NAME=MXID")

    data_dir = Path(args.data_dir)
    root = out_dir(data_dir, args.name)   # created once every camera opened
    pool = ThreadPoolExecutor(max_workers=8 * len(names))
    go, stop = threading.Event(), threading.Event()
    # with --calib, each camera's focus (lens position, focal_scale) is the one it was calibrated at
    cc = calib_cameras(args.calib, names) if args.calib else {}
    cams = []
    try:
        for n in names:
            lens = {"lens": cc[n].get("lens"), "focal_scale": cc[n].get("focal_scale", 1.0)} if n in cc else {}
            cams.append(Oak(n, mxids[n], root, args, pool, go, stop, **lens))
        if args.calib:
            check_calib(cc, cams, args.calib)
    except BaseException:
        for c in cams:
            c.close()
        raise
    root.mkdir(parents=True)
    for c in cams:
        c.prepare_dirs()
    session = {"name": args.name, "note": args.note, "started": datetime.datetime.now().isoformat(timespec="seconds"),
               "cameras": [c.cam_id for c in cams], "pairing": "nearest t_capture_s (frames.csv); not hardware-synced"}
    if args.calib:   # aina/scene_io.py find_calib joins it to the demo's parent folder
        session["calib"] = os.path.relpath(os.path.abspath(args.calib), os.path.abspath(data_dir))
    (root / "session.json").write_text(json.dumps(session, indent=2))
    print(f"Recording to {root}")
    for c in cams:
        print(f"  {c.cam_id}: {c.summary}")
    for c in cams:
        c.start()
    for c in cams:
        c.ready.wait(30)
    failed = [c for c in cams if c.fatal or not c.ready.is_set()]
    if failed:
        stop.set()
        go.set()
        for c in cams:
            c.join(10)
            c.close()
        sys.exit("camera failed while warming up: " + "; ".join(f"{c.cam_id}: {c.fatal or 'timeout'}" for c in failed))

    def wait_enter():
        try:
            input()
        except EOFError:
            pass
        stop.set()

    threading.Thread(target=wait_enter, daemon=True).start()
    go.set()
    t0 = time.time()
    print("RECORDING. Press ENTER to stop.", flush=True)
    try:
        while not stop.is_set():
            if any(c.fatal for c in cams):
                print("\nA camera failed: stopping.", flush=True)
                break
            if args.preview:
                for c in cams:
                    if c.preview is not None:
                        cv2.imshow(f"{c.cam_id} (ENTER in the terminal stops)", c.preview)
                cv2.waitKey(30)
            else:
                time.sleep(0.1)
            counts = ", ".join(f"{c.cam_id} {len(c.rows)}" for c in cams)
            print(f"\r  {time.time() - t0:5.1f} s  {counts} frames", end="", flush=True)
    except KeyboardInterrupt:
        pass
    stop.set()
    print("\nStopping, writing the last frames...", flush=True)
    for c in cams:
        c.join(10)
    pool.shutdown(wait=True)
    for c in cams:
        c.close()
    if args.preview:
        cv2.destroyAllWindows()
    bad = False
    for c in cams:
        print(c.finish())
        m = c.meta
        if c.fatal or c.errors or m["dropped_frames"] > 0.02 * max(m["n_frames"] + m["dropped_frames"], 1):
            bad = True
    starts = [c.rows[0][3] for c in cams if c.rows]
    if len(starts) > 1:
        print(f"Cameras started within {1000 * (max(starts) - min(starts)):.0f} ms of each other")
    print(f"Saved to {root}")
    if bad:
        print("WARNING: frames were dropped or failed: try --stride 3 (10 Hz) or --fps 15")


if __name__ == "__main__":
    main()
