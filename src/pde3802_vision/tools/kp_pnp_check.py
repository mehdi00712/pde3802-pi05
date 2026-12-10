#!/usr/bin/env python3
"""Stand-alone check of the whole pose pipeline – NO ROS needed.

Run on the Pi (or a laptop with a webcam) BEFORE trying ROS:
    python3 tools/kp_pnp_check.py                     # live camera /dev/video0
    python3 tools/kp_pnp_check.py --image test.jpg    # a single photo
    python3 tools/kp_pnp_check.py --picamera2         # Raspberry Pi OS camera

It draws the keypoints + XYZ axes for every object and prints the distance.
Sanity test: put the book 30 cm from the lens -> it should print ~30 cm.
Press q to quit, s to save a screenshot (good for the slides).
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)
from pde3802_vision.geometry import (ArucoDetector, build_object_models, draw_pose,  # noqa: E402
                                     load_camera, load_yaml, solve_object_pose)
from pde3802_vision.pose_model import PoseModel  # noqa: E402  (NCNN, no PyTorch)
from pde3802_vision.camera import LatestFrameCamera  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.path.join(PKG, "models", "best_ncnn_model"))
ap.add_argument("--objects", default=os.path.join(PKG, "config", "objects.yaml"))
ap.add_argument("--camera", default=os.path.join(PKG, "config", "camera_calibration.yaml"))
ap.add_argument("--image", default=None)
ap.add_argument("--index", type=int, default=0)
ap.add_argument("--picamera2", action="store_true")
args = ap.parse_args()

cfg = load_yaml(args.objects)
K, dist = load_camera(args.camera)
models3d = build_object_models(cfg)
model = PoseModel(args.model, imgsz=cfg["model"]["imgsz"])
aruco = ArucoDetector(cfg["aruco"]["dictionary"], cfg["aruco"]["marker_size"])
names = {int(k): v for k, v in cfg["aruco"]["markers"].items()}


def run(frame):
    frame = cv2.resize(frame, (640, 480))
    lines = []
    for d in model.predict(frame, conf=cfg["model"]["conf"]):
        name, xy, kc = d.name, d.kpts_xy, d.kpts_conf
        for j, (x, y) in enumerate(xy):
            if kc[j] >= cfg["model"]["kpt_conf"] and (x > 0 or y > 0):
                cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
                cv2.putText(frame, str(j), (int(x) + 4, int(y) - 4), 0, 0.4, (0, 0, 255), 1)
        if name in models3d:
            pose = solve_object_pose(models3d[name], xy, kc, K, dist, cfg["model"]["kpt_conf"])
            if pose:
                draw_pose(frame, pose, K, dist, name)
                lines.append(f"{name:8s} conf={d.conf:.2f} xyz(m)={np.round(pose.tvec_m, 3)}  "
                             f"pts={pose.n_points} err={pose.reproj_err_px:.1f}px")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for mid, (pose, corners) in aruco.detect(gray, K, dist).items():
        label = names.get(mid, f"aruco_{mid}")
        cv2.polylines(frame, [corners.astype(int)], True, (255, 0, 0), 2)
        draw_pose(frame, pose, K, dist, label)
        lines.append(f"{label:8s} xyz(m)={np.round(pose.tvec_m, 3)}  err={pose.reproj_err_px:.1f}px")
    return frame, lines


if args.image:
    out, lines = run(cv2.imread(args.image))
    print("\n".join(lines) or "nothing detected")
    cv2.imwrite("kp_pnp_check_out.jpg", out)
    print("saved kp_pnp_check_out.jpg")
    sys.exit()

if args.picamera2:
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    grab = lambda: cam.capture_array()[:, :, :3]  # RGB888 is already B,G,R in memory
else:
    cap = LatestFrameCamera(args.index, 640, 480)   # always the newest frame -> no growing lag
    grab = lambda: cap.read()[1]

import time  # noqa: E402
n, fps, t_prev = 0, 0.0, time.time()
while True:
    frame = grab()
    if frame is None:
        print("camera read failed"); break
    out, lines = run(frame)
    now = time.time(); fps = 0.8 * fps + 0.2 / max(now - t_prev, 1e-3); t_prev = now
    cv2.putText(out, f"{fps:.1f} FPS", (10, 470), 0, 0.6, (0, 255, 0), 2)
    if lines:
        print(" | ".join(lines))
    cv2.imshow("kp_pnp_check (q=quit, s=save)", out)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord("s"):
        cv2.imwrite(f"screenshot_{n}.jpg", out); print(f"saved screenshot_{n}.jpg"); n += 1
