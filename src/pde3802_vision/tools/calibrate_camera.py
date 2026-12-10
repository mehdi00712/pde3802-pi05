#!/usr/bin/env python3
"""Pi camera calibration with a printed checkerboard (skip if you already have
a calibration from the labs – just copy its numbers into config/camera_calibration.yaml).

    python3 tools/calibrate_camera.py --cols 9 --rows 6 --square 25
      cols/rows = INNER corners, square = size of one square in mm

Hold the board in ~20 different positions/angles; press SPACE to capture,
q when done (need >= 10). Writes config/camera_calibration.yaml.
"""
import argparse
import os

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--cols", type=int, default=9)
ap.add_argument("--rows", type=int, default=6)
ap.add_argument("--square", type=float, default=25.0)
ap.add_argument("--index", type=int, default=0)
a = ap.parse_args()

objp = np.zeros((a.rows * a.cols, 3), np.float32)
objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
obj_pts, img_pts = [], []
cap = cv2.VideoCapture(a.index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows))
    vis = frame.copy()
    if found:
        cv2.drawChessboardCorners(vis, (a.cols, a.rows), corners, found)
    cv2.putText(vis, f"captured {len(obj_pts)}  (SPACE=capture, q=finish)", (10, 25), 0, 0.6, (0, 255, 0), 2)
    cv2.imshow("calibration", vis)
    k = cv2.waitKey(1) & 0xFF
    if k == ord(" ") and found:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        obj_pts.append(objp); img_pts.append(corners)
    elif k == ord("q"):
        break
if len(obj_pts) < 10:
    raise SystemExit("Need at least 10 captures")
rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (640, 480), None, None)
print(f"RMS reprojection error: {rms:.3f} px  (good if < 0.5)")
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "camera_calibration.yaml")
with open(out, "w") as f:
    f.write("image_width: 640\nimage_height: 480\n")
    f.write("camera_matrix:\n  rows: 3\n  cols: 3\n  data: [" + ", ".join(f"{v:.6f}" for v in K.ravel()) + "]\n")
    f.write("distortion_coefficients:\n  rows: 1\n  cols: 5\n  data: [" +
            ", ".join(f"{v:.6f}" for v in dist.ravel()[:5]) + "]\n")
print("saved", out)
