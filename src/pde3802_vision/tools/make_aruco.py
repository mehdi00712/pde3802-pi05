#!/usr/bin/env python3
"""Generate printable ArUco markers (matches config/objects.yaml).

    python3 tools/make_aruco.py            # IDs 0 and 1, 50 mm, DICT_4X4_50
    python3 tools/make_aruco.py --size 60 --ids 0 1

Creates aruco_markers_A4.png at 300 dpi. PRINT AT 100% / "actual size"
(not "fit to page"), then measure the black square and put that number in
objects.yaml -> aruco.marker_size.
"""
import argparse
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dict", default="DICT_4X4_50")
ap.add_argument("--ids", type=int, nargs="+", default=[0, 1])
ap.add_argument("--size", type=float, default=50.0, help="marker side in mm")
a = ap.parse_args()

dpi = 300
mm = dpi / 25.4
page = np.full((int(297 * mm), int(210 * mm)), 255, np.uint8)   # A4 portrait
d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
side = int(round(a.size * mm))
x, y = int(20 * mm), int(25 * mm)
for mid in a.ids:
    gen = cv2.aruco.generateImageMarker if hasattr(cv2.aruco, "generateImageMarker") else cv2.aruco.drawMarker
    m = gen(d, mid, side)
    if x + side > page.shape[1] - 20 * mm:
        x, y = int(20 * mm), y + side + int(30 * mm)
    page[y:y + side, x:x + side] = m
    cv2.putText(page, f"{a.dict} id={mid}  {a.size:.0f} mm", (x, y + side + int(8 * mm)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 2)
    x += side + int(25 * mm)
cv2.imwrite("aruco_markers_A4.png", page)
print("saved aruco_markers_A4.png – print at 100% scale")
