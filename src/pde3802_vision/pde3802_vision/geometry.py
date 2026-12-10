"""Pose maths shared by the ROS node and the stand-alone test tools.

No ROS imports here, so this file can be tested on a laptop with just
OpenCV + NumPy (see tools/kp_pnp_check.py).

Conventions
-----------
* solvePnP returns the pose of the OBJECT expressed in the CAMERA OPTICAL frame
  (OpenCV: x right, y down, z forward).  The ROS node publishes it as a TF
  transform  camera_optical_frame -> <object>.
* Object models are in millimetres; poses are returned in metres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------
def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_camera(path: str):
    """Read camera_matrix + distortion from a ROS camera_info style YAML
    (also accepts OpenCV FileStorage .yaml/.xml with 'camera_matrix' / 'dist_coeffs')."""
    try:
        cfg = load_yaml(path)
        K = np.array(cfg["camera_matrix"]["data"], dtype=np.float64).reshape(3, 3)
        dist = np.array(cfg["distortion_coefficients"]["data"], dtype=np.float64).ravel()
        return K, dist
    except Exception:
        fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
        K = fs.getNode("camera_matrix").mat()
        dist = fs.getNode("dist_coeffs").mat()
        if dist is None:
            dist = fs.getNode("distortion_coefficients").mat()
        fs.release()
        if K is None:
            raise ValueError(f"Could not read camera calibration from {path}")
        return K.astype(np.float64), np.asarray(dist, dtype=np.float64).ravel()


# --------------------------------------------------------------------------
# 3D keypoint models (index -> 3D point in mm, object frame)
# --------------------------------------------------------------------------
def build_object_models(cfg: dict) -> dict[str, dict[int, np.ndarray]]:
    """Return {class_name: {keypoint_index: xyz_mm}} using the sizes in objects.yaml.

    Keypoint indices match the Roboflow labels:
      book    k0 TL, k1 TR, k2 BR, k3 BL           (top = title edge, left = spine)
      car     k0 L headlight, k1 R headlight, k4 L spoiler, k5 R spoiler
      stapler k2 front-left, k3 front-right, k4 back centre
    """
    b, c, s = cfg["book"], cfg["car"], cfg["stapler"]
    w, h = b["width"] / 2, b["height"] / 2
    book = {
        0: (-w, +h, 0.0),
        1: (+w, +h, 0.0),
        2: (+w, -h, 0.0),
        3: (-w, -h, 0.0),
    }
    L = c["length"] / 2
    car = {
        0: (+L, +c["headlight_spacing"] / 2, 0.0),
        1: (+L, -c["headlight_spacing"] / 2, 0.0),
        4: (-L, +c["spoiler_spacing"] / 2, 0.0),
        5: (-L, -c["spoiler_spacing"] / 2, 0.0),
    }
    Ls = s["length"] / 2
    stapler = {
        2: (+Ls, +s["front_width"] / 2, 0.0),
        3: (+Ls, -s["front_width"] / 2, 0.0),
        4: (-Ls, 0.0, 0.0),
    }
    to_np = lambda d: {k: np.array(v, dtype=np.float64) for k, v in d.items()}
    return {"book": to_np(book), "car": to_np(car), "stapler": to_np(stapler)}


# --------------------------------------------------------------------------
# Pose estimation
# --------------------------------------------------------------------------
@dataclass
class Pose:
    rvec: np.ndarray      # Rodrigues rotation (object -> camera)
    tvec_m: np.ndarray    # translation in metres, camera optical frame
    n_points: int
    reproj_err_px: float

    @property
    def quaternion(self):
        """(x, y, z, w) for ROS TF."""
        R, _ = cv2.Rodrigues(self.rvec)
        return rotation_matrix_to_quaternion(R)


def solve_object_pose(model_pts: dict[int, np.ndarray], kpts_xy: np.ndarray,
                      kpts_conf: np.ndarray | None, K, dist, kpt_conf_min=0.5) -> Pose | None:
    """Pick the keypoints that exist in the model and were detected confidently,
    then run solvePnP. Needs >= 3 points (stapler has exactly 3)."""
    obj, img = [], []
    for idx, p3 in model_pts.items():
        if idx >= len(kpts_xy):
            continue
        x, y = kpts_xy[idx]
        conf_ok = kpts_conf is None or kpts_conf[idx] >= kpt_conf_min
        if conf_ok and (x > 0 or y > 0):
            obj.append(p3)
            img.append((x, y))
    n = len(obj)
    if n < 3:
        return None
    obj = np.asarray(obj, dtype=np.float64)
    img = np.asarray(img, dtype=np.float64)

    planar = np.allclose(obj[:, 2], 0.0)
    if n == 3:
        rvec, tvec = _solve_three_points(obj, img, K, dist)
        if rvec is None:
            return None
    else:
        flag = cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_ITERATIVE  # IPPE = best for flat objects
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
        if not ok:
            return None
    if tvec[2, 0] <= 0:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
    return Pose(rvec=rvec, tvec_m=tvec.ravel() / 1000.0, n_points=n, reproj_err_px=err)


def _solve_three_points(obj, img, K, dist):
    """3 points (stapler) give up to 4 valid poses (P3P ambiguity).
    The stapler lies on the table with its top towards the camera, so keep the
    solution whose object z-axis ('up') points most towards the camera."""
    try:
        n, rvecs, tvecs = cv2.solveP3P(obj.reshape(-1, 1, 3), img.reshape(-1, 1, 2), K, dist,
                                       flags=cv2.SOLVEPNP_P3P)
    except cv2.error:
        n, rvecs, tvecs = 0, [], []
    best, best_score = (None, None), -np.inf
    for rv, tv in zip(rvecs[:n] if n else [], tvecs[:n] if n else []):
        if tv[2, 0] <= 0:
            continue
        R, _ = cv2.Rodrigues(rv)
        up_cam = R[:, 2]                    # object 'up' in camera coords
        to_cam = -tv.ravel() / np.linalg.norm(tv)
        score = float(np.dot(up_cam, to_cam))   # 1 = facing the camera
        if score > best_score:
            best, best_score = (rv, tv), score
    if best[0] is None:                     # fallback
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
        return (rv, tv) if ok else (None, None)
    return best


# --------------------------------------------------------------------------
# ArUco
# --------------------------------------------------------------------------
class ArucoDetector:
    def __init__(self, dictionary_name: str, marker_size_mm: float):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
        self._new_api = hasattr(cv2.aruco, "ArucoDetector")   # OpenCV >= 4.7
        # OpenCV 4.6 (Ubuntu 24.04 python3-opencv) only has the old factory function
        params = cv2.aruco.DetectorParameters() if self._new_api else cv2.aruco.DetectorParameters_create()
        self._det = cv2.aruco.ArucoDetector(d, params) if self._new_api else None
        self._dict, self._params = d, params
        s = marker_size_mm / 2
        # corner order returned by OpenCV: TL, TR, BR, BL  (marker frame: x right, y up, z out)
        self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)

    def detect(self, gray, K, dist) -> dict[int, tuple[Pose, np.ndarray]]:
        if self._new_api:
            corners, ids, _ = self._det.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dict, parameters=self._params)
        out = {}
        if ids is None:
            return out
        for c, i in zip(corners, ids.ravel()):
            img = c.reshape(4, 2).astype(np.float64)
            ok, rvec, tvec = cv2.solvePnP(self.obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            proj, _ = cv2.projectPoints(self.obj, rvec, tvec, K, dist)
            err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
            out[int(i)] = (Pose(rvec, tvec.ravel() / 1000.0, 4, err), img)
        return out


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def rotation_matrix_to_quaternion(R) -> tuple[float, float, float, float]:
    """3x3 rotation matrix -> (x, y, z, w)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    return x / n, y / n, z / n, w / n


def draw_pose(frame, pose: Pose, K, dist, label: str, axis_len_mm=40.0):
    """Draw RGB = XYZ axes and a text label (distance in cm)."""
    cv2.drawFrameAxes(frame, K, dist, pose.rvec, pose.tvec_m.reshape(3, 1) * 1000.0, axis_len_mm, 2)
    p, _ = cv2.projectPoints(np.zeros((1, 3)), pose.rvec, pose.tvec_m * 1000.0, K, dist)
    u, v = p.ravel().astype(int)
    d = np.linalg.norm(pose.tvec_m) * 100
    cv2.putText(frame, f"{label} {d:.1f}cm", (u + 8, v - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)


class EmaFilter:
    """Tiny exponential smoothing per object so the TF frames don't jitter."""
    def __init__(self, alpha=0.5):
        self.alpha, self.state = alpha, {}

    def __call__(self, name, t, q):
        t, q = np.asarray(t, float), np.asarray(q, float)
        if name in self.state:
            t0, q0 = self.state[name]
            if np.dot(q0, q) < 0:      # keep quaternions in the same hemisphere
                q = -q
            t = self.alpha * t + (1 - self.alpha) * t0
            q = self.alpha * q + (1 - self.alpha) * q0
            q /= np.linalg.norm(q)
        self.state[name] = (t, q)
        return t, q
