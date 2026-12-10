"""YOLOv8-pose inference WITHOUT PyTorch / Ultralytics.

Runs the NCNN export from Colab (models/best_ncnn_model) with the small `ncnn`
Python package only (pip install ncnn ~5 MB), so the Raspberry Pi does not have
to download the ~500 MB PyTorch wheel.

The Ultralytics NCNN export already decodes the head, so the network output
"out0" has shape (4 + n_classes + n_kpt*3, 8400):
    rows 0..3            box centre x, centre y, width, height (pixels, 640x640 input)
    rows 4..4+nc-1       class scores (already sigmoid)
    rows 4+nc..          keypoints  x, y, visibility (visibility already sigmoid)
We only add: letterbox in, confidence filter + NMS, and undo the letterbox.

If `model_path` is a .pt/.onnx file instead, Ultralytics is used (needs PyTorch).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import yaml


@dataclass
class Detection:
    name: str          # class name, e.g. "book"
    conf: float        # box confidence
    box: np.ndarray    # x1, y1, x2, y2 in original image pixels
    kpts_xy: np.ndarray    # (n_kpt, 2) original image pixels
    kpts_conf: np.ndarray  # (n_kpt,) keypoint visibility 0..1


class PoseModel:
    def __init__(self, model_path: str, imgsz: int = 640, threads: int = 4):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"model_path not found: {model_path}")
        self.imgsz = imgsz
        param = os.path.join(model_path, "model.ncnn.param")
        if os.path.isdir(model_path) and os.path.exists(param):
            self.backend = "ncnn"
            import ncnn  # small package, no torch
            meta = yaml.safe_load(open(os.path.join(model_path, "metadata.yaml")))
            self.names = {int(k): v for k, v in meta["names"].items()}
            self.n_kpt = int(meta["kpt_shape"][0])
            self.imgsz = int(meta.get("imgsz", [imgsz])[0])
            self.net = ncnn.Net()
            self.net.opt.use_vulkan_compute = False
            self.net.opt.num_threads = threads
            if self.net.load_param(param) != 0 or \
               self.net.load_model(os.path.join(model_path, "model.ncnn.bin")) != 0:
                raise RuntimeError(f"could not load NCNN model from {model_path}")
            self._ncnn = ncnn
        else:
            self.backend = "ultralytics"
            from ultralytics import YOLO  # needs torch
            self.model = YOLO(model_path, task="pose")
            self.names = dict(self.model.names)

    # ------------------------------------------------------------------ public
    def predict(self, bgr: np.ndarray, conf: float = 0.5, iou: float = 0.5) -> list[Detection]:
        if self.backend == "ultralytics":
            return self._predict_ultralytics(bgr, conf)
        return self._predict_ncnn(bgr, conf, iou)

    # ------------------------------------------------------------------ NCNN
    def _letterbox(self, img):
        """Same as Ultralytics LetterBox(auto=False): keep aspect, pad to square with grey 114."""
        h, w = img.shape[:2]
        s = self.imgsz
        r = min(s / h, s / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        if (nw, nh) != (w, h):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (s - nw) / 2, (s - nh) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return img, r, left, top

    def _predict_ncnn(self, bgr, conf, iou):
        img, r, padx, pady = self._letterbox(bgr)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        with self.net.create_extractor() as ex:
            ex.input("in0", self._ncnn.Mat(blob).clone())
            _, out = ex.extract("out0")
        a = np.array(out, dtype=np.float32)          # (C, N)
        if a.ndim == 3:
            a = a[0]
        a = a.T                                       # (N, C)
        nc = len(self.names)
        scores = a[:, 4:4 + nc]
        cls = scores.argmax(1)
        sc = scores[np.arange(len(a)), cls]
        keep = sc >= conf
        if not keep.any():
            return []
        a, cls, sc = a[keep], cls[keep], sc[keep]
        cx, cy, bw, bh = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        kpts = a[:, 4 + nc:4 + nc + self.n_kpt * 3].reshape(-1, self.n_kpt, 3)

        dets = []
        for c in np.unique(cls):                      # NMS per class (like Ultralytics)
            idx = np.where(cls == c)[0]
            b = boxes[idx]
            rects = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in b]
            kept = cv2.dnn.NMSBoxes(rects, sc[idx].astype(float).tolist(), conf, iou)
            for k in np.array(kept).flatten():
                i = idx[int(k)]
                box = boxes[i].copy()
                box[[0, 2]] = (box[[0, 2]] - padx) / r
                box[[1, 3]] = (box[[1, 3]] - pady) / r
                kp = kpts[i].copy()
                kp[:, 0] = (kp[:, 0] - padx) / r
                kp[:, 1] = (kp[:, 1] - pady) / r
                dets.append(Detection(self.names[int(c)], float(sc[i]), box, kp[:, :2], kp[:, 2]))
        dets.sort(key=lambda d: -d.conf)
        return dets

    # ------------------------------------------------------------------ Ultralytics (optional)
    def _predict_ultralytics(self, bgr, conf):
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=conf, verbose=False)[0]
        dets = []
        if res.keypoints is None:
            return dets
        for i in range(len(res.boxes)):
            kc = res.keypoints.conf[i].cpu().numpy() if res.keypoints.conf is not None \
                else np.ones(res.keypoints.xy.shape[1])
            dets.append(Detection(self.names[int(res.boxes.cls[i])], float(res.boxes.conf[i]),
                                  res.boxes.xyxy[i].cpu().numpy(),
                                  res.keypoints.xy[i].cpu().numpy(), kc))
        return dets
