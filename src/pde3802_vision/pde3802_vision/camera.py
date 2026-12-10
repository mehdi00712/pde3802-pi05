"""USB / V4L2 camera that always returns the NEWEST frame.

OpenCV's VideoCapture keeps a small queue of frames. When each frame takes
~0.5 s to process (YOLO on a Raspberry Pi 4 CPU), reading the queue gives
frames that are seconds old, so the TF frames lag behind the real objects.
A background thread reads the camera continuously and keeps only the latest
frame, so the delay is at most one processing step.
"""
import threading
import time

import cv2


class LatestFrameCamera:
    def __init__(self, index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{index} (is another program using the camera?)")
        self._frame = None
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        t0 = time.time()
        while self._frame is None and time.time() - t0 < 5.0:   # wait for the first frame
            time.sleep(0.02)

    def _loop(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        """Return (ok, newest frame copy)."""
        with self._lock:
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def release(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()
