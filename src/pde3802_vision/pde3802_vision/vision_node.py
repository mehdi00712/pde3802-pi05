"""ROS 2 node: camera -> YOLOv8-pose (book/car/stapler) + ArUco -> TF frames.

Publishes
  /tf                    camera_optical_frame -> book | car | stapler | aruco_object_1 | aruco_object_2
  /vision/debug_image    camera image with keypoints + axes drawn (view in RViz or rqt_image_view)

Parameters (set in launch/vision.launch.py)
  objects_config   path to config/objects.yaml
  camera_config    path to config/camera_calibration.yaml
  model_path       path to best_ncnn_model folder (or best.onnx / best.pt)
  image_topic      '' = open the camera directly, otherwise subscribe to this sensor_msgs/Image topic
  camera_index     /dev/videoN index when opening the camera directly
  use_picamera2    true = use Picamera2 (Raspberry Pi OS) instead of OpenCV VideoCapture
  camera_frame     parent TF frame (OpenCV optical frame convention)
  rate_hz          processing rate when opening the camera directly
"""
import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from tf2_ros import TransformBroadcaster

from pde3802_vision.geometry import (ArucoDetector, EmaFilter, build_object_models,
                                     draw_pose, load_camera, load_yaml, solve_object_pose)

KPT_CLASSES = ("book", "car", "stapler")


class VisionNode(Node):
    def __init__(self):
        super().__init__("pde3802_vision")
        p = self.declare_parameter
        objects_cfg = p("objects_config", "").value
        camera_cfg = p("camera_config", "").value
        model_path = p("model_path", "").value
        self.image_topic = p("image_topic", "none").value
        if str(self.image_topic).strip().lower() in ("", "none"):
            self.image_topic = ""
        cam_index = p("camera_index", 0).value
        use_picam = p("use_picamera2", False).value
        self.cam_frame = p("camera_frame", "camera_optical_frame").value
        rate_hz = p("rate_hz", 15.0).value

        # ---- config ----
        self.cfg = load_yaml(objects_cfg)
        self.K, self.dist = load_camera(camera_cfg)
        self.models3d = build_object_models(self.cfg)
        m = self.cfg["model"]
        self.imgsz, self.conf, self.kpt_conf = m["imgsz"], m["conf"], m["kpt_conf"]
        ac = self.cfg["aruco"]
        self.aruco = ArucoDetector(ac["dictionary"], ac["marker_size"])
        self.aruco_names = {int(k): v for k, v in ac["markers"].items()}
        if abs(self.K[0, 0] - 600.0) < 1e-6 and abs(self.K[0, 2] - 320.0) < 1e-6:
            self.get_logger().warn("camera_calibration.yaml still has PLACEHOLDER values – "
                                   "distances will be wrong until you calibrate.")

        # ---- YOLO ----
        from ultralytics import YOLO  # imported here so the node starts faster to report config errors
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"model_path not found: {model_path}")
        self.model = YOLO(model_path, task="pose")
        self.get_logger().info(f"Loaded model {model_path}  classes={self.model.names}")

        # ---- ROS I/O ----
        self.tf_pub = TransformBroadcaster(self)
        self.dbg_pub = self.create_publisher(Image, "vision/debug_image", 1)
        self.smooth = EmaFilter(alpha=0.6)
        self._t_last_log = 0.0

        if self.image_topic:
            self.create_subscription(Image, self.image_topic, self.on_image, 1)
            self.get_logger().info(f"Subscribing to {self.image_topic}")
        else:
            self.cap = self._open_camera(cam_index, use_picam)
            self.create_timer(1.0 / rate_hz, self.on_timer)

    # ------------------------------------------------------------------ camera
    def _open_camera(self, index, use_picam):
        if use_picam:
            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
            cam.start()
            self.get_logger().info("Picamera2 started (640x480)")
            return ("picam", cam)
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open /dev/video{index}")
        self.get_logger().info(f"OpenCV camera /dev/video{index} opened")
        return ("cv", cap)

    def on_timer(self):
        kind, cam = self.cap
        if kind == "picam":
            # Picamera2 "RGB888" is already stored B,G,R in memory = OpenCV order, no conversion
            frame = cam.capture_array()[:, :, :3]
        else:
            ok, frame = cam.read()
            if not ok:
                self.get_logger().warn("camera read failed")
                return
        self.process(frame, self.get_clock().now().to_msg())

    def on_image(self, msg: Image):
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
        if msg.encoding == "rgb8":
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self.process(frame.copy(), msg.header.stamp)

    # ------------------------------------------------------------------ main pipeline
    def process(self, frame, stamp):
        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480))   # calibration is for 640x480
        found = []

        # 1) keypoint objects (best detection per class)
        res = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if res.keypoints is not None and len(res.boxes):
            best = {}
            for i in range(len(res.boxes)):
                name = self.model.names[int(res.boxes.cls[i])]
                c = float(res.boxes.conf[i])
                if name in KPT_CLASSES and (name not in best or c > best[name][0]):
                    best[name] = (c, i)
            for name, (c, i) in best.items():
                xy = res.keypoints.xy[i].cpu().numpy()
                kc = res.keypoints.conf[i].cpu().numpy() if res.keypoints.conf is not None else None
                pose = solve_object_pose(self.models3d[name], xy, kc, self.K, self.dist, self.kpt_conf)
                for j, (x, y) in enumerate(xy):
                    if (kc is None or kc[j] >= self.kpt_conf) and (x > 0 or y > 0):
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 255), -1)
                        cv2.putText(frame, str(j), (int(x) + 4, int(y) - 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                if pose:
                    found.append((name, pose))

        # 2) ArUco objects
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for mid, (pose, corners) in self.aruco.detect(gray, self.K, self.dist).items():
            if mid in self.aruco_names:
                cv2.polylines(frame, [corners.astype(int)], True, (255, 0, 0), 2)
                found.append((self.aruco_names[mid], pose))

        # 3) publish TF + draw
        for name, pose in found:
            t, q = self.smooth(name, pose.tvec_m, pose.quaternion)
            self.publish_tf(name, t, q, stamp)
            draw_pose(frame, pose, self.K, self.dist, name)

        self.publish_debug(frame, stamp)
        now = time.time()
        if now - self._t_last_log > 2.0:
            self._t_last_log = now
            txt = ", ".join(f"{n}({np.linalg.norm(p.tvec_m)*100:.0f}cm, err {p.reproj_err_px:.1f}px)"
                            for n, p in found) or "nothing"
            self.get_logger().info(f"Detected: {txt}")

    def publish_tf(self, child, t, q, stamp):
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cam_frame
        msg.child_frame_id = child
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = map(float, t)
        (msg.transform.rotation.x, msg.transform.rotation.y,
         msg.transform.rotation.z, msg.transform.rotation.w) = map(float, q)
        self.tf_pub.sendTransform(msg)

    def publish_debug(self, frame, stamp):
        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = self.cam_frame
        msg.height, msg.width = frame.shape[:2]
        msg.encoding = "bgr8"
        msg.step = msg.width * 3
        msg.data = frame.tobytes()
        self.dbg_pub.publish(msg)


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
