# PDE3802 Assessment 2: Multi-object pose detection with TF (Group 05)

A Raspberry Pi camera detects **5 objects** and publishes each one as a **ROS 2 TF frame**, which you can view live in **RViz**.

| Object | Method | TF frame |
|---|---|---|
| Book | YOLOv8-pose keypoints (4 cover corners) + `solvePnP` | `book` |
| Toy car | YOLOv8-pose keypoints (2 headlights + 2 spoiler tips) + `solvePnP` | `car` |
| Stapler | YOLOv8-pose keypoints (2 front corners + back centre) + P3P | `stapler` |
| Pencil holder | ArUco marker ID 0 (`DICT_5X5_50`, 35 mm) + `solvePnP (IPPE_SQUARE)` | `pencil_holder` |
| Zippo lighter | ArUco marker ID 1 (`DICT_5X5_50`, 35 mm) | `zippo` |

TF tree: `camera_link → camera_optical_frame → {book, car, stapler, pencil_holder, zippo}`

---

## 1. Pipeline

```
Pi camera (640x480)
   │
   ├─► YOLOv8n-pose (NCNN) ──► keypoints (x,y) per object ──► solvePnP with 3D object model ─┐
   │                                                                                          ├─► EMA smoothing ─► TF broadcaster ─► RViz
   └─► ArUco detector ───────► 4 marker corners ──────────► solvePnP (IPPE_SQUARE) ───────────┘
```

* **Keypoint model**: YOLOv8n-pose. It has 3 classes with 6 keypoint slots each, and unused slots are left unlabelled.
* **3D models**: the real object sizes in mm go in `config/objects.yaml`. The node pairs each detected keypoint with its 3D point, and solvePnP gives the object's rotation and translation relative to the camera.
* **Choosing the solver**:
  * 4 coplanar points (book, car): `SOLVEPNP_IPPE`.
  * 3 points (stapler): `solveP3P`. This returns up to 4 candidate poses, and the node keeps the one where the stapler's top faces the camera.

## 2. Dataset and training

* 248 images from the Pi camera at 640×480, labelled in Roboflow (keypoint detection). The set includes single-object and mixed scenes, plus a few empty background images.
* Split: 174 train / 49 valid / 25 test. **No flip augmentation**, because flipping would swap the left and right keypoints. No resize either, to keep the aspect ratio.
* Trained in Google Colab (T4 GPU) with `yolov8n-pose`, 150 epochs, `fliplr=0`. The notebook is `notebooks/PDE3802_train_pose.ipynb`.

**Test-set results (25 images, 28 objects):**

| Metric | Score |
|---|---|
| Box mAP50 | 1.000 |
| Box mAP50-95 | 0.837 |
| Pose mAP50 | 0.944 |
| Pose mAP50-95 | 0.865 |

## 3. Install (Raspberry Pi with ROS 2)

```bash
# 1. workspace
mkdir -p ~/pde3802_ws/src && cd ~/pde3802_ws/src
git clone <this repo> .            # or copy the pde3802_vision folder here

# 2. python deps (add --break-system-packages on Ubuntu 24.04)
pip install ncnn opencv-contrib-python pyyaml   # no PyTorch needed: the NCNN model runs with ncnn only

# 3. trained model: copy weights/best_ncnn_model from the training zip into
#    src/pde3802_vision/models/best_ncnn_model/

# 4. build
cd ~/pde3802_ws
colcon build --symlink-install
source install/setup.bash
```

## 4. Before the first run

1. **Measure the objects** in mm and edit `src/pde3802_vision/config/objects.yaml`. Every value marked `MEASURE ME` needs changing.
2. **Camera calibration**: either paste your lab calibration into `config/camera_calibration.yaml`, or run
   `python3 src/pde3802_vision/tools/calibrate_camera.py --cols 9 --rows 6 --square 25`.
3. **ArUco markers**: run `python3 src/pde3802_vision/tools/make_aruco.py --size 50`. Print the result at **100% scale**, measure the black square, and put that size in `objects.yaml`.
4. **Check without ROS**: run `python3 src/pde3802_vision/tools/kp_pnp_check.py`. Put an object 30 cm from the camera; the printed distance should be about 0.30 m.

## 5. Run

```bash
source ~/pde3802_ws/install/setup.bash
ros2 launch pde3802_vision vision.launch.py
# options:
#   use_picamera2:=true        Raspberry Pi OS camera stack
#   image_topic:=/image_raw    use an existing camera node instead of opening the camera
#   rviz:=false                run RViz on a laptop on the same ROS_DOMAIN_ID instead
```

In RViz the Fixed Frame is `camera_link`. The TF display shows the 5 object frames, and the image panel shows `/vision/debug_image` with keypoints and axes drawn on it.

Check the frames from the terminal:
```bash
ros2 run tf2_ros tf2_echo camera_link book
ros2 run tf2_tools view_frames      # creates frames.pdf of the TF tree
```

## 6. Repository layout

```
src/pde3802_vision/
├── pde3802_vision/
│   ├── vision_node.py      # ROS 2 node: camera → YOLO + ArUco → TF
│   └── geometry.py         # object models, solvePnP/P3P, ArUco, quaternion, smoothing (no ROS)
├── config/
│   ├── objects.yaml        # object sizes (mm), keypoint meaning, ArUco IDs
│   └── camera_calibration.yaml
├── launch/vision.launch.py # node + camera_link→optical static TF + RViz
├── rviz/vision.rviz
├── models/                 # put best_ncnn_model/ here
└── tools/
    ├── kp_pnp_check.py     # test the pose pipeline without ROS
    ├── make_aruco.py       # printable markers
    └── calibrate_camera.py # checkerboard calibration
```

## 7. Limitations and future work

* **Stapler orientation is the least accurate.** With only 3 keypoints on a narrow object, P3P is sensitive to keypoint noise. In simulation with 1 px noise, position error was about 8 mm but heading error was about 10°. Smoothing reduces the jitter. A 4th keypoint, such as a back corner, would fix this.
* Some labels in the dataset are approximate. On a few blurry stapler images it was hard to tell the front from the back.
* Depth accuracy depends on the camera calibration and the measured object sizes.
* The pose comes from one camera at a time, so an object whose keypoints are hidden loses its frame until they are visible again.
