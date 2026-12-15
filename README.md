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

## 3. Install (Raspberry Pi 4, ROS 2 Jazzy in Docker)

On our Pi, ROS 2 Jazzy runs inside the lab Docker container `ros_dev`. It is created from `~/pde3802_docker/compose.yaml` with the image `pde3802/ros:jazzy-vision`, which already has OpenCV 4.11 and `ncnn`. `~/ros2_ws` on the Pi is mounted at `/root/ros2_ws` inside the container.

```bash
# on the Pi, as pde3802@ (NOT inside Docker)
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/mehdi00712/pde3802-pi05.git
```

The trained model (`models/best_ncnn_model/`) is already in the repo, and `setup.py` installs it with the package. **No PyTorch is needed**, because the NCNN model runs with the `ncnn` Python package only. On a machine without the lab image, install the dependencies with:
```bash
pip install ncnn opencv-contrib-python pyyaml
```

## 4. Before the first run

1. **Object sizes** in `config/objects.yaml` are measured with a ruler: book 190 × 280 mm, car 120 × 55 mm, stapler 87 × 20 mm, ArUco black square 35 mm.
2. **ArUco markers** are `DICT_5X5_50`, ID 0 on the pencil holder and ID 1 on the Zippo. To print new ones, run `python3 tools/make_aruco.py`, print at **100% scale**, and measure the black square.
3. **Camera calibration**: `config/camera_calibration.yaml` holds approximate intrinsics for the USB webcam (fx = fy = 600 px, centre 320, 240). We checked them with a ruler: the book at 30 cm reads about 0.30 m, and at exactly 40 cm it reads 0.397 m. We also tried a checkerboard calibration three times (`tools/calibrate_camera.py`, 9 x 6 inner corners, 25 mm squares). The best result had a focal length of 941 px instead of 600 px, which would read the book at 40 cm as about 0.6 m, so we kept the approximate values that the ruler showed were more accurate.

## 5. Run

One command does everything on the Pi: it gives Docker access to the screen, starts the `ros_dev` container and runs the node.

```bash
# on the Pi, as pde3802@ (NOT inside Docker)
cd ~/ros2_ws/src/pde3802-pi05 && git pull
bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh ros     # ROS node + RViz (the demo)
bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh test    # camera + detection window, no ROS (s = screenshot, q = quit)
bash ~/ros2_ws/src/pde3802-pi05/src/pde3802_vision/tools/pi_start.sh shell   # terminal inside the container
```

If you are already inside the container, you can start it by hand:
```bash
source /opt/ros/jazzy/setup.bash && cd /root/ros2_ws
colcon build --symlink-install --packages-select pde3802_vision && source install/setup.bash
ros2 launch pde3802_vision vision.launch.py
# options: use_picamera2:=true | image_topic:=/image_raw | rviz:=false
```

To check the frames from a second terminal inside the container:
```bash
ros2 run tf2_ros tf2_echo camera_link book
ros2 run tf2_tools view_frames      # creates frames.pdf of the TF tree
```

## 6. Expected outputs

When the demo runs, an RViz window opens with the Fixed Frame set to `camera_link`:
* **TF display**: one frame per visible object, linked to `camera_optical_frame`. The frame moves and turns when the object is moved.
* **DebugImage panel** (`/vision/debug_image`): the bounding box, keypoints and RGB axes on each object, with its name, distance and FPS.
* **Terminal**: one line per frame, such as `[0.7 FPS] Detected: book 0.46m, pencil_holder 0.19m`.

| Book (`book`, 45.8 cm) | Toy car (`car`, 54.2 cm) | Stapler (`stapler`, 16.7 cm) |
|---|---|---|
| ![book](docs/images/book_tf.jpg) | ![car](docs/images/car_tf.jpg) | ![stapler](docs/images/stapler_tf.jpg) |

| Pencil holder (`pencil_holder`, ArUco ID 0) | Zippo (`zippo`, ArUco ID 1) |
|---|---|
| ![pencil holder](docs/images/pencil_holder_tf.jpg) | ![zippo](docs/images/zippo_tf.jpg) |

**Demo video:** https://youtu.be/h3nj7zKjZ0g

Model training curves and test-set predictions are in `docs/` (`results.png`, `confusion_matrix.png`, `test_preds/`).

## 7. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `could not connect to display :0` / `Authorization required` | Docker is not allowed to draw on the Pi screen (Wayland). | Run the demo with `pi_start.sh`, which sets `xhost` and copies the xauth key to `~/ros2_ws/.docker.xauth`. |
| `docker: command not found` | You are inside the container (`root@...`). | Type `exit` and run the command as `pde3802@`. |
| `cd /root/...: Permission denied` | You are on the Pi host, not inside Docker. | Use `~/ros2_ws/...` on the host, or `pi_start.sh shell`. |
| `No such container: ros_dev` | The container was removed. | `cd ~/pde3802_docker && docker compose up -d` (or let `pi_start.sh` do it). |
| Camera does not open / black image | Another program (the test window, an old node) is still using `/dev/video0`. | Close the other window, or restart the container with `docker restart ros_dev`. |
| `No module named ultralytics` / `torch` | Not needed. | The node uses `pose_model.py` with `ncnn` only. Make sure the launch uses `models/best_ncnn_model`. |
| Commands copied from an email fail | The email changes `-` into `–` (en-dash) and `"` into curly quotes. | Copy from this README or a plain `.txt` file. |
| ArUco not detected | Wrong dictionary or the marker is too small/blurred. | The markers are `DICT_5X5_50` (IDs 0 and 1). Hold them flat, 15–60 cm away, in good light. |
| Low FPS / lag (~0.7 FPS with RViz) | YOLO + RViz both run on the Pi 4 CPU. | Move objects slowly. Run RViz on a laptop with `rviz:=false` and the same `ROS_DOMAIN_ID=05`. |
| Distance wrong by a constant factor | Calibration or object size mismatch. | Check `camera_calibration.yaml` and the mm sizes in `objects.yaml`. Test with `pi_start.sh test` at 30 cm. |

## 8. Repository layout

```
src/pde3802_vision/
├── pde3802_vision/
│   ├── vision_node.py      # ROS 2 node: camera → YOLO + ArUco → TF
│   ├── pose_model.py       # YOLOv8-pose inference with NCNN (no PyTorch)
│   ├── camera.py           # camera thread that always gives the newest frame
│   └── geometry.py         # object models, solvePnP/P3P, ArUco, quaternion, smoothing (no ROS)
├── config/
│   ├── objects.yaml        # object sizes (mm), keypoint meaning, ArUco IDs
│   └── camera_calibration.yaml
├── launch/vision.launch.py # node + camera_link→optical static TF + RViz
├── rviz/vision.rviz
├── models/best_ncnn_model/ # trained model (NCNN)
└── tools/
    ├── pi_start.sh         # one-command start on the Pi (display, container, run)
    ├── kp_pnp_check.py     # test the pose pipeline without ROS
    ├── make_aruco.py       # printable markers
    └── calibrate_camera.py # checkerboard calibration
notebooks/PDE3802_train_pose.ipynb   # Colab training notebook
docs/                               # training results and demo screenshots
```

## 9. Limitations and future work

* **Stapler orientation is the least accurate.** With only 3 keypoints on a narrow object, P3P is sensitive to keypoint noise. In simulation with 1 px noise, position error was about 8 mm but heading error was about 10°. Smoothing reduces the jitter. A 4th keypoint, such as a back corner, would fix this.
* Some labels in the dataset are approximate. On a few blurry stapler images it was hard to tell the front from the back.
* Depth accuracy depends on the camera calibration and the measured object sizes. Our checkerboard calibration attempts were less accurate than our approximate intrinsics (see section 4), so errors may grow at the edges of the image. Redoing the calibration with a rigid board and more varied poses is future work.
* The pose comes from one camera at a time, so an object whose keypoints are hidden loses its frame until they are visible again.
* **Speed**: on the Pi 4 CPU, detection runs at about 2–3 FPS alone and about 0.7 FPS with RViz on the same Pi. Re-exporting the model at 320 px or running RViz on a laptop would make it faster.
* The car's 3D model uses estimated keypoint spacings (headlights 45 mm, spoiler 50 mm). Measuring these exactly would improve its orientation.

## 10. Team and responsibilities (Group 05)

| Member | Student no. | Responsibilities |
|---|---|---|
| Muhammad Mehdi Bhoyroo | M00983496 | Took the dataset images and labelled the keypoints in Roboflow; trained the YOLOv8 pose model in Colab and exported it to NCNN; wrote the code to run the model without PyTorch; pose estimation (solvePnP / P3P) and ArUco detection; ROS 2 node, launch file and RViz setup; Raspberry Pi and Docker setup, and the `pi_start.sh` start script; GitHub repository and README |
| Veedoorsingh Gopal | M01013795 | Measured the objects for the 3D models; printed the ArUco markers and stuck them on the pencil holder and the Zippo; wrote the code to run the model without PyTorch; tested the system on the Pi; took the demo photos and the backup video |

### Contribution

| Member | Student no. | Contribution |
|---|---|---|
| Muhammad Mehdi Bhoyroo | M00983496 | 100% |
| Veedoorsingh Gopal | M01013795 | 100% |

Both members agree that each person contributed fully to the project.
## 11. AI use declaration

We used Claude (Anthropic) as an assistant for research, debugging, and help with writing parts of the code. We reviewed, tested and edited everything, and we collected and labelled the dataset, trained the model, set up and tested the system on the Raspberry Pi, and ran the demo ourselves. Everything else was done by us.