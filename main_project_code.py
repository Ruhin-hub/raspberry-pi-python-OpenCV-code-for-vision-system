
new_object_detection_dynamic_push_direction.py


import cv2
import numpy as np
import os
import math
import time
import threading
import queue
import copy
import json
from collections import deque

# =========================
# OPTIONAL PLC IMPORT
# =========================
PLC_LIB_OK = True
try:
    from pyModbusTCP.client import ModbusClient
except ImportError:
    PLC_LIB_OK = False
    ModbusClient = None
    print("[WARNING] pyModbusTCP not installed. PLC send will be disabled.")

# =========================
# CAMERA SETTINGS
# =========================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

LOCK_CAMERA_AUTO = True
MANUAL_EXPOSURE = None
MANUAL_FOCUS = None

# =========================
# DETECTION SETTINGS
# =========================
MIN_AREA = 3000
MAX_AREA = 40000
MIN_W = 8
MIN_H = 8

DIFF_THRESH = 40
ENHANCE_THRESH = 28

OPEN_KERNEL = 3
CLOSE_KERNEL = 3

SHOW_MASK = False
SHOW_DEBUG = False

DETECT_MODE = "circle"   # "circle", "rectangle", "all"

MIN_SOLIDITY = 0.80
MAX_ASPECT_RATIO_OBJ = 6.0
BORDER_MARGIN = 1

# relaxed circle classification
MIN_CIRCULARITY_CIRCLE = 0.50
MIN_APPROX_POINTS_CIRCLE = 4
MAX_CIRCLE_ASPECT_RATIO = 1.50

# ROI flexibility
ROI_EXPAND_PIXELS = 0  # changed: do not expand ROI; prevents gripper/fixture false circles

# Save/load ROI so you do not need to draw it every run
AUTO_LOAD_SAVED_ROI = True
SAVE_ROI_AFTER_SELECTION = True
ROI_FILE = None  # set after SCRIPT_DIR is known

# Top-band ignore is only temporary after HOME
FORBIDDEN_TOP_Y = 120
IGNORE_TOP_AFTER_HOME_SEC = 1.5


# =========================
# HOUGH CIRCLE SETTINGS
# =========================
USE_HOUGH_FOR_CIRCLES = True

# More consistent 2/3-circle detection for stacked disks.
# No push-direction lock is used; the code tries harder to detect the real circles.
HOUGH_DP = 1.4
HOUGH_MIN_DIST = 24          # lower than before so close/overlapped disks are not suppressed
HOUGH_PARAM1 = 90
HOUGH_PARAM2 = 18            # main sensitivity
HOUGH_MIN_RADIUS = 24
HOUGH_MAX_RADIUS = 42

# Multi-pass Hough: first pass is safer, later passes recover partially visible disks.
HOUGH_PARAM2_VALUES = (22, 20)  # lighter: removed 18 pass for lower CPU load
HOUGH_MAX_CIRCLES = 2

# Circle verification. Prevents very low-quality weak Hough circles from becoming false objects.
CIRCLE_EDGE_SUPPORT_MIN = 0.14
CIRCLE_EDGE_SAMPLE_COUNT = 32  # lighter: fewer edge samples per candidate circle

# hard lock tracker for circles
CIRCLE_LOCK_MAX_DIST = 55
CIRCLE_LOCK_LOST_FRAMES = 18
CIRCLE_SAME_DIST_PX = 24
STACKED_CIRCLE_POLICY = "top"   # "stack_top", "image_top", or "image_bottom"
TOPMOST_STRICT_SELECT = True
STACKED_X_TOL_RATIO = 0.85
STACKED_Y_GAP_RATIO = 2.20

# Scene stack decision by circle center distance.
# If two detected circles overlap/touch, Python sends Cam0_Stack_uint = 3000.
#
# IMPORTANT:
# HoughCircles can temporarily detect only one circle in stacked/overlapping cases.
# Therefore the final Stack YES/NO below is debounced and can hold the last stacked state.

# Raw overlap threshold used only for drawing/stack-top selection.
# Lower = stricter. This should be close to the real overlap condition.
STACK_OVERLAP_DIST_FACTOR = 0.95

# Robust debounced / hysteresis stack decision.
# ON  = two circles must be strongly overlapping before stack can become TRUE.
# OFF = two circles must be clearly separated before stack becomes FALSE.
STACK_OVERLAP_ON_FACTOR = 0.90
STACK_OVERLAP_OFF_FACTOR = 1.06
STACK_ON_CONFIRM_FRAMES = 4
STACK_OFF_CONFIRM_FRAMES = 6  # changed: clear false far-pair stack faster

# If Stack is already YES and Hough temporarily detects only one circle,
# keep Stack=YES for this many frames. This fixes flicker in overlapping/stacked cases.
STACK_SINGLE_CLEAR_FRAMES = 10

# Reject a false second circle if it is far away from the real disk.
# Real stacked/overlapping disks have a ratio near 1.0 or lower.
# A far false circle from the gripper/fixture often gives ratio 2.0+.
FAR_FALSE_PAIR_REJECT_RATIO = 1.35

# conservative circle filtering / tracking
CIRCLE_RADIUS_TOL_RATIO = 0.22
CIRCLE_MATCH_TOP_BIAS_PX = 18
LOCKED_CENTER_ALPHA = 0.25
MIN_STABLE_FOR_TRIGGER = 10

# =========================
# SMOOTHING SETTINGS
# =========================
SMOOTH_WINDOW = 10
STABLE_FRAMES_REQUIRED = 6
RESEND_DELAY_SEC = 0.8

# block auto-home for a short time after trigger
TRIGGER_HOME_BLOCK_SEC = 2.0

# =========================
# WORLD COORDINATE SETTINGS
# =========================
USE_WORLD_CONVERSION = True
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
HOMOGRAPHY_FILE = os.path.join(SCRIPT_DIR, "homography.npy")
ROI_FILE = os.path.join(SCRIPT_DIR, "roi_points.json")

# =========================
# CAMERA UNDISTORT SETTINGS
# =========================
USE_UNDISTORT = True
CAMERA_MATRIX_FILE = os.path.join(SCRIPT_DIR, "camera_matrix.npy")
DIST_COEFFS_FILE = os.path.join(SCRIPT_DIR, "distortion_coeffs.npy")

# =========================
# WORLD -> ROBOT TRANSFORM
# =========================
USE_WORLD_TO_ROBOT = True

T_WORLD2ROBOT = np.array([
    [ 0.96917612, -0.07449805, 295.71627800],
    [-0.05759993, -0.99947598, 123.34574000],
    [ 0.0,         0.0,          1.0        ]
], dtype=np.float64)
# =========================
# PLC SETTINGS
# =========================
PLC_ENABLE = True and PLC_LIB_OK

SEND_TO_PLC = False
LIVE_PLC_UPDATE = True
LIVE_UPDATE_INTERVAL_SEC = 0.20  # lighter: fewer PLC live update writes

PLC_HOST = "194.94.86.2"
PLC_PORT = 502

REG_X = 24576
REG_Y = 24577
REG_A = 24578
REG_TRIGGER = 24579
REG_HOME = 24580
REG_STACKED = 24581   # 0 = single/pick, 3000 = stacked/push
REG_UPDATE = 24582    # fresh vision update counter

# Dynamic push direction registers from Python to PLC
# Values are signed mm * 10, stored as unsigned 16-bit Modbus register.
REG_PUSH_APP_X = 24583
REG_PUSH_APP_Y = 24584
REG_PUSH_TRAVEL_X = 24585
REG_PUSH_TRAVEL_Y = 24586
REG_PUSH_DIR_VALID = 24587

TRIGGER_VALUE = 3000
HOME_TRIGGER_VALUE = 3000
STACKED_VALUE = 3000
PUSH_DIR_VALID_VALUE = 3000
UPDATE_COUNTER_MAX = 60000

# Four-direction push parameters
# Approach is opposite to push direction, travel is push direction.
# Use separate approach distances because the gripper/pusher is not physically symmetric.
# If one direction starts too close to the disk, increase only that direction value.
PUSH_APPROACH_DIST_X_POS_MM = 30.0   # +X approach distance; your +X was already okay
PUSH_APPROACH_DIST_X_NEG_MM = 45.0   # -X approach distance; increased because -X was too close
PUSH_APPROACH_DIST_Y_POS_MM = 35.0   # +Y approach distance
PUSH_APPROACH_DIST_Y_NEG_MM = 35.0   # -Y approach distance

PUSH_TRAVEL_DIST_MM = 70.0
PUSH_MIN_VECTOR_MM = 3.0

# If robot pushes the wrong way, set this TRUE.
# TRUE reverses +X <-> -X and +Y <-> -Y before sending to PLC.
PUSH_REVERSE_DIRECTION = False

XY_SCALE_WORLD = 10.0
XY_SCALE_PIXEL = 1.0
ANGLE_SCALE = 10.0

TRIG_PRE_DELAY = 0.10
TRIG_ON_TIME = 1.00
TRIG_POST_DELAY = 0.10

# =========================
# AUTO HOME RECOVERY
# =========================
AUTO_HOME_WHEN_BLIND = True
NO_OBJECT_HOME_FRAMES = 12
HOME_RESEND_DELAY_SEC = 2.5
WAIT_AFTER_HOME_SEC = 1.0

# =========================
# GLOBALS
# =========================
H = None
background_gray = None
roi_points = []

camera_matrix = None
dist_coeffs = None
undistort_map1 = None
undistort_map2 = None

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
OPEN_KERNEL_MAT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
CLOSE_KERNEL_MAT = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KERNEL, CLOSE_KERNEL))

# =========================
# PLC THREAD GLOBALS
# =========================
plc_cmd_queue = queue.Queue()
plc_thread = None
plc_thread_running = False

latest_live_pose = None
latest_live_pose_lock = threading.Lock()

# Fresh vision packet counter for PLC state 150 safety.
# This changes after Python writes X/Y/A/Stack/PushDirection to PLC.
vision_update_counter = 0

# Last calculated dynamic push information.
last_push_info = {
    "push_dir_valid": False,
    "push_app_x": 0.0,
    "push_app_y": 0.0,
    "push_travel_x": 0.0,
    "push_travel_y": 0.0,
    "push_dir_label": "INVALID",
}

# circle hard-lock tracker
locked_circle = None
locked_circle_lost_frames = 0
locked_circle_anchor = None

# debounced stack/overlap state
stack_state = False
stack_on_count = 0
stack_off_count = 0
stack_single_count = 0
last_stack_ratio = None
last_raw_stack = False
last_raw_clear = False
last_stack_reason = "INIT"

# =========================
# LOAD HOMOGRAPHY
# =========================
if USE_WORLD_CONVERSION:
    if os.path.exists(HOMOGRAPHY_FILE):
        H = np.load(HOMOGRAPHY_FILE)
        print("[INFO] Homography loaded:", HOMOGRAPHY_FILE)
    else:
        print("[WARNING] homography.npy not found. World conversion disabled.")
        USE_WORLD_CONVERSION = False
        H = None

# =========================
# LOAD CAMERA CALIBRATION
# =========================
if USE_UNDISTORT:
    if os.path.exists(CAMERA_MATRIX_FILE) and os.path.exists(DIST_COEFFS_FILE):
        camera_matrix = np.load(CAMERA_MATRIX_FILE)
        dist_coeffs = np.load(DIST_COEFFS_FILE)
        print("[INFO] Camera calibration loaded.")
    else:
        print("[WARNING] camera_matrix.npy or distortion_coeffs.npy not found. Undistort disabled.")
        USE_UNDISTORT = False

# =========================
# PLC CLIENT
# =========================
plc = None
if PLC_ENABLE:
    try:
        plc = ModbusClient(
            host=PLC_HOST,
            port=PLC_PORT,
            auto_open=False,
            auto_close=False,
            timeout=0.2
        )
    except Exception as e:
        print("[WARNING] PLC client create failed:", e)
        PLC_ENABLE = False
        plc = None

# =========================
# HELPERS
# =========================
def try_lock_camera_auto(cap):
    if not LOCK_CAMERA_AUTO:
        return
    try:
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    except Exception:
        pass
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    except Exception:
        pass
    try:
        if MANUAL_EXPOSURE is not None:
            cap.set(cv2.CAP_PROP_EXPOSURE, MANUAL_EXPOSURE)
    except Exception:
        pass
    try:
        if MANUAL_FOCUS is not None:
            cap.set(cv2.CAP_PROP_FOCUS, MANUAL_FOCUS)
    except Exception:
        pass

def init_undistort_maps(width, height):
    global undistort_map1, undistort_map2

    if not USE_UNDISTORT:
        return

    if camera_matrix is None or dist_coeffs is None:
        return

    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        dist_coeffs,
        (width, height),
        1,
        (width, height)
    )

    undistort_map1, undistort_map2 = cv2.initUndistortRectifyMap(
        camera_matrix,
        dist_coeffs,
        None,
        new_camera_matrix,
        (width, height),
        cv2.CV_16SC2
    )

def undistort_frame_if_needed(frame):
    if not USE_UNDISTORT:
        return frame

    if undistort_map1 is None or undistort_map2 is None:
        return frame

    return cv2.remap(frame, undistort_map1, undistort_map2, cv2.INTER_LINEAR)

def plc_is_open(client):
    if client is None:
        return False
    try:
        state = client.is_open
        if callable(state):
            return bool(state())
        return bool(state)
    except Exception:
        return False

def plc_open_safe():
    global plc
    if not PLC_ENABLE or plc is None:
        return False
    try:
        if not plc_is_open(plc):
            return bool(plc.open())
        return True
    except Exception as e:
        print("[PLC] open error:", e)
        return False

def plc_close_safe():
    global plc
    if plc is None:
        return
    try:
        if plc_is_open(plc):
            plc.close()
    except Exception as e:
        print("[PLC] close error:", e)

def write_register_safe(reg, value, retries=1):
    global plc
    if reg is None or plc is None:
        return True
    for _ in range(retries):
        try:
            if not plc_open_safe():
                time.sleep(0.02)
                continue
            ok = plc.write_single_register(reg, int(value))
            if ok:
                return True
        except Exception as e:
            print("[PLC] write error:", e)
        time.sleep(0.02)
    return False

def signed_to_u16(v):
    v = int(round(v))
    if v < -32768:
        v = -32768
    if v > 32767:
        v = 32767
    if v < 0:
        v = 65536 + v
    return v

def image_to_world(px, py, Hmat):
    try:
        pt = np.array([[[px, py]]], dtype=np.float32)
        world_pt = cv2.perspectiveTransform(pt, Hmat)
        wx, wy = world_pt[0][0]
        return float(wx), float(wy)
    except Exception:
        return None, None

def world_to_robot(wx, wy, T):
    p = np.array([wx, wy, 1.0], dtype=np.float64)
    r = T @ p
    return float(r[0]), float(r[1])

def normalize_rect_angle(rect):
    (_, _), (w, h), angle = rect
    if w < h:
        angle = angle + 90.0
    if angle >= 90.0:
        angle -= 180.0
    return angle

def polygon_mask(shape, polygon):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if polygon is None or len(polygon) < 3:
        mask[:] = 255
        return mask

    cv2.fillPoly(mask, [polygon.astype(np.int32)], 255)

    if ROI_EXPAND_PIXELS > 0:
        k = 2 * ROI_EXPAND_PIXELS + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)

    return mask

def compute_roi_bbox_from_mask(mask):
    pts = cv2.findNonZero(mask)
    if pts is None:
        h, w = mask.shape[:2]
        return 0, 0, w, h
    x, y, w, h = cv2.boundingRect(pts)
    return x, y, x + w, y + h

def preprocess_gray(frame, use_clahe=False):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray

def classify_shape(cnt, area, perimeter):
    if perimeter <= 0:
        return "obj", 0.0, 0.0

    circularity = 4.0 * math.pi * area / (perimeter * perimeter)
    approx = cv2.approxPolyDP(cnt, 0.03 * perimeter, True)

    x, y, w, h = cv2.boundingRect(cnt)
    rect_area = max(1, w * h)
    fill_ratio = area / rect_area
    aspect_ratio = max(w, h) / max(1, min(w, h))

    if (
        circularity >= MIN_CIRCULARITY_CIRCLE
        and len(approx) >= MIN_APPROX_POINTS_CIRCLE
        and aspect_ratio <= MAX_CIRCLE_ASPECT_RATIO
    ):
        return "circle", circularity, fill_ratio

    if len(approx) == 4 and fill_ratio > 0.55:
        return "rectangle", circularity, fill_ratio

    return "obj", circularity, fill_ratio

def build_mask(frame, roi_mask, background_gray=None):
    gray = preprocess_gray(frame, use_clahe=(background_gray is None))

    if background_gray is not None:
        diff = cv2.absdiff(gray, background_gray)
        _, mask = cv2.threshold(diff, DIFF_THRESH, 255, cv2.THRESH_BINARY)
        debug_img = diff
    else:
        edges = cv2.Canny(gray, 50, 140)
        _, mask2 = cv2.threshold(gray, ENHANCE_THRESH, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.bitwise_or(mask2, edges)
        debug_img = gray

    mask = cv2.bitwise_and(mask, roi_mask)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, OPEN_KERNEL_MAT, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, CLOSE_KERNEL_MAT, iterations=1)

    return mask, gray, debug_img

def should_keep_shape(shape_name, mode):
    if mode == "all":
        return shape_name in ["circle", "rectangle", "obj"]
    if mode == "circle":
        return shape_name == "circle"
    if mode == "rectangle":
        return shape_name == "rectangle"
    return True

def load_saved_roi_polygon():
    if not AUTO_LOAD_SAVED_ROI or ROI_FILE is None:
        return None
    if not os.path.exists(ROI_FILE):
        return None
    try:
        with open(ROI_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        pts = data.get("points", data)
        if not isinstance(pts, list) or len(pts) < 3:
            print(f"[WARNING] Saved ROI invalid: {ROI_FILE}")
            return None
        arr = np.array(pts, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            print(f"[WARNING] Saved ROI shape invalid: {ROI_FILE}")
            return None
        print(f"[INFO] Saved ROI loaded: {ROI_FILE}")
        return arr
    except Exception as e:
        print(f"[WARNING] Could not load saved ROI: {e}")
        return None


def save_roi_polygon(polygon):
    if not SAVE_ROI_AFTER_SELECTION or ROI_FILE is None:
        return
    if polygon is None or len(polygon) < 3:
        return
    try:
        pts = [[int(x), int(y)] for x, y in polygon.tolist()]
        with open(ROI_FILE, "w", encoding="utf-8") as f:
            json.dump({"points": pts}, f, indent=2)
        print(f"[INFO] ROI saved: {ROI_FILE}")
    except Exception as e:
        print(f"[WARNING] Could not save ROI: {e}")


def get_roi_polygon(cap, force_select=False):
    if not force_select:
        saved = load_saved_roi_polygon()
        if saved is not None:
            return saved

    selected = select_roi_polygon(cap)
    if isinstance(selected, np.ndarray) and len(selected) >= 3:
        save_roi_polygon(selected)
    return selected


def roi_mouse(event, x, y, flags, param):
    global roi_points
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_points.append((x, y))

def select_roi_polygon(cap):
    global roi_points
    roi_points = []

    ret, frame = cap.read()
    if not ret:
        return None

    frame = undistort_frame_if_needed(frame)

    cv2.namedWindow("Select ROI", cv2.WINDOW_NORMAL)
    cv2.startWindowThread()
    cv2.setMouseCallback("Select ROI", roi_mouse)

    while True:
        view = frame.copy()

        for p in roi_points:
            cv2.circle(view, p, 4, (0, 255, 255), -1)

        if len(roi_points) > 1:
            for i in range(len(roi_points) - 1):
                cv2.line(view, roi_points[i], roi_points[i + 1], (0, 255, 255), 2)

        if len(roi_points) >= 3:
            pts = np.array(roi_points, dtype=np.int32)
            cv2.polylines(view, [pts], True, (0, 255, 0), 2)

        cv2.putText(view, "Click only the workspace area", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(view, "ENTER finish+save | r reset | s skip(full frame) | q quit", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("Select ROI", view)
        key = cv2.waitKey(20) & 0xFF

        if key == 13 or key == 10:
            if len(roi_points) >= 3:
                cv2.destroyWindow("Select ROI")
                return np.array(roi_points, dtype=np.int32)
        elif key == ord('r'):
            roi_points = []
        elif key == ord('s'):
            cv2.destroyWindow("Select ROI")
            return None
        elif key == ord('q'):
            cv2.destroyWindow("Select ROI")
            return "QUIT"


def circle_det_from_hough(cx, cy, radius, x_offset, y_offset):
    cx = int(round(cx + x_offset))
    cy = int(round(cy + y_offset))
    radius = int(round(radius))
    x = int(cx - radius)
    y = int(cy - radius)
    w = int(radius * 2)
    h = int(radius * 2)

    area = float(math.pi * radius * radius)
    box = np.array([
        [x, y],
        [x + w, y],
        [x + w, y + h],
        [x, y + h]
    ], dtype=np.int32)

    wx, wy = None, None
    if USE_WORLD_CONVERSION and H is not None:
        wx, wy = image_to_world(cx, cy, H)

    return {
        "cnt": None,
        "x": x, "y": y, "w": w, "h": h,
        "cx": int(cx), "cy": int(cy),
        "area": area,
        "shape": "circle",
        "circularity": 1.0,
        "fill_ratio": 1.0,
        "solidity": 1.0,
        "aspect_ratio": 1.0,
        "rect_box": box,
        "angle_send": 0.0,
        "angle_text": "N/A",
        "wx": wx, "wy": wy,
        "radius": radius,
        "source": "hough"
    }

def filter_duplicate_circles(circle_dets):
    """
    Keep real close/overlapping disks, remove only near-identical Hough duplicates.

    The older duplicate filter used HOUGH_MIN_DIST * 0.85 and radius * 1.15.
    That could delete a real second disk when two disks were strongly overlapping.
    This version deletes only very near duplicates with similar radius.
    """
    if not circle_dets:
        return []

    # Stronger candidates first. Higher edge support and safer Hough param2 win.
    ordered = sorted(
        circle_dets,
        key=lambda d: (
            -float(d.get("edge_support", 0.0)),
            -float(d.get("hough_param2", 0.0)),
            d.get("cy", 0),
            d.get("cx", 0),
        )
    )

    kept = []
    for d in ordered:
        keep = True
        for k in kept:
            dist = math.hypot(d["cx"] - k["cx"], d["cy"] - k["cy"])
            rmin = min(float(d.get("radius", 0)), float(k.get("radius", 0)))
            rmax = max(float(d.get("radius", 0)), float(k.get("radius", 0)))
            radius_close = abs(float(d.get("radius", 0)) - float(k.get("radius", 0))) <= max(3.0, rmax * 0.10)

            # Duplicate only if centers are almost the same. Do NOT suppress close real disks.
            duplicate_dist = max(16.0, rmin * 0.75)
            if radius_close and dist < duplicate_dist:
                keep = False
                break

        if keep:
            kept.append(d)

    # Limit to max 2 because your task uses maximum two circular workpieces.
    kept.sort(key=lambda d: (-float(d.get("edge_support", 0.0)), d["cy"], d["cx"]))
    kept = kept[:HOUGH_MAX_CIRCLES]
    kept.sort(key=lambda d: (d["x"], d["y"]))
    return kept


def filter_circle_radius_consistency(circle_dets):
    if len(circle_dets) <= 1:
        return circle_dets

    radii = sorted(float(d.get("radius", 0)) for d in circle_dets if d.get("radius", 0) > 0)
    if not radii:
        return circle_dets

    ref_radius = float(np.median(radii))
    tol = max(4.0, ref_radius * CIRCLE_RADIUS_TOL_RATIO)

    kept = [d for d in circle_dets if abs(float(d.get("radius", 0)) - ref_radius) <= tol]
    return kept if kept else circle_dets


def circle_edge_support(edge_map, cx, cy, radius):
    """
    Estimate how much of the circle perimeter has edge support.
    A real aluminum disk has strong circular edge support; random table marks usually do not.
    """
    if edge_map is None or radius <= 0:
        return 0.0

    h, w = edge_map.shape[:2]
    hits = 0
    samples = max(24, int(CIRCLE_EDGE_SAMPLE_COUNT))

    for i in range(samples):
        a = (2.0 * math.pi * i) / samples
        x = int(round(cx + radius * math.cos(a)))
        y = int(round(cy + radius * math.sin(a)))
        if x < 1 or y < 1 or x >= w - 1 or y >= h - 1:
            continue
        # 3x3 neighborhood makes it less sensitive to one-pixel edge shifts.
        if np.max(edge_map[y-1:y+2, x-1:x+2]) > 0:
            hits += 1

    return hits / float(samples)


def detect_hough_circles(frame_crop, roi_mask_crop, x_offset, y_offset, ignore_top_now):
    """
    Multi-pass Hough detection for 2/3 stacked disks.

    No push-direction lock is used. Instead, the detector uses lower minDist,
    multiple Hough param2 levels, and a perimeter-edge support check to recover
    partially visible overlapping disks while rejecting weak false circles.
    """
    gray = preprocess_gray(frame_crop, use_clahe=True)
    gray = cv2.bitwise_and(gray, gray, mask=roi_mask_crop)
    gray = cv2.medianBlur(gray, 5)

    edge_map = cv2.Canny(gray, 50, 150)
    edge_map = cv2.bitwise_and(edge_map, edge_map, mask=roi_mask_crop)

    detections = []

    for param2 in HOUGH_PARAM2_VALUES:
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=HOUGH_DP,
            minDist=HOUGH_MIN_DIST,
            param1=HOUGH_PARAM1,
            param2=param2,
            minRadius=HOUGH_MIN_RADIUS,
            maxRadius=HOUGH_MAX_RADIUS
        )

        if circles is None:
            continue

        for c in np.round(circles[0, :]).astype(np.int32):
            cx_local, cy_local, radius = int(c[0]), int(c[1]), int(c[2])

            if radius <= 0:
                continue

            cx = cx_local + x_offset
            cy = cy_local + y_offset

            if ignore_top_now and cy < FORBIDDEN_TOP_Y:
                continue

            if cx <= BORDER_MARGIN or cy <= BORDER_MARGIN or cx >= (FRAME_WIDTH - BORDER_MARGIN) or cy >= (FRAME_HEIGHT - BORDER_MARGIN):
                continue

            # Center must be inside ROI.
            if roi_mask_crop[max(0, cy_local - 1):min(roi_mask_crop.shape[0], cy_local + 2),
                             max(0, cx_local - 1):min(roi_mask_crop.shape[1], cx_local + 2)].size == 0:
                continue

            if roi_mask_crop[int(np.clip(cy_local, 0, roi_mask_crop.shape[0] - 1)),
                             int(np.clip(cx_local, 0, roi_mask_crop.shape[1] - 1))] == 0:
                continue

            support = circle_edge_support(edge_map, cx_local, cy_local, radius)

            # Strong pass can accept slightly weaker circles; weak passes need some edge support.
            if param2 <= 18 and support < CIRCLE_EDGE_SUPPORT_MIN:
                continue

            det = circle_det_from_hough(cx_local, cy_local, radius, x_offset, y_offset)
            det["edge_support"] = float(support)
            det["hough_param2"] = int(param2)
            detections.append(det)

        detections = filter_duplicate_circles(detections)
        detections = filter_circle_radius_consistency(detections)

        # If we already have 2 good circles, stop.
        # Your task uses maximum two disks, so do not allow a weak third false circle.
        if len(detections) >= HOUGH_MAX_CIRCLES:
            break
        if len(detections) >= 2 and param2 <= 18:
            break

    detections = filter_duplicate_circles(detections)
    detections = filter_circle_radius_consistency(detections)
    detections.sort(key=lambda d: (d["x"], d["y"]))
    return detections

def circle_distance(a, b):
    if a is None or b is None:
        return 1e9
    return math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])


def circle_pair_ratio(a, b):
    """
    Return center distance divided by combined radius.
    Smaller value = stronger overlap.
    1.0 means the detected circle borders are approximately touching.
    """
    if a is None or b is None:
        return None

    r1 = float(a.get("radius", 0))
    r2 = float(b.get("radius", 0))
    if r1 <= 0 or r2 <= 0:
        return None

    dx = float(a["cx"]) - float(b["cx"])
    dy = float(a["cy"]) - float(b["cy"])
    center_dist = math.hypot(dx, dy)
    radius_sum = r1 + r2

    if radius_sum <= 0:
        return None

    return center_dist / radius_sum


def circles_overlap_or_touch(a, b):
    """
    Raw stacked/overlap test for two Hough circle detections.
    This is used for labeling and top-disk selection.
    The final PLC stack signal is debounced later.
    """
    ratio = circle_pair_ratio(a, b)
    if ratio is None:
        return False
    return ratio <= STACK_OVERLAP_DIST_FACTOR


def are_circles_stacked(a, b):
    """
    Used for selecting/labeling the stacked top disk.
    Keep the old vertical-stack rule, but also allow side-offset overlap.
    """
    ra = float(a.get("radius", 0))
    rb = float(b.get("radius", 0))
    if ra <= 0 or rb <= 0:
        return False

    x_tol = max(10.0, min(ra, rb) * STACKED_X_TOL_RATIO)
    y_gap = abs(float(a["cy"]) - float(b["cy"]))
    vertical_stack = (
        abs(float(a["cx"]) - float(b["cx"])) <= x_tol
        and y_gap <= max(14.0, (ra + rb) * STACKED_Y_GAP_RATIO)
    )

    return vertical_stack or circles_overlap_or_touch(a, b)


def remove_far_false_second_circle(circle_detections):
    """
    If Hough reports exactly two circles but they are very far apart,
    the second one is usually a false circle from the gripper/fixture/table.

    Keep only the circle closest to the current locked object if available.
    If no lock exists yet, keep the stronger circle by edge support.
    This makes Objects/Stack/PushDir stable when only one real disk is present.
    """
    global locked_circle_anchor

    if len(circle_detections) != 2:
        return circle_detections

    ratio = circle_pair_ratio(circle_detections[0], circle_detections[1])
    if ratio is None or ratio <= FAR_FALSE_PAIR_REJECT_RATIO:
        return circle_detections

    a, b = circle_detections[0], circle_detections[1]

    if locked_circle_anchor is not None:
        keep = a if circle_distance(a, locked_circle_anchor) <= circle_distance(b, locked_circle_anchor) else b
    else:
        keep = max(
            circle_detections,
            key=lambda d: (
                float(d.get("edge_support", 0.0)),
                float(d.get("hough_param2", 0.0)),
                float(d.get("area", 0.0)),
            )
        )

    keep = keep.copy()
    keep["far_pair_removed"] = True
    keep["far_pair_ratio"] = float(ratio)
    return [keep]


def compute_stack_raw_status(circle_detections):
    """
    Scene-level stack test from Hough circles.

    Returns:
        raw_stack : True when two detected circles are strongly overlapping.
        raw_clear : True when two detected circles are clearly separated.
        best_ratio : smallest center-distance / radius-sum ratio.
        reason : short text for debugging.

    Important: when fewer than two circles are detected, this function returns UNKNOWN,
    not CLEAR. This is intentional because in real stacked/overlapping cases Hough
    often loses one of the two circles for some frames.
    """
    if len(circle_detections) < 2:
        return False, False, None, "ONE_OR_NONE"

    best_ratio = None
    for i in range(len(circle_detections)):
        for j in range(i + 1, len(circle_detections)):
            ratio = circle_pair_ratio(circle_detections[i], circle_detections[j])
            if ratio is None:
                continue
            if best_ratio is None or ratio < best_ratio:
                best_ratio = ratio

    if best_ratio is None:
        return False, False, None, "NO_RATIO"

    if best_ratio <= STACK_OVERLAP_ON_FACTOR:
        return True, False, best_ratio, "PAIR_STACK"

    if best_ratio >= STACK_OVERLAP_OFF_FACTOR:
        return False, True, best_ratio, "PAIR_CLEAR"

    return False, False, best_ratio, "AMBIGUOUS"


def update_stable_stack_state(circle_detections):
    """
    Robust stack decision for PLC.

    Why this is better:
    - Stack becomes TRUE only after several frames of strong pair overlap.
    - Stack becomes FALSE only after several frames of clear separation.
    - If Hough temporarily detects only one circle while Stack is TRUE, the code HOLDS
      Stack=YES for STACK_SINGLE_CLEAR_FRAMES instead of flickering to NO.
    """
    global stack_state, stack_on_count, stack_off_count, stack_single_count
    global last_stack_ratio, last_raw_stack, last_raw_clear, last_stack_reason

    raw_stack, raw_clear, best_ratio, reason = compute_stack_raw_status(circle_detections)

    last_stack_ratio = best_ratio
    last_raw_stack = raw_stack
    last_raw_clear = raw_clear
    last_stack_reason = reason

    if raw_stack:
        stack_on_count += 1
        stack_off_count = 0
        stack_single_count = 0
        if stack_on_count >= STACK_ON_CONFIRM_FRAMES:
            stack_state = True

    elif raw_clear:
        stack_off_count += 1
        stack_on_count = 0
        stack_single_count = 0
        if stack_off_count >= STACK_OFF_CONFIRM_FRAMES:
            stack_state = False

    else:
        # UNKNOWN/AMBIGUOUS zone. Do not switch immediately.
        stack_on_count = max(0, stack_on_count - 1)
        stack_off_count = max(0, stack_off_count - 1)

        if len(circle_detections) < 2 and stack_state:
            # Hough lost one circle but the last stable decision was stacked.
            # Hold YES for a while because overlap/occlusion often causes this.
            stack_single_count += 1
            last_stack_reason = "HOLD_SINGLE"
            if stack_single_count >= STACK_SINGLE_CLEAR_FRAMES:
                stack_state = False
                stack_single_count = 0
                last_stack_reason = "SINGLE_CLEAR"
        elif len(circle_detections) >= 2:
            stack_single_count = 0

    return stack_state, raw_stack, raw_clear, best_ratio


def compute_stacked_scene(circle_detections):
    """
    Backward-compatible function name.
    Returns the debounced stable stack state.
    """
    state, _, _, _ = update_stable_stack_state(circle_detections)
    return state


def reset_stack_state():
    global stack_state, stack_on_count, stack_off_count, stack_single_count
    global last_stack_ratio, last_raw_stack, last_raw_clear, last_stack_reason

    stack_state = False
    stack_on_count = 0
    stack_off_count = 0
    stack_single_count = 0
    last_stack_ratio = None
    last_raw_stack = False
    last_raw_clear = True
    last_stack_reason = "RESET"


# Backward-compatible name used later in the main loop.
def scene_has_stacked_circles(circle_detections):
    return compute_stacked_scene(circle_detections)


def make_invalid_push_info(reason="INVALID"):
    return {
        "push_dir_valid": False,
        "push_app_x": 0.0,
        "push_app_y": 0.0,
        "push_travel_x": 0.0,
        "push_travel_y": 0.0,
        "push_dir_label": reason,
    }


def approach_distance_for_direction(label):
    """
    Return the approach distance for the selected push direction.
    This allows -X to start farther outside the disk without changing +X.
    """
    if label == "+X":
        return PUSH_APPROACH_DIST_X_POS_MM
    if label == "-X":
        return PUSH_APPROACH_DIST_X_NEG_MM
    if label == "+Y":
        return PUSH_APPROACH_DIST_Y_POS_MM
    if label == "-Y":
        return PUSH_APPROACH_DIST_Y_NEG_MM
    return PUSH_APPROACH_DIST_X_POS_MM


def find_best_circle_pair(circle_detections):
    """Return the closest/most-overlapping circle pair by ratio."""
    if len(circle_detections) < 2:
        return None, None, None

    best_a = None
    best_b = None
    best_ratio = None

    for i in range(len(circle_detections)):
        for j in range(i + 1, len(circle_detections)):
            ratio = circle_pair_ratio(circle_detections[i], circle_detections[j])
            if ratio is None:
                continue
            if best_ratio is None or ratio < best_ratio:
                best_ratio = ratio
                best_a = circle_detections[i]
                best_b = circle_detections[j]

    return best_a, best_b, best_ratio


def compute_dynamic_push_info(circle_detections, is_stacked_scene):
    """
    Calculate one of four push directions from the detected overlapping circle pair.

    Rule:
      support/lower disk center -> physically top disk center gives the separation vector.
      Push the top disk away from the support disk.

    Output values are in robot/world mm and later sent to PLC as signed mm*10.
    """
    global last_push_info

    if not is_stacked_scene:
        info = make_invalid_push_info("NO_STACK")
        last_push_info = info
        return info

    a, b, ratio = find_best_circle_pair(circle_detections)
    if a is None or b is None or ratio is None:
        # Stacked state may be held while Hough temporarily sees only one circle.
        # For safety, do not invent a new direction.
        return make_invalid_push_info("NO_PAIR")

    # Only calculate a push direction from a believable overlapping/touching pair.
    if ratio > STACK_OVERLAP_OFF_FACTOR:
        return make_invalid_push_info("PAIR_CLEAR")

    # Existing project convention:
    # physically top disk is usually the lower image circle in stacked/overlapped cases.
    top_disk = choose_stack_top_from_cluster([a, b])
    if top_disk is None:
        return make_invalid_push_info("NO_TOP")

    support_disk = b if top_disk is a else a

    top_x, top_y, _, top_mode = object_pose_for_send(top_disk)
    sup_x, sup_y, _, sup_mode = object_pose_for_send(support_disk)

    # Dynamic push offsets must be in the same robot/world coordinate units used by PLC.
    if top_mode == "pixel" or sup_mode == "pixel":
        return make_invalid_push_info("NO_WORLD")

    dx = top_x - sup_x
    dy = top_y - sup_y
    length = math.hypot(dx, dy)

    if length < PUSH_MIN_VECTOR_MM:
        return make_invalid_push_info("SMALL_VEC")

    # Four-direction push: choose the dominant robot axis.
    if abs(dx) >= abs(dy):
        dir_x = 1.0 if dx >= 0 else -1.0
        dir_y = 0.0
    else:
        dir_x = 0.0
        dir_y = 1.0 if dy >= 0 else -1.0

    # Reverse direction if the real robot pushes opposite to the vision decision.
    # This keeps the PLC code unchanged.
    if PUSH_REVERSE_DIRECTION:
        dir_x = -dir_x
        dir_y = -dir_y

    if abs(dir_x) > 0.5:
        label = "+X" if dir_x > 0 else "-X"
    else:
        label = "+Y" if dir_y > 0 else "-Y"

    approach_dist = approach_distance_for_direction(label)

    info = {
        "push_dir_valid": True,
        "push_app_x": -dir_x * approach_dist,
        "push_app_y": -dir_y * approach_dist,
        "push_travel_x": dir_x * PUSH_TRAVEL_DIST_MM,
        "push_travel_y": dir_y * PUSH_TRAVEL_DIST_MM,
        "push_dir_label": label,
        "push_approach_dist": approach_dist,
    }

    last_push_info = info
    return info



def find_support_circle_for_selected(circle_detections, selected_det):
    """
    Find the actual Hough circle closest to the selected/smoothed object,
    then return the nearest other circle as support disk.

    This is important because the PLC pushes around ObjX/ObjY from the
    selected object. Push direction must be calculated from the same selected
    object, not from a separately guessed top disk.
    """
    if selected_det is None or len(circle_detections) < 2:
        return None, None, None

    # Find the Hough detection that represents the selected object.
    selected_source = None
    selected_dist = None
    for d in circle_detections:
        dist = math.hypot(float(d["cx"]) - float(selected_det["cx"]),
                          float(d["cy"]) - float(selected_det["cy"]))
        if selected_dist is None or dist < selected_dist:
            selected_dist = dist
            selected_source = d

    if selected_source is None:
        return None, None, None

    # The support disk is the nearest other circle to the selected circle.
    support = None
    support_dist = None
    for d in circle_detections:
        if d is selected_source:
            continue
        dist = math.hypot(float(d["cx"]) - float(selected_source["cx"]),
                          float(d["cy"]) - float(selected_source["cy"]))
        if support_dist is None or dist < support_dist:
            support_dist = dist
            support = d

    if support is None:
        return selected_source, None, None

    ratio = circle_pair_ratio(selected_source, support)
    return selected_source, support, ratio


def compute_dynamic_push_info_for_selected(circle_detections, is_stacked_scene, selected_det):
    """
    Dynamic push direction tied to the same selected object that is sent to PLC.

    Old problem:
        ObjX/ObjY came from the locked/selected disk, but push direction could
        be calculated from a different guessed disk pair/top disk. Then the
        robot could approach from the wrong side.

    New rule:
        selected disk = the disk sent to PLC as ObjX/ObjY
        support disk  = nearest other circle
        push vector   = selected disk - support disk

    Then the vector is reduced to one of four robot-axis directions: +X, -X, +Y, -Y.
    """
    global last_push_info

    if selected_det is None:
        info = make_invalid_push_info("NO_SELECTED")
        last_push_info = info
        return info

    if not is_stacked_scene:
        info = make_invalid_push_info("NO_STACK")
        last_push_info = info
        return info

    selected_source, support_disk, ratio = find_support_circle_for_selected(circle_detections, selected_det)

    if selected_source is None or support_disk is None or ratio is None:
        # If stacked is only being held because one circle disappeared,
        # do not invent a new direction. PLC should wait/stop safely.
        info = make_invalid_push_info("NO_PAIR")
        last_push_info = info
        return info

    if ratio > STACK_OVERLAP_OFF_FACTOR:
        info = make_invalid_push_info("PAIR_CLEAR")
        last_push_info = info
        return info

    sel_x, sel_y, _, sel_mode = object_pose_for_send(selected_det)
    sup_x, sup_y, _, sup_mode = object_pose_for_send(support_disk)

    if sel_mode == "pixel" or sup_mode == "pixel":
        info = make_invalid_push_info("NO_WORLD")
        last_push_info = info
        return info

    dx = sel_x - sup_x
    dy = sel_y - sup_y
    length = math.hypot(dx, dy)

    if length < PUSH_MIN_VECTOR_MM:
        info = make_invalid_push_info("SMALL_VEC")
        last_push_info = info
        return info

    # Choose one of four robot-axis directions.
    if abs(dx) >= abs(dy):
        dir_x = 1.0 if dx >= 0 else -1.0
        dir_y = 0.0
    else:
        dir_x = 0.0
        dir_y = 1.0 if dy >= 0 else -1.0

    # Keep this global setting available for your real robot direction convention.
    if PUSH_REVERSE_DIRECTION:
        dir_x = -dir_x
        dir_y = -dir_y

    if abs(dir_x) > 0.5:
        label = "+X" if dir_x > 0 else "-X"
    else:
        label = "+Y" if dir_y > 0 else "-Y"

    approach_dist = approach_distance_for_direction(label)

    info = {
        "push_dir_valid": True,
        "push_app_x": -dir_x * approach_dist,
        "push_app_y": -dir_y * approach_dist,
        "push_travel_x": dir_x * PUSH_TRAVEL_DIST_MM,
        "push_travel_y": dir_y * PUSH_TRAVEL_DIST_MM,
        "push_dir_label": label,
        "push_approach_dist": approach_dist,
    }

    last_push_info = info
    return info

def apply_push_info_to_detection(det, push_info):
    if det is None:
        return

    det["push_dir_valid"] = bool(push_info.get("push_dir_valid", False))
    det["push_app_x"] = float(push_info.get("push_app_x", 0.0))
    det["push_app_y"] = float(push_info.get("push_app_y", 0.0))
    det["push_travel_x"] = float(push_info.get("push_travel_x", 0.0))
    det["push_travel_y"] = float(push_info.get("push_travel_y", 0.0))
    det["push_dir_label"] = str(push_info.get("push_dir_label", "INVALID"))


def choose_stack_top_from_cluster(circle_detections):
    if not circle_detections:
        return None
    if len(circle_detections) == 1:
        return circle_detections[0]

    # build the largest vertically-stacked cluster
    best_cluster = None
    best_cluster_top_y = None
    for seed in circle_detections:
        cluster = [d for d in circle_detections if are_circles_stacked(seed, d)]
        if len(cluster) >= 2:
            cluster.sort(key=lambda d: (d["cy"], -d["area"]))
            top_y = cluster[0]["cy"]
            if best_cluster is None or len(cluster) > len(best_cluster) or (len(cluster) == len(best_cluster) and top_y < best_cluster_top_y):
                best_cluster = cluster
                best_cluster_top_y = top_y

    # For a stacked pair, the physically top disk is the one lower in the image
    # because it occludes part of the upper image disk in this camera view.
    if best_cluster:
        return max(best_cluster, key=lambda d: (d["cy"], d["area"]))

    # Fallback when there is no stacked pair: choose the lower image circle
    return max(circle_detections, key=lambda d: (d["cy"], d["area"]))

def choose_initial_circle_lock(circle_detections):
    if not circle_detections:
        return None

    if STACKED_CIRCLE_POLICY == "image_top":
        return min(circle_detections, key=lambda d: (d["cy"], -d["area"]))
    if STACKED_CIRCLE_POLICY == "image_bottom":
        return max(circle_detections, key=lambda d: (d["cy"], -d["area"]))

    # default: physically top disk in a stacked pair
    return choose_stack_top_from_cluster(circle_detections)

def build_circle_role_map(circle_detections, selected_det=None):
    role_map = {}
    if not circle_detections:
        return role_map

    ordered = sorted(circle_detections, key=lambda d: (d["cy"], d["cx"]))
    if len(ordered) >= 1:
        role_map[id(ordered[0])] = "IMG_TOP"
    if len(ordered) >= 2:
        role_map[id(ordered[-1])] = "IMG_BOTTOM"

    stack_top = choose_stack_top_from_cluster(circle_detections)
    if stack_top is not None:
        role_map[id(stack_top)] = "STACK_TOP"

    if selected_det is not None:
        existing = role_map.get(id(selected_det))
        if existing:
            role_map[id(selected_det)] = existing + "+SELECTED"
        else:
            role_map[id(selected_det)] = "SELECTED"

    return role_map

def smooth_locked_circle(anchor, det):
    if anchor is None:
        return det.copy()

    out = det.copy()
    out["cx"] = int(round((1.0 - LOCKED_CENTER_ALPHA) * anchor["cx"] + LOCKED_CENTER_ALPHA * det["cx"]))
    out["cy"] = int(round((1.0 - LOCKED_CENTER_ALPHA) * anchor["cy"] + LOCKED_CENTER_ALPHA * det["cy"]))
    if anchor.get("wx") is not None and det.get("wx") is not None:
        out["wx"] = (1.0 - LOCKED_CENTER_ALPHA) * anchor["wx"] + LOCKED_CENTER_ALPHA * det["wx"]
    if anchor.get("wy") is not None and det.get("wy") is not None:
        out["wy"] = (1.0 - LOCKED_CENTER_ALPHA) * anchor["wy"] + LOCKED_CENTER_ALPHA * det["wy"]
    if anchor.get("radius") is not None and det.get("radius") is not None:
        out["radius"] = int(round((1.0 - LOCKED_CENTER_ALPHA) * anchor["radius"] + LOCKED_CENTER_ALPHA * det["radius"]))
        r = out["radius"]
        out["x"] = int(out["cx"] - r)
        out["y"] = int(out["cy"] - r)
        out["w"] = int(r * 2)
        out["h"] = int(r * 2)
        out["rect_box"] = np.array([
            [out["x"], out["y"]],
            [out["x"] + out["w"], out["y"]],
            [out["x"] + out["w"], out["y"] + out["h"]],
            [out["x"], out["y"] + out["h"]]
        ], dtype=np.int32)
    return out


def select_locked_circle(circle_detections):
    global locked_circle, locked_circle_lost_frames, locked_circle_anchor

    if not circle_detections:
        locked_circle_lost_frames += 1
        if locked_circle_lost_frames > CIRCLE_LOCK_LOST_FRAMES:
            locked_circle = None
            locked_circle_anchor = None
        return None

    if locked_circle_anchor is None:
        locked_circle = choose_initial_circle_lock(circle_detections)
        locked_circle_anchor = locked_circle.copy() if locked_circle is not None else None
        locked_circle_lost_frames = 0
        return locked_circle

    candidates = []
    for d in circle_detections:
        dist = circle_distance(d, locked_circle_anchor)
        if dist <= CIRCLE_LOCK_MAX_DIST:
            y_bias = d["cy"] if STACKED_CIRCLE_POLICY == "bottom" else -d["cy"]
            candidates.append((dist, y_bias, -d["area"], d))

    if candidates:
        if STACKED_CIRCLE_POLICY == "top":
            # strong topmost preference inside the lock window
            candidates.sort(key=lambda item: (item[3]["cy"], item[0], item[2]))
        elif STACKED_CIRCLE_POLICY == "bottom":
            candidates.sort(key=lambda item: (-item[3]["cy"], item[0], item[2]))
        else:
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))

        nearest = candidates[0][3]

        if STACKED_CIRCLE_POLICY == "top":
            top_candidates = [c for c in candidates if abs(c[3]["cy"] - nearest["cy"]) <= CIRCLE_MATCH_TOP_BIAS_PX]
            if top_candidates:
                top_candidates.sort(key=lambda item: (item[3]["cy"], item[0], item[2]))
                nearest = top_candidates[0][3]
        elif STACKED_CIRCLE_POLICY == "bottom":
            bottom_candidates = [c for c in candidates if abs(c[3]["cy"] - nearest["cy"]) <= CIRCLE_MATCH_TOP_BIAS_PX]
            if bottom_candidates:
                bottom_candidates.sort(key=lambda item: (-item[3]["cy"], item[0], item[2]))
                nearest = bottom_candidates[0][3]

        locked_circle = nearest
        locked_circle_anchor = smooth_locked_circle(locked_circle_anchor, nearest)
        locked_circle_lost_frames = 0
        return locked_circle_anchor

    locked_circle_lost_frames += 1
    if locked_circle_lost_frames > CIRCLE_LOCK_LOST_FRAMES:
        locked_circle = choose_initial_circle_lock(circle_detections)
        locked_circle_anchor = locked_circle.copy() if locked_circle is not None else None
        locked_circle_lost_frames = 0
        return locked_circle_anchor

    return None

def object_pose_for_send(det):
    if USE_WORLD_CONVERSION and det["wx"] is not None and det["wy"] is not None:
        if USE_WORLD_TO_ROBOT:
            rx, ry = world_to_robot(det["wx"], det["wy"], T_WORLD2ROBOT)
            return rx, ry, det["angle_send"], "robot-mm"
        return det["wx"], det["wy"], det["angle_send"], "world-mm"
    return det["cx"], det["cy"], det["angle_send"], "pixel"

def same_detection(a, b):
    if a is None or b is None:
        return False
    if a["shape"] != b["shape"]:
        return False

    dist_thresh = CIRCLE_SAME_DIST_PX if a["shape"] == "circle" else 12

    if math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) > dist_thresh:
        return False
    if abs(a["angle_send"] - b["angle_send"]) > 12:
        return False
    return True

def significantly_different_pose(p1, p2):
    if p1 is None or p2 is None:
        return True
    x1, y1, a1, _ = p1
    x2, y2, a2, _ = p2
    return (abs(x1 - x2) > 4) or (abs(y1 - y2) > 4) or (abs(a1 - a2) > 5)

def make_smoothed_best(det, hist):
    if det is None or len(hist) == 0:
        return det

    out = det.copy()
    out["cx"] = int(round(sum(h["cx"] for h in hist) / len(hist)))
    out["cy"] = int(round(sum(h["cy"] for h in hist) / len(hist)))

    valid_wx = [h["wx"] for h in hist if h["wx"] is not None]
    valid_wy = [h["wy"] for h in hist if h["wy"] is not None]

    if len(valid_wx) == len(hist) and len(valid_wy) == len(hist):
        out["wx"] = float(sum(valid_wx) / len(valid_wx))
        out["wy"] = float(sum(valid_wy) / len(valid_wy))

    if out["shape"] == "circle":
        out["angle_send"] = 0.0
        out["angle_text"] = "N/A"
        valid_r = [h.get("radius") for h in hist if h.get("radius") is not None]
        if valid_r and len(valid_r) == len(hist):
            out["radius"] = int(round(sum(valid_r) / len(valid_r)))
            out["x"] = int(out["cx"] - out["radius"])
            out["y"] = int(out["cy"] - out["radius"])
            out["w"] = int(out["radius"] * 2)
            out["h"] = int(out["radius"] * 2)
            out["rect_box"] = np.array([
                [out["x"], out["y"]],
                [out["x"] + out["w"], out["y"]],
                [out["x"] + out["w"], out["y"] + out["h"]],
                [out["x"], out["y"] + out["h"]]
            ], dtype=np.int32)

    return out

def write_live_pose_to_plc(det, force_trigger_low=False):
    global vision_update_counter

    if not PLC_ENABLE or plc is None or det is None:
        return False

    x_send, y_send, a_send, coord_mode = object_pose_for_send(det)

    if coord_mode in ["robot-mm", "world-mm"]:
        x_reg = signed_to_u16(x_send * XY_SCALE_WORLD)
        y_reg = signed_to_u16(y_send * XY_SCALE_WORLD)
    else:
        x_reg = signed_to_u16(x_send * XY_SCALE_PIXEL)
        y_reg = signed_to_u16(y_send * XY_SCALE_PIXEL)

    a_reg = signed_to_u16(a_send * ANGLE_SCALE)

    # Stack flag for PLC decision:
    # 0    = single/separated object -> pick
    # 3000 = stacked/overlapping -> push first
    is_stacked = bool(det.get("is_stacked", False))
    stack_reg = STACKED_VALUE if is_stacked else 0

    # Dynamic push direction from Python:
    # valid = 3000 means PLC may use these offsets.
    push_valid = bool(det.get("push_dir_valid", False))
    push_valid_reg = PUSH_DIR_VALID_VALUE if push_valid else 0

    push_app_x_reg = signed_to_u16(float(det.get("push_app_x", 0.0)) * XY_SCALE_WORLD)
    push_app_y_reg = signed_to_u16(float(det.get("push_app_y", 0.0)) * XY_SCALE_WORLD)
    push_travel_x_reg = signed_to_u16(float(det.get("push_travel_x", 0.0)) * XY_SCALE_WORLD)
    push_travel_y_reg = signed_to_u16(float(det.get("push_travel_y", 0.0)) * XY_SCALE_WORLD)

    # Important for PLC safety:
    # Increase update counter only after preparing one full fresh vision packet.
    vision_update_counter = (vision_update_counter + 1) % UPDATE_COUNTER_MAX
    if vision_update_counter == 0:
        vision_update_counter = 1

    ok_stack = True
    if REG_STACKED is not None:
        ok_stack = write_register_safe(REG_STACKED, stack_reg)

    ok_x = write_register_safe(REG_X, x_reg)
    ok_y = write_register_safe(REG_Y, y_reg)

    ok_a = True
    if REG_A is not None:
        ok_a = write_register_safe(REG_A, a_reg)

    ok_push_app_x = write_register_safe(REG_PUSH_APP_X, push_app_x_reg)
    ok_push_app_y = write_register_safe(REG_PUSH_APP_Y, push_app_y_reg)
    ok_push_travel_x = write_register_safe(REG_PUSH_TRAVEL_X, push_travel_x_reg)
    ok_push_travel_y = write_register_safe(REG_PUSH_TRAVEL_Y, push_travel_y_reg)
    ok_push_valid = write_register_safe(REG_PUSH_DIR_VALID, push_valid_reg)

    # Write update counter LAST so PLC knows X/Y/A/Stack/PushDir are already refreshed.
    ok_update = write_register_safe(REG_UPDATE, vision_update_counter)

    ok_trig = True
    if force_trigger_low and REG_TRIGGER is not None:
        ok_trig = write_register_safe(REG_TRIGGER, 0)

    return (
        ok_stack and ok_x and ok_y and ok_a and
        ok_push_app_x and ok_push_app_y and
        ok_push_travel_x and ok_push_travel_y and ok_push_valid and
        ok_update and ok_trig
    )

def pulse_trigger_to_plc():
    if not PLC_ENABLE or plc is None or REG_TRIGGER is None:
        return False

    ok0 = write_register_safe(REG_TRIGGER, 0)
    time.sleep(TRIG_PRE_DELAY)

    ok1 = write_register_safe(REG_TRIGGER, TRIGGER_VALUE)
    time.sleep(TRIG_ON_TIME)

    ok2 = write_register_safe(REG_TRIGGER, 0)
    time.sleep(TRIG_POST_DELAY)

    return ok0 and ok1 and ok2

def pulse_home_to_plc():
    if not PLC_ENABLE or plc is None or REG_HOME is None:
        return False

    ok0 = write_register_safe(REG_HOME, 0)
    time.sleep(TRIG_PRE_DELAY)

    ok1 = write_register_safe(REG_HOME, HOME_TRIGGER_VALUE)
    time.sleep(TRIG_ON_TIME)

    ok2 = write_register_safe(REG_HOME, 0)
    time.sleep(TRIG_POST_DELAY)

    return ok0 and ok1 and ok2

# =========================
# PLC THREAD FUNCTIONS
# =========================
def plc_worker():
    global plc_thread_running, latest_live_pose

    while plc_thread_running:
        try:
            live_pose_to_send = None
            with latest_live_pose_lock:
                if latest_live_pose is not None:
                    live_pose_to_send = latest_live_pose
                    latest_live_pose = None

            if live_pose_to_send is not None:
                try:
                    write_live_pose_to_plc(live_pose_to_send)
                except Exception as e:
                    print("[PLC THREAD] live pose error:", e)

            try:
                cmd = plc_cmd_queue.get(timeout=0.02)
            except queue.Empty:
                time.sleep(0.002)
                continue

            if cmd["type"] == "trigger":
                det = cmd.get("det", None)
                if det is not None:
                    write_live_pose_to_plc(det, force_trigger_low=True)
                ok = pulse_trigger_to_plc()
                if ok and det is not None:
                    pose_now = object_pose_for_send(det)
                    stack_text = "STACKED" if det.get("is_stacked", False) else "SINGLE"
                    push_text = det.get("push_dir_label", "INVALID")
                    print(f"[PLC THREAD] trigger pulse sent for X:{pose_now[0]:.1f} Y:{pose_now[1]:.1f} A:{pose_now[2]:.1f} ({pose_now[3]}) {stack_text} PushDir:{push_text}")
                elif not ok:
                    print("[PLC THREAD] trigger pulse failed.")

            elif cmd["type"] == "home":
                ok = pulse_home_to_plc()
                if ok:
                    print("[PLC THREAD] HOME pulse sent.")
                else:
                    print("[PLC THREAD] HOME pulse failed.")

            elif cmd["type"] == "stop":
                break

        except Exception as e:
            print("[PLC THREAD] worker error:", e)
            time.sleep(0.05)

def start_plc_thread():
    global plc_thread, plc_thread_running
    if not PLC_ENABLE:
        return

    plc_thread_running = True
    plc_thread = threading.Thread(target=plc_worker, daemon=True)
    plc_thread.start()

def stop_plc_thread():
    global plc_thread_running, plc_thread
    plc_thread_running = False

    try:
        plc_cmd_queue.put_nowait({"type": "stop"})
    except Exception:
        pass

    if plc_thread is not None:
        plc_thread.join(timeout=1.0)
        plc_thread = None

def request_live_pose(det):
    global latest_live_pose
    if not PLC_ENABLE or det is None:
        return

    with latest_live_pose_lock:
        latest_live_pose = copy.deepcopy(det)

def request_trigger(det):
    if not PLC_ENABLE or det is None:
        return
    try:
        plc_cmd_queue.put_nowait({
            "type": "trigger",
            "det": copy.deepcopy(det)
        })
    except queue.Full:
        print("[PLC THREAD] trigger queue full, skipped")

def request_home():
    if not PLC_ENABLE:
        return
    try:
        plc_cmd_queue.put_nowait({"type": "home"})
    except queue.Full:
        print("[PLC THREAD] home queue full, skipped")

if PLC_ENABLE:
    start_plc_thread()

# =========================
# MAIN
# =========================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass

try:
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
except Exception:
    pass

try_lock_camera_auto(cap)

if not cap.isOpened():
    print("[ERROR] Cannot open camera.")
    stop_plc_thread()
    raise SystemExit

init_undistort_maps(FRAME_WIDTH, FRAME_HEIGHT)

cv2.namedWindow("2D Object Detection", cv2.WINDOW_NORMAL)
cv2.startWindowThread()

print("ROI: saved ROI will be loaded automatically if roi_points.json exists.")
print("Keys after start:")
print("  1 = circles only")
print("  2 = rectangles only")
print("  3 = all objects")
print("  b = capture empty background")
print("  c = clear background")
print("  p = toggle AUTO pick trigger ON/OFF")
print("  t = send one MANUAL trigger pulse now")
print("  h = send one MANUAL home pulse")
print("  r = reselect ROI and save it")
print("  q = quit")

roi_polygon = get_roi_polygon(cap)
if isinstance(roi_polygon, str) and roi_polygon == "QUIT":
    cap.release()
    stop_plc_thread()
    raise SystemExit

stable_count = 0
prev_best = None
last_sent_pose = None
last_send_time = 0.0
last_live_update_time = 0.0
last_trigger_time = 0.0

no_object_count = 0
home_sent_while_blind = False
waiting_after_home = False
last_home_time = 0.0
ignore_top_until = 0.0

best_pose_history = deque(maxlen=SMOOTH_WINDOW)

roi_mask = polygon_mask((FRAME_HEIGHT, FRAME_WIDTH, 3), roi_polygon)
x1, y1, x2, y2 = compute_roi_bbox_from_mask(roi_mask)
roi_bbox = (x1, y1, x2, y2)
roi_mask_crop = roi_mask[y1:y2, x1:x2]

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Camera frame failed.")
        break

    frame = undistort_frame_if_needed(frame)

    now = time.time()
    ignore_top_now = now < ignore_top_until

    x1, y1, x2, y2 = roi_bbox
    frame_crop = frame[y1:y2, x1:x2]

    display = frame.copy()
    mask, gray, debug_img = build_mask(frame_crop, roi_mask_crop, background_gray)

    if roi_polygon is not None and len(roi_polygon) >= 3:
        cv2.polylines(display, [roi_polygon], True, (255, 255, 0), 2)

    if ignore_top_now:
        cv2.line(display, (0, FORBIDDEN_TOP_Y), (frame.shape[1], FORBIDDEN_TOP_Y), (0, 0, 255), 2)

    # Lighter CPU path: in circle-only mode, final detections come from Hough,
    # so skip the expensive contour classification loop completely.
    if DETECT_MODE != "circle":
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        contours = []
    roi_offset = np.array([[[x1, y1]]], dtype=np.int32)

    detections = []
    contour_detections = []
    hough_circle_detections = []

    if DETECT_MODE in ["circle", "all"] and USE_HOUGH_FOR_CIRCLES:
        # Use captured background mask for Hough too.
        # This prevents false circles from static gripper/fixture/table marks.
        if background_gray is not None:
            hough_mask_crop = cv2.dilate(mask, CLOSE_KERNEL_MAT, iterations=1)
            hough_mask_crop = cv2.bitwise_and(hough_mask_crop, roi_mask_crop)
        else:
            hough_mask_crop = roi_mask_crop

        hough_circle_detections = detect_hough_circles(frame_crop, hough_mask_crop, x1, y1, ignore_top_now)

    for cnt_local in contours:
        area = cv2.contourArea(cnt_local)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        x_local, y_local, w, h = cv2.boundingRect(cnt_local)
        x = x_local + x1
        y = y_local + y1

        if w < MIN_W or h < MIN_H:
            continue

        perimeter = cv2.arcLength(cnt_local, True)
        shape_name, circularity, fill_ratio = classify_shape(cnt_local, area, perimeter)

        if USE_HOUGH_FOR_CIRCLES and DETECT_MODE in ["circle", "all"] and shape_name == "circle":
            # avoid merged contour circles when hough mode is active
            continue

        if not should_keep_shape(shape_name, DETECT_MODE):
            continue

        hull_local = cv2.convexHull(cnt_local)
        hull_area = cv2.contourArea(hull_local)
        if hull_area <= 0:
            continue

        solidity = area / hull_area
        if solidity < MIN_SOLIDITY:
            continue

        aspect_ratio = max(w, h) / max(1, min(w, h))
        if shape_name == "obj" and aspect_ratio > MAX_ASPECT_RATIO_OBJ:
            continue

        if (x <= BORDER_MARGIN or y <= BORDER_MARGIN or
            (x + w) >= (frame.shape[1] - BORDER_MARGIN) or
            (y + h) >= (frame.shape[0] - BORDER_MARGIN)):
            continue

        rect = cv2.minAreaRect(cnt_local)
        (cx_local, cy_local), (rw, rh), _ = rect
        angle = normalize_rect_angle(rect)

        cx = cx_local + x1
        cy = cy_local + y1

        box = cv2.boxPoints(rect)
        box[:, 0] += x1
        box[:, 1] += y1
        box = np.int32(box)

        if ignore_top_now and cy < FORBIDDEN_TOP_Y:
            continue

        angle_send = 0.0 if shape_name == "circle" else angle
        angle_text = "N/A" if shape_name == "circle" else f"{angle:.1f}"

        wx, wy = None, None
        if USE_WORLD_CONVERSION and H is not None:
            wx, wy = image_to_world(cx, cy, H)

        cnt = cnt_local + roi_offset

        contour_detections.append({
            "cnt": cnt,
            "x": int(x), "y": int(y), "w": int(w), "h": int(h),
            "cx": int(cx), "cy": int(cy),
            "area": area,
            "shape": shape_name,
            "circularity": circularity,
            "fill_ratio": fill_ratio,
            "solidity": solidity,
            "aspect_ratio": aspect_ratio,
            "rect_box": box,
            "angle_send": angle_send,
            "angle_text": angle_text,
            "wx": wx, "wy": wy,
            "source": "contour"
        })

    if DETECT_MODE == "circle":
        detections = list(hough_circle_detections)
    elif DETECT_MODE == "all":
        detections = list(contour_detections) + list(hough_circle_detections)
    else:
        detections = list(contour_detections)

    detections.sort(key=lambda d: (d["x"], d["y"]))

    circle_detections = [d for d in detections if d["shape"] == "circle"]

    # If exactly two circles are detected but they are far apart,
    # treat the far second circle as false for this push/pick task.
    circle_detections = remove_far_false_second_circle(circle_detections)

    # Keep detections consistent with the filtered circle list in circle-only mode.
    if DETECT_MODE == "circle":
        detections = list(circle_detections)

    is_stacked_scene, raw_stacked_scene, raw_clear_scene, stack_ratio = update_stable_stack_state(circle_detections)
    stack_ratio_text = "N/A" if stack_ratio is None else f"{stack_ratio:.2f}"

    # Store current debounced stack information in all current detections.
    # Push direction is calculated later from the same SELECTED object that is sent to PLC.
    push_info = make_invalid_push_info("WAIT_SELECTED")
    for d in detections:
        d["is_stacked"] = is_stacked_scene

    best = None
    if DETECT_MODE == "circle":
        if len(circle_detections) > 0:
            best = select_locked_circle(circle_detections)
        else:
            locked_circle = None
    elif DETECT_MODE == "all":
        if len(circle_detections) > 0:
            best = select_locked_circle(circle_detections)
        elif len(detections) > 0:
            best = max(detections, key=lambda d: d["area"])
    else:
        if len(detections) > 0:
            best = max(detections, key=lambda d: d["area"])
    if same_detection(best, prev_best):
        stable_count += 1
    elif best is not None and prev_best is not None and best["shape"] == "circle" and prev_best["shape"] == "circle":
        stable_count = max(1, stable_count - 1)
    else:
        stable_count = 1 if best is not None else 0
        best_pose_history.clear()

    if best is not None:
        best_pose_history.append({
            "cx": float(best["cx"]),
            "cy": float(best["cy"]),
            "wx": best["wx"],
            "wy": best["wy"],
            "shape": best["shape"],
            "radius": best.get("radius")
        })

    prev_best = best
    smoothed_best = make_smoothed_best(best, best_pose_history)

    if smoothed_best is not None:
        smoothed_best["is_stacked"] = is_stacked_scene

        # Calculate dynamic push direction from the same selected object that PLC receives as ObjX/ObjY.
        push_info = compute_dynamic_push_info_for_selected(circle_detections, is_stacked_scene, smoothed_best)
        apply_push_info_to_detection(smoothed_best, push_info)

        # Optional: copy selected push info to detections for debug consistency.
        for d in detections:
            apply_push_info_to_detection(d, push_info)

    # AUTO HOME RECOVERY
    if smoothed_best is None:
        no_object_count += 1
    else:
        no_object_count = 0
        if home_sent_while_blind:
            home_sent_while_blind = False
            print("[INFO] Object visible again. Home recovery re-armed.")

    if waiting_after_home:
        if (now - last_home_time) >= WAIT_AFTER_HOME_SEC:
            waiting_after_home = False
            print("[INFO] Leaving home-recovery wait state.")

    if AUTO_HOME_WHEN_BLIND and REG_HOME is not None and (now - last_trigger_time) > TRIGGER_HOME_BLOCK_SEC:
        can_send_home = (now - last_home_time) >= HOME_RESEND_DELAY_SEC

        if (not waiting_after_home) and (not home_sent_while_blind) and can_send_home:
            if no_object_count >= NO_OBJECT_HOME_FRAMES:
                request_home()
                waiting_after_home = True
                home_sent_while_blind = True
                last_home_time = now
                ignore_top_until = now + IGNORE_TOP_AFTER_HOME_SEC
                last_sent_pose = None
                stable_count = 0
                best_pose_history.clear()
                print("[HOME] No valid object detected. HOME queued to clear camera view.")

    # Draw all detections lightly, selected best strongly
    for d in detections:
        x, y, w, h = d["x"], d["y"], d["w"], d["h"]
        cx, cy = d["cx"], d["cy"]

        if d["shape"] == "circle" and d.get("radius") is not None:
            cv2.circle(display, (cx, cy), int(d["radius"]), (120, 120, 0), 1)
            cv2.circle(display, (cx, cy), 2, (120, 120, 0), -1)
        else:
            if d["cnt"] is not None:
                cv2.drawContours(display, [d["cnt"]], -1, (120, 120, 0), 1)
            cv2.rectangle(display, (x, y), (x + w, y + h), (120, 120, 0), 1)

    # Keep the main camera view clean: do not draw IMG_TOP/IMG_BOTTOM/STACK_TOP
    # labels for every object. Only the selected object is highlighted below.
    circle_role_map = build_circle_role_map(circle_detections, best)

    draw_list = [best] if best is not None else []

    for d in draw_list:
        x, y, w, h = d["x"], d["y"], d["w"], d["h"]

        draw_det = smoothed_best if smoothed_best is not None else d
        cx, cy = draw_det["cx"], draw_det["cy"]

        if d["shape"] == "circle" and d.get("radius") is not None:
            radius = int(draw_det.get("radius", d.get("radius", 0)))
            cv2.circle(display, (cx, cy), radius, (0, 255, 255), 2)
            cv2.rectangle(display, (cx - radius, cy - radius), (cx + radius, cy + radius), (255, 0, 255), 2)
        else:
            if d["cnt"] is not None:
                cv2.drawContours(display, [d["cnt"]], -1, (0, 255, 255), 2)
            cv2.rectangle(display, (x, y), (x + w, y + h), (255, 255, 0), 2)
            cv2.drawContours(display, [d["rect_box"]], 0, (255, 0, 255), 2)

        cv2.circle(display, (cx, cy), 4, (0, 255, 255), -1)

        # Keep camera image clear: selected object is shown only by box/circle and center dot.
        # The word SELECTED is shown in the side panel, not over the workspace.

    if (not waiting_after_home) and smoothed_best is not None and PLC_ENABLE and LIVE_PLC_UPDATE:
        now_live = time.time()
        if (now_live - last_live_update_time) >= LIVE_UPDATE_INTERVAL_SEC:
            request_live_pose(smoothed_best)
            last_live_update_time = now_live

    if (not waiting_after_home) and smoothed_best is not None:
        pose_now = object_pose_for_send(smoothed_best)
        can_resend = (time.time() - last_send_time) > RESEND_DELAY_SEC

        if SEND_TO_PLC and stable_count >= max(STABLE_FRAMES_REQUIRED, MIN_STABLE_FOR_TRIGGER) and can_resend:
            if significantly_different_pose(pose_now, last_sent_pose):
                request_trigger(smoothed_best)
                stack_text = "STACKED" if smoothed_best.get("is_stacked", False) else "SINGLE"
                push_text = smoothed_best.get("push_dir_label", "INVALID")
                print(f"[PLC] auto trigger queued for X:{pose_now[0]:.1f} Y:{pose_now[1]:.1f} A:{pose_now[2]:.1f} ({pose_now[3]}) {stack_text} PushDir:{push_text}")
                last_sent_pose = pose_now
                last_send_time = time.time()
                last_trigger_time = time.time()

    # =========================
    # CLEAN DISPLAY LEFT SIDEBAR - NO OVERLAP
    # =========================
    # Camera image stays clean. Information is on the left sidebar.
    # Key help is moved to a separate bottom bar, so it cannot overlap
    # the selected-object information.
    SIDEBAR_W = 320
    HELP_BAR_H = 58
    CANVAS_W = FRAME_WIDTH + SIDEBAR_W
    CANVAS_H = FRAME_HEIGHT + HELP_BAR_H

    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)

    # Left sidebar
    side_x = 0
    camera_x = SIDEBAR_W
    cv2.rectangle(canvas, (0, 0), (SIDEBAR_W, FRAME_HEIGHT), (18, 18, 18), -1)
    cv2.line(canvas, (SIDEBAR_W, 0), (SIDEBAR_W, FRAME_HEIGHT), (80, 80, 80), 1)

    # Main camera view on the right side
    canvas[:FRAME_HEIGHT, camera_x:camera_x + FRAME_WIDTH] = display

    # Bottom key bar, outside camera image
    bottom_y = FRAME_HEIGHT
    cv2.rectangle(canvas, (0, bottom_y), (CANVAS_W, CANVAS_H), (12, 12, 12), -1)
    cv2.line(canvas, (0, bottom_y), (CANVAS_W, bottom_y), (80, 80, 80), 1)

    stack_txt = "YES" if is_stacked_scene else "NO"
    pick_txt = "ON" if SEND_TO_PLC else "OFF"
    bg_txt = "ON" if background_gray is not None else "OFF"

    def side_text(line, y, color=(0, 255, 255), scale=0.45, thickness=1):
        cv2.putText(canvas, line, (side_x + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

    def bottom_text(line, x, y, color=(0, 220, 255), scale=0.43, thickness=1):
        cv2.putText(canvas, line, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

    # ---------- Sidebar status ----------
    y_side = 28
    side_text("STATUS", y_side, (0, 220, 255), 0.55, 2)
    y_side += 28

    status_lines = [
        f"Mode: {DETECT_MODE}",
        f"Objects: {len(detections)}",
        f"Stacked: {stack_txt}",
        f"Stack: {last_stack_reason}",
        f"Ratio: {stack_ratio_text}",
        f"PushDir: {push_info.get('push_dir_label', 'INVALID')}",
        f"PushApp: {push_info.get('push_approach_dist', 0.0):.1f} mm",
        f"PushValid: {'YES' if push_info.get('push_dir_valid', False) else 'NO'}",
        f"Pick: {pick_txt}",
        f"BG: {bg_txt}",
        f"Stable: {stable_count}",
        f"LockLost: {locked_circle_lost_frames}",
    ]

    for line in status_lines:
        side_text(line, y_side, (0, 255, 255), 0.43, 1)
        y_side += 22

    if waiting_after_home:
        side_text("HOME RECOVERY", y_side, (0, 0, 255), 0.48, 2)
        y_side += 24

    y_side += 10
    cv2.line(canvas, (side_x + 8, y_side - 8), (SIDEBAR_W - 8, y_side - 8), (70, 70, 70), 1)
    side_text("SELECTED", y_side + 16, (0, 220, 255), 0.55, 2)
    y_side += 44

    if smoothed_best is not None:
        bx, by, ba, coord_mode = object_pose_for_send(smoothed_best)
        selected_lines = [
            f"Shape: {smoothed_best['shape']}",
            f"Pixel: {smoothed_best['cx']}, {smoothed_best['cy']}",
        ]
        if smoothed_best["wx"] is not None and smoothed_best["wy"] is not None:
            selected_lines.append(f"World: {smoothed_best['wx']:.1f}, {smoothed_best['wy']:.1f}")
        selected_lines += [
            f"Send: {bx:.1f}, {by:.1f}",
            f"Angle: {ba:.1f}",
            f"Coord: {coord_mode}",
        ]

        for line in selected_lines:
            side_text(line, y_side, (0, 255, 180), 0.41, 1)
            y_side += 22
    else:
        side_text("No object", y_side, (0, 180, 255), 0.43, 1)
        y_side += 22

    # ---------- Bottom key bar ----------
    bottom_text("Keys:", 12, bottom_y + 24, (0, 220, 255), 0.48, 2)
    bottom_text("r ROI   b BG   c clear   p auto-pick   t trigger   h home   q quit",
                70, bottom_y + 24, (0, 200, 255), 0.43, 1)
    bottom_text("Note: press r only when camera/workspace moved or ROI is wrong",
                70, bottom_y + 48, (0, 200, 255), 0.40, 1)

    cv2.imshow("2D Object Detection", canvas)
    if SHOW_MASK:
        cv2.imshow("Mask", mask)
    if SHOW_DEBUG:
        cv2.imshow("Debug", debug_img)

    key = cv2.waitKey(1) & 0xFF
    time.sleep(0.005)

    if key == ord('q'):
        break
    elif key == ord('1'):
        DETECT_MODE = "circle"
        best_pose_history.clear()
        reset_stack_state()
        print("[INFO] Mode -> circle")
    elif key == ord('2'):
        DETECT_MODE = "rectangle"
        best_pose_history.clear()
        reset_stack_state()
        print("[INFO] Mode -> rectangle")
    elif key == ord('3'):
        DETECT_MODE = "all"
        best_pose_history.clear()
        reset_stack_state()
        print("[INFO] Mode -> all")
    elif key == ord('b'):
        frame_crop = frame[y1:y2, x1:x2]
        background_gray = preprocess_gray(frame_crop, use_clahe=False)
        background_gray = cv2.bitwise_and(background_gray, background_gray, mask=roi_mask_crop)
        best_pose_history.clear()
        reset_stack_state()
        print("[INFO] Background captured.")
    elif key == ord('c'):
        background_gray = None
        best_pose_history.clear()
        reset_stack_state()
        print("[INFO] Background cleared.")
    elif key == ord('p'):
        if PLC_ENABLE:
            SEND_TO_PLC = not SEND_TO_PLC
            if SEND_TO_PLC:
                last_sent_pose = None
                last_send_time = 0.0
                stable_count = 0
                print("[INFO] Pick trigger -> ON (reset)")
            else:
                print("[INFO] Pick trigger -> OFF")
        else:
            print("[WARNING] PLC is not available.")
    elif key == ord('t'):
        if not PLC_ENABLE:
            print("[WARNING] PLC is not available.")
        elif smoothed_best is None:
            print("[WARNING] No object detected.")
        else:
            pose_now = object_pose_for_send(smoothed_best)
            request_trigger(smoothed_best)
            stack_text = "STACKED" if smoothed_best.get("is_stacked", False) else "SINGLE"
            push_text = smoothed_best.get("push_dir_label", "INVALID")
            print(f"[TEST] manual trigger queued for X:{pose_now[0]:.1f} Y:{pose_now[1]:.1f} A:{pose_now[2]:.1f} ({pose_now[3]}) {stack_text} PushDir:{push_text}")
            last_sent_pose = pose_now
            last_send_time = time.time()
            last_trigger_time = time.time()
    elif key == ord('h'):
        if not PLC_ENABLE:
            print("[WARNING] PLC is not available.")
        elif REG_HOME is None:
            print("[WARNING] REG_HOME is not set.")
        else:
            request_home()
            waiting_after_home = True
            home_sent_while_blind = True
            last_home_time = time.time()
            ignore_top_until = last_home_time + IGNORE_TOP_AFTER_HOME_SEC
            print("[TEST] manual HOME queued.")
    elif key == ord('r'):
        print("[INFO] Reselecting ROI. Draw workspace and press ENTER to save.")
        selected_roi = get_roi_polygon(cap, force_select=True)

        if isinstance(selected_roi, str) and selected_roi == "QUIT":
            break

        if isinstance(selected_roi, np.ndarray) and len(selected_roi) >= 3:
            roi_polygon = selected_roi
            roi_mask = polygon_mask((FRAME_HEIGHT, FRAME_WIDTH, 3), roi_polygon)
            x1, y1, x2, y2 = compute_roi_bbox_from_mask(roi_mask)
            roi_bbox = (x1, y1, x2, y2)
            roi_mask_crop = roi_mask[y1:y2, x1:x2]

            background_gray = None
            stable_count = 0
            prev_best = None
            last_sent_pose = None
            best_pose_history.clear()
            reset_stack_state()

            print("[INFO] New ROI saved and loaded. Background cleared.")
        else:
            print("[WARNING] ROI was not changed.")

cap.release()
cv2.destroyAllWindows()
stop_plc_thread()
plc_close_safe()