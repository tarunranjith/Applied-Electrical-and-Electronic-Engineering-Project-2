"""
Integrated Line Follower + YOLO-NCNN Symbol Detector
=========================================================================

LINE COLOUR LOGIC
  Selecting red/yellow/both always builds BOTH a colour mask AND a black
  adaptive-threshold mask every frame.  Whichever has >= MIN_PIXELS white
  pixels in the tracking band is used; the other is kept as a silent
  fallback.  Colour transitions are seamless.

SYMBOL ACTIONS  (YOLO detects: 0=Hazard, 1=Recycle)
  hazard   -> Full stop 3 s
  recycle  -> Rotate 360 degrees (~1.5 s)

  HOG-based symbols (arrow_left, arrow_right, hand, qr, finger) are still
  detected via the original classifier pipeline as before.

  Each symbol must be visible continuously for SYMBOL_CONFIRM_SECONDS
  (default 1.2 s) before its action fires.

STARTUP SEQUENCE
  1. Line colour prompt       red / yellow / both / black
  2. Calibration prompt       trackbar sliders / click-to-sample / load / defaults
  3. Main loop

DEBUG KEYS (main loop)
  q quit    d debug overlay    c save calibration snapshot
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import RPi.GPIO as GPIO
except ImportError:
    print("[ERROR] RPi.GPIO not found. Are you on a Raspberry Pi?")
    sys.exit(1)

try:
    from picamera2 import Picamera2
except ImportError:
    print("[ERROR] picamera2 not installed.  Run:")
    print("        sudo apt install -y python3-picamera2")
    sys.exit(1)

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed.")
    print("        pip install ultralytics")
    sys.exit(1)


# ===========================================================================
# PINS
# ===========================================================================
ENA = 18;  IN3 = 11;  IN4 = 16   # left  motor
ENB = 40;  IN1 = 36;  IN2 = 38   # right motor

# ===========================================================================
# LINE FOLLOWER SETTINGS
# ===========================================================================
PWM_FREQUENCY = 1000

FRAME_W = 320
FRAME_H = 240

# Line colour is set at startup by get_line_color_choice().
LINE_COLOR = 'black'

# Colour-over-black priority mode (set at startup by get_color_priority_choice()).
#   1 = threshold-based  -- colour mask wins when it has >= COLOR_PRIORITY_THRESHOLD pixels
#   2 = any-pixel        -- colour mask wins whenever even one colour pixel is detected
COLOR_PRIORITY_MODE      = 1
COLOR_PRIORITY_THRESHOLD = 25   # pixels needed in mode 1 (lower than MIN_PIXELS=100)

# Line detection
MIN_PIXELS = 100

# Motor speeds (0-100 duty cycle)
BASE_SPEED      = 47
MAX_SPEED       = 100
TURN_SPEED      = 100   # max speed for all turns (line-lost recovery + symbol turns)
MIN_MOTOR_SPEED = 40
SLOW_SPEED      = 60   # used during 'finger' slow-down action

# PID
KP = 1.5
KI = 0.005
KD = 0.4
I_MAX = 300

# ===========================================================================
# YOLO-NCNN SETTINGS
# ===========================================================================
YOLO_MODEL_PATH = "models/best_ncnn_model"
YOLO_CONF_THRESH = 0.5

# Maps YOLO class IDs -> symbol label strings used by the action state machine
# Classes: 0=Button, 1=Halt, 2=Hazard, 3=Recycle  (matches live_ncnn2.py)
# Maps YOLO class IDs -> symbol label strings used by the action state machine
# Classes: 0=arrow-left, 1=arrow-right, 2=button, 3=hazard, 4=recycle
YOLO_CLASS_NAMES  = {
    0: "arrow_left",
    1: "arrow_right",
    2: "button",
    3: "hazard",
    4: "recycle",
}
YOLO_CLASS_COLORS = {
    0: (0,   165, 255),  # arrow-left  - Orange (BGR)
    1: (255, 165, 0),    # arrow-right - Cyan   (BGR)
    2: (255, 0,   0),    # button      - Blue   (BGR)
    3: (0,   255, 255),  # hazard      - Yellow (BGR)
    4: (0,   255, 0),    # recycle     - Green  (BGR)
}

# ===========================================================================
# CALIBRATION GLOBALS  -- updated by load_calibration() / calibration UI
# ===========================================================================
CALIB_FILE = Path(__file__).resolve().parent / "calibration.json"

# ── Black line adaptive-threshold params ──────────────────────────────────
BLACK_BLOCK_SIZE = 101
BLACK_C          = 40

# ── Red line: two HSV bands (red wraps around 0 degrees) ─────────────────
RED_LO_H_MAX = 10
RED_HI_H_MIN = 165
RED_S_MIN    = 80
RED_V_MIN    = 40

# ── Yellow line: single HSV band ─────────────────────────────────────────
YEL_H_MIN = 18
YEL_H_MAX = 35
YEL_S_MIN = 80
YEL_V_MIN = 40

# ── Symbol classifier thresholds ─────────────────────────────────────────
SYM_HAZARD_YELLOW_MIN    = 0.12
SYM_FINGER_PURPLE_MIN    = 0.03
SYM_HAND_GREEN_MIN       = 0.20
SYM_HAND_VAL_MAX         = 195.0
SYM_RECYCLE_GREEN_MIN    = 0.05
SYM_RECYCLE_VAL_MIN      = 195.0
SYM_QR_CB_MIN            = 0.10
SYM_QR_PURPLE_MAX        = 0.025
SYM_QR_SAT_MAX           = 40.0
SYM_QR_GREEN_MAX         = 0.05
SYM_FINGER_FB_RED_MIN    = 0.015
SYM_FINGER_FB_CB_MIN     = 0.05
SYM_FINGER_FB_PURPLE_MIN = 0.01


def load_calibration():
    global BLACK_BLOCK_SIZE, BLACK_C
    global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
    global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN
    global SYM_HAZARD_YELLOW_MIN, SYM_FINGER_PURPLE_MIN
    global SYM_HAND_GREEN_MIN, SYM_HAND_VAL_MAX
    global SYM_RECYCLE_GREEN_MIN, SYM_RECYCLE_VAL_MIN
    global SYM_QR_CB_MIN, SYM_QR_PURPLE_MAX, SYM_QR_SAT_MAX, SYM_QR_GREEN_MAX
    global SYM_FINGER_FB_RED_MIN, SYM_FINGER_FB_CB_MIN, SYM_FINGER_FB_PURPLE_MIN

    if not CALIB_FILE.exists():
        print("[INFO] No calibration.json -- using built-in defaults.")
        return
    try:
        d = json.loads(CALIB_FILE.read_text())
        BLACK_BLOCK_SIZE         = d.get("black_block_size",         BLACK_BLOCK_SIZE)
        BLACK_C                  = d.get("black_c",                  BLACK_C)
        RED_LO_H_MAX             = d.get("red_lo_h_max",             RED_LO_H_MAX)
        RED_HI_H_MIN             = d.get("red_hi_h_min",             RED_HI_H_MIN)
        RED_S_MIN                = d.get("red_s_min",                RED_S_MIN)
        RED_V_MIN                = d.get("red_v_min",                RED_V_MIN)
        YEL_H_MIN                = d.get("yel_h_min",                YEL_H_MIN)
        YEL_H_MAX                = d.get("yel_h_max",                YEL_H_MAX)
        YEL_S_MIN                = d.get("yel_s_min",                YEL_S_MIN)
        YEL_V_MIN                = d.get("yel_v_min",                YEL_V_MIN)
        SYM_HAZARD_YELLOW_MIN    = d.get("sym_hazard_yellow_min",    SYM_HAZARD_YELLOW_MIN)
        SYM_FINGER_PURPLE_MIN    = d.get("sym_finger_purple_min",    SYM_FINGER_PURPLE_MIN)
        SYM_HAND_GREEN_MIN       = d.get("sym_hand_green_min",       SYM_HAND_GREEN_MIN)
        SYM_HAND_VAL_MAX         = d.get("sym_hand_val_max",         SYM_HAND_VAL_MAX)
        SYM_RECYCLE_GREEN_MIN    = d.get("sym_recycle_green_min",    SYM_RECYCLE_GREEN_MIN)
        SYM_RECYCLE_VAL_MIN      = d.get("sym_recycle_val_min",      SYM_RECYCLE_VAL_MIN)
        SYM_QR_CB_MIN            = d.get("sym_qr_cb_min",            SYM_QR_CB_MIN)
        SYM_QR_PURPLE_MAX        = d.get("sym_qr_purple_max",        SYM_QR_PURPLE_MAX)
        SYM_QR_SAT_MAX           = d.get("sym_qr_sat_max",           SYM_QR_SAT_MAX)
        SYM_QR_GREEN_MAX         = d.get("sym_qr_green_max",         SYM_QR_GREEN_MAX)
        SYM_FINGER_FB_RED_MIN    = d.get("sym_finger_fb_red_min",    SYM_FINGER_FB_RED_MIN)
        SYM_FINGER_FB_CB_MIN     = d.get("sym_finger_fb_cb_min",     SYM_FINGER_FB_CB_MIN)
        SYM_FINGER_FB_PURPLE_MIN = d.get("sym_finger_fb_purple_min", SYM_FINGER_FB_PURPLE_MIN)
        print(f"[INFO] Loaded calibration from {CALIB_FILE}")
    except Exception as e:
        print(f"[WARN] Could not load calibration: {e}")


def save_calibration():
    data = {
        "black_block_size":         BLACK_BLOCK_SIZE,
        "black_c":                  BLACK_C,
        "red_lo_h_max":             RED_LO_H_MAX,
        "red_hi_h_min":             RED_HI_H_MIN,
        "red_s_min":                RED_S_MIN,
        "red_v_min":                RED_V_MIN,
        "yel_h_min":                YEL_H_MIN,
        "yel_h_max":                YEL_H_MAX,
        "yel_s_min":                YEL_S_MIN,
        "yel_v_min":                YEL_V_MIN,
        "sym_hazard_yellow_min":    SYM_HAZARD_YELLOW_MIN,
        "sym_finger_purple_min":    SYM_FINGER_PURPLE_MIN,
        "sym_hand_green_min":       SYM_HAND_GREEN_MIN,
        "sym_hand_val_max":         SYM_HAND_VAL_MAX,
        "sym_recycle_green_min":    SYM_RECYCLE_GREEN_MIN,
        "sym_recycle_val_min":      SYM_RECYCLE_VAL_MIN,
        "sym_qr_cb_min":            SYM_QR_CB_MIN,
        "sym_qr_purple_max":        SYM_QR_PURPLE_MAX,
        "sym_qr_sat_max":           SYM_QR_SAT_MAX,
        "sym_qr_green_max":         SYM_QR_GREEN_MAX,
        "sym_finger_fb_red_min":    SYM_FINGER_FB_RED_MIN,
        "sym_finger_fb_cb_min":     SYM_FINGER_FB_CB_MIN,
        "sym_finger_fb_purple_min": SYM_FINGER_FB_PURPLE_MIN,
    }
    CALIB_FILE.write_text(json.dumps(data, indent=2))
    print(f"[INFO] Saved calibration to {CALIB_FILE}")


# ===========================================================================
# SYMBOL DETECTOR SETTINGS
# ===========================================================================
TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

TARGET_FPS = 60

# Localizer
CANNY_LO                  = 50
CANNY_HI                  = 150
DENSITY_WINDOW            = 21
DENSITY_THRESHOLD_CASCADE = (110, 85, 65)
MIN_DENSITY_PEAK          = 25.0
MIN_ROI_AREA              = 2500
MAX_ROI_ASPECT            = 2.5
TOP_EDGE_MARGIN           = 5
SYM_ROI_FRAME_FRAC        = 0.55
ROI_PAD                   = 4

# Arrow shape classifier
ARROW_DEFECT_MIN          = 15
ARROW_DEFECT_SYMMETRY     = 0.7
ARROW_ASPECT_MAX          = 1.9
ARROW_SOLIDITY_MIN        = 0.53
ARROW_SOLIDITY_MAX        = 0.66
ARROW_MIN_CONTOUR_AREA    = 100

# Color classifier
SAT_THRESHOLD = 20

HUE_RED_LO    = (0,   12)
HUE_RED_HI    = (168, 180)
HUE_YELLOW    = (15,  38)
HUE_GREEN     = (38,  85)
HUE_CYAN_BLUE = (85,  128)
HUE_PURPLE    = (128, 168)

SYMBOL_CONFIRM_SECONDS        = 0.03
SYMBOL_MISS_TOLERANCE_SECONDS = 0.20

# Drawing
BOX_COLOR  = (0, 255, 0)
TEXT_COLOR = (0, 255, 0)
HUD_COLOR  = (0, 255, 255)
DBG_COLOR  = (255, 200, 0)
FONT       = cv2.FONT_HERSHEY_SIMPLEX

# ===========================================================================
# ROBOT STATE MACHINE
# ===========================================================================
STATE_FOLLOW = 'follow'
STATE_STOP   = 'stop'
STATE_SPIN   = 'spin'
STATE_TURN_L = 'turn_left'
STATE_TURN_R = 'turn_right'
STATE_SLOW   = 'slow'

ACTION_FRAMES = {
    'hand':        100,
    'hazard':      150,
    'halt':        150,   # same as hazard -- full stop 3 s
    'button':       75,   # brief stop on button detection
    'qr':           50,
    'recycle':      25,
    'finger':      150,
    'arrow_left':   40,
    'arrow_right':  40,
}

COOLDOWN_FRAMES = 150

# ===========================================================================
# GLOBALS
# ===========================================================================
pwm_a      = None
pwm_b      = None
picam2_obj = None
yolo_model = None   # loaded once in main()

pid_integral   = 0.0
pid_last_error = 0.0
last_error     = 0.0

robot_state     = STATE_FOLLOW
state_timer     = 0
symbol_cooldown = 0


# ===========================================================================
# GPIO / MOTORS
# ===========================================================================

def setup():
    global pwm_a, pwm_b
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    GPIO.setup([ENA, IN1, IN2, ENB, IN3, IN4], GPIO.OUT)
    pwm_a = GPIO.PWM(ENA, PWM_FREQUENCY)
    pwm_b = GPIO.PWM(ENB, PWM_FREQUENCY)
    pwm_a.start(0)
    pwm_b.start(0)


def cleanup():
    stop_motors()
    if picam2_obj is not None:
        try:
            picam2_obj.stop()
        except Exception:
            pass
    GPIO.cleanup()
    cv2.destroyAllWindows()


def init_camera():
    global picam2_obj
    if picam2_obj is None:
        picam2_obj = Picamera2()
        frame_us = int(round(1_000_000 / TARGET_FPS))
        cfg = picam2_obj.create_preview_configuration(
            main={"size": (FRAME_W, FRAME_H), "format": "RGB888"},
            controls={"FrameDurationLimits": (frame_us, frame_us)},
        )
        picam2_obj.configure(cfg)
        picam2_obj.start()
        time.sleep(1.0)
        try:
            sw, sh = picam2_obj.camera_properties['PixelArraySize']
            picam2_obj.set_controls({"ScalerCrop": (0, 0, sw, sh)})
            print(f"[INFO] Camera: full sensor {sw}x{sh} -> {FRAME_W}x{FRAME_H}")
        except Exception as e:
            print(f"[WARN] ScalerCrop: {e}")


def stop_motors():
    GPIO.output([IN1, IN2, IN3, IN4], GPIO.LOW)
    pwm_a.ChangeDutyCycle(0)
    pwm_b.ChangeDutyCycle(0)


def _apply_speed_floor(speed):
    return 0 if abs(speed) < MIN_MOTOR_SPEED else speed


def set_motors(left, right):
    left  = _apply_speed_floor(max(-MAX_SPEED, min(MAX_SPEED, left)))
    right = _apply_speed_floor(max(-MAX_SPEED, min(MAX_SPEED, right)))
    GPIO.output(IN1, GPIO.LOW  if left  >= 0 else GPIO.HIGH)
    GPIO.output(IN2, GPIO.HIGH if left  >= 0 else GPIO.LOW)
    GPIO.output(IN3, GPIO.LOW  if right >= 0 else GPIO.HIGH)
    GPIO.output(IN4, GPIO.HIGH if right >= 0 else GPIO.LOW)
    pwm_a.ChangeDutyCycle(abs(left))
    pwm_b.ChangeDutyCycle(abs(right))


# ===========================================================================
# LINE DETECTION
# ===========================================================================

def preprocess_line(frame):
    """
    Returns (display_frame, binary_mask, on_colour).

    'black'  -- CLAHE + adaptive threshold using calibrated BLACK_BLOCK_SIZE / BLACK_C.
    'red' / 'yellow' / 'both'
        Both a colour mask and the black adaptive-threshold mask are built every
        frame.  The colour mask is used when it has >= MIN_PIXELS white pixels in
        the tracking band; otherwise the robot falls back to the black mask.
    """
    morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))

    # Always build the CLAHE-enhanced frame and black mask
    hsv      = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    h, s, v  = cv2.split(hsv)
    clahe    = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v_eq     = clahe.apply(v)
    frame_eq = cv2.cvtColor(cv2.merge([h, s, v_eq]), cv2.COLOR_HSV2RGB)
    gray     = cv2.cvtColor(frame_eq, cv2.COLOR_RGB2GRAY)

    black_mask = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        blockSize=BLACK_BLOCK_SIZE, C=BLACK_C,
    )
    black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, morph_k, iterations=2)

    if LINE_COLOR == 'black':
        return frame_eq, black_mask, False

    # Build colour mask from calibrated HSV globals
    red_mask = yel_mask = None
    if LINE_COLOR in ('red', 'both'):
        lo = cv2.inRange(hsv, (0,            RED_S_MIN, RED_V_MIN),
                               (RED_LO_H_MAX, 255,       255))
        hi = cv2.inRange(hsv, (RED_HI_H_MIN, RED_S_MIN, RED_V_MIN),
                               (180,           255,       255))
        red_mask = cv2.bitwise_or(lo, hi)
    if LINE_COLOR in ('yellow', 'both'):
        yel_mask = cv2.inRange(hsv, (YEL_H_MIN, YEL_S_MIN, YEL_V_MIN),
                                     (YEL_H_MAX, 255,       255))
    if LINE_COLOR == 'red':
        colour_mask = red_mask
    elif LINE_COLOR == 'yellow':
        colour_mask = yel_mask
    else:
        colour_mask = cv2.bitwise_or(red_mask, yel_mask)

    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_OPEN,  morph_k, iterations=2)
    colour_mask = cv2.morphologyEx(colour_mask, cv2.MORPH_CLOSE, morph_k, iterations=1)

    band_top  = int(frame.shape[0] * 0.55)
    band_bot  = int(frame.shape[0] * 0.90)
    colour_px = cv2.countNonZero(colour_mask[band_top:band_bot, :])

    if COLOR_PRIORITY_MODE == 2:
        use_colour = colour_px > 0
    else:
        use_colour = colour_px >= COLOR_PRIORITY_THRESHOLD

    return frame_eq, (colour_mask if use_colour else black_mask), use_colour


# ===========================================================================
# PID
# ===========================================================================

def pid_compute(error):
    global pid_integral, pid_last_error
    P = error
    pid_integral   = max(-I_MAX, min(I_MAX, pid_integral + error))
    I = pid_integral
    D = error - pid_last_error
    pid_last_error = error
    return (KP * P) + (KI * I) + (KD * D)


# ===========================================================================
# HOG SYMBOL DETECTION  (arrow / hand / qr / finger via HOG nearest-neighbor)
# ===========================================================================

def find_symbol_roi(bgr):
    """Locate the symbol via local edge density. Returns (x,y,w,h) or None."""
    H, W  = bgr.shape[:2]
    max_roi_bottom = int(H * SYM_ROI_FRAME_FRAC)
    gray  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, CANNY_LO, CANNY_HI)
    density = cv2.boxFilter(
        edges.astype(np.float32), -1,
        (DENSITY_WINDOW, DENSITY_WINDOW), normalize=True,
    )
    max_density = float(density.max())
    if max_density < MIN_DENSITY_PEAK:
        return None
    norm   = (density / max_density * 255.0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    for rel_thr in DENSITY_THRESHOLD_CASCADE:
        _, mask = cv2.threshold(norm, rel_thr, 255, cv2.THRESH_BINARY)
        mask    = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area   = w * h
            if area < MIN_ROI_AREA:             continue
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > MAX_ROI_ASPECT:         continue
            if y < TOP_EDGE_MARGIN:             continue
            if y + h > max_roi_bottom:          continue
            candidates.append((area / aspect, (x, y, w, h)))
        if candidates:
            candidates.sort(key=lambda t: -t[0])
            x, y, w, h = candidates[0][1]
            x = max(0, x - ROI_PAD)
            y = max(0, y - ROI_PAD)
            w = min(W - x, w + 2 * ROI_PAD)
            h = min(H - y, h + 2 * ROI_PAD)
            return (x, y, w, h)
    return None


def extract_shape_features(roi_bgr):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    _, thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k   = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN,  k)
    thr = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c    = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < ARROW_MIN_CONTOUR_AREA:
        return None
    hull_idx = cv2.convexHull(c, returnPoints=False)
    if len(hull_idx) < 4:
        return None
    hull_pts  = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull_pts)
    if hull_area <= 0:
        return None
    solidity = area / hull_area
    defects  = cv2.convexityDefects(c, hull_idx)
    deep = []
    if defects is not None:
        for d in defects:
            depth = d[0][3] / 256.0
            if depth > 3:
                deep.append(depth)
    deep.sort(reverse=True)
    x, y, w, h = cv2.boundingRect(c)
    M = cv2.moments(c)
    if M["m00"] == 0:
        return None
    cx  = M["m10"] / M["m00"]
    cy  = M["m01"] / M["m00"]
    pts = c.reshape(-1, 2).astype(np.float32)
    dists_sq = (pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2
    far_idx  = int(dists_sq.argmax())
    far_dx   = float(pts[far_idx][0] - cx)
    far_dy   = float(pts[far_idx][1] - cy)
    return {
        "area":       float(area),
        "top_def":    deep[0] if deep else 0.0,
        "second_def": deep[1] if len(deep) > 1 else 0.0,
        "solidity":   float(solidity),
        "w": w, "h": h,
        "far_dx": far_dx,
        "far_dy": far_dy,
    }


def is_arrow(feats):
    if feats is None: return False
    if feats["top_def"]    < ARROW_DEFECT_MIN: return False
    if feats["second_def"] < ARROW_DEFECT_MIN: return False
    if feats["second_def"] < ARROW_DEFECT_SYMMETRY * feats["top_def"]: return False
    w, h = feats["w"], feats["h"]
    if min(w, h) <= 0: return False
    if max(w, h) / min(w, h) > ARROW_ASPECT_MAX: return False
    if not (ARROW_SOLIDITY_MIN <= feats["solidity"] <= ARROW_SOLIDITY_MAX): return False
    return True


def arrow_direction(feats):
    return "left" if feats["far_dx"] > 0 else "right"


def color_stats(bgr):
    hsv      = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    Hc       = hsv[:, :, 0]
    S        = hsv[:, :, 1]
    V        = hsv[:, :, 2]
    total    = Hc.size
    sat_mask = S > SAT_THRESHOLD

    def frac(lo, hi):
        m = (Hc >= lo) & (Hc <= hi) & sat_mask
        return float(m.sum()) / total

    return {
        "red":       frac(*HUE_RED_LO) + frac(*HUE_RED_HI),
        "yellow":    frac(*HUE_YELLOW),
        "green":     frac(*HUE_GREEN),
        "cyan_blue": frac(*HUE_CYAN_BLUE),
        "purple":    frac(*HUE_PURPLE),
        "sat_mean":  float(S.mean()),
        "val_mean":  float(V.mean()),
    }


# ===========================================================================
# HOG SYMBOL CLASSIFIER
# ===========================================================================

HOG_SIZE      = 64
_HOG          = cv2.HOGDescriptor(
    (HOG_SIZE, HOG_SIZE), (16, 16), (8, 8), (8, 8), 9,
)
HOG_ROTATIONS = (-15, -8, 0, 8, 15)
HOG_MIN_SCORE = 0.70

TEMPLATE_BANK = {}


def _saturation_bbox(bgr):
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat  = hsv[:, :, 1]
    val  = hsv[:, :, 2]
    mask = ((sat > 40) | (val < 80)).astype(np.uint8) * 255
    k    = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    sizes = stats[1:, cv2.CC_STAT_AREA]
    if len(sizes) == 0:
        return None
    big = 1 + int(sizes.argmax())
    if stats[big, cv2.CC_STAT_AREA] < 100:
        return None
    x1 = int(stats[big, cv2.CC_STAT_LEFT])
    y1 = int(stats[big, cv2.CC_STAT_TOP])
    x2 = x1 + int(stats[big, cv2.CC_STAT_WIDTH])
    y2 = y1 + int(stats[big, cv2.CC_STAT_HEIGHT])
    return (x1, y1, x2, y2)


def compute_hog(bgr):
    bb = _saturation_bbox(bgr)
    if bb is None:
        crop = bgr
    else:
        x1, y1, x2, y2 = bb
        H, W = bgr.shape[:2]
        pad  = max(2, int(0.05 * max(x2 - x1, y2 - y1)))
        crop = bgr[max(0, y1 - pad):min(H, y2 + pad),
                   max(0, x1 - pad):min(W, x2 + pad)]
    if crop.shape[0] < 8 or crop.shape[1] < 8:
        return None
    gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (HOG_SIZE, HOG_SIZE), interpolation=cv2.INTER_AREA)
    feat = _HOG.compute(resized).flatten().astype(np.float32)
    norm = float(np.linalg.norm(feat)) + 1e-8
    return feat / norm


def _rotate_keep(img, angle):
    h, w = img.shape[:2]
    M    = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def load_templates(template_dir):
    global TEMPLATE_BANK
    TEMPLATE_BANK = {}
    if not template_dir.exists():
        print(f"[WARN] template dir missing: {template_dir}")
        return
    valid = {".jpg", ".jpeg", ".png", ".bmp"}
    for cls_dir in sorted(template_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls = cls_dir.name.lower()
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() not in valid:
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            if max(img.shape[:2]) > 320:
                s   = 320.0 / max(img.shape[:2])
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for ang in HOG_ROTATIONS:
                rot  = _rotate_keep(img, ang) if ang != 0 else img
                feat = compute_hog(rot)
                if feat is not None:
                    TEMPLATE_BANK.setdefault(cls, []).append(feat)
    counts = ", ".join(f"{k}:{len(v)}" for k, v in sorted(TEMPLATE_BANK.items()))
    print(f"[INFO] Templates loaded -> {counts}")


def classify_hog(crop_bgr, shape_feats=None):
    """
    HOG-based classifier for arrow / hand / qr / finger.
    Returns (label, rule_description) or (None, None).
    Arrow shape test runs first; then HOG nearest-neighbor.
    NOTE: hazard and recycle are handled by YOLO -- this function
    intentionally skips them if matched by HOG to avoid double-firing.
    """
    if shape_feats is not None and is_arrow(shape_feats):
        direction = arrow_direction(shape_feats)
        return (
            f"arrow_{direction}",
            f"def={shape_feats['top_def']:.0f}/{shape_feats['second_def']:.0f} "
            f"sol={shape_feats['solidity']:.2f} far_dx={shape_feats['far_dx']:+.0f}",
        )
    if not TEMPLATE_BANK:
        return None, None
    feat = compute_hog(crop_bgr)
    if feat is None:
        return None, None
    best_cls   = None
    best_score = -1.0
    for cls, sigs in TEMPLATE_BANK.items():
        for t in sigs:
            sc = float(np.dot(feat, t))
            if sc > best_score:
                best_score = sc
                best_cls   = cls
    if best_score < HOG_MIN_SCORE:
        return None, f"best={best_cls} score={best_score:.3f}<{HOG_MIN_SCORE}"
    return best_cls, f"hog={best_cls} score={best_score:.3f}"


def self_test(template_dir):
    if not TEMPLATE_BANK:
        load_templates(template_dir)
    if not template_dir.exists():
        print(f"[WARN] template dir missing: {template_dir}")
        return
    valid  = {".jpg", ".jpeg", ".png", ".bmp"}
    ok     = total = 0
    misses = []
    for cls_dir in sorted(template_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() not in valid:
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            sf      = extract_shape_features(img)
            pred, _ = classify_hog(img, sf)
            total += 1
            if pred == cls_dir.name.lower():
                ok += 1
            else:
                misses.append(f"{cls_dir.name}/{f.name}->{pred}")
    print(f"[INFO] Self-test: {ok}/{total}")
    for m in misses[:10]:
        print(f"       miss: {m}")


# ===========================================================================
# YOLO INFERENCE  (hazard + recycle only)
# ===========================================================================

def run_yolo(frame_rgb):
    """
    Run YOLO-NCNN inference on an RGB frame.
    Returns (label, bbox_xyxy) where label is 'hazard'/'recycle', or (None, None).
    Only the highest-confidence detection above YOLO_CONF_THRESH is returned.
    """
    if yolo_model is None:
        return None, None
    results = yolo_model.predict(frame_rgb, conf=YOLO_CONF_THRESH, verbose=False)
    best_label = None
    best_conf  = -1.0
    best_box   = None
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            if conf > best_conf and cls_id in YOLO_CLASS_NAMES:
                best_conf  = conf
                best_label = YOLO_CLASS_NAMES[cls_id]
                best_box   = tuple(map(int, box.xyxy[0]))
    return best_label, best_box


def draw_yolo_box(frame, label, box, conf=None):
    """Draw a YOLO detection box on the frame (RGB)."""
    cls_id = next((k for k, v in YOLO_CLASS_NAMES.items() if v == label), 0)
    color  = YOLO_CLASS_COLORS.get(cls_id, (255, 255, 255))
    x1, y1, x2, y2 = box
    text = f"YOLO:{label}" + (f" {conf:.2f}" if conf is not None else "")
    # Convert color from BGR to RGB for drawing on RGB frame
    color_rgb = (color[2], color[1], color[0])
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_rgb, 2)
    cv2.putText(frame, text, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_rgb, 2)


# ===========================================================================
# SYMBOL ACTIONS
# ===========================================================================

def trigger_action(label, frame=None, crop=None):
    if label in ('qr', 'finger') and frame is not None:
        print_biometric(label, frame, crop)
    mapping = {
        'hand':        (STATE_STOP,   ACTION_FRAMES['hand']),
        'hazard':      (STATE_STOP,   ACTION_FRAMES['hazard']),
        'halt':        (STATE_STOP,   ACTION_FRAMES['halt']),
        'button':      (STATE_STOP,   ACTION_FRAMES['button']),
        'qr':          (STATE_STOP,   ACTION_FRAMES['qr']),
        'recycle':     (STATE_SPIN,   ACTION_FRAMES['recycle']),
        'finger':      (STATE_SLOW,   ACTION_FRAMES['finger']),
        'arrow_left':  (STATE_TURN_L, ACTION_FRAMES['arrow_left']),
        'arrow_right': (STATE_TURN_R, ACTION_FRAMES['arrow_right']),
    }
    return mapping.get(label, (None, 0))


# ===========================================================================
# BIOMETRIC PRINT
# ===========================================================================

def print_biometric(label, frame, crop):
    out_dir = Path("detections")
    out_dir.mkdir(exist_ok=True)
    ts        = int(time.time() * 1000)
    full_path = out_dir / f"{label}_{ts}_full.jpg"
    crop_path = out_dir / f"{label}_{ts}_crop.jpg"
    cv2.imwrite(str(full_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if crop is not None:
        cv2.imwrite(str(crop_path), crop)
    print(f"\n  +-- BIOMETRIC ----------------------------------")
    print(f"  | Type : {label.upper()}   Time : {time.strftime('%H:%M:%S')}")
    if label == 'qr' and crop is not None:
        try:
            data, _, _ = cv2.QRCodeDetector().detectAndDecode(crop)
            print(f"  | QR   : {data if data else '(could not decode)'}")
        except Exception:
            print("  | QR   : (decoder unavailable)")
    print(f"  | File : {crop_path}")
    print(f"  +-----------------------------------------------\n")


# ===========================================================================
# DRAWING HELPERS
# ===========================================================================

def draw_detection(frame, label, bbox):
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), BOX_COLOR, 2)
    (tw, th), baseline = cv2.getTextSize(label, FONT, 0.7, 2)
    ty = y - 6 if y - 6 - th > 0 else y + th + 6
    cv2.rectangle(frame, (x, ty - th - 4), (x + tw + 6, ty + baseline), (0, 0, 0), -1)
    cv2.putText(frame, label, (x + 3, ty), FONT, 0.7, TEXT_COLOR, 2, cv2.LINE_AA)


# ===========================================================================
# STARTUP PROMPT
# ===========================================================================

def get_line_color_choice() -> str:
    opts = {
        '1': ('red',    'Red line   (+ black fallback)'),
        '2': ('yellow', 'Yellow line (+ black fallback)'),
        '3': ('both',   'Red OR yellow (+ black fallback)'),
        '4': ('black',  'Black line only'),
    }
    print("\n+--------------------------------------------------+")
    print("|             Line colour selection                |")
    print("+--------------------------------------------------+")
    for k, (_, desc) in opts.items():
        print(f"|  {k}. {desc:<46}|")
    print("+--------------------------------------------------+")
    while True:
        raw = input("Choice [1-4]: ").strip()
        if raw in opts:
            color, desc = opts[raw]
            print(f"[INFO] Line colour -> {desc}\n")
            return color
        print(f"  Invalid: {raw!r} -- enter 1, 2, 3, or 4.")


# ===========================================================================
# COLOUR PRIORITY PROMPT
# ===========================================================================

def get_color_priority_choice():
    global COLOR_PRIORITY_MODE
    print("\n+--------------------------------------------------+")
    print("|          Colour-over-black priority mode         |")
    print("+--------------------------------------------------+")
    print("|  1. Threshold  -- follow colour when enough      |")
    print(f"|                   pixels detected (>={COLOR_PRIORITY_THRESHOLD} px)      |")
    print("|  2. Any-pixel  -- follow colour the instant any  |")
    print("|                   colour pixel is visible        |")
    print("+--------------------------------------------------+")
    while True:
        raw = input("Choice [1-2]: ").strip()
        if raw in ("1", "2"):
            COLOR_PRIORITY_MODE = int(raw)
            label = "threshold-based" if raw == "1" else "any-pixel (aggressive)"
            print(f"[INFO] Colour priority -> mode {raw}: {label}\n")
            return
        print(f"  Invalid: {raw!r} -- enter 1 or 2.")


# ===========================================================================
# CALIBRATION -- TRACKBAR SLIDERS
# ===========================================================================

def _calib_black():
    global BLACK_BLOCK_SIZE, BLACK_C
    BS_MIN = 11
    BS_MAX = 101
    morph_k = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))

    WIN = "Calibrate: Black line  (n=done  s=save+done)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, FRAME_W * 2, FRAME_H)
    cv2.createTrackbar("blockSize (x2+11)", WIN, (BLACK_BLOCK_SIZE - BS_MIN) // 2,
                        (BS_MAX - BS_MIN) // 2, lambda _: None)
    cv2.createTrackbar("C (bias)", WIN, BLACK_C, 60, lambda _: None)

    print("[CALIB] Black: adjust until only the dark line pixels are white.")
    print("        n = accept    s = save to file")

    while True:
        frame  = picam2_obj.capture_array()
        bs_raw = cv2.getTrackbarPos("blockSize (x2+11)", WIN)
        c_raw  = cv2.getTrackbarPos("C (bias)",          WIN)
        bs     = BS_MIN + bs_raw * 2
        c      = max(1, c_raw)

        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        v_eq   = clahe.apply(v)
        feq    = cv2.cvtColor(cv2.merge([h, s, v_eq]), cv2.COLOR_HSV2RGB)
        gray   = cv2.cvtColor(feq, cv2.COLOR_RGB2GRAY)
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            blockSize=bs, C=c,
        )
        binary   = cv2.morphologyEx(binary, cv2.MORPH_OPEN, morph_k, iterations=2)
        mask_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        display  = cv2.hconcat([cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), mask_bgr])
        cv2.putText(display, f"blockSize={bs}  C={c}  |  n=done  s=save+done",
                    (8, 22), FONT, 0.5, (0, 255, 255), 1)
        cv2.imshow(WIN, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('n'), ord('s')):
            BLACK_BLOCK_SIZE = bs
            BLACK_C          = c
            if key == ord('s'):
                save_calibration()
            break

    cv2.destroyWindow(WIN)
    print(f"[CALIB] Black done: blockSize={BLACK_BLOCK_SIZE}  C={BLACK_C}\n")


def _calib_colour(section):
    global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
    global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN

    label = section.capitalize()
    WIN   = f"Calibrate: {label} line  (n=done  s=save+done)"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, 700, 520)

    bars = []
    if section in ('red', 'both'):
        bars += [
            ("Red  lo-H max",  0,   30,  RED_LO_H_MAX),
            ("Red  hi-H min",  130, 180, RED_HI_H_MIN),
            ("Red  S  min",    0,   200, RED_S_MIN),
            ("Red  V  min",    0,   150, RED_V_MIN),
        ]
    if section in ('yellow', 'both'):
        bars += [
            ("Yel  H  min",    0,   30,  YEL_H_MIN),
            ("Yel  H  max",    25,  60,  YEL_H_MAX),
            ("Yel  S  min",    0,   200, YEL_S_MIN),
            ("Yel  V  min",    0,   150, YEL_V_MIN),
        ]

    for name, lo, hi, default in bars:
        cv2.createTrackbar(name, WIN, default - lo, hi - lo, lambda _: None)

    def get(name, lo, _hi):
        return cv2.getTrackbarPos(name, WIN) + lo

    print(f"[CALIB] {label}: adjust until only the line pixels are white.")
    print("        n = accept    s = save to file")

    while True:
        frame    = picam2_obj.capture_array()
        hsv      = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        combined = np.zeros(frame.shape[:2], dtype=np.uint8)
        overlay  = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        if section in ('red', 'both'):
            r_lo_h = get("Red  lo-H max",  0,   30)
            r_hi_h = get("Red  hi-H min",  130, 180)
            r_s    = get("Red  S  min",    0,   200)
            r_v    = get("Red  V  min",    0,   150)
            red_lo = cv2.inRange(hsv, (0,      r_s, r_v), (r_lo_h, 255, 255))
            red_hi = cv2.inRange(hsv, (r_hi_h, r_s, r_v), (180,    255, 255))
            red    = cv2.bitwise_or(red_lo, red_hi)
            combined = cv2.bitwise_or(combined, red)
            overlay[red > 0] = (0, 0, 220)

        if section in ('yellow', 'both'):
            y_lo   = get("Yel  H  min",    0,   30)
            y_hi   = get("Yel  H  max",    25,  60)
            y_s    = get("Yel  S  min",    0,   200)
            y_v    = get("Yel  V  min",    0,   150)
            yellow = cv2.inRange(hsv, (y_lo, y_s, y_v), (y_hi, 255, 255))
            combined = cv2.bitwise_or(combined, yellow)
            overlay[yellow > 0] = (0, 220, 220)

        mask_bgr = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        display  = cv2.hconcat([overlay, mask_bgr])
        cv2.putText(display, f"{label} overlay  |  n=done  s=save+done",
                    (8, 22), FONT, 0.5, (255, 255, 255), 1)
        cv2.imshow(WIN, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('n'), ord('s')):
            if section in ('red', 'both'):
                RED_LO_H_MAX = get("Red  lo-H max",  0,   30)
                RED_HI_H_MIN = get("Red  hi-H min",  130, 180)
                RED_S_MIN    = get("Red  S  min",    0,   200)
                RED_V_MIN    = get("Red  V  min",    0,   150)
            if section in ('yellow', 'both'):
                YEL_H_MIN    = get("Yel  H  min",    0,   30)
                YEL_H_MAX    = get("Yel  H  max",    25,  60)
                YEL_S_MIN    = get("Yel  S  min",    0,   200)
                YEL_V_MIN    = get("Yel  V  min",    0,   150)
            if key == ord('s'):
                save_calibration()
            break

    cv2.destroyWindow(WIN)
    print(f"[CALIB] {label} line done.\n")


# ===========================================================================
# CALIBRATION -- CLICK-TO-SAMPLE
# ===========================================================================

def sample_calibrate():
    global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
    global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN
    global SYM_HAZARD_YELLOW_MIN, SYM_FINGER_PURPLE_MIN
    global SYM_HAND_GREEN_MIN, SYM_HAND_VAL_MAX
    global SYM_RECYCLE_GREEN_MIN, SYM_RECYCLE_VAL_MIN
    global SYM_QR_CB_MIN, SYM_QR_PURPLE_MAX, SYM_QR_SAT_MAX, SYM_QR_GREEN_MAX
    global SYM_FINGER_FB_RED_MIN, SYM_FINGER_FB_CB_MIN, SYM_FINGER_FB_PURPLE_MIN

    H_PAD  = 15
    S_PAD  = 40
    V_PAD  = 50
    S_MIN  = 30
    V_MIN  = 30
    MARGIN = 0.5

    SEQUENCE = [
        ("line_red",    "Red line",           "Click on the RED section of the track",           "line_red"),
        ("line_yellow", "Yellow line",         "Click on the YELLOW section of the track",         "line_yellow"),
        ("hazard",      "Hazard card",         "Click on the YELLOW parts of the hazard card",     "symbol_hazard"),
        ("recycle",     "Recycle card",        "Click on the GREEN parts of the recycle symbol",   "symbol_recycle"),
        ("finger",      "Fingerprint card",    "Click on the PURPLE / dark-ink areas",             "symbol_finger"),
        ("qr",          "QR code card",        "Click on the dark MODULES of the QR code",         "symbol_qr"),
        ("hand",        "Hand card",           "Click on the GREEN background of the hand card",   "symbol_hand"),
    ]

    mouse_data = {"hsv": None, "samples": []}

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        hsv = param["hsv"]
        if hsv is None:
            return
        h, w = hsv.shape[:2]
        x1, y1 = max(0, x - 2), max(0, y - 2)
        x2, y2 = min(w, x + 3), min(h, y + 3)
        patch = hsv[y1:y2, x1:x2].reshape(-1, 3)
        for px in patch:
            param["samples"].append(px.tolist())
        print(f"  sampled ({x},{y}) -> HSV {hsv[y, x].tolist()}  "
              f"({len(param['samples'])} samples total)")

    def samples_to_range(samples, kind):
        if not samples:
            return []
        arr   = np.array(samples, dtype=float)
        h_val = arr[:, 0];  s_val = arr[:, 1];  v_val = arr[:, 2]
        s_lo  = max(S_MIN, int(s_val.min()) - S_PAD)
        s_hi  = min(255,   int(s_val.max()) + S_PAD)
        v_lo  = max(V_MIN, int(v_val.min()) - V_PAD)
        v_hi  = min(255,   int(v_val.max()) + V_PAD)
        if kind == "line_red":
            lo1 = [0,                                         s_lo, v_lo]
            hi1 = [min(15, int(h_val.max()) + H_PAD),        s_hi, v_hi]
            lo2 = [max(160, int(h_val.min()) - H_PAD),       s_lo, v_lo]
            hi2 = [179,                                       s_hi, v_hi]
            return [(lo1, hi1), (lo2, hi2)]
        else:
            h_lo = max(0,   int(h_val.min()) - H_PAD)
            h_hi = min(179, int(h_val.max()) + H_PAD)
            return [([h_lo, s_lo, v_lo], [h_hi, s_hi, v_hi])]

    def build_mask(hsv_frame, ranges):
        mask = None
        for lo, hi in ranges:
            m    = cv2.inRange(hsv_frame, np.array(lo), np.array(hi))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    SYMBOL_BAND_RANGES = {
        "symbol_hazard":  [([HUE_YELLOW[0],    S_MIN, V_MIN], [HUE_YELLOW[1],    255, 255])],
        "symbol_recycle": [([HUE_GREEN[0],     S_MIN, V_MIN], [HUE_GREEN[1],     255, 255])],
        "symbol_finger":  [([HUE_PURPLE[0],    S_MIN, V_MIN], [HUE_PURPLE[1],    255, 255])],
        "symbol_qr":      [([HUE_CYAN_BLUE[0], S_MIN, V_MIN], [HUE_CYAN_BLUE[1], 255, 255])],
        "symbol_hand":    [([HUE_GREEN[0],     S_MIN, V_MIN], [HUE_GREEN[1],     255, 255])],
    }

    def apply_line(kind, ranges):
        if kind == "line_red":
            (lo1, hi1), (lo2, hi2) = ranges[0], ranges[1]
            global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
            RED_LO_H_MAX = hi1[0];  RED_HI_H_MIN = lo2[0]
            RED_S_MIN    = lo1[1];  RED_V_MIN    = lo1[2]
            print(f"  Red: lo_max={RED_LO_H_MAX} hi_min={RED_HI_H_MIN} "
                  f"S>={RED_S_MIN} V>={RED_V_MIN}")
        else:
            lo, hi = ranges[0]
            global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN
            YEL_H_MIN = lo[0];  YEL_H_MAX = hi[0]
            YEL_S_MIN = lo[1];  YEL_V_MIN = lo[2]
            print(f"  Yellow: H={YEL_H_MIN}-{YEL_H_MAX} S>={YEL_S_MIN} V>={YEL_V_MIN}")

    def apply_symbol(kind, samples):
        global SYM_HAZARD_YELLOW_MIN, SYM_FINGER_PURPLE_MIN
        global SYM_HAND_GREEN_MIN, SYM_HAND_VAL_MAX
        global SYM_RECYCLE_GREEN_MIN, SYM_RECYCLE_VAL_MIN
        global SYM_QR_CB_MIN, SYM_QR_PURPLE_MAX, SYM_QR_SAT_MAX, SYM_QR_GREEN_MAX
        global SYM_FINGER_FB_RED_MIN, SYM_FINGER_FB_CB_MIN, SYM_FINGER_FB_PURPLE_MIN

        arr      = np.array(samples, dtype=float)
        h        = arr[:, 0];  s = arr[:, 1];  v = arr[:, 2]
        total    = len(h)
        sat_mask = s > SAT_THRESHOLD

        def frac(lo, hi):
            return float(((h >= lo) & (h <= hi) & sat_mask).sum()) / total

        yellow    = frac(*HUE_YELLOW)
        green     = frac(*HUE_GREEN)
        cyan_blue = frac(*HUE_CYAN_BLUE)
        purple    = frac(*HUE_PURPLE)
        red       = frac(*HUE_RED_LO) + frac(*HUE_RED_HI)
        val_mean  = float(v.mean())
        sat_mean  = float(s.mean())

        if kind == "symbol_hazard":
            SYM_HAZARD_YELLOW_MIN = yellow * MARGIN
            print(f"  Hazard: yellow>={SYM_HAZARD_YELLOW_MIN:.3f} (measured {yellow:.3f})")
        elif kind == "symbol_recycle":
            SYM_RECYCLE_GREEN_MIN = green * MARGIN
            SYM_RECYCLE_VAL_MIN   = val_mean * 0.9
            print(f"  Recycle: green>={SYM_RECYCLE_GREEN_MIN:.3f} valM>={SYM_RECYCLE_VAL_MIN:.0f}")
        elif kind == "symbol_finger":
            SYM_FINGER_PURPLE_MIN    = max(purple    * MARGIN,       0.005)
            SYM_FINGER_FB_RED_MIN    = max(red       * MARGIN,       0.005)
            SYM_FINGER_FB_CB_MIN     = max(cyan_blue * MARGIN,       0.010)
            SYM_FINGER_FB_PURPLE_MIN = max(purple    * MARGIN * 0.5, 0.003)
            print(f"  Finger: purple>={SYM_FINGER_PURPLE_MIN:.3f} CB>={SYM_FINGER_FB_CB_MIN:.3f}")
        elif kind == "symbol_qr":
            SYM_QR_CB_MIN     = cyan_blue * MARGIN
            SYM_QR_SAT_MAX    = sat_mean  * 1.5
            SYM_QR_GREEN_MAX  = max(green  * 1.5, 0.05)
            SYM_QR_PURPLE_MAX = max(purple * 1.5, 0.01)
            print(f"  QR: CB>={SYM_QR_CB_MIN:.3f} satM<={SYM_QR_SAT_MAX:.0f}")
        elif kind == "symbol_hand":
            SYM_HAND_GREEN_MIN = green    * MARGIN
            SYM_HAND_VAL_MAX   = val_mean * 1.15
            print(f"  Hand: green>={SYM_HAND_GREEN_MIN:.3f} valM<={SYM_HAND_VAL_MAX:.0f}")

    def draw_overlay(frame_bgr, title, hint, samples, mask):
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        if mask is not None:
            tint          = np.zeros_like(vis)
            tint[:, :, 1] = 200
            vis[mask > 0] = cv2.addWeighted(vis, 0.4, tint, 0.6, 0)[mask > 0]
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, 78), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, vis, 0.45, 0, vis)
        cv2.putText(vis, f"Calibrating: {title}  ({len(samples)} samples)",
                    (8, 20), FONT, 0.52, (0, 255, 255), 1)
        cv2.putText(vis, hint,
                    (8, 40), FONT, 0.42, (200, 200, 200), 1)
        cv2.putText(vis, "CLICK on the colour  |  S=save & next  |  R=reset  |  Q=quit",
                    (8, 58), FONT, 0.40, (200, 200, 200), 1)
        cv2.putText(vis, "Cyan tint = currently matched pixels",
                    (8, 74), FONT, 0.36, (150, 255, 150), 1)
        return vis

    WIN = "Calibration"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, FRAME_W, FRAME_H)
    cv2.setMouseCallback(WIN, on_click, mouse_data)
    print("\n[CALIB] Click directly on the colour shown. S=save R=reset Q=quit.\n")

    for key, title, hint, kind in SEQUENCE:
        mouse_data["samples"] = []
        print(f"  --> {title}: {hint}")
        while True:
            frame = picam2_obj.capture_array()
            hsv               = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
            mouse_data["hsv"] = hsv
            samples           = mouse_data["samples"]
            if kind.startswith("line"):
                ranges = samples_to_range(samples, kind)
                mask   = build_mask(hsv, ranges) if ranges else None
            else:
                band_ranges = SYMBOL_BAND_RANGES.get(kind, [])
                mask        = build_mask(hsv, band_ranges) if band_ranges else None
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            vis       = draw_overlay(frame_bgr, title, hint, samples, mask)
            cv2.imshow(WIN, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('s'), ord('S')):
                if not samples:
                    print("  No samples yet — click on the colour first.")
                    continue
                if kind.startswith("line"):
                    apply_line(kind, samples_to_range(samples, kind))
                else:
                    apply_symbol(kind, samples)
                print(f"  Saved {title}. Moving on...\n")
                break
            elif k in (ord('r'), ord('R')):
                mouse_data["samples"] = []
                print(f"  Reset. Click again for {title}.")
            elif k in (ord('q'), ord('Q')):
                print("\n[CALIB] Quitting early -- saving what was collected.")
                if samples:
                    if kind.startswith("line"):
                        apply_line(kind, samples_to_range(samples, kind))
                    else:
                        apply_symbol(kind, samples)
                cv2.destroyWindow(WIN)
                return

    cv2.destroyWindow(WIN)
    print("[CALIB] All items done.\n")


# ===========================================================================
# CALIBRATION -- LINES-ONLY CLICK-TO-SAMPLE
# ===========================================================================

def sample_calibrate_lines_only():
    global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
    global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN

    H_PAD  = 15
    S_PAD  = 40
    V_PAD  = 50
    S_MIN  = 30
    V_MIN  = 30

    FULL_SEQUENCE = [
        ("line_red",    "Red line",    "Click on the RED section of the track",    "line_red"),
        ("line_yellow", "Yellow line", "Click on the YELLOW section of the track", "line_yellow"),
    ]
    if LINE_COLOR == 'red':
        SEQUENCE = [s for s in FULL_SEQUENCE if s[0] == "line_red"]
    elif LINE_COLOR == 'yellow':
        SEQUENCE = [s for s in FULL_SEQUENCE if s[0] == "line_yellow"]
    else:
        SEQUENCE = FULL_SEQUENCE

    mouse_data = {"hsv": None, "samples": []}

    def on_click(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        hsv = param["hsv"]
        if hsv is None:
            return
        h, w = hsv.shape[:2]
        x1, y1 = max(0, x - 2), max(0, y - 2)
        x2, y2 = min(w, x + 3), min(h, y + 3)
        patch = hsv[y1:y2, x1:x2].reshape(-1, 3)
        for px in patch:
            param["samples"].append(px.tolist())
        print(f"  sampled ({x},{y}) -> HSV {hsv[y, x].tolist()}  "
              f"({len(param['samples'])} samples total)")

    def samples_to_range(samples, kind):
        if not samples:
            return []
        arr   = np.array(samples, dtype=float)
        h_val = arr[:, 0];  s_val = arr[:, 1];  v_val = arr[:, 2]
        s_lo  = max(S_MIN, int(s_val.min()) - S_PAD)
        s_hi  = min(255,   int(s_val.max()) + S_PAD)
        v_lo  = max(V_MIN, int(v_val.min()) - V_PAD)
        v_hi  = min(255,   int(v_val.max()) + V_PAD)
        if kind == "line_red":
            lo1 = [0,                                         s_lo, v_lo]
            hi1 = [min(15, int(h_val.max()) + H_PAD),        s_hi, v_hi]
            lo2 = [max(160, int(h_val.min()) - H_PAD),       s_lo, v_lo]
            hi2 = [179,                                       s_hi, v_hi]
            return [(lo1, hi1), (lo2, hi2)]
        else:
            h_lo = max(0,   int(h_val.min()) - H_PAD)
            h_hi = min(179, int(h_val.max()) + H_PAD)
            return [([h_lo, s_lo, v_lo], [h_hi, s_hi, v_hi])]

    def build_mask(hsv_frame, ranges):
        mask = None
        for lo, hi in ranges:
            m    = cv2.inRange(hsv_frame, np.array(lo), np.array(hi))
            mask = m if mask is None else cv2.bitwise_or(mask, m)
        return mask

    def apply_line(kind, ranges):
        if kind == "line_red":
            (lo1, hi1), (lo2, hi2) = ranges[0], ranges[1]
            global RED_LO_H_MAX, RED_HI_H_MIN, RED_S_MIN, RED_V_MIN
            RED_LO_H_MAX = hi1[0];  RED_HI_H_MIN = lo2[0]
            RED_S_MIN    = lo1[1];  RED_V_MIN    = lo1[2]
            print(f"  Red: lo_max={RED_LO_H_MAX} hi_min={RED_HI_H_MIN} "
                  f"S>={RED_S_MIN} V>={RED_V_MIN}")
        else:
            lo, hi = ranges[0]
            global YEL_H_MIN, YEL_H_MAX, YEL_S_MIN, YEL_V_MIN
            YEL_H_MIN = lo[0];  YEL_H_MAX = hi[0]
            YEL_S_MIN = lo[1];  YEL_V_MIN = lo[2]
            print(f"  Yellow: H={YEL_H_MIN}-{YEL_H_MAX} S>={YEL_S_MIN} V>={YEL_V_MIN}")

    def draw_overlay(frame_bgr, title, hint, samples, mask):
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        if mask is not None:
            tint          = np.zeros_like(vis)
            tint[:, :, 1] = 200
            vis[mask > 0] = cv2.addWeighted(vis, 0.4, tint, 0.6, 0)[mask > 0]
        overlay = vis.copy()
        cv2.rectangle(overlay, (0, 0), (w, 78), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, vis, 0.45, 0, vis)
        cv2.putText(vis, f"Calibrating: {title}  ({len(samples)} samples)",
                    (8, 20), FONT, 0.52, (0, 255, 255), 1)
        cv2.putText(vis, hint,
                    (8, 40), FONT, 0.42, (200, 200, 200), 1)
        cv2.putText(vis, "CLICK on the colour  |  S=save & next  |  R=reset  |  Q=quit",
                    (8, 58), FONT, 0.40, (200, 200, 200), 1)
        cv2.putText(vis, "Cyan tint = currently matched pixels",
                    (8, 74), FONT, 0.36, (150, 255, 150), 1)
        return vis

    WIN = "Calibration -- Line Colours"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, FRAME_W, FRAME_H)
    cv2.setMouseCallback(WIN, on_click, mouse_data)
    print("\n[CALIB] Point camera at the coloured line section.")
    print("        Click on the colour -> S=save/next  R=reset  Q=quit\n")

    for key, title, hint, kind in SEQUENCE:
        mouse_data["samples"] = []
        print(f"  --> {title}: {hint}")
        while True:
            frame = picam2_obj.capture_array()
            hsv               = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
            mouse_data["hsv"] = hsv
            samples           = mouse_data["samples"]
            ranges = samples_to_range(samples, kind)
            mask   = build_mask(hsv, ranges) if ranges else None
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            vis       = draw_overlay(frame_bgr, title, hint, samples, mask)
            cv2.imshow(WIN, vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord('s'), ord('S')):
                if not samples:
                    print("  No samples yet -- click on the colour first.")
                    continue
                apply_line(kind, samples_to_range(samples, kind))
                print(f"  Saved {title}. Moving on...\n")
                break
            elif k in (ord('r'), ord('R')):
                mouse_data["samples"] = []
                print(f"  Reset. Click again for {title}.")
            elif k in (ord('q'), ord('Q')):
                print("\n[CALIB] Quitting early -- saving what was collected.")
                if samples:
                    apply_line(kind, samples_to_range(samples, kind))
                cv2.destroyWindow(WIN)
                return

    cv2.destroyWindow(WIN)
    print("[CALIB] Line colour calibration done.\n")


# ===========================================================================
# CALIBRATION -- MAIN MENU
# ===========================================================================

def ask_calibration():
    if LINE_COLOR == 'black':
        print("\n+------------------------------------------------------+")
        print("|                    Calibration                      |")
        print("+------------------------------------------------------+")
        print("|  1. Sliders   (black adaptive-threshold live view)   |")
        print("|  2. Load calibration.json                           |")
        print("|  3. Use built-in defaults / skip                    |")
        print("+------------------------------------------------------+")
        while True:
            raw = input("Choice [1-3]: ").strip()
            if raw == '2':
                load_calibration()
                return
            if raw == '3':
                print("[INFO] Using built-in defaults.\n")
                return
            if raw == '1':
                break
            print(f"  Invalid: {raw!r} -- enter 1, 2, or 3.")
        print("\n--- Black line (adaptive threshold) ---")
        _calib_black()
        save_raw = input("Save to calibration.json? [y/N]: ").strip().lower()
        if save_raw == 'y':
            save_calibration()

    else:
        colour_desc = {
            'red':    'Red',
            'yellow': 'Yellow',
            'both':   'Red + Yellow',
        }[LINE_COLOR]
        print("\n+------------------------------------------------------+")
        print("|                    Calibration                      |")
        print("+------------------------------------------------------+")
        print("|  1. Calibrate  (sliders: black -> click: colour)    |")
        print("|  2. Load calibration.json                           |")
        print("|  3. Use built-in defaults / skip                    |")
        print("+------------------------------------------------------+")
        while True:
            raw = input("Choice [1-3]: ").strip()
            if raw == '2':
                load_calibration()
                return
            if raw == '3':
                print("[INFO] Using built-in defaults.\n")
                return
            if raw == '1':
                break
            print(f"  Invalid: {raw!r} -- enter 1, 2, or 3.")

        print("\n--- Step 1 of 2: Black line (adaptive threshold sliders) ---")
        _calib_black()

        print(f"\n--- Step 2 of 2: {colour_desc} line (click-to-sample) ---")
        sample_calibrate_lines_only()

        save_raw = input("Save all to calibration.json? [y/N]: ").strip().lower()
        if save_raw == 'y':
            save_calibration()

    print("[INFO] Calibration complete.\n")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    global pid_integral, pid_last_error, last_error
    global robot_state, state_timer, symbol_cooldown, LINE_COLOR
    global COLOR_PRIORITY_MODE, yolo_model

    LINE_COLOR = get_line_color_choice()
    if LINE_COLOR != 'black':
        get_color_priority_choice()

    setup()
    init_camera()

    # Load YOLO-NCNN model
    print(f"[INFO] Loading YOLO-NCNN model from {YOLO_MODEL_PATH} ...")
    try:
        yolo_model = YOLO(YOLO_MODEL_PATH, task="detect")
        print("[INFO] YOLO model loaded.\n")
    except Exception as e:
        print(f"[WARN] Could not load YOLO model: {e}")
        print("[WARN] Continuing without YOLO -- hazard/recycle detection disabled.\n")
        yolo_model = None

    print("=" * 60)
    print("  Line Follower + YOLO-NCNN Symbol Detector")
    print("  YOLO classes: 0=Button, 1=Halt, 2=Hazard, 3=Recycle")
    print("  HOG classes : arrow_left/right, hand, qr, finger")
    print(f"  HOG_MIN_SCORE={HOG_MIN_SCORE}  YOLO_CONF={YOLO_CONF_THRESH}")
    print("=" * 60)

    load_templates(TEMPLATE_DIR)
    ask_calibration()
    self_test(TEMPLATE_DIR)

    pid_integral    = 0.0
    pid_last_error  = 0.0
    last_error      = 0.0
    robot_state     = STATE_FOLLOW
    state_timer     = 0
    symbol_cooldown = 0

    red_last_error  = 0.0
    prev_on_colour  = False

    pending_label     = None
    pending_since     = 0.0
    pending_last_seen = 0.0
    displayed_label   = None
    debug_mode        = False
    cal_idx           = 0
    last_frame        = None
    last_crop         = None
    sym_rule          = None
    roi_stats         = None
    shape_feats       = None

    # Last confirmed YOLO detection for HUD display
    yolo_label_display = None

    fourcc     = cv2.VideoWriter_fourcc(*'XVID')
    out        = cv2.VideoWriter('robot_run.avi',        fourcc, 30.0, (FRAME_W, FRAME_H))
    out_binary = cv2.VideoWriter('robot_run_binary.avi', fourcc, 30.0, (FRAME_W, FRAME_H))

    print(f"[INFO] Running | line={LINE_COLOR}  Kp={KP} Ki={KI} Kd={KD} base={BASE_SPEED}")
    print("[INFO] Keys: q=quit  d=debug  c=cal snapshot\n")

    try:
        while True:
            frame = picam2_obj.capture_array()   # RGB from camera
            last_frame = frame.copy()
            frame_eq, binary, _on_colour = preprocess_line(frame)

            img_h, img_w = binary.shape
            half  = img_h // 2
            third = img_w // 3

            band_top      = int(img_h * 0.55)
            band_bot      = int(img_h * 0.90)
            lookahead_top = int(img_h * 0.05)
            lookahead_bot = int(img_h * 0.45)

            track_roi     = binary[band_top:band_bot,           :]
            left_roi      = binary[half:img_h,                  0:third]
            right_roi     = binary[half:img_h,                  2*third:img_w]
            lookahead_roi = binary[lookahead_top:lookahead_bot,  :]

            track_px     = cv2.countNonZero(track_roi)
            left_px      = cv2.countNonZero(left_roi)
            right_px     = cv2.countNonZero(right_roi)
            lookahead_px = cv2.countNonZero(lookahead_roi)

            if lookahead_px < MIN_PIXELS // 2:
                pid_integral = 0.0

            # ── YOLO detection (hazard / recycle) ────────────────────────────
            # Run on the native RGB frame; no colour-space conversion needed.
            yolo_label, yolo_box = run_yolo(frame)
            yolo_label_display   = yolo_label  # keep for HUD

            # ── HOG detection (arrow / hand / qr / finger) ───────────────────
            frame_bgr   = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            sym_roi     = find_symbol_roi(frame_bgr)
            hog_label   = None
            sym_rule    = None
            roi_stats   = None
            shape_feats = None
            last_crop   = None

            if sym_roi is not None:
                sx, sy, sw, sh = sym_roi
                crop_bgr    = frame_bgr[sy:sy + sh, sx:sx + sw]
                last_crop   = crop_bgr.copy()
                roi_stats   = color_stats(crop_bgr)
                shape_feats = extract_shape_features(crop_bgr)
                hog_label, sym_rule = classify_hog(crop_bgr, shape_feats)

            # ── Merge: YOLO takes priority for hazard/recycle ─────────────────
            # If YOLO detected something, use it; otherwise fall back to HOG.
            # This prevents double-firing: HOG won't mis-classify those two.
            if yolo_label is not None:
                raw_label = yolo_label
                sym_rule  = f"yolo:{yolo_label}"
            else:
                raw_label = hog_label

            # ── Wall-clock symbol confirmation ────────────────────────────────
            now_ts          = time.monotonic()
            confirmed_label = None

            if raw_label is not None:
                if raw_label == pending_label:
                    pending_last_seen = now_ts
                else:
                    pending_label     = raw_label
                    pending_since     = now_ts
                    pending_last_seen = now_ts
                displayed_label = raw_label
                if (now_ts - pending_since) >= SYMBOL_CONFIRM_SECONDS:
                    confirmed_label = pending_label
            else:
                if (pending_label is not None
                        and (now_ts - pending_last_seen) > SYMBOL_MISS_TOLERANCE_SECONDS):
                    pending_label     = None
                    pending_since     = 0.0
                    pending_last_seen = 0.0

            if (robot_state == STATE_FOLLOW
                    and symbol_cooldown == 0
                    and confirmed_label is not None):
                new_state, duration = trigger_action(
                    confirmed_label, frame=last_frame, crop=last_crop
                )
                if new_state is not None:
                    robot_state       = new_state
                    state_timer       = duration
                    pid_integral      = 0.0
                    pid_last_error    = 0.0
                    pending_label     = None
                    pending_since     = 0.0
                    pending_last_seen = 0.0
                    print(f"  [ACTION] {confirmed_label!r} -> {robot_state} "
                          f"({duration} frames / ~{duration/50:.1f} s)")

            # ── Red-line momentum ─────────────────────────────────────────────
            if LINE_COLOR in ('red', 'both'):
                if _on_colour:
                    red_last_error = last_error
                elif prev_on_colour:
                    last_error = red_last_error
                    print(f'  [RED->BLACK] momentum bias last_error={last_error:+.3f}')
            prev_on_colour = _on_colour

            # ── Motor output ──────────────────────────────────────────────────
            ls = rs = 0

            if robot_state == STATE_STOP:
                stop_motors()
            elif robot_state == STATE_SPIN:
                ls, rs = TURN_SPEED, -TURN_SPEED
                set_motors(ls, rs)
            elif robot_state == STATE_TURN_L:
                ls, rs = -TURN_SPEED, TURN_SPEED
                set_motors(ls, rs)
            elif robot_state == STATE_TURN_R:
                ls, rs = TURN_SPEED, -TURN_SPEED
                set_motors(ls, rs)
            elif robot_state == STATE_SLOW:
                if track_px > MIN_PIXELS:
                    M = cv2.moments(track_roi)
                    if M["m00"] > MIN_PIXELS:
                        cx    = M["m10"] / M["m00"]
                        error = (cx - img_w / 2.0) / (img_w / 2.0)
                    else:
                        error = 0
                    last_error = error
                    correction = pid_compute(error)
                    ls = SLOW_SPEED * (1 - correction)
                    rs = SLOW_SPEED * (1 + correction)
                else:
                    ls = rs = SLOW_SPEED
                set_motors(ls, rs)
            else:   # STATE_FOLLOW
                if track_px > MIN_PIXELS:
                    M = cv2.moments(track_roi)
                    if M["m00"] > MIN_PIXELS:
                        cx    = M["m10"] / M["m00"]
                        error = (cx - img_w / 2.0) / (img_w / 2.0)
                    else:
                        error = 0
                    last_error = error
                    correction = pid_compute(error)
                    ls = BASE_SPEED * (1 - correction)
                    rs = BASE_SPEED * (1 + correction)
                elif left_px > MIN_PIXELS:
                    last_error = -1.0;  ls, rs = MIN_MOTOR_SPEED, TURN_SPEED
                elif right_px > MIN_PIXELS:
                    last_error = 1.0;   ls, rs = TURN_SPEED, MIN_MOTOR_SPEED
                else:
                    if last_error >= 0:  ls, rs = TURN_SPEED,  -TURN_SPEED
                    else:                ls, rs = -TURN_SPEED,   TURN_SPEED
                set_motors(ls, rs)

            # ── Tick timers ───────────────────────────────────────────────────
            if robot_state != STATE_FOLLOW:
                state_timer -= 1
                if state_timer <= 0:
                    robot_state       = STATE_FOLLOW
                    symbol_cooldown   = COOLDOWN_FRAMES
                    pending_label     = None
                    pending_since     = 0.0
                    pending_last_seen = 0.0
                    displayed_label   = None
                    print("  [STATE] -> LINE_FOLLOW")
            if symbol_cooldown > 0:
                symbol_cooldown -= 1

            # ── Debug overlay ─────────────────────────────────────────────────
            cv2.line(frame_eq, (0, band_top),      (img_w, band_top),      (0, 255, 0), 1)
            cv2.line(frame_eq, (0, band_bot),       (img_w, band_bot),      (0, 255, 0), 1)
            cv2.line(frame_eq, (third, half),       (third, img_h),         (255, 0, 0), 1)
            cv2.line(frame_eq, (2*third, half),     (2*third, img_h),       (255, 0, 0), 1)
            cv2.line(frame_eq, (0, lookahead_top),  (img_w, lookahead_top), (0, 255, 255), 1)
            cv2.line(frame_eq, (0, lookahead_bot),  (img_w, lookahead_bot), (0, 255, 255), 1)

            if track_px > MIN_PIXELS:
                Mc = cv2.moments(track_roi)
                if Mc["m00"] > MIN_PIXELS:
                    cx_d = int(Mc["m10"] / Mc["m00"])
                    cy_d = int(Mc["m01"] / Mc["m00"]) + band_top
                    cv2.circle(frame_eq, (cx_d, cy_d), 5, (0, 0, 255), -1)

            # Draw HOG detection box
            if sym_roi is not None and displayed_label is not None and yolo_label is None:
                draw_detection(frame_eq, displayed_label, sym_roi)

            # Draw YOLO detection box (if present)
            if yolo_label is not None and yolo_box is not None:
                draw_yolo_box(frame_eq, yolo_label, yolo_box)

            cv2.putText(frame_eq, f"L:{ls:+.0f} R:{rs:+.0f} [{robot_state.upper()}]",
                        (5, 15), FONT, 0.4, HUD_COLOR, 1)
            cv2.putText(frame_eq,
                        f"line:{LINE_COLOR}  trk:{track_px}  lk:{lookahead_px}  "
                        f"bs:{BLACK_BLOCK_SIZE} C:{BLACK_C}",
                        (5, 30), FONT, 0.30, HUD_COLOR, 1)
            if displayed_label:
                cv2.putText(frame_eq, f"sym: {displayed_label}",
                            (5, 45), FONT, 0.4, TEXT_COLOR, 1)
            if yolo_label_display:
                cv2.putText(frame_eq, f"YOLO: {yolo_label_display}",
                            (5, 60), FONT, 0.4, (0, 255, 255), 1)
            if pending_label is not None and symbol_cooldown == 0:
                progress = min(1.0, (time.monotonic() - pending_since) / SYMBOL_CONFIRM_SECONDS)
                cv2.putText(frame_eq,
                            f"conf: {pending_label} {int(progress*100)}%",
                            (5, 75), FONT, 0.35, (0, 180, 255), 1)
            if symbol_cooldown > 0:
                cv2.putText(frame_eq, f"cd:{symbol_cooldown}", (5, 90), FONT, 0.35, DBG_COLOR, 1)

            if debug_mode and roi_stats is not None:
                s = roi_stats
                cv2.putText(frame_eq,
                    f"Y={s['yellow']:.2f} G={s['green']:.2f} "
                    f"CB={s['cyan_blue']:.2f} P={s['purple']:.2f}",
                    (5, 105), FONT, 0.3, DBG_COLOR, 1)
                if shape_feats is not None:
                    cv2.putText(frame_eq,
                        f"sol={shape_feats['solidity']:.2f} "
                        f"def={shape_feats['top_def']:.0f}/{shape_feats['second_def']:.0f}",
                        (5, 118), FONT, 0.3, DBG_COLOR, 1)
                if sym_rule:
                    cv2.putText(frame_eq, f"rule: {sym_rule}", (5, 131), FONT, 0.3, DBG_COLOR, 1)

            cv2.imshow("Robot", frame_eq)
            cv2.imshow("Binary", binary)
            out.write(cv2.cvtColor(frame_eq, cv2.COLOR_RGB2BGR))
            out_binary.write(cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                out.release(); out_binary.release()
                print("[INFO] Video saved.")
                break
            elif key == ord('d'):
                debug_mode = not debug_mode
                print(f"[INFO] debug: {debug_mode}")
            elif key == ord('c'):
                Path("cal").mkdir(parents=True, exist_ok=True)
                cv2.imwrite(f"cal/raw_{cal_idx:03d}.jpg",
                            cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                cv2.imwrite(f"cal/annot_{cal_idx:03d}.jpg",
                            cv2.cvtColor(frame_eq, cv2.COLOR_RGB2BGR))
                with open(f"cal/stats_{cal_idx:03d}.txt", "w") as fh:
                    fh.write(f"label={displayed_label}\nrule={sym_rule}\n"
                             f"roi={sym_roi}\n"
                             f"black_block_size={BLACK_BLOCK_SIZE}  black_c={BLACK_C}\n")
                    if roi_stats:
                        for k, v in roi_stats.items(): fh.write(f"color_{k}={v}\n")
                    if shape_feats:
                        for k, v in shape_feats.items(): fh.write(f"shape_{k}={v}\n")
                print(f"[INFO] Saved cal/raw_{cal_idx:03d}.jpg")
                cal_idx += 1

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        out.release(); out_binary.release()
        cleanup()


if __name__ == "__main__":
    main()
