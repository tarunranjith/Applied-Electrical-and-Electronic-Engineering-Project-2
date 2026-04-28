import RPi.GPIO as GPIO
import time
import cv2
import numpy as np
from picamera2 import Picamera2

# ===== PINS =====
ENA = 18;  IN3 = 11;  IN4 = 16   # Left motor enable and direction pins
ENB = 40;  IN1 = 36;  IN2 = 38   # Right motor enable and direction pins

# ===== CONFIGURATION =====
PWM_FREQUENCY = 1000  # PWM frequency in Hz

# Camera resolution
FRAME_W = 320
FRAME_H = 240

# Minimum number of white pixels required to consider a line detected
MIN_PIXELS = 100

# Motor speed parameters (duty cycle %)
BASE_SPEED      = 100   # Default forward cruising speed
MAX_SPEED       = 100   # Maximum allowable duty cycle
TURN_SPEED      = 80    # Speed used for recovery and search turns
MIN_MOTOR_SPEED = 40    # Minimum speed below which motors will not move

# PID controller gains
KP = 1.5    # Proportional gain
KI = 0.005  # Integral gain
KD = 0.4    # Derivative gain
I_MAX = 300 # Integral clamp limit to prevent windup

# ===== GLOBALS =====
pwm_a = None
pwm_b = None
picam2 = None
pid_integral    = 0.0   # Accumulated integral term
pid_last_error  = 0.0   # Previous error value for derivative calculation
last_error      = 0.0   # Last known error used for spin direction during line loss


# ===== SETUP =====

def setup():
    """Initialise GPIO pins and start PWM on both motor channels."""
    global pwm_a, pwm_b
    GPIO.setmode(GPIO.BOARD)
    GPIO.setwarnings(False)
    GPIO.setup([ENA, IN1, IN2, ENB, IN3, IN4], GPIO.OUT)
    pwm_a = GPIO.PWM(ENA, PWM_FREQUENCY)
    pwm_b = GPIO.PWM(ENB, PWM_FREQUENCY)
    pwm_a.start(0)
    pwm_b.start(0)


def cleanup():
    """Stop motors, release camera, and clean up GPIO and OpenCV resources."""
    stop()
    if picam2 is not None:
        picam2.stop()
    GPIO.cleanup()
    cv2.destroyAllWindows()


def init_camera():
    """Initialise the Picamera2 instance and allow auto-exposure to settle."""
    global picam2
    if picam2 is None:
        picam2 = Picamera2()
        cfg = picam2.create_preview_configuration(
            main={"size": (FRAME_W, FRAME_H), "format": "BGR888"}
        )
        picam2.configure(cfg)
        picam2.start()
        time.sleep(1)  # Wait for auto-exposure and white balance to stabilise


# ===== MOTORS =====

def stop():
    """Set all motor direction pins low and zero both PWM channels."""
    GPIO.output([IN1, IN2, IN3, IN4], GPIO.LOW)
    pwm_a.ChangeDutyCycle(0)
    pwm_b.ChangeDutyCycle(0)


def apply_speed_floor(speed):
    """
    Enforce a minimum motor speed threshold.
    Any speed below MIN_MOTOR_SPEED is treated as zero to prevent
    the motors from receiving a duty cycle too low to overcome static friction.
    """
    if abs(speed) < MIN_MOTOR_SPEED:
        return 0
    return speed


def set_motors(left, right):
    """
    Set left and right motor speeds and directions.
    Clamps both values to the valid duty cycle range, applies the speed floor,
    and sets direction pins accordingly before updating PWM duty cycles.
    """
    left  = apply_speed_floor(max(-MAX_SPEED, min(MAX_SPEED, left)))
    right = apply_speed_floor(max(-MAX_SPEED, min(MAX_SPEED, right)))

    # Set left motor direction
    if left >= 0:
        GPIO.output(IN1, GPIO.LOW);  GPIO.output(IN2, GPIO.HIGH)
    else:
        GPIO.output(IN1, GPIO.HIGH); GPIO.output(IN2, GPIO.LOW)

    # Set right motor direction
    if right >= 0:
        GPIO.output(IN3, GPIO.LOW);  GPIO.output(IN4, GPIO.HIGH)
    else:
        GPIO.output(IN3, GPIO.HIGH); GPIO.output(IN4, GPIO.LOW)

    pwm_a.ChangeDutyCycle(abs(left))
    pwm_b.ChangeDutyCycle(abs(right))


# ===== IMAGE PROCESSING =====

def preprocess(frame):
    """
    Apply CLAHE normalisation followed by adaptive Gaussian thresholding
    to produce a binary mask highlighting the black line.

    CLAHE is applied to the V channel in HSV space to normalise local contrast
    across the frame, improving consistency under uneven or shadowed lighting.
    Adaptive thresholding then segments the dark line as white pixels in the
    output mask. Morphological opening removes small noise blobs caused by
    shadows, surface texture, or track seams.

    Returns the contrast-enhanced frame and the binary mask.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v_eq = clahe.apply(v)
    frame_eq = cv2.cvtColor(cv2.merge([h, s, v_eq]), cv2.COLOR_HSV2BGR)

    gray = cv2.cvtColor(frame_eq, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=101,
        C=40,
    )

    # Morphological opening to remove isolated noise blobs
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    return frame_eq, binary


# ===== PID =====

def pid_compute(error):
    """
    Compute the PID correction output from the current normalised error.

    Proportional term responds to the current deviation.
    Integral term accumulates error over time to correct persistent bias.
    Derivative term reacts to the rate of change of error to damp oscillations.
    The integral is clamped to I_MAX to prevent windup during line loss.
    """
    global pid_integral, pid_last_error

    P = error
    pid_integral = max(-I_MAX, min(I_MAX, pid_integral + error))
    I = pid_integral
    D = error - pid_last_error
    pid_last_error = error

    return (KP * P) + (KI * I) + (KD * D)


# ===== MAIN =====

def main():
    global pid_integral, pid_last_error, last_error

    setup()
    init_camera()
    pid_integral   = 0.0
    pid_last_error = 0.0
    last_error     = 0.0

    # Initialise video writers for recording the run
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('robot_run.avi', fourcc, 30.0, (FRAME_W, FRAME_H))
    out_binary = cv2.VideoWriter('robot_run_Binary.avi', fourcc, 30.0, (FRAME_W, FRAME_H))

    print(f"PID Line Follower | Kp={KP} Ki={KI} Kd={KD} Base={BASE_SPEED}")
    print("Press 'q' to stop.\n")

    try:
        while True:
            frame = picam2.capture_array()
            frame_eq, binary = preprocess(frame)

            img_h, img_w = binary.shape
            half  = img_h // 2
            third = img_w // 3

            # Primary tracking band spanning the lower portion of the frame
            band_top = int(img_h * 0.55)
            band_bot = int(img_h * 0.90)

            # Lookahead band in the upper portion of the frame used to detect
            # upcoming corners and reset integral windup preemptively
            lookahead_top = int(img_h * 0.10)
            lookahead_bot = int(img_h * 0.30)

            # Extract ROIs from the binary mask
            track_roi     = binary[band_top:band_bot, :]
            left_roi      = binary[half:img_h, 0:third]
            right_roi     = binary[half:img_h, 2*third:img_w]
            lookahead_roi = binary[lookahead_top:lookahead_bot, :]

            # Count white pixels in each region
            track_px     = cv2.countNonZero(track_roi)
            left_px      = cv2.countNonZero(left_roi)
            right_px     = cv2.countNonZero(right_roi)
            lookahead_px = cv2.countNonZero(lookahead_roi)

            # If the lookahead band loses the line, a sharp corner is likely
            # ahead. Reset the integral to prevent accumulated windup from
            # causing overshoot through the turn.
            if lookahead_px < MIN_PIXELS // 2:
                pid_integral = 0.0

            # Steering logic
            if track_px > MIN_PIXELS:
                # Line is visible in the tracking band: compute centroid and run PID
                M = cv2.moments(track_roi)
                if M["m00"] > MIN_PIXELS:
                    cx = M["m10"] / M["m00"]
                    error = (cx - img_w / 2.0) / (img_w / 2.0)
                else:
                    error = 0
                last_error = error
                correction = pid_compute(error)
                ls = BASE_SPEED * (1 - correction)
                rs = BASE_SPEED * (1 + correction)
                print(f"  [PID] err={error:+.3f} corr={correction:+.2f} "
                      f"L={ls:+.1f} R={rs:+.1f}")

            elif left_px > MIN_PIXELS:
                # Line not in tracking band but visible in the left third:
                # steer left to recover
                last_error = -1.0
                ls, rs = MIN_MOTOR_SPEED, TURN_SPEED
                print(f"  [RECOVERY] line detected LEFT  (px={left_px})")

            elif right_px > MIN_PIXELS:
                # Line not in tracking band but visible in the right third:
                # steer right to recover
                last_error = 1.0
                ls, rs = TURN_SPEED, MIN_MOTOR_SPEED
                print(f"  [RECOVERY] line detected RIGHT (px={right_px})")

            else:
                # Line lost in all zones: spin in the direction of last known
                # error to search for the line
                if last_error >= 0:
                    ls, rs = TURN_SPEED, -TURN_SPEED
                    print(f"  [SEARCH] spinning RIGHT (last_err={last_error:+.3f})")
                else:
                    ls, rs = -TURN_SPEED, TURN_SPEED
                    print(f"  [SEARCH] spinning LEFT  (last_err={last_error:+.3f})")

            set_motors(ls, rs)

            # Debug overlay: draw tracking band boundaries in green
            cv2.line(frame_eq, (0, band_top), (img_w, band_top), (0, 255, 0), 1)
            cv2.line(frame_eq, (0, band_bot), (img_w, band_bot), (0, 255, 0), 1)

            # Draw left/right zone boundaries in blue
            cv2.line(frame_eq, (third, half), (third, img_h), (255, 0, 0), 1)
            cv2.line(frame_eq, (2*third, half), (2*third, img_h), (255, 0, 0), 1)

            # Draw lookahead band boundaries in yellow
            cv2.line(frame_eq, (0, lookahead_top), (img_w, lookahead_top), (0, 255, 255), 1)
            cv2.line(frame_eq, (0, lookahead_bot), (img_w, lookahead_bot), (0, 255, 255), 1)

            # Draw detected line centroid as a red dot
            if track_px > MIN_PIXELS and M["m00"] > MIN_PIXELS:
                cy = int(M["m01"] / M["m00"]) + band_top
                cv2.circle(frame_eq, (int(cx), cy), 5, (0, 0, 255), -1)

            # HUD text overlay showing motor speeds and pixel counts
            cv2.putText(frame_eq, f"L:{ls:+.0f} R:{rs:+.0f}", (5, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(frame_eq, f"trk:{track_px} lk:{lookahead_px}",
                        (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

            cv2.imshow("Line Follower", frame_eq)
            cv2.imshow("Binary", binary)
            out.write(frame_eq)
            out_binary.write(binary)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                out.release()
                out_binary.release()
                print("Video saved.")
                break

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cleanup()


if __name__ == "__main__":
    main()
