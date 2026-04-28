import cv2
import numpy as np
from picamera2 import Picamera2
import time

# ===== CONFIGURATION =====

# Camera resolution
FRAME_W = 640
FRAME_H = 480

# Minimum contour area in pixels to be considered a valid shape candidate
SHAPE_MIN_AREA = 1500

# Epsilon multiplier for polygon approximation used in vertex counting
SHAPE_POLY_EPSILON = 0.02

# HSV colour ranges for each detectable shape colour.
# Red requires two ranges to handle the hue wrap-around at 0/180 degrees.
SHAPE_COLOR_RANGES = {
    "Red": [
        (np.array([0,   100, 100]), np.array([10,  255, 255])),
        (np.array([160, 100, 100]), np.array([179, 255, 255]))
    ],
    "Orange": [
        (np.array([10, 100, 100]), np.array([20, 255, 255]))
    ],
    "Yellow": [
        (np.array([20, 100, 100]), np.array([35, 255, 255]))
    ],
    "Green": [
        (np.array([35, 50, 50]), np.array([85, 255, 255]))
    ],
    "Teal": [
        (np.array([85, 50, 50]), np.array([100, 255, 255]))
    ],
    "Blue": [
        (np.array([100, 100, 50]), np.array([130, 255, 255]))
    ],
    "Purple": [
        (np.array([130, 50, 50]), np.array([160, 255, 255]))
    ],
}

# ===== GLOBALS =====
picam2 = None


# ===== CAMERA =====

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
        time.sleep(1)
        print("Camera started.")


def cleanup():
    """Stop camera and destroy all OpenCV windows."""
    if picam2 is not None:
        picam2.stop()
    cv2.destroyAllWindows()


# ===== SHAPE CLASSIFICATION =====

def classify_shape(cnt):
    """
    Classify the geometric shape of a contour using four descriptors:
    circularity, solidity, extent, and vertex count from polygon approximation.
    Convexity defects are also computed to identify concave shapes such as
    stars, crosses, and the major sector (Pac-Man).

    Returns a string label for the detected shape.
    """
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    if peri == 0:
        return "Unknown"

    # Circularity: 1.0 for a perfect circle, lower for irregular shapes
    circularity = 4 * np.pi * area / (peri * peri)

    # Solidity: ratio of contour area to convex hull area
    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0 else 0

    # Extent: ratio of contour area to its bounding rectangle area
    x, y, w, h = cv2.boundingRect(cnt)
    extent = area / (w * h) if (w * h) > 0 else 0

    # Vertex count from polygon approximation
    approx = cv2.approxPolyDP(cnt, SHAPE_POLY_EPSILON * peri, True)
    vertices = len(approx)

    # Convexity defects: count shallow and deep inward dents
    hull_idx = cv2.convexHull(cnt, returnPoints=False)
    num_defects = 0
    deep_defects = 0
    try:
        defects = cv2.convexityDefects(cnt, hull_idx)
        if defects is not None:
            for d in defects[:, 0]:
                depth = d[3] / 256.0
                if depth > 3:
                    num_defects += 1
                if depth > 8:
                    deep_defects += 1
    except cv2.error:
        pass

    # Classification cascade from most distinctive shapes to most generic

    # Shapes with three or more deep defects are either stars or crosses
    if deep_defects >= 3:
        if solidity < 0.65:
            return "Star"
        else:
            return "Cross"

    # A single deep defect with mid-range solidity indicates a major sector
    if deep_defects == 1 and 0.65 < solidity < 0.92:
        return "Pac-Man"

    # Triangles have few vertices, high solidity, and low circularity
    if 3 <= vertices <= 4 and solidity > 0.85 and circularity < 0.7:
        if extent < 0.65:
            return "Triangle"

    # Remaining convex shapes are separated by circularity, vertex count,
    # and extent
    if solidity > 0.90:

        if circularity > 0.82:
            if vertices >= 7:
                return "Octagon"
            return "Circle"

        if 0.60 <= circularity <= 0.80 and vertices > 5:
            return "Semicircle"

        if 4 <= vertices <= 6:
            if extent < 0.65:
                return "Diamond"
            elif 0.65 <= extent < 0.85:
                return "Trapezoid"
            elif extent >= 0.85:
                return "Square"

    return "Unknown"


# ===== SHAPE DETECTION =====

def detect_shapes(frame):
    """
    Detect and classify coloured shapes in a single frame.

    For each colour defined in SHAPE_COLOR_RANGES, an HSV range mask is built
    and morphologically cleaned. Contours are extracted from the mask and any
    contour below SHAPE_MIN_AREA is discarded. Each remaining contour is
    classified and annotated on the frame with a bounding box and label.

    Returns the annotated frame and a list of detected shape dictionaries,
    each containing colour, shape label, bounding box, and area.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    detected = []

    for colour_name, ranges in SHAPE_COLOR_RANGES.items():
        # Build the colour mask, combining multiple ranges where needed
        mask = None
        for lo, hi in ranges:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else cv2.bitwise_or(mask, m)

        # Morphological closing fills gaps within the shape,
        # opening removes noise outside it
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < SHAPE_MIN_AREA:
                continue

            shape = classify_shape(cnt)

            # Draw bounding box and label on the frame
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            label = f"{colour_name} {shape}"
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            detected.append({
                "colour": colour_name,
                "shape":  shape,
                "bbox":   (x, y, w, h),
                "area":   area
            })

    return frame, detected


# ===== MAIN LOOP =====

def main():
    """
    Continuously capture frames and run shape detection on each one.
    Detected shapes are printed to the console and annotated on the display.
    Press 'q' to quit.
    """
    init_camera()
    print("Shape detection running. Press 'q' to stop.\n")

    try:
        while True:
            frame = picam2.capture_array()
            annotated, shapes = detect_shapes(frame.copy())

            if shapes:
                for s in shapes:
                    print(f"  [SHAPE] {s['colour']} {s['shape']} "
                          f"(area={s['area']})")

            cv2.imshow("Shape Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\nInterrupted.")

    finally:
        cleanup()


if __name__ == "__main__":
    main()
