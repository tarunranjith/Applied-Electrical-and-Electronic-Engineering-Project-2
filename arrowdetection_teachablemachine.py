######## Arrow Direction Detection Using Teachable Machine TFLite Model #########
#
# Uses a Teachable Machine image classification model (not object detection)
# to classify the orientation of arrows (up, down, left, right).
# Displays the top prediction and confidence score on the live camera feed.
#
# Model outputs a single tensor of shape [1, num_classes] with confidence scores.

# Import packages
import os
import argparse
import cv2
import numpy as np
import sys
import time
from threading import Thread
import importlib.util

# Define VideoStream class to handle streaming of video from picamera2 in separate processing thread
class VideoStream:
    """Camera object that controls video streaming from the Picamera"""
    def __init__(self, resolution=(640, 480), framerate=30):
        # Initialize the PiCamera2 and the camera image stream
        from picamera2 import Picamera2
        self.stream = Picamera2()
        config = self.stream.create_preview_configuration(
            main={"format": "BGR888", "size": resolution}
        )
        self.stream.configure(config)
        self.stream.start()

        # Read first frame from the stream
        self.frame = self.stream.capture_array()

        # Variable to control when the camera is stopped
        self.stopped = False

    def start(self):
        # Start the thread that reads frames from the video stream
        Thread(target=self.update, args=()).start()
        return self

    def update(self):
        # Keep looping indefinitely until the thread is stopped
        while True:
            # If the camera is stopped, stop the thread
            if self.stopped:
                # Close camera resources
                self.stream.stop()
                return

            # Otherwise, grab the next frame from the stream
            self.frame = self.stream.capture_array()

    def read(self):
        # Return the most recent frame
        return self.frame

    def stop(self):
        # Indicate that the camera and thread should be stopped
        self.stopped = True

# Define and parse input arguments
parser = argparse.ArgumentParser()
parser.add_argument('--modeldir', help='Folder the .tflite file is located in',
                    required=True)
parser.add_argument('--graph', help='Name of the .tflite file, if different than model.tflite',
                    default='model.tflite')
parser.add_argument('--labels', help='Name of the labelmap file, if different than labels.txt',
                    default='labels.txt')
parser.add_argument('--threshold', help='Minimum confidence threshold for displaying result',
                    default=0.5)
parser.add_argument('--resolution', help='Desired webcam resolution in WxH.',
                    default='1280x720')

args = parser.parse_args()

MODEL_NAME = args.modeldir
GRAPH_NAME = args.graph
LABELMAP_NAME = args.labels
min_conf_threshold = float(args.threshold)
resW, resH = args.resolution.split('x')
imW, imH = int(resW), int(resH)

# Import TensorFlow libraries
pkg = importlib.util.find_spec('tflite_runtime')
if pkg:
    from tflite_runtime.interpreter import Interpreter
else:
    from tensorflow.lite.python.interpreter import Interpreter

# Get path to current working directory
CWD_PATH = os.getcwd()

# Path to .tflite file
PATH_TO_CKPT = os.path.join(CWD_PATH, MODEL_NAME, GRAPH_NAME)

# Path to label map file
PATH_TO_LABELS = os.path.join(CWD_PATH, MODEL_NAME, LABELMAP_NAME)

# Load the label map
# Teachable Machine labels are formatted as "0 classname", so strip the index prefix
with open(PATH_TO_LABELS, 'r') as f:
    raw = [line.strip() for line in f.readlines()]

labels = []
for line in raw:
    parts = line.split(' ', 1)
    labels.append(parts[1] if len(parts) == 2 else parts[0])

print(f"Loaded {len(labels)} labels: {labels}")

# Load the TFLite model
interpreter = Interpreter(model_path=PATH_TO_CKPT)
interpreter.allocate_tensors()

# Get model details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Teachable Machine classification models have a single output tensor: [1, num_classes]
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]

floating_model = (input_details[0]['dtype'] == np.float32)
input_mean = 127.5
input_std = 127.5

print(f"Model input size: {width}x{height}")
print(f"Output tensor shape: {output_details[0]['shape']}")

# Initialize frame rate calculation
frame_rate_calc = 1
freq = cv2.getTickFrequency()

# Initialize video stream
videostream = VideoStream(resolution=(imW, imH), framerate=30).start()
time.sleep(1)

while True:

    # Start timer (for calculating frame rate)
    t1 = cv2.getTickCount()

    # Grab frame from video stream
    frame1 = videostream.read()

    # Acquire frame and resize to expected model input shape [1xHxWx3]
    frame = frame1.copy()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (width, height))
    input_data = np.expand_dims(frame_resized, axis=0)

    # Normalize pixel values if using a floating model
    if floating_model:
        input_data = (np.float32(input_data) - input_mean) / input_std

    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    # Retrieve classification scores — shape: [1, num_classes]
    scores = interpreter.get_tensor(output_details[0]['index'])[0]

    # Get the top prediction
    top_idx = int(np.argmax(scores))
    top_score = scores[top_idx]
    top_label = labels[top_idx]

    # Display result on frame if above threshold
    if top_score >= min_conf_threshold:
        result_text = f'{top_label}: {int(top_score * 100)}%'
        color = (10, 255, 0)
    else:
        result_text = f'Uncertain: {top_label} ({int(top_score * 100)}%)'
        color = (0, 0, 255)

    # Draw a filled box and label in the top-left corner
    labelSize, baseLine = cv2.getTextSize(result_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
    cv2.rectangle(frame, (10, 10), (10 + labelSize[0] + 10, 10 + labelSize[1] + 20), (255, 255, 255), cv2.FILLED)
    cv2.putText(frame, result_text, (15, 10 + labelSize[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

    # Display all class scores in a small list on the right side
    for i, (label, score) in enumerate(zip(labels, scores)):
        score_text = f'{label}: {int(score * 100)}%'
        cv2.putText(frame, score_text, (imW - 250, 40 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Draw framerate
    cv2.putText(frame, 'FPS: {0:.2f}'.format(frame_rate_calc), (30, imH - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)

    # Display frame
    cv2.imshow('Arrow Detector', frame)

    # Calculate framerate
    t2 = cv2.getTickCount()
    time1 = (t2 - t1) / freq
    frame_rate_calc = 1 / time1

    # Press 'q' to quit
    if cv2.waitKey(1) == ord('q'):
        break

# Clean up
cv2.destroyAllWindows()
videostream.stop()
