import cv2
from detector import DrowsinessDetector


VIDEO_PATH = "video_clips/awake/awake_01.mp4"


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("ERROR: Could not open video.")
    exit()


detector = DrowsinessDetector()


while True:

    ret, frame = cap.read()

    if not ret:
        break

    result = detector.process_frame(frame)

    print(
        f"EAR: {result['ear']} | "
        f"Prediction: {result['prediction']} | "
        f"Closed: {result['closed_duration']:.2f}s"
    )


cap.release()

print("Test completed.")