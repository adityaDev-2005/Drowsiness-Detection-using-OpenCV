import cv2
import os
import json

from detector import DrowsinessDetector


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

AWAKE_DIR = os.path.join(
    BASE_DIR,
    "video_clips",
    "awake"
)

DROWSY_DIR = os.path.join(
    BASE_DIR,
    "video_clips",
    "drowsy"
)


# ============================================================
# CONFUSION MATRIX COUNTERS
# ============================================================

TP = 0
TN = 0
FP = 0
FN = 0


# ============================================================
# GET GROUND TRUTH FROM JSON
# ============================================================

def get_ground_truth(timestamp, annotations):

    for annotation in annotations:

        start = annotation["start"]
        end = annotation["end"]
        label = annotation["label"]

        if start <= timestamp < end:

            return label

    return None


# ============================================================
# PROCESS A SINGLE VIDEO
# ============================================================

def process_video(
    video_path,
    json_path,
    detector
):

    global TP, TN, FP, FN

    print("\nProcessing:", video_path)
    print("Annotation:", json_path)


    # ========================================================
    # LOAD JSON ANNOTATION
    # ========================================================

    with open(
        json_path,
        "r"
    ) as file:

        annotation_data = json.load(file)


    annotations = annotation_data[
        "annotations"
    ]


    print("\nAnnotations:")

    for annotation in annotations:

        print(
            f"  {annotation['start']}s - "
            f"{annotation['end']}s : "
            f"{annotation['label']}"
        )


    # ========================================================
    # OPEN VIDEO
    # ========================================================

    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        print(
            "ERROR: Could not open video."
        )

        return


    # ========================================================
    # GET FPS
    # ========================================================

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps <= 0:

        print(
            "ERROR: Could not determine video FPS."
        )

        cap.release()

        return


    print(
        "\nVideo FPS:",
        fps
    )


    frame_number = 0


    # ========================================================
    # PROCESS FRAMES
    # ========================================================

    while True:

        ret, frame = cap.read()


        if not ret:

            break


        frame_number += 1


        # ----------------------------------------------------
        # Calculate video timestamp
        # ----------------------------------------------------

        timestamp = (
            frame_number - 1
        ) / fps


        # ----------------------------------------------------
        # Get ground truth
        # ----------------------------------------------------

        ground_truth = get_ground_truth(
            timestamp,
            annotations
        )


        # ----------------------------------------------------
        # Ignore frames outside annotations
        # ----------------------------------------------------

        if ground_truth is None:

            continue


        # ----------------------------------------------------
        # Send frame + timestamp to detector
        # ----------------------------------------------------

        result = detector.process_frame(
            frame,
            timestamp
        )


        prediction = result[
            "prediction"
        ]

        ear = result[
            "ear"
        ]

        closed_duration = result[
            "closed_duration"
        ]


        # ----------------------------------------------------
        # Ignore frames where no face detected
        # ----------------------------------------------------

        if prediction == "no_face":

            continue


        # ====================================================
        # DIAGNOSTIC OUTPUT
        # ====================================================

        if ground_truth == "drowsy":

            print(
                f"Time: {timestamp:.2f}s | "
                f"GT: {ground_truth} | "
                f"EAR: {ear:.3f} | "
                f"Closed: {closed_duration:.2f}s | "
                f"Prediction: {prediction}"
            )


        # ====================================================
        # COMPARE PREDICTION WITH GROUND TRUTH
        # ====================================================

        if ground_truth == "drowsy":

            if prediction == "drowsy":

                TP += 1

            elif prediction == "awake":

                FN += 1


        elif ground_truth == "awake":

            if prediction == "drowsy":

                FP += 1

            elif prediction == "awake":

                TN += 1


    # ========================================================
    # CLEANUP
    # ========================================================

    cap.release()


    print(
        "\nFrames processed:",
        frame_number
    )


# ============================================================
# MAIN
# ============================================================

print(
    "======================================"
)

print(
    "DROWSINESS DETECTION EVALUATION"
)

print(
    "======================================"
)


# ============================================================
# PROCESS ALL VIDEOS
# ============================================================

all_directories = [

    AWAKE_DIR,

    DROWSY_DIR

]


for directory in all_directories:

    files = sorted(
        os.listdir(directory)
    )


    for filename in files:

        # ----------------------------------------------------
        # Only process MP4 files
        # ----------------------------------------------------

        if not filename.lower().endswith(
            ".mp4"
        ):

            continue


        # ----------------------------------------------------
        # Video path
        # ----------------------------------------------------

        video_path = os.path.join(
            directory,
            filename
        )


        # ----------------------------------------------------
        # Corresponding JSON
        #
        # awake_01.mp4
        #       ↓
        # awake_01.json
        #
        # drowsy_01.mp4
        #       ↓
        # drowsy_01.json
        # ----------------------------------------------------

        json_filename = (
            os.path.splitext(filename)[0]
            + ".json"
        )


        json_path = os.path.join(
            directory,
            json_filename
        )


        # ----------------------------------------------------
        # Check annotation exists
        # ----------------------------------------------------

        if not os.path.exists(
            json_path
        ):

            print(
                "\nWARNING: Annotation not found:"
            )

            print(
                json_path
            )

            continue


        # ----------------------------------------------------
        # Create a fresh detector
        # ----------------------------------------------------

        detector = DrowsinessDetector()


        # ----------------------------------------------------
        # Process video
        # ----------------------------------------------------

        process_video(
            video_path,
            json_path,
            detector
        )


# ============================================================
# RESULTS
# ============================================================

print(
    "\n======================================"
)

print(
    "RESULTS"
)

print(
    "======================================"
)


print(
    "True Positives  (TP) :",
    TP
)

print(
    "True Negatives  (TN) :",
    TN
)

print(
    "False Positives (FP) :",
    FP
)

print(
    "False Negatives (FN) :",
    FN
)


# ============================================================
# METRICS
# ============================================================

total = TP + TN + FP + FN


# ------------------------------------------------------------
# Accuracy
# ------------------------------------------------------------

if total > 0:

    accuracy = (
        (TP + TN)
        / total
    ) * 100

    print(
        "Accuracy           :",
        round(accuracy, 2),
        "%"
    )


# ------------------------------------------------------------
# Recall / True Positive Rate
# ------------------------------------------------------------

if (TP + FN) > 0:

    recall = (
        TP
        / (TP + FN)
    )

    print(
        "Recall (TPR)       :",
        round(recall, 4)
    )


# ------------------------------------------------------------
# Precision
# ------------------------------------------------------------

if (TP + FP) > 0:

    precision = (
        TP
        / (TP + FP)
    )

    print(
        "Precision           :",
        round(precision, 4)
    )


# ------------------------------------------------------------
# F1 Score
# ------------------------------------------------------------

if (
    (2 * TP + FP + FN)
    > 0
):

    f1 = (
        2 * TP
    ) / (
        (2 * TP)
        + FP
        + FN
    )

    print(
        "F1-Score            :",
        round(f1, 4)
    )


print(
    "======================================"
)