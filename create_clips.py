import cv2
import os
import time
import json


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

VIDEO_DIR = os.path.join(
    BASE_DIR,
    "video_clips"
)

AWAKE_DIR = os.path.join(
    VIDEO_DIR,
    "awake"
)

DROWSY_DIR = os.path.join(
    VIDEO_DIR,
    "drowsy"
)


# ============================================================
# CREATE FOLDERS
# ============================================================

os.makedirs(
    AWAKE_DIR,
    exist_ok=True
)

os.makedirs(
    DROWSY_DIR,
    exist_ok=True
)


print("Folders ready:")
print(AWAKE_DIR)
print(DROWSY_DIR)


# ============================================================
# RECORD ANNOTATED VIDEO
# ============================================================

def record_annotated_video(
    output_path,
    annotations,
    duration=10
):

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("ERROR: Could not open webcam.")

        return False


    # --------------------------------------------------------
    # Camera resolution
    # --------------------------------------------------------

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )


    # --------------------------------------------------------
    # Recording FPS
    # --------------------------------------------------------

    fps = 20.0


    # --------------------------------------------------------
    # Video writer
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )


    if not out.isOpened():

        print("ERROR: Could not create video.")

        cap.release()

        return False


    print()
    print("Recording:")
    print(output_path)
    print(f"Duration: {duration} seconds")


    # --------------------------------------------------------
    # Countdown
    # --------------------------------------------------------

    print("Starting in 3 seconds...")

    time.sleep(3)


    # --------------------------------------------------------
    # Start recording
    # --------------------------------------------------------

    start_time = time.time()


    while True:

        ret, frame = cap.read()

        if not ret:

            print("ERROR: Could not read frame.")

            break


        elapsed = time.time() - start_time


        # ----------------------------------------------------
        # Determine current ground-truth state
        # ----------------------------------------------------

        current_label = "unknown"

        current_instruction = ""


        for annotation in annotations:

            if (
                annotation["start"]
                <= elapsed
                <
                annotation["end"]
            ):

                current_label = annotation["label"]

                current_instruction = (
                    annotation["instruction"]
                )

                break


        # ----------------------------------------------------
        # Remaining time
        # ----------------------------------------------------

        remaining = max(
            0,
            int(duration - elapsed)
        )


        # ----------------------------------------------------
        # Display instruction
        # ----------------------------------------------------

        cv2.putText(
            frame,
            current_instruction,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        cv2.putText(
            frame,
            f"State: {current_label.upper()}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )


        cv2.putText(
            frame,
            f"Time: {elapsed:.1f}s / {duration}s",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        cv2.putText(
            frame,
            "Press Q to stop",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )


        # ----------------------------------------------------
        # Write frame
        # ----------------------------------------------------

        out.write(frame)


        # ----------------------------------------------------
        # Display
        # ----------------------------------------------------

        cv2.imshow(
            "Annotated Video Recording",
            frame
        )


        # ----------------------------------------------------
        # Exit conditions
        # ----------------------------------------------------

        if elapsed >= duration:

            break


        if cv2.waitKey(1) & 0xFF == ord("q"):

            print("Recording stopped early.")

            break


    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    cap.release()

    out.release()

    cv2.destroyAllWindows()


    print("Video saved:")
    print(output_path)


    # ========================================================
    # SAVE JSON ANNOTATION
    # ========================================================

    json_path = os.path.splitext(
        output_path
    )[0] + ".json"


    annotation_data = {

        "video": os.path.basename(
            output_path
        ),

        "duration": duration,

        "fps": fps,

        "annotations": annotations
    }


    with open(
        json_path,
        "w"
    ) as file:

        json.dump(
            annotation_data,
            file,
            indent=4
        )


    print("Annotation saved:")
    print(json_path)


    return True


# ============================================================
# AWAKE VIDEO
# ============================================================

awake_video = os.path.join(
    AWAKE_DIR,
    "awake_01.mp4"
)


awake_annotations = [

    {
        "start": 0,
        "end": 10,
        "label": "awake",
        "instruction": "Keep your eyes open normally"
    }

]


print()
print("===================================")
print("AWAKE VIDEO")
print("===================================")

print(
    "You will remain awake and keep your eyes open."
)


record_annotated_video(
    awake_video,
    awake_annotations,
    duration=10
)


# ============================================================
# DROWSY VIDEO
# ============================================================

drowsy_video = os.path.join(
    DROWSY_DIR,
    "drowsy_01.mp4"
)


drowsy_annotations = [

    {
        "start": 0,
        "end": 3,
        "label": "awake",
        "instruction": "Keep your eyes open normally"
    },

    {
        "start": 3,
        "end": 7,
        "label": "drowsy",
        "instruction": "Close your eyes and simulate drowsiness"
    },

    {
        "start": 7,
        "end": 10,
        "label": "awake",
        "instruction": "Open your eyes normally"
    }

]


print()
print("===================================")
print("DROWSY VIDEO")
print("===================================")

print()
print("The video will contain:")
print("0-3 seconds  : AWAKE")
print("3-7 seconds  : DROWSY")
print("7-10 seconds : AWAKE")
print()

record_annotated_video(
    drowsy_video,
    drowsy_annotations,
    duration=10
)


# ============================================================
# DONE
# ============================================================

print()
print("===================================")
print("DONE")
print("===================================")

print("Annotated videos created successfully!")

print()
print("Awake:")
print(awake_video)

print()
print("Awake annotation:")
print(
    os.path.splitext(awake_video)[0]
    + ".json"
)

print()
print("Drowsy:")
print(drowsy_video)

print()
print("Drowsy annotation:")
print(
    os.path.splitext(drowsy_video)[0]
    + ".json"
)