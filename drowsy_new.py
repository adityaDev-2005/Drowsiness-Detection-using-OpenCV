import cv2
from collections import deque
import cvzone
import pygame
import numpy as np
import time

from detector import DrowsinessDetector


# ============================================================
# INITIALIZE PYGAME AUDIO
# ============================================================

pygame.mixer.pre_init(
    frequency=44100,
    size=-16,
    channels=2,
    buffer=512
)

pygame.init()
pygame.mixer.init()


# ============================================================
# CREATE ALARM SOUND
# ============================================================

sample_rate = 44100
duration = 0.30
frequency = 1000

samples = np.arange(
    int(sample_rate * duration)
)

wave = (
    32767
    * 0.5
    * np.sin(
        2 * np.pi
        * frequency
        * samples
        / sample_rate
    )
).astype(np.int16)

stereo_wave = np.column_stack(
    (
        wave,
        wave
    )
)

alarm_sound = pygame.sndarray.make_sound(
    stereo_wave
)

alarm_channel = pygame.mixer.Channel(0)

print("Audio system initialized.")
print("Alarm sound created.")


# ============================================================
# CREATE DETECTOR
# ============================================================

detector = DrowsinessDetector()


# ============================================================
# PARAMETERS
# ============================================================

GRAPH_WIDTH = 350
GRAPH_HEIGHT = 480

# ------------------------------------------------------------
# If MediaPipe temporarily loses the face because of movement,
# give it this much time to recover.
# ------------------------------------------------------------

NO_FACE_GRACE_TIME = 0.5


# ============================================================
# VARIABLES
# ============================================================

ear_values = deque(
    maxlen=100
)

alert_on = False

# Time when face was first lost
no_face_since = None

# Last valid detector result
last_prediction = "awake"
last_ear = None
last_closed_duration = 0.0


# ============================================================
# GRAPH
# ============================================================

def draw_graph(values, drowsy):

    graph = np.zeros(
        (
            GRAPH_HEIGHT,
            GRAPH_WIDTH,
            3
        ),
        dtype=np.uint8
    )

    if len(values) < 2:
        return graph

    normalized = np.interp(
        values,
        (0.05, 0.45),
        (
            GRAPH_HEIGHT - 20,
            20
        )
    )

    pts = np.column_stack(
        (
            np.linspace(
                0,
                GRAPH_WIDTH - 1,
                len(values)
            ),
            normalized
        )
    ).astype(np.int32)

    if drowsy:

        color = (
            0,
            0,
            255
        )

    else:

        color = (
            0,
            255,
            0
        )

    cv2.polylines(
        graph,
        [pts],
        False,
        color,
        2
    )

    # --------------------------------------------------------
    # EAR threshold
    # --------------------------------------------------------

    threshold_y = int(
        np.interp(
            detector.ear_threshold,
            (0.05, 0.45),
            (
                GRAPH_HEIGHT - 20,
                20
            )
        )
    )

    cv2.line(
        graph,
        (0, threshold_y),
        (
            GRAPH_WIDTH,
            threshold_y
        ),
        (255, 255, 0),
        1
    )

    # --------------------------------------------------------
    # Text
    # --------------------------------------------------------

    cv2.putText(
        graph,
        "Eye Signal (EAR)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        graph,
        f"Threshold: {detector.ear_threshold}",
        (10, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 0),
        1
    )

    if values:

        cv2.putText(
            graph,
            f"Latest EAR: {values[-1]:.2f}",
            (
                10,
                GRAPH_HEIGHT - 15
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    return graph


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print(
        "ERROR: Could not open camera."
    )

    pygame.mixer.quit()
    pygame.quit()

    exit()


print()
print(
    "=========================================="
)
print(
    "FAST DROWSINESS DETECTION RUNNING"
)
print(
    "=========================================="
)
print(
    "Keep your eyes open normally."
)
print(
    "Close your eyes for more than 1 second"
)
print(
    "to activate the alarm."
)
print(
    "Sudden head movement is tolerated briefly."
)
print(
    "Press SPACE to exit."
)
print(
    "=========================================="
)


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "ERROR: Could not read frame."
        )

        break


    # --------------------------------------------------------
    # Mirror camera
    # --------------------------------------------------------

    frame = cv2.flip(
        frame,
        1
    )


    # --------------------------------------------------------
    # Process frame
    # --------------------------------------------------------

    result = detector.process_frame(
        frame
    )

    prediction = result["prediction"]
    ear = result["ear"]
    closed_duration = result["closed_duration"]


    # ========================================================
    # FACE DETECTED
    # ========================================================

    if prediction != "no_face":

        # ----------------------------------------------------
        # Face is back
        # ----------------------------------------------------

        no_face_since = None

        # ----------------------------------------------------
        # Save latest valid result
        # ----------------------------------------------------

        last_prediction = prediction
        last_ear = ear
        last_closed_duration = closed_duration

        # ----------------------------------------------------
        # Store EAR
        # ----------------------------------------------------

        ear_values.append(ear)

        # ----------------------------------------------------
        # Determine alert
        # ----------------------------------------------------

        if prediction == "drowsy":

            alert_on = True

        else:

            alert_on = False


        # ====================================================
        # DROWSINESS
        # ====================================================

        if alert_on:

            cv2.putText(
                frame,
                "DROWSINESS ALERT!",
                (80, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 0, 255),
                3
            )

            # ------------------------------------------------
            # Start alarm
            # ------------------------------------------------

            if not alarm_channel.get_busy():

                print(
                    "ALARM: DROWSINESS DETECTED!"
                )

                alarm_channel.play(
                    alarm_sound,
                    loops=-1
                )


        # ====================================================
        # AWAKE
        # ====================================================

        else:

            cv2.putText(
                frame,
                "Awake",
                (80, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.1,
                (0, 255, 0),
                3
            )

            # ------------------------------------------------
            # Stop alarm
            # ------------------------------------------------

            if alarm_channel.get_busy():

                print(
                    "ALARM STOPPED."
                )

                alarm_channel.stop()


        # ----------------------------------------------------
        # Display EAR
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"EAR: {ear:.2f}",
            (80, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        # ----------------------------------------------------
        # Display closed duration
        # ----------------------------------------------------

        cv2.putText(
            frame,
            f"Closed: {closed_duration:.2f}s",
            (80, 175),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


    # ========================================================
    # FACE TEMPORARILY LOST
    # ========================================================

    else:

        current_time = time.time()

        # ----------------------------------------------------
        # Start face-loss timer
        # ----------------------------------------------------

        if no_face_since is None:

            no_face_since = current_time


        face_lost_duration = (
            current_time - no_face_since
        )


        # ====================================================
        # SHORT FACE LOSS
        # ====================================================

        if face_lost_duration < NO_FACE_GRACE_TIME:

            cv2.putText(
                frame,
                "Tracking...",
                (80, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Face temporarily lost",
                (80, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Recovering: {face_lost_duration:.2f}s",
                (80, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # Keep previous alarm state during brief loss
            # ------------------------------------------------

            if last_prediction == "drowsy":

                alert_on = True

                if not alarm_channel.get_busy():

                    alarm_channel.play(
                        alarm_sound,
                        loops=-1
                    )

            else:

                alert_on = False


        # ====================================================
        # FACE LOST FOR TOO LONG
        # ====================================================

        else:

            alert_on = False

            cv2.putText(
                frame,
                "No Face Detected",
                (80, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "Please face the camera",
                (80, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            # ------------------------------------------------
            # Stop alarm
            # ------------------------------------------------

            if alarm_channel.get_busy():

                print(
                    "ALARM STOPPED - NO FACE."
                )

                alarm_channel.stop()


    # ========================================================
    # GRAPH
    # ========================================================

    graph_img = draw_graph(
        list(ear_values),
        alert_on
    )


    # ========================================================
    # COMBINE
    # ========================================================

    combined = cvzone.stackImages(
        [
            frame,
            graph_img
        ],
        cols=2,
        scale=1
    )


    cv2.imshow(
        "Drowsiness Detection (Live)",
        combined
    )


    # ========================================================
    # EXIT
    # ========================================================

    if (
        cv2.waitKey(1) & 0xFF
        ==
        ord(" ")
    ):

        break


# ============================================================
# CLEANUP
# ============================================================

print(
    "Stopping program..."
)

alarm_channel.stop()

cap.release()

cv2.destroyAllWindows()

pygame.mixer.stop()
pygame.mixer.quit()
pygame.quit()

print(
    "Program stopped."
)