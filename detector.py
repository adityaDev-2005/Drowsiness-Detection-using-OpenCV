import cv2
import mediapipe as mp
import numpy as np
import time


class DrowsinessDetector:

    # ============================================================
    # INITIALIZATION
    # ============================================================

    def __init__(
        self,
        ear_threshold=0.26,
        closed_time=1.0
    ):

        self.ear_threshold = ear_threshold
        self.closed_time = closed_time

        # --------------------------------------------------------
        # MediaPipe Face Mesh
        # --------------------------------------------------------

        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_mesh = self.mp_face_mesh.FaceMesh(
            refine_landmarks=True,
            max_num_faces=1
        )

        # --------------------------------------------------------
        # Eye landmarks
        # --------------------------------------------------------

        self.LEFT_EYE = [
            33,
            160,
            158,
            133,
            153,
            144
        ]

        self.RIGHT_EYE = [
            362,
            385,
            387,
            263,
            373,
            380
        ]

        # --------------------------------------------------------
        # Temporal state
        # --------------------------------------------------------

        self.eye_closed_start = None


    # ============================================================
    # EAR CALCULATION
    # ============================================================

    def calculate_ear(self, landmarks, eye_indices):

        eye = np.array(
            [
                (landmarks[i].x, landmarks[i].y)
                for i in eye_indices
            ]
        )

        A = np.linalg.norm(
            eye[1] - eye[5]
        )

        B = np.linalg.norm(
            eye[2] - eye[4]
        )

        C = np.linalg.norm(
            eye[0] - eye[3]
        )

        return (A + B) / (2.0 * C)


    # ============================================================
    # PROCESS ONE FRAME
    # ============================================================

        # ============================================================
    # PROCESS ONE FRAME
    # ============================================================

    def process_frame(self, frame, timestamp=None):

        # --------------------------------------------------------
        # If no timestamp is provided, use real-world time
        # This is useful for webcam/live mode.
        # --------------------------------------------------------

        if timestamp is None:
            timestamp = time.time()

        # --------------------------------------------------------
        # BGR → RGB
        # --------------------------------------------------------

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # --------------------------------------------------------
        # MediaPipe
        # --------------------------------------------------------

        results = self.face_mesh.process(rgb)

        # --------------------------------------------------------
        # No face detected
        # --------------------------------------------------------

        if not results.multi_face_landmarks:

            self.eye_closed_start = None

            return {
                "prediction": "no_face",
                "ear": None,
                "closed_duration": 0.0
            }

        # --------------------------------------------------------
        # Get landmarks
        # --------------------------------------------------------

        landmarks = (
            results
            .multi_face_landmarks[0]
            .landmark
        )

        # --------------------------------------------------------
        # Calculate EAR
        # --------------------------------------------------------

        left_ear = self.calculate_ear(
            landmarks,
            self.LEFT_EYE
        )

        right_ear = self.calculate_ear(
            landmarks,
            self.RIGHT_EYE
        )

        ear = (
            left_ear +
            right_ear
        ) / 2.0

        # --------------------------------------------------------
        # Eye closed
        # --------------------------------------------------------

        if ear < self.ear_threshold:

            if self.eye_closed_start is None:

                self.eye_closed_start = timestamp

            closed_duration = (
                timestamp -
                self.eye_closed_start
            )

            if closed_duration >= self.closed_time:

                prediction = "drowsy"

            else:

                prediction = "awake"

        # --------------------------------------------------------
        # Eye open
        # --------------------------------------------------------

        else:

            self.eye_closed_start = None

            closed_duration = 0.0

            prediction = "awake"

        return {
            "prediction": prediction,
            "ear": ear,
            "closed_duration": closed_duration
        }


    # ============================================================
    # RESET DETECTOR
    # ============================================================

    def reset(self):

        self.eye_closed_start = None