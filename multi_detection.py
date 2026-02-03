import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import threading
import time
import winsound
import random

# Initialize MediaPipe tasks
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)

hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_hands=2
)

# Variables for hand movement detection
prev_hand_positions = []
movement_threshold = 5  # Lower threshold for micro movements (in pixels)

def eye_aspect_ratio(landmarks, eye_indices):
    # Calculate EAR for eye openness
    p1 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
    p2 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
    p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
    p4 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])
    p5 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
    p6 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])

    # Vertical distances
    v1 = np.linalg.norm(p2 - p6)
    v2 = np.linalg.norm(p3 - p5)

    # Horizontal distance
    h = np.linalg.norm(p1 - p4)

    ear = (v1 + v2) / (2.0 * h)
    return ear

def detect_eyes(frame):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with FaceLandmarker.create_from_options(face_options) as face_landmarker:
        face_result = face_landmarker.detect(mp_image)
        if face_result.face_landmarks:
            landmarks = face_result.face_landmarks[0]
            # Left eye indices (MediaPipe face landmarker)
            left_eye_indices = [362, 385, 387, 263, 373, 380]
            # Right eye indices
            right_eye_indices = [33, 160, 158, 133, 153, 144]

            left_ear = eye_aspect_ratio(landmarks, left_eye_indices)
            right_ear = eye_aspect_ratio(landmarks, right_eye_indices)
            avg_ear = (left_ear + right_ear) / 2.0

            # Threshold for eye openness (adjust as needed)
            if avg_ear > 0.25:
                return "Eyes Open"
            else:
                return "Eyes Closed"
    return "No Face Detected"

def detect_hands(frame):
    global prev_hand_positions
    h, w, _ = frame.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with HandLandmarker.create_from_options(hand_options) as hand_landmarker:
        hand_result = hand_landmarker.detect(mp_image)
        current_positions = []
        if hand_result.hand_landmarks:
            for hand_landmarks in hand_result.hand_landmarks:
                # Use wrist position as representative
                wrist = hand_landmarks[0]  # Assuming index 0 is wrist
                current_positions.append((wrist.x * w, wrist.y * h))  # Scale to pixel coordinates
        
        # Check for movement
        moving = False
        if prev_hand_positions and current_positions:
            for curr in current_positions:
                min_dist = min(np.linalg.norm(np.array(curr) - np.array(prev)) for prev in prev_hand_positions)
                if min_dist > movement_threshold:
                    moving = True
                    break
        
        prev_hand_positions = current_positions
        
        presence = len(hand_result.hand_landmarks) > 0
        return presence, moving

def get_fake_vitals():
    heart_rate = random.randint(60, 100)
    blood_pressure = f"{random.randint(110, 130)}/{random.randint(70, 90)}"
    temperature = round(random.uniform(36.5, 37.5), 1)
    return heart_rate, blood_pressure, temperature

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        eye_status = detect_eyes(frame)
        hand_presence, hand_moving = detect_hands(frame)
        vitals = get_fake_vitals()

        # Apply makeshift thermal filter
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

        eyes_open = eye_status == "Eyes Open"

        if eyes_open and hand_moving:
            # Play warning sound
            winsound.Beep(1000, 500)

        # Display results on thermal frame
        cv2.putText(thermal, f"Eyes: {eye_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Hands: {'Moving' if hand_moving else 'Detected' if hand_presence else 'Not Detected'}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Heart Rate: {vitals[0]} bpm", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Blood Pressure: {vitals[1]} mmHg", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Temperature: {vitals[2]} C", (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Thermal Detection', thermal)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()