import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pyaudio
import audioop
import threading
import time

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

# Audio parameters
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100
THRESHOLD = 500  # Adjust based on environment

# Global variable for noise detection
noise_detected = False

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
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    with HandLandmarker.create_from_options(hand_options) as hand_landmarker:
        hand_result = hand_landmarker.detect(mp_image)
        if hand_result.hand_landmarks:
            return f"Hands Detected: {len(hand_result.hand_landmarks)}"
    return "No Hands Detected"

def audio_callback(in_data, frame_count, time_info, status):
    global noise_detected
    rms = audioop.rms(in_data, 2)
    if rms > THRESHOLD:
        noise_detected = True
    else:
        noise_detected = False
    return (in_data, pyaudio.paContinue)

def detect_noise():
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK,
                    stream_callback=audio_callback)
    stream.start_stream()
    while True:
        time.sleep(0.1)  # Check periodically
        if not stream.is_active():
            break
    stream.stop_stream()
    stream.close()
    p.terminate()

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    # Start noise detection in a separate thread
    audio_thread = threading.Thread(target=detect_noise)
    audio_thread.daemon = True
    audio_thread.start()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        eye_status = detect_eyes(frame)
        hand_status = detect_hands(frame)
        noise_status = "Noise Detected" if noise_detected else "No Noise"

        # Apply makeshift thermal filter
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

        # Display results on thermal frame
        cv2.putText(thermal, f"Eyes: {eye_status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Hands: {hand_status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(thermal, f"Noise: {noise_status}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Thermal Detection', thermal)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()