from pathlib import Path

import numpy as np
from flask import Flask, Response, render_template, stream_with_context
import cv2
import mediapipe as mp
import pygame

BASE_DIR = Path(__file__).resolve().parent
SOUNDS_DIR = BASE_DIR / "static" / "sounds"
NOTE_FREQUENCIES = {
    "C": 261.63,
    "D": 293.66,
    "E": 329.63,
    "F": 349.23,
    "G": 392.00,
    "A": 440.00,
    "B": 493.88,
}

app = Flask(__name__)

# Keep audio loading stable no matter where the process starts.
pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
pygame.mixer.init()


def synthesize_note(frequency: float, duration: float = 0.35) -> pygame.mixer.Sound:
    sample_rate = 22050
    frame_count = int(sample_rate * duration)
    time_array = np.linspace(0, duration, frame_count, endpoint=False)
    waveform = np.sin(2 * np.pi * frequency * time_array)
    waveform = (waveform * 32767).astype(np.int16)
    stereo_wave = np.column_stack((waveform, waveform))
    return pygame.sndarray.make_sound(stereo_wave)


notes = {}
for note, frequency in NOTE_FREQUENCIES.items():
    sound_file = SOUNDS_DIR / f"{note}.wav"
    try:
        if sound_file.exists() and sound_file.stat().st_size > 0:
            notes[note] = pygame.mixer.Sound(str(sound_file))
            continue
    except OSError:
        pass

    notes[note] = synthesize_note(frequency)

def get_camera():
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        test_camera = cv2.VideoCapture(0, backend)
        if test_camera.isOpened():
            success, _ = test_camera.read()
            if success:
                return test_camera
            test_camera.release()
    return None


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

FINGER_INDICES = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky


@app.route("/")
def home():
    return render_template("index.html")


def generate_frames():
    camera = get_camera()
    keys = ["C", "D", "E", "F", "G", "A", "B"]
    key_width = 90
    key_height = 180
    start_x = 20
    start_y = 280
    hit_padding = 20
    finger_state = {}

    placeholder_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(
        placeholder_frame,
        "Camera unavailable",
        (120, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        2,
    )

    try:
        while True:
            frame = placeholder_frame.copy()

            if camera is not None and camera.isOpened():
                success, live_frame = camera.read()
                if success:
                    frame = cv2.flip(live_frame, 1)
                else:
                    print("Unable to read from webcam. Retrying...")
                    camera.release()
                    camera = None

            if camera is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)

                for i, key in enumerate(keys):
                    x = start_x + i * key_width
                    cv2.rectangle(
                        frame,
                        (x, start_y),
                        (x + key_width, start_y + key_height),
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        frame,
                        key,
                        (x + 30, start_y + 100),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2,
                    )

                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                        h, w, _ = frame.shape
                        for finger_id in FINGER_INDICES:
                            tip = hand_landmarks.landmark[finger_id]
                            finger_x = int(tip.x * w)
                            finger_y = int(tip.y * h)
                            cv2.circle(frame, (finger_x, finger_y), 8, (0, 0, 255), -1)

                            detected_key = None
                            key_index = None
                            for i, key in enumerate(keys):
                                x = start_x + i * key_width
                                if (
                                    x - hit_padding < finger_x < x + key_width + hit_padding
                                    and start_y - hit_padding < finger_y < start_y + key_height + hit_padding
                                ):
                                    detected_key = key
                                    key_index = i
                                    break

                            if detected_key is not None:
                                previous_key = finger_state.get(finger_id)
                                if previous_key != key_index:
                                    notes[detected_key].play()
                                    finger_state[finger_id] = key_index

                                x = start_x + key_index * key_width
                                cv2.rectangle(
                                    frame,
                                    (x, start_y),
                                    (x + key_width, start_y + key_height),
                                    (0, 255, 0),
                                    -1,
                                )
                                cv2.rectangle(
                                    frame,
                                    (x, start_y),
                                    (x + key_width, start_y + key_height),
                                    (0, 255, 255),
                                    3,
                                )
                                cv2.putText(
                                    frame,
                                    keys[key_index],
                                    (x + 30, start_y + 100),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    1,
                                    (0, 0, 0),
                                    2,
                                )
                            elif finger_id in finger_state:
                                finger_state.pop(finger_id, None)
                else:
                    finger_state.clear()

            success_encode, buffer = cv2.imencode(".jpg", frame)
            if not success_encode:
                print("Failed to encode frame.")
                continue

            frame_bytes = buffer.tobytes()
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
    finally:
        if camera is not None:
            camera.release()


@app.route("/video")
def video():
    return Response(
        stream_with_context(generate_frames()),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        use_reloader=False,
        threaded=True,
    )