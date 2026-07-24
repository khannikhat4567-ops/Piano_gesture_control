# Piano Gesture Control

A Flask-based hand gesture piano application that lets you play a virtual piano using webcam input and hand tracking.

## Features

- Real-time webcam feed
- Hand detection using MediaPipe
- Virtual piano keys rendered in the browser
- Piano note synthesis with Pygame
- Simple web UI powered by Flask and HTML/CSS

## Tech Stack

- Python 3.11
- Flask
- OpenCV
- MediaPipe
- Pygame
- NumPy

## Project Structure

- `app.py` – Flask app and gesture recognition logic
- `templates/index.html` – Web interface
- `static/style.css` – Page styling
- `static/sounds/` – Sound assets
- `test.py` – Basic camera test script

## Setup

1. Open the project folder.
2. Activate the virtual environment:

   ```bat
   .\venv\Scripts\activate
   ```

3. Install any missing dependencies if needed:

   ```bat
   pip install flask opencv-python mediapipe pygame numpy
   ```

4. Start the app:

   ```bat
   python app.py
   ```

5. Open the browser and visit:

   ```text
   http://127.0.0.1:5000/
   ```

## Usage

- Allow camera access in the browser.
- Show one hand to the webcam.
- Move your finger over the piano keys to play notes.

## Notes

The app attempts to locate a webcam automatically and falls back to a placeholder frame if the camera is unavailable.
