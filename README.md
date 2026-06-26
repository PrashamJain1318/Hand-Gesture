# Gesture Celestial — Hand Gesture Sun & Moon Controller

Gesture Celestial is an interactive, real-time web application that translates hand gestures from a webcam feed into beautiful celestial visualizations (Sun and Moon glows). Built on top of **FastAPI**, **OpenCV**, and **Google MediaPipe**, the application features a stunning glassmorphic browser dashboard that synchronizes with your hand coordinates and pinch movements in real-time.

## Features

- **Real-Time Hand Skeleton Overlay**: Draws hand coordinates dynamically onto the video feed.
- **Dual-Mode Visualizations**:
  - **Sun Mode**: Adjusts diameter based on your right hand's pinch and shifts color temperature based on left-hand pinch brightness.
  - **Moon Mode**: Adjusts moon phase and brightness using pinch gestures.
- **Quick Swipe Gesture**: Swipe your right hand from right to left across the screen to switch between Sun and Moon modes.
- **Glassmorphic UI Dashboard**: A premium, responsive interface featuring layout controls and smooth animations.
- **WebSocket State Synchronization**: Sliders, dials, and progress bars on the page reflect your hand movements at ~20 FPS.
- **Manual Control Override**: Allows you to adjust settings directly on the screen (the web app resumes gesture control after a short cooldown).

---

## Getting Started

### 1. Installation
Install the required packages in your Python environment:
```bash
pip install opencv-python mediapipe fastapi uvicorn jinja2
```

### 2. Download the Model File
Download the official MediaPipe Hand Landmarker model file into the project directory:
```bash
curl -Lo hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### 3. Run the Server
Run the FastAPI web server:
```bash
python app.py
```

### 4. Open the Interface
Open your web browser and navigate to:
```
http://127.0.0.1:8000
```

---

## Hand Gesture Guide

| Gesture | Hand | Action | Description |
| :--- | :--- | :--- | :--- |
| **Pinch (Thumb + Index)** | **Right Hand** | **Adjust Radius** | Bring index and thumb closer or further apart to change the circle size. |
| **Pinch (Thumb + Index)** | **Left Hand** | **Adjust Brightness** | Bring index and thumb closer or further apart to change glow intensity/phase. |
| **Swipe Left** | **Right Hand** | **Switch Mode** | Quick movement from right side to left side of screen toggles Sun/Moon. |
