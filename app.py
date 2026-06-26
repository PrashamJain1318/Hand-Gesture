import os
# Workaround for macOS camera thread permission prompt in terminal environments
os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"

import time
import threading
import math
import asyncio
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from contextlib import asynccontextmanager

# State definition
class AppState:
    def __init__(self):
        self.mode = "sun"
        self.sun_radius = 80
        self.sun_brightness = 180
        self.swipe_progress = 0
        self.latest_frame_bytes = None
        self.hand_present = False
        self.running = True
        self.swipe_start_x = None
        self.swipe_start_time = None
        self.last_switch_time = 0

app_state = AppState()
video_thread = None

# Initialize camera globally on the main thread to avoid sub-thread GUI/auth spin loop issues on macOS
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("WARNING: Could not open camera on main thread. Checking again in loop...")

# Constants
SWIPE_COOLDOWN = 1.5
SWIPE_THRESHOLD = 0.25  # movement needed to trigger
SWIPE_MAX_TIME = 1.5    # must complete within this time

# Hand distance calculation helper
def get_distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

# Sun color interp helper
def get_sun_color(brightness):
    if brightness < 100:
        r, g, b = 255, int(np.interp(brightness, [50, 100], [80, 160])), 0
    elif brightness < 200:
        r, g, b = 255, int(np.interp(brightness, [100, 200], [160, 220])), int(np.interp(brightness, [100, 200], [0, 80]))
    else:
        r, g, b = 255, int(np.interp(brightness, [200, 255], [220, 255])), int(np.interp(brightness, [200, 255], [80, 255]))
    return (b, g, r)

# Sun drawing helper
def draw_sun(canvas, cx, cy, radius, brightness):
    color = get_sun_color(brightness)
    for i in range(8, 0, -1):
        glow_r = radius + i * 15
        overlay = canvas.copy()
        glow_color = tuple(int(c * 0.5) for c in color)
        cv2.circle(overlay, (cx, cy), glow_r, glow_color, -1)
        cv2.addWeighted(overlay, 0.06, canvas, 0.94, 0, canvas)
    num_rays = 16
    for i in range(num_rays):
        angle = (2 * math.pi / num_rays) * i
        ray_len = radius * 1.6 if i % 2 == 0 else radius * 1.2
        ray_width = 3 if i % 2 == 0 else 2
        x1 = int(cx + math.cos(angle) * (radius + 5))
        y1 = int(cy + math.sin(angle) * (radius + 5))
        x2 = int(cx + math.cos(angle) * ray_len)
        y2 = int(cy + math.sin(angle) * ray_len)
        cv2.line(canvas, (x1, y1), (x2, y2), color, ray_width, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), radius, color, -1, cv2.LINE_AA)
    inner = tuple(min(255, int(c * 1.3)) for c in color)
    cv2.circle(canvas, (cx, cy), radius // 3, inner, -1, cv2.LINE_AA)

# Moon drawing helper
def draw_moon(canvas, cx, cy, radius, brightness):
    phase = np.interp(brightness, [50, 255], [0.05, 1.0])
    base_val = int(np.interp(brightness, [50, 255], [140, 230]))
    moon_color = (base_val, base_val + 10, base_val + 20)
    for i in range(6, 0, -1):
        glow_r = radius + i * 10
        overlay = canvas.copy()
        cv2.circle(overlay, (cx, cy), glow_r, (40, 40, 60), -1)
        cv2.addWeighted(overlay, 0.05, canvas, 0.95, 0, canvas)
    cv2.circle(canvas, (cx, cy), radius, moon_color, -1, cv2.LINE_AA)
    craters = [(0.3, -0.25, 0.12), (-0.2, 0.3, 0.09),
               (0.1, 0.4, 0.07), (-0.35, -0.1, 0.08), (0.4, 0.15, 0.06)]
    for (dx, dy, dr) in craters:
        ccx = int(cx + dx * radius)
        ccy = int(cy + dy * radius)
        cr = int(dr * radius)
        crater_color = tuple(max(0, c - 30) for c in moon_color)
        cv2.circle(canvas, (ccx, ccy), cr, crater_color, -1, cv2.LINE_AA)
        rim_color = tuple(min(255, c + 20) for c in moon_color)
        cv2.circle(canvas, (ccx, ccy), cr, rim_color, 1, cv2.LINE_AA)
    if phase < 1.0:
        cover_offset = int(radius * 2 * (1.0 - phase))
        cover_cx = cx + cover_offset - radius // 2
        cover_radius = int(radius * np.interp(phase, [0.05, 0.5], [1.3, 0.95]))
        cv2.circle(canvas, (cover_cx, cy), cover_radius, (0, 0, 0), -1, cv2.LINE_AA)
    highlight_color = tuple(min(255, c + 40) for c in moon_color)
    cv2.ellipse(canvas, (cx - radius // 6, cy), (radius // 8, radius // 2),
                0, 200, 340, highlight_color, -1, cv2.LINE_AA)

# Background Camera Frame Processing Thread
def video_capture_loop():
    global app_state, cap
    
    # Initialize MediaPipe hand landmarker inside the thread
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print(f"ERROR: Model file {model_path} not found.")
        return

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    detector = vision.HandLandmarker.create_from_options(options)
    
    # Retry camera initialization if not opened on main thread
    if not cap.isOpened():
        print("Retrying camera opening inside background thread...")
        cap.open(0)
        
    if not cap.isOpened():
        print("ERROR: Webcam could not be initialized.")
        detector.close()
        return

    print("Background camera tracking active.")
    
    while app_state.running:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        # Synchronous image landmarker detection
        result = detector.detect(mp_image)
        latest_landmarks = result.hand_landmarks
        latest_handedness = result.handedness

        right_found = False
        hand_detected = False
        now = time.time()

        if latest_landmarks and latest_handedness:
            hand_detected = True
            for landmarks, handedness in zip(latest_landmarks, latest_handedness):
                label = handedness[0].category_name

                thumb = landmarks[4]
                index = landmarks[8]
                dist = get_distance(thumb, index)

                if label == 'Right':
                    right_found = True
                    # Pinch distance on right hand controls size (sun radius)
                    app_state.sun_radius = int(np.interp(dist, [0.03, 0.35], [30, 180]))
                    wrist_x = landmarks[0].x

                    # Lock start position when hand first appears
                    if app_state.swipe_start_x is None:
                        app_state.swipe_start_x = wrist_x
                        app_state.swipe_start_time = now

                    elapsed = now - app_state.swipe_start_time
                    movement = app_state.swipe_start_x - wrist_x

                    # Reset if too much time passed without completing swipe
                    if elapsed > SWIPE_MAX_TIME:
                        app_state.swipe_start_x = wrist_x
                        app_state.swipe_start_time = now

                    # Update swipe progress
                    progress = int(np.interp(movement, [0, SWIPE_THRESHOLD], [0, 250]))
                    app_state.swipe_progress = max(0, min(250, progress))

                    # Trigger switch on successful swipe
                    if (movement > SWIPE_THRESHOLD and
                            (now - app_state.last_switch_time) > SWIPE_COOLDOWN):
                        app_state.mode = "moon" if app_state.mode == "sun" else "sun"
                        app_state.last_switch_time = now
                        app_state.swipe_start_x = wrist_x
                        app_state.swipe_start_time = now
                        app_state.swipe_progress = 0
                        print(f">>> Switched mode to: {app_state.mode.upper()}")

                elif label == 'Left':
                    # Pinch distance on left hand controls brightness
                    app_state.sun_brightness = int(np.interp(dist, [0.03, 0.35], [50, 255]))

                # Draw green landmarks on frame
                for lm in landmarks:
                    lx, ly = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (lx, ly), 4, (0, 255, 0), -1)

        app_state.hand_present = hand_detected

        if not right_found:
            app_state.swipe_start_x = None
            app_state.swipe_start_time = None
            app_state.swipe_progress = 0

        # Draw the custom sun/moon canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        if app_state.mode == "sun":
            draw_sun(canvas, w // 2, h // 2, app_state.sun_radius, app_state.sun_brightness)
        else:
            draw_moon(canvas, w // 2, h // 2, app_state.sun_radius, app_state.sun_brightness)

        combined = cv2.addWeighted(frame, 0.6, canvas, 0.9, 0)

        # Labels configuration
        if app_state.mode == "sun":
            if app_state.sun_brightness < 100:
                temp_label = "Deep Orange"
            elif app_state.sun_brightness < 200:
                temp_label = "Golden Yellow"
            else:
                temp_label = "White Hot"
            hud_color = (0, 200, 255)
            mode_label = "SUN"
        else:
            phase_val = np.interp(app_state.sun_brightness, [50, 255], [0.05, 1.0])
            if phase_val < 0.3:
                temp_label = "Crescent"
            elif phase_val < 0.7:
                temp_label = "Half Moon"
            else:
                temp_label = "Full Moon"
            hud_color = (200, 200, 255)
            mode_label = "MOON"

        # Overlay text details onto the video frame
        cv2.putText(combined, f'Mode: {mode_label}  |  Swipe right hand LEFT to switch', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, hud_color, 2)
        cv2.putText(combined, f'Size (Right Hand): {app_state.sun_radius}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(combined, f'Brightness (Left Hand): {app_state.sun_brightness}  [{temp_label}]', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Overlay swipe progress bar if a swipe is active
        if app_state.swipe_progress > 0:
            cv2.rectangle(combined, (10, h - 30), (260, h - 15), (60, 60, 60), -1)
            cv2.rectangle(combined, (10, h - 30), (10 + app_state.swipe_progress, h - 15), hud_color, -1)
            cv2.putText(combined, 'Swipe progress', (10, h - 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, hud_color, 1)

        # Encode frame as JPEG to stream
        ret_enc, jpeg = cv2.imencode('.jpg', combined)
        if ret_enc:
            app_state.latest_frame_bytes = jpeg.tobytes()

        # Target ~30 FPS
        time.sleep(0.033)

    cap.release()
    detector.close()
    print("Background camera thread stopped.")

# Lifespan manager for thread setup/teardown
@asynccontextmanager
async def lifespan(app: FastAPI):
    global video_thread
    app_state.running = True
    video_thread = threading.Thread(target=video_capture_loop, daemon=True)
    video_thread.start()
    yield
    app_state.running = False
    if video_thread.is_alive():
        video_thread.join(timeout=1.0)

app = FastAPI(title="Hand Gesture Sun & Moon Dashboard", lifespan=lifespan)

# Templates
templates = Jinja2Templates(directory="templates")

# Payload validation model
class ControlPayload(BaseModel):
    mode: str = None
    sun_radius: int = None
    sun_brightness: int = None

# Routing
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

def gen_frames():
    global app_state
    while app_state.running:
        if app_state.latest_frame_bytes is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + app_state.latest_frame_bytes + b'\r\n')
        time.sleep(0.033)

@app.get("/video_feed")
async def get_video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/state")
async def get_api_state():
    global app_state
    return {
        "mode": app_state.mode,
        "sun_radius": app_state.sun_radius,
        "sun_brightness": app_state.sun_brightness,
        "swipe_progress": app_state.swipe_progress,
        "hand_present": app_state.hand_present
    }

@app.post("/api/control")
async def control_api_state(payload: ControlPayload):
    global app_state
    if payload.mode is not None:
        app_state.mode = payload.mode
    if payload.sun_radius is not None:
        app_state.sun_radius = payload.sun_radius
    if payload.sun_brightness is not None:
        app_state.sun_brightness = payload.sun_brightness
    return {
        "status": "ok",
        "state": {
            "mode": app_state.mode,
            "sun_radius": app_state.sun_radius,
            "sun_brightness": app_state.sun_brightness
        }
    }

@app.websocket("/ws")
async def websocket_state_sync(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            state_data = {
                "mode": app_state.mode,
                "sun_radius": app_state.sun_radius,
                "sun_brightness": app_state.sun_brightness,
                "swipe_progress": app_state.swipe_progress,
                "hand_present": app_state.hand_present
            }
            await websocket.send_json(state_data)
            await asyncio.sleep(0.05) # Send 20 updates per second
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
