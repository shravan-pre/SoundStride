import os
import sys
import time
import threading
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from audio_engine import SoundStrideAudioEngine
from voice_engine import SpatialVoiceEngine
from road_vision import analyze_traffic_light, format_clock_direction, detect_zebra_crossing, EnvironmentModeDetector
from session_logger import SessionLogger

class CameraStream:
    def __init__(self, src):
        self.src = src
        self.cap = cv2.VideoCapture(self.src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        if self.started:
            return self
        self.started = True
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return self

    def _update(self):
        while not self.stop_event.is_set():
            if not self.cap.isOpened():
                time.sleep(0.5)
                self.cap.open(self.src)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                continue
            grabbed = self.cap.grab()
            if not grabbed:
                time.sleep(0.01)
                continue
            ret, frame = self.cap.retrieve()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            with self.read_lock:
                self.grabbed = ret
                self.frame = frame

    def read(self):
        with self.read_lock:
            if self.frame is not None:
                return self.grabbed, self.frame.copy()
            return False, None

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

class MiDaSWorker:
    def __init__(self, device, target_size=(480, 640)):
        self.device = device
        self.target_size = target_size
        self.midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        self.midas.to(self.device)
        self.midas.eval()
        self.transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_depth = np.full(target_size, 2.5, dtype=np.float32)
        self.initialized_depth = False
        self.stop_event = threading.Event()
        self.has_new_frame = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit_frame(self, frame):
        frame_copy = frame.copy()
        with self.lock:
            self.latest_frame = frame_copy
        self.has_new_frame.set()

    def get_latest_depth(self):
        with self.lock:
            return self.latest_depth.copy()

    def _run(self):
        while not self.stop_event.is_set():
            if not self.has_new_frame.wait(timeout=0.1):
                continue
            self.has_new_frame.clear()
            with self.lock:
                if self.latest_frame is None:
                    continue
                frame_to_process = self.latest_frame.copy()
            h, w = frame_to_process.shape[:2]
            img_rgb = cv2.cvtColor(frame_to_process, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(img_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.midas(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=(h, w),
                    mode="bicubic",
                    align_corners=False
                ).squeeze()
            depth_raw = prediction.cpu().numpy()
            metric_depth = 650.0 / np.maximum(depth_raw, 50.0)
            metric_depth = np.clip(metric_depth, 0.2, 10.0).astype(np.float32)
            with self.lock:
                if self.initialized_depth and self.latest_depth.shape == metric_depth.shape:
                    self.latest_depth = (0.65 * metric_depth + 0.35 * self.latest_depth).astype(np.float32)
                else:
                    self.latest_depth = metric_depth
                    self.initialized_depth = True
            if self.device.type == "cpu":
                time.sleep(0.05)

    def stop(self):
        self.stop_event.set()
        self.has_new_frame.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)

class CentroidVelocityTracker:
    def __init__(self, max_disappeared=12, max_hold=2, max_distance=150.0):
        self.next_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_hold = max_hold
        self.max_distance = max_distance

    def register(self, centroid, box, X, Z, current_time, class_name):
        self.objects[self.next_id] = {
            'centroid': centroid,
            'box': box,
            'X': X,
            'Z': Z,
            'last_time': current_time,
            'closing_speed': 0.0,
            'class_name': class_name,
            'hits': 1
        }
        self.disappeared[self.next_id] = 0
        new_id = self.next_id
        self.next_id += 1
        return new_id

    def deregister(self, object_id):
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.disappeared:
            del self.disappeared[object_id]

    def _build_held_entry(self, obj_id, depth_map, frame_w, fx):
        data = self.objects[obj_id]
        x1, y1, x2, y2 = data['box']
        x_center = (x1 + x2) / 2.0
        crop = depth_map[y1:y2, x1:x2]
        Z = float(np.median(crop)) if crop.size > 0 else data['Z']
        Z = float(np.clip(Z, 0.2, 10.0))
        X = (x_center - (frame_w / 2.0)) * Z / fx
        return {
            'id': obj_id,
            'class_name': data['class_name'],
            'box': data['box'],
            'centroid': data['centroid'],
            'X': X,
            'Z': Z,
            'closing_speed': data['closing_speed']
        }

    def update(self, detections, current_time, depth_map, frame_w, fx):
        if len(detections) == 0:
            held = []
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] <= self.max_hold and self.objects[obj_id]['hits'] >= 2:
                    held.append(self._build_held_entry(obj_id, depth_map, frame_w, fx))
                elif self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return held

        if len(self.objects) == 0:
            assigned = []
            for det in detections:
                obj_id = self.register(det['centroid'], det['box'], det['X'], det['Z'], current_time, det['class_name'])
                det_copy = dict(det)
                det_copy['id'] = obj_id
                det_copy['closing_speed'] = 0.0
                assigned.append(det_copy)
            return assigned

        object_ids = list(self.objects.keys())
        object_centroids = np.array([self.objects[oid]['centroid'] for oid in object_ids], dtype=np.float32)
        input_centroids = np.array([d['centroid'] for d in detections], dtype=np.float32)

        D = np.linalg.norm(object_centroids[:, np.newaxis] - input_centroids[np.newaxis, :], axis=2)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()
        assigned = []

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            obj_id = object_ids[row]
            det = detections[col]
            prev_data = self.objects[obj_id]
            delta_t = current_time - prev_data['last_time']
            if delta_t > 0.001:
                raw_closing_speed = (prev_data['Z'] - det['Z']) / delta_t
                raw_closing_speed = float(np.clip(raw_closing_speed, -10.0, 10.0))
                closing_speed = 0.7 * raw_closing_speed + 0.3 * prev_data['closing_speed']
            else:
                closing_speed = prev_data['closing_speed']

            self.objects[obj_id] = {
                'centroid': det['centroid'],
                'box': det['box'],
                'X': det['X'],
                'Z': det['Z'],
                'last_time': current_time,
                'closing_speed': closing_speed,
                'class_name': det['class_name'],
                'hits': prev_data['hits'] + 1
            }
            self.disappeared[obj_id] = 0

            det_copy = dict(det)
            det_copy['id'] = obj_id
            det_copy['closing_speed'] = closing_speed
            assigned.append(det_copy)

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(len(object_ids))) - used_rows
        for row in unused_rows:
            obj_id = object_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] <= self.max_hold and self.objects[obj_id]['hits'] >= 2:
                assigned.append(self._build_held_entry(obj_id, depth_map, frame_w, fx))
            elif self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        unused_cols = set(range(len(detections))) - used_cols
        for col in unused_cols:
            det = detections[col]
            obj_id = self.register(det['centroid'], det['box'], det['X'], det['Z'], current_time, det['class_name'])
            det_copy = dict(det)
            det_copy['id'] = obj_id
            det_copy['closing_speed'] = 0.0
            assigned.append(det_copy)

        return assigned

def enhance_low_light(frame, clahe):
    gray_mean = float(np.mean(frame))
    if gray_mean >= 95.0:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge((l_enhanced, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def _filter_screen_detections(detections):
    """Drop detections that appear inside a detected laptop/TV screen unless physically closer."""
    screens = [d for d in detections if d['class_name'].lower() in ('laptop', 'tv')]
    if not screens:
        return detections
    filtered = []
    for det in detections:
        cname = det['class_name'].lower()
        if cname in ('laptop', 'tv'):
            filtered.append(det)
            continue
        x1, y1, x2, y2 = det['box']
        det_area = max(1, (x2 - x1) * (y2 - y1))
        inside_screen = False
        for scr in screens:
            sx1, sy1, sx2, sy2 = scr['box']
            ix1 = max(x1, sx1)
            iy1 = max(y1, sy1)
            ix2 = min(x2, sx2)
            iy2 = min(y2, sy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if (inter / float(det_area)) >= 0.65 and det['Z'] >= (scr['Z'] - 0.18):
                    inside_screen = True
                    break
        if not inside_screen:
            filtered.append(det)
    return filtered


def main():
    stream_url = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SOUNDSTRIDE_CAMERA_URL", "http://10.14.203.163:8080/video")

    FRAME_W = 640
    FRAME_H = 480
    FX = 460.0
    CONF_THRESHOLD = 0.35

    IGNORED_CLASSES = set()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yolo_imgsz = 640 if device.type == "cuda" else 480

    audio_engine = SoundStrideAudioEngine()
    voice_engine = SpatialVoiceEngine(channel_index=4)
    session_logger = SessionLogger()
    camera = CameraStream(stream_url).start()
    midas_worker = MiDaSWorker(device=device, target_size=(FRAME_H, FRAME_W))
    yolo_model = YOLO("yolov8n.pt")
    tracker = CentroidVelocityTracker()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    env_detector = EnvironmentModeDetector(current_mode="INDOOR")

    camera_was_connected = False
    zebra_streak = 0
    zebra_state = None

    fps_last_time = time.time()
    fps_counter = 0
    fps_display = 0.0

    while True:
        grabbed, frame = camera.read()
        if not grabbed or frame is None:
            if camera_was_connected:
                camera_was_connected = False
                if audio_engine.mode == "OUTDOOR":
                    voice_engine.speak("Camera connection lost", key="cam_state", cooldown=5.0)
            display_frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
            cv2.putText(display_frame, "Connecting to Mobile Camera...", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            cv2.imshow("SoundStride - 3D Spatial Audio Navigation", display_frame)
            if cv2.waitKey(50) & 0xFF == ord('q'):
                break
            continue

        if not camera_was_connected:
            camera_was_connected = True
            if audio_engine.mode == "OUTDOOR":
                voice_engine.speak("Camera connected", key="cam_state", cooldown=3.0)

        if frame.shape[1] != FRAME_W or frame.shape[0] != FRAME_H:
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        current_time = time.time()
        fps_counter += 1
        if (current_time - fps_last_time) >= 1.0:
            fps_display = fps_counter / (current_time - fps_last_time)
            fps_counter = 0
            fps_last_time = current_time

        midas_worker.submit_frame(frame)
        metric_depth_map = midas_worker.get_latest_depth()

        yolo_input = enhance_low_light(frame, clahe)
        results = yolo_model(yolo_input, imgsz=yolo_imgsz, conf=CONF_THRESHOLD, iou=0.45, agnostic_nms=True, verbose=False, device=device)

        raw_detections = []
        traffic_signal = None
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                class_name = yolo_model.names[cls_id]
                if class_name in IGNORED_CLASSES:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = int(np.clip(x1, 0, FRAME_W - 1)), int(np.clip(y1, 0, FRAME_H - 1)), int(np.clip(x2, 0, FRAME_W - 1)), int(np.clip(y2, 0, FRAME_H - 1))
                if x2 <= x1 or y2 <= y1:
                    continue

                if audio_engine.mode == "OUTDOOR" and class_name.lower() == "traffic light" and traffic_signal is None:
                    traffic_signal = analyze_traffic_light(frame, (x1, y1, x2, y2))

                x_center = (x1 + x2) / 2.0
                y_center = (y1 + y2) / 2.0

                box_depth_crop = metric_depth_map[y1:y2, x1:x2]
                if box_depth_crop.size > 0:
                    Z = float(np.median(box_depth_crop))
                else:
                    Z = 2.0
                Z = float(np.clip(Z, 0.2, 10.0))

                X = (x_center - (FRAME_W / 2.0)) * Z / FX

                raw_detections.append({
                    'class_name': class_name,
                    'box': (x1, y1, x2, y2),
                    'centroid': (x_center, y_center),
                    'X': X,
                    'Z': Z
                })

        raw_detections = _filter_screen_detections(raw_detections)
        detected_hazards = tracker.update(raw_detections, current_time, metric_depth_map, FRAME_W, FX)

        for hazard in detected_hazards:
            Z = hazard['Z']
            closing_speed = hazard['closing_speed']
            proximity_score = 1.0 / float(np.clip(Z, 0.2, 10.0))
            approach_score = max(0.0, closing_speed)
            hazard['priority_score'] = proximity_score + 1.5 * approach_score

        detected_hazards.sort(key=lambda item: item['priority_score'], reverse=True)

        audio_status = audio_engine.process_and_play(detected_hazards, metric_depth_map, frame.shape)

        if audio_engine.mode == "OUTDOOR":
            excluded_boxes = [hz['box'] for hz in detected_hazards]
            zebra_hit = detect_zebra_crossing(frame, excluded_boxes=excluded_boxes, depth_map=metric_depth_map)
            if zebra_hit is not None:
                zebra_streak += 1
                if zebra_streak >= 4:
                    zebra_state = zebra_hit
            else:
                zebra_streak = 0
                zebra_state = None
        else:
            zebra_streak = 0
            zebra_state = None

        auto_mode, mode_changed = env_detector.update(frame, metric_depth_map, detected_hazards, zebra_state, current_time)
        if mode_changed:
            audio_engine.set_mode(auto_mode)
            if auto_mode == "OUTDOOR" and not audio_engine.muted:
                voice_engine.speak("Outdoor mode", key="mode_switch", cooldown=2.0, interrupt=True)
            elif auto_mode == "INDOOR":
                zebra_streak = 0
                zebra_state = None
                voice_engine.set_muted(True)
                voice_engine.set_muted(audio_engine.muted)

        if audio_engine.mode == "OUTDOOR":
            if zebra_state is not None:
                z_dir, z_norm = zebra_state
                z_pan_x = float(np.clip((z_norm - 0.5) * 1.2, -1.0, 1.0))
                if z_dir == "LEFT":
                    voice_engine.speak("Zebra crossing to your left", X=z_pan_x, Z=1.2, key="zebra", cooldown=6.0)
                elif z_dir == "RIGHT":
                    voice_engine.speak("Zebra crossing to your right", X=z_pan_x, Z=1.2, key="zebra", cooldown=6.0)
                else:
                    voice_engine.speak("Zebra crossing ahead", X=0.0, Z=1.2, key="zebra", cooldown=6.0)

            if traffic_signal == "RED":
                voice_engine.speak("Red light ahead", key="traffic_sig", cooldown=4.0)
            elif traffic_signal == "GREEN":
                voice_engine.speak("Green light ahead", key="traffic_sig", cooldown=4.0)

            if audio_status == "DROP-OFF WARNING":
                voice_engine.speak("Step down ahead", key="drop_off", cooldown=3.5)
            elif detected_hazards:
                top_hz = detected_hazards[0]
                if top_hz['closing_speed'] > 0.6 and top_hz['Z'] < 1.8:
                    voice_engine.speak(
                        f"{top_hz['class_name']} approaching",
                        X=top_hz['X'],
                        Z=top_hz['Z'],
                        key=f"approach_{top_hz['id']}",
                        cooldown=3.0
                    )

        session_logger.log(
            fps_display,
            audio_engine.mode,
            audio_engine.muted,
            detected_hazards,
            audio_status,
            traffic_signal
        )

        center_x1 = int(FRAME_W * 0.30)
        center_x2 = int(FRAME_W * 0.70)
        cv2.rectangle(frame, (center_x1, 0), (center_x2, FRAME_H), (50, 50, 50), 1)

        for rank, hazard in enumerate(detected_hazards):
            x1, y1, x2, y2 = hazard['box']
            Z = hazard['Z']
            X = hazard['X']
            dz = hazard['closing_speed']
            priority = hazard['priority_score']
            name = hazard['class_name']
            obj_id = hazard['id']

            if Z < 1.0:
                color = (0, 0, 255)
            elif Z < 2.0:
                color = (0, 255, 255)
            else:
                color = (0, 255, 0)

            thickness = 3 if rank < 3 else 1
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            label = f"[{obj_id}] {name} X:{X:+.1f}m Z:{Z:.1f}m dZ:{dz:+.1f} P:{priority:.1f}"
            cv2.putText(frame, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

        sig_tag = f" | Signal: {traffic_signal}" if (audio_engine.mode == "OUTDOOR" and traffic_signal) else ""
        zebra_tag = f" | Zebra Crossing: {zebra_state[0]}" if (audio_engine.mode == "OUTDOOR" and zebra_state) else ""
        banner_text = f"FPS: {fps_display:.1f} | {audio_engine.mode}{sig_tag}{zebra_tag} | {audio_status}"
        cv2.rectangle(frame, (0, 0), (FRAME_W, 30), (20, 20, 20), -1)
        cv2.putText(frame, banner_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        if audio_engine.mode == "OUTDOOR" and zebra_state is not None:
            zx = int(zebra_state[1] * FRAME_W)
            cv2.putText(frame, f"ZEBRA CROSSING ({zebra_state[0]})", (max(10, zx - 110), FRAME_H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)

        cv2.imshow("SoundStride - 3D Spatial Audio Navigation", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') or key == ord('v') or key == ord('V'):
            if audio_engine.mode == "OUTDOOR":
                ranged = [hz for hz in detected_hazards if hz['Z'] <= audio_engine.max_range][:3]
                parts = [
                    f"{hz['class_name']} at {format_clock_direction(hz['X'], hz['Z'])}, {hz['Z']:.1f} meters"
                    for hz in ranged
                ]
                if zebra_state is not None:
                    parts.append(f"Zebra crossing {zebra_state[0].lower()}")
                if not parts:
                    voice_engine.speak("Path clear", interrupt=True)
                else:
                    voice_engine.speak(". ".join(parts), interrupt=True)
        elif key == ord('m') or key == ord('M'):
            new_mute = not audio_engine.muted
            audio_engine.set_muted(new_mute)
            voice_engine.set_muted(new_mute)
            if audio_engine.mode == "OUTDOOR":
                if new_mute:
                    voice_engine.speak("Audio muted", key="system_mute", cooldown=0.5, interrupt=True)
                else:
                    voice_engine.speak("Audio active", key="system_mute", cooldown=0.5, interrupt=True)
        elif key == ord('p') or key == ord('P'):
            new_mode = "OUTDOOR" if audio_engine.mode == "INDOOR" else "INDOOR"
            audio_engine.set_mode(new_mode)
            env_detector.set_manual_mode(new_mode, hold_seconds=30.0, now=current_time)
            if new_mode == "OUTDOOR" and not audio_engine.muted:
                voice_engine.speak("Outdoor mode", interrupt=True)
            else:
                voice_engine.set_muted(True)
                voice_engine.set_muted(audio_engine.muted)

    camera.stop()
    midas_worker.stop()
    voice_engine.stop()
    session_logger.close()
    audio_engine.stop()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
