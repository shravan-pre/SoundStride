import cv2
import torch
import numpy as np
from ultralytics import YOLO

# --- [ADDITION 1: Import and Initialize Audio Engine] ---
from audio_engine import SoundStrideAudioEngine
audio = SoundStrideAudioEngine()
# --------------------------------------------------------

PHONE_IP_URL = "http://10.103.68.57:8080/video"

print("Loading YOLOv8 Nano Model...")
yolo_model = YOLO("yolov8n.pt")
  
print("Loading MiDaS Lightweight Depth Model...")
# MiDaS_small is optimized for fast real-time CPU/GPU performance
midas_type = "MiDaS_small"
midas = torch.hub.load("intel-isl/MiDaS", midas_type)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)
midas.eval()

# Load MiDaS transformation pipeline for input frames
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform if midas_type == "MiDaS_small" else midas_transforms.dpt_transform

FRAME_W = 640
FRAME_H = 480
FX = 600.0  # Horizontal focal length in pixels


print(f"Connecting to Phone Stream: {PHONE_IP_URL}")
cap = cv2.VideoCapture(PHONE_IP_URL)

if not cap.isOpened():
    print("Error: Could not connect to camera stream.")
    exit()

print("Tracking objects using YOLOv8 + MiDaS Neural Depth... Press 'q' to quit.")

while True:
    grabbed= cap.grab()
    if not grabbed:
        print("Unable to recieve packets")
        break
    ret, frame = cap.retrieve()
    if not ret:
        print("Failed to receive frame.")
        break

    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

  
    input_batch = transform(img_rgb).to(device)
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img_rgb.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()


  
    depth_map_normalized = cv2.normalize(depth_map, None, 0, 1, norm_type=cv2.NORM_MINMAX)
    metric_depth_map = 1.0 / (depth_map_normalized + 0.05) * 0.5

 
    results = yolo_model(frame, stream=True, verbose=False)

    # --- [ADDITION 2: Collect detected hazards in a list] ---
    detected_hazards = []
    # -------------------------------------------------------

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            class_name = yolo_model.names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            x_center = (x1 + x2) / 2.0

            # Crop MiDaS depth map using YOLO bounding box coordinates
            box_depth_region = metric_depth_map[y1:y2, x1:x2]
            
            if box_depth_region.size > 0:
                # Average depth of pixels inside bounding box (Z)
                Z = float(np.median(box_depth_region))
                
                # Compute X offset (left/right position)
                X = (x_center - (FRAME_W / 2.0)) * Z / FX

                # Store hazard for the audio engine
                detected_hazards.append({'class_name': class_name, 'X': X, 'Z': Z})

                # Visualization Overlay
                label = f"{class_name}: X={X:.1f}m Z={Z:.1f}m"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 2)
                
    # --- [ADDITION 3: Trigger Audio Engine Processing] ---
    # Sort hazards by distance (closest first)
    detected_hazards = sorted(detected_hazards, key=lambda item: item['Z'])
    print("Detected hazards list:", [h['class_name'] for h in detected_hazards])
    status = audio.process_and_play(detected_hazards, metric_depth_map, frame.shape)
    cv2.putText(frame, f"Audio: {status}", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    # -----------------------------------------------------

    cv2.imshow("SoundStride - YOLOv8 + MiDaS Neural 3D Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# --- [ADDITION 4: Shutdown Audio Engine] ---
audio.stop()
# -------------------------------------------