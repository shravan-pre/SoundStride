import os
import csv
import time
from datetime import datetime

class SessionLogger:
    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(log_dir, f"soundstride_{stamp}.csv")
        self.file = open(self.filepath, mode="w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            "timestamp", "fps", "mode", "muted", "num_hazards",
            "top_class", "top_X", "top_Z", "top_dZ", "audio_status", "traffic_signal"
        ])
        self.last_log_time = 0.0
        self.log_interval = 0.25

    def log(self, fps, mode, muted, hazards, audio_status, traffic_signal):
        now = time.time()
        if (now - self.last_log_time) < self.log_interval:
            return
        self.last_log_time = now
        if hazards:
            top = hazards[0]
            top_class = top.get("class_name", "")
            top_X = round(float(top.get("X", 0.0)), 3)
            top_Z = round(float(top.get("Z", 0.0)), 3)
            top_dZ = round(float(top.get("closing_speed", 0.0)), 3)
        else:
            top_class, top_X, top_Z, top_dZ = "", "", "", ""
        self.writer.writerow([
            round(now, 3), round(float(fps), 2), mode, int(bool(muted)),
            len(hazards), top_class, top_X, top_Z, top_dZ,
            audio_status, traffic_signal or ""
        ])
        self.file.flush()

    def close(self):
        if self.file and not self.file.closed:
            self.file.flush()
            self.file.close()
