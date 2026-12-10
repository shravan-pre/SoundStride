import cv2
import numpy as np


def analyze_traffic_light(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1 = int(np.clip(x1, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    x2 = int(np.clip(x2, 0, w))
    y2 = int(np.clip(y2, 0, h))
    if (x2 - x1) < 8 or (y2 - y1) < 12:
        return None
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    red_mask = (((h_ch <= 10) | (h_ch >= 165)) & (s_ch >= 110) & (v_ch >= 120))
    green_mask = ((h_ch >= 40) & (h_ch <= 90) & (s_ch >= 100) & (v_ch >= 110))
    total = float(roi.shape[0] * roi.shape[1])
    red_ratio = float(np.count_nonzero(red_mask)) / total
    green_ratio = float(np.count_nonzero(green_mask)) / total
    if red_ratio >= 0.03 and red_ratio > green_ratio * 1.8:
        return "RED"
    if green_ratio >= 0.03 and green_ratio > red_ratio * 1.8:
        return "GREEN"
    return None


def detect_zebra_crossing(frame, excluded_boxes=None, depth_map=None):
    h, w = frame.shape[:2]
    y_start = int(h * 0.48)
    y_end = int(h * 0.95)
    roi = frame[y_start:y_end, :]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 40 or roi_w < 80:
        return None

    # Reject close flat vertical planes (e.g., laptop screen or desk right in front of camera)
    if depth_map is not None and depth_map.size > 0:
        depth_roi = depth_map[y_start:y_end, :]
        if depth_roi.size > 0 and float(np.median(depth_roi)) < 1.05:
            return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    _, s_ch, v_ch = cv2.split(hsv)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    local_mean = cv2.blur(blur, (61, 15))

    white_mask = ((blur.astype(np.int16) - local_mean.astype(np.int16)) >= 30) & (v_ch >= 145) & (s_ch <= 75)

    if excluded_boxes:
        for bx1, by1, bx2, by2 in excluded_boxes:
            ry1 = max(0, int(by1) - y_start)
            ry2 = min(roi_h, int(by2) - y_start)
            rx1 = max(0, int(bx1))
            rx2 = min(roi_w, int(bx2))
            if ry2 > ry1 and rx2 > rx1:
                white_mask[ry1:ry2, rx1:rx2] = False

    # Close tiny 1-2px gaps inside painted road stripes without merging separate stripes
    kernel_v = np.ones((5, 3), dtype=np.uint8)
    cleaned = cv2.morphologyEx(white_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel_v)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    min_stripe_h = max(18, int(roi_h * 0.16))
    max_stripe_w = max(24, int(roi_w * 0.16))

    stripes = []
    for lbl in range(1, num_labels):
        sx, sy, sw, sh, area = [int(v) for v in stats[lbl]]
        if sw < 8 or sw > max_stripe_w or sh < min_stripe_h:
            continue
        fill_ratio = float(area) / float(sw * sh)
        if fill_ratio < 0.45:
            continue
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])
        stripes.append({
            "x1": sx, "y1": sy, "x2": sx + sw, "y2": sy + sh,
            "w": sw, "h": sh, "cx": cx, "cy": cy
        })

    if len(stripes) < 4:
        return None

    # Keep stripes belonging to the main horizontal crossing band
    median_cy = float(np.median([s["cy"] for s in stripes]))
    band_stripes = [s for s in stripes if abs(s["cy"] - median_cy) <= roi_h * 0.25]
    if len(band_stripes) < 4:
        return None

    band_stripes.sort(key=lambda s: s["x1"])

    # Walk adjacent pairs and pick the longest contiguous evenly-spaced run of >= 4 stripes
    widths = np.array([s["w"] for s in band_stripes], dtype=np.float32)
    gaps = np.array([band_stripes[i + 1]["x1"] - band_stripes[i]["x2"] for i in range(len(band_stripes) - 1)], dtype=np.float32)
    good_gaps = gaps[(gaps >= 8) & (gaps <= roi_w * 0.20)]
    if len(good_gaps) < 3:
        return None

    if float(np.std(widths)) > float(np.mean(widths)) * 0.55:
        return None
    if float(np.std(good_gaps)) > float(np.mean(good_gaps)) * 0.55:
        return None

    # Verify dark, low-saturation asphalt road in the gaps between the white stripes
    y_band_top = max(0, int(np.median([s["y1"] for s in band_stripes])))
    y_band_bot = min(roi_h, int(np.median([s["y2"] for s in band_stripes])))
    if (y_band_bot - y_band_top) < min_stripe_h:
        return None

    stripe_vals = []
    for s in band_stripes:
        patch_v = v_ch[s["y1"]:s["y2"], s["x1"]:s["x2"]]
        if patch_v.size > 0:
            stripe_vals.append(float(np.mean(patch_v)))

    gap_vals = []
    gap_sats = []
    for i in range(len(band_stripes) - 1):
        gx1 = band_stripes[i]["x2"]
        gx2 = band_stripes[i + 1]["x1"]
        if (gx2 - gx1) >= 6:
            gv = v_ch[y_band_top:y_band_bot, gx1:gx2]
            gs = s_ch[y_band_top:y_band_bot, gx1:gx2]
            if gv.size > 0:
                gap_vals.append(float(np.mean(gv)))
                gap_sats.append(float(np.mean(gs)))

    if not stripe_vals or len(gap_vals) < 3:
        return None

    mean_stripe_v = float(np.mean(stripe_vals))
    mean_gap_v = float(np.mean(gap_vals))
    mean_gap_s = float(np.mean(gap_sats))

    # Reject bright screens/white UIs where "gaps" are also bright or colorful
    if mean_gap_v > 135.0 or mean_gap_s > 85.0:
        return None
    if (mean_stripe_v - mean_gap_v) < 45.0:
        return None

    center_x_norm = float(np.mean([s["cx"] for s in band_stripes])) / float(w)
    if center_x_norm < 0.35:
        return "LEFT", center_x_norm
    if center_x_norm > 0.65:
        return "RIGHT", center_x_norm
    return "AHEAD", center_x_norm


def format_clock_direction(X, Z):
    deg = float(np.degrees(np.arctan2(X, max(Z, 0.1))))
    if deg < -60.0:
        return "9 o'clock"
    if deg < -30.0:
        return "10 o'clock"
    if deg < -12.0:
        return "11 o'clock"
    if deg <= 12.0:
        return "12 o'clock"
    if deg <= 30.0:
        return "1 o'clock"
    if deg <= 60.0:
        return "2 o'clock"
    return "3 o'clock"


class DepthHazardAnalyzer:
    def __init__(self):
        self.prev_floor_dist = None
        self.drop_counter = 0

    def analyze(self, depth_map, frame_shape):
        h, w = frame_shape[:2]
        x1 = int(w * 0.30)
        x2 = int(w * 0.70)
        full_center = depth_map[:, x1:x2]
        chest_zone = depth_map[int(h * 0.25):int(h * 0.75), x1:x2]
        overhead_zone = depth_map[0:int(h * 0.30), x1:x2]
        mid_lower_zone = depth_map[int(h * 0.50):int(h * 0.70), x1:x2]
        floor_zone = depth_map[int(h * 0.74):int(h * 0.96), x1:x2]

        center_dist = float(np.median(full_center)) if full_center.size > 0 else 10.0
        chest_dist = float(np.median(chest_zone)) if chest_zone.size > 0 else 10.0
        overhead_dist = float(np.median(overhead_zone)) if overhead_zone.size > 0 else 10.0
        mid_lower_dist = float(np.median(mid_lower_zone)) if mid_lower_zone.size > 0 else 2.0
        floor_dist = float(np.median(floor_zone)) if floor_zone.size > 0 else 2.0

        is_drop_raw = False
        if 0.7 <= mid_lower_dist <= 3.0:
            if floor_dist > 2.4 * mid_lower_dist and floor_dist > 3.2:
                is_drop_raw = True
            elif self.prev_floor_dist is not None and (floor_dist - self.prev_floor_dist) > 1.8 and floor_dist > 3.0:
                is_drop_raw = True

        if self.prev_floor_dist is None:
            self.prev_floor_dist = floor_dist
        else:
            self.prev_floor_dist = 0.4 * floor_dist + 0.6 * self.prev_floor_dist

        if is_drop_raw:
            self.drop_counter += 1
        else:
            self.drop_counter = 0

        if center_dist < 0.5 or chest_dist < 0.5:
            return "CHEST_COLLISION", min(center_dist, chest_dist)
        if overhead_dist < 0.6:
            return "OVERHEAD_COLLISION", overhead_dist
        if self.drop_counter >= 2:
            return "DROP_OFF", floor_dist
        return None, center_dist


class EnvironmentModeDetector:
    def __init__(self, current_mode="INDOOR"):
        self.current_mode = current_mode
        self.outdoor_streak = 0
        self.sky_streak = 0
        self.indoor_streak = 0
        self.manual_hold_until = 0.0
        self.outdoor_classes = {
            "car", "bus", "truck", "motorcycle", "van", "taxi", "ambulance",
            "traffic light", "traffic sign", "stop sign", "fire hydrant", "parking meter"
        }
        self.indoor_classes = {
            "chair", "couch", "loveseat", "sofa bed", "studio couch",
            "bed", "desk", "dining table", "coffee table", "wardrobe",
            "closet", "cabinetry", "bookcase", "television", "tv",
            "laptop", "keyboard", "computer keyboard", "mouse", "computer mouse",
            "remote", "remote control", "cell phone", "mobile phone",
            "refrigerator", "microwave", "microwave oven", "oven", "toaster",
            "sink", "toilet", "bathtub", "shower", "book", "potted plant",
            "clock", "vase", "cup", "bowl"
        }

    def set_manual_mode(self, mode, hold_seconds=30.0, now=0.0):
        self.current_mode = mode
        self.outdoor_streak = 0
        self.sky_streak = 0
        self.indoor_streak = 0
        self.manual_hold_until = now + hold_seconds

    def _detect_open_sky(self, frame, depth_map):
        h, _ = frame.shape[:2]
        top_region = frame[0:int(h * 0.22), :]
        top_depth_arr = depth_map[0:int(h * 0.22), :]
        bot_depth_arr = depth_map[int(h * 0.65):, :]
        if top_region.size == 0 or top_depth_arr.size == 0 or bot_depth_arr.size == 0:
            return False

        top_depth = float(np.median(top_depth_arr))
        bot_depth = float(np.median(bot_depth_arr))
        # Open sky must be far above while the ground ahead is markedly closer
        if top_depth <= 7.0 or bot_depth >= top_depth * 0.65:
            return False

        top_gray_img = cv2.cvtColor(top_region, cv2.COLOR_BGR2GRAY)
        top_gray = float(np.mean(top_gray_img))
        lap_var = float(cv2.Laplacian(top_gray_img, cv2.CV_32F).var())
        b_mean, _, r_mean = [float(np.mean(top_region[:, :, c])) for c in range(3)]

        is_blue_sky = (b_mean - r_mean) > 18.0 and top_gray > 110.0
        is_bright_overcast = top_gray > 188.0 and lap_var < 60.0
        return (is_blue_sky or is_bright_overcast) and lap_var < 95.0

    def update(self, frame, depth_map, detected_hazards, zebra_state, now):
        if now < self.manual_hold_until:
            return self.current_mode, False

        h, _ = frame.shape[:2]
        top_depth = float(np.median(depth_map[0:int(h * 0.25), :])) if depth_map.size > 0 else 2.5
        bot_depth = float(np.median(depth_map[int(h * 0.65):, :])) if depth_map.size > 0 else 2.5

        names = {hz["class_name"].strip().lower() for hz in detected_hazards}
        has_outdoor_obj = bool(names & self.outdoor_classes)
        has_indoor_obj = bool(names & self.indoor_classes)
        has_open_sky = self._detect_open_sky(frame, depth_map) if (not has_indoor_obj) else False

        if has_indoor_obj:
            self.indoor_streak += 1
            self.outdoor_streak = 0
            self.sky_streak = 0
        elif has_outdoor_obj:
            self.outdoor_streak += 1
            self.sky_streak = 0
            self.indoor_streak = 0
        elif has_open_sky:
            self.sky_streak += 1
            self.outdoor_streak = max(0, self.outdoor_streak - 1)
            self.indoor_streak = 0
        elif top_depth < 2.8 and bot_depth < 2.8:
            self.indoor_streak += 1
            self.outdoor_streak = 0
            self.sky_streak = 0
        else:
            self.outdoor_streak = max(0, self.outdoor_streak - 1)
            self.sky_streak = max(0, self.sky_streak - 1)
            self.indoor_streak = max(0, self.indoor_streak - 1)

        if self.current_mode == "INDOOR" and (self.outdoor_streak >= 12 or self.sky_streak >= 25):
            self.current_mode = "OUTDOOR"
            self.outdoor_streak = 0
            self.sky_streak = 0
            return self.current_mode, True

        if self.current_mode == "OUTDOOR" and self.indoor_streak >= 10:
            self.current_mode = "INDOOR"
            self.indoor_streak = 0
            return self.current_mode, True

        return self.current_mode, False
