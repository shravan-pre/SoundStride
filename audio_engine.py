import os
import csv
import glob
import time
import wave
import pygame
import numpy as np
from road_vision import DepthHazardAnalyzer


class SoundStrideAudioEngine:
    def __init__(self, esc50_base_dir="ESC-50-master", max_channels=3):
        pygame.mixer.pre_init(frequency=44100, size=-16, channels=2, buffer=1024)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(max_channels + 3)
        self.sample_rate = 44100
        self.max_channels = max_channels
        self.hazard_channels = [pygame.mixer.Channel(i) for i in range(max_channels)]
        self.beep_channel = pygame.mixer.Channel(max_channels)
        self.base_dir = esc50_base_dir
        self.audio_dir = os.path.join(esc50_base_dir, "audio")
        self.csv_path = os.path.join(esc50_base_dir, "meta", "esc50.csv")

        # Warm, natural synthesized earcons for proximity alerts & specific UI/navigation cues
        self.raw_beep_array = self._generate_warm_alert(freq=660.0, duration=0.18, repeats=1)
        self.raw_overhead_beep = self._generate_warm_alert(freq=880.0, duration=0.18, repeats=1)
        self.raw_dropoff_chime = self._generate_dropoff_chime()
        self.fallback_earcon = self._generate_marimba_tap(base_freq=330.0, duration=0.28)

        self.synth_earcons = {
            "phone_chime": self._generate_two_note_chime(659.25, 880.0, note_dur=0.11),
            "screen_hum": self._generate_marimba_tap(base_freq=246.94, duration=0.30),
            "crosswalk_tick": self._generate_two_note_chime(784.0, 784.0, note_dur=0.09),
            "bicycle_bell": self._generate_two_note_chime(1046.5, 1318.5, note_dur=0.13),
            "appliance_hum": self._generate_marimba_tap(base_freq=196.0, duration=0.32),
            "soft_tap": self._generate_marimba_tap(base_freq=349.23, duration=0.24),
        }

        self.depth_analyzer = DepthHazardAnalyzer()
        self.mode = "INDOOR"
        self.max_range = 2.8
        self.muted = False

        self.category_ids = {
            'dog': 0, 'rooster': 1, 'pig': 2, 'cow': 3, 'frog': 4, 'cat': 5, 'hen': 6,
            'insects': 7, 'sheep': 8, 'crow': 9, 'rain': 10, 'sea_waves': 11,
            'crackling_fire': 12, 'crickets': 13, 'chirping_birds': 14, 'water_drops': 15,
            'wind': 16, 'pouring_water': 17, 'toilet_flush': 18, 'thunderstorm': 19,
            'crying_baby': 20, 'sneezing': 21, 'clapping': 22, 'breathing': 23,
            'coughing': 24, 'footsteps': 25, 'laughing': 26, 'brushing_teeth': 27,
            'snoring': 28, 'drinking_sipping': 29, 'door_wood_knock': 30, 'mouse_click': 31,
            'keyboard_typing': 32, 'door_wood_creaks': 33, 'can_opening': 34,
            'washing_machine': 35, 'vacuum_cleaner': 36, 'clock_alarm': 37,
            'clock_tick': 38, 'glass_breaking': 39, 'helicopter': 40, 'chainsaw': 41,
            'siren': 42, 'car_horn': 43, 'engine': 44, 'train': 45, 'church_bells': 46,
            'airplane': 47, 'fireworks': 48, 'hand_saw': 49
        }

        # Natural, non-startling mappings for COCO & OIV7 classes (synth:* uses warm earcons)
        self.class_mappings = {
            # People
            'person': 'footsteps', 'man': 'footsteps', 'woman': 'footsteps',
            'boy': 'footsteps', 'girl': 'footsteps', 'human body': 'footsteps',

            # Solid indoor obstacles & furniture -> natural soft wooden knock
            'door': 'door_wood_knock', 'stairs': 'footsteps', 'ladder': 'door_wood_knock',
            'chair': 'door_wood_knock', 'couch': 'door_wood_knock', 'loveseat': 'door_wood_knock',
            'sofa bed': 'door_wood_knock', 'studio couch': 'door_wood_knock', 'sofa': 'door_wood_knock',
            'bench': 'door_wood_knock', 'stool': 'door_wood_knock', 'table': 'door_wood_knock',
            'coffee table': 'door_wood_knock', 'kitchen & dining room table': 'door_wood_knock',
            'dining table': 'door_wood_knock', 'desk': 'door_wood_knock',
            'bed': 'door_wood_knock', 'infant bed': 'door_wood_knock', 'pillow': 'synth:soft_tap',
            'wardrobe': 'door_wood_knock', 'closet': 'door_wood_knock',
            'cabinetry': 'door_wood_knock', 'bathroom cabinet': 'door_wood_knock',
            'bookcase': 'door_wood_knock', 'chest of drawers': 'door_wood_knock',
            'drawer': 'door_wood_knock', 'cupboard': 'door_wood_knock',
            'shelf': 'door_wood_knock', 'countertop': 'door_wood_knock',
            'nightstand': 'door_wood_knock', 'filing cabinet': 'door_wood_knock',
            'furniture': 'door_wood_knock',

            # Electronics & personal devices -> natural clicks / typing / gentle chimes (never alarms/screams)
            'television': 'synth:screen_hum', 'tv': 'synth:screen_hum',
            'computer monitor': 'synth:screen_hum',
            'laptop': 'keyboard_typing', 'computer keyboard': 'keyboard_typing',
            'keyboard': 'keyboard_typing', 'musical keyboard': 'synth:phone_chime',
            'computer mouse': 'mouse_click', 'mouse': 'mouse_click',
            'remote control': 'mouse_click', 'remote': 'mouse_click',
            'mobile phone': 'synth:phone_chime', 'cell phone': 'synth:phone_chime',
            'telephone': 'synth:phone_chime', 'corded phone': 'synth:phone_chime',
            'tablet computer': 'synth:phone_chime', 'ipod': 'synth:phone_chime',
            'camera': 'mouse_click', 'calculator': 'mouse_click',

            # Appliances & water fixtures
            'toilet': 'water_drops', 'bidet': 'water_drops',
            'sink': 'pouring_water', 'bathtub': 'pouring_water', 'shower': 'rain',
            'refrigerator': 'synth:appliance_hum', 'washing machine': 'washing_machine',
            'dishwasher': 'pouring_water', 'microwave oven': 'synth:appliance_hum',
            'microwave': 'synth:appliance_hum', 'oven': 'synth:appliance_hum',
            'toaster': 'synth:soft_tap', 'hair drier': 'wind', 'hair dryer': 'wind',
            'clock': 'clock_tick', 'wall clock': 'clock_tick', 'digital clock': 'clock_tick',
            'alarm clock': 'clock_tick', 'watch': 'clock_tick',

            # Outdoor vehicles & traffic
            'car': 'car_horn', 'taxi': 'car_horn', 'limousine': 'car_horn',
            'bus': 'engine', 'truck': 'engine', 'van': 'engine',
            'motorcycle': 'engine', 'snowmobile': 'engine', 'golf cart': 'engine',
            'land vehicle': 'engine', 'vehicle': 'engine',
            'ambulance': 'siren',
            'train': 'train',
            'bicycle': 'synth:bicycle_bell', 'unicycle': 'synth:bicycle_bell',
            'skateboard': 'footsteps', 'roller skates': 'footsteps',
            'airplane': 'airplane', 'aircraft': 'airplane', 'helicopter': 'helicopter',
            'boat': 'sea_waves', 'watercraft': 'sea_waves', 'surfboard': 'sea_waves',
            'traffic light': 'synth:crosswalk_tick',
            'stop sign': 'synth:crosswalk_tick',
            'traffic sign': 'synth:crosswalk_tick',
            'parking meter': 'clock_tick',
            'fire hydrant': 'water_drops',

            # Animals & nature
            'dog': 'dog', 'cat': 'cat', 'bird': 'chirping_birds',
            'crow': 'crow', 'duck': 'hen', 'chicken': 'rooster',
            'cow': 'cow', 'sheep': 'sheep', 'pig': 'pig', 'horse': 'footsteps',
            'bear': 'wind', 'elephant': 'wind', 'zebra': 'footsteps', 'giraffe': 'wind',
            'tree': 'wind', 'palm tree': 'wind', 'plant': 'wind',
            'houseplant': 'chirping_birds', 'potted plant': 'chirping_birds', 'flower': 'chirping_birds',

            # Everyday indoor items -> calm taps/water cues (never glass_breaking or crying_baby)
            'bottle': 'water_drops', 'wine glass': 'water_drops',
            'cup': 'water_drops', 'coffee cup': 'water_drops', 'mug': 'water_drops',
            'bowl': 'water_drops', 'plate': 'synth:soft_tap', 'vase': 'synth:soft_tap',
            'fork': 'synth:soft_tap', 'spoon': 'synth:soft_tap', 'knife': 'synth:soft_tap',
            'scissors': 'mouse_click', 'toothbrush': 'brushing_teeth',
            'book': 'synth:soft_tap', 'backpack': 'synth:soft_tap',
            'handbag': 'synth:soft_tap', 'suitcase': 'door_wood_knock',
            'umbrella': 'rain', 'teddy bear': 'synth:soft_tap',
            'sports ball': 'synth:soft_tap', 'ball': 'synth:soft_tap',
            'tennis racket': 'synth:soft_tap', 'baseball bat': 'door_wood_knock',
            'tie': 'synth:soft_tap',
            'banana': 'synth:soft_tap', 'apple': 'synth:soft_tap', 'orange': 'synth:soft_tap',
            'sandwich': 'synth:soft_tap', 'broccoli': 'synth:soft_tap', 'carrot': 'synth:soft_tap',
            'hot dog': 'synth:soft_tap', 'pizza': 'synth:soft_tap', 'donut': 'synth:soft_tap',
            'cake': 'synth:soft_tap',
            'window': 'synth:soft_tap', 'mirror': 'synth:soft_tap',
        }

        self.passive_small_classes = {
            'cell phone', 'mobile phone', 'mouse', 'computer mouse', 'remote', 'remote control',
            'keyboard', 'computer keyboard', 'book', 'cup', 'bottle', 'wine glass', 'bowl',
            'fork', 'spoon', 'knife', 'scissors', 'toothbrush', 'tie', 'clock', 'vase',
            'apple', 'banana', 'orange', 'sandwich', 'broccoli', 'carrot', 'hot dog',
            'pizza', 'donut', 'cake', 'teddy bear'
        }

        self.sound_bank = self._load_dataset_sounds()
        self.object_last_pulse = {}
        self.track_to_channel = {}
        self.track_variation_idx = {}
        self.last_beep_pulse = 0.0

    def _apply_smooth_envelope(self, wave_arr, fade_in_sec=0.020, fade_out_sec=0.090):
        arr = wave_arr.astype(np.float32).copy()
        n = len(arr)
        if n < 16:
            return arr
        fi = min(int(self.sample_rate * fade_in_sec), n // 3)
        fo = min(int(self.sample_rate * fade_out_sec), n // 2)
        if fi > 1:
            win_in = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fi)))
            arr[:fi] *= win_in.astype(np.float32)
        if fo > 1:
            win_out = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fo)))
            arr[-fo:] *= win_out.astype(np.float32)
        return arr

    def _generate_marimba_tap(self, base_freq=330.0, duration=0.26):
        n = int(self.sample_rate * duration)
        t = np.linspace(0.0, duration, n, endpoint=False)
        env = np.exp(-14.0 * t)
        wave_arr = (
            0.70 * np.sin(2.0 * np.pi * base_freq * t)
            + 0.22 * np.sin(2.0 * np.pi * (base_freq * 2.0) * t) * np.exp(-22.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * (base_freq * 3.0) * t) * np.exp(-32.0 * t)
        ) * env
        peak = float(np.max(np.abs(wave_arr)))
        if peak > 0.0:
            wave_arr = wave_arr * (12000.0 / peak)
        return self._apply_smooth_envelope(wave_arr, fade_in_sec=0.012, fade_out_sec=0.060)

    def _generate_two_note_chime(self, f1, f2, note_dur=0.11):
        gap = int(self.sample_rate * 0.025)
        n1 = self._generate_marimba_tap(base_freq=f1, duration=note_dur)
        n2 = self._generate_marimba_tap(base_freq=f2, duration=note_dur + 0.06)
        combined = np.concatenate((n1, np.zeros(gap, dtype=np.float32), n2))
        return combined.astype(np.float32)

    def _generate_warm_alert(self, freq=660.0, duration=0.16, repeats=1):
        n = int(self.sample_rate * duration)
        t = np.linspace(0.0, duration, n, endpoint=False)
        env = np.exp(-12.0 * t)
        w = (
            0.72 * np.sin(2.0 * np.pi * freq * t)
            + 0.28 * np.sin(2.0 * np.pi * (freq * 1.5) * t)
        ) * env
        w = self._apply_smooth_envelope(w, fade_in_sec=0.010, fade_out_sec=0.045)
        peak = float(np.max(np.abs(w)))
        if peak > 0.0:
            w = w * (18000.0 / peak)
        if repeats <= 1:
            return w.astype(np.float32)
        gap = np.zeros(int(self.sample_rate * 0.04), dtype=np.float32)
        return np.concatenate([w if i == 0 else np.concatenate((gap, w)) for i in range(repeats)]).astype(np.float32)

    def _generate_dropoff_chime(self):
        return self._generate_two_note_chime(587.33, 392.0, note_dur=0.12) * 1.3

    def _gaussian_lowpass(self, sig, sigma):
        if sigma <= 0.35 or len(sig) < 16:
            return sig
        radius = int(np.clip(np.ceil(sigma * 2.5), 2, 12))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= np.sum(kernel)
        return np.convolve(sig, kernel, mode='same').astype(np.float32)

    def _apply_elevation_timbre(self, mono, y_norm):
        """Subtle spectral shaping for elevation without distorting natural timbre."""
        if y_norm < 0.36:
            # Overhead: subtle airiness boost (+gentle high-pass blend)
            low = self._gaussian_lowpass(mono, sigma=1.4)
            return np.clip(mono + 0.18 * (mono - low), -32000.0, 32000.0).astype(np.float32)
        if y_norm > 0.66:
            # Ground-level: subtle warmth (gentle high-frequency softening)
            return self._gaussian_lowpass(mono, sigma=0.95)
        return mono

    def set_mode(self, mode):
        if mode == "OUTDOOR":
            self.mode = "OUTDOOR"
            self.max_range = 5.0
        else:
            self.mode = "INDOOR"
            self.max_range = 2.8

    def set_muted(self, muted):
        self.muted = bool(muted)
        if self.muted:
            for ch in self.hazard_channels:
                ch.stop()
            self.beep_channel.stop()

    def _read_wav_mono(self, wav_path):
        try:
            with wave.open(wav_path, "rb") as wf:
                n_ch = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
            if sampwidth != 2 or not frames:
                return None
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
            if sr != self.sample_rate and len(arr) > 2:
                new_len = int(len(arr) * (self.sample_rate / float(sr)))
                x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
                x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
                arr = np.interp(x_new, x_old, arr).astype(np.float32)
            return arr
        except Exception:
            return None

    def _extract_natural_segment(self, arr, duration=0.45):
        """Extract a natural onset-aligned acoustic phrase with smooth fade-in/out."""
        if arr is None or len(arr) < int(self.sample_rate * 0.15):
            return None, 0.0

        win = int(self.sample_rate * duration)
        if len(arr) <= win:
            seg = arr.copy()
        else:
            hop = int(self.sample_rate * 0.03)
            frame_rms = []
            starts = list(range(0, len(arr) - win, hop))
            for s in starts:
                chunk = arr[s:s + win]
                frame_rms.append(float(np.sqrt(np.mean(chunk * chunk))))
            if not frame_rms:
                return None, 0.0
            max_rms = max(frame_rms)
            if max_rms < 120.0:
                return None, 0.0

            # Prefer the cleanest strong onset rather than the loudest distorted peak
            best_idx = int(np.argmax(frame_rms))
            onset_thresh = 0.45 * max_rms
            for i, val in enumerate(frame_rms):
                if val >= onset_thresh:
                    # Step back slightly so the natural attack transient is preserved
                    best_idx = max(0, i - 1)
                    break

            start_sample = max(0, starts[best_idx] - int(self.sample_rate * 0.025))
            seg = arr[start_sample:start_sample + win].copy()

        # Reject heavily clipped recordings
        clip_ratio = float(np.mean(np.abs(seg) > 31500.0))
        if clip_ratio > 0.03:
            return None, 0.0

        seg = seg - float(np.mean(seg))
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < 80.0:
            return None, 0.0

        # Gentle RMS normalization for consistent, non-jarring loudness
        target_rms = 3400.0
        gain = target_rms / rms
        seg = seg * gain
        peak = float(np.max(np.abs(seg)))
        if peak > 16500.0:
            seg = seg * (16500.0 / peak)

        seg = self._apply_smooth_envelope(seg, fade_in_sec=0.022, fade_out_sec=0.110)
        return seg.astype(np.float32), rms

    def _build_csv_lookup(self):
        lookup = {}
        if os.path.exists(self.csv_path):
            with open(self.csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    cat = row.get('category', '').strip().lower()
                    if cat:
                        lookup.setdefault(cat, []).append(row['filename'])
        return lookup

    def _load_dataset_sounds(self):
        sounds = {}
        category_cache = {}
        csv_lookup = self._build_csv_lookup()

        for class_name, target in self.class_mappings.items():
            key = class_name.strip().lower()
            if target.startswith("synth:"):
                synth_name = target.split(":", 1)[1]
                sounds[key] = [self.synth_earcons.get(synth_name, self.fallback_earcon)]
                continue

            if target in category_cache:
                sounds[key] = category_cache[target]
                continue

            candidates = []
            if target in csv_lookup:
                for fn in csv_lookup[target][:12]:
                    cand = os.path.join(self.audio_dir, fn)
                    if os.path.exists(cand):
                        candidates.append(cand)
            if not candidates and os.path.exists(self.audio_dir):
                esc_id = self.category_ids.get(target, 30)
                candidates = glob.glob(os.path.join(self.audio_dir, f"*-{esc_id}.wav"))[:12]

            variations = []
            for sound_file in candidates:
                arr = self._read_wav_mono(sound_file)
                seg, rms = self._extract_natural_segment(arr)
                if seg is not None and rms > 80.0:
                    variations.append(seg)
                if len(variations) >= 3:
                    break

            if not variations:
                variations = [self.fallback_earcon]

            category_cache[target] = variations
            sounds[key] = variations

        return sounds

    def _get_sound_array(self, class_name, track_id=0):
        key = class_name.strip().lower()
        variations = self.sound_bank.get(key)
        if variations is None:
            for mapped_key, var_list in self.sound_bank.items():
                if mapped_key in key or key in mapped_key:
                    variations = var_list
                    break
        if not variations:
            return self.fallback_earcon
        idx = self.track_variation_idx.get(track_id, 0) % len(variations)
        self.track_variation_idx[track_id] = idx + 1
        return variations[idx]

    def _render_8d_sound(self, raw_mono, X, Z, class_gain=1.0):
        """Natural psychoacoustic binaural spatialization (smooth ILD + fractional ITD + head shadow)."""
        clamped_z = float(np.clip(Z, 0.45, 5.0))
        dist_gain = float(np.clip(0.95 / (1.0 + 0.55 * max(0.0, clamped_z - 0.45)), 0.16, 0.95))
        base_volume = dist_gain * float(np.clip(class_gain, 0.2, 1.2))

        theta = float(np.arctan2(X, max(clamped_z, 0.35)))
        sin_theta = float(np.clip(np.sin(theta), -1.0, 1.0))
        abs_pan = abs(sin_theta)

        # Realistic human ILD: far ear stays at >= 0.26 so audio feels natural in-room, never dead-ear
        center_level = 0.76
        near_gain = center_level + (1.0 - center_level) * abs_pan
        far_gain = center_level - (center_level - 0.26) * abs_pan

        if sin_theta >= 0.0:
            pan_right = near_gain
            pan_left = far_gain
        else:
            pan_left = near_gain
            pan_right = far_gain

        mono = raw_mono.astype(np.float32).copy()
        # Smooth air-absorption low-pass for distant objects (no boxcar comb artifacts)
        if clamped_z > 1.6:
            air_sigma = float(np.clip((clamped_z - 1.6) * 0.45, 0.35, 1.8))
            mono = self._gaussian_lowpass(mono, sigma=air_sigma)

        sig_l = mono * (base_volume * pan_left)
        sig_r = mono * (base_volume * pan_right)

        # Fractional ITD (0 to ~0.65ms) + smooth head-shadow low-pass on contralateral ear
        itd_samples = (0.18 / 343.0) * 1.25 * abs_pan * self.sample_rate
        itd_samples = float(np.clip(itd_samples, 0.0, 29.0))
        shadow_sigma = 0.45 + 1.35 * abs_pan

        if sin_theta > 0.04:
            if itd_samples > 0.2 and len(sig_l) > 32:
                idx = np.arange(len(sig_l), dtype=np.float32)
                sig_l = np.interp(idx - itd_samples, idx, sig_l, left=0.0, right=0.0).astype(np.float32)
            sig_l = self._gaussian_lowpass(sig_l, sigma=shadow_sigma)
        elif sin_theta < -0.04:
            if itd_samples > 0.2 and len(sig_r) > 32:
                idx = np.arange(len(sig_r), dtype=np.float32)
                sig_r = np.interp(idx - itd_samples, idx, sig_r, left=0.0, right=0.0).astype(np.float32)
            sig_r = self._gaussian_lowpass(sig_r, sigma=shadow_sigma)

        out_l = np.clip(sig_l, -32767.0, 32767.0).astype(np.int16)
        out_r = np.clip(sig_r, -32767.0, 32767.0).astype(np.int16)
        stereo = np.ascontiguousarray(np.column_stack((out_l, out_r)))
        return pygame.sndarray.make_sound(stereo), 1.0, 1.0

    def _calculate_pulse_interval(self, Z, is_passive=False):
        z_clamped = float(np.clip(Z, 0.5, 3.5))
        ratio = (z_clamped - 0.5) / 3.0
        if is_passive:
            interval = 0.95 + ratio * (2.20 - 0.95)
        else:
            interval = 0.55 + ratio * (1.65 - 0.55)
        return float(np.clip(interval, 0.50, 2.40))

    def process_and_play(self, detected_hazards, depth_map, frame_shape):
        if self.muted:
            return "MUTED"

        now = time.time()
        h, w = frame_shape[:2]
        active_statuses = []
        ranged_hazards = [hz for hz in detected_hazards if float(hz.get('Z', 1.0)) <= self.max_range]
        top_hazards = ranged_hazards[:self.max_channels]
        active_ids = set(hazard.get('id', idx) for idx, hazard in enumerate(top_hazards))

        for tid in list(self.track_to_channel.keys()):
            if tid not in active_ids:
                self.track_to_channel.pop(tid)

        used_channels = set(self.track_to_channel.values())
        free_channels = [i for i in range(self.max_channels) if i not in used_channels]

        for idx, hazard in enumerate(top_hazards):
            c_name = hazard.get('class_name', 'hazard')
            c_lower = c_name.strip().lower()
            X = float(hazard.get('X', 0.0))
            Z = float(hazard.get('Z', 1.0))
            centroid = hazard.get('centroid', (w * 0.5, h * 0.5))
            y_norm = float(np.clip(centroid[1] / max(float(h), 1.0), 0.0, 1.0))
            track_id = hazard.get('id', idx)

            if track_id not in self.track_to_channel:
                if free_channels:
                    self.track_to_channel[track_id] = free_channels.pop(0)
                else:
                    self.track_to_channel[track_id] = idx % self.max_channels
            channel = self.hazard_channels[self.track_to_channel[track_id]]

            is_passive = c_lower in self.passive_small_classes
            pulse_interval = self._calculate_pulse_interval(Z, is_passive=is_passive)
            last_pulse = self.object_last_pulse.get(track_id, 0.0)

            if (not channel.get_busy()) and (now - last_pulse) >= pulse_interval:
                raw_sample = self._get_sound_array(c_name, track_id=track_id)
                shaped_sample = self._apply_elevation_timbre(raw_sample, y_norm)
                class_gain = 0.58 if is_passive else 0.95
                binaural_8d_sound, pan_l, pan_r = self._render_8d_sound(shaped_sample, X, Z, class_gain=class_gain)
                channel.set_volume(pan_l, pan_r)
                channel.play(binaural_8d_sound)
                self.object_last_pulse[track_id] = now

            side = "L" if X < -0.15 else ("R" if X > 0.15 else "C")
            elev = "H" if y_norm < 0.38 else ("Low" if y_norm > 0.65 else "M")
            active_statuses.append(f"{c_name}(8D-{side}-{elev}, Z={Z:.1f}m)")

        stale_keys = [k for k in self.object_last_pulse if k not in active_ids and (now - self.object_last_pulse[k]) > 5.0]
        for k in stale_keys:
            del self.object_last_pulse[k]
            self.track_variation_idx.pop(k, None)

        alert_type, alert_dist = self.depth_analyzer.analyze(depth_map, frame_shape)

        if alert_type == "DROP_OFF":
            if (not self.beep_channel.get_busy()) and (now - self.last_beep_pulse) >= 0.55:
                binaural_drop, pan_l, pan_r = self._render_8d_sound(self.raw_dropoff_chime, 0.0, 0.7)
                self.beep_channel.set_volume(pan_l, pan_r)
                self.beep_channel.play(binaural_drop)
                self.last_beep_pulse = now
            return "DROP-OFF WARNING"

        if len(ranged_hazards) == 0 and alert_type == "CHEST_COLLISION":
            if (not self.beep_channel.get_busy()) and (now - self.last_beep_pulse) >= 0.32:
                binaural_beep, pan_l, pan_r = self._render_8d_sound(self.raw_beep_array, 0.0, alert_dist)
                self.beep_channel.set_volume(pan_l, pan_r)
                self.beep_channel.play(binaural_beep)
                self.last_beep_pulse = now
            return "COLLISION WARNING (<0.5m)"

        if len(ranged_hazards) == 0 and alert_type == "OVERHEAD_COLLISION":
            if (not self.beep_channel.get_busy()) and (now - self.last_beep_pulse) >= 0.36:
                binaural_head, pan_l, pan_r = self._render_8d_sound(self.raw_overhead_beep, 0.0, alert_dist)
                self.beep_channel.set_volume(pan_l, pan_r)
                self.beep_channel.play(binaural_head)
                self.last_beep_pulse = now
            return "OVERHEAD WARNING (<0.6m)"

        return " | ".join(active_statuses) if active_statuses else "PATH CLEAR"

    def stop(self):
        for ch in self.hazard_channels:
            ch.stop()
        self.beep_channel.stop()
        pygame.mixer.quit()
