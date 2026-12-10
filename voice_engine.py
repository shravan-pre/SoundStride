import os
import wave
import time
import queue
import base64
import tempfile
import threading
import subprocess
import pygame
import numpy as np

class SpatialVoiceEngine:
    def __init__(self, channel_index=4):
        self.voice_channel = pygame.mixer.Channel(channel_index)
        self.queue = queue.Queue(maxsize=4)
        self.stop_event = threading.Event()
        self.cooldowns = {}
        self.muted = False
        self.temp_dir = tempfile.gettempdir()
        self.temp_index = 0
        self.process = self._start_sapi_worker()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _start_sapi_worker(self):
        ps_code = (
            "Add-Type -AssemblyName System.Speech\n"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
            "$s.Rate = 1\n"
            "while (($line = [Console]::In.ReadLine()) -ne $null) {\n"
            "  if ($line -eq 'QUIT') { break }\n"
            "  $parts = $line.Split('|', 2)\n"
            "  if ($parts.Length -eq 2) {\n"
            "    $s.SetOutputToWaveFile($parts[0])\n"
            "    $s.Speak($parts[1])\n"
            "    $s.SetOutputToNull()\n"
            "    [Console]::Out.WriteLine('OK')\n"
            "    [Console]::Out.Flush()\n"
            "  }\n"
            "}\n"
        )
        encoded = base64.b64encode(ps_code.encode("utf-16-le")).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            ["powershell", "-NoProfile", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            creationflags=flags
        )

    def set_muted(self, muted):
        self.muted = muted
        if muted and self.voice_channel.get_busy():
            self.voice_channel.stop()

    def speak(self, text, X=0.0, Z=1.0, key=None, cooldown=3.0, interrupt=False):
        if self.muted and key != "system_mute":
            return
        now = time.time()
        if key is not None:
            last_t = self.cooldowns.get(key, 0.0)
            if (now - last_t) < cooldown:
                return
            self.cooldowns[key] = now
        if interrupt:
            while not self.queue.empty():
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    break
            if self.voice_channel.get_busy():
                self.voice_channel.stop()
        if self.queue.full():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.queue.put_nowait((str(text), float(X), float(Z)))
        except queue.Full:
            pass

    def _synthesize_to_8d_sound(self, text, X, Z):
        if self.process is None or self.process.poll() is not None:
            self.process = self._start_sapi_worker()
        wav_path = os.path.join(self.temp_dir, f"soundstride_voice_{self.temp_index}.wav")
        self.temp_index = (self.temp_index + 1) % 2
        clean_text = text.replace("|", " ").replace("\n", " ").strip()
        if not clean_text:
            return None, 1.0, 1.0
        self.process.stdin.write(f"{wav_path}|{clean_text}\n")
        self.process.stdin.flush()
        status = self.process.stdout.readline().strip()
        if status != "OK" or not os.path.exists(wav_path):
            return None, 1.0, 1.0
        with wave.open(wav_path, "rb") as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            framerate = wf.getframerate()
            raw_bytes = wf.readframes(wf.getnframes())
        if sample_width != 2 or len(raw_bytes) == 0:
            return None, 1.0, 1.0
        pcm = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1)
        target_sr = 44100
        if framerate != target_sr and len(pcm) > 1:
            new_len = int(len(pcm) * (target_sr / float(framerate)))
            x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        theta = float(np.arctan2(X, max(Z, 0.4)))
        sin_theta = float(np.clip(np.sin(theta), -1.0, 1.0))
        abs_pan = abs(sin_theta)
        center_level = 0.78
        near_gain = center_level + (1.0 - center_level) * abs_pan
        far_gain = center_level - (center_level - 0.30) * abs_pan
        if sin_theta >= 0.0:
            pan_l, pan_r = far_gain, near_gain
        else:
            pan_l, pan_r = near_gain, far_gain
        vol = float(np.clip(0.95 / np.maximum(Z, 0.8), 0.45, 1.0))
        sig_l = pcm * (vol * pan_l)
        sig_r = pcm * (vol * pan_r)
        itd_samples = float(np.clip(22.0 * abs_pan, 0.0, 22.0))
        if sin_theta > 0.05 and len(sig_l) > 24:
            idx = np.arange(len(sig_l), dtype=np.float32)
            sig_l = np.interp(idx - itd_samples, idx, sig_l, left=0.0, right=0.0).astype(np.float32)
        elif sin_theta < -0.05 and len(sig_r) > 24:
            idx = np.arange(len(sig_r), dtype=np.float32)
            sig_r = np.interp(idx - itd_samples, idx, sig_r, left=0.0, right=0.0).astype(np.float32)
        left = np.clip(sig_l, -32767.0, 32767.0).astype(np.int16)
        right = np.clip(sig_r, -32767.0, 32767.0).astype(np.int16)
        stereo = np.ascontiguousarray(np.column_stack((left, right)))
        return pygame.sndarray.make_sound(stereo), 1.0, 1.0

    def _worker(self):
        while not self.stop_event.is_set():
            try:
                text, X, Z = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                sound, ch_l, ch_r = self._synthesize_to_8d_sound(text, X, Z)
                if sound is not None and not self.stop_event.is_set():
                    self.voice_channel.set_volume(ch_l, ch_r)
                    self.voice_channel.play(sound)
            except Exception:
                pass

    def stop(self):
        self.stop_event.set()
        if self.voice_channel.get_busy():
            self.voice_channel.stop()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.stdin.write("QUIT\n")
                self.process.stdin.flush()
                self.process.wait(timeout=1.5)
            except Exception:
                self.process.kill()
