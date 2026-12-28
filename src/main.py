"""
ENVIRONMENTAL SOUND MONITORING SYSTEM  -  v2
Single-file Raspberry Pi 4 implementation.

What is new compared with v1
----------------------------
* Continuous microphone capture into a ring buffer (no recording gaps).
* Sliding 4 s analysis window, re-classified every HOP_SECONDS (default 1 s).
* The noise threshold now really drives the RGB LEDs:
      RED    >= noise threshold
      YELLOW >= noise threshold - YELLOW_BAND_DB
      GREEN  otherwise
  (default 60 dB -> yellow from 40 dB, red from 60 dB)
* Low-confidence results are reported as "unpredictable": if the top class
  is below the confidence threshold (default 80 %, changeable from the app)
  the output class becomes "unpredictable" and can never trigger the buzzer.
* Smoothed dB value + LED hysteresis, so the LEDs do not flicker.
* Alert debouncing: N consecutive detections to trigger (alert_min_hits)
  and a hold time after the sound stops (alert_hold_seconds).
* All tunable values are in the CONFIG block near the top of this file.
* Settings are saved to settings.json and survive reboots.
* DC offset removal before the dB calculation.
* Faster resampling (scipy polyphase 48 kHz -> 44.1 kHz).
* Model warm-up and sanity check at startup.
* Microphone watchdog: automatic arecord restart, buzzer off if no audio.
* /history, /events and /health endpoints for charts in the app.
* Graceful shutdown (Ctrl+C or systemd stop) with all outputs turned off.
* Serves the web app from ../app at  http://<pi-ip>:8000/app/  if it exists.
* SIMULATE_GPIO=1 lets you run the whole thing on a laptop.

The existing endpoints (/status, /settings, /classes) keep the same shape,
so the current app keeps working.  New fields are only added.
"""

import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from scipy.signal import resample_poly

if os.environ.get("SIMULATE_GPIO") == "1":
    os.environ.setdefault("GPIOZERO_PIN_FACTORY", "mock")

from gpiozero import LED, Buzzer  # noqa: E402  (after the env var above)


# ============================================================
# CONFIG  -  every tunable value lives in this block
# ============================================================

VERSION = "2.1.0"
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

# Files --------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "model" / "model.onnx"
LABELS_PATH = PROJECT_DIR / "model" / "labels.json"
SETTINGS_PATH = PROJECT_DIR / "settings.json"
APP_DIR = PROJECT_DIR / "app"

# Network ------------------------------------------------------
API_PORT = int(os.environ.get("API_PORT", "8000"))

# Microphone (INMP441 over I2S) --------------------------------
ALSA_DEVICE = os.environ.get("ALSA_DEVICE", "hw:INMP441,0")
CAPTURE_RATE = 48000
CHANNELS = 2
MIC_CHANNEL = 0                            # 0 = LEFT
BYTES_PER_SAMPLE = 4                       # S32_LE
MIC_STALE_SECONDS = 3.0                    # no audio this long = mic fault

# Analysis window ----------------------------------------------
WINDOW_SECONDS = 4.0                       # audio length the model sees
HOP_SECONDS = 1.0                          # how often we classify

# Model input (must match training) ----------------------------
MODEL_RATE = 44100
RESAMPLE_UP, RESAMPLE_DOWN = 147, 160      # 44100 / 48000 = 147 / 160
N_FFT = 1024
HOP_LENGTH = 1024                          # 4 s @ 44.1 kHz -> 173 frames
N_MELS = 128
ORT_THREADS = int(os.environ.get("ORT_THREADS", "2"))

# Sound level --------------------------------------------------
# dB SPL = 20*log10(RMS) + DB_CALIBRATION_OFFSET
# Re-calibrate this ONE value against a real SPL meter.
DB_CALIBRATION_OFFSET = 90.0
DB_SMOOTHING = 0.6                         # weight of newest reading (0..1)

# RGB LEDs -----------------------------------------------------
YELLOW_BAND_DB = 20.0                      # yellow starts this far below red
RGB_HYSTERESIS_DB = 1.5                    # must drop this far to step down

# GPIO pins (BCM numbering) ------------------------------------
RGB_RED_PIN = 17          # physical pin 11
RGB_GREEN_PIN = 27        # physical pin 13
RGB_YELLOW_PIN = 22       # physical pin 15
BUZZER_PIN = 23           # physical pin 16

# Classification -----------------------------------------------
# If the top class has confidence below the (app-adjustable) confidence
# threshold, the reported class becomes this label instead.
UNPREDICTABLE_LABEL = "unpredictable"

# Default settings (changeable from the app, saved in settings.json)
DEFAULT_SETTINGS = {
    "monitoring_enabled": True,
    "automatic_alert": True,
    "alert_class": "siren",
    "confidence_threshold": 0.80,   # below this -> "unpredictable"
    "noise_threshold_db": 60.0,     # RED at this level, YELLOW 20 dB below
    "local_alarm": True,
    "alert_min_hits": 2,            # consecutive detections before buzzer
    "alert_hold_seconds": 2.0,      # keep buzzer on after last detection
}

# Telemetry ----------------------------------------------------
HISTORY_SIZE = 600        # ~10 minutes at 1 reading per second
EVENT_SIZE = 100

log = logging.getLogger("soundmon")


# ============================================================
# SETTINGS (persisted)
# ============================================================

class SettingsUpdate(BaseModel):
    monitoring_enabled: bool | None = None
    automatic_alert: bool | None = None
    alert_class: str | None = None
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    noise_threshold_db: float | None = Field(default=None, ge=0.0, le=150.0)
    local_alarm: bool | None = None
    alert_min_hits: int | None = Field(default=None, ge=1, le=10)
    alert_hold_seconds: float | None = Field(default=None, ge=0.0, le=60.0)


def _changes(update):
    dump = getattr(update, "model_dump", None) or update.dict
    return dump(exclude_none=True)


class SettingsStore:
    """Thread-safe settings with atomic JSON persistence."""

    def __init__(self, path, classes):
        self._path = Path(path)
        self._classes = list(classes)
        self._lock = threading.Lock()
        self._data = dict(DEFAULT_SETTINGS)
        self._load()

    def _load(self):
        if not self._path.exists():
            return
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
            known = {k: v for k, v in saved.items() if k in DEFAULT_SETTINGS}
            changes = _changes(SettingsUpdate(**known))
        except (OSError, ValueError, TypeError, ValidationError) as exc:
            log.warning("Ignoring unreadable %s (%s)", self._path.name, exc)
            return

        if changes.get("alert_class") not in (None, *self._classes):
            changes.pop("alert_class")

        self._data.update(changes)
        log.info("Loaded saved settings from %s", self._path.name)

    def _save(self, data):
        tmp = self._path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            log.warning("Could not save settings: %s", exc)

    def snapshot(self):
        with self._lock:
            return dict(self._data)

    def update(self, update):
        changes = _changes(update)
        cls = changes.get("alert_class")
        if cls is not None and cls not in self._classes:
            raise ValueError(f"Unknown alert class: {cls}")

        with self._lock:
            self._data.update(changes)
            data = dict(self._data)
        self._save(data)
        return data

    def reset(self):
        with self._lock:
            self._data = dict(DEFAULT_SETTINGS)
            if self._data["alert_class"] not in self._classes:
                self._data["alert_class"] = self._classes[0]
            data = dict(self._data)
        self._save(data)
        return data


# ============================================================
# HARDWARE OUTPUTS
# ============================================================

class Outputs:
    """RGB LEDs and buzzer."""

    def __init__(self):
        self._red = LED(RGB_RED_PIN)
        self._green = LED(RGB_GREEN_PIN)
        self._yellow = LED(RGB_YELLOW_PIN)
        self._buzzer = Buzzer(BUZZER_PIN)
        self.all_off()

    def show(self, color):
        """color: GREEN / YELLOW / RED / OFF"""
        self._green.value = color == "GREEN"
        self._yellow.value = color == "YELLOW"
        self._red.value = color == "RED"

    def set_buzzer(self, on):
        if on:
            self._buzzer.on()
        else:
            self._buzzer.off()

    def all_off(self):
        self.show("OFF")
        self.set_buzzer(False)

    def close(self):
        self.all_off()
        for dev in (self._red, self._green, self._yellow, self._buzzer):
            dev.close()


# ============================================================
# AUDIO CAPTURE (continuous)
# ============================================================

class RingBuffer:
    """Fixed-length float32 buffer holding the most recent samples."""

    def __init__(self, capacity):
        self._cap = capacity
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._pos = 0
        self._filled = 0
        self._last_write = None
        self._lock = threading.Lock()

    def write(self, samples):
        n = len(samples)
        with self._lock:
            if n >= self._cap:
                self._buf[:] = samples[-self._cap:]
                self._pos = 0
                self._filled = self._cap
            else:
                end = self._pos + n
                if end <= self._cap:
                    self._buf[self._pos:end] = samples
                else:
                    first = self._cap - self._pos
                    self._buf[self._pos:] = samples[:first]
                    self._buf[:n - first] = samples[first:]
                self._pos = end % self._cap
                self._filled = min(self._cap, self._filled + n)
            self._last_write = time.monotonic()

    def fill_fraction(self):
        with self._lock:
            return self._filled / self._cap

    def age(self):
        """Seconds since audio last arrived (inf if never)."""
        with self._lock:
            if self._last_write is None:
                return float("inf")
            return time.monotonic() - self._last_write

    def snapshot(self):
        """Oldest -> newest copy, or None until the buffer is full."""
        with self._lock:
            if self._filled < self._cap:
                return None
            return np.concatenate((self._buf[self._pos:], self._buf[:self._pos]))


class AudioCapture(threading.Thread):
    """Streams raw audio from arecord and restarts it if it dies."""

    def __init__(self, ring, stop_event):
        super().__init__(name="audio-capture", daemon=True)
        self._ring = ring
        self._halt = stop_event
        self._proc = None

    def _command(self):
        return [
            "arecord", "-D", ALSA_DEVICE,
            "-c", str(CHANNELS), "-r", str(CAPTURE_RATE),
            "-f", "S32_LE", "-t", "raw", "-q",
        ]

    def run(self):
        backoff = 1.0
        while not self._halt.is_set():
            got_audio = False
            try:
                self._proc = subprocess.Popen(
                    self._command(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )
                log.info("Microphone stream started (%s)", ALSA_DEVICE)
                got_audio = self._pump(self._proc)
            except OSError as exc:
                log.error("Cannot start arecord: %s", exc)
            finally:
                self.stop_process()

            if self._halt.is_set():
                break

            backoff = 1.0 if got_audio else min(backoff * 2, 10.0)
            log.warning("Microphone stream ended, retrying in %.0f s", backoff)
            self._halt.wait(backoff)

    def _pump(self, proc):
        frame = CHANNELS * BYTES_PER_SAMPLE
        pending = b""
        got_audio = False

        while not self._halt.is_set():
            data = proc.stdout.read(frame * 2048)
            if not data:
                return got_audio

            pending += data
            usable = len(pending) // frame * frame
            if not usable:
                continue

            block, pending = pending[:usable], pending[usable:]
            pcm = np.frombuffer(block, dtype="<i4")
            left = pcm[MIC_CHANNEL::CHANNELS].astype(np.float32) / 2147483648.0
            self._ring.write(left)
            got_audio = True

        return got_audio

    def stop_process(self):
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


# ============================================================
# SOUND LEVEL
# ============================================================

def measure_level(audio):
    """Return (rms, peak, db_spl). DC offset is removed first."""
    x = audio.astype(np.float64)
    x -= x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    db_spl = 20.0 * np.log10(max(rms, 1e-12)) + DB_CALIBRATION_OFFSET
    return rms, peak, max(0.0, float(db_spl))


# ============================================================
# CLASSIFIER
# ============================================================

@dataclass
class Prediction:
    label: str
    confidence: float
    top: list
    inference_ms: float


def load_labels(path):
    if not Path(path).exists():
        raise FileNotFoundError(f"Labels file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data
    return [data[str(i)] for i in range(len(data))]


class Classifier:
    """ONNX environmental sound classifier (same preprocessing as v1)."""

    def __init__(self, model_path, labels_path):
        import onnxruntime as ort

        self.labels = load_labels(labels_path)

        if not Path(model_path).exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = ORT_THREADS
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input = self._session.get_inputs()[0]
        log.info(
            "Model loaded: input '%s' %s, %d classes",
            self._input.name, self._input.shape, len(self.labels),
        )
        self._warm_up()

    def _warm_up(self):
        silence = np.zeros(int(CAPTURE_RATE * WINDOW_SECONDS), dtype=np.float32)

        # Warn early if our features do not match the model's fixed input.
        resampled = resample_poly(silence, RESAMPLE_UP, RESAMPLE_DOWN)
        shape = self._features(resampled.astype(np.float32)).shape
        expected = self._input.shape[1:]
        if len(expected) == len(shape) and any(
            isinstance(e, int) and e != g for e, g in zip(expected, shape)
        ):
            log.warning(
                "Feature shape %s does not match model input %s - check "
                "N_FFT / HOP_LENGTH / N_MELS / WINDOW_SECONDS in CONFIG",
                tuple(shape), tuple(expected),
            )

        result = self.classify(silence)
        log.info("Warm-up OK (%.0f ms)", result.inference_ms)

    @staticmethod
    def _features(audio):
        import librosa

        expected = int(MODEL_RATE * WINDOW_SECONDS)
        if len(audio) < expected:
            audio = np.pad(audio, (0, expected - len(audio)))
        else:
            audio = audio[:expected]

        mel = librosa.feature.melspectrogram(
            y=audio, sr=MODEL_RATE,
            n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        delta = librosa.feature.delta(mel_db, order=1)
        delta2 = librosa.feature.delta(mel_db, order=2)

        channels = [
            (c - c.mean()) / (c.std() + 1e-8)
            for c in (mel_db, delta, delta2)
        ]
        return np.stack(channels, axis=0).astype(np.float32)

    def classify(self, audio_capture_rate):
        started = time.perf_counter()

        audio = resample_poly(audio_capture_rate, RESAMPLE_UP, RESAMPLE_DOWN)
        features = self._features(audio.astype(np.float32))
        batch = np.expand_dims(features, 0).astype(np.float32)

        logits = np.asarray(
            self._session.run(None, {self._input.name: batch})[0][0],
            dtype=np.float64,
        )
        if len(logits) != len(self.labels):
            raise RuntimeError(
                f"Model has {len(logits)} outputs but labels.json has "
                f"{len(self.labels)} classes"
            )

        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()

        order = np.argsort(probs)[::-1][:3]
        top = [
            {"class": self.labels[i], "confidence": float(probs[i])}
            for i in order
        ]

        return Prediction(
            label=top[0]["class"],
            confidence=top[0]["confidence"],
            top=top,
            inference_ms=(time.perf_counter() - started) * 1000.0,
        )


# ============================================================
# RGB LOGIC (smoothed, with hysteresis)
# ============================================================

class RgbIndicator:
    _RANK = {"GREEN": 0, "YELLOW": 1, "RED": 2}

    def __init__(self):
        self.state = "GREEN"

    def update(self, db, red_at, yellow_at):
        if db >= red_at:
            target = "RED"
        elif db >= yellow_at:
            target = "YELLOW"
        else:
            target = "GREEN"

        # Stepping DOWN requires dropping a little below the limit.
        if self._RANK[target] < self._RANK[self.state]:
            limit = red_at if self.state == "RED" else yellow_at
            if db > limit - RGB_HYSTERESIS_DB:
                target = self.state

        self.state = target
        return target


# ============================================================
# ALERT LOGIC (debounced)
# ============================================================

class AlertEngine:
    """
    Buzzer is ON when ALL of these hold:
      monitoring enabled, automatic alert ON, local alarm ON,
      predicted class == alert class, confidence >= threshold,
      seen alert_min_hits times in a row.
    It stays on for alert_hold_seconds after the last matching detection.

    dB level is NOT part of the buzzer decision.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.hits = 0
        self.active = False
        self.hold_until = 0.0

    def reset(self):
        with self._lock:
            self.hits = 0
            self.active = False
            self.hold_until = 0.0

    def evaluate(self, cfg, label, confidence, now):
        if not cfg["monitoring_enabled"]:
            self.reset()
            return False, "Monitoring disabled"
        if not cfg["automatic_alert"]:
            self.reset()
            return False, "Automatic alert disabled"
        if not cfg["local_alarm"]:
            self.reset()
            return False, "Local alarm disabled"

        wanted = cfg["alert_class"]
        threshold = cfg["confidence_threshold"]

        with self._lock:
            if label == UNPREDICTABLE_LABEL or confidence < threshold:
                matched = False
                reason = (
                    f"Unpredictable: confidence {confidence * 100:.2f}% is "
                    f"below {threshold * 100:.0f}%"
                )
            elif label != wanted:
                matched, reason = False, f"Alert class is {wanted}"
            else:
                matched, reason = True, ""

            if matched:
                self.hits += 1
                if self.hits >= cfg["alert_min_hits"]:
                    self.active = True
                    self.hold_until = now + cfg["alert_hold_seconds"]
                    return True, f"{label} detected at {confidence * 100:.2f}%"
                return self.active, (
                    f"Confirming {label} ({self.hits}/{cfg['alert_min_hits']})"
                )

            self.hits = 0
            if self.active and now < self.hold_until:
                return True, (
                    f"Holding after {wanted} "
                    f"({self.hold_until - now:.1f}s)"
                )

            self.active = False
            return False, reason


# ============================================================
# SHARED STATE
# ============================================================

class Telemetry:
    def __init__(self):
        self._lock = threading.Lock()
        self._started = time.time()
        self._status = {
            "system": "Environmental Sound Monitoring System",
            "version": VERSION,
            "running": True,
            "mic_ok": False,
            "sound_class": "unknown",
            "raw_class": "unknown",
            "confidence": 0.0,
            "top_predictions": [],
            "db_spl": 0.0,
            "rgb": "GREEN",
            "buzzer": False,
            "buzzer_reason": "System starting",
            "inference_ms": 0.0,
            "timestamp": time.time(),
        }
        self._history = deque(maxlen=HISTORY_SIZE)
        self._events = deque(maxlen=EVENT_SIZE)

    def update(self, **fields):
        with self._lock:
            self._status.update(fields)
            self._status["timestamp"] = time.time()

    def record(self):
        with self._lock:
            s = self._status
            self._history.append({
                "t": s["timestamp"],
                "db_spl": round(s["db_spl"], 2),
                "sound_class": s["sound_class"],
                "confidence": round(s["confidence"], 4),
                "rgb": s["rgb"],
                "buzzer": s["buzzer"],
            })

    def event(self, kind, detail):
        with self._lock:
            self._events.append({"t": time.time(), "type": kind, "detail": detail})

    def status(self, settings):
        with self._lock:
            out = dict(self._status)
        out.update(settings)
        out["uptime_s"] = round(time.time() - self._started)
        return out

    def history(self, limit):
        with self._lock:
            return list(self._history)[-limit:]

    def events(self, limit):
        with self._lock:
            return list(self._events)[-limit:]


# ============================================================
# MONITOR LOOP
# ============================================================

class Monitor(threading.Thread):
    def __init__(self, ring, classifier, outputs, settings, telemetry,
                 alerts, stop_event):
        super().__init__(name="monitor", daemon=True)
        self._ring = ring
        self._classifier = classifier
        self._outputs = outputs
        self._settings = settings
        self._telemetry = telemetry
        self._alerts = alerts
        self._halt = stop_event
        self._rgb = RgbIndicator()
        self._db_ema = None
        self._last_buzzer = False

    def run(self):
        log.info(
            "Monitoring started: %.0f s window, new result every %.1f s",
            WINDOW_SECONDS, HOP_SECONDS,
        )
        next_run = time.monotonic()

        while not self._halt.is_set():
            try:
                self._cycle()
            except Exception as exc:  # keep the system alive
                log.exception("Cycle failed")
                self._outputs.set_buzzer(False)
                self._alerts.reset()
                self._telemetry.update(
                    buzzer=False,
                    buzzer_reason=f"Runtime error: {type(exc).__name__}",
                )

            next_run += HOP_SECONDS
            delay = next_run - time.monotonic()
            if delay < 0:                # inference slower than the hop
                next_run = time.monotonic()
                delay = 0
            self._halt.wait(delay)

    def _set_buzzer(self, on, reason):
        self._outputs.set_buzzer(on)
        if on != self._last_buzzer:
            self._telemetry.event("alert_on" if on else "alert_off", reason)
            log.info("BUZZER %s - %s", "ON" if on else "OFF", reason)
            self._last_buzzer = on

    def _cycle(self):
        cfg = self._settings.snapshot()

        if not cfg["monitoring_enabled"]:
            self._alerts.reset()
            self._outputs.show("OFF")
            self._set_buzzer(False, "Monitoring disabled")
            self._telemetry.update(
                rgb="OFF", buzzer=False, buzzer_reason="Monitoring disabled"
            )
            return

        if self._ring.age() > MIC_STALE_SECONDS:
            self._alerts.reset()
            self._set_buzzer(False, "Microphone not delivering audio")
            self._telemetry.update(
                mic_ok=False, buzzer=False,
                buzzer_reason="Microphone not delivering audio",
            )
            return

        audio = self._ring.snapshot()
        if audio is None:
            pct = self._ring.fill_fraction() * 100
            self._telemetry.update(
                mic_ok=True, buzzer=False,
                buzzer_reason=f"Warming up ({pct:.0f}%)",
            )
            return

        # ---- level + RGB --------------------------------------------
        recent = audio[-int(CAPTURE_RATE * HOP_SECONDS):]
        rms, peak, raw_db = measure_level(recent)
        if self._db_ema is None:
            self._db_ema = raw_db
        else:
            self._db_ema = (
                DB_SMOOTHING * raw_db + (1 - DB_SMOOTHING) * self._db_ema
            )
        db = self._db_ema

        red_at = cfg["noise_threshold_db"]
        yellow_at = max(0.0, red_at - YELLOW_BAND_DB)
        rgb = self._rgb.update(db, red_at, yellow_at)
        self._outputs.show(rgb)

        # ---- classification + alert --------------------------------
        pred = self._classifier.classify(audio)
        if pred.confidence < cfg["confidence_threshold"]:
            label = UNPREDICTABLE_LABEL
        else:
            label = pred.label
        active, reason = self._alerts.evaluate(
            cfg, label, pred.confidence, time.monotonic()
        )
        self._set_buzzer(active, reason)

        self._telemetry.update(
            mic_ok=True,
            sound_class=label,
            raw_class=pred.label,
            confidence=pred.confidence,
            top_predictions=pred.top,
            db_spl=db,
            rgb=rgb,
            buzzer=active,
            buzzer_reason=reason,
            inference_ms=round(pred.inference_ms, 1),
        )
        self._telemetry.record()

        log.info(
            "%5.1f dB %-6s | %-16s %5.1f%% | buzzer %-3s | %3.0f ms | %s",
            db, rgb, label, pred.confidence * 100,
            "ON" if active else "OFF", pred.inference_ms, reason,
        )


# ============================================================
# API
# ============================================================

@dataclass
class Runtime:
    settings: SettingsStore
    telemetry: Telemetry
    outputs: Outputs
    alerts: AlertEngine
    classes: list


def create_app(rt):
    app = FastAPI(title="Environmental Sound Monitoring System", version=VERSION)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def apply_side_effects(cfg):
        """Silence outputs immediately when settings disable them."""
        if not cfg["monitoring_enabled"]:
            rt.alerts.reset()
            rt.outputs.all_off()
            rt.telemetry.update(
                rgb="OFF", buzzer=False, buzzer_reason="Monitoring disabled"
            )
        elif not cfg["automatic_alert"] or not cfg["local_alarm"]:
            rt.alerts.reset()
            rt.outputs.set_buzzer(False)
            rt.telemetry.update(
                buzzer=False, buzzer_reason="Alert disabled by settings"
            )

    @app.get("/")
    def root():
        return {
            "system": "Environmental Sound Monitoring System",
            "version": VERSION,
            "status": "running",
        }

    @app.get("/health")
    def health():
        s = rt.telemetry.status(rt.settings.snapshot())
        return {
            "ok": s["running"] and s["mic_ok"],
            "mic_ok": s["mic_ok"],
            "uptime_s": s["uptime_s"],
            "last_reading_age_s": round(time.time() - s["timestamp"], 1),
        }

    @app.get("/status")
    def get_status():
        return rt.telemetry.status(rt.settings.snapshot())

    @app.get("/settings")
    def get_settings():
        return rt.settings.snapshot()

    @app.post("/settings")
    def update_settings(data: SettingsUpdate):
        try:
            updated = rt.settings.update(data)
        except ValueError as exc:
            return {
                "success": False,
                "error": str(exc),
                "available_classes": rt.classes,
            }
        apply_side_effects(updated)
        return {"success": True, "settings": updated}

    @app.post("/settings/reset")
    def reset_settings():
        updated = rt.settings.reset()
        apply_side_effects(updated)
        return {"success": True, "settings": updated}

    @app.get("/classes")
    def get_classes():
        return {"classes": rt.classes}

    @app.get("/history")
    def get_history(limit: int = Query(60, ge=1, le=HISTORY_SIZE)):
        return {
            "interval_s": HOP_SECONDS,
            "items": rt.telemetry.history(limit),
        }

    @app.get("/events")
    def get_events(limit: int = Query(20, ge=1, le=EVENT_SIZE)):
        return {"events": rt.telemetry.events(limit)}

    if APP_DIR.is_dir():
        app.mount("/app", StaticFiles(directory=APP_DIR, html=True), name="app")

    return app


# ============================================================
# MAIN
# ============================================================

def main():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    log.info("=" * 60)
    log.info("ENVIRONMENTAL SOUND MONITORING SYSTEM v%s", VERSION)
    log.info("=" * 60)

    classifier = Classifier(MODEL_PATH, LABELS_PATH)
    for i, name in enumerate(classifier.labels):
        log.info("  class %d: %s", i, name)

    settings = SettingsStore(SETTINGS_PATH, classifier.labels)
    cfg = settings.snapshot()
    if cfg["alert_class"] not in classifier.labels:
        log.warning(
            "Alert class '%s' is not in labels.json - choose one in the app.",
            cfg["alert_class"],
        )

    outputs = Outputs()
    telemetry = Telemetry()
    alerts = AlertEngine()
    ring = RingBuffer(int(CAPTURE_RATE * WINDOW_SECONDS))

    rt = Runtime(settings, telemetry, outputs, alerts, classifier.labels)
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(rt), host="0.0.0.0", port=API_PORT, log_level="warning"
        )
    )
    api_thread = threading.Thread(target=server.run, name="api", daemon=True)
    capture = AudioCapture(ring, stop)
    monitor = Monitor(
        ring, classifier, outputs, settings, telemetry, alerts, stop
    )

    api_thread.start()
    capture.start()
    monitor.start()

    log.info("API  : http://0.0.0.0:%d", API_PORT)
    if APP_DIR.is_dir():
        log.info("App  : http://<pi-ip>:%d/app/", API_PORT)
    log.info("Alert: %s >= %.0f%%, noise threshold %.0f dB",
             cfg["alert_class"], cfg["confidence_threshold"] * 100,
             cfg["noise_threshold_db"])
    log.info("Press Ctrl+C to stop.")

    try:
        while not stop.wait(0.5):
            pass
    finally:
        log.info("Shutting down...")
        stop.set()
        capture.stop_process()
        monitor.join(timeout=10)
        outputs.close()
        telemetry.update(
            running=False, buzzer=False, buzzer_reason="System stopped"
        )
        server.should_exit = True
        api_thread.join(timeout=3)
        log.info("System stopped.")


if __name__ == "__main__":
    main()
