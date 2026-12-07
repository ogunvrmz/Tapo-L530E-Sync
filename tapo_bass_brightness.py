# -*- coding: utf-8 -*-
"""Tapo L530E - Sadece Bas Sesine Duyarlı Parlaklık Senkronizasyonu.

Ampulün mevcut rengini veya renk sıcaklığını HİÇ DEĞİŞTİRMEDEN yalnızca
parlaklık seviyesini bilgisayardan gelen bas ses düzeyine göre ayarlar:
  * Kayan FFT penceresi (2048 örnek, ~21.5 Hz çözünürlük) ile Parseval
    kalibreli gerçek bas RMS seviyesini (varsayılan 20-180 Hz) ölçer
  * Orta ve tiz frekansları (vokal, zil, hi-hat) filtreleyerek yalnızca bas
    enerjisine ve bas vuruşlarına tepki verir
  * Hızlı yükseliş (attack) / yumuşak sönümleme (release) zarfı ve otomatik
    kazanç kontrolüyle ses düzeyinden bağımsız akıcı parlaklık tepkisi üretir
  * Ampule yalnızca `set_brightness` komutu gönderir; renk (hue/saturation)
    veya renk sıcaklığı (color_temp) asla değiştirilmez
  * Bağlantı kopmalarında otomatik yeniden bağlanır, çıkışta ampulün ilk
    parlaklık / açık-kapalı durumunu (rengine dokunmadan) geri yükler

Kurulum:
    pip install tapo soundcard numpy

Yapılandırma (.env dosyası veya ortam değişkenleri):
    TAPO_EMAIL=ornek@eposta.com
    TAPO_PASSWORD=gizli_parolaniz
    TAPO_IP=192.168.1.xxx

Örnek Kullanım:
    python tapo_bass_brightness.py
    python tapo_bass_brightness.py --mode parti --min-bri 5 --max-bri 100
    python tapo_bass_brightness.py --bass-min-hz 20 --bass-max-hz 150
    python tapo_bass_brightness.py --sensitivity 1.3
    python tapo_bass_brightness.py --list-devices
    python tapo_bass_brightness.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import soundcard as sc
except ImportError:
    sc = None

try:
    from tapo import ApiClient
except ImportError:
    ApiClient = None


if sc is not None and hasattr(sc, "SoundcardRuntimeWarning"):
    warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)
warnings.filterwarnings("ignore", message="data discontinuity in recording")


SAMPLE_RATE = 44100
BLOCK_SIZE = 1024           # Analiz adımı (~23 ms)
BASS_FFT_SIZE = 2048        # Bas bandı FFT penceresi (~46 ms, ~21.5 Hz adım)
RECORDER_BLOCK_SIZE = 4096  # Windows WASAPI kesintilerini önleyen geniş dahili tampon (~93 ms)
DEFAULT_BASS_MIN_HZ = 20.0
DEFAULT_BASS_MAX_HZ = 180.0
BASS_NOISE_FLOOR_RMS = 0.005
BASS_PEAK_MIN_RMS = 0.025
SILENCE_RESET_SEC = 3.5


@dataclass(frozen=True)
class BassModeConfig:
    """Bas parlaklık tepkisi için mod ön ayarları."""

    name: str
    kick_sensitivity: float     # Ortalama + sensitivity * std bas vuruş eşiği
    min_kick_gap: float         # İki bas vuruşu arası minimum süre (sn)
    kick_boost: float           # Bas vuruşunda ekstra parlaklık artışı (0-100)
    attack_tau: float           # Bas yükselirken parlaklık çıkış süresi (sn)
    release_tau: float          # Bas düşerken parlaklık sönümleme süresi (sn)
    kick_release_tau: float     # Vuruş parlaması sönümleme süresi (sn)
    response_gamma: float       # Bas -> parlaklık kontrast eğrisi (>1 daha belirgin)
    min_bri_default: int
    max_bri_default: int
    bri_deadband: int           # Gereksiz komutları önleyen minimum parlaklık farkı


MODES: dict[str, BassModeConfig] = {
    "sakin": BassModeConfig(
        name="sakin",
        kick_sensitivity=1.70,
        min_kick_gap=0.35,
        kick_boost=12.0,
        attack_tau=0.075,
        release_tau=0.45,
        kick_release_tau=0.40,
        response_gamma=1.25,
        min_bri_default=15,
        max_bri_default=85,
        bri_deadband=3,
    ),
    "dengeli": BassModeConfig(
        name="dengeli",
        kick_sensitivity=1.35,
        min_kick_gap=0.24,
        kick_boost=22.0,
        attack_tau=0.025,
        release_tau=0.22,
        kick_release_tau=0.20,
        response_gamma=1.40,
        min_bri_default=10,
        max_bri_default=100,
        bri_deadband=2,
    ),
    "parti": BassModeConfig(
        name="parti",
        kick_sensitivity=1.10,
        min_kick_gap=0.18,
        kick_boost=35.0,
        attack_tau=0.012,
        release_tau=0.13,
        kick_release_tau=0.12,
        response_gamma=1.55,
        min_bri_default=5,
        max_bri_default=100,
        bri_deadband=1,
    ),
}


@dataclass
class BassSnapshot:
    """Ses iş parçacığından alınan thread-güvenli bas durum kopyası."""

    kicks: int = 0
    last_kick: float = 0.0
    bpm: float = 0.0
    bass_rms: float = 0.0
    total_rms: float = 0.0
    bass_ratio: float = 0.0
    last_audio_error: str = ""


class SharedBassState:
    """Audio thread ve asyncio döngüsü arasında kilitli durum paylaşımı."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = BassSnapshot()

    def update(
        self,
        *,
        bass_rms: float,
        total_rms: float,
        bass_ratio: float,
        kick_detected: bool = False,
        kick_time: float = 0.0,
        bpm: Optional[float] = None,
        error: str = "",
    ) -> int:
        with self._lock:
            self._state.bass_rms = bass_rms
            self._state.total_rms = total_rms
            self._state.bass_ratio = bass_ratio
            self._state.last_audio_error = error
            if kick_detected:
                self._state.kicks += 1
                self._state.last_kick = kick_time
            if bpm is not None:
                self._state.bpm = bpm
            return self._state.kicks

    def set_error(self, message: str) -> None:
        with self._lock:
            self._state.last_audio_error = message

    def snapshot(self) -> BassSnapshot:
        with self._lock:
            return replace(self._state)


@dataclass
class BulbInitialBrightness:
    """Çıkışta yalnızca açık/kapalı ve parlaklık durumunu geri yüklemek için kayıt."""

    device_on: bool
    brightness: int


def load_env_file(env_path: Optional[Path] = None) -> None:
    """İsteğe bağlı .env dosyasından ortam değişkenlerini yükler (mevcutları ezmez)."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
    for path in candidates:
        if not path or not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
            return
        except OSError:
            continue


def clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(round(value))))


@dataclass(frozen=True)
class BassBlockAnalysis:
    """Bir ses bloğunun bas analizi sonucu."""

    bass_rms: float
    total_rms: float
    bass_ratio: float
    kick_detected: bool
    bpm: float


class BassAudioProcessor:
    """Ham ses bloklarından yalnızca bas bandı (Hz) enerji ve vuruşlarını çıkarır."""

    def __init__(
        self,
        mode: BassModeConfig,
        *,
        sample_rate: int = SAMPLE_RATE,
        block_size: int = BLOCK_SIZE,
        fft_size: int = BASS_FFT_SIZE,
        bass_min_hz: float = DEFAULT_BASS_MIN_HZ,
        bass_max_hz: float = DEFAULT_BASS_MAX_HZ,
    ) -> None:
        self.mode = mode
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.fft_size = max(block_size, fft_size)
        self.bass_min_hz = bass_min_hz
        self.bass_max_hz = bass_max_hz

        self.freqs = np.fft.rfftfreq(self.fft_size, 1.0 / sample_rate)
        self.window = np.hanning(self.fft_size)
        self.ring = np.zeros(self.fft_size, dtype=np.float64)
        self._samples_seen = 0

        # Parseval kalibrasyonu: tek taraflı spektrumun RMS ölçeği zaman alanıyla eşleşir
        self.one_sided_weights = np.full(len(self.freqs), 2.0, dtype=np.float64)
        self.one_sided_weights[0] = 1.0
        if self.fft_size % 2 == 0:
            self.one_sided_weights[-1] = 1.0
        self.parseval_denom = float(self.fft_size) * float(np.sum(self.window ** 2))

        self.bass_mask = (self.freqs >= bass_min_hz) & (self.freqs <= bass_max_hz)
        if not np.any(self.bass_mask):
            center = math.sqrt(max(1.0, bass_min_hz) * max(1.0, bass_max_hz))
            nearest = int(np.argmin(np.abs(self.freqs - center)))
            self.bass_mask = np.zeros(len(self.freqs), dtype=bool)
            self.bass_mask[nearest] = True

        self.prev_bass_mag = np.zeros(int(np.count_nonzero(self.bass_mask)), dtype=np.float64)

        blocks_per_sec = sample_rate / block_size
        self.flux_hist: deque[float] = deque(maxlen=max(20, int(blocks_per_sec * 1.1)))
        self.kick_times: deque[float] = deque(maxlen=14)
        self.last_kick = 0.0
        self.bpm = 0.0

    def process_block(self, mono_samples: np.ndarray, now: float) -> BassBlockAnalysis:
        """Ses bloğunu işleyerek kalibreli bas RMS ve bas vuruşu döndürür."""
        samples = np.asarray(mono_samples, dtype=np.float64)
        centered = samples - float(np.mean(samples)) if samples.size > 0 else samples
        total_rms = float(np.sqrt(np.mean(centered ** 2))) if centered.size > 0 else 0.0

        n = len(samples)
        if n >= self.fft_size:
            self.ring[:] = samples[-self.fft_size :]
        elif n > 0:
            self.ring[:-n] = self.ring[n:]
            self.ring[-n:] = samples
        self._samples_seen = min(self.fft_size, self._samples_seen + n)

        if self._samples_seen < self.fft_size:
            return BassBlockAnalysis(
                bass_rms=0.0,
                total_rms=total_rms,
                bass_ratio=0.0,
                kick_detected=False,
                bpm=self.bpm,
            )

        ring_centered = self.ring - float(np.mean(self.ring))
        spec_mag = np.abs(np.fft.rfft(ring_centered * self.window))
        spec_power = (spec_mag ** 2) * self.one_sided_weights

        bass_power = float(spec_power[self.bass_mask].sum())
        total_spec_power = float(spec_power[1:].sum()) + 1e-12  # DC hariç toplam güç

        bass_rms = math.sqrt(max(0.0, bass_power / self.parseval_denom))
        bass_ratio = min(1.0, bass_power / total_spec_power) if total_rms >= BASS_NOISE_FLOOR_RMS * 0.5 else 0.0

        # Yalnızca bas bandındaki pozitif spektral akış ile bas vuruşu (kick) algıla
        bass_mag = spec_mag[self.bass_mask]
        bass_flux = float(np.maximum(bass_mag - self.prev_bass_mag, 0.0).sum())
        self.prev_bass_mag = bass_mag

        kick_detected = False
        if len(self.flux_hist) >= 20:
            mean_flux = float(np.mean(self.flux_hist))
            std_flux = float(np.std(self.flux_hist))
            threshold = mean_flux + self.mode.kick_sensitivity * std_flux
            if (
                bass_flux > threshold
                and bass_flux > 1e-4
                and bass_rms > BASS_NOISE_FLOOR_RMS * 1.4
                and (now - self.last_kick) > self.mode.min_kick_gap
            ):
                kick_detected = True
                self.last_kick = now
                self.kick_times.append(now)
                if len(self.kick_times) >= 5:
                    intervals = np.diff(list(self.kick_times))
                    med = float(np.median(intervals))
                    if med > 0:
                        bpm = 60.0 / med
                        while bpm < 70.0:
                            bpm *= 2.0
                        while bpm > 180.0:
                            bpm /= 2.0
                        self.bpm = bpm

        self.flux_hist.append(bass_flux)

        if self.last_kick > 0 and (now - self.last_kick) > SILENCE_RESET_SEC:
            if self.bpm != 0.0:
                self.bpm = 0.0
                self.kick_times.clear()

        return BassBlockAnalysis(
            bass_rms=bass_rms,
            total_rms=total_rms,
            bass_ratio=bass_ratio,
            kick_detected=kick_detected,
            bpm=self.bpm,
        )


class BassBrightnessEnvelope:
    """Bas RMS seviyesi ve bas vuruşlarını akıcı ampul parlaklığına (min-max) çevirir."""

    def __init__(
        self,
        mode: BassModeConfig,
        min_bri: int,
        max_bri: int,
        *,
        sensitivity: float = 1.0,
    ) -> None:
        self.mode = mode
        self.min_bri = min_bri
        self.max_bri = max_bri
        self.sensitivity = max(0.2, min(4.0, float(sensitivity)))

        self._bass_peak = BASS_PEAK_MIN_RMS
        self._smooth_level = 0.0
        self._kick_flash = 0.0
        self._last_t: Optional[float] = None
        self.last_level: float = 0.0

    def compute(self, bass_rms: float, kick_detected: bool, now: float) -> int:
        dt = 0.05 if self._last_t is None else max(0.001, min(1.0, now - self._last_t))
        self._last_t = now

        # Yavaş sönen bas tepe takibi (farklı sistem ses seviyelerine otomatik uyum)
        peak_decay = math.exp(-dt / 10.0)
        floor_peak = max(BASS_NOISE_FLOOR_RMS * 2.0, BASS_PEAK_MIN_RMS / self.sensitivity)
        self._bass_peak = max(self._bass_peak * peak_decay, bass_rms, floor_peak)

        if bass_rms <= BASS_NOISE_FLOOR_RMS:
            raw_level = 0.0
        else:
            effective_bass = bass_rms - BASS_NOISE_FLOOR_RMS
            denom = max(1e-6, self._bass_peak - BASS_NOISE_FLOOR_RMS)
            raw_level = min(1.0, (effective_bass / denom) * self.sensitivity)

        # Hızlı yükseliş (attack), yumuşak iniş (release) zarfı
        tau = self.mode.attack_tau if raw_level > self._smooth_level else self.mode.release_tau
        alpha = 1.0 - math.exp(-dt / max(0.005, tau))
        self._smooth_level += (raw_level - self._smooth_level) * alpha
        self.last_level = max(0.0, min(1.0, self._smooth_level))

        if kick_detected and raw_level > 0.0:
            self._kick_flash = max(self._kick_flash, self.mode.kick_boost)
        else:
            self._kick_flash *= math.exp(-dt / max(0.02, self.mode.kick_release_tau))

        span = max(0, self.max_bri - self.min_bri)
        shaped = self.last_level ** self.mode.response_gamma
        target_bri = self.min_bri + (span * shaped) + self._kick_flash
        return clamp_int(target_bri, self.min_bri, self.max_bri)


def select_loopback_mic(device_query: Optional[str]):
    """Sistem ses çıkışından (loopback) kayıt alacak mikrofon nesnesini seçer."""
    if sc is None:
        raise RuntimeError("`soundcard` paketi yüklü değil. Kurulum: pip install soundcard")

    if device_query:
        query_lower = device_query.lower()
        speakers = sc.all_speakers()
        matched = [spk for spk in speakers if query_lower in spk.name.lower()]
        if not matched:
            available = ", ".join(s.name for s in speakers) or "(aygıt bulunamadı)"
            raise RuntimeError(f"'{device_query}' ile eşleşen ses çıkışı bulunamadı. Mevcutlar: {available}")
        speaker = matched[0]
    else:
        speaker = sc.default_speaker()
        if speaker is None:
            raise RuntimeError("Varsayılan ses çıkışı bulunamadı. --list-devices ile aygıtları kontrol edin.")

    return sc.get_microphone(id=str(speaker.name), include_loopback=True), speaker.name


def audio_worker(
    shared_state: SharedBassState,
    mode: BassModeConfig,
    stop_event: threading.Event,
    loop: asyncio.AbstractEventLoop,
    bass_event: asyncio.Event,
    device_query: Optional[str],
    bass_min_hz: float,
    bass_max_hz: float,
) -> None:
    """Ses yakalama ve bas çıkarma iş parçacığı (otomatik kurtarmalı)."""
    processor = BassAudioProcessor(
        mode=mode,
        bass_min_hz=bass_min_hz,
        bass_max_hz=bass_max_hz,
    )
    last_notified_bass = 0.0

    while not stop_event.is_set():
        try:
            mic, _ = select_loopback_mic(device_query)
            shared_state.set_error("")
            with mic.recorder(
                samplerate=SAMPLE_RATE,
                channels=2,
                blocksize=RECORDER_BLOCK_SIZE,
            ) as rec:
                while not stop_event.is_set():
                    frames = rec.record(numframes=BLOCK_SIZE)
                    if frames.size == 0:
                        continue
                    mono = frames.mean(axis=1) if frames.ndim > 1 else frames
                    now = time.monotonic()

                    res = processor.process_block(mono, now)
                    shared_state.update(
                        bass_rms=res.bass_rms,
                        total_rms=res.total_rms,
                        bass_ratio=res.bass_ratio,
                        kick_detected=res.kick_detected,
                        kick_time=now if res.kick_detected else 0.0,
                        bpm=res.bpm,
                    )

                    sharp_rise = (res.bass_rms - last_notified_bass) > max(0.015, last_notified_bass * 0.35)
                    if res.kick_detected or sharp_rise:
                        last_notified_bass = res.bass_rms
                        loop.call_soon_threadsafe(bass_event.set)
                    elif res.bass_rms < last_notified_bass * 0.6:
                        last_notified_bass = res.bass_rms
        except Exception as exc:
            shared_state.set_error(f"Ses hatası: {exc}")
            stop_event.wait(1.5)


class TapoBrightnessController:
    """Tapo L530E için rengi değiştirmeden yalnızca parlaklık yöneten kontrolcü."""

    def __init__(
        self,
        email: str,
        password: str,
        ip: str,
        *,
        bri_deadband: int,
        command_timeout: float = 2.0,
        dry_run: bool = False,
    ) -> None:
        self.email = email
        self.password = password
        self.ip = ip
        self.bri_deadband = bri_deadband
        self.command_timeout = command_timeout
        self.dry_run = dry_run

        self.bulb = None
        self.initial_state: Optional[BulbInitialBrightness] = None
        self._last_sent_bri: Optional[int] = None
        self._last_send_time: float = 0.0
        self._consecutive_failures: int = 0
        self._backoff_until: float = 0.0
        self.status_text: str = "TEST MODU" if dry_run else "BAĞLANIYOR"

    async def connect(self) -> None:
        if self.dry_run:
            self.status_text = "TEST MODU"
            return
        if ApiClient is None:
            raise RuntimeError("`tapo` paketi yüklü değil. Kurulum: pip install tapo")

        client = ApiClient(self.email, self.password)
        self.bulb = await asyncio.wait_for(client.l530(self.ip), timeout=6.0)
        self._consecutive_failures = 0
        self.status_text = "BAĞLI"

    async def capture_initial_state(self) -> None:
        if self.dry_run or self.bulb is None:
            return
        try:
            info = await asyncio.wait_for(self.bulb.get_device_info(), timeout=4.0)
            self.initial_state = BulbInitialBrightness(
                device_on=bool(getattr(info, "device_on", True)),
                brightness=clamp_int(int(getattr(info, "brightness", 100) or 100), 1, 100),
            )
        except Exception:
            self.initial_state = None

    async def turn_on(self) -> None:
        if self.dry_run or self.bulb is None:
            return
        await asyncio.wait_for(self.bulb.on(), timeout=4.0)

    def should_send(self, bri: int, now: float, force: bool = False) -> bool:
        if force or self._last_sent_bri is None:
            return True
        # Uzun süre sabit kalsa bile 20 sn'de bir oturumu canlı tut
        if now - self._last_send_time > 20.0:
            return True
        return abs(bri - self._last_sent_bri) >= self.bri_deadband

    async def apply_brightness(self, bri: int, now: float, force: bool = False) -> bool:
        """Yalnızca parlaklık gönderir; ampulün mevcut rengine dokunmaz."""
        bri = clamp_int(bri, 1, 100)
        if not self.should_send(bri, now, force=force):
            return False

        if self.dry_run:
            self._last_sent_bri = bri
            self._last_send_time = now
            return True

        if now < self._backoff_until:
            return False

        try:
            if self.bulb is None:
                await self.connect()
            assert self.bulb is not None
            await asyncio.wait_for(self.bulb.set_brightness(bri), timeout=self.command_timeout)
            self._last_sent_bri = bri
            self._last_send_time = now
            self._consecutive_failures = 0
            self.status_text = "BAĞLI"
            return True
        except Exception:
            self._consecutive_failures += 1
            wait_sec = min(10.0, 0.75 * (2 ** min(self._consecutive_failures - 1, 4)))
            self._backoff_until = now + wait_sec
            self.status_text = f"YENİDEN BAĞLANIYOR ({self._consecutive_failures})"
            await self._try_recover()
            return False

    async def _try_recover(self) -> None:
        if self.bulb is not None and hasattr(self.bulb, "refresh_session"):
            try:
                await asyncio.wait_for(self.bulb.refresh_session(), timeout=3.0)
                return
            except Exception:
                pass
        try:
            await self.connect()
        except Exception:
            self.bulb = None

    async def restore_initial_state(self) -> None:
        """Çıkışta yalnızca açık/kapalı ve parlaklık durumunu geri yükler (rengi bozmaz)."""
        if self.dry_run or self.bulb is None or self.initial_state is None:
            return
        st = self.initial_state
        try:
            if not st.device_on:
                await asyncio.wait_for(self.bulb.off(), timeout=4.0)
                return
            await asyncio.wait_for(self.bulb.set_brightness(st.brightness), timeout=4.0)
        except Exception:
            pass


def format_status_line(
    *,
    mode_name: str,
    bass_level: float,
    bri: int,
    bass_min_hz: float,
    bass_max_hz: float,
    snap: BassSnapshot,
    kick_pulse: bool,
    conn_status: str,
) -> str:
    """Tek satırda canlı güncellenen bas & parlaklık durum göstergesini biçimlendirir."""
    bar_width = 10
    bass_filled = clamp_int(max(0.0, min(bass_level, 1.0)) * bar_width, 0, bar_width)
    bass_bar = "█" * bass_filled + "░" * (bar_width - bass_filled)

    bri_filled = clamp_int((bri / 100.0) * bar_width, 0, bar_width)
    bri_bar = "█" * bri_filled + "░" * (bar_width - bri_filled)

    pulse = "●" if kick_pulse else "○"
    bpm_str = f"{snap.bpm:3.0f}" if snap.bpm > 0 else " --"
    bass_pct = clamp_int(bass_level * 100.0, 0, 100)

    status = (
        f"{pulse} [{mode_name:<7}] Bas({int(bass_min_hz)}-{int(bass_max_hz)}Hz):[{bass_bar}] {bass_pct:3d}% | "
        f"BPM:{bpm_str} | Parlaklık:[{bri_bar}] {bri:3d}% | {conn_status}"
    )
    if snap.last_audio_error:
        status += f" | {snap.last_audio_error}"
    return status


def list_audio_devices() -> None:
    if sc is None:
        print("Hata: `soundcard` paketi yüklü değil. Kurulum: pip install soundcard", file=sys.stderr)
        sys.exit(1)
    default_spk = sc.default_speaker()
    default_name = default_spk.name if default_spk else ""
    print("Kullanılabilir ses çıkış aygıtları (loopback):")
    for idx, spk in enumerate(sc.all_speakers(), start=1):
        mark = " (varsayılan)" if spk.name == default_name else ""
        print(f"  {idx}. {spk.name}{mark}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Tapo L530E ampulün rengini değiştirmeden yalnızca parlaklığını "
            "bas ses seviyesine göre ayarlar."
        )
    )
    parser.add_argument("--ip", help="Tapo ampul IP adresi (TAPO_IP ortam değişkenini ezer)")
    parser.add_argument(
        "--mode",
        choices=list(MODES.keys()),
        default="dengeli",
        help="Bas parlaklık tepki modu (varsayılan: dengeli)",
    )
    parser.add_argument("--min-bri", type=int, help="Minimum parlaklık (1-100)")
    parser.add_argument("--max-bri", type=int, help="Maksimum parlaklık (1-100)")
    parser.add_argument(
        "--bass-min-hz",
        type=float,
        default=DEFAULT_BASS_MIN_HZ,
        help=f"Bas alt frekans sınırı, Hz (varsayılan: {int(DEFAULT_BASS_MIN_HZ)})",
    )
    parser.add_argument(
        "--bass-max-hz",
        type=float,
        default=DEFAULT_BASS_MAX_HZ,
        help=f"Bas üst frekans sınırı, Hz (varsayılan: {int(DEFAULT_BASS_MAX_HZ)})",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=1.0,
        help="Bas hassasiyet çarpanı (0.2-4.0, varsayılan: 1.0; büyük değer daha duyarlı)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=0.10,
        help="Ampule minimum komut gönderme aralığı, saniye (varsayılan: 0.10)",
    )
    parser.add_argument("--device", help="Dinlenecek ses çıkış aygıtı adı (kısmi eşleşme destekler)")
    parser.add_argument("--list-devices", action="store_true", help="Ses çıkış aygıtlarını listele ve çık")
    parser.add_argument("--no-restore", action="store_true", help="Çıkışta ampulü ilk durumuna döndürme")
    parser.add_argument("--env-file", type=Path, help="Özel .env dosya yolu")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ampule bağlanmadan yalnızca bas analizini ve parlaklık seviyesini test et",
    )
    return parser.parse_args(argv)


def resolve_credentials(args: argparse.Namespace) -> tuple[str, str, str]:
    """Kimlik bilgilerini yalnızca ortam değişkenlerinden ve CLI argümanlarından okur."""
    load_env_file(args.env_file)
    if args.dry_run:
        return "", "", ""

    email = os.environ.get("TAPO_EMAIL", "").strip()
    password = os.environ.get("TAPO_PASSWORD", "").strip()
    ip = (args.ip or os.environ.get("TAPO_IP", "")).strip()

    missing = []
    if not email:
        missing.append("TAPO_EMAIL")
    if not password:
        missing.append("TAPO_PASSWORD")
    if not ip:
        missing.append("TAPO_IP (veya --ip)")

    if missing:
        print(
            "Hata: Eksik Tapo bağlantı bilgileri: " + ", ".join(missing) + "\n"
            "Ortam değişkeni tanımlayın veya proje klasörüne bir .env dosyası ekleyin:\n"
            "  TAPO_EMAIL=eposta@ornek.com\n"
            "  TAPO_PASSWORD=parolaniz\n"
            "  TAPO_IP=192.168.1.xxx\n"
            "(Ampul olmadan denemek için: python tapo_bass_brightness.py --dry-run)",
            file=sys.stderr,
        )
        sys.exit(2)

    return email, password, ip


async def run_app(args: argparse.Namespace) -> None:
    mode = MODES[args.mode]
    min_bri = clamp_int(args.min_bri if args.min_bri is not None else mode.min_bri_default, 1, 100)
    max_bri = clamp_int(args.max_bri if args.max_bri is not None else mode.max_bri_default, min_bri, 100)
    min_interval = max(0.06, float(args.interval))
    bass_min_hz = float(args.bass_min_hz)
    bass_max_hz = float(args.bass_max_hz)
    if bass_min_hz < 1.0 or bass_max_hz <= bass_min_hz or bass_max_hz > SAMPLE_RATE / 2.0:
        raise RuntimeError(
            f"Geçersiz bas frekans aralığı: {bass_min_hz:g}-{bass_max_hz:g} Hz "
            f"(1 <= min < max <= {int(SAMPLE_RATE / 2)} olmalıdır)."
        )

    email, password, ip = resolve_credentials(args)

    # Ses aygıtını önceden doğrula
    _, speaker_name = select_loopback_mic(args.device)

    controller = TapoBrightnessController(
        email,
        password,
        ip,
        bri_deadband=mode.bri_deadband,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(f"Tapo L530E bağlantısı kuruluyor ({ip})...")
    await controller.connect()
    if not args.no_restore:
        await controller.capture_initial_state()
    await controller.turn_on()

    loop = asyncio.get_running_loop()
    shared_state = SharedBassState()
    stop_event = threading.Event()
    bass_event = asyncio.Event()

    worker = threading.Thread(
        target=audio_worker,
        args=(shared_state, mode, stop_event, loop, bass_event, args.device, bass_min_hz, bass_max_hz),
        daemon=True,
        name="bass-audio-worker",
    )
    worker.start()

    envelope = BassBrightnessEnvelope(
        mode=mode,
        min_bri=min_bri,
        max_bri=max_bri,
        sensitivity=args.sensitivity,
    )

    last_kick_seen = 0
    last_command_at = 0.0

    print(
        f"Ses kaynağı: {speaker_name} | Mod: {mode.name} | "
        f"Bas aralığı: {int(bass_min_hz)}-{int(bass_max_hz)} Hz | "
        f"Parlaklık: {min_bri}-{max_bri}% (Renk korunur)"
    )
    print("Bas parlaklık senkronizasyonu aktif. Durdurmak için Ctrl+C...\n")

    try:
        while True:
            try:
                await asyncio.wait_for(bass_event.wait(), timeout=min_interval)
                bass_event.clear()
            except asyncio.TimeoutError:
                pass

            now = time.monotonic()
            elapsed = now - last_command_at
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
                now = time.monotonic()

            snap = shared_state.snapshot()
            kick_triggered = snap.kicks != last_kick_seen
            if kick_triggered:
                last_kick_seen = snap.kicks

            bri = envelope.compute(snap.bass_rms, kick_triggered, now)
            sent = await controller.apply_brightness(bri, now, force=kick_triggered)
            if sent:
                last_command_at = now

            kick_pulse = (now - snap.last_kick) < 0.16 if snap.last_kick > 0 else False
            line = format_status_line(
                mode_name=mode.name,
                bass_level=envelope.last_level,
                bri=bri,
                bass_min_hz=bass_min_hz,
                bass_max_hz=bass_max_hz,
                snap=snap,
                kick_pulse=kick_pulse,
                conn_status=controller.status_text,
            )
            sys.stdout.write(f"\r{line}\x1b[K")
            sys.stdout.flush()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        stop_event.set()
        worker.join(timeout=1.5)
        sys.stdout.write("\n")
        if not args.no_restore and not args.dry_run:
            print("Ampulün önceki parlaklık durumu geri yükleniyor...")
            await controller.restore_initial_state()
        print("Durduruldu.")


def main() -> None:
    args = parse_args()
    if args.list_devices:
        list_audio_devices()
        return

    try:
        asyncio.run(run_app(args))
    except KeyboardInterrupt:
        pass
    except RuntimeError as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
