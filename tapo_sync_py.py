# -*- coding: utf-8 -*-
"""Tapo L530E - Frekansa (Hz) ve Müziğe Duyarlı Akıllı Işık Senkronizasyonu.

Bilgisayarda çalan sistem sesini (loopback) gerçek zamanlı analiz eder:
  * Yüksek çözünürlüklü FFT (4096 pencere + parabolik tepe kestirimi) ile
    baskın ses frekansını (Hz) ölçer ve renkleri doğrudan Hz'e göre değiştirir
  * Varsayılan frekans -> renk haritası (Sub-Bas kırmızıdan Parlaklık mora)
    veya `--hz-map` ile kullanıcı tanımlı özel Hz -> renk eşlemeleri destekler
  * Çok bantlı (bas ağırlıklı) spektral akış ile ritim vuruşlarını algılar ve
    yumuşak attack–release parlaklık zarfıyla parlaklığı sese/ritme uyarlar
  * İsteğe bağlı `--color-mode genre` ile eski müzik türü paleti modunu korur
  * Bağlantı kopmalarında otomatik yeniden bağlanır, çıkışta ampulü eski
    durumuna geri döndürür

Kurulum:
    pip install tapo soundcard numpy

Yapılandırma (.env dosyası veya ortam değişkenleri):
    TAPO_EMAIL=ornek@eposta.com
    TAPO_PASSWORD=gizli_parolaniz
    TAPO_IP=192.168.1.xxx

Örnek Kullanım:
    python tapo_sync_py.py
    python tapo_sync_py.py --color-mode hz-band
    python tapo_sync_py.py --hz-map "20-120:red,120-400:orange,400-1500:green,1500-5000:blue,5000-16000:purple"
    python tapo_sync_py.py --hz-map "60:red,440:green,2000:blue,8000:purple"
    python tapo_sync_py.py --mode parti --min-bri 25 --max-bri 100
    python tapo_sync_py.py --list-devices
    python tapo_sync_py.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import colorsys
import math
import os
import sys
import threading
import time
import warnings
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional, Sequence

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
BLOCK_SIZE = 1024           # Vuruş analiz penceresi / kaydırma adımı (~23 ms)
FREQ_FFT_SIZE = 4096        # Yüksek çözünürlüklü Hz analiz penceresi (~10.8 Hz adım)
RECORDER_BLOCK_SIZE = 4096  # Windows WASAPI kesintilerini önleyen geniş dahili tampon (~93 ms)
SILENCE_RMS = 0.010
SILENCE_RESET_SEC = 3.5
SPECTRAL_TILT_EXPONENT = 0.65  # Geniş bant müzikte tiz/bas dengeleme eğimi
SILENCE_COLOR: tuple[int, int] = (32, 35)


@dataclass(frozen=True)
class FreqColorBand:
    """Belirli bir ses frekansı (Hz) aralığı ile hedef ampul rengi eşlemesi."""

    name: str
    min_hz: float
    max_hz: float
    hue: int          # Tapo L530 renk tonu (1-360)
    saturation: int   # Doygunluk (1-100)
    color_name: str = ""
    anchor_hz: Optional[float] = None

    @property
    def center_hz(self) -> float:
        if self.anchor_hz is not None:
            return self.anchor_hz
        return math.sqrt(self.min_hz * self.max_hz)

    @property
    def octaves(self) -> float:
        return max(0.05, math.log2(self.max_hz / self.min_hz))


# Varsayılan Hz -> Renk haritası (düşük Hz kırmızıdan yüksek Hz mora)
DEFAULT_FREQ_BANDS: tuple[FreqColorBand, ...] = (
    FreqColorBand("Sub-Bas", 20.0, 80.0, 360, 100, "Kırmızı"),
    FreqColorBand("Bas", 80.0, 250.0, 25, 100, "Turuncu"),
    FreqColorBand("Alt-Mid", 250.0, 500.0, 55, 100, "Sarı"),
    FreqColorBand("Mid", 500.0, 1500.0, 120, 100, "Yeşil"),
    FreqColorBand("Üst-Mid", 1500.0, 4000.0, 185, 100, "Turkuaz"),
    FreqColorBand("Tiz", 4000.0, 8000.0, 235, 100, "Mavi"),
    FreqColorBand("Parlaklık", 8000.0, 16000.0, 285, 100, "Mor"),
)

# --hz-map için İngilizce ve Türkçe renk adları -> (hue, sat, görünen ad)
NAMED_COLORS: dict[str, tuple[int, int, str]] = {
    "red": (360, 100, "Kırmızı"),
    "kirmizi": (360, 100, "Kırmızı"),
    "kırmızı": (360, 100, "Kırmızı"),
    "orange": (25, 100, "Turuncu"),
    "turuncu": (25, 100, "Turuncu"),
    "amber": (38, 100, "Kehribar"),
    "kehribar": (38, 100, "Kehribar"),
    "yellow": (55, 100, "Sarı"),
    "sari": (55, 100, "Sarı"),
    "sarı": (55, 100, "Sarı"),
    "lime": (85, 100, "Fıstık"),
    "fistik": (85, 100, "Fıstık"),
    "fıstık": (85, 100, "Fıstık"),
    "green": (120, 100, "Yeşil"),
    "yesil": (120, 100, "Yeşil"),
    "yeşil": (120, 100, "Yeşil"),
    "teal": (160, 95, "Deniz Yeşili"),
    "mint": (155, 90, "Nane"),
    "cyan": (185, 100, "Turkuaz"),
    "aqua": (185, 100, "Turkuaz"),
    "turkuaz": (185, 100, "Turkuaz"),
    "sky": (205, 95, "Açık Mavi"),
    "acikmavi": (205, 95, "Açık Mavi"),
    "açıkmavi": (205, 95, "Açık Mavi"),
    "blue": (235, 100, "Mavi"),
    "mavi": (235, 100, "Mavi"),
    "indigo": (255, 100, "Lacivert"),
    "lacivert": (255, 100, "Lacivert"),
    "purple": (285, 100, "Mor"),
    "violet": (285, 100, "Mor"),
    "mor": (285, 100, "Mor"),
    "magenta": (310, 100, "Eflatun"),
    "fuchsia": (310, 100, "Eflatun"),
    "eflatun": (310, 100, "Eflatun"),
    "pink": (335, 85, "Pembe"),
    "pembe": (335, 85, "Pembe"),
    "white": (32, 10, "Beyaz"),
    "beyaz": (32, 10, "Beyaz"),
    "warm": (35, 35, "Sıcak Beyaz"),
    "warmwhite": (35, 35, "Sıcak Beyaz"),
    "sicak": (35, 35, "Sıcak Beyaz"),
    "sıcak": (35, 35, "Sıcak Beyaz"),
}

# Tür -> (hue [1-360], doygunluk [1-100]) paletleri (--color-mode genre için)
PALETTES: dict[str, list[tuple[int, int]]] = {
    "Sakin / Klasik / Lo-fi": [(220, 75), (245, 65), (275, 60), (200, 70)],
    "Pop / Dans": [(320, 90), (290, 90), (185, 90), (345, 85)],
    "Rock / Metal": [(360, 100), (15, 100), (28, 100), (350, 100)],
    "Elektronik / EDM": [(270, 100), (190, 100), (305, 100), (135, 100)],
    "Hip-hop / Bass": [(42, 100), (280, 90), (28, 100), (260, 85)],
    "Sessiz": [SILENCE_COLOR],
}


@dataclass(frozen=True)
class ModeConfig:
    """Işık tepki yoğunluğu için mod ön ayarları."""

    name: str
    beat_sensitivity: float     # Ortalama + sensitivity * std eşiği
    min_beat_gap: float         # İki vuruş arası minimum süre (sn)
    beat_boost: float           # Vuruş anında ekstra parlaklık artışı (0-100)
    release_tau: float          # Vuruş sonrası sönümleme zaman sabiti (sn)
    bri_smoothing: float        # Taban parlaklık yumuşatma katsayısı (0-1)
    min_bri_default: int
    max_bri_default: int
    sat_scale: float            # Palet doygunluk çarpanı
    genre_window_sec: float     # Tür değişimi için kararlılık penceresi (sn)
    genre_hold_sec: float       # Yeni türe geçtikten sonra bekleme süresi (sn)
    bri_deadband: int           # Komut atlama parlaklık eşiği
    hue_deadband: int           # Komut atlama renk tonu eşiği
    hz_smooth_tau: float        # Sürekli Hz modunda log-frekans yumuşatma süresi (sn)
    band_hysteresis: float      # Geniş bant müzikte aktif banda tutunma katsayısı
    band_hold_sec: float        # Ayrık Hz-bant modunda minimum bekleme süresi (sn)


MODES: dict[str, ModeConfig] = {
    "sakin": ModeConfig(
        name="sakin",
        beat_sensitivity=1.75,
        min_beat_gap=0.38,
        beat_boost=18.0,
        release_tau=0.55,
        bri_smoothing=0.22,
        min_bri_default=20,
        max_bri_default=75,
        sat_scale=0.82,
        genre_window_sec=6.5,
        genre_hold_sec=6.0,
        bri_deadband=3,
        hue_deadband=3,
        hz_smooth_tau=0.35,
        band_hysteresis=1.32,
        band_hold_sec=0.40,
    ),
    "dengeli": ModeConfig(
        name="dengeli",
        beat_sensitivity=1.40,
        min_beat_gap=0.28,
        beat_boost=34.0,
        release_tau=0.30,
        bri_smoothing=0.38,
        min_bri_default=20,
        max_bri_default=100,
        sat_scale=1.00,
        genre_window_sec=5.0,
        genre_hold_sec=4.5,
        bri_deadband=2,
        hue_deadband=2,
        hz_smooth_tau=0.18,
        band_hysteresis=1.18,
        band_hold_sec=0.20,
    ),
    "parti": ModeConfig(
        name="parti",
        beat_sensitivity=1.15,
        min_beat_gap=0.22,
        beat_boost=52.0,
        release_tau=0.18,
        bri_smoothing=0.58,
        min_bri_default=25,
        max_bri_default=100,
        sat_scale=1.00,
        genre_window_sec=3.5,
        genre_hold_sec=3.0,
        bri_deadband=2,
        hue_deadband=1,
        hz_smooth_tau=0.08,
        band_hysteresis=1.08,
        band_hold_sec=0.08,
    ),
}


@dataclass
class AudioSnapshot:
    """Ses iş parçacığından alınan thread-güvenli anlık durum kopyası."""

    beats: int = 0
    last_beat: float = 0.0
    bpm: float = 0.0
    rms: float = 0.0
    centroid: float = 0.0
    bass_ratio: float = 0.0
    dominant_hz: float = 0.0
    peak_hz: float = 0.0
    tonality: float = 0.0
    band_index: int = -1
    band_name: str = "Sessiz"
    last_audio_error: str = ""


class SharedAudioState:
    """Audio thread ve asyncio döngüsü arasında kilitli durum paylaşımı."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = AudioSnapshot()

    def update(
        self,
        *,
        rms: float,
        centroid: float,
        bass_ratio: float,
        dominant_hz: float = 0.0,
        peak_hz: float = 0.0,
        tonality: float = 0.0,
        band_index: int = -1,
        band_name: str = "Sessiz",
        beat_detected: bool = False,
        beat_time: float = 0.0,
        bpm: Optional[float] = None,
        error: str = "",
    ) -> int:
        with self._lock:
            self._state.rms = rms
            self._state.centroid = centroid
            self._state.bass_ratio = bass_ratio
            self._state.dominant_hz = dominant_hz
            self._state.peak_hz = peak_hz
            self._state.tonality = tonality
            self._state.band_index = band_index
            self._state.band_name = band_name
            self._state.last_audio_error = error
            if beat_detected:
                self._state.beats += 1
                self._state.last_beat = beat_time
            if bpm is not None:
                self._state.bpm = bpm
            return self._state.beats

    def set_error(self, message: str) -> None:
        with self._lock:
            self._state.last_audio_error = message

    def snapshot(self) -> AudioSnapshot:
        with self._lock:
            return replace(self._state)


@dataclass
class BulbInitialState:
    """Program kapatıldığında geri yüklemek için ampulün ilk durumu."""

    device_on: bool
    brightness: int
    hue: Optional[int]
    saturation: Optional[int]
    color_temp: Optional[int]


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


def normalize_hue(hue: float) -> int:
    """Tapo L530 uyumlu renk tonu aralığına (1-360) normalize eder."""
    return ((int(round(hue)) - 1) % 360) + 1


def clamp_int(value: float, low: int, high: int) -> int:
    return max(low, min(high, int(round(value))))


def circular_hue_diff(h1: int, h2: int) -> int:
    diff = abs(h1 - h2) % 360
    return min(diff, 360 - diff)


def circular_lerp_hue(h1: int, h2: int, t: float) -> int:
    """İki renk tonu arasında renk çemberindeki en kısa yay boyunca geçiş yapar."""
    t_clamped = max(0.0, min(1.0, t))
    delta = ((h2 - h1 + 180) % 360) - 180
    return normalize_hue(h1 + delta * t_clamped)


def format_hz_short(hz: float) -> str:
    if hz >= 1000.0 and abs(hz - round(hz / 1000.0) * 1000.0) < 1e-6:
        return f"{int(round(hz / 1000.0))}kHz"
    if hz >= 1000.0:
        return f"{hz / 1000.0:.1f}kHz"
    return f"{int(round(hz))}Hz"


def parse_hz_value(token: str) -> float:
    """Frekans metnini (örn. '440', '440Hz', '2.5kHz', '2k') Hz float'a çevirir."""
    raw = token.strip().lower().replace(" ", "")
    if not raw:
        raise ValueError("Boş frekans değeri.")

    mult = 1.0
    if raw.endswith("khz"):
        raw = raw[:-3]
        mult = 1000.0
    elif raw.endswith("k"):
        raw = raw[:-1]
        mult = 1000.0
    elif raw.endswith("hz"):
        raw = raw[:-2]

    try:
        val = float(raw) * mult
    except ValueError as exc:
        raise ValueError(f"Geçersiz frekans değeri: '{token}'") from exc

    max_nyquist = SAMPLE_RATE / 2.0
    if not math.isfinite(val) or val < 1.0 or val > max_nyquist:
        raise ValueError(f"Frekans 1 ile {int(max_nyquist)} Hz arasında olmalıdır: '{token}'")
    return val


def parse_color_spec(token: str) -> tuple[int, int, str]:
    """Renk adını ('red', 'mavi'), HEX kodu ('#00ffcc') veya 'hue[@sat]' ifadesini çözer."""
    raw = token.strip()
    if not raw:
        raise ValueError("Boş renk değeri.")

    if raw.startswith("#"):
        hex_part = raw[1:]
        if len(hex_part) == 3:
            hex_part = "".join(ch * 2 for ch in hex_part)
        if len(hex_part) != 6:
            raise ValueError(f"Geçersiz HEX renk kodu: '{token}' (örn. #ff0000)")
        try:
            r = int(hex_part[0:2], 16) / 255.0
            g = int(hex_part[2:4], 16) / 255.0
            b = int(hex_part[4:6], 16) / 255.0
        except ValueError as exc:
            raise ValueError(f"Geçersiz HEX renk kodu: '{token}'") from exc
        h_norm, s_norm, _ = colorsys.rgb_to_hsv(r, g, b)
        hue = normalize_hue(h_norm * 360.0) if s_norm > 1e-4 else SILENCE_COLOR[0]
        sat = clamp_int(s_norm * 100.0, 1, 100)
        return hue, sat, raw.upper()

    sat_override: Optional[int] = None
    color_part = raw
    if "@" in raw:
        color_part, sat_part = raw.split("@", 1)
        try:
            sat_val = float(sat_part.strip())
        except ValueError as exc:
            raise ValueError(f"Geçersiz doygunluk değeri: '{token}' (1-100 arası olmalı)") from exc
        if not (1.0 <= sat_val <= 100.0):
            raise ValueError(f"Doygunluk 1-100 arasında olmalıdır: '{token}'")
        sat_override = clamp_int(sat_val, 1, 100)

    key = color_part.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    if key in NAMED_COLORS:
        hue, default_sat, display_name = NAMED_COLORS[key]
        sat = sat_override if sat_override is not None else default_sat
        return normalize_hue(hue), sat, display_name

    try:
        hue_val = float(color_part.strip())
    except ValueError as exc:
        valid_names = ", ".join(sorted({"red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta", "pink", "white"}))
        raise ValueError(
            f"Bilinmeyen renk: '{token}'. Ad ({valid_names}), HEX (#ff0000) veya ton derecesi (0-360) girin."
        ) from exc

    if not math.isfinite(hue_val):
        raise ValueError(f"Geçersiz renk tonu: '{token}'")
    hue = normalize_hue(hue_val)
    sat = sat_override if sat_override is not None else 100
    return hue, sat, f"H:{hue}"


def parse_hz_map(spec: str) -> tuple[FreqColorBand, ...]:
    """Özel Hz -> renk tanımını ayrıştırır.

    Desteklenen biçimler (virgül veya noktalı virgülle ayrılmış):
      * Aralık: "20-120:red, 120-400:orange, 400-1500:green, 1500-8000:blue"
      * Nokta:  "60:red, 440:green, 2000:blue, 8000:purple"
      * Etiket: "20-120:red:Sub-Bas, 120-500:#00ff88:Bas, 500-4000:240@90:Mid"
    """
    entries = [part.strip() for part in spec.replace(";", ",").split(",") if part.strip()]
    if not entries:
        raise ValueError("--hz-map boş olamaz.")

    parsed_items: list[tuple[Optional[float], Optional[float], Optional[float], int, int, str, str]] = []
    for item in entries:
        parts = [p.strip() for p in item.split(":")]
        if len(parts) < 2 or len(parts) > 3:
            raise ValueError(
                f"Geçersiz --hz-map öğesi: '{item}'. Beklenen biçim: 'MIN-MAX:renk' veya 'HZ:renk' (isteğe bağlı ':etiket')."
            )
        freq_part, color_part = parts[0], parts[1]
        custom_label = parts[2] if len(parts) == 3 else ""
        hue, sat, color_name = parse_color_spec(color_part)

        if "-" in freq_part:
            lo_str, hi_str = freq_part.split("-", 1)
            min_hz = parse_hz_value(lo_str)
            max_hz = parse_hz_value(hi_str)
            if min_hz >= max_hz:
                raise ValueError(f"Frekans aralığında alt sınır üst sınırdan küçük olmalıdır: '{item}'")
            label = custom_label or f"{format_hz_short(min_hz)}-{format_hz_short(max_hz)}"
            parsed_items.append((min_hz, max_hz, None, hue, sat, color_name, label))
        else:
            point_hz = parse_hz_value(freq_part)
            label = custom_label or format_hz_short(point_hz)
            parsed_items.append((None, None, point_hz, hue, sat, color_name, label))

    def sort_key(entry: tuple[Optional[float], Optional[float], Optional[float], int, int, str, str]) -> float:
        lo, hi, pt = entry[0], entry[1], entry[2]
        if pt is not None:
            return pt
        assert lo is not None and hi is not None
        return math.sqrt(lo * hi)

    parsed_items.sort(key=sort_key)

    max_nyquist = SAMPLE_RATE / 2.0
    centers = [sort_key(item) for item in parsed_items]
    bands: list[FreqColorBand] = []

    for idx, (lo, hi, pt, hue, sat, color_name, label) in enumerate(parsed_items):
        if lo is not None and hi is not None:
            min_hz, max_hz, anchor_hz = lo, hi, None
        else:
            assert pt is not None
            anchor_hz = pt
            if idx == 0:
                min_hz = min(20.0, pt * 0.75) if pt <= 30.0 else max(20.0, pt / 1.5)
            else:
                prev_hi = parsed_items[idx - 1][1]
                min_hz = prev_hi if prev_hi is not None else math.sqrt(centers[idx - 1] * pt)
            if idx == len(parsed_items) - 1:
                max_hz = min(max_nyquist, max(pt * 1.5, pt + 40.0))
            else:
                next_lo = parsed_items[idx + 1][0]
                max_hz = next_lo if next_lo is not None else math.sqrt(pt * centers[idx + 1])

            if min_hz >= max_hz:
                min_hz = max(1.0, pt * 0.9)
                max_hz = min(max_nyquist, pt * 1.1)

        bands.append(
            FreqColorBand(
                name=label,
                min_hz=min_hz,
                max_hz=max_hz,
                hue=hue,
                saturation=sat,
                color_name=color_name,
                anchor_hz=anchor_hz,
            )
        )

    return tuple(bands)


def format_hz_map_table(bands: Sequence[FreqColorBand], color_mode: str) -> str:
    """Aktif frekans -> renk haritasını başlangıçta okunaklı tablo olarak biçimlendirir."""
    mode_desc = "sürekli geçiş" if color_mode == "hz" else "ayrık bant"
    lines = [f"Frekans -> Renk Haritası ({color_mode} / {mode_desc}):"]
    for b in bands:
        color_label = b.color_name or f"H:{b.hue}"
        anchor_note = f" [merkez {b.anchor_hz:g} Hz]" if b.anchor_hz is not None else ""
        lines.append(
            f"  {b.min_hz:6.0f} - {b.max_hz:6.0f} Hz : {b.name:<12} -> {color_label:<11} (H:{b.hue:3d}, S:{b.saturation:3d}%){anchor_note}"
        )
    return "\n".join(lines)


def find_band_index(bands: Sequence[FreqColorBand], hz: float) -> int:
    """Verilen Hz değerinin düştüğü bandın indeksini döndürür."""
    if not bands:
        return -1
    if hz <= bands[0].min_hz:
        return 0
    for idx, band in enumerate(bands):
        if band.min_hz <= hz < band.max_hz:
            return idx
        if idx == len(bands) - 1 and hz <= band.max_hz:
            return idx
    # Aralıklar arasında boşluk varsa log-uzaklıkça en yakın bandı seç
    log_hz = math.log2(max(1.0, hz))
    return min(range(len(bands)), key=lambda i: abs(math.log2(bands[i].center_hz) - log_hz))


def interpolate_hz_color(bands: Sequence[FreqColorBand], hz: float) -> tuple[int, int]:
    """Hz değerini bant merkezleri arasında log2(Hz) uzayında sürekli renge eşler."""
    if not bands:
        return SILENCE_COLOR
    if len(bands) == 1 or hz <= bands[0].center_hz:
        return bands[0].hue, bands[0].saturation
    if hz >= bands[-1].center_hz:
        return bands[-1].hue, bands[-1].saturation

    log_hz = math.log2(max(1.0, hz))
    for idx in range(len(bands) - 1):
        b0 = bands[idx]
        b1 = bands[idx + 1]
        if b0.center_hz <= hz <= b1.center_hz:
            log0 = math.log2(b0.center_hz)
            log1 = math.log2(b1.center_hz)
            span = log1 - log0
            t = (log_hz - log0) / span if span > 1e-9 else 0.0
            hue = circular_lerp_hue(b0.hue, b1.hue, t)
            sat = clamp_int(b0.saturation + (b1.saturation - b0.saturation) * t, 1, 100)
            return hue, sat

    return bands[-1].hue, bands[-1].saturation


def classify_instant(snap: AudioSnapshot, current_genre: str = "Sessiz") -> str:
    """Anlık ses özelliklerinden histerezis destekli tür/atmosfer tahmini üretir."""
    if snap.rms < SILENCE_RMS:
        return "Sessiz"

    # Aktif türde kalma eşiklerini esneterek sınır bölgelerde gidip gelmeyi önle
    edm_bass_thr = 0.46 if current_genre == "Elektronik / EDM" else 0.58
    edm_bpm_thr = 112.0 if current_genre == "Elektronik / EDM" else 118.0
    if snap.bass_ratio > edm_bass_thr and snap.bpm >= edm_bpm_thr:
        return "Elektronik / EDM"

    rock_cent_thr = 2650.0 if current_genre == "Rock / Metal" else 3100.0
    rock_bass_cap = 0.56 if current_genre == "Rock / Metal" else 0.50
    if snap.centroid > rock_cent_thr and snap.bass_ratio < rock_bass_cap and snap.rms > 0.08:
        return "Rock / Metal"

    calm_bpm_thr = 98.0 if current_genre == "Sakin / Klasik / Lo-fi" else 92.0
    calm_cent_thr = 2050.0 if current_genre == "Sakin / Klasik / Lo-fi" else 1850.0
    if 0 < snap.bpm < calm_bpm_thr and snap.centroid < calm_cent_thr:
        return "Sakin / Klasik / Lo-fi"

    hiphop_bass_thr = 0.44 if current_genre == "Hip-hop / Bass" else 0.52
    if snap.bass_ratio > hiphop_bass_thr:
        return "Hip-hop / Bass"

    return "Pop / Dans"


class GenreStabilizer:
    """Sınır değerlerde tür/palet sıçramalarını engelleyen histerezis filtresi."""

    def __init__(
        self,
        window_sec: float,
        hold_sec: float,
        silence_delay_sec: float = 1.5,
        majority_ratio: float = 0.70,
    ) -> None:
        self.window_sec = window_sec
        self.hold_sec = hold_sec
        self.silence_delay_sec = silence_delay_sec
        self.majority_ratio = majority_ratio
        self._votes: deque[tuple[float, str]] = deque()
        self._current: str = "Sessiz"
        self._last_change: float = 0.0
        self._quiet_since: Optional[float] = None

    @property
    def current(self) -> str:
        return self._current

    def update(self, raw_genre: str, now: float) -> str:
        if raw_genre == "Sessiz":
            if self._quiet_since is None:
                self._quiet_since = now
            if now - self._quiet_since >= self.silence_delay_sec:
                self._current = "Sessiz"
                self._votes.clear()
                self._last_change = now
            return self._current

        self._quiet_since = None

        # Sessiz durumdan ilk müzik algılandığında gecikmeden aktif türe geç
        if self._current == "Sessiz":
            self._current = raw_genre
            self._last_change = now
            self._votes.clear()
            self._votes.append((now, raw_genre))
            return self._current

        self._votes.append((now, raw_genre))
        cutoff = now - self.window_sec
        while self._votes and self._votes[0][0] < cutoff:
            self._votes.popleft()

        if now - self._last_change < self.hold_sec or len(self._votes) < 8:
            return self._current

        counts = Counter(genre for _, genre in self._votes)
        top_genre, top_count = counts.most_common(1)[0]
        if top_genre != self._current and (top_count / len(self._votes)) >= self.majority_ratio:
            self._current = top_genre
            self._last_change = now

        return self._current


class FrequencyColorMapper:
    """Ses frekansını (Hz) sürekli geçişli veya ayrık bantlı ampul rengine eşler."""

    def __init__(
        self,
        bands: Sequence[FreqColorBand],
        mode: ModeConfig,
        *,
        color_mode: str = "hz",
        silence_delay_sec: float = 1.5,
    ) -> None:
        self.bands = tuple(bands)
        self.mode = mode
        self.color_mode = color_mode
        self.silence_delay_sec = silence_delay_sec

        self._smooth_log_hz: Optional[float] = None
        self._current_band_idx: int = -1
        self._last_band_change: float = 0.0
        self._last_t: Optional[float] = None
        self._quiet_since: Optional[float] = None
        self._last_output: tuple[int, int, str, float, bool] = (
            SILENCE_COLOR[0],
            SILENCE_COLOR[1],
            "Sessiz",
            0.0,
            True,
        )

    def update(self, snap: AudioSnapshot, now: float) -> tuple[int, int, str, float, bool]:
        """Dönüş: (hue, sat, etiket, görüntülenen_hz, sessiz_mi)."""
        dt = 0.05 if self._last_t is None else max(0.001, min(1.0, now - self._last_t))
        self._last_t = now

        if snap.rms < SILENCE_RMS or snap.dominant_hz <= 0.0:
            if self._quiet_since is None:
                self._quiet_since = now
            if now - self._quiet_since >= self.silence_delay_sec:
                self._smooth_log_hz = None
                self._current_band_idx = -1
                self._last_output = (
                    SILENCE_COLOR[0],
                    SILENCE_COLOR[1],
                    "Sessiz",
                    0.0,
                    True,
                )
            return self._last_output

        self._quiet_since = None

        if self.color_mode == "hz-band":
            target_idx = (
                snap.band_index
                if 0 <= snap.band_index < len(self.bands)
                else find_band_index(self.bands, snap.dominant_hz)
            )
            if self._current_band_idx < 0:
                self._current_band_idx = target_idx
                self._last_band_change = now
            elif target_idx != self._current_band_idx:
                # Saf ton değişimlerinde anında, geniş bant müzikte bekleme süresi dolunca geç
                if snap.tonality >= 0.75 or (now - self._last_band_change) >= self.mode.band_hold_sec:
                    self._current_band_idx = target_idx
                    self._last_band_change = now

            band = self.bands[self._current_band_idx]
            hue = normalize_hue(band.hue)
            sat = clamp_int(band.saturation * self.mode.sat_scale, 1, 100)
            label = f"{band.name} ({band.color_name})" if band.color_name else band.name
            self._last_output = (hue, sat, label, snap.dominant_hz, False)
            return self._last_output

        # Sürekli Hz -> Renk modu ("hz")
        target_log_hz = math.log2(max(1.0, snap.dominant_hz))
        if self._smooth_log_hz is None:
            self._smooth_log_hz = target_log_hz
        else:
            tau = self.mode.hz_smooth_tau * (0.45 if snap.tonality >= 0.75 else 1.0)
            alpha = 1.0 - math.exp(-dt / max(0.015, tau))
            self._smooth_log_hz += (target_log_hz - self._smooth_log_hz) * alpha

        display_hz = 2.0 ** self._smooth_log_hz
        raw_hue, raw_sat = interpolate_hz_color(self.bands, display_hz)
        hue = normalize_hue(raw_hue)
        sat = clamp_int(raw_sat * self.mode.sat_scale, 1, 100)

        band_idx = find_band_index(self.bands, display_hz)
        band = self.bands[band_idx]
        label = f"{band.name} ({band.color_name})" if band.color_name else band.name
        self._last_output = (hue, sat, label, display_hz, False)
        return self._last_output


class BrightnessEnvelope:
    """Attack-release zarfı ve otomatik kazanç kontrolüyle akıcı parlaklık hesabı."""

    def __init__(self, mode: ModeConfig, min_bri: int, max_bri: int) -> None:
        self.mode = mode
        self.min_bri = min_bri
        self.max_bri = max_bri
        self._peak = 0.05
        self._base_bri = float(min_bri)
        self._flash = 0.0
        self._last_t: Optional[float] = None
        self.last_level: float = 0.0

    def compute(self, rms: float, genre: str, beat_triggered: bool, now: float) -> int:
        dt = 0.05 if self._last_t is None else max(0.001, min(1.0, now - self._last_t))
        self._last_t = now

        if genre == "Sessiz":
            # Sessiz modda ampulü yumuşakça minimum bekleme parlaklığına indir
            target = float(self.min_bri)
            alpha = 1.0 - math.exp(-dt / 0.6)
            self._base_bri += (target - self._base_bri) * alpha
            self._flash *= math.exp(-dt / 0.25)
            self.last_level *= math.exp(-dt / 0.25)
            return clamp_int(self._base_bri + self._flash, self.min_bri, self.max_bri)

        # Yavaş sönen tepe takibi (otomatik ses seviyesi uyarlama)
        peak_decay = math.exp(-dt / 12.0)
        self._peak = max(self._peak * peak_decay, rms, 0.025)
        level = min(rms / self._peak, 1.0)
        self.last_level = level

        span = max(1, self.max_bri - self.min_bri)
        target_base = self.min_bri + (span * 0.65) * (level ** 0.85)
        self._base_bri += (target_base - self._base_bri) * self.mode.bri_smoothing

        if beat_triggered:
            self._flash = max(self._flash, self.mode.beat_boost)
        else:
            self._flash *= math.exp(-dt / self.mode.release_tau)

        return clamp_int(self._base_bri + self._flash, self.min_bri, self.max_bri)


@dataclass(frozen=True)
class BlockAnalysis:
    """Bir ses bloğundan çıkarılan ritim ve frekans (Hz) özellikleri."""

    rms: float
    centroid: float
    bass_ratio: float
    beat_detected: bool
    bpm: float
    dominant_hz: float
    peak_hz: float
    tonality: float
    band_index: int
    band_name: str


class AudioBeatProcessor:
    """Ham ses bloklarından yüksek çözünürlüklü Hz, çok bantlı vuruş ve BPM çıkarır."""

    def __init__(
        self,
        mode: ModeConfig,
        sample_rate: int = SAMPLE_RATE,
        block_size: int = BLOCK_SIZE,
        freq_bands: Sequence[FreqColorBand] = DEFAULT_FREQ_BANDS,
        freq_fft_size: int = FREQ_FFT_SIZE,
        spectral_tilt: float = SPECTRAL_TILT_EXPONENT,
    ) -> None:
        self.mode = mode
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.freq_bands = tuple(freq_bands)
        self.freq_fft_size = max(block_size, freq_fft_size)
        self.spectral_tilt = max(0.0, float(spectral_tilt))

        # Hızlı vuruş (onset) analizi için kısa FFT
        self.freqs = np.fft.rfftfreq(block_size, 1.0 / sample_rate)
        self.window = np.hanning(block_size)

        # Vuruş algılama bant maskeleri
        self.sub_bass_mask = (self.freqs >= 20) & (self.freqs < 150)
        self.low_mid_mask = (self.freqs >= 150) & (self.freqs < 400)
        self.high_mask = (self.freqs >= 400) & (self.freqs < 4000)

        # Yüksek çözünürlüklü frekans (Hz) analizi için kayan halka tampon
        self.hires_freqs = np.fft.rfftfreq(self.freq_fft_size, 1.0 / sample_rate)
        self.hires_window = np.hanning(self.freq_fft_size)
        self.freq_ring = np.zeros(self.freq_fft_size, dtype=np.float64)
        self.prev_hires_power = np.zeros(len(self.hires_freqs), dtype=np.float64)

        max_audible = min(16000.0, sample_rate / 2.0)
        self.full_audible_mask = (self.hires_freqs >= 20.0) & (self.hires_freqs <= max_audible)
        self.full_audible_indices = np.flatnonzero(self.full_audible_mask)

        # Her Hz renk bandı için FFT maskesi, oktav genişliği ve müzikal eğim katsayısı
        self.band_masks: list[np.ndarray] = []
        self.band_octaves: list[float] = []
        self.band_tilts: list[float] = []
        for idx, band in enumerate(self.freq_bands):
            if idx == len(self.freq_bands) - 1:
                mask = (self.hires_freqs >= band.min_hz) & (self.hires_freqs <= band.max_hz)
            else:
                mask = (self.hires_freqs >= band.min_hz) & (self.hires_freqs < band.max_hz)
            if not np.any(mask):
                nearest = int(np.argmin(np.abs(self.hires_freqs - band.center_hz)))
                mask = np.zeros(len(self.hires_freqs), dtype=bool)
                mask[nearest] = True
            self.band_masks.append(mask)
            self.band_octaves.append(band.octaves)
            self.band_tilts.append((band.center_hz / 500.0) ** self.spectral_tilt)

        self.prev_mag = np.zeros(len(self.freqs), dtype=np.float64)

        blocks_per_sec = sample_rate / block_size
        self.flux_hist: deque[float] = deque(maxlen=max(20, int(blocks_per_sec * 1.1)))
        self.beat_times: deque[float] = deque(maxlen=14)
        self.short_rms_hist: deque[float] = deque(maxlen=8)
        self.cent_hist: deque[float] = deque(maxlen=max(40, int(blocks_per_sec * 4.5)))
        self.bass_hist: deque[float] = deque(maxlen=max(40, int(blocks_per_sec * 4.5)))

        self.last_beat = 0.0
        self.bpm = 0.0
        self._last_band_idx: int = -1
        self._in_tonal_mode: bool = False

    def _analyze_dominant_hz(self, centered_samples: np.ndarray, rms: float) -> tuple[float, float, float, int, str]:
        """Kayan yüksek çözünürlüklü FFT'den baskın Hz, tepe Hz, tonalite ve aktif bandı hesaplar."""
        n = len(centered_samples)
        if n >= self.freq_fft_size:
            self.freq_ring[:] = centered_samples[-self.freq_fft_size :]
        elif n > 0:
            self.freq_ring[:-n] = self.freq_ring[n:]
            self.freq_ring[-n:] = centered_samples

        hires_mag = np.abs(np.fft.rfft(self.freq_ring * self.hires_window))
        hires_power = hires_mag ** 2
        pos_power_diff = np.maximum(hires_power - self.prev_hires_power, 0.0)
        self.prev_hires_power = hires_power

        if rms < SILENCE_RMS * 0.85 or not self.freq_bands or self.full_audible_indices.size == 0:
            self._last_band_idx = -1
            self._in_tonal_mode = False
            return 0.0, 0.0, 0.0, -1, "Sessiz"

        # 1) Parabolik enterpolasyon ile en güçlü FFT tepe frekansını (Hz) hassas ölç
        audible_powers = hires_power[self.full_audible_indices]
        local_argmax = int(np.argmax(audible_powers))
        peak_idx = int(self.full_audible_indices[local_argmax])

        delta = 0.0
        if 0 < peak_idx < len(hires_mag) - 1:
            y0 = math.log(float(hires_mag[peak_idx - 1]) + 1e-12)
            y1 = math.log(float(hires_mag[peak_idx]) + 1e-12)
            y2 = math.log(float(hires_mag[peak_idx + 1]) + 1e-12)
            denom = y0 - 2.0 * y1 + y2
            if y1 >= y0 and y1 >= y2 and denom < -1e-12:
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))

        peak_hz = (peak_idx + delta) * (self.sample_rate / self.freq_fft_size)

        # Hanning ana lobu (~±2 bin) içindeki güç oranı: saf ton/ıslık/solo notada çok yüksek
        lo_bin = max(1, peak_idx - 2)
        hi_bin = min(len(hires_power), peak_idx + 3)
        peak_local_power = float(hires_power[lo_bin:hi_bin].sum())
        audible_total_power = float(audible_powers.sum())
        tonality = min(1.0, peak_local_power / max(audible_total_power, peak_local_power, 1e-12))

        # Sınırda titreşimi önlemek için saf ton modu histerezisi
        # (Düşük Hz'de ±2 bin geniş bir oktav kapladığından yüksek eşik kullanılır)
        if self._in_tonal_mode:
            if tonality < 0.65:
                self._in_tonal_mode = False
        elif tonality >= 0.78:
            self._in_tonal_mode = True

        min_band_hz = self.freq_bands[0].min_hz
        max_band_hz = self.freq_bands[-1].max_hz

        if self._in_tonal_mode:
            dominant_hz = max(min_band_hz, min(max_band_hz, peak_hz))
            band_idx = find_band_index(self.freq_bands, dominant_hz)
            self._last_band_idx = band_idx
            return dominant_hz, peak_hz, tonality, band_idx, self.freq_bands[band_idx].name

        # 2) Geniş bant müzikte oktav-normalize + eğim dengeli bant skoru
        effective_power = hires_power + 0.35 * pos_power_diff
        scores = [
            (float(effective_power[mask].sum()) / octaves) * tilt
            for mask, octaves, tilt in zip(self.band_masks, self.band_octaves, self.band_tilts)
        ]

        if max(scores) <= 1e-12:
            dominant_hz = max(min_band_hz, min(max_band_hz, peak_hz))
            band_idx = find_band_index(self.freq_bands, dominant_hz)
            self._last_band_idx = band_idx
            return dominant_hz, peak_hz, tonality, band_idx, self.freq_bands[band_idx].name

        # Aktif banda hafif histerezis önceliği vererek yakın enerjili bantlarda titremeyi engelle
        weighted_scores = list(scores)
        if 0 <= self._last_band_idx < len(weighted_scores):
            weighted_scores[self._last_band_idx] *= self.mode.band_hysteresis

        win_idx = int(np.argmax(weighted_scores))
        self._last_band_idx = win_idx

        # Kazanan bandın kendi içindeki log-frekans ağırlık merkezini hesapla
        win_mask = self.band_masks[win_idx]
        win_freqs = self.hires_freqs[win_mask]
        win_pow = effective_power[win_mask]
        win_pow_sum = float(win_pow.sum())
        if win_pow_sum > 1e-12:
            log_center = float(np.sum(np.log2(np.maximum(win_freqs, 1.0)) * win_pow) / win_pow_sum)
            dominant_hz = 2.0 ** log_center
        else:
            dominant_hz = self.freq_bands[win_idx].center_hz

        return dominant_hz, peak_hz, tonality, win_idx, self.freq_bands[win_idx].name

    def process_block(self, mono_samples: np.ndarray, now: float) -> BlockAnalysis:
        """Bir ses bloğunu işler ve ritim + Hz analiz sonucunu döndürür."""
        samples = np.asarray(mono_samples, dtype=np.float64)
        centered = samples - float(np.mean(samples)) if samples.size > 0 else samples
        rms = float(np.sqrt(np.mean(centered ** 2))) if centered.size > 0 else 0.0
        mag = np.abs(np.fft.rfft(centered * self.window))

        diff = np.maximum(mag - self.prev_mag, 0.0)
        self.prev_mag = mag

        # Bas/kick odaklı ağırlıklı spektral akış
        sub_flux = float(diff[self.sub_bass_mask].sum())
        mid_flux = float(diff[self.low_mid_mask].sum())
        high_flux = float(diff[self.high_mask].sum())
        weighted_flux = 0.65 * sub_flux + 0.25 * mid_flux + 0.10 * high_flux

        power = mag ** 2
        total_power = float(power.sum()) + 1e-9
        bass_ratio = float(power[self.sub_bass_mask].sum()) / total_power
        centroid = float((self.freqs * mag).sum() / (float(mag.sum()) + 1e-9))

        beat_detected = False
        if len(self.flux_hist) >= 20:
            mean_flux = float(np.mean(self.flux_hist))
            std_flux = float(np.std(self.flux_hist))
            threshold = mean_flux + self.mode.beat_sensitivity * std_flux
            if (
                weighted_flux > threshold
                and weighted_flux > 1e-4
                and rms > SILENCE_RMS * 0.85
                and (now - self.last_beat) > self.mode.min_beat_gap
            ):
                beat_detected = True
                self.last_beat = now
                self.beat_times.append(now)
                if len(self.beat_times) >= 5:
                    intervals = np.diff(list(self.beat_times))
                    med = float(np.median(intervals))
                    if med > 0:
                        bpm = 60.0 / med
                        while bpm < 70.0:
                            bpm *= 2.0
                        while bpm > 180.0:
                            bpm /= 2.0
                        self.bpm = bpm

        self.flux_hist.append(weighted_flux)

        # Uzun süre sessizlik veya vuruş yoksa BPM geçmişini temizle
        if (self.last_beat > 0 and now - self.last_beat > SILENCE_RESET_SEC) or rms < SILENCE_RMS * 0.5:
            if self.bpm != 0.0 and (now - self.last_beat > SILENCE_RESET_SEC):
                self.bpm = 0.0
                self.beat_times.clear()

        dominant_hz, peak_hz, tonality, band_idx, band_name = self._analyze_dominant_hz(centered, rms)

        self.short_rms_hist.append(rms)
        self.cent_hist.append(centroid)
        self.bass_hist.append(bass_ratio)

        smooth_rms = float(np.mean(self.short_rms_hist))
        smooth_cent = float(np.mean(self.cent_hist))
        smooth_bass = float(np.mean(self.bass_hist))
        return BlockAnalysis(
            rms=smooth_rms,
            centroid=smooth_cent,
            bass_ratio=smooth_bass,
            beat_detected=beat_detected,
            bpm=self.bpm,
            dominant_hz=dominant_hz,
            peak_hz=peak_hz,
            tonality=tonality,
            band_index=band_idx,
            band_name=band_name,
        )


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
    shared_state: SharedAudioState,
    mode: ModeConfig,
    stop_event: threading.Event,
    loop: asyncio.AbstractEventLoop,
    beat_event: asyncio.Event,
    device_query: Optional[str],
    freq_bands: Sequence[FreqColorBand] = DEFAULT_FREQ_BANDS,
    spectral_tilt: float = SPECTRAL_TILT_EXPONENT,
) -> None:
    """Ses yakalama ve özellik çıkarma iş parçacığı (otomatik kurtarmalı)."""
    processor = AudioBeatProcessor(
        mode=mode,
        freq_bands=freq_bands,
        spectral_tilt=spectral_tilt,
    )
    prev_band_idx = -1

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
                        rms=res.rms,
                        centroid=res.centroid,
                        bass_ratio=res.bass_ratio,
                        dominant_hz=res.dominant_hz,
                        peak_hz=res.peak_hz,
                        tonality=res.tonality,
                        band_index=res.band_index,
                        band_name=res.band_name,
                        beat_detected=res.beat_detected,
                        beat_time=now if res.beat_detected else 0.0,
                        bpm=res.bpm,
                    )
                    band_changed = res.band_index != prev_band_idx
                    prev_band_idx = res.band_index
                    if res.beat_detected or band_changed:
                        loop.call_soon_threadsafe(beat_event.set)
        except Exception as exc:
            shared_state.set_error(f"Ses hatası: {exc}")
            stop_event.wait(1.5)


class TapoBulbController:
    """Tapo L530E için yeniden bağlanma, deadband ve durum geri yükleme yöneticisi."""

    def __init__(
        self,
        email: str,
        password: str,
        ip: str,
        *,
        bri_deadband: int,
        hue_deadband: int,
        command_timeout: float = 2.0,
        dry_run: bool = False,
    ) -> None:
        self.email = email
        self.password = password
        self.ip = ip
        self.bri_deadband = bri_deadband
        self.hue_deadband = hue_deadband
        self.command_timeout = command_timeout
        self.dry_run = dry_run

        self.bulb = None
        self.initial_state: Optional[BulbInitialState] = None
        self._use_fluent_api: Optional[bool] = None
        self._last_sent: Optional[tuple[int, int, int]] = None
        self._last_send_time: float = 0.0
        self._consecutive_failures: int = 0
        self._backoff_until: float = 0.0
        self.status_text: str = "TEST" if dry_run else "BAĞLANIYOR"

    async def connect(self) -> None:
        if self.dry_run:
            self.status_text = "TEST MODU"
            return
        if ApiClient is None:
            raise RuntimeError("`tapo` paketi yüklü değil. Kurulum: pip install tapo")

        client = ApiClient(self.email, self.password)
        self.bulb = await asyncio.wait_for(client.l530(self.ip), timeout=6.0)
        self._use_fluent_api = hasattr(self.bulb, "set")
        self._consecutive_failures = 0
        self.status_text = "BAĞLI"

    async def capture_initial_state(self) -> None:
        if self.dry_run or self.bulb is None:
            return
        try:
            info = await asyncio.wait_for(self.bulb.get_device_info(), timeout=4.0)
            self.initial_state = BulbInitialState(
                device_on=bool(getattr(info, "device_on", True)),
                brightness=int(getattr(info, "brightness", 100) or 100),
                hue=getattr(info, "hue", None),
                saturation=getattr(info, "saturation", None),
                color_temp=getattr(info, "color_temp", None),
            )
        except Exception:
            self.initial_state = None

    async def turn_on(self) -> None:
        if self.dry_run or self.bulb is None:
            return
        await asyncio.wait_for(self.bulb.on(), timeout=4.0)

    def should_send(self, hue: int, sat: int, bri: int, now: float, force: bool = False) -> bool:
        if force or self._last_sent is None:
            return True
        # Uzun süre sessiz/sabit kalsa bile 20 sn'de bir oturumu canlı tut
        if now - self._last_send_time > 20.0:
            return True

        prev_h, prev_s, prev_b = self._last_sent
        return (
            circular_hue_diff(hue, prev_h) >= self.hue_deadband
            or abs(sat - prev_s) >= 4
            or abs(bri - prev_b) >= self.bri_deadband
        )

    async def _send_raw(self, hue: int, sat: int, bri: int) -> None:
        assert self.bulb is not None
        if self._use_fluent_api:
            try:
                await asyncio.wait_for(
                    self.bulb.set().on().brightness(bri).hue_saturation(hue, sat).send(self.bulb),
                    timeout=self.command_timeout,
                )
                return
            except AttributeError:
                self._use_fluent_api = False

        await asyncio.wait_for(self.bulb.set_brightness(bri), timeout=self.command_timeout)
        await asyncio.wait_for(self.bulb.set_hue_saturation(hue, sat), timeout=self.command_timeout)

    async def apply_color(self, hue: int, sat: int, bri: int, now: float, force: bool = False) -> bool:
        hue = normalize_hue(hue)
        sat = clamp_int(sat, 1, 100)
        bri = clamp_int(bri, 1, 100)

        if not self.should_send(hue, sat, bri, now, force=force):
            return False

        if self.dry_run:
            self._last_sent = (hue, sat, bri)
            self._last_send_time = now
            return True

        if now < self._backoff_until:
            return False

        try:
            if self.bulb is None:
                await self.connect()
            await self._send_raw(hue, sat, bri)
            self._last_sent = (hue, sat, bri)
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
        """Oturum yenileme veya yeniden bağlanma dener."""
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
        if self.dry_run or self.bulb is None or self.initial_state is None:
            return
        st = self.initial_state
        try:
            if not st.device_on:
                await asyncio.wait_for(self.bulb.off(), timeout=4.0)
                return

            if st.color_temp and st.color_temp > 0:
                if self._use_fluent_api:
                    await asyncio.wait_for(
                        self.bulb.set().on().brightness(st.brightness).color_temperature(st.color_temp).send(self.bulb),
                        timeout=4.0,
                    )
                else:
                    await asyncio.wait_for(self.bulb.set_brightness(st.brightness), timeout=4.0)
                    await asyncio.wait_for(self.bulb.set_color_temperature(st.color_temp), timeout=4.0)
            elif st.hue is not None and st.saturation is not None:
                await self._send_raw(normalize_hue(st.hue), clamp_int(st.saturation, 1, 100), clamp_int(st.brightness, 1, 100))
            else:
                await asyncio.wait_for(self.bulb.set_brightness(st.brightness), timeout=4.0)
        except Exception:
            pass


def format_status_line(
    *,
    mode_name: str,
    label: str,
    snap: AudioSnapshot,
    level: float,
    hue: int,
    sat: int,
    bri: int,
    beat_pulse: bool,
    conn_status: str,
    color_mode: str = "hz",
    display_hz: float = 0.0,
) -> str:
    """Tek satırda canlı güncellenen terminal durum göstergesini biçimlendirir."""
    bar_width = 10
    filled = clamp_int(max(0.0, min(level, 1.0)) * bar_width, 0, bar_width)
    vu_bar = "█" * filled + "░" * (bar_width - filled)
    pulse = "●" if beat_pulse else "○"
    bpm_str = f"{snap.bpm:3.0f}" if snap.bpm > 0 else " --"

    if color_mode == "genre":
        metric = f"Bas:{snap.bass_ratio:4.2f}"
        label_col = f"{label:<23}"
    else:
        hz_val = display_hz if display_hz > 0.0 else snap.dominant_hz
        hz_str = f"{hz_val:5.0f}Hz" if hz_val > 0.0 else "   --Hz"
        metric = f"Frek:{hz_str}"
        label_col = f"{label:<21}"

    status = (
        f"{pulse} [{mode_name:<7}] {label_col} | "
        f"{metric} | BPM:{bpm_str} | Ses:[{vu_bar}] | "
        f"H:{hue:3d} S:{sat:3d}% B:{bri:3d}% | {conn_status}"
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
        description="Tapo L530E ampulü bilgisayar sesinin frekansına (Hz) ve ritmine senkronize eder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Özel Hz -> Renk örnekleri:\n"
            "  --hz-map \"20-120:red,120-400:orange,400-1500:green,1500-5000:blue,5000-16000:purple\"\n"
            "  --hz-map \"60:red,440:green,2000:blue,8000:purple\"\n"
            "  --hz-map \"20-150:#ff0000:Sub,150-800:120@90:Mid,800-8000:cyan:Tiz\""
        ),
    )
    parser.add_argument("--ip", help="Tapo ampul IP adresi (TAPO_IP ortam değişkenini ezer)")
    parser.add_argument(
        "--mode",
        choices=list(MODES.keys()),
        default="dengeli",
        help="Işık tepki yoğunluğu modu (varsayılan: dengeli)",
    )
    parser.add_argument(
        "--color-mode",
        choices=["hz", "hz-band", "genre"],
        default="hz",
        help="Renk seçimi modu: 'hz' sürekli Hz geçişi (varsayılan), 'hz-band' ayrık Hz bandı, 'genre' müzik türü paleti",
    )
    parser.add_argument(
        "--hz-map",
        help="Özel Hz -> renk haritası (örn. '20-120:red,120-500:green,500-4000:blue' veya '60:red,440:green,2000:blue')",
    )
    parser.add_argument(
        "--hz-tilt",
        type=float,
        default=SPECTRAL_TILT_EXPONENT,
        help=f"Geniş bant müzikte tiz/bas dengeleme eğimi (0.0-1.5, varsayılan: {SPECTRAL_TILT_EXPONENT})",
    )
    parser.add_argument("--min-bri", type=int, help="Minimum parlaklık (1-100)")
    parser.add_argument("--max-bri", type=int, help="Maksimum parlaklık (1-100)")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.12,
        help="Ampule minimum komut gönderme aralığı, saniye (varsayılan: 0.12)",
    )
    parser.add_argument("--device", help="Dinlenecek ses çıkış aygıtı adı (kısmi eşleşme destekler)")
    parser.add_argument("--list-devices", action="store_true", help="Ses çıkış aygıtlarını listele ve çık")
    parser.add_argument("--no-restore", action="store_true", help="Çıkışta ampulü ilk durumuna döndürme")
    parser.add_argument("--env-file", type=Path, help="Özel .env dosya yolu")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Ampule bağlanmadan yalnızca ses analizini ve durum çubuğunu test et",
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
            "(Ampul olmadan denemek için: python tapo_sync_py.py --dry-run)",
            file=sys.stderr,
        )
        sys.exit(2)

    return email, password, ip


async def run_app(args: argparse.Namespace) -> None:
    mode = MODES[args.mode]
    min_bri = clamp_int(args.min_bri if args.min_bri is not None else mode.min_bri_default, 1, 100)
    max_bri = clamp_int(args.max_bri if args.max_bri is not None else mode.max_bri_default, min_bri, 100)
    min_interval = max(0.06, float(args.interval))
    spectral_tilt = max(0.0, min(1.5, float(args.hz_tilt)))

    try:
        freq_bands = parse_hz_map(args.hz_map) if args.hz_map else DEFAULT_FREQ_BANDS
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc

    email, password, ip = resolve_credentials(args)

    # Ses aygıtını önceden doğrula
    _, speaker_name = select_loopback_mic(args.device)

    controller = TapoBulbController(
        email,
        password,
        ip,
        bri_deadband=mode.bri_deadband,
        hue_deadband=mode.hue_deadband,
        dry_run=args.dry_run,
    )

    if not args.dry_run:
        print(f"Tapo L530E bağlantısı kuruluyor ({ip})...")
    await controller.connect()
    if not args.no_restore:
        await controller.capture_initial_state()
    await controller.turn_on()

    loop = asyncio.get_running_loop()
    shared_state = SharedAudioState()
    stop_event = threading.Event()
    beat_event = asyncio.Event()

    worker = threading.Thread(
        target=audio_worker,
        args=(shared_state, mode, stop_event, loop, beat_event, args.device, freq_bands, spectral_tilt),
        daemon=True,
        name="audio-worker",
    )
    worker.start()

    stabilizer = GenreStabilizer(window_sec=mode.genre_window_sec, hold_sec=mode.genre_hold_sec)
    freq_mapper = FrequencyColorMapper(bands=freq_bands, mode=mode, color_mode=args.color_mode)
    envelope = BrightnessEnvelope(mode=mode, min_bri=min_bri, max_bri=max_bri)

    last_beat_seen = 0
    color_index = 0
    last_command_at = 0.0

    print(
        f"Ses kaynağı: {speaker_name} | Mod: {mode.name} | Renk: {args.color_mode} | "
        f"Parlaklık: {min_bri}-{max_bri}%"
    )
    if args.color_mode != "genre":
        print(format_hz_map_table(freq_bands, args.color_mode))
    print("Senkronizasyon aktif. Durdurmak için Ctrl+C...\n")

    try:
        while True:
            # Yeni vuruş veya frekans bandı değişimi geldiğinde anında uyan, yoksa periyodik yenile
            try:
                await asyncio.wait_for(beat_event.wait(), timeout=min_interval)
                beat_event.clear()
            except asyncio.TimeoutError:
                pass

            # Ampulü aşırı istekten korumak için minimum gönderim aralığını koru
            now = time.monotonic()
            elapsed = now - last_command_at
            if elapsed < min_interval:
                await asyncio.sleep(min_interval - elapsed)
                now = time.monotonic()

            snap = shared_state.snapshot()

            beat_triggered = snap.beats != last_beat_seen
            if beat_triggered:
                delta_beats = snap.beats - last_beat_seen
                last_beat_seen = snap.beats
                color_index += delta_beats

            if args.color_mode == "genre":
                raw_genre = classify_instant(snap, stabilizer.current)
                label = stabilizer.update(raw_genre, now)
                palette = PALETTES[label]
                base_hue, base_sat = palette[color_index % len(palette)]
                hue = normalize_hue(base_hue)
                sat = clamp_int(base_sat * mode.sat_scale, 1, 100)
                display_hz = snap.dominant_hz
                env_state = label
            else:
                hue, sat, label, display_hz, is_silent = freq_mapper.update(snap, now)
                env_state = "Sessiz" if is_silent else label

            bri = envelope.compute(snap.rms, env_state, beat_triggered, now)

            sent = await controller.apply_color(hue, sat, bri, now, force=beat_triggered)
            if sent:
                last_command_at = now

            beat_pulse = (now - snap.last_beat) < 0.18 if snap.last_beat > 0 else False
            line = format_status_line(
                mode_name=mode.name,
                label=label,
                snap=snap,
                level=envelope.last_level,
                hue=hue,
                sat=sat,
                bri=bri,
                beat_pulse=beat_pulse,
                conn_status=controller.status_text,
                color_mode=args.color_mode,
                display_hz=display_hz,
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
            print("Ampul önceki durumuna geri yükleniyor...")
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