# Tapo L530E Sync

Real-time audio-reactive lighting synchronization for **TP-Link Tapo L530E** smart bulbs. Captures your computer's system audio (loopback) and drives the bulb over your local network with live frequency-to-color mapping, beat detection, or bass-only brightness control.

## Scripts

| Script | What it does |
| --- | --- |
| [`tapo_sync_py.py`](./tapo_sync_py.py) | Full **frequency (Hz) + beat sync**: changes both **color** (by dominant Hz, discrete Hz bands, or detected music mood/genre) and **brightness** (attack–release beat envelope). |
| [`tapo_bass_brightness.py`](./tapo_bass_brightness.py) | **Bass-only brightness sync**: filters out mids/highs and modulates **only brightness** (`set_brightness`) from bass energy (default `20–180 Hz`), leaving your bulb's current color or color temperature untouched. |

## Features

- **System audio loopback capture** via `soundcard` (no virtual audio cable needed on Windows WASAPI).
- **High-resolution FFT analysis**:
  - `tapo_sync_py.py`: 4096-sample sliding FFT (~10.8 Hz resolution) with parabolic peak estimation, spectral tilt balancing, and multi-band beat/BPM detection.
  - `tapo_bass_brightness.py`: 2048-sample sliding FFT (~21.5 Hz resolution) with Parseval-calibrated bass RMS and bass-band kick detection.
- **Custom Hz → Color mapping** (`--hz-map`) supporting ranges, anchor frequencies, English/Turkish color names, HEX codes, and `hue@saturation` syntax.
- **Three reactivity presets** (`--mode`): `sakin` (calm), `dengeli` (balanced), and `parti` (party).
- **Resilient bulb control**: deadband command filtering, automatic session refresh/reconnection with exponential backoff, and automatic state restoration on exit (`Ctrl+C`).
- **Dry-run mode** (`--dry-run`) to preview live audio levels, detected BPM/Hz, and brightness in the terminal without connecting to a bulb.

## Requirements

- Python 3.9+
- A TP-Link **Tapo L530E** bulb on the same local network (with **Third-Party Compatibility** enabled in the Tapo mobile app)
- Python packages:
  ```bash
  pip install tapo soundcard numpy
  ```

## Configuration

Copy [`.env.example`](./.env.example) to `.env` in the project root (ignored by Git via `.gitignore`) and fill in your values, or set them as environment variables:

```bash
cp .env.example .env
```

```env
TAPO_EMAIL=your-email@example.com
TAPO_PASSWORD=your-tapo-password
TAPO_IP=192.168.1.xxx
```

> Existing environment variables take precedence over `.env`. You can also pass `--ip <address>` or `--env-file <path>` on the command line.

## Usage

### 1. Frequency & Beat Color Sync (`tapo_sync_py.py`)

```bash
# Default: continuous Hz -> color transitions, balanced mode
python tapo_sync_py.py

# Discrete frequency bands instead of continuous blending
python tapo_sync_py.py --color-mode hz-band

# Classic music genre/mood palette mode
python tapo_sync_py.py --color-mode genre

# Party preset with custom brightness range
python tapo_sync_py.py --mode parti --min-bri 25 --max-bri 100

# Custom Hz -> color ranges or anchor points
python tapo_sync_py.py --hz-map "20-120:red,120-400:orange,400-1500:green,1500-5000:blue,5000-16000:purple"
python tapo_sync_py.py --hz-map "60:red,440:green,2000:blue,8000:purple"
python tapo_sync_py.py --hz-map "20-150:#ff0000:Sub,150-800:120@90:Mid,800-8000:cyan:High"

# Test audio analysis without connecting to the bulb
python tapo_sync_py.py --dry-run
```

#### Default Hz → Color Map

| Frequency Range | Band | Color | Hue / Sat |
| --- | --- | --- | --- |
| `20 – 80 Hz` | Sub-Bas | Red | `360°` / `100%` |
| `80 – 250 Hz` | Bas | Orange | `25°` / `100%` |
| `250 – 500 Hz` | Alt-Mid | Yellow | `55°` / `100%` |
| `500 – 1500 Hz` | Mid | Green | `120°` / `100%` |
| `1500 – 4000 Hz` | Üst-Mid | Cyan | `185°` / `100%` |
| `4000 – 8000 Hz` | Tiz | Blue | `235°` / `100%` |
| `8000 – 16000 Hz` | Parlaklık | Purple | `285°` / `100%` |

### 2. Bass-Only Brightness Sync (`tapo_bass_brightness.py`)

```bash
# Default: balanced bass brightness (20–180 Hz), bulb color preserved
python tapo_bass_brightness.py

# Party mode with wide brightness swing
python tapo_bass_brightness.py --mode parti --min-bri 5 --max-bri 100

# Narrow bass band and boosted sensitivity
python tapo_bass_brightness.py --bass-min-hz 20 --bass-max-hz 150 --sensitivity 1.3

# Dry run without connecting to the bulb
python tapo_bass_brightness.py --dry-run
```

### Selecting an Audio Device

List available loopback output devices, then pass a partial name with `--device`:

```bash
python tapo_sync_py.py --list-devices
python tapo_sync_py.py --device "Headphones"
```

## CLI Reference

### Common Options (Both Scripts)

| Flag | Default | Description |
| --- | --- | --- |
| `--ip <IP>` | `TAPO_IP` | Tapo L530E IP address (overrides `TAPO_IP`). |
| `--mode <preset>` | `dengeli` | Reactivity preset: `sakin` (calm), `dengeli` (balanced), or `parti` (party). |
| `--min-bri <1-100>` | Mode default | Minimum bulb brightness percentage. |
| `--max-bri <1-100>` | Mode default | Maximum bulb brightness percentage. |
| `--interval <sec>` | `0.12` / `0.10` | Minimum delay between commands sent to the bulb (floor `0.06` s). |
| `--device <name>` | System default | Loopback output device name (case-insensitive partial match). |
| `--list-devices` | — | Print available audio output devices and exit. |
| `--no-restore` | Off | Skip restoring the bulb's initial state on exit. |
| `--env-file <path>` | `.env` | Load credentials from a specific `.env` file. |
| `--dry-run` | Off | Run audio analysis and live status display without connecting to the bulb. |

### `tapo_sync_py.py`-Only Options

| Flag | Default | Description |
| --- | --- | --- |
| `--color-mode <mode>` | `hz` | Color strategy: `hz` (continuous), `hz-band` (discrete bands), or `genre` (mood/genre palettes). |
| `--hz-map <spec>` | Default 7 bands | Custom Hz → color mapping (`MIN-MAX:color[:label]` or `HZ:color[:label]`). Supports color names (EN/TR), `#HEX`, and `hue@sat`. |
| `--hz-tilt <0.0-1.5>` | `0.65` | Spectral tilt exponent balancing treble vs. bass in broadband music. |

### `tapo_bass_brightness.py`-Only Options

| Flag | Default | Description |
| --- | --- | --- |
| `--bass-min-hz <Hz>` | `20` | Lower cutoff of the bass analysis band. |
| `--bass-max-hz <Hz>` | `180` | Upper cutoff of the bass analysis band. |
| `--sensitivity <0.2-4.0>` | `1.0` | Bass sensitivity multiplier (higher = more reactive). |

## Stopping Safely

Press `Ctrl+C` to stop either script. Unless `--no-restore` is passed, the script automatically restores your bulb's previous power and brightness state (and previous color/color temperature in `tapo_sync_py.py`).
