#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chess_3d_video_generator.py
===========================
ALL-IN-ONE cinematic 3D chess video generator (Python + Manim + FFmpeg).

Run:   python3 chess_3d_video_generator.py

What it does (everything automatic, one file):
  [1/8] check system + Apple Silicon (M4) acceleration profile (ffmpeg / ffprobe / curl / brew)
  [2/8] create ./.venv and relaunch itself inside it
  [3/8] pip-install dependencies
  [4/8] create the project directory tree
  [5/8] analyse the YouTube reference (yt-dlp + ffmpeg frame sampling, numeric
        analysis only), download assets with curl, convert the 3D chess model
  [6/8] analyse the supplied music (librosa), build beat timeline + scene plan
  [7/8] render the 3D chess film with Manim (this same file holds the scene)
  [8/8] mix music + SFX and encode the final MP4 with FFmpeg

No voice-over, no narration, no speech: only your music + sound effects.

Third-party asset credit (downloaded at run time, see assets/manifests/asset_manifest.json):
  * "A Beautiful Game" chess model, (c) 2020 ASWF / MaterialX Project, glTF conversion
    (c) 2022 Ed Mackey, licensed CC-BY 4.0, from KhronosGroup/glTF-Sample-Assets.
    Keep this credit if you publish the video.
  * Chess move/capture/impact sounds from the lichess-org/lila repository.
    Check the licence notes in that repository before commercial use.
"""
from __future__ import annotations

try:  # Manim is only importable inside the project virtual environment.
    from manim import *  # noqa: F401,F403
    MANIM_AVAILABLE = True
except Exception:  # pragma: no cover - outer (bootstrap) interpreter
    MANIM_AVAILABLE = False

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # outer interpreter before the venv exists
    np = None  # type: ignore

# =============================================================================
# 1. CONFIGURATION  (edit here, or override with environment variables)
# =============================================================================


def _env(name: str, default, cast=str):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return cast(value)
    except ValueError:
        return default


YOUTUBE_REFERENCE_URL = _env("CHESS_YOUTUBE_URL", "https://youtube.com/shorts/guNITaGj-IU?si=qw25b8jxA2XXz67F")
BACKGROUND_MUSIC_PATH = _env("CHESS_MUSIC_PATH", "/Users/danta/Downloads/WhatsApp Audio 2026-12-11 at 13.01.19.mp3")
OUTPUT_VIDEO = _env("CHESS_OUTPUT_VIDEO", "CHESS_3D_FINAL.mp4")

VIDEO_WIDTH = _env("CHESS_WIDTH", 1080, int)
VIDEO_HEIGHT = _env("CHESS_HEIGHT", 1920, int)
VIDEO_FPS = _env("CHESS_FPS", 60, int)
VIDEO_FORMAT = "9:16"
RENDER_QUALITY = _env("CHESS_QUALITY", "high")   # "draft" | "medium" | "high"
RENDER_BACKEND = _env("CHESS_BACKEND", "auto")   # "auto" | "opengl" | "cairo"
# Optional 3D chess-table model (OBJ or GLB). No default source could be verified, so none is
# hard-coded: put a direct URL here / in CHESS_TABLE_MODEL_URL, otherwise a procedural table is built.
TABLE_MODEL_URLS: List[str] = [u for u in _env("CHESS_TABLE_MODEL_URL", "").split(",") if u.strip()]
OPENGL_SCENE_SUPPORTED = False   # the scene uses Cairo-only features (see README/notes); Cairo is the safe default
# Cairo (Manim) is single-threaded and cannot use the GPU. The timeline is a pure function of time,
# so the film is split into frame ranges rendered by parallel Manim processes and joined losslessly.
# 0 = automatic (cores - 2, max 8: keeps a fanless MacBook Air from throttling). 1 = old single process.
PARALLEL_WORKERS = _env("CHESS_WORKERS", 0, int)

# Length of the film. The music is 2 minutes long, so the script automatically
# picks the most energetic window of this length (starting on a downbeat).
# Set to 0 to use the entire track (rendering time grows linearly!).
VIDEO_DURATION_SECONDS = _env("CHESS_DURATION", 30.0, float)
MUSIC_START_SECONDS: Optional[float] = _env("CHESS_MUSIC_START", None, float)  # None = automatic
RANDOM_SEED = 7
PREFER_HARDWARE_ENCODER = True
KEEP_REFERENCE_VIDEO = False      # the downloaded reference clip is deleted after analysis
FORCE_REBUILD = _env("CHESS_FORCE", "0") == "1"

# Render presets: pixel scale relative to VIDEO_WIDTH/HEIGHT, render fps, lathe resolution.
QUALITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "draft":  dict(scale=0.5,   fps=24,   piece_res=(10, 14), knight_faces=220),
    "medium": dict(scale=2 / 3, fps=30,   piece_res=(14, 20), knight_faces=420),
    "high":   dict(scale=1.0,   fps=None, piece_res=(18, 26), knight_faces=760),
}

# =============================================================================
# 2. PATHS
# =============================================================================
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_DIR = Path(os.environ.get("CHESS_PROJECT_DIR", str(SCRIPT_PATH.parent))).resolve()
VENV_DIR = PROJECT_DIR / ".venv"
ASSETS_DIR = PROJECT_DIR / "assets"
MODELS_DIR = ASSETS_DIR / "models"
TEXTURES_DIR = ASSETS_DIR / "textures"
IMAGES_DIR = ASSETS_DIR / "images"
SFX_DIR = ASSETS_DIR / "sfx"
MUSIC_DIR = ASSETS_DIR / "music"
REFERENCE_DIR = ASSETS_DIR / "reference"
ANALYSIS_DIR = ASSETS_DIR / "analysis"
MANIFEST_DIR = ASSETS_DIR / "manifests"
TEMP_DIR = ASSETS_DIR / "temporary"
MEDIA_DIR = PROJECT_DIR / "media" / "manim"
OUTPUT_DIR = PROJECT_DIR / "output"

PLAN_JSON = ANALYSIS_DIR / "scene_plan.json"
BEAT_JSON = ANALYSIS_DIR / "beat_timeline.json"
SFX_JSON = ANALYSIS_DIR / "sfx_timeline.json"
PROFILE_JSON = MODELS_DIR / "piece_profiles.json"
SQUARE_COLORS_JSON = TEXTURES_DIR / "square_colors.json"
FLOOR_COLORS_JSON = TEXTURES_DIR / "floor_colors.json"
TABLE_JSON = MODELS_DIR / "table_mesh.json"
STATE: Dict[str, Any] = {"backend": "cairo", "backend_reason": "", "encoder": ""}
BACKGROUND_PNG = IMAGES_DIR / "background_render.png"
ASSET_MANIFEST_JSON = MANIFEST_DIR / "asset_manifest.json"

RELAUNCH_ENV = "CHESS_VENV_ACTIVE"
SCENE_CLASS = "ChessCinematicScene"
RENDER_BASENAME = "chess_render"
TOTAL_STAGES = 8
FILES = "abcdefgh"

REQUIRED_PACKAGES = ["manim", "numpy", "scipy", "librosa", "soundfile", "Pillow", "mutagen", "yt-dlp"]
OPTIONAL_PACKAGES = ["trimesh", "fast-simplification"]

# =============================================================================
# 3. SMALL UTILITIES
# =============================================================================


def log(msg: str = "") -> None:
    print(msg, flush=True)


def info(msg: str) -> None:
    print(f"    {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"    [warn] {msg}", flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"\n[ERROR] {msg}\n", file=sys.stderr, flush=True)
    sys.exit(code)


def stage(n: int, title: str) -> None:
    print(f"\n[{n}/{TOTAL_STAGES}] {title}", flush=True)


def run(cmd: Sequence[Any], check: bool = True, capture: bool = False, env=None,
        cwd=None, timeout=None) -> subprocess.CompletedProcess:
    """subprocess.run with an argument list (never a shell string)."""
    return subprocess.run([str(c) for c in cmd], check=check, capture_output=capture,
                          text=True, env=env, cwd=cwd, timeout=timeout)


def run_streamed(cmd: Sequence[Any], env=None, cwd=None) -> None:
    """Run a long process and relay its output with throttled progress lines."""
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env, cwd=cwd)
    tail: List[str] = []
    last = 0.0
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if not line:
            continue
        tail = (tail + [line])[-60:]
        is_progress = bool(re.search(r"\d+%", line))
        now = time.time()
        if is_progress and now - last < 4:
            continue
        if is_progress:
            last = now
        print("    " + line[:220], flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, [str(c) for c in cmd], output="\n".join(tail))


def ffprobe_json(path: Path) -> Dict[str, Any]:
    r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
            capture=True)
    return json.loads(r.stdout)


def media_duration(path: Path) -> float:
    try:
        return float(ffprobe_json(path)["format"]["duration"])
    except Exception:
        return 0.0


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hex_rgb(h: str) -> Tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore


def rgb_hex(c: Sequence[float]) -> str:
    return "#%02X%02X%02X" % tuple(int(max(0, min(1, v)) * 255 + 0.5) for v in c[:3])


def venv_python() -> Path:
    return VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def render_geometry() -> Tuple[int, int, int, Dict[str, Any]]:
    """Pixel size / fps actually rendered by Manim for the chosen quality."""
    preset = QUALITY_PRESETS.get(RENDER_QUALITY, QUALITY_PRESETS["high"])
    w = int(round(VIDEO_WIDTH * preset["scale"] / 2) * 2)
    h = int(round(VIDEO_HEIGHT * preset["scale"] / 2) * 2)
    fps = int(preset["fps"] or VIDEO_FPS)
    return w, h, fps, preset


# =============================================================================
# 4. STAGES 1-3: SYSTEM CHECK, VIRTUAL ENVIRONMENT, DEPENDENCIES
# =============================================================================


def check_system(quiet: bool = False) -> Dict[str, Any]:
    system = platform.system()
    if not quiet:
        info(f"Operating system : {system} {platform.release()} ({platform.machine()})")
        info(f"Python           : {sys.version.split()[0]}")
        info(f"Project directory: {PROJECT_DIR}")
    if sys.version_info < (3, 9):
        die("Python 3.9 or newer is required.")
    missing = [t for t in ("ffmpeg", "ffprobe", "curl") if not shutil.which(t)]
    if missing:
        hints = {
            "Darwin": "brew install ffmpeg   (install Homebrew first from https://brew.sh if `brew` is missing)",
            "Linux": "sudo apt install ffmpeg curl     (or your distribution's package manager)",
            "Windows": "winget install Gyan.FFmpeg      (curl ships with Windows 10/11)",
        }
        if system == "Darwin":
            info("Homebrew detected." if shutil.which("brew") else
                 "Homebrew not found: install it first from https://brew.sh, then run the brew command below.")
        die(f"Missing required tool(s): {', '.join(missing)}.\nInstall with:  {hints.get(system, 'see https://ffmpeg.org')}")
    result: Dict[str, Any] = {"system": system}
    arm = platform.machine().lower() in ("arm64", "aarch64")
    result["apple_silicon"] = system == "Darwin" and arm
    result["cores"] = os.cpu_count() or 1
    result["brew"] = shutil.which("brew")
    chip = ""
    if system == "Darwin":
        try:
            chip = run(["sysctl", "-n", "machdep.cpu.brand_string"], capture=True, check=False).stdout.strip()
        except Exception:
            chip = ""
    result["chip"] = chip
    try:
        ver = run(["ffmpeg", "-version"], capture=True).stdout.splitlines()[0]
        result["ffmpeg_version"] = ver
        enc = run(["ffmpeg", "-hide_banner", "-encoders"], capture=True).stdout
        result["encoders"] = enc
        amix = run(["ffmpeg", "-hide_banner", "-h", "filter=amix"], capture=True, check=False).stdout
        result["amix_normalize"] = "normalize" in amix
        if not quiet:
            info(ver)
            info(f"CPU: {chip or platform.processor() or platform.machine()} | arch {platform.machine()} | "
                 f"{result['cores']} logical cores | Homebrew: {result['brew'] or 'not found'}")
            if result["apple_silicon"]:
                info("Apple Silicon profile: FFmpeg VideoToolbox (h264_videotoolbox) will be probed for the export; "
                     "Manim's Cairo renderer is CPU-only, OpenGL (GPU) is probed before rendering.")
            elif system == "Darwin":
                info("Intel Mac detected: software x264 fallback is likely.")
    except Exception as exc:  # pragma: no cover
        die(f"Could not query FFmpeg: {exc}")
    if not quiet:
        info("ffmpeg, ffprobe and curl found.")
    return result


def running_in_project_venv() -> bool:
    if os.environ.get(RELAUNCH_ENV) == "1":      # prevents any relaunch loop
        return True
    try:
        return Path(sys.prefix).resolve() == VENV_DIR.resolve()
    except OSError:
        return False


def bootstrap_environment() -> None:
    stage(1, "Checking system requirements & Apple Silicon M4 acceleration profile")
    system = check_system()

    stage(2, "Creating Python virtual environment")
    if venv_python().exists():
        info(f"Virtual environment already exists: {VENV_DIR}")
    else:
        info(f"Creating {VENV_DIR} ...")
        try:
            run([sys.executable, "-m", "venv", VENV_DIR])
        except subprocess.CalledProcessError:
            die("Could not create the virtual environment (on Debian/Ubuntu: sudo apt install python3-venv).")

    stage(3, "Installing and verifying required Python packages")
    py = venv_python()
    marker = VENV_DIR / ".chess_deps.json"
    wanted = {"required": REQUIRED_PACKAGES, "optional": OPTIONAL_PACKAGES}
    if marker.exists() and json.loads(marker.read_text()) == wanted:
        info("Dependencies already installed (cached).")
    else:
        info("Upgrading pip ...")
        run([py, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        info(f"Installing required packages: {', '.join(REQUIRED_PACKAGES)}")
        try:
            run([py, "-m", "pip", "install", "--upgrade", *REQUIRED_PACKAGES])
        except subprocess.CalledProcessError:
            hint = {
                "Darwin": "brew install cairo pango pkg-config ffmpeg",
                "Linux": "sudo apt install build-essential python3-dev libcairo2-dev libpango1.0-dev pkg-config ffmpeg",
                "Windows": "see https://docs.manim.community/en/stable/installation/windows.html",
            }.get(system["system"], "")
            die("pip could not install the required packages (Manim needs the Cairo/Pango system libraries).\n"
                f"Install them with:  {hint}\nthen run this script again.")
        for pkg in OPTIONAL_PACKAGES:
            info(f"Installing optional package: {pkg}")
            try:
                run([py, "-m", "pip", "install", "--upgrade", pkg])
            except subprocess.CalledProcessError:
                warn(f"optional package {pkg} failed to install; a fallback will be used.")
        marker.write_text(json.dumps(wanted))

    chk = run([py, "-c", "import manim, numpy, scipy, librosa, soundfile, PIL, mutagen, yt_dlp"], check=False, capture=True)
    if chk.returncode != 0:
        die("Package verification failed inside .venv:\n" + (chk.stderr or chk.stdout)[-800:])
    info("All required packages import correctly.")
    info("Relaunching inside the virtual environment ...")
    env = dict(os.environ)
    env[RELAUNCH_ENV] = "1"
    rc = subprocess.run([str(py), str(SCRIPT_PATH), *sys.argv[1:]], env=env).returncode
    sys.exit(rc)


# =============================================================================
# 5. STAGE 4: DIRECTORIES
# =============================================================================


def create_directories() -> None:
    for d in (MODELS_DIR, TEXTURES_DIR, IMAGES_DIR, SFX_DIR, MUSIC_DIR, REFERENCE_DIR, ANALYSIS_DIR,
              MANIFEST_DIR, TEMP_DIR, MEDIA_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    info("assets/{models,textures,images,sfx,music,reference,analysis,manifests,temporary}, media/manim, output")


# =============================================================================
# 6. STAGE 5a: YOUTUBE REFERENCE ANALYSIS (numeric, local)
# =============================================================================


def analyze_reference() -> Dict[str, Any]:
    """Download a video-only low-res copy with yt-dlp, sample frames with FFmpeg and measure
    pacing, palette, brightness and motion. Nothing from the reference is reused in the output
    (no footage, no soundtrack): the numbers only steer the style of the original animation."""
    out_json = ANALYSIS_DIR / "reference_analysis.json"
    if out_json.exists() and not FORCE_REBUILD:
        try:
            cached = json.loads(out_json.read_text())
            if cached.get("url") == YOUTUBE_REFERENCE_URL:
                info("Reference analysis cached.")
                return cached
        except Exception:
            pass

    result: Dict[str, Any] = {"url": YOUTUBE_REFERENCE_URL, "available": False}
    py = sys.executable
    try:
        info("Fetching reference metadata with yt-dlp ...")
        meta_raw = run([py, "-m", "yt_dlp", "--no-playlist", "--no-warnings", "-J", YOUTUBE_REFERENCE_URL],
                       capture=True, timeout=180).stdout
        meta = json.loads(meta_raw)
        result["metadata"] = {k: meta.get(k) for k in ("title", "duration", "width", "height", "fps", "channel")}
        for old in REFERENCE_DIR.glob("reference_video.*"):
            old.unlink()
        info("Downloading a video-only 720p-or-lower analysis copy (no audio is kept) ...")
        run([py, "-m", "yt_dlp", "--no-playlist", "--no-warnings", "-f", "bv*[height<=720]/bv*/b",
             "-o", REFERENCE_DIR / "reference_video.%(ext)s", YOUTUBE_REFERENCE_URL], timeout=600)
        video = next(iter(sorted(REFERENCE_DIR.glob("reference_video.*"))), None)
        if video is None:
            raise RuntimeError("yt-dlp produced no file")
        result.update(_measure_reference(video))
        result["available"] = True
        if not KEEP_REFERENCE_VIDEO:
            video.unlink(missing_ok=True)
            info("Reference clip deleted after analysis (only extracted frames + numbers are kept).")
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        warn("YouTube reference could not be analysed from this machine/network.")
        warn(f"Reason: {str(exc)[:300]}")
        warn("Continuing with the built-in cinematic concept; no details of the reference are assumed.")
    out_json.write_text(json.dumps(result, indent=2))
    return result


def _measure_reference(video: Path) -> Dict[str, Any]:
    from PIL import Image
    info_json = ffprobe_json(video)
    dur = float(info_json["format"].get("duration", 0) or 0)
    vstream = next(s for s in info_json["streams"] if s["codec_type"] == "video")
    # 1. cuts via FFmpeg scene detection
    proc = run(["ffmpeg", "-hide_banner", "-nostats", "-i", video, "-an",
                "-vf", "select='gt(scene,0.30)',showinfo", "-f", "null", "-"], capture=True, check=False)
    cuts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", proc.stderr)]
    bounds = [0.0] + [c for c in cuts if 0.2 < c < dur - 0.2] + [dur]
    shots = [b - a for a, b in zip(bounds[:-1], bounds[1:]) if b - a > 0.05]
    avg_shot = float(sum(shots) / len(shots)) if shots else dur
    # 2. evenly spaced representative frames
    n_frames = 12
    frames: List[Path] = []
    for old in REFERENCE_DIR.glob("frame_*.jpg"):
        old.unlink()
    for i in range(n_frames):
        t = dur * (i + 0.5) / n_frames
        dst = REFERENCE_DIR / f"frame_{i:02d}.jpg"
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", video, "-an",
             "-frames:v", "1", "-vf", "scale=270:-2", dst], check=False)
        if dst.exists():
            frames.append(dst)
    # 3. pixel statistics
    lum, sat, motion, palette_acc = [], [], [], []
    prev = None
    for f in frames:
        img = Image.open(f).convert("RGB")
        hsv = np.asarray(img.convert("HSV"), dtype=np.float32) / 255.0
        lum.append(float(np.asarray(img.convert("L"), dtype=np.float32).mean() / 255.0))
        sat.append(float(hsv[..., 1].mean()))
        small = np.asarray(img.convert("L").resize((48, 80)), dtype=np.float32) / 255.0
        if prev is not None:
            motion.append(float(np.abs(small - prev).mean()))
        prev = small
        q = img.quantize(5, method=Image.Quantize.MEDIANCUT)
        pal = q.getpalette()[:15]
        counts = sorted(q.getcolors(), reverse=True)
        for cnt, idx in counts:
            palette_acc.append((cnt, tuple(pal[idx * 3: idx * 3 + 3])))
    palette_acc.sort(reverse=True)
    palette = []
    for _, c in palette_acc:
        h = rgb_hex([v / 255 for v in c])
        if h not in palette:
            palette.append(h)
        if len(palette) >= 6:
            break
    accent = None
    best = 0.0
    for h in palette:
        r, g, b = hex_rgb(h)
        mx, mn = max(r, g, b), min(r, g, b)
        score = (mx - mn) * mx
        if mx > 0.35 and score > best:
            best, accent = score, h
    return {
        "duration": dur, "resolution": [vstream.get("width"), vstream.get("height")],
        "scene_cuts": cuts, "cuts_per_minute": 60.0 * len(cuts) / dur if dur else 0.0,
        "avg_shot_length": avg_shot, "mean_brightness": float(np.mean(lum)) if lum else 0.3,
        "mean_saturation": float(np.mean(sat)) if sat else 0.3,
        "motion_energy": float(np.mean(motion)) if motion else 0.1,
        "palette": palette, "accent": accent, "frames": [str(f.relative_to(PROJECT_DIR)) for f in frames],
    }


# =============================================================================
# 7. STAGE 5b: ASSET DOWNLOADS (curl) + PROCEDURAL FALLBACKS
# =============================================================================

_LILA = "https://raw.githubusercontent.com/lichess-org/lila/master/public/sound"
_LILA_CDN = "https://cdn.jsdelivr.net/gh/lichess-org/lila@master/public/sound"
_KHR = "KhronosGroup/glTF-Sample-Assets"
_PH = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k"

ASSET_CATALOG: List[Dict[str, Any]] = [
    dict(id="model_chess_set", kind="glb", dest=MODELS_DIR / "ABeautifulGame.glb", min_bytes=1_000_000,
         license="CC-BY 4.0 (c) 2020 ASWF/MaterialX, glTF conversion (c) 2022 Ed Mackey",
         urls=[f"https://raw.githubusercontent.com/{_KHR}/main/Models/ABeautifulGame/glTF-Binary/ABeautifulGame.glb",
               f"https://github.com/{_KHR}/raw/main/Models/ABeautifulGame/glTF-Binary/ABeautifulGame.glb",
               f"https://cdn.jsdelivr.net/gh/{_KHR}@main/Models/ABeautifulGame/glTF-Binary/ABeautifulGame.glb"]),
    dict(id="texture_marble", kind="image", dest=TEXTURES_DIR / "marble.jpg", min_bytes=20_000,
         license="CC0 (Poly Haven)",
         urls=[f"{_PH}/marble_01/marble_01_diff_1k.jpg", f"{_PH}/marble_02/marble_02_diff_1k.jpg"]),
    dict(id="texture_wood", kind="image", dest=TEXTURES_DIR / "wood.jpg", min_bytes=20_000,
         license="CC0 (Poly Haven)",
         urls=[f"{_PH}/dark_wood/dark_wood_diff_1k.jpg", f"{_PH}/wood_table_001/wood_table_001_diff_1k.jpg"]),
    dict(id="texture_floor", kind="image", dest=TEXTURES_DIR / "floor.jpg", min_bytes=20_000,
         license="CC0 (Poly Haven) - candidate names are unverified guesses",
         urls=[f"{_PH}/dark_wooden_planks/dark_wooden_planks_diff_1k.jpg",
               f"{_PH}/wood_floor_deck/wood_floor_deck_diff_1k.jpg",
               f"{_PH}/concrete_floor_worn_001/concrete_floor_worn_001_diff_1k.jpg"]),
    dict(id="image_atmosphere", kind="image", dest=IMAGES_DIR / "atmosphere.jpg", min_bytes=20_000,
         license="CC0 (Poly Haven preview)",
         urls=["https://cdn.polyhaven.com/asset_img/primary/aerodynamics_workshop.png?height=1080"]),
    dict(id="sfx_place", kind="audio", dest=SFX_DIR / "lichess_move.mp3", min_bytes=1500, sfx_key="place",
         license="lichess-org/lila sound set (check repo licence)",
         urls=[f"{_LILA}/standard/Move.mp3", f"{_LILA_CDN}/standard/Move.mp3"]),
    dict(id="sfx_capture", kind="audio", dest=SFX_DIR / "lichess_capture.mp3", min_bytes=1500, sfx_key="capture",
         license="lichess-org/lila sound set (check repo licence)",
         urls=[f"{_LILA}/standard/Capture.mp3", f"{_LILA_CDN}/standard/Capture.mp3"]),
    dict(id="sfx_impact", kind="audio", dest=SFX_DIR / "lichess_explosion.mp3", min_bytes=5000, sfx_key="impact",
         license="lichess-org/lila sound set (check repo licence)",
         urls=[f"{_LILA}/sfx/Explosion.mp3", f"{_LILA_CDN}/sfx/Explosion.mp3"]),
    dict(id="sfx_ping", kind="audio", dest=SFX_DIR / "lichess_check.mp3", min_bytes=5000, sfx_key="ping",
         license="lichess-org/lila sound set (check repo licence)",
         urls=[f"{_LILA}/sfx/Check.mp3", f"{_LILA_CDN}/sfx/Check.mp3"]),
]

CURL_UA = "Mozilla/5.0 (compatible; chess-video-generator/1.0)"


def validate_asset(path: Path, kind: str, min_bytes: int) -> Tuple[bool, str]:
    """Reject HTML error pages, truncated files and anything the pipeline cannot use."""
    if not path.exists():
        return False, "missing"
    size = path.stat().st_size
    if size < min_bytes:
        return False, f"too small ({size} bytes)"
    head = path.read_bytes()[:600].lstrip().lower()
    if head.startswith((b"<!doctype", b"<html", b"<?xml", b"<head", b"{")) or b"<html" in head[:300]:
        return False, "looks like an HTML/JSON error page"
    try:
        if kind == "glb":
            if path.read_bytes()[:4] != b"glTF":
                return False, "not a binary glTF"
        elif kind == "obj":
            if b"\nv " not in b"\n" + path.read_bytes()[:200000]:
                return False, "not a Wavefront OBJ"
        elif kind == "image":
            from PIL import Image
            with Image.open(path) as im:
                im.verify()
        elif kind == "audio":
            if media_duration(path) <= 0.05:
                return False, "ffprobe cannot decode it"
    except Exception as exc:
        return False, f"unreadable: {exc}"
    return True, "ok"


def curl_download(urls: Sequence[str], dest: Path, kind: str, min_bytes: int) -> Optional[str]:
    """curl -L -f with retries; tries every mirror; returns the URL that worked."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for url in urls:
        tmp.unlink(missing_ok=True)
        try:
            r = run(["curl", "-L", "-f", "-sS", "--retry", "3", "--retry-delay", "2", "--connect-timeout", "20",
                     "--max-time", "900", "-A", CURL_UA, "-w", "%{http_code}", "-o", tmp, url],
                    capture=True, check=False)
            code = (r.stdout or "").strip()[-3:]
            if r.returncode != 0 or not code.startswith("2"):
                warn(f"  {url.split('/')[2]} -> curl exit {r.returncode}, HTTP {code or '?'}")
                continue
            ok, why = validate_asset(tmp, kind, min_bytes)
            if not ok:
                warn(f"  {url.split('/')[2]} -> rejected: {why}")
                continue
            tmp.replace(dest)
            return url
        except Exception as exc:
            warn(f"  {url} -> {exc}")
    tmp.unlink(missing_ok=True)
    return None


# ----- procedural fallbacks (images) -----------------------------------------


def _fractal_noise(size: int, octaves: int, rng) -> "np.ndarray":
    from PIL import Image
    acc = np.zeros((size, size), dtype=np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = 4 * 2 ** o
        grid = rng.random((n, n)).astype(np.float32)
        img = Image.fromarray((grid * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
        acc += np.asarray(img, dtype=np.float32) / 255.0 * amp
        total += amp
        amp *= 0.5
    return acc / total


def make_marble(path: Path, size: int = 1024, seed: int = 1) -> None:
    from PIL import Image
    rng = np.random.default_rng(seed)
    n = _fractal_noise(size, 6, rng)
    xx = np.linspace(0, 1, size, dtype=np.float32)[None, :]
    veins = np.abs(np.sin((xx * 5.0 + n * 8.0) * math.pi))
    dark = (1.0 - veins) ** 7 * 0.45
    base = 0.84 + 0.12 * n - dark
    rgb = np.stack([base * 0.97, base * 0.95, base * 0.91], axis=-1)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path, quality=92)


def make_wood(path: Path, size: int = 1024, seed: int = 2) -> None:
    from PIL import Image
    rng = np.random.default_rng(seed)
    n = _fractal_noise(size, 5, rng)
    yy = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    rings = 0.5 + 0.5 * np.sin((yy * 38.0 + n * 11.0) * math.pi)
    base = 0.22 + 0.18 * rings + 0.08 * n
    rgb = np.stack([base * 1.0, base * 0.58, base * 0.34], axis=-1)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path, quality=92)


def make_floor_planks(path: Path, size: int = 1024, seed: int = 3) -> None:
    """Dark polished plank floor (procedural fallback for the downloaded floor texture)."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    n = _fractal_noise(size, 5, rng)
    yy = np.linspace(0, 1, size, dtype=np.float32)[:, None] * np.ones((1, size), dtype=np.float32)
    xx = np.linspace(0, 1, size, dtype=np.float32)[None, :] * np.ones((size, 1), dtype=np.float32)
    planks = 8
    idx = np.minimum(np.floor(yy * planks).astype(int), planks - 1)
    tone = rng.uniform(0.62, 1.0, planks)[idx]
    shift = rng.uniform(0, 1, planks)[idx]
    grain = 0.5 + 0.5 * np.sin((xx * 9 + shift * 6 + n * 7) * math.pi)
    gap = (np.mod(yy * planks, 1.0) < 0.02).astype(np.float32)
    seam = (np.abs(np.mod(xx * 2 + shift, 1.0) - 0.5) > 0.495).astype(np.float32)
    base = tone * (0.15 + 0.09 * grain + 0.05 * n) * (1 - 0.8 * np.maximum(gap, seam))
    rgb = np.stack([base * 1.0, base * 0.72, base * 0.5], axis=-1)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path, quality=92)


def build_floor_colors() -> None:
    """The floor is a grid of tiles whose colours are sampled from the (downloaded or generated)
    floor texture and lit by a soft pool of light around the table (Cairo has no UV mapping)."""
    from PIL import Image
    tex = np.asarray(Image.open(TEXTURES_DIR / "floor.jpg").convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = tex.shape
    n, tile = 14, 1.45
    lum = float(tex.mean())
    cols, alphas = [], []
    for j in range(n):
        for i in range(n):
            u0, v0 = int(((i / n * 2) % 1.0) * (W - 40)), int(((j / n * 2) % 1.0) * (H - 40))
            m = tex[v0:v0 + 40, u0:u0 + 40].mean(axis=(0, 1)) / max(lum, 0.05) * 0.5
            x, y = (i - n / 2 + 0.5) * tile, (j - n / 2 + 0.5) * tile
            fall = math.exp(-((math.hypot(x, y)) / 6.2) ** 2)
            cols.append(rgb_hex(np.clip(m * (0.04 + 0.42 * fall), 0, 1)))
            alphas.append(float(np.clip(1.5 * fall - 0.05, 0.0, 1.0)))
    FLOOR_COLORS_JSON.write_text(json.dumps({"n": n, "tile": tile, "colors": cols, "alpha": alphas}))


def build_background_png(accent_hex: str) -> None:
    """Dark cinematic backdrop (vignette + soft bokeh), exactly the Manim pixel size.
    If an atmosphere photo was downloaded it is blended in, heavily blurred and darkened."""
    from PIL import Image, ImageFilter
    w, h, _, _ = render_geometry()
    rng = np.random.default_rng(RANDOM_SEED)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.5, h * 0.46
    d = np.sqrt(((xx - cx) / (w * 0.75)) ** 2 + ((yy - cy) / (h * 0.62)) ** 2)
    glow = np.clip(1.0 - d, 0, 1) ** 1.6
    acc = np.array(hex_rgb(accent_hex), dtype=np.float32)
    base = np.array([0.018, 0.02, 0.028], dtype=np.float32)
    img = base[None, None, :] + glow[..., None] * (0.05 + 0.10 * acc[None, None, :])
    photo = IMAGES_DIR / "atmosphere.jpg"
    if photo.exists():
        try:
            p = Image.open(photo).convert("RGB").resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(24))
            img = img * 0.7 + (np.asarray(p, dtype=np.float32) / 255.0) * 0.16
        except Exception:
            pass
    layer = Image.new("RGB", (w, h), (0, 0, 0))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(layer)
    for _ in range(26):
        r = int(rng.uniform(0.02, 0.07) * w)
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        c = tuple(int(v * 255 * rng.uniform(0.12, 0.3)) for v in (0.7 * acc + 0.3))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c)
    layer = layer.filter(ImageFilter.GaussianBlur(w * 0.02))
    img = img + np.asarray(layer, dtype=np.float32) / 255.0
    vig = np.clip(1.15 - d * 0.75, 0.25, 1.0)
    img *= vig[..., None]
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(BACKGROUND_PNG)


# ----- procedural fallbacks (sound effects) ----------------------------------
SR = 48000


def _lp_sweep(x: "np.ndarray", a: "np.ndarray") -> "np.ndarray":
    y = np.empty_like(x)
    s = 0.0
    for i in range(len(x)):
        s += a[i] * (x[i] - s)
        y[i] = s
    return y


def _norm(y: "np.ndarray", peak: float = 0.9) -> "np.ndarray":
    m = float(np.max(np.abs(y))) or 1.0
    return (y / m * peak).astype(np.float32)


def synth_sfx(key: str, path: Path) -> None:
    import soundfile as sf
    rng = np.random.default_rng(RANDOM_SEED + sum(map(ord, key)))
    if key == "tick":
        t = np.arange(int(0.14 * SR)) / SR
        y = np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 85) + 0.6 * np.sin(2 * np.pi * 760 * t) * np.exp(-t * 60)
        y += rng.standard_normal(len(t)) * np.exp(-t * 400) * 0.7
    elif key in ("place", "capture"):
        dur = 0.28 if key == "place" else 0.4
        t = np.arange(int(dur * SR)) / SR
        y = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * k) for a, f, k in
                ((1.0, 210, 38), (0.6, 430, 55), (0.35, 760, 80)))
        y += rng.standard_normal(len(t)) * np.exp(-t * 300) * (0.6 if key == "place" else 1.2)
    elif key == "ping":
        t = np.arange(int(1.0 * SR)) / SR
        y = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t * k) for a, f, k in
                ((1.0, 880, 4), (0.55, 2430, 7), (0.35, 4750, 12)))
    elif key == "slide":
        n = int(0.38 * SR)
        t = np.arange(n) / SR
        a = np.interp(t, [0, 0.19, 0.38], [0.03, 0.09, 0.03])
        y = _lp_sweep(rng.standard_normal(n), a) * np.sin(np.pi * t / 0.38) ** 2
    elif key == "whoosh":
        n = int(1.0 * SR)
        t = np.arange(n) / SR
        a = np.interp(t, [0, 0.45, 1.0], [0.02, 0.32, 0.04])
        y = _lp_sweep(_lp_sweep(rng.standard_normal(n), a), a) * np.sin(np.pi * t / 1.0) ** 2
    elif key == "sweep":
        n = int(1.5 * SR)
        t = np.arange(n) / SR
        a = np.interp(t, [0, 1.3, 1.5], [0.01, 0.5, 0.5])
        env = (t / 1.5) ** 2 * np.clip((1.5 - t) / 0.2, 0, 1)
        f = 180 + 1400 * (t / 1.5) ** 2
        y = _lp_sweep(rng.standard_normal(n), a) * env + 0.25 * np.sin(2 * np.pi * np.cumsum(f) / SR) * env
    elif key in ("sub", "impact"):
        n = int(1.8 * SR)
        t = np.arange(n) / SR
        f = 36 + 44 * np.exp(-t * 3.2)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 1.5)
        y += _lp_sweep(rng.standard_normal(n), np.full(n, 0.06)) * np.exp(-t * 7) * 0.9
        y += rng.standard_normal(n) * np.exp(-t * 120) * 0.5
    else:
        raise ValueError(key)
    sf.write(str(path), _norm(y), SR)


SFX_KEYS = ["place", "capture", "impact", "ping", "tick", "slide", "whoosh", "sweep", "sub"]


class AssetManager:
    """Downloads, validates, caches and records every asset; creates fallbacks when needed."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Any]] = []
        self.sfx: Dict[str, Path] = {}

    def prepare(self) -> None:
        for item in ASSET_CATALOG:
            dest: Path = item["dest"]
            rec = {"id": item["id"], "file": str(dest.relative_to(PROJECT_DIR)), "license": item["license"],
                   "candidate_urls": item["urls"], "status": "failed", "source_url": None, "bytes": 0, "sha256": None}
            ok, _ = validate_asset(dest, item["kind"], item["min_bytes"])
            if ok and not FORCE_REBUILD:
                rec["status"] = "cached"
                info(f"cached      {dest.name}")
            else:
                info(f"downloading {dest.name}")
                url = curl_download(item["urls"], dest, item["kind"], item["min_bytes"])
                if url:
                    rec["status"], rec["source_url"] = "downloaded", url
                else:
                    warn(f"all sources failed for {item['id']} -> a procedural fallback will be used")
            if dest.exists() and rec["status"] != "failed":
                rec["bytes"] = dest.stat().st_size
                rec["sha256"] = sha256_of(dest)
                if "sfx_key" in item:
                    self.sfx[item["sfx_key"]] = dest
            self.records.append(rec)
        self._table()
        self._fallbacks()
        ASSET_MANIFEST_JSON.write_text(json.dumps(self.records, indent=2))
        n_dl = sum(1 for r in self.records if r["status"] in ("downloaded", "cached"))
        info(f"Assets available from the internet: {n_dl}/{len(ASSET_CATALOG)}  "
             f"(manifest: {ASSET_MANIFEST_JSON.relative_to(PROJECT_DIR)})")

    def _table(self) -> None:
        """Optional user/candidate chess-table model; otherwise a procedural table is built in the scene."""
        rec = {"id": "model_chess_table", "file": None, "license": "unknown (check the source)",
               "candidate_urls": TABLE_MODEL_URLS, "status": "no_source_configured", "source_url": None,
               "bytes": 0, "sha256": None,
               "note": "No table-model URL could be verified, so none is hard-coded. Set CHESS_TABLE_MODEL_URL "
                       "(direct .obj/.glb link) to use one; otherwise a procedural 3D table is generated."}
        for url in TABLE_MODEL_URLS:
            ext = ".glb" if url.lower().split("?")[0].endswith((".glb", ".gltf")) else ".obj"
            dest = MODELS_DIR / f"chess_table{ext}"
            kind = "glb" if ext == ".glb" else "obj"
            if not (dest.exists() and dest.stat().st_size > 1000 and not FORCE_REBUILD):
                got = curl_download([url], dest, kind, 1000)
            else:
                got = url
            if got and dest.exists():
                rec.update(file=str(dest.relative_to(PROJECT_DIR)), status="downloaded", source_url=got,
                           bytes=dest.stat().st_size, sha256=sha256_of(dest))
                if convert_table(dest):
                    break
                rec["status"] = "downloaded_unusable"
        if rec["status"] == "no_source_configured":
            warn("No chess-table model source configured -> a procedural 3D table will be built.")
        self.records.append(rec)

    def _fallbacks(self) -> None:
        # textures
        for tex_id, dest, maker, seed in (("texture_marble", TEXTURES_DIR / "marble.jpg", make_marble, 1),
                                          ("texture_wood", TEXTURES_DIR / "wood.jpg", make_wood, 2),
                                          ("texture_floor", TEXTURES_DIR / "floor.jpg", make_floor_planks, 3)):
            rec = next(r for r in self.records if r["id"] == tex_id)
            if rec["status"] == "failed":
                maker(dest, seed=seed)
                rec.update(status="generated", source_url="procedural (numpy)", bytes=dest.stat().st_size,
                           license="generated locally, no restrictions")
        # sound effects: every key must resolve to a real file
        for key in SFX_KEYS:
            if key in self.sfx and self.sfx[key].exists():
                continue
            dest = SFX_DIR / f"synth_{key}.wav"
            if not dest.exists() or FORCE_REBUILD:
                synth_sfx(key, dest)
            self.sfx[key] = dest
            self.records.append({"id": f"sfx_{key}_synth", "file": str(dest.relative_to(PROJECT_DIR)),
                                 "status": "generated", "source_url": "procedural (numpy)",
                                 "license": "generated locally, no restrictions", "bytes": dest.stat().st_size,
                                 "sha256": sha256_of(dest), "candidate_urls": []})

    def downloaded_count(self) -> int:
        return sum(1 for r in self.records if r["status"] in ("downloaded", "cached"))


# =============================================================================
# 8. STAGE 5c: CONVERT THE DOWNLOADED GLB -> OBJ + LATHE PROFILES + LOW-POLY KNIGHT
# =============================================================================
PIECE_NODES = {"K": ("King_W",), "Q": ("Queen_W",), "R": ("Castle_W1",), "B": ("Bishop_W1",),
               "N": ("Knight_W1",), "P": ("Pawn_Body_W1", "Pawn_Top_W1")}
PIECE_FILE_NAMES = {"K": "king", "Q": "queen", "R": "rook", "B": "bishop", "N": "knight", "P": "pawn"}
GLB_SQUARE = 0.0625          # one board square in the model's units


def convert_model(glb: Path, knight_faces: int) -> bool:
    """Extract per-piece silhouettes from the real chess model (used to lathe-build the 3D pieces
    in Manim) and a decimated triangle mesh of the knight. Also exports OBJ copies."""
    try:
        import trimesh
    except ImportError:
        warn("trimesh not installed -> procedural chess pieces will be used.")
        return False
    try:
        scene = trimesh.load(str(glb), force="scene")
        out: Dict[str, Any] = {"source": glb.name, "unit": "board squares", "pieces": {}, "knight_faces": knight_faces}
        obj_dir = MODELS_DIR / "pieces_obj"
        obj_dir.mkdir(exist_ok=True)
        for kind, nodes in PIECE_NODES.items():
            parts = []
            for node in nodes:
                T, gname = scene.graph[node]
                g = scene.geometry[gname]
                verts = trimesh.transformations.transform_points(g.vertices, T)
                parts.append((verts, g.faces, T))
            origin = parts[0][2][:3, 3]
            ref_verts = parts[0][0]
            y0 = float(ref_verts[:, 1].min())
            allv = np.vstack([p[0] for p in parts])
            # local coordinates: x,z centred on the node origin, y from the base
            lx = (allv[:, 0] - origin[0]) / GLB_SQUARE
            lz = (allv[:, 2] - origin[2]) / GLB_SQUARE
            ly = (allv[:, 1] - y0) / GLB_SQUARE
            height = float(ly.max())
            rad = np.hypot(lx, lz)
            nb = 64
            edges = np.linspace(0, height, nb + 1)
            r_bin = np.full(nb, np.nan)
            for i in range(nb):
                m = (ly >= edges[i]) & (ly <= edges[i + 1])
                if m.any():
                    r_bin[i] = np.percentile(rad[m], 92)
            idx = np.arange(nb)
            good = ~np.isnan(r_bin)
            r_bin = np.interp(idx, idx[good], r_bin[good])
            r_bin = np.convolve(np.pad(r_bin, 1, mode="edge"), np.ones(3) / 3, mode="valid")
            zc = (edges[:-1] + edges[1:]) / 2
            pts = [[0.0, 0.0]] + [[float(r), float(z)] for r, z in zip(r_bin, zc)] + [[0.0, height]]
            out["pieces"][kind] = {"height": height, "pts": pts}
            # OBJ export of the full-resolution piece (OBJ is loadable by many pipelines)
            try:
                merged = trimesh.util.concatenate([trimesh.Trimesh(vertices=p[0], faces=p[1], process=False)
                                                   for p in parts])
                merged.export(str(obj_dir / f"{PIECE_FILE_NAMES[kind]}.obj"))
            except Exception as exc:
                warn(f"OBJ export of {kind} failed: {exc}")
            if kind == "N":
                out["knight_mesh"] = _knight_mesh(trimesh, parts[0][0], parts[0][1], origin, y0, knight_faces)
        try:                                    # the model's own chessboard: border width + thickness
            bg = scene.geometry["Chessboard"]
            bb = bg.bounds
            out["board"] = {"half_extent": float(bb[1][0] / GLB_SQUARE),
                            "thickness": float((bb[1][1] - bb[0][1]) / GLB_SQUARE)}
            if not (obj_dir / "chessboard.obj").exists():
                bg.export(str(obj_dir / "chessboard.obj"))
        except Exception as exc:
            warn(f"chessboard node not usable ({exc}); default frame dimensions will be used.")
        PROFILE_JSON.write_text(json.dumps(out))
        info(f"Chess model converted: {len(out['pieces'])} piece profiles, "
             f"knight mesh {'ok' if out.get('knight_mesh') else 'unavailable'}; OBJ files in {obj_dir.relative_to(PROJECT_DIR)}")
        return True
    except Exception as exc:
        warn(f"GLB conversion failed ({type(exc).__name__}: {exc}); procedural pieces will be used.")
        return False


def convert_table(path: Path) -> bool:
    """Convert a downloaded table model to a light triangle mesh normalised to footprint half-extent 1."""
    try:
        import trimesh
        obj = trimesh.load(str(path), force="scene" if path.suffix == ".glb" else "mesh")
        mesh = obj.dump(concatenate=True) if hasattr(obj, "dump") else obj
        v = np.asarray(mesh.vertices, dtype=float)
        ext = mesh.bounds[1] - mesh.bounds[0]
        c = (mesh.bounds[1] + mesh.bounds[0]) / 2
        w = np.empty_like(v)                       # Y-up assumed -> Manim (x, -z, y)
        w[:, 0], w[:, 1], w[:, 2] = v[:, 0] - c[0], -(v[:, 2] - c[2]), v[:, 1] - mesh.bounds[0][1]
        s = 1.0 / max(ext[0], ext[2]) * 2
        w *= s
        m2 = trimesh.Trimesh(vertices=w, faces=mesh.faces, process=True)
        try:
            m2 = m2.simplify_quadric_decimation(face_count=500)
        except TypeError:
            m2 = m2.simplify_quadric_decimation(500)
        TABLE_JSON.write_text(json.dumps({"vertices": np.round(np.asarray(m2.vertices), 4).tolist(),
                                          "faces": np.asarray(m2.faces).tolist()}))
        info(f"Table model converted ({len(m2.faces)} triangles).")
        return True
    except Exception as exc:
        warn(f"table model conversion failed ({type(exc).__name__}: {exc}); procedural table will be used.")
        TABLE_JSON.unlink(missing_ok=True)
        return False


def _knight_mesh(trimesh, verts, faces, origin, y0, target_faces: int) -> Optional[Dict[str, Any]]:
    try:
        v = np.empty_like(verts)
        v[:, 0] = (verts[:, 0] - origin[0]) / GLB_SQUARE          # glTF (x, y, z) -> Manim (x, -z, y)
        v[:, 1] = -(verts[:, 2] - origin[2]) / GLB_SQUARE
        v[:, 2] = (verts[:, 1] - y0) / GLB_SQUARE
        mesh = trimesh.Trimesh(vertices=v, faces=faces, process=True)
        try:
            small = mesh.simplify_quadric_decimation(face_count=target_faces)
        except TypeError:
            small = mesh.simplify_quadric_decimation(target_faces)
        sv, sf = np.asarray(small.vertices), np.asarray(small.faces)
        # orient the head towards +y (towards the opponent for white)
        H = sv[:, 2].max()
        up = sv[sv[:, 2] > 0.55 * H][:, :2].mean(axis=0)
        low = sv[sv[:, 2] < 0.2 * H][:, :2].mean(axis=0)
        head = up - low
        ang = math.pi / 2 - math.atan2(head[1], head[0]) if np.linalg.norm(head) > 1e-4 else 0.0
        c, s = math.cos(ang), math.sin(ang)
        rot = np.array([[c, -s], [s, c]])
        sv[:, :2] = sv[:, :2] @ rot.T
        return {"vertices": np.round(sv, 4).tolist(), "faces": sf.tolist()}
    except Exception as exc:
        warn(f"knight decimation unavailable ({type(exc).__name__}: {exc}); procedural knight head will be used.")
        return None


def build_square_colors(accent_hex: str) -> None:
    """Per-square marble tones sampled from the (downloaded or generated) marble texture."""
    from PIL import Image
    tex = np.asarray(Image.open(TEXTURES_DIR / "marble.jpg").convert("RGB"), dtype=np.float32) / 255.0
    H, W, _ = tex.shape
    rng = np.random.default_rng(RANDOM_SEED)
    light = np.array(hex_rgb("#CFC8B8"))
    dark = np.array(hex_rgb("#1F2029"))
    out = {}
    for f in range(8):
        for r in range(8):
            y, x = int(rng.integers(0, H - 130)), int(rng.integers(0, W - 130))
            crop = tex[y:y + 128, x:x + 128]
            m = crop.mean(axis=(0, 1))
            lum = float(m.mean())
            tone = m / max(lum, 1e-3)
            if (f + r) % 2 == 1:     # a1 is dark
                c = light * (0.82 + 0.28 * lum) * (0.94 + 0.06 * tone)
            else:
                c = dark * (0.75 + 0.7 * lum) * (0.96 + 0.04 * tone)
            out[f"{FILES[f]}{r + 1}"] = rgb_hex(np.clip(c, 0, 1))
    SQUARE_COLORS_JSON.write_text(json.dumps(out))


# =============================================================================
# 9. STAGE 6: MUSIC ANALYSIS + BEAT TIMELINE
# =============================================================================


def analyze_music() -> Dict[str, Any]:
    import librosa
    from scipy.signal import find_peaks

    music = Path(BACKGROUND_MUSIC_PATH).expanduser()
    if not music.is_file():
        die(f"Background music not found: {music}\nSet BACKGROUND_MUSIC_PATH at the top of the script "
            f"(or export CHESS_MUSIC_PATH=/path/to/file.mp3).")
    info(f"Loading {music.name} ...")
    try:
        from mutagen import File as MutagenFile
        mf = MutagenFile(str(music))
        if mf is not None and getattr(mf, "info", None) is not None:
            info(f"mutagen: {mf.info.length:.1f}s, {getattr(mf.info, 'bitrate', 0) // 1000} kbps")
    except Exception:
        pass
    y, sr = librosa.load(str(music), sr=22050, mono=True)
    total = len(y) / sr
    hop = 512
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, beat_frames = librosa.beat.beat_track(onset_envelope=oenv, sr=sr, hop_length=hop, tightness=90)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)
    synthetic_grid = False
    if len(beat_times) < 8:
        synthetic_grid = True
        tempo = tempo if 60 <= tempo <= 180 else 110.0
        beat_times = np.arange(0.0, total, 60.0 / tempo)
        beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop)
        warn("Few beats detected: a regular grid was used (music may be beat-less/ambient).")
    oenv_n = oenv / (oenv.max() or 1.0)
    bs = np.array([oenv_n[min(f, len(oenv_n) - 1)] for f in beat_frames])
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    rms_n = rms / (rms.max() or 1.0)
    # local tempo curve (the track may drift or change tempo)
    ibi = np.diff(beat_times)
    tempo_curve = []
    for k in range(0, max(1, len(ibi) - 4), 4):
        seg = ibi[k:k + 8]
        if len(seg):
            tempo_curve.append({"t": float(beat_times[k]), "bpm": float(60.0 / np.median(seg))})
    # downbeats: pick the 4-beat phase with the most onset energy
    if len(bs) >= 8:
        phase = int(np.argmax([bs[p::4].sum() for p in range(4)]))
    else:
        phase = 0
    downbeat = np.array([(i - phase) % 4 == 0 for i in range(len(beat_times))])
    # strong accents
    thr = float(np.percentile(oenv_n, 92))
    pk, _ = find_peaks(oenv_n, height=thr, distance=int(0.3 * sr / hop))
    accents = [{"t": float(librosa.frames_to_time(p, sr=sr, hop_length=hop)), "strength": float(oenv_n[p])} for p in pk]
    onsets = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, units="time")
    # sections (spectral clustering on MFCCs)
    sections: List[float] = []
    try:
        mf = librosa.feature.mfcc(y=y, sr=sr, hop_length=2048, n_mfcc=13)
        k = int(max(2, min(10, round(total / 18))))
        bnd = librosa.segment.agglomerative(mf, k)
        sections = [float(t) for t in librosa.frames_to_time(bnd, sr=sr, hop_length=2048)]
    except Exception as exc:
        warn(f"section detection skipped: {exc}")
    # energy curve (0.5 s)
    step = int(0.5 * sr / hop)
    energy = [{"t": float(i * hop / sr), "e": float(rms_n[i:i + step].mean())} for i in range(0, len(rms_n), step)]

    # ---- choose the render window -------------------------------------------------------
    D = float(VIDEO_DURATION_SECONDS) if VIDEO_DURATION_SECONDS and VIDEO_DURATION_SECONDS > 0 else total
    D = min(D, total)
    if MUSIC_START_SECONDS is not None:
        start = float(max(0.0, min(MUSIC_START_SECONDS, total - D)))
    elif D >= total - 0.5:
        start = 0.0
    else:
        cands = [float(b) for b, d in zip(beat_times, downbeat) if d and b + D <= total]
        if not cands:
            cands = [0.0]
        def score(s: float) -> float:
            i0, i1 = int(s * sr / hop), int((s + D) * sr / hop)
            return float(rms_n[i0:i1].mean() + 0.6 * oenv_n[i0:i1].mean())
        start = max(cands, key=score)
    rel = [(float(b - start), float(s), bool(d)) for b, s, d in zip(beat_times, bs, downbeat) if start <= b <= start + D]
    timeline = {
        "file": music.name, "total_duration": total, "tempo_global_bpm": tempo, "tempo_curve": tempo_curve,
        "synthetic_grid": synthetic_grid, "window": {"start": start, "duration": D},
        "beats": [{"t": float(b), "strength": float(s), "downbeat": bool(d)}
                  for b, s, d in zip(beat_times, bs, downbeat)],
        "accents": accents, "onset_count": int(len(onsets)), "sections": sections, "energy": energy,
        "window_beats": [{"t": t, "strength": s, "downbeat": d} for t, s, d in rel],
        "window_accents": [{"t": a["t"] - start, "strength": a["strength"]} for a in accents
                           if start <= a["t"] <= start + D],
    }
    BEAT_JSON.write_text(json.dumps(timeline, indent=1))
    info(f"Track length {total:.1f}s | global tempo ~{tempo:.1f} BPM | {len(beat_times)} beats | "
         f"{len(accents)} strong accents | {len(sections)} sections")
    info(f"Using window {start:.2f}s -> {start + D:.2f}s ({D:.1f}s, {len(rel)} beats). "
         f"Saved {BEAT_JSON.relative_to(PROJECT_DIR)}")
    return timeline


# =============================================================================
# 10. SCENE PLANNER: music + reference style -> deterministic animation/SFX plan
# =============================================================================


def sq_xy(name: str) -> List[float]:
    return [FILES.index(name[0]) - 3.5, int(name[1]) - 4.5]


class BeatGrid:
    def __init__(self, beats: List[Dict[str, Any]], accents: List[Dict[str, Any]], D: float, fps: int):
        self.D, self.fps = D, fps
        self.t = np.array([b["t"] for b in beats], dtype=float)
        self.s = np.array([b["strength"] for b in beats], dtype=float)
        self.down = np.array([b["downbeat"] for b in beats], dtype=bool)
        if len(self.t) < 4:
            self.t = np.arange(0.5, D, 0.5)
            self.s = np.ones_like(self.t) * 0.5
            self.down = np.arange(len(self.t)) % 4 == 0
        thr = np.percentile(self.s, 65)
        self.major_mask = self.down | (self.s >= thr)
        self.accents = accents

    def snap(self, t: float) -> float:
        return round(t * self.fps) / self.fps

    def nearest(self, t: float, major: bool = False) -> float:
        arr = self.t[self.major_mask] if major and self.major_mask.sum() else self.t
        return self.snap(float(arr[np.argmin(np.abs(arr - t))]))

    def strength_at(self, t: float) -> float:
        return float(self.s[np.argmin(np.abs(self.t - t))])

    def next_after(self, t: float) -> float:
        later = self.t[self.t > t]
        return self.snap(float(later[0])) if len(later) else self.snap(min(self.D - 0.5, t + 0.6))

    def between(self, t0: float, t1: float, n: int) -> List[float]:
        """n times on musical beats in (t0, t1]; subdivides beats when the section is too short."""
        pool = [float(b) for b in self.t if t0 < b <= t1 + 1e-6]
        guard = 0
        while len(pool) < n and guard < 4:
            guard += 1
            anchors = [t0] + pool
            pool = sorted(set(pool + [(a + b) / 2 for a, b in zip(anchors[:-1], anchors[1:])]))
        if len(pool) < n:
            pool = list(np.linspace(t0, t1, n + 1)[1:])
        idx = np.linspace(0, len(pool) - 1, n).round().astype(int)
        out = [self.snap(pool[i]) for i in idx]
        for i in range(1, len(out)):          # strictly increasing
            if out[i] <= out[i - 1]:
                out[i] = out[i - 1] + 1.0 / self.fps
        return out

    def strongest_accent(self, t0: float, t1: float) -> Optional[float]:
        cand = [a for a in self.accents if t0 <= a["t"] <= t1]
        if not cand:
            return None
        return max(cand, key=lambda a: a["strength"])["t"]


def build_scene_plan(timeline: Dict[str, Any], ref: Dict[str, Any], assets: AssetManager) -> Dict[str, Any]:
    w, h, fps, preset = render_geometry()
    D = timeline["window"]["duration"]
    if D < 10:
        die("The video must be at least 10 seconds long to tell the story (increase VIDEO_DURATION_SECONDS).")
    grid = BeatGrid(timeline["window_beats"], timeline["window_accents"], D, fps)
    snap = grid.snap
    accent = ref.get("accent") or "#E3B04B"
    danger = "#E0343B"
    avg_shot = float(ref.get("avg_shot_length") or 2.0) if ref.get("available") else 2.0
    cut_every = 1 if avg_shot < 1.6 else 2

    # ---------- act boundaries on musical structure ---------------------------------------
    a1 = grid.nearest(0.17 * D, major=True)
    a2 = grid.nearest(0.42 * D, major=True)
    acc = grid.strongest_accent(0.66 * D, 0.80 * D)
    mate_t = grid.nearest(acc if acc is not None else 0.72 * D, major=False)
    if not (a1 >= 1.5 and a2 >= a1 + 2.5 and mate_t >= a2 + 3.8 and mate_t <= D - 3.0):
        a1, a2, mate_t = snap(0.17 * D), snap(0.40 * D), snap(0.72 * D)
        a1, a2, mate_t = grid.nearest(a1, True), grid.nearest(a2, True), grid.nearest(mate_t)
    topple_t = grid.next_after(mate_t + 0.9)
    acts = [{"name": "Awakening", "t0": 0.0, "t1": a1}, {"name": "The Army", "t0": a1, "t1": a2},
            {"name": "The Game", "t0": a2, "t1": mate_t}, {"name": "Checkmate", "t0": mate_t, "t1": D}]

    # ---------- pieces ---------------------------------------------------------------------
    back = ["R", "N", "B", "Q", "K", "B", "N", "R"]
    pieces: List[Dict[str, Any]] = []
    for colour, back_rank, pawn_rank in (("w", 1, 2), ("b", 8, 7)):
        for f in range(8):
            pieces.append({"id": f"{colour}{back[f]}{FILES[f]}", "type": back[f], "color": colour,
                           "sq": f"{FILES[f]}{back_rank}"})
            pieces.append({"id": f"{colour}P{FILES[f]}", "type": "P", "color": colour, "sq": f"{FILES[f]}{pawn_rank}"})
    appear: List[Dict[str, Any]] = []
    sfx: List[Dict[str, Any]] = []
    flashes: List[Dict[str, Any]] = []
    punches: List[float] = []
    shakes: List[Dict[str, float]] = []

    def shake(t: float, amp: float, tau: float = 0.3, omega: float = 55.0) -> None:
        """Damped impact shake: amp * exp(-dt/tau) * sin(omega*dt)  (starts and ends at exactly zero)."""
        if 0.0 <= t < D:
            shakes.append({"t": round(t, 4), "amp": amp, "tau": tau, "omega": omega})

    highlights: List[Dict[str, Any]] = []

    def add_sfx(eid: str, scene: str, key: str, t: float, vol: float, assoc: str, **kw: Any) -> None:
        if 0.0 <= t <= D - 0.05:
            sfx.append({"id": eid, "scene": scene, "key": key, "t": round(t, 4), "volume": vol,
                        "fade_in": kw.get("fade_in", 0.0), "fade_out": kw.get("fade_out", 0.08),
                        "max_duration": kw.get("max_duration"), "pitch": kw.get("pitch"),
                        "lowpass": kw.get("lowpass"), "associated": assoc})

    def rise(pid: str, t_land: float, dur: float = 0.5) -> None:
        appear.append({"piece": pid, "t0": max(0.0, round(t_land - dur, 4)), "t1": round(t_land, 4)})

    # ---------- Act 1: board reveal + two kings ---------------------------------------------
    k1 = grid.nearest(0.5 * a1)
    if k1 >= a1 - 0.5 or k1 < 1.0:
        k1 = snap(0.5 * a1)
    rise("wKe", k1, 0.6)
    rise("bKe", a1, 0.6)
    add_sfx("act1_board_sweep", "Awakening", "sweep", 0.0, 0.35, "board_reveal", max_duration=1.4)
    add_sfx("act1_wk_whoosh", "Awakening", "whoosh", k1 - 0.45, 0.45, "white_king_rise")
    add_sfx("act1_wk_impact", "Awakening", "impact", k1, 0.5, "white_king_rise", pitch=0.85, lowpass=2500)
    add_sfx("act1_wk_place", "Awakening", "place", k1, 0.55, "white_king_rise")
    add_sfx("act1_bk_whoosh", "Awakening", "whoosh", a1 - 0.45, 0.45, "black_king_rise")
    add_sfx("act1_bk_impact", "Awakening", "impact", a1, 0.65, "black_king_rise", pitch=0.8, lowpass=2500)
    add_sfx("act1_bk_ping", "Awakening", "ping", a1, 0.35, "black_king_rise")
    flashes += [{"t": 0.0, "strength": 0.0}, {"t": k1, "strength": 0.25}, {"t": a1, "strength": 0.5}]
    punches += [k1, a1]
    shake(k1, 0.45); shake(a1, 0.8)

    # ---------- Act 2: the armies rise on the beat --------------------------------------------
    order_back = ["a", "h", "b", "g", "c", "f"]
    groups: List[Tuple[str, List[str]]] = [
        ("white queen", ["wQd"]),
        ("white back rank", [f"w{back[FILES.index(f)]}{f}" for f in order_back]),
        ("white pawns", [f"wP{f}" for f in FILES]),
        ("black queen", ["bQd"]),
        ("black back rank", [f"b{back[FILES.index(f)]}{f}" for f in order_back]),
        ("black pawns", [f"bP{f}" for f in FILES]),
    ]
    g_times = grid.between(a1, a2, len(groups))
    for gi, ((gname, ids), gt) in enumerate(zip(groups, g_times)):
        n = len(ids)
        for i, pid in enumerate(ids):
            rise(pid, gt - (n - 1 - i) * 0.06, 0.45)
        big = "queen" in gname
        add_sfx(f"act2_g{gi}_whoosh", "The Army", "whoosh", gt - 0.4, 0.55 if big else 0.32, gname)
        add_sfx(f"act2_g{gi}_place", "The Army", "place", gt, 0.6 if big else 0.42, gname)
        if big:
            add_sfx(f"act2_g{gi}_impact", "The Army", "impact", gt, 0.55, gname, pitch=0.9, lowpass=3000)
            flashes.append({"t": gt, "strength": 0.4})
        elif gi == 2 or gi == 5:
            flashes.append({"t": gt, "strength": 0.18})
        punches.append(gt)
        shake(gt, 1.0 if big else 0.3, 0.32)
    add_sfx("act2_sweep", "The Army", "sweep", a1 + 0.05, 0.3, "act_transition", max_duration=1.3)
    flashes.append({"t": a1 + 0.0, "strength": 0.0})

    # ---------- Act 3: a real game - Scholar's mate (all moves legal) ------------------------------
    game = [("wPe", "e2", "e4", 0.0, None, "1.e4"), ("bPe", "e7", "e5", 0.0, None, "1...e5"),
            ("wQd", "d1", "h5", 0.0, None, "2.Qh5"), ("bNb", "b8", "c6", 0.9, None, "2...Nc6"),
            ("wBf", "f1", "c4", 0.0, None, "3.Bc4"), ("bNg", "g8", "f6", 0.9, None, "3...Nf6"),
            ("wQd", "h5", "f7", 0.0, "bPf", "4.Qxf7#")]
    m_times = grid.between(a2, mate_t - 0.0, len(game))
    m_times[-1] = mate_t
    moves: List[Dict[str, Any]] = []
    prev_t = a2
    for i, ((pid, fr, to, hop, cap, san), tt) in enumerate(zip(game, m_times)):
        dur = max(0.2, min(0.6, 0.8 * (tt - prev_t)))
        moves.append({"piece": pid, "t0": round(tt - dur, 4), "t1": round(tt, 4), "from": sq_xy(fr),
                      "to": sq_xy(to), "hop": hop, "capture": cap, "san": san, "from_sq": fr, "to_sq": to})
        highlights.append({"sq": fr, "t0": round(tt - dur, 4), "t1": round(tt + 0.5, 4), "color": accent, "peak": 0.35})
        highlights.append({"sq": to, "t0": round(tt - 0.1, 4), "t1": round(tt + 0.9, 4), "color": accent, "peak": 0.55})
        is_mate = cap is not None
        add_sfx(f"act3_m{i}_slide", "The Game", "slide", tt - dur, 0.28, san, max_duration=0.4)
        add_sfx(f"act3_m{i}_{'capture' if is_mate else 'place'}", "The Game", "capture" if is_mate else "place",
                tt, 0.9 if is_mate else 0.6, san)
        if hop > 0:
            add_sfx(f"act3_m{i}_hop", "The Game", "whoosh", tt - dur, 0.2, san, max_duration=0.5)
        punches.append(tt)
        shake(tt, 0.4 if hop > 0 else 0.28)
        if i % cut_every == 0 and not is_mate:
            flashes.append({"t": tt, "strength": 0.14 if grid.strength_at(tt) > 0.5 else 0.08})
        prev_t = tt
    # clock ticks building tension before the mating blow
    pre = [float(b) for b in grid.t if m_times[-2] + 0.3 < b < mate_t - 0.2]
    tick_times = [grid.snap(b) for b in pre[-2:]]
    for i, tk in enumerate(tick_times):
        add_sfx(f"act3_tick{i}", "The Game", "tick", tk, 0.55, "king_square_pulse")
        highlights.append({"sq": "e8", "t0": tk, "t1": tk + 0.25, "color": danger, "peak": 0.45})
    add_sfx("act3_riser", "The Game", "sweep", mate_t - 1.45, 0.35, "mate_buildup", max_duration=1.5)

    # ---------- Act 4: checkmate ---------------------------------------------------------------------
    dissolve = [{"piece": "bPf", "t0": round(mate_t, 4), "t1": round(mate_t + 0.35, 4)}]
    add_sfx("act4_mate_sub", "Checkmate", "sub", mate_t, 0.85, "checkmate", max_duration=1.8)
    add_sfx("act4_mate_impact", "Checkmate", "impact", mate_t, 0.9, "checkmate", pitch=0.78, lowpass=3200, max_duration=1.3)
    add_sfx("act4_mate_ping", "Checkmate", "ping", mate_t + 0.02, 0.4, "checkmate")
    flashes.append({"t": mate_t, "strength": 0.95})
    shake(mate_t, 2.3, 0.4, 48.0)
    shake(mate_t + 0.16, 1.0, 0.3, 72.0)
    highlights.append({"sq": "e8", "t0": mate_t, "t1": D, "color": danger, "peak": 0.7, "pulse": True})
    tdur = min(0.8, topple_t - mate_t - 0.1)
    topple = [{"piece": "bKe", "t0": round(topple_t - tdur, 4), "t1": round(topple_t, 4), "angle": 80.0}]
    add_sfx("act4_topple_whoosh", "Checkmate", "whoosh", topple_t - tdur, 0.35, "king_topples")
    add_sfx("act4_topple_place", "Checkmate", "place", topple_t, 0.8, "king_topples")
    add_sfx("act4_topple_ping", "Checkmate", "ping", topple_t, 0.45, "king_topples")
    add_sfx("act4_topple_sub", "Checkmate", "sub", topple_t, 0.5, "king_topples", max_duration=1.5)
    flashes.append({"t": topple_t, "strength": 0.3})
    shake(topple_t, 1.2, 0.35, 55.0)
    punches.append(topple_t)
    final_t = D - 0.9
    add_sfx("act4_final_sweep", "Checkmate", "sweep", max(topple_t + 0.5, final_t - 1.2), 0.3, "final_fade", max_duration=1.5)
    burst = {"t": mate_t, "origin": sq_xy("f7") + [0.8]}

    # ---------- camera channels --------------------------------------------------------------------
    cam: Dict[str, List[List[float]]] = {k: [] for k in ("phi", "theta", "zoom", "cx", "cy", "cz")}

    def K(ch: str, t: float, v: float) -> None:
        cam[ch].append([float(t), float(v)])

    def C(t: float, x: float, y: float, z: float = 0.0) -> None:
        K("cx", t, x); K("cy", t, y); K("cz", t, z)

    wk, bk = sq_xy("e1"), sq_xy("e8")
    # act 1
    K("phi", 0, 70); K("phi", k1 - 0.5, 56); K("phi", k1 + 0.3, 74); K("phi", a1 - 0.6, 72); K("phi", a1 + 0.5, 62)
    K("theta", 0, -100); K("theta", k1, -92); K("theta", a1, -70)
    K("zoom", 0, 0.42); K("zoom", k1 - 0.55, 0.62); K("zoom", k1 + 0.15, 1.9); K("zoom", a1 - 0.7, 1.7)
    K("zoom", a1 + 0.1, 2.0); K("zoom", a1 + 1.0, 0.85)
    C(0, 0, 0, 0); C(k1 - 0.5, wk[0], wk[1], 0.9); C(k1 + 0.5, wk[0], wk[1], 0.9)
    C(a1 - 0.6, bk[0], bk[1], 0.9); C(a1 + 0.2, bk[0], bk[1], 0.9); C(a1 + 1.2, 0, 0, 0.5)
    # act 2 : a full orbit (theta) + two cinematic cut-ins on the queens
    K("theta", a2, 110)
    K("phi", a2 - 0.2, 48)
    q1, q2 = g_times[0], g_times[3]
    qw, qb = sq_xy("d1"), sq_xy("d8")
    for tq, qp in ((q1, qw), (q2, qb)):
        K("zoom", tq - 0.5, 0.6); K("zoom", tq, 1.55); K("zoom", tq + 0.55, 1.35); K("zoom", tq + 1.2, 0.58)
        C(tq - 0.55, 0, 0, 0.5); C(tq, qp[0], qp[1], 1.0); C(tq + 0.55, qp[0], qp[1], 1.0); C(tq + 1.2, 0, 0, 0.5)
    # act 3 : orbit finishes behind white, per-move framing
    K("theta", mate_t - 1.6, 268); K("phi", a2 + 1.5, 58); K("phi", mate_t - 1.2, 66)
    zooms = [0.8, 1.0, 0.72, 1.05, 0.8, 1.1]
    for i, mv in enumerate(moves[:-1]):
        tt = mv["t1"]
        tx, ty = mv["to"]
        z = zooms[i % len(zooms)]
        K("zoom", tt - 0.45, z * 0.92); K("zoom", tt, z)
        C(tt - 0.5, 0.45 * tx, 0.45 * ty, 0.5); C(tt, 0.5 * tx, 0.5 * ty, 0.55)
    # act 4 : dolly into the king, extreme close-up, slow hero pull-back
    f7 = sq_xy("f7")
    K("zoom", mate_t - 0.8, 0.95); K("zoom", mate_t, 1.75); K("zoom", topple_t - 0.4, 2.3)
    K("zoom", topple_t + 0.4, 2.0); K("zoom", D - 0.9, 0.46); K("zoom", D, 0.44)
    C(mate_t - 0.85, 0.5, 1.2, 0.6); C(mate_t, 1.0, 3.0, 1.0); C(topple_t - 0.4, bk[0], bk[1], 1.0)
    C(topple_t + 0.5, bk[0], bk[1], 0.9); C(D - 0.9, 0, 0.8, -1.1); C(D, 0, 0.8, -1.1)
    K("phi", mate_t, 70); K("phi", topple_t, 74); K("phi", D - 0.9, 60); K("phi", D, 58)
    K("theta", mate_t + 0.4, 250); K("theta", topple_t, 255); K("theta", D, 330)
    for ch in cam:                                      # sort + strictly increasing + clamp to [0, D]
        pts = sorted(cam[ch], key=lambda p: p[0])
        clean: List[List[float]] = []
        for t, v in pts:
            t = min(max(t, 0.0), D)
            if clean and t <= clean[-1][0] + 1e-3:
                t = clean[-1][0] + 1e-3
            clean.append([round(t, 4), round(v, 4)])
        if clean[0][0] > 0:
            clean.insert(0, [0.0, clean[0][1]])
        if clean[-1][0] < D:
            clean.append([D, clean[-1][1]])
        cam[ch] = clean

    sfx.sort(key=lambda e: e["t"])
    plan = {
        "duration": D, "fps": fps, "render": {"width": w, "height": h, "quality": RENDER_QUALITY},
        "piece_resolution": list(preset["piece_res"]), "accent": accent, "danger": danger,
        "reference_used": bool(ref.get("available")), "avg_shot_length_reference": avg_shot,
        "acts": acts, "beats": [[b["t"], b["strength"]] for b in timeline["window_beats"]],
        "pieces": pieces, "appear": appear, "moves": moves, "dissolve": dissolve, "topple": topple,
        "highlights": highlights, "flashes": flashes, "shakes": shakes, "punches": sorted(set(round(p, 4) for p in punches)),
        "burst": burst, "mate_t": mate_t, "topple_t": topple_t, "camera": cam,
        "sfx_events": sfx, "music_window": timeline["window"],
    }
    PLAN_JSON.write_text(json.dumps(plan, indent=1))
    SFX_JSON.write_text(json.dumps({"events": sfx, "files": {k: str(v.relative_to(PROJECT_DIR))
                                                              for k, v in assets.sfx.items()}}, indent=1))
    info("Acts: " + " | ".join(f"{a['name']} {a['t0']:.1f}-{a['t1']:.1f}s" for a in acts))
    info(f"Checkmate lands at {mate_t:.2f}s (strong musical accent); {len(sfx)} sound-effect events planned")
    info(f"Plan saved: {PLAN_JSON.relative_to(PROJECT_DIR)}, {SFX_JSON.relative_to(PROJECT_DIR)}")
    return plan


# =============================================================================
# 11. MANIM SCENE (same file; rendered by `manim render <this file> ChessCinematicScene`)
# =============================================================================
if MANIM_AVAILABLE:
    from scipy.interpolate import PchipInterpolator

    def _c01(x: float) -> float:
        return 0.0 if x < 0 else 1.0 if x > 1 else float(x)

    def _smooth(x: float) -> float:
        x = _c01(x)
        return x * x * (3 - 2 * x)

    def _ease_out_back(x: float) -> float:
        x = _c01(x)
        c1 = 1.2
        c3 = c1 + 1
        return 1 + c3 * (x - 1) ** 3 + c1 * (x - 1) ** 2

    def _ease_io(x: float) -> float:
        x = _c01(x)
        return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2

    def _topple_curve(a: float) -> float:
        a = _c01(a)
        if a < 0.85:
            return (a / 0.85) ** 2
        return 1.0 - 0.045 * math.sin(math.pi * (a - 0.85) / 0.15)

    def _rot_x(a: float):
        c, s = math.cos(a), math.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def _rot_z(a: float):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    # ---- procedural piece silhouettes (r, z) in board squares; used only if the model is unavailable ----
    PROC_PROFILES = {
        "P": [(0, 0), (.36, 0), (.37, .1), (.27, .16), (.15, .5), (.23, .56), (.13, .64), (.2, .7), (.25, .86), (.2, 1.0),
              (.1, 1.12), (0, 1.16)],
        "R": [(0, 0), (.4, 0), (.41, .12), (.3, .2), (.22, .9), (.31, 1.0), (.33, 1.12), (.33, 1.45), (.24, 1.45),
              (.24, 1.35), (0, 1.35)],
        "B": [(0, 0), (.4, 0), (.41, .12), (.3, .2), (.16, .7), (.26, .78), (.14, .86), (.25, 1.1), (.24, 1.4),
              (.12, 1.8), (.1, 1.84), (.1, 1.98), (0, 2.04)],
        "Q": [(0, 0), (.42, 0), (.43, .12), (.32, .2), (.17, .8), (.28, .9), (.16, 1.0), (.3, 1.4), (.34, 1.7),
              (.2, 1.78), (.2, 1.92), (.1, 1.98), (.11, 2.2), (0, 2.26)],
        "K": [(0, 0), (.42, 0), (.43, .12), (.32, .2), (.18, .8), (.29, .9), (.17, 1.0), (.3, 1.45), (.33, 1.7),
              (.2, 1.8), (.1, 1.9), (.08, 2.15), (.2, 2.15), (.2, 2.25), (.08, 2.25), (.08, 2.4), (0, 2.42)],
        "N": [(0, 0), (.4, 0), (.41, .12), (.3, .2), (.24, .6), (.22, .85), (.12, .9), (0, .9)],
    }
    PROC_HEIGHT = {"P": 1.16, "R": 1.45, "B": 2.04, "Q": 2.26, "K": 2.42, "N": 0.9}
    HEIGHT_SCALE = 0.88
    COLOR_WHITE = "#EDE4D0"
    COLOR_BLACK = "#2A2C37"
    PIECE_SHADOW = "#000000"

    class ChessCinematicScene(ThreeDScene):
        """Everything is a pure function of the clock t, so frame k is exactly at k/fps and
        every animation event lands on the planned beat time (frame-accurate A/V sync)."""

        # ------------------------------------------------------------------ setup
        def construct(self):
            if "opengl" in str(config.renderer).lower() and os.environ.get("CHESS_ALLOW_OPENGL_SCENE") != "1":
                raise RuntimeError("This scene uses Cairo-only 3D features (z_index_group, fixed-in-frame mobjects); "
                                   "render it with --renderer cairo.")
            self.plan = json.loads(PLAN_JSON.read_text())
            self.D = float(self.plan["duration"])
            self.fps = int(self.plan["fps"])
            self.accent = self.plan["accent"]
            self.danger = self.plan["danger"]
            n_total = int(round(self.D * self.fps))
            f0 = max(0, int(os.environ.get("CHESS_FRAME_START", "0") or 0))      # parallel worker: first frame
            fc = int(os.environ.get("CHESS_FRAME_COUNT", "0") or 0)              # parallel worker: frame count
            if fc <= 0 or f0 + fc > n_total:
                fc = n_total - f0
            self.t = f0 / self.fps
            self.beats = np.array(self.plan["beats"], dtype=float).reshape(-1, 2)
            # The clock (the only mobject with an updater) MUST be added first: Manim treats every
            # mobject before the first updater-bearing one as static and bakes it into one image.
            clock = Mobject()
            clock.add_updater(self._tick)
            self.add(clock)
            self._setup_camera()
            self._build_board()
            self._build_pieces()
            self._build_highlights()
            self._build_fx()
            self._compile_events()
            self._tick(clock, 0.0)
            self.wait((fc - 0.5) / self.fps, frozen_frame=False)

        def _setup_camera(self):
            self.set_camera_orientation(phi=8 * DEGREES, theta=-100 * DEGREES, zoom=0.4, focal_distance=16)
            self.camera.shading_factor = 0.45
            try:                                       # dark cinematic backdrop (exact pixel size)
                if BACKGROUND_PNG.exists():
                    self.camera.background_image = str(BACKGROUND_PNG)
                    self.camera.init_background()
                    self.camera.reset()
            except Exception as exc:
                print(f"[scene] background image skipped: {exc}", flush=True)
                self.camera.background_color = "#05060A"
            cam = self.plan["camera"]
            self.cam_f = {}
            for ch, pts in cam.items():
                arr = np.array(pts, dtype=float)
                self.cam_f[ch] = PchipInterpolator(arr[:, 0], arr[:, 1], extrapolate=True)

        # ------------------------------------------------------------------ board, table, floor
        def _prism(self, dims, pos, color, fade=True, group=None, cell=1.25):
            """Box built from small quads with outward normals. Manim's Cairo painter's algorithm sorts whole
            faces by their centre, which produced stray triangles, legs poking through the frame and thin
            lines on the big table/frame faces. Here every face is cut into cells <= 1.25 units and the faces
            that look away from the camera are hidden each frame (see _update_solids)."""
            dx, dy, dz = [float(v) for v in dims]
            cx, cy, cz = [float(v) for v in pos]
            half = np.array([dx, dy, dz]) / 2.0
            centre = np.array([cx, cy, cz])
            specs = [((1, 0, 0), 1, 2, dy, dz), ((-1, 0, 0), 1, 2, dy, dz),
                     ((0, 1, 0), 0, 2, dx, dz), ((0, -1, 0), 0, 2, dx, dz),
                     ((0, 0, 1), 0, 1, dx, dy), ((0, 0, -1), 0, 1, dx, dy)]
            faces = []
            for nrm, ua, va, su, sv in specs:
                n = np.array(nrm, dtype=float)
                fa = int(np.argmax(np.abs(n)))
                fixed = centre[fa] + n[fa] * half[fa]
                nu, nv = max(1, int(math.ceil(su / cell - 1e-9))), max(1, int(math.ceil(sv / cell - 1e-9)))
                u0, v0 = centre[ua] - su / 2.0, centre[va] - sv / 2.0
                polys = []
                for i in range(nu):
                    for j in range(nv):
                        us = (u0 + su * i / nu, u0 + su * (i + 1) / nu)
                        vs = (v0 + sv * j / nv, v0 + sv * (j + 1) / nv)
                        pts = []
                        for uu, vv in ((us[0], vs[0]), (us[1], vs[0]), (us[1], vs[1]), (us[0], vs[1])):
                            p = np.zeros(3)
                            p[fa], p[ua], p[va] = fixed, uu, vv
                            pts.append(p)
                        if float(np.dot(np.cross(pts[1] - pts[0], pts[2] - pts[1]), n)) < 0:   # wind counter-clockwise seen from outside
                            pts.reverse()
                        poly = Polygon(*pts, fill_color=color, fill_opacity=0.0, stroke_color=color,
                                       stroke_width=0.5, stroke_opacity=0.0)
                        poly.shade_in_3d = True
                        if group is not None:
                            poly.z_index_group = group      # whole box sorts as one block (see _build_table)
                        self.add(poly)
                        polys.append(poly)
                faces.append({"n": n, "c": centre + n * half, "polys": polys, "op": -1.0})
            self.solids.append(faces)

        def _build_board(self):
            geo = {"H": 4.7, "TH": 0.55}
            try:                                   # border width / thickness measured on the downloaded board model
                pj = json.loads(PROFILE_JSON.read_text())
                if "board" in pj:
                    geo["H"] = max(4.4, min(6.5, float(pj["board"]["half_extent"])))
                    geo["TH"] = max(0.3, min(0.8, float(pj["board"]["thickness"])))
            except Exception:
                pass
            H, TH, TOP, LEG = geo["H"], geo["TH"], 0.35, 2.7
            self.floor_z = -(TH + TOP + LEG)
            self.fade_items = []                   # (mobject, max_fill_opacity, stroke_width, max_stroke_opacity)
            self.solids = []                       # boxes with per-frame back-face culling (see _prism)
            colors = {}
            if SQUARE_COLORS_JSON.exists():
                colors = json.loads(SQUARE_COLORS_JSON.read_text())
            self.tiles = []
            span = max(1.0, self.plan["acts"][0]["t1"] * 0.62)
            self.board_span = span
            # --- floor (textured tiles lit by a pool of light) + contact shadow
            self._build_floor()
            # --- underlay (drawn before the squares, hides the void under the board)
            under = Square(side_length=8.0).set_fill("#0B0B0E", opacity=0.0).set_stroke(width=0)
            under.shade_in_3d = True
            under.z_index_group = Point([0, 0, -1020])
            under.move_to([0, 0, -0.04])
            self.add(under)
            self.fade_items.append((under, 1.0, 0, 0.0))
            back_group = Point([0, 0, -1000])
            for f in range(8):
                for r in range(8):
                    name = f"{FILES[f]}{r + 1}"
                    col = colors.get(name, "#CFC8B8" if (f + r) % 2 else "#1F2029")
                    x, y = f - 3.5, r - 3.5
                    sq = Square(side_length=1.0).set_fill(col, opacity=0.0).set_stroke(col, width=0.6, opacity=0.0)
                    sq.shade_in_3d = True
                    sq.z_index_group = back_group
                    sq.move_to([x, y, 0])
                    base = sq.points.copy()
                    dist = math.hypot(x, y) / 5.0
                    self.tiles.append({"mob": sq, "base": base, "delay": dist * span, "col": col, "done": False})
                    self.add(sq)
            wood = self._texture_colour(TEXTURES_DIR / "wood.jpg", "#3A2315")
            dark = rgb_hex([c * 0.62 for c in hex_rgb(wood)])
            # --- board frame (dimensions from the downloaded model), then the table it stands on
            w, cc = H - 4.0, (H + 4.0) / 2
            for dims, pos in (((2 * H, w, TH), (0, cc, -TH / 2)), ((2 * H, w, TH), (0, -cc, -TH / 2)),
                              ((w, 8.0, TH), (cc, 0, -TH / 2)), ((w, 8.0, TH), (-cc, 0, -TH / 2))):
                self._prism(dims, pos, wood)
            inlay = Square(side_length=8.06).set_fill(opacity=0).set_stroke("#B8923A", width=3, opacity=0.0)
            inlay.shade_in_3d = True
            inlay.z_index_group = Point([0, 0, -990])
            inlay.move_to([0, 0, 0.004])
            self.add(inlay)
            self.fade_items.append((inlay, 0.0, 3, 1.0))
            self._build_table(H, TH, TOP, LEG, dark)

        def _build_table(self, H, TH, TOP, LEG, dark):
            if TABLE_JSON.exists():                # downloaded + converted table model
                try:
                    m = json.loads(TABLE_JSON.read_text())
                    V = np.array(m["vertices"], dtype=float)
                    zmax = max(float(V[:, 2].max()), 1e-3)
                    V[:, :2] *= (H + 1.0)
                    V[:, 2] = V[:, 2] / zmax * (TH + TOP + LEG) + self.floor_z
                    tris = []
                    for a_, b_, c_ in m["faces"]:
                        p_ = Polygon(V[a_], V[b_], V[c_], fill_color=dark, fill_opacity=0.0, stroke_color=dark, stroke_width=0.4)
                        p_.shade_in_3d = True
                        tris.append(p_)
                    grp = VGroup(*tris)
                    self.add(grp)
                    self.fade_items.append((grp, 1.0, 1, 1.0))
                    self.table_from_model = True
                    return
                except Exception as exc:
                    print(f"[scene] table model unusable ({exc}); procedural table", flush=True)
            self.table_from_model = False
            ow, iw = H + 1.0, H - 0.4
            rw = ow - iw
            cz = -TH - TOP / 2
            cc = (ow + iw) / 2
            # Depth order, back to front: floor -1100, floor shadow -1090, LEGS -1060, RAILS -1050,
            # underlay -1020, squares -1000, board frame, pieces. The squares are forced to the back, so the legs
            # used to be painted on top of the board (they poked through). Both are convex boxes whose hidden
            # faces are culled, so sorting each box as one block is exact and the saw-tooth edges disappear.
            leg_group, rail_group = Point([0, 0, -1060]), Point([0, 0, -1050])
            for dims, pos in (((2 * ow, rw, TOP), (0, cc, cz)), ((2 * ow, rw, TOP), (0, -cc, cz)),
                              ((rw, 2 * iw, TOP), (cc, 0, cz)), ((rw, 2 * iw, TOP), (-cc, 0, cz))):
                self._prism(dims, pos, dark, group=rail_group, cell=99.0)
            lg = H + 0.35
            for sx in (-1, 1):
                for sy in (-1, 1):
                    self._prism((0.7, 0.7, LEG), (sx * lg, sy * lg, -TH - TOP - LEG / 2), dark, group=leg_group, cell=99.0)

        def _build_floor(self):
            n, tile, cols, alphas = 14, 1.45, None, None
            if FLOOR_COLORS_JSON.exists():
                try:
                    fc = json.loads(FLOOR_COLORS_JSON.read_text())
                    n, tile, cols, alphas = fc["n"], fc["tile"], fc["colors"], fc.get("alpha")
                except Exception:
                    cols = None
            grp = Point([0, 0, -1100])
            for j in range(n):
                for i in range(n):
                    x, y = (i - n / 2 + 0.5) * tile, (j - n / 2 + 0.5) * tile
                    col = cols[j * n + i] if cols else rgb_hex([0.05, 0.04, 0.035])
                    sq = Square(side_length=tile * 1.015).set_fill(col, opacity=0.0).set_stroke(col, width=0.5, opacity=0.0)
                    sq.shade_in_3d = True
                    sq.z_index_group = grp
                    sq.move_to([x, y, self.floor_z])
                    self.add(sq)
                    self.fade_items.append((sq, alphas[j * n + i] if alphas else 1.0, 1, alphas[j * n + i] if alphas else 1.0))
            # soft contact shadow: stacked squares with falling size (one hard-edged slab looked like a glass block)
            half = self.plan.get("table_half", 6.2) + 0.6
            layers, sh_group = 9, Point([0, 0, -1090])
            for k in range(layers):
                side = 2 * (half - 1.1 + 3.4 * (layers - 1 - k) / (layers - 1))
                sh = Square(side_length=side).set_fill("#000000", opacity=0.0).set_stroke(width=0)
                sh.shade_in_3d = True
                sh.z_index_group = sh_group
                sh.move_to([0.3, 0.3, self.floor_z + 0.01])
                self.add(sh)
                self.fade_items.append((sh, 0.085, 0, 0.0))

        @staticmethod
        def _texture_colour(path: Path, fallback: str) -> str:
            try:
                from PIL import Image
                arr = np.asarray(Image.open(path).convert("RGB").resize((32, 32)), dtype=np.float32) / 255.0
                m = arr.mean(axis=(0, 1))
                m = m / max(m.max(), 1e-3) * 0.32
                return rgb_hex(np.clip(m, 0.05, 0.5))
            except Exception:
                return fallback

        # ------------------------------------------------------------------ pieces
        def _lathe(self, pts, color, res):
            P = np.array(pts, dtype=float)
            P[:, 1] *= HEIGHT_SCALE
            seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
            cum = np.concatenate([[0], np.cumsum(seg)])
            S = float(cum[-1])

            def f(u, v):
                s = v * S
                r = np.interp(s, cum, P[:, 0])
                z = np.interp(s, cum, P[:, 1])
                return np.array([r * math.cos(u), r * math.sin(u), z])

            return Surface(f, u_range=[0, TAU], v_range=[0, 1], resolution=(res[0], res[1]), fill_color=color,
                           fill_opacity=1, checkerboard_colors=False, stroke_color=color, stroke_width=0.4)

        def _procedural_knight(self, color, res):
            body = self._lathe([(r, z) for r, z in PROC_PROFILES["N"]], color, (res[0], max(6, res[1] // 3)))
            def head(u, v):
                th, ph = u, v * PI
                p = np.array([0.20 * math.sin(ph) * math.cos(th), 0.36 * math.sin(ph) * math.sin(th), 0.5 * math.cos(ph)])
                p = _rot_x(-0.38) @ p
                return p + np.array([0, 0.06, 1.35 * HEIGHT_SCALE])
            h = Surface(head, u_range=[0, TAU], v_range=[0, 1], resolution=(res[0], max(8, res[1] // 2)),
                        fill_color=color, fill_opacity=1, checkerboard_colors=False, stroke_color=color, stroke_width=0.4)
            return VGroup(body, h)

        def _mesh_group(self, mesh, color):
            V = np.array(mesh["vertices"], dtype=float)
            V[:, 2] *= HEIGHT_SCALE
            ctr = V.mean(axis=0)
            tris = []
            for a, b, c in mesh["faces"]:
                pa, pb, pc = V[a], V[b], V[c]
                # decimation leaves random winding, and Manim's shading is signed -> random dark/bright facets.
                # Make every triangle face away from the mesh centre.
                if float(np.dot(np.cross(pb - pa, pc - pa), (pa + pb + pc) / 3.0 - ctr)) < 0:
                    pb, pc = pc, pb
                p = Polygon(pa, pb, pc, fill_color=color, fill_opacity=1, stroke_color=color, stroke_width=0.4)
                p.shade_in_3d = True
                tris.append(p)
            return VGroup(*tris)

        def _build_pieces(self):
            profiles = None
            if PROFILE_JSON.exists():
                try:
                    profiles = json.loads(PROFILE_JSON.read_text())
                except Exception:
                    profiles = None
            res = tuple(self.plan["piece_resolution"])
            self.model_used = bool(profiles)
            protos = {}
            for col, hexc in (("w", COLOR_WHITE), ("b", COLOR_BLACK)):
                for kind in "KQRBNP":
                    rr = (max(8, int(res[0] * (0.75 if kind == "P" else 1.0))), res[1])
                    if kind == "N":
                        if profiles and profiles.get("knight_mesh"):
                            g = self._mesh_group(profiles["knight_mesh"], hexc)
                        else:
                            g = self._procedural_knight(hexc, rr)
                    elif profiles and kind in profiles["pieces"]:
                        g = self._lathe(profiles["pieces"][kind]["pts"], hexc, rr)
                    else:
                        g = self._lathe(PROC_PROFILES[kind], hexc, rr)
                    protos[(col, kind)] = g
            self.pieces = {}
            shadow_group = Point([0, 0, -900])
            for p in self.plan["pieces"]:
                mob = protos[(p["color"], p["type"])].copy()
                faces = [m for m in mob.family_members_with_points()]
                for fm in faces:
                    fm.shade_in_3d = True
                shadow = Circle(radius=0.44).set_fill(PIECE_SHADOW, opacity=0.0).set_stroke(width=0)
                shadow.shade_in_3d = True
                shadow.z_index_group = shadow_group
                self.pieces[p["id"]] = {
                    "info": p, "mob": mob, "faces": faces, "base": [f.points.copy() for f in faces],
                    "shadow": shadow, "sh_base": shadow.points.copy(), "shown": False, "state": None,
                    "yaw0": math.pi if (p["type"] == "N" and p["color"] == "b") else 0.0,
                    "xy0": np.array(sq_xy(p["sq"]), dtype=float),
                }

        # ------------------------------------------------------------------ highlights + fx
        def _build_highlights(self):
            self.hl = []
            grp = Point([0, 0, -900 + 1])
            for e in self.plan["highlights"]:
                x, y = FILES.index(e["sq"][0]) - 3.5, int(e["sq"][1]) - 4.5
                sq = Square(side_length=0.94).set_fill(e["color"], opacity=0.0).set_stroke(e["color"], width=2, opacity=0.0)
                sq.shade_in_3d = True
                sq.z_index_group = grp
                sq.move_to([x, y, 0.012])
                self.hl.append({"e": e, "mob": sq, "shown": False})

        def _build_fx(self):
            rng = np.random.default_rng(7)
            fw, fh = float(self.camera.frame_width), float(self.camera.frame_height)   # real camera frame (not config)
            self.fw, self.fh = fw, fh
            self.particles = []
            for _ in range(70):
                r = float(rng.uniform(0.012, 0.045)) * (fw / 4.5)
                d = Dot(radius=r).set_fill("#FFF3D6", opacity=0.0).set_stroke(width=0)
                self.particles.append({"mob": d, "x0": rng.uniform(-fw / 2, fw / 2), "y0": rng.uniform(0, fh),
                                       "vy": rng.uniform(0.08, 0.35), "amp": rng.uniform(0.05, 0.3),
                                       "ph": rng.uniform(0, 6.28), "op": rng.uniform(0.15, 0.6)})
            self.beams = []
            for k in range(3):
                poly = Polygon([-0.1, fh / 2, 0], [0.1, fh / 2, 0], [0.9, -fh / 2, 0], [-0.9, -fh / 2, 0],
                               fill_color=self.accent, fill_opacity=0.0, stroke_width=0)
                self.beams.append({"mob": poly, "x0": (k - 1) * fw * 0.32, "ph": k * 2.1})
            self.flash = Rectangle(width=fw * 1.5, height=fh * 1.5).set_fill("#FFF6E5", opacity=0.0).set_stroke(width=0)
            self.black = Rectangle(width=fw * 1.5, height=fh * 1.5).set_fill("#000000", opacity=1.0).set_stroke(width=0)
            fixed = [b["mob"] for b in self.beams] + [p["mob"] for p in self.particles] + [self.flash, self.black]
            self.add_fixed_in_frame_mobjects(*fixed)
            for m in fixed:
                self.add(m)
            self.burst = []
            b = self.plan["burst"]
            rng2 = np.random.default_rng(11)
            for _ in range(14):
                d = Dot3D(point=ORIGIN, radius=0.05, color="#FFE9B0", resolution=(6, 6))
                v = rng2.normal(size=3)
                v[2] = abs(v[2]) * 1.2 + 1.0
                v = v / np.linalg.norm(v) * rng2.uniform(1.6, 3.4)
                self.burst.append({"mob": d, "v": v, "pos": np.array(d.get_center()), "shown": False})

        def _compile_events(self):
            self.pev = {pid: {"appear": None, "moves": [], "dissolve": None, "topple": None} for pid in self.pieces}
            for e in self.plan["appear"]:
                self.pev[e["piece"]]["appear"] = (e["t0"], e["t1"])
            for m in self.plan["moves"]:
                self.pev[m["piece"]]["moves"].append((m["t0"], m["t1"], np.array(m["from"]), np.array(m["to"]), m["hop"]))
            for d in self.plan["dissolve"]:
                self.pev[d["piece"]]["dissolve"] = (d["t0"], d["t1"])
            for tp in self.plan["topple"]:
                self.pev[tp["piece"]]["topple"] = (tp["t0"], tp["t1"], tp["angle"])
            for ev in self.pev.values():
                ev["moves"].sort(key=lambda m: m[0])

        # ------------------------------------------------------------------ time functions
        def pulse(self, t: float) -> float:
            if len(self.beats) == 0:
                return 0.0
            i = int(np.searchsorted(self.beats[:, 0], t, side="right")) - 1
            best = 0.0
            for j in (i, i - 1):
                if 0 <= j < len(self.beats):
                    age = t - self.beats[j, 0]
                    best = max(best, (0.35 + 0.65 * self.beats[j, 1]) * math.exp(-age / 0.22))
            return min(1.0, best)

        def _decay_sum(self, times, t, tau, cap=1.0):
            s = 0.0
            for p in times:
                if p <= t:
                    s += math.exp(-(t - p) / tau)
            return min(cap, s)

        def _pose(self, pid: str, t: float):
            ev = self.pev[pid]
            if ev["appear"] is None or t < ev["appear"][0]:
                return None
            a0, a1 = ev["appear"]
            x = (t - a0) / max(a1 - a0, 1e-3)
            sz = _ease_out_back(x)
            sxy = 0.5 + 0.5 * _smooth(x * 1.4)
            pos = np.array([self.pieces[pid]["xy0"][0], self.pieces[pid]["xy0"][1], 0.0])
            for (m0, m1, fr, to, hop) in ev["moves"]:
                if t >= m1:
                    pos[:2] = to
                elif t >= m0:
                    a = (t - m0) / (m1 - m0)
                    s = _ease_io(a)
                    pos[:2] = fr + (to - fr) * s
                    pos[2] = (hop * math.sin(math.pi * a) if hop > 0 else 0.18 * math.sin(math.pi * a))
                    break
            yaw, tilt = self.pieces[pid]["yaw0"], 0.0
            if ev["dissolve"]:
                d0, d1 = ev["dissolve"]
                if t >= d1:
                    return None
                if t >= d0:
                    d = (t - d0) / (d1 - d0)
                    sxy *= 1 - d
                    sz *= 1 - d ** 1.5
                    pos[2] += 1.3 * d
                    yaw += 7 * d
            if ev["topple"]:
                t0, t1, ang = ev["topple"]
                tilt = math.radians(ang) * _topple_curve((t - t0) / (t1 - t0)) if t >= t0 else 0.0
            if sz < 0.004:
                return None
            return pos, sxy, max(sz, 0.0), tilt, yaw

        # ------------------------------------------------------------------ per-frame update
        def _tick(self, _m, dt):
            self.t += dt
            t = min(self.t, self.D)
            self._update_camera(t)
            self._update_board(t)
            self._update_pieces(t)
            self._update_highlights(t)
            self._update_fx(t)

        def _update_camera(self, t):
            c = self.cam_f
            phi = float(np.clip(c["phi"](t), 2, 84))
            theta = float(c["theta"](t))
            zoom = float(c["zoom"](t)) * (1 + 0.07 * self._decay_sum(self.plan["punches"], t, 0.18, 1.5))
            dth, dph, dz = self._shake(t)
            theta += dth
            phi = float(np.clip(phi + dph, 2, 84))
            cam = self.camera
            cam.set_phi(phi * DEGREES)
            cam.set_theta(theta * DEGREES)
            cam.set_zoom(max(0.2, zoom))
            cam.frame_center = np.array([float(c["cx"](t)), float(c["cy"](t)), float(c["cz"](t)) + dz])
            ph_, th_ = phi * DEGREES, theta * DEGREES
            self._cam_pos = cam.frame_center + 60.0 * np.array([math.sin(ph_) * math.cos(th_),
                                                               math.sin(ph_) * math.sin(th_), math.cos(ph_)])
            la = (theta - 35) * DEGREES                     # key light follows the camera -> moving highlights
            cam.light_source.move_to(np.array([13 * math.cos(la - PI / 2), 13 * math.sin(la - PI / 2), 12.0]))

        def _update_board(self, t):
            span = self.board_span
            for tile in self.tiles:
                if tile["done"]:
                    continue
                p = _c01((t - tile["delay"]) / 0.5)
                e = _smooth(p)
                m = tile["mob"]
                pts = tile["base"].copy()
                pts[:, 2] -= (1 - e) * 1.2
                m.points = pts
                m.set_fill(tile["col"], opacity=e)
                m.set_stroke(tile["col"], width=0.6, opacity=e)
                if p >= 1.0:
                    tile["done"] = True
            ramp = span * 1.1
            if not getattr(self, "_fade_done", False):
                a = _smooth((t - 0.15) / ramp)
                self._fade_a = a
                for mob, maxop, sw, smax in self.fade_items:
                    mob.set_fill(opacity=a * maxop)
                    if sw:
                        mob.set_stroke(opacity=a * smax)
                if a >= 1.0:
                    self._fade_done = True
            else:
                self._fade_a = 1.0
            self._update_solids(self._fade_a)

        def _update_solids(self, a):
            """Show only the faces of table/frame boxes that look towards the camera."""
            cam = getattr(self, "_cam_pos", None)
            if cam is None:
                return
            for faces in self.solids:
                for f in faces:
                    v = cam - f["c"]
                    vis = float(np.dot(f["n"], v)) / (float(np.linalg.norm(v)) + 1e-9) > -0.04
                    op = a if vis else 0.0
                    if abs(op - f["op"]) < 1e-4:
                        continue
                    f["op"] = op
                    for p in f["polys"]:
                        p.set_fill(opacity=op)
                        p.set_stroke(opacity=op)

        def _shake(self, t):
            """Sum of damped sinusoids; every term starts at 0 and decays to 0 (no lingering jitter)."""
            dth = dph = dz = 0.0
            for e in self.plan.get("shakes", []):
                d = t - e["t"]
                if d < 0 or d > 5 * e["tau"]:
                    continue
                env = e["amp"] * math.exp(-d / e["tau"])
                dth += env * math.sin(e["omega"] * d)
                dph += 0.5 * env * math.sin(0.83 * e["omega"] * d + 1.1)
                dz += 0.02 * env * math.sin(1.2 * e["omega"] * d)
            return max(-3.5, min(3.5, dth)), max(-2.0, min(2.0, dph)), dz

        def _update_pieces(self, t):
            for pid, pc in self.pieces.items():
                pose = self._pose(pid, t)
                if pose is None:
                    if pc["shown"]:
                        self.remove(pc["mob"], pc["shadow"])
                        pc["shown"], pc["state"] = False, None
                    continue
                pos, sxy, sz, tilt, yaw = pose
                key = (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4), round(sxy, 4), round(sz, 4),
                       round(tilt, 4), round(yaw, 4))
                if not pc["shown"]:
                    self.add(pc["shadow"], pc["mob"])
                    pc["shown"] = True
                if key == pc["state"]:
                    continue
                pc["state"] = key
                M = _rot_x(tilt) @ _rot_z(yaw) @ np.diag([sxy, sxy, sz])
                for fm, base in zip(pc["faces"], pc["base"]):
                    fm.points = base @ M.T + pos
                sh = pc["sh_base"] * np.array([sxy, sxy, 1.0]) + np.array([pos[0] + 0.1, pos[1] + 0.1, 0.008])
                pc["shadow"].points = sh
                pc["shadow"].set_fill(PIECE_SHADOW, opacity=0.34 * min(sz, 1.0) / (1.0 + pos[2]))

        def _update_highlights(self, t):
            pu = self.pulse(t)
            for h in self.hl:
                e = h["e"]
                a = _smooth((t - e["t0"]) / 0.1) * (1 - _smooth((t - e["t1"]) / 0.6))
                if e.get("pulse"):
                    a *= 0.65 + 0.35 * pu
                a *= e["peak"]
                if a < 0.004:
                    if h["shown"]:
                        self.remove(h["mob"])
                        h["shown"] = False
                    continue
                if not h["shown"]:
                    self.add(h["mob"])
                    h["shown"] = True
                h["mob"].set_fill(e["color"], opacity=a)
                h["mob"].set_stroke(e["color"], width=2, opacity=min(1.0, a * 1.6))

        def _update_fx(self, t):
            pu = self.pulse(t)
            fw, fh = self.fw, self.fh
            for p in self.particles:
                y = (p["y0"] + p["vy"] * t) % fh - fh / 2
                x = p["x0"] + p["amp"] * math.sin(0.7 * t + p["ph"])
                p["mob"].move_to([x, y, 0])
                p["mob"].set_fill("#FFF3D6", opacity=min(0.9, p["op"] * (0.5 + 1.1 * pu)) * _smooth(t / 1.5))
            for b in self.beams:
                x = b["x0"] + 0.45 * math.sin(0.28 * t + b["ph"])
                b["mob"].move_to([x, 0, 0])
                b["mob"].set_fill(self.accent, opacity=(0.03 + 0.07 * pu) * _smooth(t / 2.0))
            fl = 0.0
            for f in self.plan["flashes"]:
                if f["t"] <= t and f["strength"] > 0:
                    fl += f["strength"] * math.exp(-(t - f["t"]) / 0.13)
            self.flash.set_fill("#FFF6E5", opacity=min(0.5, fl))
            fade_in = 1 - _smooth(t / 0.9)
            fade_out = _smooth((t - (self.D - 0.9)) / 0.9)
            self.black.set_fill("#000000", opacity=max(fade_in, fade_out))
            b = self.plan["burst"]
            tau = t - b["t"]
            for d in self.burst:
                if 0 <= tau < 1.2:
                    pos = np.array(b["origin"]) + d["v"] * tau + np.array([0, 0, -4.0 * tau * tau / 2])
                    pos[2] = max(pos[2], 0.05)
                    if not d["shown"]:
                        self.add(d["mob"])
                        d["shown"] = True
                    d["mob"].move_to(pos)
                elif d["shown"]:
                    self.remove(d["mob"])
                    d["shown"] = False


# =============================================================================
# 12. STAGE 7: RENDER WITH MANIM
# =============================================================================


def probe_opengl() -> Tuple[bool, str]:
    """Tiny 1-second OpenGL test render in a subprocess (with timeout)."""
    probe = TEMP_DIR / "opengl_probe.py"
    pm = TEMP_DIR / "opengl_probe_media"
    shutil.rmtree(pm, ignore_errors=True)
    probe.write_text("from manim import *\nclass ProbeScene(Scene):\n    def construct(self):\n"
                     "        self.add(Square())\n        self.wait(0.2)\n")
    cmd = [sys.executable, "-m", "manim", "render", str(probe), "ProbeScene", "--renderer", "opengl",
           "-ql", "--media_dir", str(pm), "--disable_caching", "-v", "ERROR"]
    try:
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=75, cwd=PROJECT_DIR)
    except subprocess.TimeoutExpired:
        return False, "probe timed out"
    except Exception as exc:
        return False, str(exc)
    ok = r.returncode == 0 and any(pm.rglob("*.mp4"))
    shutil.rmtree(pm, ignore_errors=True)
    if ok:
        return True, "probe render succeeded"
    return False, ((r.stderr or r.stdout or "").strip().splitlines() or ["probe failed"])[-1][:160]


def choose_backend() -> Tuple[str, str]:
    want = RENDER_BACKEND.lower()
    if want == "cairo":
        return "cairo", "forced by RENDER_BACKEND"
    ok, why = probe_opengl()
    if not ok:
        return "cairo", f"OpenGL unavailable here ({why})"
    if want == "opengl":
        return "opengl", "forced by RENDER_BACKEND and the probe render worked (automatic Cairo fallback on failure)"
    if not OPENGL_SCENE_SUPPORTED:
        return "cairo", ("OpenGL works on this machine, but this scene relies on Cairo-only 3D features; "
                         "Cairo is the safe default (set CHESS_BACKEND=opengl to experiment)")
    return "opengl", "probe render succeeded"


def _worker_count() -> int:
    if PARALLEL_WORKERS > 0:
        return PARALLEL_WORKERS
    return max(1, min(8, (os.cpu_count() or 4) - 2))


def _chunk_plan(n_frames: int, workers: int) -> List[Tuple[int, int, int]]:
    """(index, first_frame, frame_count) - twice as many chunks as workers so a slow chunk cannot stall the rest."""
    n_chunks = max(1, min(n_frames, workers * 2))
    base, rem = divmod(n_frames, n_chunks)
    out, s = [], 0
    for i in range(n_chunks):
        c = base + (1 if i < rem else 0)
        out.append((i, s, c))
        s += c
    return out


def _chunk_frames_done(log_path: Path) -> int:
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 4096))
            tail = fh.read().decode("utf-8", "ignore")
        m = re.findall(r"(\d+)/(\d+) \[", tail)
        return int(m[-1][0]) if m else 0
    except Exception:
        return 0


def render_cairo_parallel(plan: Dict[str, Any], w: int, h: int, fps: int, env: Dict[str, str]) -> Path:
    """Render frame ranges with several Manim processes and join them without re-encoding.
    The scene is a pure function of the clock, so frame k looks identical to the single-process render."""
    n_frames = int(round(plan["duration"] * fps))
    workers = _worker_count()
    chunks = _chunk_plan(n_frames, workers)
    work = MEDIA_DIR / "parallel"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    penv = dict(env)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        penv[k] = "1"
    info(f"Parallel Cairo render: {len(chunks)} frame ranges on {workers} worker processes ({n_frames} frames)")
    pending = list(chunks)
    running: List[Dict[str, Any]] = []
    finished: Dict[int, int] = {}
    t0, last_print = time.time(), 0.0
    try:
        while pending or running:
            while pending and len(running) < workers:
                i, s0, cnt = pending.pop(0)
                name = f"{RENDER_BASENAME}_p{i:02d}"
                e = dict(penv)
                e["CHESS_FRAME_START"], e["CHESS_FRAME_COUNT"] = str(s0), str(cnt)
                lp = TEMP_DIR / f"{name}.log"
                lf = open(lp, "w")
                cmd = [sys.executable, "-m", "manim", "render", str(SCRIPT_PATH), SCENE_CLASS,
                       "--resolution", f"{w},{h}", "--fps", str(fps), "--renderer", "cairo", "--format", "mp4",
                       "--media_dir", str(work / f"m{i:02d}"), "-o", name, "--disable_caching", "-v", "WARNING",
                       "--progress_bar", "display"]
                proc = subprocess.Popen([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, env=e, cwd=PROJECT_DIR)
                running.append({"i": i, "n": cnt, "proc": proc, "lf": lf, "log": lp, "name": name})
            time.sleep(1.0)
            for r in running[:]:
                rc = r["proc"].poll()
                if rc is None:
                    continue
                r["lf"].close()
                running.remove(r)
                if rc != 0:
                    tail = r["log"].read_text(errors="ignore")[-1500:]
                    raise RuntimeError(f"worker {r['i']} exited with {rc}:\n{tail}")
                finished[r["i"]] = r["n"]
            now = time.time()
            if now - last_print >= 10:
                last_print = now
                done = sum(finished.values()) + sum(min(r["n"], _chunk_frames_done(r["log"])) for r in running)
                el = now - t0
                info(f"{100.0 * done / n_frames:5.1f}%  {done}/{n_frames} frames  |  {done / max(el, 1e-6):.2f} it/s overall  |  {el:.0f}s elapsed")
    finally:
        for r in running:
            if r["proc"].poll() is None:
                r["proc"].terminate()
            try:
                r["lf"].close()
            except Exception:
                pass
    parts = []
    for i, _, _ in chunks:
        name = f"{RENDER_BASENAME}_p{i:02d}"
        found = [p for p in (work / f"m{i:02d}").rglob(f"{name}.mp4") if "partial_movie_files" not in p.parts]
        if not found:
            raise RuntimeError(f"worker {i} produced no video")
        parts.append(found[0])
    lst = TEMP_DIR / "concat_parts.txt"
    lst.write_text("".join("file '" + str(p).replace("'", "'\\''") + "'\n" for p in parts))
    joined = MEDIA_DIR / f"{RENDER_BASENAME}.mp4"
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
         "-c", "copy", "-movflags", "+faststart", joined])
    info(f"Parallel render finished in {time.time() - t0:.0f}s ({n_frames / max(time.time() - t0, 1e-6):.2f} it/s overall)")
    shutil.rmtree(work, ignore_errors=True)
    return joined


def render_with_manim(plan: Dict[str, Any]) -> Path:
    w, h, fps, _ = render_geometry()
    n_frames = int(round(plan["duration"] * fps))
    info(f"Renderer: Manim Community (Cairo) | {w}x{h} @ {fps} fps | {n_frames} frames | quality '{RENDER_QUALITY}'")
    info("GPU note: Manim's Cairo rasteriser cannot run on the Apple GPU. Speed comes from rendering frame ranges "
         "on several cores at once; the GPU/media engine is used for H.264 decode + encode (VideoToolbox).")
    info("Use CHESS_QUALITY=draft for a fast preview, CHESS_WORKERS=N to change the number of processes.")
    for old in MEDIA_DIR.rglob(f"{RENDER_BASENAME}.mp4"):
        old.unlink()
    backend, why = choose_backend()
    STATE["backend"], STATE["backend_reason"] = backend, why
    info(f"Backend: {backend} - {why}")
    env = dict(os.environ)
    env["CHESS_PROJECT_DIR"] = str(PROJECT_DIR)
    t0 = time.time()
    for attempt in ([backend] if backend == "cairo" else [backend, "cairo"]):
        if attempt == "cairo" and _worker_count() > 1 and os.environ.get("CHESS_NO_PARALLEL") != "1":
            env.pop("CHESS_ALLOW_OPENGL_SCENE", None)
            try:
                render_cairo_parallel(plan, w, h, fps, env)
                STATE["backend"] = "cairo"
                STATE["backend_reason"] = f"{STATE['backend_reason']} | {_worker_count()} parallel Manim workers"
                break
            except Exception as exc:
                warn(f"Parallel render failed ({str(exc)[:600]}); retrying with a single Manim process.")
        cmd = [sys.executable, "-m", "manim", "render", str(SCRIPT_PATH), SCENE_CLASS,
               "--resolution", f"{w},{h}", "--fps", str(fps), "--renderer", attempt, "--format", "mp4",
               "--media_dir", str(MEDIA_DIR), "-o", RENDER_BASENAME, "--disable_caching", "-v", "WARNING",
               "--progress_bar", "display"]
        if attempt == "opengl":
            env["CHESS_ALLOW_OPENGL_SCENE"] = "1"
        else:
            env.pop("CHESS_ALLOW_OPENGL_SCENE", None)
        try:
            run_streamed(cmd, env=env, cwd=PROJECT_DIR)
            STATE["backend"] = attempt
            break
        except subprocess.CalledProcessError as exc:
            if attempt == "opengl":
                warn("OpenGL render failed -> falling back to Cairo.")
                continue
            die(f"Manim rendering failed (exit {exc.returncode}).\nLast output:\n{exc.output}\n"
                "If you see a Cairo/Pango error: brew install cairo pango pkg-config (macOS).")
    found = [p for p in MEDIA_DIR.rglob(f"{RENDER_BASENAME}.mp4") if "partial_movie_files" not in p.parts]
    if not found:
        die("Manim finished but the rendered video was not found.")
    video = max(found, key=lambda p: p.stat().st_mtime)
    dur = media_duration(video)
    info(f"Rendered {video.relative_to(PROJECT_DIR)} ({dur:.2f}s) in {time.time() - t0:.0f}s")
    if dur < plan["duration"] * 0.9:
        die(f"Rendered video is too short ({dur:.1f}s instead of {plan['duration']:.1f}s).")
    return video


# =============================================================================
# 13. STAGE 8: FFMPEG MIX + ENCODE
# =============================================================================


def choose_encoder(sysinfo: Dict[str, Any]) -> Tuple[str, List[str], str]:
    """Return (name, args, description). Hardware encoders are probed with a tiny test encode."""
    soft = ("libx264", ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-profile:v", "high",
                        "-pix_fmt", "yuv420p"], "libx264 (software)")
    if not PREFER_HARDWARE_ENCODER:
        return soft
    system, enc_list = sysinfo["system"], sysinfo.get("encoders", "")
    cands = {"Darwin": ["h264_videotoolbox"], "Windows": ["h264_nvenc", "h264_qsv", "h264_amf"],
             "Linux": ["h264_nvenc", "h264_vaapi"]}.get(system, [])
    for name in cands:
        if name not in enc_list or name == "h264_vaapi":
            continue
        probe = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                     "-c:v", name, "-f", "null", "-"], check=False, capture=True)
        if probe.returncode == 0:
            extra = ["-b:v", "16M", "-maxrate", "20M", "-bufsize", "32M", "-pix_fmt", "yuv420p"]
            if name == "h264_nvenc":
                extra = ["-preset", "p5", "-cq", "19", "-b:v", "0", "-pix_fmt", "yuv420p"]
            return name, ["-c:v", name, *extra], f"{name} (hardware)"
    return soft


def mix_and_encode(rendered: Path, plan: Dict[str, Any], assets: AssetManager, sysinfo: Dict[str, Any]) -> Path:
    out = OUTPUT_DIR / OUTPUT_VIDEO
    music = Path(BACKGROUND_MUSIC_PATH).expanduser()
    vdur = media_duration(rendered)
    D = min(vdur, plan["duration"] + 0.05)
    start = plan["music_window"]["start"]
    events = [e for e in plan["sfx_events"] if e["t"] < D - 0.05]
    enc_name, enc_args, enc_desc = choose_encoder(sysinfo)
    info(f"Video encoder: {enc_desc}")
    STATE["encoder"] = enc_desc
    info(f"Audio events: {len(events)} sound effects + background music from {start:.2f}s")

    hw_dec = ["-hwaccel", "videotoolbox"] if enc_name == "h264_videotoolbox" else []   # Apple media engine decode
    inputs: List[str] = [*hw_dec, "-i", str(rendered), "-i", str(music)]
    graph: List[str] = []
    fade_len = 0.9
    graph.append(
        f"[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
        f"atrim=start={start:.4f}:duration={D:.4f},asetpts=PTS-STARTPTS,"
        f"afade=t=in:st=0:d=0.35,afade=t=out:st={max(D - fade_len, 0):.3f}:d={fade_len},volume=0.92[mus]")
    labels = ["[mus]"]
    for i, ev in enumerate(events):
        idx = 2 + i
        inputs += ["-i", str(assets.sfx[ev["key"]])]
        chain = ["aresample=48000", "aformat=sample_fmts=fltp:channel_layouts=stereo"]
        if ev.get("pitch"):
            chain += [f"asetrate={int(48000 * ev['pitch'])}", "aresample=48000"]
        if ev.get("lowpass"):
            chain.append(f"lowpass=f={int(ev['lowpass'])}")
        md = ev.get("max_duration")
        if md:
            chain.append(f"atrim=0:{md:.3f}")
            chain.append(f"afade=t=out:st={max(md - ev.get('fade_out', 0.08), 0):.3f}:d={ev.get('fade_out', 0.08):.3f}")
        if ev.get("fade_in"):
            chain.append(f"afade=t=in:st=0:d={ev['fade_in']:.3f}")
        chain.append(f"volume={ev['volume']:.3f}")
        ms = int(round(ev["t"] * 1000))
        chain.append(f"adelay={ms}|{ms}")
        graph.append(f"[{idx}:a]" + ",".join(chain) + f"[sfx{i}]")
        labels.append(f"[sfx{i}]")
    n = len(labels)
    norm = "normalize=0" if sysinfo.get("amix_normalize") else ""
    amix_opts = f"inputs={n}:duration=longest:dropout_transition=0" + (":" + norm if norm else "")
    post = "" if norm else f",volume={n}"
    graph.append("".join(labels) + f"amix={amix_opts}{post},alimiter=limit=0.89:attack=5:release=80,"
                 f"atrim=0:{D:.4f},asetpts=PTS-STARTPTS[aout]")
    graph.append(f"[0:v]scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=lanczos,setsar=1,fps={VIDEO_FPS},"
                 f"trim=0:{D:.4f},setpts=PTS-STARTPTS,format=yuv420p[vout]")
    # NOTE: the graph is passed inline (-filter_complex): newer FFmpeg builds removed -filter_complex_script.
    # It contains no file paths (inputs are given with -i), so spaces in paths are safe.
    (TEMP_DIR / "filter_complex.txt").write_text(";\n".join(graph))   # kept only as a debugging copy
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stats", *inputs,
           "-filter_complex", ";".join(graph), "-map", "[vout]", "-map", "[aout]",
           *enc_args, "-r", str(VIDEO_FPS), "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
           "-movflags", "+faststart", "-t", f"{D:.4f}", str(out)]
    try:
        run_streamed(cmd)
    except subprocess.CalledProcessError as exc:
        if enc_name != "libx264":
            warn("Hardware encoder failed; retrying with libx264.")
            soft = choose_encoder({"system": "none", "encoders": ""})
            STATE["encoder"] = soft[2] + " (fallback after hardware failure)"
            if "-hwaccel" in cmd:
                k_ = cmd.index("-hwaccel")
                del cmd[k_:k_ + 2]
            cmd[cmd.index("-c:v"):cmd.index("-r")] = soft[1]
            try:
                run_streamed(cmd)
            except subprocess.CalledProcessError as exc2:
                die(f"FFmpeg failed:\n{exc2.output}")
        else:
            die(f"FFmpeg failed:\n{exc.output}")
    return out


def verify_and_report(out: Path, assets: AssetManager, started: float) -> None:
    if not out.exists() or out.stat().st_size < 100_000:
        die("The final video is missing or suspiciously small.")
    meta = ffprobe_json(out)
    v = next((s for s in meta["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in meta["streams"] if s["codec_type"] == "audio"), None)
    if v is None or a is None:
        die("The final video lacks a video or an audio stream.")
    num, den = (v.get("avg_frame_rate", "0/1").split("/") + ["1"])[:2]
    fps = float(num) / float(den) if float(den) else 0.0
    log("\n" + "=" * 62)
    log(" SUCCESS - final video created and verified with FFprobe")
    log("=" * 62)
    log(f" Output path       : {out}")
    log(f" Video resolution  : {v['width']}x{v['height']}")
    log(f" Frame rate        : {fps:.2f} fps")
    log(f" Video duration    : {float(v.get('duration', meta['format']['duration'])):.2f} s")
    log(f" Audio duration    : {float(a.get('duration', meta['format']['duration'])):.2f} s")
    log(f" Video codec       : {v['codec_name']}  (encoder: {STATE['encoder']})")
    log(f" Render backend    : {STATE['backend']}  ({STATE['backend_reason']})")
    log(f" Audio codec       : {a['codec_name']} ({a.get('sample_rate')} Hz, {a.get('channels')} ch)")
    log(f" Assets downloaded : {assets.downloaded_count()} (+ locally generated fallbacks)")
    log(f" Rendering status  : complete ({time.time() - started:.0f}s total)")
    log(f" Final file size   : {out.stat().st_size / 1e6:.1f} MB")
    log("=" * 62)


# =============================================================================
# 14. MAIN
# =============================================================================


def _profile_stale(preset: Dict[str, Any]) -> bool:
    """True when the cached piece profiles were built with another knight-mesh resolution."""
    try:
        return int(json.loads(PROFILE_JSON.read_text()).get("knight_faces", 0)) != int(preset["knight_faces"])
    except Exception:
        return True


def pipeline() -> None:
    started = time.time()
    sysinfo = check_system(quiet=True)
    log("(Stages 1-3 - system check, virtual environment, dependencies - already completed.)")

    stage(4, "Creating project directories")
    create_directories()

    stage(5, "Analyzing YouTube reference and downloading assets")
    ref = analyze_reference()
    if ref.get("available"):
        info(f"Reference: {ref['metadata'].get('title')!r}, {ref['duration']:.1f}s, "
             f"avg shot {ref['avg_shot_length']:.2f}s, {ref['cuts_per_minute']:.0f} cuts/min, "
             f"palette {', '.join(ref['palette'][:4])}, accent {ref.get('accent')}")
    assets = AssetManager()
    assets.prepare()
    _, _, _, preset = render_geometry()
    glb = MODELS_DIR / "ABeautifulGame.glb"
    if glb.exists() and (FORCE_REBUILD or not PROFILE_JSON.exists() or _profile_stale(preset)):
        convert_model(glb, preset["knight_faces"])
    elif PROFILE_JSON.exists():
        info("Chess model profiles cached.")
    else:
        warn("No chess model available -> procedural 3D pieces will be generated inside Manim.")
    accent = ref.get("accent") or "#E3B04B"
    build_square_colors(accent)
    build_floor_colors()
    build_background_png(accent)

    stage(6, "Analyzing background music and generating beat timeline")
    timeline = analyze_music()
    plan = build_scene_plan(timeline, ref, assets)

    stage(7, "Rendering cinematic 3D chess animation with Manim")
    rendered = render_with_manim(plan)

    stage(8, "Mixing background music and SFX using FFmpeg")
    out = mix_and_encode(rendered, plan, assets, sysinfo)
    verify_and_report(out, assets, started)
    for tmp in TEMP_DIR.glob("*"):
        try:
            tmp.unlink()
        except OSError:
            pass


def pipeline_mix_only() -> None:
    """Jump straight to step 8 using the already rendered Manim video, scene plan and cached assets."""
    started = time.time()
    sysinfo = check_system(quiet=True)
    create_directories()
    if not PLAN_JSON.exists():
        die(f"{PLAN_JSON} not found - run the full pipeline once first.")
    plan = json.loads(PLAN_JSON.read_text())
    found = [p for p in MEDIA_DIR.rglob(f"{RENDER_BASENAME}.mp4") if "partial_movie_files" not in p.parts]
    if not found:
        die("No rendered Manim video found in media/manim - run the full pipeline (step 7) first.")
    rendered = max(found, key=lambda p: p.stat().st_mtime)
    files = json.loads(SFX_JSON.read_text())["files"]
    assets = AssetManager()
    assets.sfx = {k: PROJECT_DIR / v for k, v in files.items()}
    missing = [str(v) for v in assets.sfx.values() if not v.exists()]
    if missing:
        die("Missing sound-effect files (run the full pipeline once): " + ", ".join(missing))
    if ASSET_MANIFEST_JSON.exists():
        assets.records = json.loads(ASSET_MANIFEST_JSON.read_text())
    info(f"Using rendered video: {rendered.relative_to(PROJECT_DIR)}")
    STATE["backend"], STATE["backend_reason"] = "cairo", "reused existing render (--mix-only)"
    stage(8, "Mixing background music and SFX using FFmpeg")
    out = mix_and_encode(rendered, plan, assets, sysinfo)
    verify_and_report(out, assets, started)


def main() -> None:
    global RENDER_QUALITY, VIDEO_DURATION_SECONDS, FORCE_REBUILD
    ap = argparse.ArgumentParser(description="Cinematic 3D chess video generator")
    ap.add_argument("--quality", choices=sorted(QUALITY_PRESETS), help="draft | medium | high")
    ap.add_argument("--duration", type=float, help="video length in seconds (0 = whole track)")
    ap.add_argument("--force", action="store_true", help="re-download / re-analyse everything")
    ap.add_argument("--mix-only", action="store_true", help="skip to step 8 (FFmpeg mix) using the existing render")
    args = ap.parse_args()
    if args.quality:
        RENDER_QUALITY = args.quality
    if args.duration is not None:
        VIDEO_DURATION_SECONDS = args.duration
    if args.force:
        FORCE_REBUILD = True
    random.seed(RANDOM_SEED)
    if running_in_project_venv():
        pipeline_mix_only() if args.mix_only else pipeline()
    else:
        bootstrap_environment()


if __name__ == "__main__":
    main()