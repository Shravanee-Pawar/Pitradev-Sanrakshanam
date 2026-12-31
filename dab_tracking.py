"""Watch the webcam, draw a responsive wand in your hand, and cast EXPECTO PATRONUM."""
import argparse
from collections import deque
import ctypes
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
import urllib.request

import cv2
import numpy as np

try:
    import sounddevice as sd
    import soundfile as sf
    HAS_SOUNDFILE = True
except Exception:
    HAS_SOUNDFILE = False

from dabs import DabDetector, ELBOW, SHOULDER, WRIST

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/1/pose_landmarker_full.task")
FOLDER = Path(__file__).resolve().parent
SOUND_FILE = FOLDER / "expecto-patronum-harry-potter.mp3"
OVERLAY_FILE = Path(r"C:\Users\Shahu\Downloads\download (3).jpg")
WINDOW = "Expecto Patronum"

# Colours are (blue, green, red), as OpenCV expects.
PATRONUS_BLUE = (255, 220, 120)
ICY_CYAN = (255, 240, 175)
SILVER_BLUE = (255, 195, 95)
MIST_BLUE = (240, 180, 75)
DEEP_BLUE = (180, 95, 25)
CORE_WHITE = (255, 255, 245)
WHITE, GREY, DARK = (255, 252, 245), (175, 160, 140), (24, 18, 12)

WAND_DARK = (32, 28, 26)
WAND_WOOD = (72, 60, 48)
WAND_LIGHT = (145, 128, 110)
WAND_RING = (255, 235, 190)

HAND_COLOR = {"Left": SILVER_BLUE, "Right": ICY_CYAN}
HAND_POINTS = {"Left": (15, 17, 19, 21), "Right": (16, 18, 20, 22)}
INDEX_TIP = {"Left": 19, "Right": 20}
PINKY_TIP = {"Left": 17, "Right": 18}
SPELL_COLORS = (PATRONUS_BLUE, ICY_CYAN, SILVER_BLUE, MIST_BLUE)
POP_LIFE = 1.05
HAND_MODES = ("right", "left", "both")
MAX_SPARKS = 140


# ---------- Model ----------

def download_model():
    """Download Google's pose model straight into memory. Nothing is saved to disk."""
    print("Downloading the pose model ...", flush=True)
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        return response.read()


def create_landmarker(model):
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO)
    return vision.PoseLandmarker.create_from_options(options)


# ---------- Sound ----------

def load_sound():
    """Preload the Expecto Patronum audio clip if soundfile can decode it."""
    if not SOUND_FILE.exists():
        print(f"Warning: audio file not found at {SOUND_FILE}", file=sys.stderr)
        return None
    if HAS_SOUNDFILE:
        try:
            data, samplerate = sf.read(str(SOUND_FILE), dtype="float32")
            print(f"Loaded audio: {SOUND_FILE.name}", flush=True)
            return (data, samplerate)
        except Exception as err:
            print(f"soundfile fallback to Windows MCI ({err})", file=sys.stderr)
    return None


SPELL_CLIP = load_sound()


def play_spell():
    """Play Expecto Patronum without blocking the webcam feed."""
    if SPELL_CLIP is not None:
        data, samplerate = SPELL_CLIP
        try:
            sd.play(data, samplerate)
            return
        except Exception as err:
            print(f"Audio error: {err}", file=sys.stderr)

    if sys.platform == "win32" and SOUND_FILE.exists():
        try:
            mci = ctypes.windll.winmm.mciSendStringW
            mci("close patronus", None, 0, None)
            rc = mci(f'open "{SOUND_FILE}" type mpegvideo alias patronus', None, 0, None)
            if rc == 0:
                mci("play patronus from 0", None, 0, None)
        except Exception as err:
            print(f"MCI audio error: {err}", file=sys.stderr)


RAW_OVERLAY = cv2.imread(str(OVERLAY_FILE), cv2.IMREAD_COLOR) if OVERLAY_FILE.exists() else None
OVERLAY_CACHE = {}


def get_resized_overlay(width, height):
    key = (width, height)
    if key not in OVERLAY_CACHE:
        if RAW_OVERLAY is None:
            OVERLAY_CACHE[key] = None
        else:
            OVERLAY_CACHE[key] = cv2.resize(RAW_OVERLAY, key, interpolation=cv2.INTER_NEAREST)
    return OVERLAY_CACHE[key]


# ---------- Wand & Patronus VFX ----------

@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple
    born: float
    life: float


@dataclass
class ShockRing:
    x: float
    y: float
    born: float
    life: float = 0.45
    max_radius: float = 180.0


@dataclass
class LightningBolt:
    segments: list
    born: float
    life: float = 0.30


def add_glow_circle(frame, center, radius, color, strength=1.0):
    """Fast additive radial glow on a tight ROI."""
    cx, cy = int(round(center[0])), int(round(center[1]))
    r = max(3, int(round(radius)))
    pad = int(r * 1.4) + 4
    x0, y0 = max(0, cx - pad), max(0, cy - pad)
    x1, y1 = min(frame.shape[1], cx + pad), min(frame.shape[0], cy + pad)
    if x1 <= x0 or y1 <= y0:
        return
    layer = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
    scaled = tuple(min(255, int(c * strength)) for c in color)
    cv2.circle(layer, (cx - x0, cy - y0), r, scaled, -1)
    if r >= 8:
        layer = cv2.GaussianBlur(layer, (0, 0), max(1.5, r * 0.45))
    frame[y0:y1, x0:x1] = cv2.add(frame[y0:y1, x0:x1], layer)


def compute_wand(hands, visibility, side, shoulder_width):
    """Compute (base, grip, tip, direction) anchored primarily to the forearm."""
    if visibility[WRIST[side]] < 0.55:
        return None
    wrist = hands[WRIST[side]].astype(float)

    forearm_dir = None
    if visibility[ELBOW[side]] >= 0.50:
        forearm = wrist - hands[ELBOW[side]].astype(float)
        forearm_len = np.linalg.norm(forearm)
        if forearm_len > 8.0:
            forearm_dir = forearm / forearm_len

    hand_dir = None
    grip = wrist
    idx_id, pnk_id = INDEX_TIP[side], PINKY_TIP[side]
    if visibility[idx_id] >= 0.55 and visibility[pnk_id] >= 0.55:
        knuckle = 0.65 * hands[idx_id].astype(float) + 0.35 * hands[pnk_id].astype(float)
        hand_vec = knuckle - wrist
        hand_len = np.linalg.norm(hand_vec)
        if hand_len > 8.0:
            hand_dir = hand_vec / hand_len
            grip = wrist + 0.45 * hand_vec

    if forearm_dir is not None and hand_dir is not None:
        blended = 0.75 * forearm_dir + 0.25 * hand_dir
        norm = np.linalg.norm(blended)
        direction = blended / norm if norm > 1e-3 else forearm_dir
    elif forearm_dir is not None:
        direction = forearm_dir
    elif hand_dir is not None:
        direction = hand_dir
    else:
        return None

    wand_len = float(np.clip(0.95 * shoulder_width, 95.0, 260.0))
    base = grip - 0.20 * wand_len * direction
    tip = grip + wand_len * direction
    return base, grip, tip, direction


def smooth_wand(wand_smooth, side, geom, alpha=0.62):
    """Light EMA smoothing: steady enough to cut jitter, fast enough for flicks."""
    if geom is None:
        wand_smooth.pop(side, None)
        return None
    base, grip, tip, direction = geom
    prev = wand_smooth.get(side)
    if prev is None:
        wand_smooth[side] = (base, grip, tip, direction)
        return geom
    p_base, p_grip, p_tip, p_dir = prev
    n_base = (1 - alpha) * p_base + alpha * base
    n_grip = (1 - alpha) * p_grip + alpha * grip
    n_tip = (1 - alpha) * p_tip + alpha * tip
    n_dir = (1 - alpha) * p_dir + alpha * direction
    norm = np.linalg.norm(n_dir)
    n_dir = n_dir / norm if norm > 1e-6 else direction
    wand_smooth[side] = (n_base, n_grip, n_tip, n_dir)
    return wand_smooth[side]


def draw_wand(frame, base, grip, tip, direction, intensity=0.4):
    """Render a wand with a glowing silver-blue Patronus tip."""
    perp = np.array([-direction[1], direction[0]])
    handle_end = grip + 0.22 * (tip - grip)

    poly_shaft = np.array([
        grip + perp * 4.5,
        grip - perp * 4.5,
        tip - perp * 1.8,
        tip + perp * 1.8,
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, poly_shaft, WAND_WOOD, cv2.LINE_AA)

    poly_handle = np.array([
        base + perp * 6.5,
        base - perp * 6.5,
        handle_end - perp * 5.2,
        handle_end + perp * 5.2,
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, poly_handle, WAND_DARK, cv2.LINE_AA)
    cv2.line(
        frame,
        tuple((handle_end + perp * 5.5).astype(int)),
        tuple((handle_end - perp * 5.5).astype(int)),
        WAND_RING, 2, cv2.LINE_AA,
    )

    glow_r = 10 + 22 * intensity
    add_glow_circle(frame, tip, glow_r, PATRONUS_BLUE, 0.55 + 0.35 * intensity)
    cv2.circle(frame, (int(tip[0]), int(tip[1])), max(3, int(glow_r * 0.32)), CORE_WHITE, -1, cv2.LINE_AA)


def make_lightning_bolt(origin, direction, now, length=320.0):
    """Build a crisp silver-blue Patronus beam."""
    d = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(d)
    d = d / norm if norm > 1e-3 else np.array([0.0, -1.0])
    perp = np.array([-d[1], d[0]])

    steps = 7
    main = [np.asarray(origin, dtype=float)]
    for i in range(1, steps + 1):
        t = i / steps
        jitter = random.uniform(-22, 22) * (0.4 + 0.8 * t)
        main.append(origin + d * (length * t) + perp * jitter)

    segments = [np.array(main, dtype=np.int32)]
    idx = random.randint(2, steps - 2)
    start = main[idx]
    angle = random.choice([-1, 1]) * random.uniform(0.35, 0.75)
    c, s = np.cos(angle), np.sin(angle)
    fork_dir = np.array([d[0] * c - d[1] * s, d[0] * s + d[1] * c])
    fork = [start]
    for j in range(1, 4):
        fork.append(start + fork_dir * (length * 0.11 * j))
    segments.append(np.array(fork, dtype=np.int32))
    return LightningBolt(segments, now)


def spawn_sparks(sparks, origin, direction, count, now, burst=False):
    for _ in range(count):
        if len(sparks) >= MAX_SPARKS:
            sparks.pop(0)
        if burst:
            angle = random.uniform(0, 2 * np.pi)
            spd = random.uniform(110, 340)
            vx = np.cos(angle) * spd + direction[0] * 160
            vy = np.sin(angle) * spd + direction[1] * 160
            life = random.uniform(0.30, 0.65)
            size = random.uniform(2.5, 5.0)
        else:
            vx = random.uniform(-45, 45) - direction[0] * 20
            vy = random.uniform(-55, 20) - direction[1] * 20
            life = random.uniform(0.18, 0.35)
            size = random.uniform(1.6, 3.0)
        sparks.append(Spark(
            float(origin[0]), float(origin[1]),
            float(vx), float(vy),
            size, random.choice(SPELL_COLORS), now, life,
        ))


def draw_magic_effects(frame, trails, sparks, rings, bolts, now, dt):
    for trail in trails.values():
        pts = [(p, t) for p, t in trail if now - t < 0.25]
        for i in range(1, len(pts)):
            p0, _ = pts[i - 1]
            p1, t1 = pts[i]
            fade = max(0.0, 1.0 - (now - t1) / 0.25)
            thick = max(1, int(round(6 * fade)))
            a = (int(p0[0]), int(p0[1]))
            b = (int(p1[0]), int(p1[1]))
            cv2.line(frame, a, b, tuple(int(c * fade) for c in PATRONUS_BLUE), thick + 2, cv2.LINE_AA)
            cv2.line(frame, a, b, CORE_WHITE, max(1, thick // 2), cv2.LINE_AA)

    alive_bolts = []
    for bolt in bolts:
        age = now - bolt.born
        if age >= bolt.life:
            continue
        fade = (1.0 - age / bolt.life) ** 0.7
        glow_col = tuple(int(c * fade) for c in PATRONUS_BLUE)
        core_col = tuple(int(c * fade) for c in CORE_WHITE)
        for idx, seg in enumerate(bolt.segments):
            cv2.polylines(frame, [seg], False, glow_col, 7 if idx == 0 else 4, cv2.LINE_AA)
            cv2.polylines(frame, [seg], False, core_col, 2 if idx == 0 else 1, cv2.LINE_AA)
        alive_bolts.append(bolt)

    alive_rings = []
    for ring in rings:
        age = now - ring.born
        if age >= ring.life:
            continue
        progress = age / ring.life
        radius = int(16 + ring.max_radius * (1 - (1 - progress) ** 2))
        fade = (1.0 - progress) ** 1.3
        center = (int(ring.x), int(ring.y))
        cv2.circle(frame, center, radius, tuple(int(c * fade) for c in PATRONUS_BLUE), 4, cv2.LINE_AA)
        alive_rings.append(ring)

    alive_sparks = []
    for s in sparks:
        age = now - s.born
        if age >= s.life:
            continue
        s.x += s.vx * dt
        s.y += s.vy * dt
        s.vx *= 0.92
        s.vy *= 0.92
        fade = 1.0 - age / s.life
        cx, cy = int(s.x), int(s.y)
        r = max(1, int(round(s.size * fade)))
        if 0 <= cx < frame.shape[1] and 0 <= cy < frame.shape[0]:
            cv2.circle(frame, (cx, cy), r + 2, tuple(int(c * fade * 0.7) for c in s.color), -1)
            cv2.circle(frame, (cx, cy), max(1, r // 2), CORE_WHITE, -1)
        alive_sparks.append(s)

    return alive_sparks, alive_rings, alive_bolts


# ---------- HUD & Pop Drawing ----------

def label(frame, text, x, y, color=PATRONUS_BLUE, scale=0.52):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    box = frame[y:y + h, x:x + w]
    box[:] = box * 0.25 + np.array(DARK) * 0.75
    cv2.rectangle(frame, (x, y), (x + 2, y + h - 1), color, -1)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def draw_hands(frame, xy, visibility, wand_sides, active_side=None):
    height, width = frame.shape[:2]
    shoulder_width = np.linalg.norm(xy[SHOULDER["Left"]] - xy[SHOULDER["Right"]])
    for side in wand_sides:
        ids = HAND_POINTS[side]
        if visibility[ids[0]] < 0.55:
            continue
        points = xy[list(ids)].astype(float)
        wrist, fingers = points[0], points[1:].mean(axis=0)
        center = wrist + 0.9 * (fingers - wrist)
        half = max(1.4 * np.linalg.norm(points - center, axis=1).max(), 0.22 * shoulder_width, 28)
        x0, y0 = np.maximum(center - half, 0).astype(int)
        x1, y1 = np.minimum(center + half, (width - 1, height - 1)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        color = PATRONUS_BLUE if side == active_side else HAND_COLOR[side]
        for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (x, y), (x + 14 * dx, y), color, 2, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + 14 * dy), color, 2, cv2.LINE_AA)


def draw_speed_meter(frame, speed, threshold, x, y, w=240, h=14):
    fill = int(w * min(speed / (2 * threshold), 1))
    cv2.rectangle(frame, (x, y), (x + w, y + h), DARK, -1)
    cv2.rectangle(frame, (x, y), (x + fill, y + h), PATRONUS_BLUE if speed >= threshold else DEEP_BLUE, -1)
    cv2.line(frame, (x + w // 2, y - 4), (x + w // 2, y + h + 4), WHITE, 2)


@dataclass
class Pop:
    x: float
    y: float
    size: float
    color: tuple
    born: float


def make_pop(count, origin, width, height, now, rng=random):
    if origin is None:
        origin = (rng.uniform(0.35, 0.65) * width, rng.uniform(0.3, 0.5) * height)
    return Pop(float(origin[0]), float(origin[1] - 30), rng.uniform(0.95, 1.2),
               SPELL_COLORS[count % len(SPELL_COLORS)], now)


def draw_pop(frame, pop, now):
    age = now - pop.born
    if age >= POP_LIFE:
        return False
    fade = min(1.0, (POP_LIFE - age) / 0.35)
    y = int(pop.y - 45 * age)
    x = int(pop.x)
    cv2.putText(frame, "EXPECTO", (x - 95, y), cv2.FONT_HERSHEY_DUPLEX, pop.size, pop.color, 5, cv2.LINE_AA)
    cv2.putText(frame, "EXPECTO", (x - 95, y), cv2.FONT_HERSHEY_DUPLEX, pop.size, CORE_WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, "PATRONUM!", (x - 115, y + 40), cv2.FONT_HERSHEY_DUPLEX, pop.size,
                tuple(int(c * fade) for c in pop.color), 5, cv2.LINE_AA)
    cv2.putText(frame, "PATRONUM!", (x - 115, y + 40), cv2.FONT_HERSHEY_DUPLEX, pop.size, CORE_WHITE, 2, cv2.LINE_AA)
    return True


def sides_for_mode(mode):
    if mode == "both":
        return ("Left", "Right")
    return (mode.capitalize(),)


def describe(event):
    what = "CHARM" if event.kind == "cast" else "FLICK"
    return f"{event.side.upper()} {what}  /  {event.speed:.1f} SHOULDERS/S"


# ---------- App ----------

def run(argv=None):
    parser = argparse.ArgumentParser(description="Cast EXPECTO PATRONUM with a fast virtual wand")
    parser.add_argument("--camera", type=int, default=0, help="which camera to use")
    parser.add_argument("--width", type=int, default=1280, help="camera width (try 960 for higher FPS)")
    parser.add_argument("--height", type=int, default=720, help="camera height (try 540 for higher FPS)")
    parser.add_argument("--hand", choices=HAND_MODES, default="right",
                        help="which hand holds the wand (press H in-app to switch)")
    parser.add_argument("--min-speed", type=float, default=1.25,
                        help="wrist speed for a full-power Patronus")
    parser.add_argument("--half-min-speed", type=float, default=0.75,
                        help="minimum wrist speed to cast a spell")
    parser.add_argument("--debug", action="store_true", help="show wand distance/speed numbers")
    args = parser.parse_args(argv)

    camera = None
    try:
        import mediapipe as mp
        with create_landmarker(download_model()) as landmarker:
            camera = cv2.VideoCapture(args.camera)
            if not camera.isOpened():
                raise RuntimeError(f"Can't open camera {args.camera}.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, args.width, args.height)

            detector = DabDetector(args.min_speed, args.half_min_speed)
            hand_mode = args.hand
            casts = 0
            best = 0.0
            pops = []
            sparks = []
            rings = []
            bolts = []
            trails = {"Left": deque(maxlen=10), "Right": deque(maxlen=10)}
            wand_smooth = {}
            cast_flash_until = 0.0
            last_ms = 0
            fps, previous = 0.0, time.perf_counter()
            print(f"Wand locked to {hand_mode.upper()} hand. Flick to cast EXPECTO PATRONUM! Press H to switch, Q to quit.")

            while True:
                ok, picture = camera.read()
                if not ok:
                    raise RuntimeError(f"Lost camera {args.camera}.")
                now = time.perf_counter()
                dt = min(max(now - previous, 1e-4), 0.1)
                height, width = picture.shape[:2]

                rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
                last_ms = max(last_ms + 1, int(now * 1000))
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), last_ms)

                frame = cv2.flip(picture, 1)
                wand_sides = sides_for_mode(hand_mode)
                hands = None
                visibility = None
                wands = {}
                display_speed = 0.0

                if result.pose_landmarks:
                    body = result.pose_landmarks[0]
                    position = np.array([(p.x, p.y) for p in body])
                    visibility = np.array([p.visibility for p in body])
                    event = detector.update(position * (width, height), visibility, now, allowed_sides=wand_sides)
                    hands = np.column_stack(((1 - position[:, 0]) * (width - 1),
                                             position[:, 1] * (height - 1))).round().astype(int)
                    shoulder_width = float(np.linalg.norm(hands[SHOULDER["Left"]] - hands[SHOULDER["Right"]]))

                    draw_hands(frame, hands, visibility, wand_sides, detector.pose_side)

                    display_speed = 0.0 if detector.speed < 0.55 else detector.speed
                    speed_boost = min(1.0, display_speed / max(args.half_min_speed, 0.5))
                    flash_boost = 1.0 if now < cast_flash_until else 0.0

                    for side in wand_sides:
                        raw_geom = compute_wand(hands, visibility, side, shoulder_width)
                        geom = smooth_wand(wand_smooth, side, raw_geom, alpha=0.62)
                        if geom is not None:
                            base, grip, tip, direction = geom
                            wands[side] = geom
                            trails[side].append((tip.copy(), now))
                            intensity = min(1.0, 0.25 + 0.55 * speed_boost + 0.65 * flash_boost)
                            draw_wand(frame, base, grip, tip, direction, intensity)
                            if display_speed > 0.55 or flash_boost > 0:
                                spawn_sparks(sparks, tip, direction, 1, now, burst=False)
                else:
                    event = detector.update(None, None, now, allowed_sides=wand_sides)
                    wand_smooth.clear()

                if event:
                    print("EXPECTO PATRONUM! " + describe(event).lower())
                    casts += 1
                    best = max(best, event.speed)
                    cast_flash_until = now + 0.45
                    play_spell()

                    origin = None
                    burst_dir = np.array([0.0, -1.0])
                    if event.side in wands:
                        _, _, origin, burst_dir = wands[event.side]
                    elif hands is not None and visibility is not None and visibility[WRIST[event.side]] >= 0.55:
                        origin = hands[WRIST[event.side]].astype(float)

                    power = min(1.3, max(0.8, event.speed / max(args.min_speed, 0.5)))
                    if origin is not None:
                        spawn_sparks(sparks, origin, burst_dir, int(18 * power), now, burst=True)
                        rings.append(ShockRing(float(origin[0]), float(origin[1]), now, max_radius=170.0 * power))
                        bolts.append(make_lightning_bolt(origin, burst_dir, now, length=320.0 * power))
                    pops.append(make_pop(casts, origin, width, height, now))

                if now < cast_flash_until:
                    flash_ratio = max(0.0, (cast_flash_until - now) / 0.45)
                    overlay = get_resized_overlay(width, height)
                    if overlay is not None:
                        cv2.addWeighted(overlay, flash_ratio * 0.18, frame, 1.0 - flash_ratio * 0.18, 0, dst=frame)
                    tint = np.full_like(frame, PATRONUS_BLUE)
                    cv2.addWeighted(tint, flash_ratio * 0.14, frame, 1.0, 0, dst=frame)

                sparks, rings, bolts = draw_magic_effects(frame, trails, sparks, rings, bolts, now, dt)
                pops = [pop for pop in pops if draw_pop(frame, pop, now)]

                frame_time = time.perf_counter() - previous
                previous += frame_time
                fps = 0.9 * fps + 0.1 / max(frame_time, 1e-6) if fps else 1 / max(frame_time, 1e-6)
                status = "NO TARGET" if not result.pose_landmarks else f"WAND: {hand_mode.upper()}"
                label(frame, "EXPECTO PATRONUM", 20, 20)
                label(frame, f"{fps:04.1f} FPS", width - 146, 20, scale=0.48)
                label(frame, f"CASTS {casts:02d}  /  BEST {best:.1f} SHOULDERS/S",
                      20, 70, ICY_CYAN, scale=0.48)
                label(frame, "WAND SPEED", 20, height - 110, scale=0.44)
                draw_speed_meter(frame, display_speed, args.half_min_speed, 30, height - 66)
                label(frame, f"{status}  /  H SWITCH HAND  /  Q EXIT", 290, height - 80, scale=0.44)
                if args.debug and detector.sweep_info:
                    side, distance, speed = detector.sweep_info
                    label(frame, f"WAND {side.upper()}  /  TRAVEL {distance:.2f} OF {detector.cast_travel:.2f}"
                                 f"  /  SPEED {speed:.1f} OF {detector.half_min_speed:.1f}",
                          width - 560, 70, GREY, scale=0.44)

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("h"), ord("H")):
                    hand_mode = HAND_MODES[(HAND_MODES.index(hand_mode) + 1) % len(HAND_MODES)]
                    trails["Left"].clear()
                    trails["Right"].clear()
                    wand_smooth.clear()
                    detector.reset()
                    print(f"Switched wand to {hand_mode.upper()} hand.")
                elif key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
    except KeyboardInterrupt:
        return 0
    except Exception as error:
        print(f"Expecto Patronum: {error}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())