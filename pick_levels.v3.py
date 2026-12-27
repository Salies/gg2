# VIBECODED EXPERIMENT

#!/usr/bin/env python3
"""
pick_levels.v3.py - simple, entropy-based level picker for "guess the game".

  1. Load      raw screenshots; trim letterbox bars; drop dark/flat, near-duplicate,
               menu-like (lots of text) and title-showing screenshots.
  2. Measure   local entropy map per screenshot (detail per region, in bits), text
               mask (RapidOCR) and face mask (anime + real faces, small YOLO).
  3. Scenes    group screenshots of the same scene (ORB feature matching), so two
               levels never show the same place, even if framed differently.
  4. Rank      screenshots by how informative they are (mean entropy + text + faces;
               a big face = key art / portrait = easy). Pick 6 from 6 different scenes,
               spread across that ranking: least informative -> level 1.
  5. Crop      area ramp (small -> full frame). Hard levels take a moderately detailed
               region with no text and no faces; easy levels take the most detailed one.

Usage
  python pick_levels.v3.py 26226

  Reads  data/games.db                                        (title, alt names)
         data/games/<igdb_id>/raw/screenshot_<idx>.jpg        (idx 0-indexed)
  Writes data/games/<igdb_id>/processed/screenshot_<order>.jpg  (order 1-indexed, 1 = hardest)
         data/games/<igdb_id>/processed/manifest.json

Dependencies
  pip install pillow numpy rapidocr_onnxruntime   # rapidocr also installs OpenCV (scene matching)
  pip install huggingface_hub                       # downloads the face model (ONNX)
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
from PIL import Image

DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "games.db"
GAMES_DIR = DATA_DIR / "games"
SHOT_PATTERN = "screenshot_*"

# ---------------------------------------------------------------- tuning
OUT_W, OUT_H = 1280, 720
AREA_RAMP = (0.06, 0.12, 0.22, 0.38, 0.62, 1.0)   # fraction of frame shown, level 1 -> 6
TARGET_PCT = (0.35, 0.45, 0.60, 0.80, 1.00, 1.00)  # which window to take, by entropy rank
NO_TEXT_LEVELS = 3                # levels 1..3 may not contain any text or face
MIN_CROP_W = 360                  # source pixels; limits upscaling blur
MIN_WINDOW_FRAC = 0.5             # crop must have >= 50% of the screenshot's most detailed
                                  # window's entropy (relative, so flat art styles still work)
GRID_W = 320                      # analysis resolution
ENTROPY_RADIUS = 7                # 15x15 window at analysis resolution
LEVELS_Q = 16                     # gray levels for entropy (max 4 bits)
MENU_TEXT_COVER = 0.12            # screenshot dropped if text covers more than this
TITLE_MATCH = 0.85
DUP_BITS = 6
FACE_MODEL = "face_detect_v0_n_yv11"   # nano, ~2.6M params
FACE_CONF = 0.35
FACE_WEIGHT = 0.6                 # ranking bonus for faces; full at FACE_FULL_COVER
FACE_FULL_COVER = 0.05            # faces covering 5% of the frame = clearly key art/portrait
SCENE_INLIERS = 40                # ORB matches surviving RANSAC to call two shots one scene

STOPWORDS = {"the", "of", "and", "a", "an", "to", "in", "on", "for", "edition", "game",
             "remastered", "remake", "hd", "definitive", "complete", "deluxe",
             "ii", "iii", "iv", "vi", "vii", "viii"}


# ---------------------------------------------------------------- database
@dataclass
class GameInfo:
    igdb_id: int
    title: str
    alts: list[str]
    raw_count: int


def load_game(igdb_id: int) -> GameInfo | None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"database not found: {DB_PATH}")
    con = sqlite3.connect(DB_PATH)
    try:
        row = con.execute("select game_name, game_raw_screenshot_count from game where igdb_id = ?",
                          (igdb_id,)).fetchone()
        if row is None:
            return None
        alts = [r[0] for r in con.execute(
            "select game_alt_name from alt_name where igdb_game_id = ?", (igdb_id,))]
        return GameInfo(igdb_id, row[0], alts, row[1])
    finally:
        con.close()


# ---------------------------------------------------------------- text
def norm_tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def title_words(names: list[str]) -> list[str]:
    words = set()
    for n in names:
        toks = norm_tokens(n)
        long = [t for t in toks if len(t) >= 4 and t not in STOPWORDS]
        words.update(long if long else [" ".join(toks)])
    return [w for w in words if w]


def is_leak(text: str, words: list[str]) -> bool:
    t = " ".join(norm_tokens(text))
    for w in words:
        if not t or len(t) < len(w) * 0.7:
            continue
        short, long = (w, t) if len(w) <= len(t) else (t, w)
        if any(SequenceMatcher(None, short, long[i:i + len(short)]).ratio() >= TITLE_MATCH
               for i in range(len(long) - len(short) + 1)):
            return True
    return False


class TextDetector:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR()

    def boxes(self, img: Image.Image):
        res, _ = self.engine(np.asarray(img))
        out = []
        for pts, text, conf in res or []:
            if float(conf) < 0.3:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out.append(((min(xs), min(ys), max(xs), max(ys)), text))
        return out


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_th: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(int(i))
        w = np.maximum(0, np.minimum(x2[i], x2[order[1:]]) - np.maximum(x1[i], x1[order[1:]]))
        h = np.maximum(0, np.minimum(y2[i], y2[order[1:]]) - np.maximum(y1[i], y1[order[1:]]))
        iou = w * h / (areas[i] + areas[order[1:]] - w * h + 1e-9)
        order = order[1:][iou <= iou_th]
    return keep


def yolo_boxes(out: np.ndarray, conf: float, scale_x: float, scale_y: float, iou_th: float = 0.7):
    """YOLO output -> [(x0, y0, x1, y1)] in original image pixels.
    Handles NMS-style output [4+classes, N] (YOLOv8/11) and end-to-end [N, 6] (YOLOv10)."""
    if out.ndim == 2 and out.shape[-1] == 6:            # x0, y0, x1, y1, score, class
        det = out[out[:, 4] > conf]
        boxes, scores = det[:, :4], det[:, 4]
    else:                                               # cx, cy, w, h, class scores...
        scores_all = out[4:].max(axis=0)
        det = out[:, scores_all > conf].T
        if not det.size:
            return []
        cx, cy, w, h = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        scores = det[:, 4:].max(axis=1)
    if not len(boxes):
        return []
    return [(float(b[0] * scale_x), float(b[1] * scale_y), float(b[2] * scale_x), float(b[3] * scale_y))
            for b in boxes[_nms(boxes, scores, iou_th)]]


class FaceDetector:
    """deepghs/real_face_detection (YOLO, anime + real faces) run directly on ONNX Runtime."""

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("deepghs/real_face_detection", f"{FACE_MODEL}/model.onnx")
        self.sess = ort.InferenceSession(path, providers=ort.get_available_providers())
        meta = self.sess.get_modelmeta().custom_metadata_map
        size = json.loads(meta["imgsz"]) if "imgsz" in meta else [640, 640]
        self.size = (int(size[1]), int(size[0]))         # imgsz is [h, w]; PIL wants (w, h)
        self.inp = self.sess.get_inputs()[0].name

    def boxes(self, img: Image.Image):
        x = (np.asarray(img.resize(self.size, Image.BILINEAR), dtype=np.float32) / 255.0)
        out = self.sess.run(None, {self.inp: x.transpose(2, 0, 1)[None]})[0][0]
        return yolo_boxes(out, FACE_CONF, img.width / self.size[0], img.height / self.size[1])


# ---------------------------------------------------------------- scenes
def scene_groups(shots, log) -> list[int]:
    """Scene id per shot: shots whose ORB features align under a similarity transform
    (shift/scale/rotation) are the same scene."""
    try:
        import cv2
    except ImportError:
        log("  OpenCV not installed: same-scene check skipped")
        return list(range(len(shots)))
    orb = cv2.ORB_create(1500)
    feats = []
    for s in shots:
        g = np.asarray(s.img.convert("L").resize((640, max(1, round(640 * s.img.height / s.img.width)))))
        feats.append(orb.detectAndCompute(g, None))
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    parent = list(range(len(shots)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(len(shots)):
        for b in range(a + 1, len(shots)):
            (ka, da), (kb, db) = feats[a], feats[b]
            if da is None or db is None or len(da) < 2 or len(db) < 2:
                continue
            good = [m[0] for m in bf.knnMatch(da, db, k=2)
                    if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < SCENE_INLIERS:
                continue
            src = np.float32([ka[m.queryIdx].pt for m in good])
            dst = np.float32([kb[m.trainIdx].pt for m in good])
            _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
            inliers = int(mask.sum()) if mask is not None else 0
            if inliers >= SCENE_INLIERS:
                log(f"  same scene: {shots[a].path.name} ~ {shots[b].path.name} ({inliers} matches)")
                parent[find(a)] = find(b)
    return [find(i) for i in range(len(shots))]


# ---------------------------------------------------------------- image helpers
def trim_bars(img: Image.Image, thresh: float = 20):
    a = np.asarray(img.convert("L"))
    rows = np.where(np.percentile(a, 95, axis=1) > thresh)[0]
    cols = np.where(np.percentile(a, 95, axis=0) > thresh)[0]
    if rows.size == 0 or cols.size == 0:
        return img, (0, 0)
    x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
    if (x1 - x0) < img.width * 0.5 or (y1 - y0) < img.height * 0.5:
        return img, (0, 0)
    return img.crop((x0, y0, x1, y1)), (x0, y0)


def dhash(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def integral(m: np.ndarray) -> np.ndarray:
    return np.pad(m.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def box_mean(m: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 window around every pixel, clipped at the borders."""
    h, w = m.shape
    ii = integral(m)
    y0 = np.clip(np.arange(h) - r, 0, h)[:, None]
    y1 = np.clip(np.arange(h) + r + 1, 0, h)[:, None]
    x0 = np.clip(np.arange(w) - r, 0, w)[None, :]
    x1 = np.clip(np.arange(w) + r + 1, 0, w)[None, :]
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return s / ((y1 - y0) * (x1 - x0))


def entropy_map(img: Image.Image) -> np.ndarray:
    """Local Shannon entropy in bits (0..log2(LEVELS_Q)) at GRID_W resolution."""
    gh = max(1, round(img.height * GRID_W / img.width))
    g = np.asarray(img.convert("L").resize((GRID_W, gh), Image.BILINEAR), dtype=np.int32)
    q = g * LEVELS_Q // 256
    ent = np.zeros(g.shape, dtype=np.float64)
    for level in range(LEVELS_Q):
        p = box_mean((q == level).astype(np.float32), ENTROPY_RADIUS)
        nz = p > 0
        ent[nz] -= p[nz] * np.log2(p[nz])
    return ent


# ---------------------------------------------------------------- pipeline
@dataclass
class Shot:
    path: Path
    img: Image.Image
    offset: tuple
    ent: np.ndarray                  # entropy map (grid)
    text: np.ndarray                 # text + face mask (grid): regions hard levels avoid
    score: float = 0.0
    text_cover: float = 0.0
    face_cover: float = 0.0
    scene: int = 0


def mark(mask: np.ndarray, img: Image.Image, boxes):
    """Set boxes (image pixels) to 1 in a grid-resolution mask."""
    sx, sy = mask.shape[1] / img.width, mask.shape[0] / img.height
    for b in boxes:
        mask[int(b[1] * sy):int(np.ceil(b[3] * sy)) + 1,
             int(b[0] * sx):int(np.ceil(b[2] * sx)) + 1] = 1.0


def load_shots(folder: Path, detector, faces, leak_words, log):
    shots, hashes, rejected = [], [], {}
    for p in sorted(folder.glob(SHOT_PATTERN),
                    key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]):
        try:
            img, off = trim_bars(Image.open(p).convert("RGB"))
        except Exception as e:      # noqa: BLE001
            rejected[p.name] = f"unreadable: {e}"
            continue
        g = np.asarray(img.convert("L").resize((64, 36)), dtype=np.float32)
        if g.mean() < 14 or g.std() < 12:
            rejected[p.name] = "dark or flat"
            continue
        h = dhash(img)
        dup = next((shots[i].path.name for i, hh in enumerate(hashes)
                    if int((hh != h).sum()) <= DUP_BITS), None)
        if dup:
            rejected[p.name] = f"near-duplicate of {dup}"
            continue

        ent = entropy_map(img)
        text = np.zeros_like(ent, dtype=np.float32)
        cover = 0.0
        if detector is not None:
            boxes = detector.boxes(img)
            cover = min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b, _ in boxes)
                        / (img.width * img.height))
            if cover > MENU_TEXT_COVER:
                rejected[p.name] = f"text-heavy / menu ({cover:.0%} text)"
                continue
            if any(is_leak(t, leak_words) for _, t in boxes):
                rejected[p.name] = "shows the game's title"
                continue
            mark(text, img, [b for b, _ in boxes])
        fcover = 0.0
        if faces is not None:
            fboxes = faces.boxes(img)
            fcover = min(1.0, sum((b[2] - b[0]) * (b[3] - b[1]) for b in fboxes)
                         / (img.width * img.height))
            mark(text, img, fboxes)
        shots.append(Shot(p, img, off, ent, text, text_cover=cover, face_cover=fcover))
        hashes.append(h)
    for name, why in rejected.items():
        log(f"  rejected {name}: {why}")
    return shots, rejected


def pick_window(shot: Shot, area: float, target_pct: float, no_text: bool):
    """Return the crop box (trimmed-image pixels) for one level."""
    W, H = shot.img.size
    ar = OUT_W / OUT_H
    base_w = min(W, H * ar)
    cw = max(base_w * np.sqrt(area), min(MIN_CROP_W, base_w))
    ch = cw / ar

    gh, gw = shot.ent.shape
    sx, sy = gw / W, gh / H
    ww = max(1, min(gw, int(round(cw * sx))))
    wh = max(1, min(gh, int(round(ch * sy))))

    def window_means(m):
        ii = integral(m)
        s = (ii[wh:, ww:] - ii[:-wh, ww:] - ii[wh:, :-ww] + ii[:-wh, :-ww])
        return s / (ww * wh)

    ent = window_means(shot.ent)
    txt = window_means(shot.text)
    floor = ent >= MIN_WINDOW_FRAC * ent.max()
    clean = (txt == 0) if no_text else np.ones_like(floor)
    relaxed = None
    valid = floor & clean
    if not valid.any():                         # drop the detail floor first
        valid, relaxed = clean, "detail floor"
    if not valid.any():                         # then the no-text rule
        valid, relaxed = np.ones_like(floor), "no-text rule"

    target = np.quantile(ent[valid], target_pct)
    cost = np.where(valid, np.abs(ent - target), np.inf)
    py, px = np.unravel_index(int(np.argmin(cost)), cost.shape)

    x0 = min(max(0.0, px / sx), W - cw)
    y0 = min(max(0.0, py / sy), H - ch)
    box = (int(round(x0)), int(round(y0)), int(round(x0 + cw)), int(round(y0 + ch)))
    return box, float(ent[py, px]), float(txt[py, px]), relaxed


def run(args) -> int:
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))
    game = load_game(args.igdb_id)
    if game is None:
        print(f"Game {args.igdb_id} not found in {DB_PATH}.", file=sys.stderr)
        return 2
    game_dir = GAMES_DIR / str(game.igdb_id)
    folder, outdir = game_dir / "raw", game_dir / "processed"
    log(f"{game.title} ({game.igdb_id})")
    if not folder.is_dir():
        print(f"Screenshot folder not found: {folder}", file=sys.stderr)
        return 2
    found = len(list(folder.glob(SHOT_PATTERN)))
    if found != game.raw_count:
        log(f"  warning: DB lists {game.raw_count} raw screenshots, folder has {found}")

    detector = None
    if not args.no_ocr:
        try:
            detector = TextDetector()
        except ImportError:
            log("  rapidocr_onnxruntime not installed: no text detection")

    faces = None
    if not args.no_faces:
        try:
            faces = FaceDetector()
        except ImportError:
            log("  onnxruntime/huggingface_hub not installed: no face detection")
        except Exception as e:      # noqa: BLE001  (e.g. model download failed)
            log(f"  face model unavailable ({type(e).__name__}: {e}); no face detection")

    shots, rejected = load_shots(folder, detector, faces, title_words([game.title, *game.alts]), log)
    if len(shots) < 6:
        print(f"Only {len(shots)} usable screenshots; need 6.", file=sys.stderr)
        return 2

    for s, sid in zip(shots, scene_groups(shots, log)):
        s.scene = sid
    n_scenes = len({s.scene for s in shots})

    # Rank: mean detail (0..1) + visible text + faces. Least informative -> hardest level.
    max_bits = np.log2(LEVELS_Q)
    for s in shots:
        s.score = float(s.ent.mean() / max_bits
                        + 0.5 * min(1.0, s.text_cover * 10)
                        + FACE_WEIGHT * min(1.0, s.face_cover / FACE_FULL_COVER))
    ranked = sorted(shots, key=lambda s: s.score)

    # 6 picks spread across the ranking, one per scene (reuse only if < 6 scenes).
    chosen, used = [], set()
    for target in np.linspace(0, len(ranked) - 1, 6):
        free = [i for i in range(len(ranked)) if i not in chosen and
                (ranked[i].scene not in used or n_scenes < 6)]
        i = min(free, key=lambda i: (ranked[i].scene in used, abs(i - target)))
        chosen.append(i)
        used.add(ranked[i].scene)
    picks = [ranked[i] for i in sorted(chosen)]
    if n_scenes < 6:
        log(f"  only {n_scenes} distinct scenes: some levels share a scene")

    outdir.mkdir(parents=True, exist_ok=True)
    levels = []
    for lvl, (shot, area, pct) in enumerate(zip(picks, AREA_RAMP, TARGET_PCT), 1):
        box, bits, txt, relaxed = pick_window(shot, area, pct, no_text=lvl <= NO_TEXT_LEVELS)
        fn = f"screenshot_{lvl}.jpg"
        shot.img.crop(box).resize((OUT_W, OUT_H), Image.LANCZOS).save(outdir / fn, quality=90)
        ox, oy = shot.offset
        levels.append({
            "level": lvl, "file": fn, "source": shot.path.name,
            "box_in_source": [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy],
            "area": area, "screenshot_score": round(shot.score, 3),
            "face_cover": round(shot.face_cover, 4), "scene": shot.scene,
            "crop_entropy_bits": round(bits, 2), "crop_text": round(txt, 3),
            "rules_relaxed": relaxed,
        })
        log(f"  L{lvl}: {shot.path.name:<18} area {area:.2f}  score {shot.score:.2f}  "
            f"faces {shot.face_cover:.3f}  "
            f"entropy {bits:.2f}  text {txt:.2f}" + (f"  (relaxed: {relaxed})" if relaxed else ""))

    (outdir / "manifest.json").write_text(json.dumps({
        "igdb_id": game.igdb_id, "title": game.title, "usable_screenshots": len(shots),
        "rejected": rejected, "text_detection": detector is not None,
        "face_detection": faces is not None, "distinct_scenes": n_scenes, "levels": levels,
    }, indent=2), "utf-8")
    log(f"Wrote 6 levels to {outdir}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("igdb_id", type=int, help="IGDB game id (must exist in data/games.db)")
    ap.add_argument("--no-ocr", action="store_true", help="skip text detection")
    ap.add_argument("--no-faces", action="store_true", help="skip face detection")
    ap.add_argument("--quiet", action="store_true")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()