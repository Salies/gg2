# VIBECODED EXPERIMENT

#!/usr/bin/env python3
"""
pick_levels.v2.py - turn a game's screenshots into 6 progressively easier
"guess the game" images. No CLIP; small models only.

Difficulty ("ease") of a crop is a weighted mix of cheap signals:
  zoom      wider crop = easier
  ident     identifiability: is the crop more similar to this game's OTHER screenshots
            than to any other game's? (kNN on small-model embeddings vs. a bank built
            from every other game you've processed)
  hud       overlap with the HUD/UI, found by stacking the game's screenshots and keeping
            edges that appear in the same place in most of them (no model)
  text      overlap with detected text (RapidOCR, lightweight ONNX)
  center    overlap with the frame center, where third-person protagonists sit

Levels 1-2 must also pass hard rules: no HUD, no text, not centered, low identifiability.
Crops that show the game's title are never used.

Paths (relative to this script)
  reads   data/games.db                                        (title, alt names)
          data/games/<igdb_id>/raw/screenshot_<idx>.jpg        (idx 0-indexed)
  writes  data/games/<igdb_id>/processed/screenshot_<order>.jpg  (order 1-indexed, 1 = hardest)
          data/games/<igdb_id>/processed/manifest.json
          data/games/<igdb_id>/embeddings.npz                     (this game's share of the kNN bank)

Usage
  # 1. bootstrap the bank once (embeddings only, fast; repeat for every game you have)
  python pick_levels.v2.py 26226 --embed-only
  # 2. pick levels
  python pick_levels.v2.py 26226

  The bank is every data/games/*/embeddings.npz made with the same embedding model.
  Identifiability is down-weighted until the bank holds --min-bank-games other games.

Embedding backends (--embed-model)
  auto       (default) DINOv2-small ONNX, downloaded once from Hugging Face; falls back
             to "classic" if it can't be downloaded
  classic    no model: color + gradient histograms. Weaker, but zero dependencies
  <path>     any image ONNX model taking [N,3,H,W] ImageNet-normalized input

Dependencies
  pip install pillow numpy                        # required
  pip install onnxruntime huggingface_hub         # embedding model
  pip install rapidocr_onnxruntime                # text detection / title leaks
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


# --------------------------------------------------------------------------- config
@dataclass
class Config:
    out_w: int = 1280
    out_h: int = 720
    min_crop_w: int = 360            # smallest crop width in source pixels
    side_fracs: tuple = (0.30, 0.42, 0.58, 0.78, 1.0)
    crops_per_scale: int = 3
    targets: tuple = (0.03, 0.22, 0.42, 0.62, 0.82, 0.97)
    min_gap: float = 0.04
    min_entropy: float = 3.0
    min_edges: float = 0.03
    dup_bits: int = 6
    menu_text_cover: float = 0.12
    title_match: float = 0.85
    beam_width: int = 400
    reuse_penalty: float = 0.08
    # ease weights
    w_zoom: float = 0.35
    w_ident: float = 0.35
    w_hud: float = 0.12
    w_text: float = 0.10
    w_center: float = 0.08
    # hard rules for the first levels
    strict_levels: int = 2
    early_max_hud: float = 0.02
    early_max_center: float = 0.5
    early_max_ident: float = 0.6     # identifiability percentile
    # HUD detection
    hud_grid: tuple = (192, 108)
    hud_freq: float = 0.6            # edge must appear in >= 60% of screenshots
    hud_min_shots: int = 5
    hud_max_cover: float = 0.5
    # kNN bank
    knn_k: int = 5
    bank_per_game: int = 48
    min_bank_games: int = 20
    center_box: tuple = (0.35, 0.35, 0.65, 0.80)   # normalized


DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "games.db"
GAMES_DIR = DATA_DIR / "games"
SHOT_PATTERN = "screenshot_*"


STOPWORDS = {"the", "of", "and", "a", "an", "to", "in", "on", "for", "edition", "game",
             "remastered", "remake", "hd", "definitive", "complete", "deluxe",
             "ii", "iii", "iv", "vi", "vii", "viii"}


# --------------------------------------------------------------------------- data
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
        return GameInfo(igdb_id=igdb_id, title=row[0], alts=alts, raw_count=row[1])
    finally:
        con.close()


@dataclass
class Shot:
    path: Path
    img: Image.Image                 # trimmed RGB
    offset: tuple                    # trim offset inside the original
    text_boxes: list = field(default_factory=list)
    leak_boxes: list = field(default_factory=list)


@dataclass
class Cand:
    shot: int
    box: tuple                       # trimmed coords
    side: float
    hud: float = 0.0
    text: float = 0.0
    center: float = 0.0
    margin: float | None = None      # own-game sim - other-game sim
    ident: float | None = None       # percentile of margin within this game
    early_ok: bool = True
    ease: float = 0.0


# --------------------------------------------------------------------------- image helpers
def gray_small(img: Image.Image, w: int = 256, h: int | None = None) -> np.ndarray:
    if h is None:
        h = max(1, round(img.height * w / img.width))
    return np.asarray(img.convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32)


def edge_map(g: np.ndarray, thresh: float = 24) -> np.ndarray:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:] = np.abs(np.diff(g, axis=1))
    gy[1:, :] = np.abs(np.diff(g, axis=0))
    return ((gx + gy) > thresh).astype(np.float32)


def dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out = np.maximum(out, np.roll(np.roll(m, dy, 0), dx, 1))
    return out


def stats(img: Image.Image):
    g = gray_small(img)
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256) / g.size
    nz = hist[hist > 0]
    return float(-(nz * np.log2(nz)).sum()), float(edge_map(g).mean()), float(g.mean()), float(g.std())


def dhash(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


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


def inter_area(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    i = inter_area(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def pct(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= 1:
        return np.zeros(len(x))
    return np.argsort(np.argsort(x, kind="stable"), kind="stable") / (len(x) - 1)


def integral(m: np.ndarray) -> np.ndarray:
    return np.pad(m.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def region_mean(ii: np.ndarray, nbox) -> float:
    """Mean of the map over a box given in normalized [0,1] coords."""
    gh, gw = ii.shape[0] - 1, ii.shape[1] - 1
    x0 = min(int(nbox[0] * gw), gw - 1)
    y0 = min(int(nbox[1] * gh), gh - 1)
    x1 = min(max(int(round(nbox[2] * gw)), x0 + 1), gw)
    y1 = min(max(int(round(nbox[3] * gh)), y0 + 1), gh)
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    return float(s / ((y1 - y0) * (x1 - x0)))


# --------------------------------------------------------------------------- title leaks / OCR
def norm_tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def title_words(names: list[str]) -> list[str]:
    words = set()
    for n in names:
        toks = norm_tokens(n)
        long = [t for t in toks if len(t) >= 4 and t not in STOPWORDS]
        words.update(long if long else [" ".join(toks)])
    return [w for w in words if w]


def partial_ratio(a: str, b: str) -> float:
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if not short:
        return 0.0
    best = 0.0
    for i in range(len(long) - len(short) + 1):
        best = max(best, SequenceMatcher(None, short, long[i:i + len(short)]).ratio())
        if best == 1.0:
            break
    return best


def is_leak(text: str, words: list[str], th: float) -> bool:
    t = " ".join(norm_tokens(text))
    if not t:
        return False
    return any(len(t) >= len(w) * 0.7 and partial_ratio(w, t) >= th for w in words)


class Ocr:
    """RapidOCR (PaddleOCR models on ONNX Runtime, bundled in the wheel); EasyOCR fallback."""

    def __init__(self):
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.kind, self.engine = "rapidocr", RapidOCR()
        except ImportError:
            import easyocr
            self.kind, self.engine = "easyocr", easyocr.Reader(["en"], verbose=False)

    def read(self, img: Image.Image):
        arr = np.asarray(img)
        if self.kind == "rapidocr":
            res, _ = self.engine(arr)
            items = [(pts, text, float(conf)) for pts, text, conf in (res or [])]
        else:
            items = self.engine.readtext(arr)
        out = []
        for pts, text, conf in items:
            if float(conf) < 0.3:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out.append(((float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))), text))
        return out


# --------------------------------------------------------------------------- embeddings
class ClassicEmbedder:
    """No model: HSV color histogram + gradient-orientation histograms on a 2x2 grid."""
    tag = "classic-v1"

    def embed(self, images):
        out = []
        for im in images:
            small = im.resize((128, 72), Image.BILINEAR)
            hsv = np.asarray(small.convert("HSV"), dtype=np.int32)
            h, s, v = hsv[..., 0] * 8 // 256, hsv[..., 1] * 4 // 256, hsv[..., 2] * 4 // 256
            col = np.bincount((h * 16 + s * 4 + v).ravel(), minlength=128).astype(np.float32)
            col = np.sqrt(col / col.sum())
            g = np.asarray(small.convert("L"), dtype=np.float32)
            gx = np.zeros_like(g)
            gy = np.zeros_like(g)
            gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
            gy[1:-1, :] = g[2:, :] - g[:-2, :]
            mag = np.hypot(gx, gy)
            ang = ((np.arctan2(gy, gx) % np.pi) / np.pi * 9).astype(int) % 9
            grads = []
            for cy in range(2):
                for cx in range(2):
                    sl = (slice(cy * 36, cy * 36 + 36), slice(cx * 64, cx * 64 + 64))
                    hh = np.bincount(ang[sl].ravel(), weights=mag[sl].ravel(), minlength=9)
                    grads.append(hh / (np.linalg.norm(hh) + 1e-6))
            vec = np.concatenate([col, 0.5 * np.concatenate(grads)])
            out.append(vec / (np.linalg.norm(vec) + 1e-9))
        return np.stack(out).astype(np.float32)


class OnnxEmbedder:
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, path: str):
        import onnxruntime as ort
        p = Path(path)
        self.sess = ort.InferenceSession(str(p), providers=ort.get_available_providers())
        inp = self.sess.get_inputs()[0]
        self.inp = inp.name
        n, _, h, w = inp.shape
        self.batch = n if isinstance(n, int) else 16
        # Many exports (DINOv2 included) declare dynamic H/W but have position embeddings
        # fixed at 224x224, so use 224 unless the model states a fixed size.
        self.size = (w, h) if isinstance(h, int) and isinstance(w, int) else (224, 224)
        outs = [o.name for o in self.sess.get_outputs()]
        self.out = "pooler_output" if "pooler_output" in outs else outs[0]
        self.tag = f"onnx:{p.name}:{p.stat().st_size}:{self.size[0]}x{self.size[1]}:tiles"

    def _tiles(self, im: Image.Image):
        # Square input would squash a 16:9 crop; embed a left and a right square instead.
        w, h = im.size
        if self.size[0] != self.size[1] or w <= h:
            return [im]
        return [im.crop((0, 0, h, h)), im.crop((w - h, 0, w, h))]

    def _run(self, tiles):
        res = []
        for i in range(0, len(tiles), self.batch):
            x = np.stack([
                ((np.asarray(t.resize(self.size, Image.BICUBIC), dtype=np.float32) / 255.0
                  - self.MEAN) / self.STD).transpose(2, 0, 1)
                for t in tiles[i:i + self.batch]])
            y = self.sess.run([self.out], {self.inp: x})[0]
            if y.ndim == 3:                 # [N, tokens, D] -> CLS token
                y = y[:, 0]
            y = y.reshape(len(x), -1)
            res.append(y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-9))
        return np.concatenate(res)

    def embed(self, images):
        tiles, owner = [], []
        for k, im in enumerate(images):
            for t in self._tiles(im):
                tiles.append(t)
                owner.append(k)
        f = self._run(tiles)
        out = np.zeros((len(images), f.shape[1]), dtype=np.float32)
        np.add.at(out, np.array(owner), f)
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def make_embedder(spec: str, log):
    if spec == "classic":
        return ClassicEmbedder()
    if spec == "auto":
        try:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download("Xenova/dinov2-small", "onnx/model.onnx")
            return OnnxEmbedder(path)
        except Exception as e:              # noqa: BLE001
            log(f"  couldn't load DINOv2-small ({type(e).__name__}: {e}); using classic descriptor")
            return ClassicEmbedder()
    return OnnxEmbedder(spec)


def load_bank(root: Path, own_id: str, tag: str):
    vecs, games = [], 0
    for p in root.glob("*/embeddings.npz"):
        if p.parent.name == own_id:
            continue
        try:
            z = np.load(p)
            if str(z["tag"]) != tag:
                continue
            vecs.append(z["vecs"].astype(np.float32))
            games += 1
        except Exception:                   # noqa: BLE001
            continue
    return (np.concatenate(vecs) if vecs else None), games


def save_bank_share(path: Path, emb: np.ndarray, tag: str, n: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), size=min(n, len(emb)), replace=False)
    np.savez_compressed(path, vecs=emb[idx].astype(np.float16), tag=np.array(tag))


# --------------------------------------------------------------------------- pipeline
def load_shots(folder: Path, pattern: str, cfg: Config, ocr, leak_words, log):
    paths = sorted((p for p in folder.glob(pattern)
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}), key=natural_key)
    shots, hashes, rejected = [], [], {}
    for p in paths:
        try:
            raw = Image.open(p).convert("RGB")
        except Exception as e:              # noqa: BLE001
            rejected[p.name] = f"unreadable: {e}"
            continue
        img, off = trim_bars(raw)
        ent, edges, mean, std = stats(img)
        if mean < 14 or std < 12:
            rejected[p.name] = "dark or flat"
            continue
        if ent < cfg.min_entropy or edges < cfg.min_edges:
            rejected[p.name] = f"low information (entropy {ent:.2f}, edges {edges:.3f})"
            continue
        h = dhash(img)
        dup = next((shots[i].path.name for i, hh in enumerate(hashes)
                    if int((hh != h).sum()) <= cfg.dup_bits), None)
        if dup:
            rejected[p.name] = f"near-duplicate of {dup}"
            continue
        shot = Shot(p, img, off)
        if ocr is not None:
            boxes = ocr.read(img)
            cover = min(1.0, sum(area(b) for b, _ in boxes) / (img.width * img.height))
            if cover > cfg.menu_text_cover:
                rejected[p.name] = f"text-heavy / menu ({cover:.0%} text)"
                continue
            shot.text_boxes = [b for b, _ in boxes]
            if leak_words:
                shot.leak_boxes = [b for b, t in boxes if is_leak(t, leak_words, cfg.title_match)]
                if shot.leak_boxes:
                    log(f"  {p.name}: title text in {len(shot.leak_boxes)} box(es); crops avoid it")
        shots.append(shot)
        hashes.append(h)
    for name, why in rejected.items():
        log(f"  rejected {name}: {why}")
    return shots, rejected


def hud_mask(shots: list[Shot], cfg: Config, log):
    """Edges present at the same place in most screenshots = HUD/UI overlay."""
    if len(shots) < cfg.hud_min_shots:
        log(f"  HUD detection skipped (needs {cfg.hud_min_shots}+ screenshots)")
        return None
    gw, gh = cfg.hud_grid
    freq = np.zeros((gh, gw), dtype=np.float32)
    for s in shots:
        freq += dilate(edge_map(gray_small(s.img, gw, gh), 30), 1)
    freq /= len(shots)
    m = dilate((freq >= cfg.hud_freq).astype(np.float32), 2)
    cover = float(m.mean())
    if cover > cfg.hud_max_cover:
        log(f"  HUD mask covers {cover:.0%} (screenshots too alike); ignoring it")
        return None
    log(f"  HUD mask covers {cover:.1%} of the frame")
    return m


def propose(si: int, shot: Shot, cfg: Config, hud_m) -> list[Cand]:
    img = shot.img
    W, H = img.size
    ar = cfg.out_w / cfg.out_h
    base_w = min(W, H * ar)
    base_h = base_w / ar
    e = edge_map(gray_small(img, 320))
    hud_ii = None
    if hud_m is not None:
        hud_ii = integral(hud_m)
        # HUD edges are not "interesting" scenery: ignore them when placing crops
        hm = np.asarray(Image.fromarray((hud_m * 255).astype(np.uint8))
                        .resize((e.shape[1], e.shape[0]), Image.NEAREST)) > 127
        e = e * ~hm
    e_ii = integral(e)
    cb = cfg.center_box
    cbox = (cb[0] * W, cb[1] * H, cb[2] * W, cb[3] * H)

    def norm(b):
        return (b[0] / W, b[1] / H, b[2] / W, b[3] / H)

    out: list[Cand] = []
    for f in cfg.side_fracs:
        cw, ch = base_w * f, base_h * f
        if cw < cfg.min_crop_w and f < 1.0:
            continue
        xs = np.linspace(0, W - cw, 7) if W - cw > 1 else [max(0.0, (W - cw) / 2)]
        ys = np.linspace(0, H - ch, 7) if H - ch > 1 else [max(0.0, (H - ch) / 2)]
        boxes = []
        for y in ys:
            for x in xs:
                b = (x, y, x + cw, y + ch)
                boxes.append((region_mean(e_ii, norm(b)), b,
                              region_mean(hud_ii, norm(b)) if hud_ii is not None else 0.0,
                              inter_area(b, cbox) / area(cbox)))
        boxes.sort(key=lambda t: t[0], reverse=True)
        clean = [t for t in boxes if t[2] <= cfg.early_max_hud and t[3] <= cfg.early_max_center]

        kept = []
        # best HUD-free, off-center crops first (candidates for early levels), then best overall
        for pool in (clean, boxes):
            n_pool = 0
            for _, b, hud, cen in pool:
                if n_pool >= cfg.crops_per_scale:
                    break
                if any(iou(b, k) > 0.5 for k in kept):
                    continue
                bi = tuple(int(round(v)) for v in b)
                if any(inter_area(bi, lb) > 0.3 * area(lb) for lb in shot.leak_boxes):
                    continue
                ent, edges, _, std = stats(img.crop(bi))
                if ent < cfg.min_entropy or edges < cfg.min_edges or std < 12:
                    continue
                kept.append(b)
                n_pool += 1
                out.append(Cand(
                    si, bi, f, hud=hud,
                    text=min(1.0, sum(inter_area(bi, tb) for tb in shot.text_boxes) / area(bi)),
                    center=cen,
                ))
    return out


def identifiability(cands, emb, bank, k):
    """margin = mean top-k cosine to own game's other screenshots - mean top-k to the bank."""
    shots = np.array([c.shot for c in cands])
    own_sim = emb @ emb.T
    own_sim[shots[:, None] == shots[None, :]] = -np.inf      # exclude same screenshot
    kk = max(1, min(k, int((own_sim[0] > -np.inf).sum())))
    own = np.sort(own_sim, axis=1)[:, -kk:].mean(1)
    other_sim = emb @ bank.T
    ko = min(k, bank.shape[0])
    other = np.partition(other_sim, -ko, axis=1)[:, -ko:].mean(1)
    margin = own - other
    margin[~np.isfinite(margin)] = 0.0
    return margin


def score(cands, cfg: Config, w_ident: float):
    min_side = min(cfg.side_fracs)
    zoom = np.array([(c.side - min_side) / (1 - min_side) for c in cands])
    hud = np.array([min(1.0, c.hud * 4) for c in cands])
    text = np.array([min(1.0, c.text * 8) for c in cands])
    center = np.array([c.center for c in cands])
    ident = np.array([c.ident if c.ident is not None else 0.0 for c in cands])
    w = np.array([cfg.w_zoom, w_ident, cfg.w_hud, cfg.w_text, cfg.w_center])
    raw = (w[0] * zoom + w[1] * ident + w[2] * hud + w[3] * text + w[4] * center) / w.sum()
    for c, e in zip(cands, pct(raw)):
        c.ease = float(e)
        c.early_ok = (c.hud <= cfg.early_max_hud and c.text == 0 and
                      c.center <= cfg.early_max_center and
                      (c.ident is None or w_ident == 0 or c.ident <= cfg.early_max_ident))


def select(cands, cfg: Config, allow_reuse: bool, strict: bool):
    order = sorted(range(len(cands)), key=lambda i: cands[i].ease)
    beam = [(0.0, -1.0, frozenset(), ())]
    for lvl, t in enumerate(cfg.targets):
        nxt = []
        for cost, last, used, picks in beam:
            for i in order:
                c = cands[i]
                if c.ease <= last + cfg.min_gap or abs(c.ease - t) > 0.4:
                    continue
                if strict and lvl < cfg.strict_levels and not c.early_ok:
                    continue
                pen = 0.0
                if c.shot in used:
                    if not allow_reuse:
                        continue
                    pen = cfg.reuse_penalty
                nxt.append((cost + (c.ease - t) ** 2 + pen, c.ease, used | {c.shot}, picks + (i,)))
        if not nxt:
            return None
        nxt.sort(key=lambda s: s[0])
        beam = nxt[:cfg.beam_width]
    return beam[0][3]


def run(args) -> int:
    cfg = Config(min_bank_games=args.min_bank_games)
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))

    game = load_game(args.igdb_id)
    if game is None:
        print(f"Game {args.igdb_id} not found in {DB_PATH}.", file=sys.stderr)
        return 2
    gid = str(game.igdb_id)
    game_dir = GAMES_DIR / gid
    folder = game_dir / "raw"
    outdir = game_dir / "processed"
    names = [game.title, *game.alts]
    log(f"{game.title} ({gid}): {len(game.alts)} alt names")

    ocr = None
    if not args.no_ocr and not args.embed_only:
        try:
            ocr = Ocr()
        except ImportError:
            log("  no OCR library installed: text and title leaks will not be detected")

    if not folder.is_dir():
        print(f"Screenshot folder not found: {folder}", file=sys.stderr)
        return 2
    found = len(list(folder.glob(SHOT_PATTERN)))
    if found != game.raw_count:
        log(f"  warning: DB lists {game.raw_count} raw screenshots, folder has {found}")
    shots, rejected = load_shots(folder, SHOT_PATTERN, cfg, ocr, title_words(names), log)
    if not shots:
        print("No usable screenshots.", file=sys.stderr)
        return 2

    mask = None if args.embed_only else hud_mask(shots, cfg, log)
    cands = [c for si, s in enumerate(shots) for c in propose(si, s, cfg, mask)]
    log(f"  {len(shots)} usable screenshots, {len(cands)} candidate crops")
    if len(cands) < 6:
        print("Not enough usable crops.", file=sys.stderr)
        return 2

    embedder = make_embedder(args.embed_model, log)
    emb = embedder.embed([shots[c.shot].img.crop(c.box) for c in cands])
    save_bank_share(game_dir / "embeddings.npz", emb, embedder.tag, cfg.bank_per_game, seed=game.igdb_id)
    if args.embed_only:
        log(f"  saved bank embeddings ({embedder.tag})")
        return 0

    bank, bank_games = load_bank(GAMES_DIR, gid, embedder.tag)
    w_ident = 0.0
    if bank is not None and len(shots) > 1:
        margin = identifiability(cands, emb, bank, cfg.knn_k)
        for c, m, p in zip(cands, margin, pct(margin)):
            c.margin, c.ident = float(m), float(p)
        w_ident = cfg.w_ident * min(1.0, bank_games / cfg.min_bank_games)
    log(f"  kNN bank: {bank_games} other games -> identifiability weight {w_ident:.2f}")

    score(cands, cfg, w_ident)

    picks, mode = None, None
    for strict, reuse in ((True, False), (True, True), (False, False), (False, True)):
        picks = select(cands, cfg, allow_reuse=reuse, strict=strict)
        if picks is not None:
            mode = ("strict" if strict else "relaxed") + (" + reuse" if reuse else "")
            break
    if picks is None:
        print("Selection failed.", file=sys.stderr)
        return 2
    if mode != "strict":
        log(f"  selection needed fallback: {mode}")

    outdir.mkdir(parents=True, exist_ok=True)
    levels = []
    for lvl, i in enumerate(picks, 1):
        c = cands[i]
        s = shots[c.shot]
        fn = f"screenshot_{lvl}.jpg"
        s.img.crop(c.box).resize((cfg.out_w, cfg.out_h), Image.LANCZOS).save(outdir / fn, quality=90)
        ox, oy = s.offset
        levels.append({
            "level": lvl, "file": fn, "source": s.path.name,
            "box_in_source": [c.box[0] + ox, c.box[1] + oy, c.box[2] + ox, c.box[3] + oy],
            "zoom": round(c.side, 2), "ease": round(c.ease, 3),
            "ident": None if c.ident is None else round(c.ident, 3),
            "margin": None if c.margin is None else round(c.margin, 4),
            "hud": round(c.hud, 3), "text": round(c.text, 3), "center": round(c.center, 3),
        })

    review = []
    if w_ident < cfg.w_ident:
        review.append(f"kNN bank has only {bank_games} other games")
    if isinstance(embedder, ClassicEmbedder):
        review.append("classic descriptor used instead of an embedding model")
    if mode != "strict":
        review.append(f"selection fallback: {mode}")
    if ocr is None:
        review.append("title leaks not checked")
    if mask is None:
        review.append("no HUD mask")

    (outdir / "manifest.json").write_text(json.dumps({
        "igdb_id": game.igdb_id, "title": game.title, "embedder": embedder.tag,
        "bank_games": bank_games, "identifiability_weight": round(w_ident, 3),
        "hud_mask_cover": None if mask is None else round(float(mask.mean()), 3),
        "usable_screenshots": len(shots), "rejected": rejected, "selection": mode,
        "needs_review": bool(review), "review_reasons": review, "levels": levels,
    }, indent=2), "utf-8")

    log(f"Wrote 6 levels to {outdir}")
    for L in levels:
        idt = "  -  " if L["ident"] is None else f"{L['ident']:.2f}"
        log(f"  L{L['level']}: {L['source']:<18} zoom {L['zoom']:.2f}  ident {idt}  "
            f"hud {L['hud']:.2f}  text {L['text']:.2f}  center {L['center']:.2f}  ease {L['ease']:.2f}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("igdb_id", type=int, help="IGDB game id (must exist in data/games.db)")
    ap.add_argument("--embed-model", default="auto", help="auto | classic | path/to/model.onnx")
    ap.add_argument("--embed-only", action="store_true", help="only add this game to the kNN bank")
    ap.add_argument("--min-bank-games", type=int, default=20)
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR")
    ap.add_argument("--quiet", action="store_true")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()