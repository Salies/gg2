# VIBECODED EXPERIMENT

#!/usr/bin/env python3
"""
pick_levels.py - turn a folder of game screenshots into 6 progressively easier
"guess the game" images, with no human curation.

Pipeline
  1. Clean      Trim letterbox bars, drop black/flat/loading screens, drop near-duplicates.
  2. OCR        (optional) Find text boxes. Drop menu/title-screen-like screenshots and
                mark boxes that spell the game's name so no crop ever shows them.
  3. Candidates For every screenshot, propose crops at several zoom levels, placed on
                the most detailed regions, always at the output aspect ratio.
  4. Score      "Ease" = how recognizable a crop is. With CLIP we ask "which of these N
                games is this?" and use the probability on the correct title. That is
                blended with a cheap heuristic (zoom level, visible UI/text) so games CLIP
                doesn't know still get a sensible order.
  5. Select     Beam search for 6 crops from 6 different screenshots whose ease
                percentiles hit the targets (hard -> easy), strictly increasing.
  6. Export     processed/screenshot_1.jpg .. screenshot_6.jpg (1 = hardest) +
                manifest.json (with a needs_review flag).

Usage
  python pick_levels.py 26226

  Reads  data/games.db                                      (title, alt names, similar games)
         data/games/<igdb_id>/raw/screenshot_<idx>.jpg      (idx 0-indexed)
  Writes data/games/<igdb_id>/processed/screenshot_<order>.jpg  (order 1-indexed)

  CLIP distractors are the game's `similar_game` rows, the other games in the DB, and
  a generic list of popular games as padding (30-80 titles works well).

  --no-clip   heuristic only (no torch needed)
  --no-ocr    skip OCR (no easyocr needed; title leaks will NOT be caught)

Dependencies
  pip install pillow numpy
  pip install torch open_clip_torch     # CLIP scoring
  pip install easyocr                   # title-leak / menu detection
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
    min_crop_w: int = 360            # smallest crop width in source pixels (limits upscaling)
    side_fracs: tuple = (0.30, 0.42, 0.58, 0.78, 1.0)   # crop size relative to largest window
    crops_per_scale: int = 3         # crop positions kept per zoom level per screenshot
    targets: tuple = (0.03, 0.22, 0.42, 0.62, 0.82, 0.97)  # ease percentile per level
    min_gap: float = 0.04            # each level must be at least this much easier
    min_entropy: float = 3.0         # information floor (bits); low enough for pixel art
    min_edges: float = 0.03          # information floor (edge density)
    dup_bits: int = 6                # dHash Hamming distance for "duplicate"
    menu_text_cover: float = 0.12    # screenshot dropped if text covers more than this
    title_match: float = 0.85        # fuzzy match threshold for title leaks
    beam_width: int = 400
    reuse_penalty: float = 0.08      # only used if <6 usable screenshots remain
    min_distractors: int = 40        # pad with DEFAULT_DISTRACTORS up to this many
    clip_model: str = "ViT-L-14"
    clip_pretrained: str = "openai"


DATA_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DATA_DIR / "games.db"
GAMES_DIR = DATA_DIR / "games"
SHOT_PATTERN = "screenshot_*"


STOPWORDS = {"the", "of", "and", "a", "an", "to", "in", "on", "for", "edition", "game",
             "remastered", "remake", "hd", "definitive", "complete", "deluxe",
             "ii", "iii", "iv", "vi", "vii", "viii"}

# Generic distractors, used to pad the DB-derived list when it is short.
DEFAULT_DISTRACTORS = [
    "Minecraft", "Grand Theft Auto V", "The Elder Scrolls V: Skyrim", "Dark Souls",
    "Elden Ring", "The Legend of Zelda: Breath of the Wild", "Super Mario Odyssey",
    "Red Dead Redemption 2", "Fortnite", "Overwatch", "Portal 2", "Half-Life 2",
    "Hollow Knight", "Celeste", "Stardew Valley", "Terraria", "Doom", "Halo 3",
    "Call of Duty: Modern Warfare", "Counter-Strike", "League of Legends", "Dota 2",
    "World of Warcraft", "Final Fantasy VII", "Persona 5", "Mass Effect 2",
    "Fallout 4", "BioShock", "Uncharted 4", "The Last of Us", "God of War",
    "Hades", "Cuphead", "Sonic the Hedgehog", "Street Fighter II", "Tetris",
    "Civilization VI", "StarCraft II", "Cities: Skylines", "Rocket League",
    "Among Us", "Undertale", "Resident Evil 4", "Metal Gear Solid", "Bloodborne",
]


# --------------------------------------------------------------------------- data
@dataclass
class GameInfo:
    igdb_id: int
    title: str
    alts: list[str]
    similar: list[str]
    others: list[str]                # other games stored in the DB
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

        def names(sql):
            return [r[0] for r in con.execute(sql, (igdb_id,))]

        return GameInfo(
            igdb_id=igdb_id,
            title=row[0],
            raw_count=row[1],
            alts=names("select game_alt_name from alt_name where igdb_game_id = ?"),
            similar=names("select similar_game_name from similar_game where igdb_game_id = ?"),
            others=names("select game_name from game where igdb_id != ?"),
        )
    finally:
        con.close()


def is_latin(s: str) -> bool:
    """True if most letters are ASCII; CLIP's text encoder handles little else."""
    letters = [ch for ch in s if ch.isalpha()]
    return bool(letters) and sum(ch.isascii() for ch in letters) / len(letters) >= 0.8


def build_distractors(game: GameInfo, cfg: Config) -> list[str]:
    out = list(game.similar) + list(game.others)
    for d in DEFAULT_DISTRACTORS:
        if len(out) >= cfg.min_distractors:
            break
        if d not in out:
            out.append(d)
    return out


@dataclass
class Shot:
    path: Path
    img: Image.Image                 # trimmed RGB image
    offset: tuple                    # (x, y) of trimmed image inside the original
    text_boxes: list = field(default_factory=list)   # [(x0, y0, x1, y1)]
    leak_boxes: list = field(default_factory=list)   # boxes whose text spells the title


@dataclass
class Cand:
    shot: int
    box: tuple                       # (x0, y0, x1, y1) in trimmed coords
    side: float                      # zoom level, 1.0 = widest window
    text_cover: float = 0.0
    heur: float = 0.0
    clip_p: float | None = None
    clip_rank: int | None = None
    ease: float = 0.0


# --------------------------------------------------------------------------- image helpers
def gray_small(img: Image.Image, w: int = 256) -> np.ndarray:
    h = max(1, round(img.height * w / img.width))
    return np.asarray(img.convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32)


def edge_map(g: np.ndarray, thresh: float = 24) -> np.ndarray:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:] = np.abs(np.diff(g, axis=1))
    gy[1:, :] = np.abs(np.diff(g, axis=0))
    return ((gx + gy) > thresh).astype(np.float32)


def stats(img: Image.Image):
    """entropy (bits), edge density, mean, std - all on a small grayscale copy."""
    g = gray_small(img)
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256) / g.size
    nz = hist[hist > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    return entropy, float(edge_map(g).mean()), float(g.mean()), float(g.std())


def dhash(img: Image.Image) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def trim_bars(img: Image.Image, thresh: float = 20):
    """Remove black letterbox/pillarbox bars. Returns (image, (x_off, y_off))."""
    a = np.asarray(img.convert("L"))
    rows = np.where(np.percentile(a, 95, axis=1) > thresh)[0]
    cols = np.where(np.percentile(a, 95, axis=0) > thresh)[0]
    if rows.size == 0 or cols.size == 0:
        return img, (0, 0)
    x0, y0, x1, y1 = int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1
    if (x1 - x0) < img.width * 0.5 or (y1 - y0) < img.height * 0.5:
        return img, (0, 0)           # probably a dark scene, not bars
    return img.crop((x0, y0, x1, y1)), (x0, y0)


def inter_area(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def iou(a, b) -> float:
    i = inter_area(a, b)
    return i / (area(a) + area(b) - i + 1e-9)


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


# --------------------------------------------------------------------------- title leaks
def norm_tokens(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).split()


def title_words(names: list[str]) -> list[str]:
    """Distinctive words of the title(s); whole title if it has no long words (e.g. 'Ico')."""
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
    for w in words:
        if len(t) < len(w) * 0.7:
            continue
        if partial_ratio(w, t) >= th:
            return True
    return False


class Ocr:
    def __init__(self):
        import easyocr
        self.reader = easyocr.Reader(["en"], verbose=False)

    def read(self, img: Image.Image):
        out = []
        for pts, text, conf in self.reader.readtext(np.asarray(img)):
            if conf < 0.3:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out.append(((float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))), text))
        return out


# --------------------------------------------------------------------------- CLIP
class ClipScorer:
    TEMPLATES = ("a screenshot of the video game {}.", "gameplay from {}.", "{}, a video game.")

    def __init__(self, title, alts, distractors, model="ViT-L-14", pretrained="openai"):
        import torch
        import open_clip
        self.torch = torch
        if torch.cuda.is_available():
            self.dev = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            self.dev = "mps"
        else:
            self.dev = "cpu"
        self.model, _, self.prep = open_clip.create_model_and_transforms(
            model, pretrained=pretrained, device=self.dev)
        self.model.eval()
        tok = open_clip.get_tokenizer(model)

        excluded = {n.lower().strip() for n in [title, *alts]}
        others, seen = [], set()
        for d in distractors:
            k = d.lower().strip()
            if k and k not in excluded and k not in seen:
                seen.add(k)
                others.append(d.strip())
        self.names = [title] + others
        groups = [[title, *alts]] + [[o] for o in others]

        with torch.no_grad():
            embs = []
            for g in groups:
                texts = [t.format(n) for n in g for t in self.TEMPLATES]
                z = self.model.encode_text(tok(texts).to(self.dev)).float()
                z = z / z.norm(dim=-1, keepdim=True)
                m = z.mean(0)
                embs.append(m / m.norm())
            self.text = torch.stack(embs)
            self.scale = float(self.model.logit_scale.exp())

    def _tiles(self, im: Image.Image):
        # CLIP preprocessing center-crops to a square, which would drop the sides of a
        # 16:9 crop. Score a left and a right square instead and average them.
        w, h = im.size
        if w <= h:
            return [im]
        return [im.crop((0, 0, h, h)), im.crop((w - h, 0, w, h))]

    def score(self, images, batch: int = 16):
        torch = self.torch
        tiles, owner = [], []
        for k, im in enumerate(images):
            for t in self._tiles(im):
                tiles.append(t)
                owner.append(k)
        feats = []
        with torch.no_grad():
            for i in range(0, len(tiles), batch):
                x = torch.stack([self.prep(t) for t in tiles[i:i + batch]]).to(self.dev)
                f = self.model.encode_image(x).float()
                feats.append(f / f.norm(dim=-1, keepdim=True))
            feats = torch.cat(feats)
            owner_t = torch.tensor(owner, device=feats.device)
            img = torch.zeros(len(images), feats.shape[1], device=feats.device)
            img.index_add_(0, owner_t, feats)
            img = img / img.norm(dim=-1, keepdim=True)
            logits = self.scale * img @ self.text.T
            p = logits.softmax(-1)[:, 0]
            rank = (logits > logits[:, :1]).sum(-1) + 1
        return p.cpu().numpy(), rank.cpu().numpy()


# --------------------------------------------------------------------------- pipeline
def load_shots(folder: Path, pattern: str, cfg: Config, ocr, leak_words, log):
    paths = sorted(folder.glob(pattern), key=natural_key)
    paths = [p for p in paths if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    shots, hashes, rejected = [], [], {}
    for p in paths:
        try:
            raw = Image.open(p).convert("RGB")
        except Exception as e:                      # noqa: BLE001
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
            shot.leak_boxes = [b for b, t in boxes if is_leak(t, leak_words, cfg.title_match)]
            if shot.leak_boxes:
                log(f"  {p.name}: title text found in {len(shot.leak_boxes)} box(es); crops avoid it")
        shots.append(shot)
        hashes.append(h)
    for name, why in rejected.items():
        log(f"  rejected {name}: {why}")
    return shots, rejected


def propose(si: int, shot: Shot, cfg: Config) -> list[Cand]:
    img = shot.img
    W, H = img.size
    ar = cfg.out_w / cfg.out_h
    base_w = min(W, H * ar)
    base_h = base_w / ar

    g = gray_small(img, 320)
    e = edge_map(g)
    sy, sx = g.shape[0] / H, g.shape[1] / W
    ii = np.pad(e.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    gh, gw = g.shape

    def density(b):
        y0 = min(int(b[1] * sy), gh - 1)
        x0 = min(int(b[0] * sx), gw - 1)
        y1 = min(max(int(b[3] * sy), y0 + 1), gh)
        x1 = min(max(int(b[2] * sx), x0 + 1), gw)
        s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
        return s / ((y1 - y0) * (x1 - x0))

    out: list[Cand] = []
    for f in cfg.side_fracs:
        cw, ch = base_w * f, base_h * f
        if cw < cfg.min_crop_w and f < 1.0:
            continue
        xs = np.linspace(0, W - cw, 7) if W - cw > 1 else [max(0.0, (W - cw) / 2)]
        ys = np.linspace(0, H - ch, 7) if H - ch > 1 else [max(0.0, (H - ch) / 2)]
        boxes = [(x, y, x + cw, y + ch) for y in ys for x in xs]
        boxes.sort(key=density, reverse=True)

        kept = []
        for b in boxes:
            if len(kept) >= cfg.crops_per_scale:
                break
            if any(iou(b, k) > 0.5 for k in kept):
                continue
            b = tuple(int(round(v)) for v in b)
            # never show the title
            if any(inter_area(b, lb) > 0.3 * area(lb) for lb in shot.leak_boxes):
                continue
            # information floor, so hard levels are hard, not impossible
            ent, edges, _, std = stats(img.crop(b))
            if ent < cfg.min_entropy or edges < cfg.min_edges or std < 12:
                continue
            tc = min(1.0, sum(inter_area(b, tb) for tb in shot.text_boxes) / area(b))
            kept.append(b)
            out.append(Cand(si, b, f, text_cover=tc))
    return out


def pct(x: np.ndarray) -> np.ndarray:
    if len(x) <= 1:
        return np.zeros(len(x))
    r = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return r / (len(x) - 1)


def score(cands: list[Cand], shots: list[Shot], clip: ClipScorer | None, log) -> float:
    """Fill in cand.ease (0 = hardest, 1 = easiest). Returns the weight given to CLIP."""
    # Heuristic: wider crops and visible UI/text are easier.
    heur = np.array([c.side + 0.35 * min(1.0, c.text_cover * 8) for c in cands])
    for c, h in zip(cands, heur):
        c.heur = float(h)
    if clip is None:
        ease = pct(heur)
        w = 0.0
    else:
        crops = [shots[c.shot].img.crop(c.box) for c in cands]
        log(f"  CLIP scoring {len(crops)} crops against {len(clip.names)} titles...")
        p, rank = clip.score(crops)
        for c, pi, ri in zip(cands, p, rank):
            c.clip_p, c.clip_rank = float(pi), int(ri)
        full = [c for c in cands if c.side >= 0.999]
        top1 = np.mean([c.clip_rank == 1 for c in full]) if full else 0.0
        # How much to trust CLIP for this game: if it names the game from full
        # screenshots it knows it; if it never does, lean on the heuristic.
        w = float(0.2 + 0.7 * min(1.0, 2 * top1))
        logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        ease = pct(w * pct(logit) + (1 - w) * pct(heur))
        log(f"  CLIP named the game in {top1:.0%} of full screenshots -> CLIP weight {w:.2f}")
    for c, e in zip(cands, ease):
        c.ease = float(e)
    return w


def select(cands: list[Cand], cfg: Config, allow_reuse: bool):
    order = sorted(range(len(cands)), key=lambda i: cands[i].ease)
    beam = [(0.0, -1.0, frozenset(), ())]
    for t in cfg.targets:
        nxt = []
        for cost, last, used, picks in beam:
            for i in order:
                c = cands[i]
                if c.ease <= last + cfg.min_gap or abs(c.ease - t) > 0.4:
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
    cfg = Config()
    log = (lambda *a: None) if args.quiet else (lambda *a: print(*a, file=sys.stderr))

    game = load_game(args.igdb_id)
    if game is None:
        print(f"Game {args.igdb_id} not found in {DB_PATH}.", file=sys.stderr)
        return 2
    log(f"{game.title} ({game.igdb_id}): {len(game.alts)} alt names, "
        f"{len(game.similar)} similar games")

    game_dir = GAMES_DIR / str(game.igdb_id)
    folder = game_dir / "raw"
    outdir = game_dir / "processed"
    names = [game.title, *game.alts]
    clip_alts = [a for a in game.alts if is_latin(a)]

    ocr = None
    if not args.no_ocr:
        try:
            ocr = Ocr()
        except ImportError:
            log("  easyocr not installed: skipping OCR (title leaks will not be caught)")

    clip = None
    if not args.no_clip:
        distractors = build_distractors(game, cfg)
        if not game.similar:
            log("  no similar games in the DB: CLIP distractors are mostly generic")
        try:
            clip = ClipScorer(game.title, clip_alts, distractors, cfg.clip_model, cfg.clip_pretrained)
        except ImportError:
            log("  torch/open_clip not installed: heuristic scoring only")

    log(f"Loading screenshots from {folder}")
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

    cands = [c for si, s in enumerate(shots) for c in propose(si, s, cfg)]
    log(f"  {len(shots)} usable screenshots, {len(cands)} candidate crops")
    if len(cands) < 6:
        print("Not enough usable crops for 6 levels.", file=sys.stderr)
        return 2

    clip_w = score(cands, shots, clip, log)

    reuse = False
    picks = select(cands, cfg, allow_reuse=False)
    if picks is None:
        log("  could not find 6 distinct screenshots; allowing reuse")
        reuse = True
        picks = select(cands, cfg, allow_reuse=True)
    if picks is None:
        print("Selection failed.", file=sys.stderr)
        return 2

    outdir.mkdir(parents=True, exist_ok=True)
    levels = []
    for lvl, i in enumerate(picks, 1):
        c = cands[i]
        s = shots[c.shot]
        im = s.img.crop(c.box).resize((cfg.out_w, cfg.out_h), Image.LANCZOS)
        fn = f"screenshot_{lvl}.jpg"
        im.save(outdir / fn, quality=90)
        ox, oy = s.offset
        levels.append({
            "level": lvl,
            "file": fn,
            "source": s.path.name,
            "box_in_source": [c.box[0] + ox, c.box[1] + oy, c.box[2] + ox, c.box[3] + oy],
            "zoom": round(c.side, 2),
            "ease": round(c.ease, 3),
            "clip_p": None if c.clip_p is None else round(c.clip_p, 4),
            "clip_rank": c.clip_rank,
            "text_cover": round(c.text_cover, 3),
        })

    review = []
    if clip is None:
        review.append("scored without CLIP")
    elif clip_w < 0.4:
        review.append("CLIP barely recognises this game; order is mostly heuristic")
    if reuse:
        review.append("fewer than 6 usable screenshots; one was reused")
    if ocr is None:
        review.append("no OCR; check crops for the game's name")

    manifest = {
        "igdb_id": game.igdb_id,
        "title": game.title,
        "clip_weight": round(clip_w, 2),
        "usable_screenshots": len(shots),
        "rejected": rejected,
        "needs_review": bool(review),
        "review_reasons": review,
        "levels": levels,
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    log(f"Wrote 6 levels to {outdir}")
    for L in levels:
        log(f"  L{L['level']}: {L['source']:<20} zoom {L['zoom']:.2f}  ease {L['ease']:.2f}"
            + (f"  clip p={L['clip_p']:.3f} rank={L['clip_rank']}" if L["clip_p"] is not None else ""))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("igdb_id", type=int, help="IGDB game id (must exist in data/games.db)")
    ap.add_argument("--no-clip", action="store_true", help="heuristic scoring only")
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR")
    ap.add_argument("--quiet", action="store_true")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
