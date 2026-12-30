//! The level picker (pick_levels.v3): turns a game's raw screenshots into 6 progressively easier
//! "guess the game" images.
//!
//! ```text
//!   1. Load      raw screenshots; trim letterbox bars; drop dark/flat, near-duplicate,
//!                menu-like (lots of text) and title-showing screenshots.
//!   2. Measure   local entropy map per screenshot (detail per region, in bits), text
//!                mask (PP-OCR) and face mask (anime + real faces, small YOLO).
//!   3. Scenes    group screenshots of the same scene (ORB feature matching), so two
//!                levels never show the same place, even if framed differently.
//!   4. Rank      screenshots by how informative they are (mean entropy + text + faces;
//!                a big face = key art / portrait = easy). Pick 6 from 6 different scenes,
//!                spread across that ranking: least informative -> level 1. With fewer than
//!                6 usable screenshots, some are picked twice and get a different crop.
//!   5. Crop      area ramp (small -> full frame). Hard levels take a moderately detailed
//!                region with no text and no faces; easy levels take the most detailed one.
//!
//! Reads  <game>/raw/screenshot_<idx>.jpg              (idx 0-indexed)
//! Writes <game>/processed/screenshot_<order>.jpg      (order 1-indexed, 1 = hardest)
//!        <game>/processed/manifest.json
//! ```

mod faces;
mod image_ops;
mod scenes;
mod text;

use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::{self, FilterType};
use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use serde_json::json;

use crate::round::LEVELS;
use faces::FaceDetector;
use image_ops::{
    BICUBIC, Grid, dhash, entropy_map, luma, mean_std, py_round, quantile, resized, trim_bars,
};
use text::{TextDetector, is_leak, title_words};

/// x0, y0, x1, y1
pub type Rect = [f64; 4];

/// (file name, why it was rejected), in file order
type Rejected = Vec<(String, String)>;

// ---------------------------------------------------------------- tuning
const OUT_W: u32 = 1920;
const OUT_H: u32 = 1080;
const AREA_RAMP: [f64; LEVELS] = [0.06, 0.12, 0.22, 0.38, 0.62, 1.0]; // fraction of frame shown, level 1 -> 6
const TARGET_PCT: [f64; LEVELS] = [0.35, 0.45, 0.60, 0.80, 1.00, 1.00]; // which window to take, by entropy rank
const NO_TEXT_LEVELS: usize = 3; // levels 1..3 may not contain any text or face
const MIN_CROP_W: f64 = 360.0; // source pixels; limits upscaling blur
const MIN_WINDOW_FRAC: f64 = 0.5; // crop must have >= 50% of the screenshot's most detailed
// window's entropy (relative, so flat art styles still work)
const GRID_W: u32 = 320; // analysis resolution
const ENTROPY_RADIUS: usize = 7; // 15x15 window at analysis resolution
const LEVELS_Q: usize = 16; // gray levels for entropy (max 4 bits)
const MENU_TEXT_COVER: f64 = 0.12; // screenshot dropped if text covers more than this
const DUP_BITS: u32 = 6;
const FACE_WEIGHT: f64 = 0.6; // ranking bonus for faces; full at FACE_FULL_COVER
const FACE_FULL_COVER: f64 = 0.05; // faces covering 5% of the frame = clearly key art/portrait
const JPEG_QUALITY: u8 = 90;
const SHOT_PREFIX: &str = "screenshot_";

// models, downloaded from Hugging Face on first use
const OCR_REPO: &str = "SWHL/RapidOCR";
const OCR_DET: &str = "PP-OCRv4/ch_PP-OCRv4_det_infer.onnx";
const OCR_CLS: &str = "PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx";
const OCR_REC: &str = "PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx";
const FACE_REPO: &str = "deepghs/real_face_detection";
const FACE_MODEL: &str = "face_detect_v0_n_yv11/model.onnx"; // nano, ~2.6M params

fn log(msg: &str) {
    eprintln!("{msg}");
}

// ---------------------------------------------------------------- models
/// The text and face detectors; either can be missing, and the picker then does without it.
#[derive(Default)]
pub struct Detectors {
    text: Option<TextDetector>,
    faces: Option<FaceDetector>,
}

impl Detectors {
    /// Loads whichever detectors aren't loaded yet, downloading their models on first use.
    /// A failure is logged and that detector skipped, to be retried with the next game.
    pub async fn load_missing(detectors: &Arc<Mutex<Detectors>>) {
        let (need_text, need_faces) = {
            let d = detectors.lock().unwrap_or_else(|p| p.into_inner());
            (d.text.is_none(), d.faces.is_none())
        };
        if need_text {
            match load_text_detector().await {
                Ok(text) => detectors.lock().unwrap_or_else(|p| p.into_inner()).text = Some(text),
                Err(e) => log(&format!(
                    "  text model unavailable ({e:#}); no text detection"
                )),
            }
        }
        if need_faces {
            match load_face_detector().await {
                Ok(faces) => {
                    detectors.lock().unwrap_or_else(|p| p.into_inner()).faces = Some(faces)
                }
                Err(e) => log(&format!(
                    "  face model unavailable ({e:#}); no face detection"
                )),
            }
        }
    }
}

/// Downloads a file from a Hugging Face model repo (or finds it in the local cache).
async fn hf_file(repo: &str, file: &str) -> Result<PathBuf> {
    let path = hf_hub::api::tokio::Api::new()?
        .model(repo.to_owned())
        .get(file)
        .await?;
    Ok(path)
}

async fn load_text_detector() -> Result<TextDetector> {
    let (det, cls, rec) = futures::try_join!(
        hf_file(OCR_REPO, OCR_DET),
        hf_file(OCR_REPO, OCR_CLS),
        hf_file(OCR_REPO, OCR_REC)
    )?;
    tokio::task::spawn_blocking(move || TextDetector::load(&det, &cls, &rec)).await?
}

async fn load_face_detector() -> Result<FaceDetector> {
    let model = hf_file(FACE_REPO, FACE_MODEL).await?;
    tokio::task::spawn_blocking(move || FaceDetector::load(&model)).await?
}

// ---------------------------------------------------------------- pipeline
pub enum Picked {
    Written,
    /// Every screenshot was rejected; the reason is a summary for the DB.
    NoUsableScreenshots(String),
}

struct Shot {
    name: String,
    img: RgbImage,
    gray: GrayImage,
    offset: (u32, u32),
    ent: Grid,  // entropy map (grid)
    mask: Grid, // text + face mask (grid): regions hard levels avoid
    score: f64,
    text_cover: f64,
    face_cover: f64,
    scene: usize,
}

/// A screenshot decoded, trimmed and measured, before the order-dependent and model-based checks.
struct Prepared {
    img: RgbImage,
    gray: GrayImage,
    offset: (u32, u32),
    hash: u64,
    ent: Grid,
}

fn prepare(path: &Path) -> Result<Prepared, String> {
    let img = image::open(path)
        .map_err(|e| format!("unreadable: {e}"))?
        .to_rgb8();
    let gray = luma(&img);
    let (img, gray, offset) = trim_bars(img, gray, 20.0);
    let (mean, std) = mean_std(&resized(&gray, 64, Some(36), BICUBIC));
    if mean < 14.0 || std < 12.0 {
        return Err("dark or flat".into());
    }
    let hash = dhash(&gray);
    let ent = entropy_map(&gray, GRID_W, LEVELS_Q, ENTROPY_RADIUS);
    Ok(Prepared {
        img,
        gray,
        offset,
        hash,
        ent,
    })
}

/// Set boxes (image pixels) to 1 in a grid-resolution mask.
fn mark(mask: &mut Grid, img_w: u32, img_h: u32, boxes: &[Rect]) {
    let (sx, sy) = (mask.w as f64 / img_w as f64, mask.h as f64 / img_h as f64);
    // clamped at 0: boxes slightly outside the image (e.g. faces at the edge) still mark the edge
    let span = |lo: f64, hi: f64, s: f64, n: usize| {
        (
            (lo * s).max(0.0) as usize,
            ((hi * s).ceil().max(0.0) as usize + 1).min(n),
        )
    };
    for b in boxes {
        let ((x0, x1), (y0, y1)) = (span(b[0], b[2], sx, mask.w), span(b[1], b[3], sy, mask.h));
        for y in y0..y1 {
            mask.data[y * mask.w + x0.min(x1)..y * mask.w + x1].fill(1.0);
        }
    }
}

/// Fraction of the image covered by the boxes (overlaps counted twice, at most 1).
fn cover(boxes: &[Rect], img: &RgbImage) -> f64 {
    // fold from +0.0: an empty f64 sum() is -0.0
    let area = boxes
        .iter()
        .fold(0.0, |sum, b| sum + (b[2] - b[0]) * (b[3] - b[1]));
    (area / (img.width() as f64 * img.height() as f64)).min(1.0)
}

/// screenshot_2.jpg before screenshot_10.jpg
fn natural_key(name: &str) -> Vec<(u64, String)> {
    let mut parts = Vec::new();
    let mut rest = name;
    while !rest.is_empty() {
        let digits = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if digits > 0 {
            parts.push((rest[..digits].parse().unwrap_or(u64::MAX), String::new()));
            rest = &rest[digits..];
        } else {
            let text = rest
                .find(|c: char| c.is_ascii_digit())
                .unwrap_or(rest.len());
            parts.push((0, rest[..text].to_owned()));
            rest = &rest[text..];
        }
    }
    parts
}

fn load_shots(
    folder: &Path,
    detectors: &mut Detectors,
    leak_words: &[String],
) -> Result<(Vec<Shot>, Rejected)> {
    let mut paths: Vec<(String, PathBuf)> = std::fs::read_dir(folder)
        .with_context(|| format!("Screenshot folder not found: {}", folder.display()))?
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?.to_owned();
            name.starts_with(SHOT_PREFIX).then_some((name, path))
        })
        .collect();
    paths.sort_by_cached_key(|(name, _)| natural_key(name));

    // decode, trim and measure in parallel; the duplicate check depends on order and the models
    // need exclusive access, so those come after, in order
    let prepared: Vec<_> = paths
        .into_par_iter()
        .map(|(name, path)| (name, prepare(&path)))
        .collect();

    let (mut shots, mut hashes, mut rejected): (Vec<Shot>, Vec<u64>, Rejected) = Default::default();
    for (name, prepared) in prepared {
        let p = match prepared {
            Ok(p) => p,
            Err(why) => {
                rejected.push((name, why));
                continue;
            }
        };
        if let Some(dup) = shots
            .iter()
            .zip(&hashes)
            .find(|(_, h)| (*h ^ p.hash).count_ones() <= DUP_BITS)
        {
            rejected.push((name, format!("near-duplicate of {}", dup.0.name)));
            continue;
        }

        let mut mask = Grid::zeros(p.ent.w, p.ent.h);
        let mut text_cover = 0.0;
        if let Some(detector) = detectors.text.as_mut() {
            let boxes = detector.boxes(&p.img)?;
            let rects: Vec<Rect> = boxes.iter().map(|(rect, _)| *rect).collect();
            text_cover = cover(&rects, &p.img);
            if text_cover > MENU_TEXT_COVER {
                rejected.push((
                    name,
                    format!("text-heavy / menu ({:.0}% text)", text_cover * 100.0),
                ));
                continue;
            }
            if boxes.iter().any(|(_, text)| is_leak(text, leak_words)) {
                rejected.push((name, "shows the game's title".into()));
                continue;
            }
            mark(&mut mask, p.img.width(), p.img.height(), &rects);
        }
        let mut face_cover = 0.0;
        if let Some(detector) = detectors.faces.as_mut() {
            let boxes = detector.boxes(&p.img)?;
            face_cover = cover(&boxes, &p.img);
            mark(&mut mask, p.img.width(), p.img.height(), &boxes);
        }
        hashes.push(p.hash);
        shots.push(Shot {
            name,
            img: p.img,
            gray: p.gray,
            offset: p.offset,
            ent: p.ent,
            mask,
            score: 0.0,
            text_cover,
            face_cover,
            scene: 0,
        });
    }
    for (name, why) in &rejected {
        log(&format!("  rejected {name}: {why}"));
    }
    Ok((shots, rejected))
}

struct Window {
    rect: [u32; 4], // trimmed-image pixels
    entropy: f64,
    text: f64,
    relaxed: Option<&'static str>,
}

/// The crop box for one level.
fn pick_window(shot: &Shot, area: f64, target_pct: f64, no_text: bool) -> Window {
    let (w, h) = (shot.img.width() as f64, shot.img.height() as f64);
    let ar = OUT_W as f64 / OUT_H as f64;
    let base_w = w.min(h * ar);
    let cw = (base_w * area.sqrt()).max(MIN_CROP_W.min(base_w));
    let ch = cw / ar;

    let (gw, gh) = (shot.ent.w, shot.ent.h);
    let (sx, sy) = (gw as f64 / w, gh as f64 / h);
    let ww = (py_round(cw * sx) as usize).clamp(1, gw);
    let wh = (py_round(ch * sy) as usize).clamp(1, gh);

    let ent = shot.ent.window_means(ww, wh);
    let txt = shot.mask.window_means(ww, wh);
    let floor = MIN_WINDOW_FRAC * ent.max();
    let mut relaxed = None;
    let mut valid: Vec<bool> = ent
        .data
        .iter()
        .zip(&txt.data)
        .map(|(&e, &t)| e >= floor && (!no_text || t == 0.0))
        .collect();
    if !valid.contains(&true) {
        // drop the detail floor first
        valid = txt.data.iter().map(|&t| !no_text || t == 0.0).collect();
        relaxed = Some("detail floor");
    }
    if !valid.contains(&true) {
        // then the no-text rule
        valid = vec![true; ent.data.len()];
        relaxed = Some("no-text rule");
    }

    let candidates: Vec<f64> = ent
        .data
        .iter()
        .zip(&valid)
        .filter(|(_, v)| **v)
        .map(|(&e, _)| e)
        .collect();
    let target = quantile(candidates, target_pct);
    // first window (row-major) whose detail is closest to the target
    let best = (0..ent.data.len())
        .filter(|&i| valid[i])
        .min_by(|&a, &b| {
            (ent.data[a] - target)
                .abs()
                .total_cmp(&(ent.data[b] - target).abs())
                .then(a.cmp(&b))
        })
        .expect("at least one valid window");
    let (px, py) = (best % ent.w, best / ent.w);

    let x0 = (px as f64 / sx).max(0.0).min(w - cw);
    let y0 = (py as f64 / sy).max(0.0).min(h - ch);
    let r = |v: f64| py_round(v) as u32;
    Window {
        rect: [r(x0), r(y0), r(x0 + cw), r(y0 + ch)],
        entropy: ent.data[best],
        text: txt.data[best],
        relaxed,
    }
}

/// 6 picks spread across the ranking, one per scene (a scene twice only if there are fewer than 6,
/// and a screenshot twice only if there are fewer than 6 of them). Returns indices into `ranked`.
fn choose(ranked: &[Shot], n_scenes: usize) -> Vec<usize> {
    let n = ranked.len();
    let reuse = n < LEVELS;
    let (mut chosen, mut used) = (Vec::with_capacity(LEVELS), HashSet::new());
    for k in 0..LEVELS {
        let target = (n - 1) as f64 * k as f64 / (LEVELS - 1) as f64;
        let i = (0..n)
            .filter(|i| reuse || !chosen.contains(i))
            .filter(|&i| !used.contains(&ranked[i].scene) || n_scenes < LEVELS)
            .min_by(|&a, &b| {
                let key = |i: usize| (used.contains(&ranked[i].scene), (i as f64 - target).abs());
                let ((ua, da), (ub, db)) = (key(a), key(b));
                ua.cmp(&ub).then(da.total_cmp(&db)).then(a.cmp(&b))
            })
            .expect("a free screenshot");
        chosen.push(i);
        used.insert(ranked[i].scene);
    }
    chosen.sort_unstable();
    chosen
}

fn save_jpeg(img: &RgbImage, path: &Path) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY).encode_image(img)?;
    Ok(())
}

fn round_to(x: f64, digits: i32) -> f64 {
    let m = 10f64.powi(digits);
    (x * m).round() / m
}

/// Picks and writes the 6 levels for a game whose raw screenshots are in `game_dir/raw`.
/// Blocking and CPU heavy: run it off the UI thread.
pub fn pick_levels(
    detectors: &mut Detectors,
    igdb_id: u64,
    title: &str,
    alt_names: &[String],
    game_dir: &Path,
) -> Result<Picked> {
    let (folder, outdir) = (game_dir.join("raw"), game_dir.join("processed"));
    log(&format!("{title} ({igdb_id})"));

    let leak_words =
        title_words(std::iter::once(title).chain(alt_names.iter().map(String::as_str)));
    let (mut shots, rejected) = load_shots(&folder, detectors, &leak_words)?;
    if shots.is_empty() {
        return Ok(Picked::NoUsableScreenshots(format!(
            "none of {} screenshots usable",
            rejected.len()
        )));
    }

    let names: Vec<String> = shots.iter().map(|s| s.name.clone()).collect();
    let scene_ids = scenes::scene_groups(
        &shots.iter().map(|s| &s.gray).collect::<Vec<_>>(),
        &names,
        log,
    );
    for (shot, scene) in shots.iter_mut().zip(scene_ids) {
        shot.scene = scene;
    }
    let n_scenes = shots.iter().map(|s| s.scene).collect::<HashSet<_>>().len();

    // Rank: mean detail (0..1) + visible text + faces. Least informative -> hardest level.
    let max_bits = (LEVELS_Q as f64).log2();
    for s in &mut shots {
        s.score = s.ent.mean() / max_bits
            + 0.5 * (s.text_cover * 10.0).min(1.0)
            + FACE_WEIGHT * (s.face_cover / FACE_FULL_COVER).min(1.0);
    }
    shots.sort_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(Ordering::Equal)); // stable, like sorted()
    let ranked = shots;

    let picks = choose(&ranked, n_scenes);
    if ranked.len() < LEVELS {
        log(&format!(
            "  only {} usable screenshots: some levels reuse one with another crop",
            ranked.len()
        ));
    }
    if n_scenes < LEVELS {
        log(&format!(
            "  only {n_scenes} distinct scenes: some levels share a scene"
        ));
    }

    std::fs::create_dir_all(&outdir)?;
    // crop, resize and encode the 6 levels in parallel; log and describe them in order
    let windows: Vec<Window> = picks
        .par_iter()
        .enumerate()
        .map(|(i, &pick)| -> Result<Window> {
            let (lvl, shot) = (i + 1, &ranked[pick]);
            let window = pick_window(shot, AREA_RAMP[i], TARGET_PCT[i], lvl <= NO_TEXT_LEVELS);
            let [x0, y0, x1, y1] = window.rect;
            let crop = imageops::crop_imm(&shot.img, x0, y0, x1 - x0, y1 - y0).to_image();
            let out = imageops::resize(&crop, OUT_W, OUT_H, FilterType::Lanczos3);
            save_jpeg(&out, &outdir.join(format!("screenshot_{lvl}.jpg")))?;
            Ok(window)
        })
        .collect::<Result<_>>()?;

    let mut levels = Vec::with_capacity(LEVELS);
    for (i, (&pick, window)) in picks.iter().zip(&windows).enumerate() {
        let (lvl, shot, area) = (i + 1, &ranked[pick], AREA_RAMP[i]);
        let [x0, y0, x1, y1] = window.rect;
        let (ox, oy) = shot.offset;
        levels.push(json!({
            "level": lvl, "file": format!("screenshot_{lvl}.jpg"), "source": shot.name,
            "box_in_source": [x0 + ox, y0 + oy, x1 + ox, y1 + oy],
            "area": area, "screenshot_score": round_to(shot.score, 3),
            "face_cover": round_to(shot.face_cover, 4), "scene": shot.scene,
            "crop_entropy_bits": round_to(window.entropy, 2), "crop_text": round_to(window.text, 3),
            "rules_relaxed": window.relaxed,
        }));
        log(&format!(
            "  L{lvl}: {:<18} area {area:.2}  score {:.2}  faces {:.3}  entropy {:.2}  text {:.2}{}",
            shot.name,
            shot.score,
            shot.face_cover,
            window.entropy,
            window.text,
            window
                .relaxed
                .map(|r| format!("  (relaxed: {r})"))
                .unwrap_or_default()
        ));
    }

    let rejected: serde_json::Map<String, serde_json::Value> = rejected
        .into_iter()
        .map(|(name, why)| (name, why.into()))
        .collect();
    let manifest = json!({
        "igdb_id": igdb_id, "title": title, "usable_screenshots": ranked.len(),
        "rejected": rejected, "text_detection": detectors.text.is_some(),
        "face_detection": detectors.faces.is_some(), "distinct_scenes": n_scenes, "levels": levels,
    });
    std::fs::write(
        outdir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)?,
    )?;
    log(&format!("Wrote {LEVELS} levels to {}", outdir.display()));
    Ok(Picked::Written)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shot(scene: usize) -> Shot {
        Shot {
            name: String::new(),
            img: RgbImage::new(1, 1),
            gray: GrayImage::new(1, 1),
            offset: (0, 0),
            ent: Grid::zeros(1, 1),
            mask: Grid::zeros(1, 1),
            score: 0.0,
            text_cover: 0.0,
            face_cover: 0.0,
            scene,
        }
    }

    #[test]
    fn choose_spreads_and_reuses() {
        // 10 shots, 10 scenes: spread across the ranking
        let ranked: Vec<Shot> = (0..10).map(shot).collect();
        assert_eq!(choose(&ranked, 10), [0, 2, 4, 5, 7, 9]);
        // 8 shots but 2 of them share a scene: still 6 scenes, the shared one used once
        let ranked: Vec<Shot> = [0, 1, 2, 3, 3, 5, 6, 7].into_iter().map(shot).collect();
        let picks = choose(&ranked, 7);
        assert_eq!(
            picks
                .iter()
                .map(|&i| ranked[i].scene)
                .collect::<HashSet<_>>()
                .len(),
            6
        );
        // 3 shots: each used once first (unused scenes come first), then repeats by closest rank
        let ranked: Vec<Shot> = (0..3).map(shot).collect();
        assert_eq!(choose(&ranked, 3), [0, 1, 1, 2, 2, 2]);
        // 1 shot: used for every level
        assert_eq!(choose(&[shot(0)], 1), [0; 6]);
    }

    #[test]
    fn natural_order() {
        let mut names = vec!["screenshot_10.jpg", "screenshot_2.jpg", "screenshot_1.jpg"];
        names.sort_by_cached_key(|n| natural_key(n));
        assert_eq!(
            names,
            ["screenshot_1.jpg", "screenshot_2.jpg", "screenshot_10.jpg"]
        );
    }

    #[test]
    fn crop_window_fits() {
        let mut s = shot(0);
        s.img = RgbImage::new(1920, 1080);
        s.ent = Grid {
            w: 320,
            h: 180,
            data: (0..320 * 180).map(|i| (i % 320) as f64 / 80.0).collect(),
        };
        s.mask = Grid::zeros(320, 180);
        for (area, pct) in AREA_RAMP.iter().zip(TARGET_PCT) {
            let w = pick_window(&s, *area, pct, true);
            let [x0, y0, x1, y1] = w.rect;
            assert!(x1 <= 1920 && y1 <= 1080 && x0 < x1 && y0 < y1);
            assert!(((x1 - x0) as f64 / (y1 - y0) as f64 - 16.0 / 9.0).abs() < 0.01);
        }
    }
}
