//! Text: OCR (RapidOCR's PP-OCRv4 models through paddle-ocr-rs) and spotting the game's title in it.

use std::collections::HashSet;
use std::path::Path;

use anyhow::Result;
use image::RgbImage;
use paddle_ocr_rs::ocr_lite::OcrLite;

use super::Rect;

const TITLE_MATCH: f64 = 0.85;
const MIN_TEXT_SCORE: f32 = 0.5; // RapidOCR's text_score; the Python's own 0.3 cut never comes into play

const STOPWORDS: &[&str] = &[
    "the",
    "of",
    "and",
    "a",
    "an",
    "to",
    "in",
    "on",
    "for",
    "edition",
    "game",
    "remastered",
    "remake",
    "hd",
    "definitive",
    "complete",
    "deluxe",
    "ii",
    "iii",
    "iv",
    "vi",
    "vii",
    "viii",
];

fn norm_tokens(s: &str) -> Vec<String> {
    s.chars()
        .flat_map(char::to_lowercase)
        .map(|c| {
            if c.is_ascii_lowercase() || c.is_ascii_digit() {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_owned)
        .collect()
}

/// Words that would give the game away if they showed up on screen: the long, distinctive
/// words of every name, or the whole name if it has none.
pub fn title_words<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut words = HashSet::new();
    for name in names {
        let toks = norm_tokens(name);
        let long: Vec<_> = toks
            .iter()
            .filter(|t| t.len() >= 4 && !STOPWORDS.contains(&t.as_str()))
            .cloned()
            .collect();
        if long.is_empty() {
            words.insert(toks.join(" "));
        } else {
            words.extend(long);
        }
    }
    words.into_iter().filter(|w| !w.is_empty()).collect()
}

/// Does `text` fuzzily contain any of the title words?
pub fn is_leak(text: &str, words: &[String]) -> bool {
    let t = norm_tokens(text).join(" ");
    words.iter().any(|w| {
        if t.is_empty() || (t.len() as f64) < w.len() as f64 * 0.7 {
            return false;
        }
        // both are ASCII after norm_tokens, so byte windows are fine
        let (short, long) = if w.len() <= t.len() {
            (w.as_bytes(), t.as_bytes())
        } else {
            (t.as_bytes(), w.as_bytes())
        };
        long.windows(short.len())
            .any(|window| ratio(short, window) >= TITLE_MATCH)
    })
}

/// difflib.SequenceMatcher(None, a, b).ratio(): 2 * matches / total length, where matches are
/// found by recursively taking the longest common block (no junk; strings are far too short for autojunk).
fn ratio(a: &[u8], b: &[u8]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let mut b2j: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
    for (j, &c) in b.iter().enumerate() {
        b2j[c as usize].push(j);
    }

    let mut matches = 0;
    let mut queue = vec![(0, a.len(), 0, b.len())];
    // j2len[j + 1] = length of the match ending at a[i - 1], b[j]
    let (mut j2len, mut new_j2len) = (vec![0usize; b.len() + 1], vec![0usize; b.len() + 1]);
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0);
        j2len.fill(0);
        for i in alo..ahi {
            new_j2len.fill(0);
            for &j in &b2j[a[i] as usize] {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = j2len[j] + 1;
                new_j2len[j + 1] = k;
                if k > bestsize {
                    (besti, bestj, bestsize) = (i + 1 - k, j + 1 - k, k);
                }
            }
            std::mem::swap(&mut j2len, &mut new_j2len);
        }
        if bestsize > 0 {
            matches += bestsize;
            if alo < besti && blo < bestj {
                queue.push((alo, besti, blo, bestj));
            }
            if besti + bestsize < ahi && bestj + bestsize < bhi {
                queue.push((besti + bestsize, ahi, bestj + bestsize, bhi));
            }
        }
    }
    2.0 * matches as f64 / (a.len() + b.len()) as f64
}

pub struct TextDetector(OcrLite);

impl TextDetector {
    pub fn load(det: &Path, cls: &Path, rec: &Path) -> Result<Self> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let mut ocr = OcrLite::new();
        let path = |p: &Path| p.to_string_lossy().into_owned();
        ocr.init_models(&path(det), &path(cls), &path(rec), threads)?;
        Ok(Self(ocr))
    }

    /// Text lines found in the image, as (bounding box in image pixels, text).
    pub fn boxes(&mut self, img: &RgbImage) -> Result<Vec<(Rect, String)>> {
        // RapidOCR's defaults: no padding, max side 2000, box score 0.5, binarization 0.3,
        // unclip 1.6, angle classifier on
        let result = self.0.detect(img, 0, 2000, 0.5, 0.3, 1.6, true, false)?;
        Ok(result
            .text_blocks
            .into_iter()
            .filter(|block| block.text_score >= MIN_TEXT_SCORE && !block.box_points.is_empty())
            .map(|block| {
                let xs = block.box_points.iter().map(|p| p.x as f64);
                let ys = block.box_points.iter().map(|p| p.y as f64);
                let rect = [
                    xs.clone().fold(f64::INFINITY, f64::min),
                    ys.clone().fold(f64::INFINITY, f64::min),
                    xs.fold(f64::NEG_INFINITY, f64::max),
                    ys.fold(f64::NEG_INFINITY, f64::max),
                ];
                (rect, block.text)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_matches_difflib() {
        // values from Python's difflib.SequenceMatcher(None, a, b).ratio()
        assert_eq!(ratio(b"abcd", b"bcde"), 0.75);
        assert_eq!(ratio(b"zelda", b"zelda"), 1.0);
        assert!((ratio(b"celeste", b"celeste!") - 0.9333333333333333).abs() < 1e-12);
        assert!((ratio(b"witcher", b"wltcher") - 0.8571428571428571).abs() < 1e-12);
        assert_eq!(ratio(b"abc", b"xyz"), 0.0);
    }

    #[test]
    fn title_words_and_leaks() {
        let mut words = title_words(["The Legend of Zelda: Ocarina of Time", "OoT", "Zelda 64"]);
        words.sort();
        assert_eq!(words, ["legend", "ocarina", "oot", "time", "zelda"]);
        assert!(is_leak("THE LEGEND OF ZELDA", &words));
        assert!(is_leak("0carina", &words)); // OCR misread, still close enough
        assert!(!is_leak("Press Start", &words));
        assert!(!is_leak("", &words));
    }
}
