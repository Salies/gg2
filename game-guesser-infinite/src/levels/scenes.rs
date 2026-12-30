//! Scenes: shots whose ORB features align under a similarity transform (shift/scale/rotation)
//! are the same scene. A pure Rust take on OpenCV's ORB_create(1500) + BFMatcher knnMatch +
//! estimateAffinePartial2D(RANSAC); close to it, but not bit for bit.

use std::f64::consts::TAU;
use std::sync::LazyLock;

use image::GrayImage;
use image::imageops;
use imageproc::corners::corners_fast9;
use imageproc::filter::gaussian_blur_f32;
use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use super::image_ops::{BICUBIC, BILINEAR, py_round, resized};

const SCENE_INLIERS: usize = 40; // ORB matches surviving RANSAC to call two shots one scene
const MATCH_WIDTH: u32 = 640;

// ORB, with OpenCV's defaults
const N_FEATURES: usize = 1500;
const SCALE_FACTOR: f64 = 1.2;
const N_LEVELS: i32 = 8;
const EDGE: u32 = 31;
const FAST_THRESHOLD: u8 = 20;
const HALF_PATCH: i32 = 15;
const HARRIS_K: f32 = 0.04;

// matching
const RATIO: f32 = 0.75;
const RANSAC_THRESHOLD: f64 = 4.0;
const RANSAC_MAX_ITERS: usize = 2000;
const RANSAC_CONFIDENCE: f64 = 0.99;

type Descriptor = [u64; 4];

struct Features {
    points: Vec<[f64; 2]>,
    descriptors: Vec<Descriptor>,
}

/// Scene id per shot (the index of one shot of that scene).
pub fn scene_groups(grays: &[&GrayImage], names: &[String], log: impl Fn(&str)) -> Vec<usize> {
    let feats: Vec<Features> = grays
        .par_iter()
        .map(|g| orb(&resized(g, MATCH_WIDTH, None, BICUBIC)))
        .collect();

    let pairs: Vec<(usize, usize)> = (0..grays.len())
        .flat_map(|a| (a + 1..grays.len()).map(move |b| (a, b)))
        .collect();
    let inliers: Vec<usize> = pairs
        .par_iter()
        .map(|&(a, b)| same_scene_inliers(&feats[a], &feats[b]))
        .collect();

    let mut parent: Vec<usize> = (0..grays.len()).collect();
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for (&(a, b), &n) in pairs.iter().zip(&inliers) {
        if n >= SCENE_INLIERS {
            log(&format!(
                "  same scene: {} ~ {} ({n} matches)",
                names[a], names[b]
            ));
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            parent[ra] = rb;
        }
    }
    (0..grays.len()).map(|i| find(&mut parent, i)).collect()
}

/// RANSAC inliers of the ratio-test matches between two shots (0 if there are too few matches).
fn same_scene_inliers(a: &Features, b: &Features) -> usize {
    if a.descriptors.len() < 2 || b.descriptors.len() < 2 {
        return 0;
    }
    let good = ratio_matches(&a.descriptors, &b.descriptors);
    if good.len() < SCENE_INLIERS {
        return 0;
    }
    let src: Vec<[f64; 2]> = good.iter().map(|&(i, _)| a.points[i]).collect();
    let dst: Vec<[f64; 2]> = good.iter().map(|&(_, j)| b.points[j]).collect();
    ransac_similarity_inliers(&src, &dst)
}

/// knnMatch(k=2) with Hamming distance, keeping matches clearly better than the runner-up.
fn ratio_matches(a: &[Descriptor], b: &[Descriptor]) -> Vec<(usize, usize)> {
    let distance = |x: &Descriptor, y: &Descriptor| -> u32 {
        x.iter().zip(y).map(|(p, q)| (p ^ q).count_ones()).sum()
    };
    a.iter()
        .enumerate()
        .filter_map(|(i, da)| {
            let (mut best, mut second, mut best_j) = (u32::MAX, u32::MAX, 0);
            for (j, db) in b.iter().enumerate() {
                let d = distance(da, db);
                if d < best {
                    (second, best, best_j) = (best, d, j);
                } else if d < second {
                    second = d;
                }
            }
            ((best as f32) < RATIO * second as f32).then_some((i, best_j))
        })
        .collect()
}

/// Inlier count of the best similarity transform (rotation + uniform scale + shift) found by RANSAC.
fn ransac_similarity_inliers(src: &[[f64; 2]], dst: &[[f64; 2]]) -> usize {
    let n = src.len();
    let mut rng = SmallRng::seed_from_u64(0xFFFF_FFFF); // fixed, so results are repeatable
    let (mut best, mut iters, mut k) = (0, RANSAC_MAX_ITERS, 0);
    while k < iters {
        k += 1;
        let i = rng.random_range(0..n);
        let j = rng.random_range(0..n - 1);
        let j = if j >= i { j + 1 } else { j };

        // [a -b; b a] p + t maps src[i] -> dst[i] and src[j] -> dst[j]
        let (dp, dq) = (
            [src[j][0] - src[i][0], src[j][1] - src[i][1]],
            [dst[j][0] - dst[i][0], dst[j][1] - dst[i][1]],
        );
        let len2 = dp[0] * dp[0] + dp[1] * dp[1];
        if len2 < 1e-9 {
            continue;
        }
        let a = (dp[0] * dq[0] + dp[1] * dq[1]) / len2;
        let b = (dp[0] * dq[1] - dp[1] * dq[0]) / len2;
        let tx = dst[i][0] - (a * src[i][0] - b * src[i][1]);
        let ty = dst[i][1] - (b * src[i][0] + a * src[i][1]);

        let count = src
            .iter()
            .zip(dst)
            .filter(|(p, q)| {
                let ex = a * p[0] - b * p[1] + tx - q[0];
                let ey = b * p[0] + a * p[1] + ty - q[1];
                ex * ex + ey * ey <= RANSAC_THRESHOLD * RANSAC_THRESHOLD
            })
            .count();
        if count > best {
            best = count;
            // fewer iterations are needed the more inliers the best model has
            let inlier_ratio = count as f64 / n as f64;
            let fail = 1.0 - inlier_ratio * inlier_ratio;
            if fail <= f64::EPSILON {
                break;
            }
            let needed = ((1.0 - RANSAC_CONFIDENCE).ln() / fail.ln()).ceil();
            iters = iters.min(needed.max(1.0) as usize);
        }
    }
    best
}

/// rBRIEF sampling pattern: 256 point pairs inside the patch (Gaussian, like BRIEF's G II, seeded).
static PATTERN: LazyLock<Vec<[(f64, f64); 2]>> = LazyLock::new(|| {
    let mut rng = SmallRng::seed_from_u64(0x02B);
    let mut gaussian = move || -> f64 {
        // Box-Muller, sigma = patch size / 5, clipped to the patch
        let (u, v): (f64, f64) = (rng.random_range(f64::EPSILON..1.0), rng.random());
        ((-2.0 * u.ln()).sqrt() * (TAU * v).cos() * 31.0 / 5.0).clamp(-13.0, 13.0)
    };
    (0..256)
        .map(|_| [(gaussian(), gaussian()), (gaussian(), gaussian())])
        .collect()
});

/// ORB: FAST corners on an image pyramid, best ones by Harris score, intensity-centroid
/// orientation and steered BRIEF descriptors. Points are in `gray`'s pixels.
fn orb(gray: &GrayImage) -> Features {
    let factor = 1.0 / SCALE_FACTOR;
    let per_level0 = N_FEATURES as f64 * (1.0 - factor) / (1.0 - factor.powi(N_LEVELS));
    let mut budget = N_FEATURES;

    let mut features = Features {
        points: Vec::new(),
        descriptors: Vec::new(),
    };
    for level in 0..N_LEVELS {
        let wanted = if level == N_LEVELS - 1 {
            budget
        } else {
            (py_round(per_level0 * factor.powi(level)) as usize).min(budget)
        };
        budget -= wanted;
        let scale = SCALE_FACTOR.powi(level);
        let (w, h) = (
            py_round(gray.width() as f64 / scale) as u32,
            py_round(gray.height() as f64 / scale) as u32,
        );
        if wanted == 0 || w <= 2 * EDGE || h <= 2 * EDGE {
            continue;
        }
        let img = if level == 0 {
            gray.clone()
        } else {
            imageops::resize(gray, w, h, BILINEAR)
        };
        let keypoints = best_keypoints(&img, wanted);
        let blurred = gaussian_blur_f32(&img, 2.0);
        for (x, y) in keypoints {
            features.points.push([x as f64 * scale, y as f64 * scale]);
            features.descriptors.push(describe(&img, &blurred, x, y));
        }
    }
    features
}

/// FAST-9 corners away from the border, locally maximal, top 2n by FAST score then top n by Harris.
fn best_keypoints(img: &GrayImage, n: usize) -> Vec<(u32, u32)> {
    let (w, h) = img.dimensions();
    let mut score = vec![0f32; (w * h) as usize];
    let corners = corners_fast9(img, FAST_THRESHOLD);
    for c in &corners {
        score[(c.y * w + c.x) as usize] = c.score;
    }
    let mut kept: Vec<(u32, u32, f32)> = corners
        .iter()
        .filter(|c| c.x >= EDGE && c.y >= EDGE && c.x < w - EDGE && c.y < h - EDGE)
        .filter(|c| {
            // non-maximum suppression over the 3x3 neighbourhood
            (-1i32..=1).all(|dy| {
                (-1i32..=1).all(|dx| {
                    (dx, dy) == (0, 0)
                        || score[((c.y as i32 + dy) as u32 * w + (c.x as i32 + dx) as u32) as usize]
                            <= c.score
                })
            })
        })
        .map(|c| (c.x, c.y, c.score))
        .collect();
    kept.sort_by(|a, b| b.2.total_cmp(&a.2));
    kept.truncate(2 * n);
    let mut kept: Vec<(u32, u32, f32)> = kept
        .into_iter()
        .map(|(x, y, _)| (x, y, harris(img, x, y)))
        .collect();
    kept.sort_by(|a, b| b.2.total_cmp(&a.2));
    kept.truncate(n);
    kept.into_iter().map(|(x, y, _)| (x, y)).collect()
}

/// Harris corner response over a 7x7 block, from Sobel gradients.
fn harris(img: &GrayImage, x: u32, y: u32) -> f32 {
    let p = |dx: i32, dy: i32| {
        img.get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32)
            .0[0] as f32
    };
    let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
    for dy in -3..=3 {
        for dx in -3..=3 {
            let ix = (p(dx + 1, dy) - p(dx - 1, dy)) * 2.0
                + (p(dx + 1, dy - 1) - p(dx - 1, dy - 1))
                + (p(dx + 1, dy + 1) - p(dx - 1, dy + 1));
            let iy = (p(dx, dy + 1) - p(dx, dy - 1)) * 2.0
                + (p(dx - 1, dy + 1) - p(dx - 1, dy - 1))
                + (p(dx + 1, dy + 1) - p(dx + 1, dy - 1));
            a += ix * ix;
            b += iy * iy;
            c += ix * iy;
        }
    }
    a * b - c * c - HARRIS_K * (a + b) * (a + b)
}

/// Orientation by intensity centroid, then 256 brightness comparisons rotated to match it.
fn describe(img: &GrayImage, blurred: &GrayImage, x: u32, y: u32) -> Descriptor {
    let (mut m01, mut m10) = (0.0f64, 0.0f64);
    for dy in -HALF_PATCH..=HALF_PATCH {
        for dx in -HALF_PATCH..=HALF_PATCH {
            if dx * dx + dy * dy <= HALF_PATCH * HALF_PATCH {
                let v = img
                    .get_pixel((x as i32 + dx) as u32, (y as i32 + dy) as u32)
                    .0[0] as f64;
                m10 += dx as f64 * v;
                m01 += dy as f64 * v;
            }
        }
    }
    let (sin, cos) = m01.atan2(m10).sin_cos();
    let at = |(px, py): (f64, f64)| {
        let rx = (px * cos - py * sin).round() as i32;
        let ry = (px * sin + py * cos).round() as i32;
        blurred
            .get_pixel((x as i32 + rx) as u32, (y as i32 + ry) as u32)
            .0[0]
    };
    let mut descriptor = [0u64; 4];
    for (bit, &[p, q]) in PATTERN.iter().enumerate() {
        if at(p) < at(q) {
            descriptor[bit / 64] |= 1 << (bit % 64);
        }
    }
    descriptor
}

#[cfg(test)]
mod tests {
    use super::*;

    fn textured(w: u32, h: u32, seed: u64) -> GrayImage {
        // blocky noise, so FAST finds plenty of corners
        let mut rng = SmallRng::seed_from_u64(seed);
        let cells: Vec<u8> = (0..(w / 8 + 1) * (h / 8 + 1))
            .map(|_| rng.random::<u8>())
            .collect();
        GrayImage::from_fn(w, h, |x, y| {
            image::Luma([cells[((y / 8) * (w / 8 + 1) + x / 8) as usize]])
        })
    }

    #[test]
    fn shifted_crops_are_one_scene() {
        let big = textured(900, 500, 1);
        let a = imageops::crop_imm(&big, 0, 0, 800, 450).to_image();
        let b = imageops::crop_imm(&big, 60, 30, 800, 450).to_image();
        let other = textured(800, 450, 2);
        let names = ["a".to_string(), "b".to_string(), "c".to_string()];
        let groups = scene_groups(&[&a, &b, &other], &names, |_| {});
        assert_eq!(groups[0], groups[1]);
        assert_ne!(groups[0], groups[2]);
    }

    #[test]
    fn ransac_finds_similarity() {
        // rotate by 30 degrees, scale 1.5, shift; plus 30% outliers
        let (s, c) = (
            30f64.to_radians().sin() * 1.5,
            30f64.to_radians().cos() * 1.5,
        );
        let src: Vec<[f64; 2]> = (0..100)
            .map(|i| [(i * 7 % 101) as f64, (i * 13 % 97) as f64])
            .collect();
        let dst: Vec<[f64; 2]> = src
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i % 10 < 3 {
                    [500.0 + i as f64 * 3.0, 9.0]
                } else {
                    [c * p[0] - s * p[1] + 5.0, s * p[0] + c * p[1] - 2.0]
                }
            })
            .collect();
        assert_eq!(ransac_similarity_inliers(&src, &dst), 70);
    }
}
