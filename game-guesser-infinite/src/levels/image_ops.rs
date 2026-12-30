//! Image helpers for the level picker, matching what the Python did with PIL and numpy.

use image::imageops::{self, FilterType};
use image::{GrayImage, RgbImage};

/// PIL's BILINEAR (antialiased when shrinking)
pub const BILINEAR: FilterType = FilterType::Triangle;
/// PIL's default resize filter (BICUBIC)
pub const BICUBIC: FilterType = FilterType::CatmullRom;

/// Python's round(): halves go to the even neighbour.
pub fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Grayscale like PIL's convert("L"): ITU-R 601-2 luma, in PIL's fixed point.
pub fn luma(img: &RgbImage) -> GrayImage {
    let data = img
        .as_raw()
        .chunks_exact(3)
        .map(|p| {
            ((p[0] as u32 * 19595 + p[1] as u32 * 38470 + p[2] as u32 * 7471 + 0x8000) >> 16) as u8
        })
        .collect();
    GrayImage::from_raw(img.width(), img.height(), data).expect("same dimensions")
}

/// Grayscale image resized to `w` x `h` (or wide by `w`, keeping the aspect ratio, if `h` is None).
pub fn resized(gray: &GrayImage, w: u32, h: Option<u32>, filter: FilterType) -> GrayImage {
    let h = h.unwrap_or_else(|| {
        py_round(gray.height() as f64 * w as f64 / gray.width() as f64).max(1) as u32
    });
    imageops::resize(gray, w, h, filter)
}

/// numpy's percentile (linear interpolation) of byte values, from their histogram.
fn percentile(hist: &[u32; 256], n: usize, q: f64) -> f64 {
    let rank = q * (n - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    let value_at = |k: usize| {
        let mut seen = 0;
        hist.iter().position(|&c| {
            seen += c as usize;
            seen > k
        })
    };
    let (vlo, vhi) = (
        value_at(lo).unwrap_or(0) as f64,
        value_at(hi).unwrap_or(0) as f64,
    );
    vlo + (rank - lo as f64) * (vhi - vlo)
}

/// Crops letterbox bars: rows/columns whose 95th percentile brightness is at most `thresh`.
/// Returns the trimmed image, its grayscale and where it sits in the original.
pub fn trim_bars(img: RgbImage, gray: GrayImage, thresh: f64) -> (RgbImage, GrayImage, (u32, u32)) {
    let (w, h) = gray.dimensions();
    let (mut row_hist, mut col_hist) =
        (vec![[0u32; 256]; h as usize], vec![[0u32; 256]; w as usize]);
    for (x, y, p) in gray.enumerate_pixels() {
        row_hist[y as usize][p.0[0] as usize] += 1;
        col_hist[x as usize][p.0[0] as usize] += 1;
    }
    let bright = |hists: &[[u32; 256]], n: usize| -> Vec<usize> {
        hists
            .iter()
            .enumerate()
            .filter(|(_, hist)| percentile(hist, n, 0.95) > thresh)
            .map(|(i, _)| i)
            .collect()
    };
    let (rows, cols) = (bright(&row_hist, w as usize), bright(&col_hist, h as usize));
    let (Some(&y0), Some(&y1), Some(&x0), Some(&x1)) =
        (rows.first(), rows.last(), cols.first(), cols.last())
    else {
        return (img, gray, (0, 0));
    };
    let (x0, y0, cw, ch) = (
        x0 as u32,
        y0 as u32,
        (x1 + 1 - x0) as u32,
        (y1 + 1 - y0) as u32,
    );
    if (cw as f64) < w as f64 * 0.5 || (ch as f64) < h as f64 * 0.5 {
        return (img, gray, (0, 0));
    }
    if (cw, ch) == (w, h) {
        return (img, gray, (0, 0));
    }
    (
        imageops::crop_imm(&img, x0, y0, cw, ch).to_image(),
        imageops::crop_imm(&gray, x0, y0, cw, ch).to_image(),
        (x0, y0),
    )
}

/// 64-bit difference hash: is each pixel brighter than its left neighbour, on a 9x8 thumbnail.
pub fn dhash(gray: &GrayImage) -> u64 {
    let g = resized(gray, 9, Some(8), BILINEAR);
    let mut hash = 0u64;
    for y in 0..8 {
        for x in 0..8 {
            hash = hash << 1 | u64::from(g.get_pixel(x + 1, y).0[0] > g.get_pixel(x, y).0[0]);
        }
    }
    hash
}

/// Mean and (population) standard deviation of a grayscale image.
pub fn mean_std(gray: &GrayImage) -> (f64, f64) {
    let n = gray.as_raw().len() as f64;
    let mean = gray.as_raw().iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = gray
        .as_raw()
        .iter()
        .map(|&v| (v as f64 - mean).powi(2))
        .sum::<f64>()
        / n;
    (mean, var.sqrt())
}

/// A 2D array of f64, row-major.
#[derive(Debug, Clone)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub data: Vec<f64>,
}

impl Grid {
    pub fn zeros(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            data: vec![0.0; w * h],
        }
    }

    pub fn at(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.w + x]
    }

    pub fn mean(&self) -> f64 {
        self.data.iter().sum::<f64>() / self.data.len() as f64
    }

    pub fn max(&self) -> f64 {
        self.data.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Summed-area table, (w + 1) x (h + 1) with a zero first row and column.
    pub fn integral(&self) -> Grid {
        let (w, h) = (self.w + 1, self.h + 1);
        let mut ii = Grid::zeros(w, h);
        for y in 1..h {
            let mut row = 0.0;
            for x in 1..w {
                row += self.data[(y - 1) * self.w + x - 1];
                ii.data[y * w + x] = ii.data[(y - 1) * w + x] + row;
            }
        }
        ii
    }

    /// Mean of every `ww` x `wh` window, indexed by its top-left corner.
    pub fn window_means(&self, ww: usize, wh: usize) -> Grid {
        let ii = self.integral();
        let (w, h) = (self.w - ww + 1, self.h - wh + 1);
        let area = (ww * wh) as f64;
        let mut out = Grid::zeros(w, h);
        for y in 0..h {
            for x in 0..w {
                let s = ii.at(x + ww, y + wh) - ii.at(x + ww, y) - ii.at(x, y + wh) + ii.at(x, y);
                out.data[y * w + x] = s / area;
            }
        }
        out
    }
}

/// numpy's quantile (linear interpolation).
pub fn quantile(mut values: Vec<f64>, q: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let rank = q * (values.len() - 1) as f64;
    let (lo, hi) = (rank.floor() as usize, rank.ceil() as usize);
    values[lo] + (rank - lo as f64) * (values[hi] - values[lo])
}

/// Local Shannon entropy in bits (0..log2(levels)) at `grid_w` resolution, over a
/// (2r+1)^2 window around every pixel, clipped at the borders.
pub fn entropy_map(gray: &GrayImage, grid_w: u32, levels: usize, radius: usize) -> Grid {
    let g = resized(gray, grid_w, None, BILINEAR);
    let (w, h) = (g.width() as usize, g.height() as usize);
    let shift = 8 - levels.trailing_zeros(); // v * levels // 256, for a power-of-two `levels`

    // one summed-area table of counts per gray level, interleaved: ii[(y * (w+1) + x) * levels + level]
    let stride = w + 1;
    let mut ii = vec![0u32; stride * (h + 1) * levels];
    let mut row = vec![0u32; levels];
    for y in 0..h {
        row.fill(0);
        for x in 0..w {
            row[(g.as_raw()[y * w + x] >> shift) as usize] += 1;
            let (above, here) = (
                ((y * stride) + x + 1) * levels,
                (((y + 1) * stride) + x + 1) * levels,
            );
            for level in 0..levels {
                ii[here + level] = ii[above + level] + row[level];
            }
        }
    }

    let mut ent = Grid::zeros(w, h);
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(radius), (y + radius + 1).min(h));
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(radius), (x + radius + 1).min(w));
            let area = ((y1 - y0) * (x1 - x0)) as f64;
            let at = |yy: usize, xx: usize| (yy * stride + xx) * levels;
            let (a, b, c, d) = (at(y1, x1), at(y0, x1), at(y1, x0), at(y0, x0));
            let mut e = 0.0;
            for level in 0..levels {
                let count = ii[a + level] + ii[d + level] - ii[b + level] - ii[c + level];
                if count > 0 {
                    let p = count as f64 / area;
                    e -= p * p.log2();
                }
            }
            ent.data[y * w + x] = e;
        }
    }
    ent
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numpy_like_stats() {
        assert_eq!(py_round(2.5), 2);
        assert_eq!(py_round(3.5), 4);
        assert_eq!(quantile(vec![1.0, 2.0, 3.0, 4.0], 0.35), 2.05);
        let mut hist = [0u32; 256];
        hist[10] = 19;
        hist[200] = 1;
        assert!((percentile(&hist, 20, 0.95) - 19.5).abs() < 1e-9);
    }

    #[test]
    fn window_means_and_entropy() {
        let g = Grid {
            w: 3,
            h: 2,
            data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        };
        assert_eq!(g.window_means(2, 2).data, [3.0, 4.0]);

        // half black, half white: 1 bit at the boundary, 0 far from it
        let gray = GrayImage::from_fn(320, 32, |x, _| image::Luma([if x < 160 { 0 } else { 255 }]));
        let ent = entropy_map(&gray, 320, 16, 7);
        assert!(ent.at(0, 16) == 0.0);
        assert!((ent.at(160, 16) - 1.0).abs() < 0.01);
    }
}
