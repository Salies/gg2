//! Faces: deepghs/real_face_detection (YOLO, anime + real faces) run directly on ONNX Runtime.

use std::path::Path;

use anyhow::{Context, Result};
use image::RgbImage;
use image::imageops;
use ndarray::Array4;
use ort::session::Session;
use ort::value::Tensor;

use super::Rect;
use super::image_ops::BILINEAR;

const FACE_CONF: f32 = 0.35;
const NMS_IOU: f32 = 0.7;

pub struct FaceDetector {
    session: Session,
    input: String,
    size: (u32, u32), // (w, h)
}

impl FaceDetector {
    pub fn load(model: &Path) -> Result<Self> {
        let session = Session::builder()?.commit_from_file(model)?;
        // imgsz is [h, w]
        let size = match session.metadata()?.custom("imgsz")? {
            Some(json) => serde_json::from_str::<[u32; 2]>(&json).context("bad imgsz metadata")?,
            None => [640, 640],
        };
        let input = session
            .inputs
            .first()
            .context("face model has no input")?
            .name
            .clone();
        Ok(Self {
            session,
            input,
            size: (size[1], size[0]),
        })
    }

    /// Face boxes in image pixels.
    pub fn boxes(&mut self, img: &RgbImage) -> Result<Vec<Rect>> {
        let (w, h) = self.size;
        let resized = imageops::resize(img, w, h, BILINEAR);
        let x = Array4::from_shape_fn((1, 3, h as usize, w as usize), |(_, c, y, x)| {
            resized.get_pixel(x as u32, y as u32).0[c] as f32 / 255.0
        });
        let outputs = self
            .session
            .run(ort::inputs![self.input.as_str() => Tensor::from_array(x)?])?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>()?;
        let dims: Vec<usize> = shape.iter().skip(1).map(|&d| d as usize).collect(); // drop the batch axis
        Ok(yolo_boxes(
            &dims,
            data,
            FACE_CONF,
            img.width() as f32 / w as f32,
            img.height() as f32 / h as f32,
        ))
    }
}

/// YOLO output -> boxes in original image pixels.
/// Handles NMS-style output [4+classes, N] (YOLOv8/11) and end-to-end [N, 6] (YOLOv10).
fn yolo_boxes(dims: &[usize], out: &[f32], conf: f32, scale_x: f32, scale_y: f32) -> Vec<Rect> {
    let mut candidates: Vec<([f32; 4], f32)> = Vec::new();
    match *dims {
        // x0, y0, x1, y1, score, class
        [_, 6] => {
            for det in out.chunks_exact(6).filter(|d| d[4] > conf) {
                candidates.push(([det[0], det[1], det[2], det[3]], det[4]));
            }
        }
        // cx, cy, w, h, class scores...
        [channels, n] if channels > 4 => {
            let at = |c: usize, i: usize| out[c * n + i];
            for i in 0..n {
                let score = (4..channels)
                    .map(|c| at(c, i))
                    .fold(f32::NEG_INFINITY, f32::max);
                if score > conf {
                    let (cx, cy, bw, bh) = (at(0, i), at(1, i), at(2, i), at(3, i));
                    candidates.push((
                        [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0],
                        score,
                    ));
                }
            }
        }
        _ => return Vec::new(),
    }
    nms(candidates, NMS_IOU)
        .into_iter()
        .map(|b| {
            [
                (b[0] * scale_x) as f64,
                (b[1] * scale_y) as f64,
                (b[2] * scale_x) as f64,
                (b[3] * scale_y) as f64,
            ]
        })
        .collect()
}

/// Greedy non-maximum suppression: keep the best box, drop the ones overlapping it by more than `iou_th`.
fn nms(mut candidates: Vec<([f32; 4], f32)>, iou_th: f32) -> Vec<[f32; 4]> {
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
    let area = |b: &[f32; 4]| (b[2] - b[0]) * (b[3] - b[1]);
    let mut keep: Vec<[f32; 4]> = Vec::new();
    for (b, _) in candidates {
        let overlaps = keep.iter().any(|k| {
            let w = (k[2].min(b[2]) - k[0].max(b[0])).max(0.0);
            let h = (k[3].min(b[3]) - k[1].max(b[1])).max(0.0);
            w * h / (area(k) + area(&b) - w * h + 1e-9) > iou_th
        });
        if !overlaps {
            keep.push(b);
        }
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_and_suppresses() {
        // [5 channels, 3 candidates]: two overlapping boxes and one below the threshold
        let out = [
            100.0, 102.0, 300.0, // cx
            100.0, 100.0, 300.0, // cy
            50.0, 50.0, 20.0, // w
            50.0, 50.0, 20.0, // h
            0.9, 0.8, 0.1, // score
        ];
        let boxes = yolo_boxes(&[5, 3], &out, 0.35, 2.0, 1.0);
        assert_eq!(boxes, [[150.0, 75.0, 250.0, 125.0]]);
    }
}
