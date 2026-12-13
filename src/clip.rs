//! Two-tower encoder: CLIP ViT-B/32 for images, multilingual DistilBERT for text.

use crate::dense::DenseLayer;
use crate::embed::{l2_normalize, mean_pool};
use crate::error::{Error, Result};
use crate::runtime::{self, SessionOptions};
use image::{imageops::FilterType, DynamicImage};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

/// Dimension of the shared image/text embedding space.
pub const EMBED_DIM: usize = 512;

/// Side of the square CLIP ViT-B/32 input.
pub const IMAGE_SIZE: u32 = 224;

/// Longest token sequence fed to the text encoder. Matches
/// `max_seq_length` in the model's `sentence_bert_config.json`.
pub const MAX_TEXT_TOKENS: usize = 128;

/// Per-channel RGB mean used by CLIP's preprocessing (OpenAI CLIP
/// `_transform`, also in `preprocessor_config.json` of the HF export).
pub const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// Per-channel RGB standard deviation used by CLIP's preprocessing.
// Written exactly as in OpenAI's code, even where f32 cannot hold every digit.
#[allow(clippy::excessive_precision)]
pub const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Locations of the files [`ClipModel`] needs.
#[derive(Debug, Clone)]
pub struct ClipPaths {
    /// CLIP ViT-B/32 image tower (`vision_model.onnx`, outputs `image_embeds`).
    pub vision_model: PathBuf,
    /// Multilingual DistilBERT transformer (`onnx/model.onnx`, token outputs).
    pub text_model: PathBuf,
    /// `tokenizer.json` of the multilingual model.
    pub tokenizer: PathBuf,
    /// `2_Dense/model.safetensors` (768 -> 512 projection).
    pub dense_weights: PathBuf,
    /// `2_Dense/config.json`. Optional, but without it the activation is
    /// assumed to be identity.
    pub dense_config: Option<PathBuf>,
}

impl ClipPaths {
    /// The file names [`crate::download::fetch_clip`] writes, inside `dir`.
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            vision_model: d.join("vision_model.onnx"),
            text_model: d.join("text_model.onnx"),
            tokenizer: d.join("tokenizer.json"),
            dense_weights: d.join("dense.safetensors"),
            dense_config: Some(d.join("dense_config.json")),
        }
    }

    /// Whether every required file exists.
    pub fn exists(&self) -> bool {
        self.vision_model.exists()
            && self.text_model.exists()
            && self.tokenizer.exists()
            && self.dense_weights.exists()
            && self.dense_config.as_ref().is_none_or(|p| p.exists())
    }
}

/// Encodes images and text into the same 512-d, L2-normalized space.
///
/// Higher [`crate::embed::cosine`] between an image and a text embedding means
/// the text describes the image better. Methods take `&mut self` because ONNX
/// Runtime sessions are not safe to run concurrently; use one model per thread.
pub struct ClipModel {
    vision: Session,
    text: Session,
    tokenizer: Tokenizer,
    dense: DenseLayer,
    vision_input: String,
    vision_output: String,
    text_inputs: Vec<TextInput>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextInputKind {
    InputIds,
    AttentionMask,
    TokenTypeIds,
}

#[derive(Debug, Clone)]
struct TextInput {
    name: String,
    kind: TextInputKind,
}

/// Classifies an ONNX text-model input by name. Exports differ in naming
/// (`input_ids` vs `input_ids:0`, etc.), so match on substrings.
fn text_input_kind(name: &str) -> Option<TextInputKind> {
    if name.contains("attention_mask") {
        Some(TextInputKind::AttentionMask)
    } else if name.contains("token_type_ids") {
        Some(TextInputKind::TokenTypeIds)
    } else if name.contains("input_ids") {
        Some(TextInputKind::InputIds)
    } else {
        None
    }
}

/// Picks the vision output holding the projected embedding: `image_embeds`
/// if present, otherwise the first output.
fn pick_vision_output(names: &[&str]) -> Option<String> {
    names
        .iter()
        .find(|n| **n == "image_embeds")
        .or_else(|| names.iter().find(|n| n.contains("embeds")))
        .or_else(|| names.first())
        .map(|s| s.to_string())
}

impl ClipModel {
    /// Loads all four files with default session options.
    pub fn load(paths: &ClipPaths) -> Result<Self> {
        Self::load_with(paths, &SessionOptions::default())
    }

    /// Loads all four files.
    ///
    /// Input names of both ONNX models are detected from the graph, so other
    /// exports with the same tensors (e.g. the `model_O*.onnx` or quantized
    /// variants of the text model) also load.
    pub fn load_with(paths: &ClipPaths, opts: &SessionOptions) -> Result<Self> {
        for p in [&paths.tokenizer, &paths.dense_weights] {
            if !p.exists() {
                return Err(Error::MissingFile(p.clone()));
            }
        }
        let vision = runtime::session(&paths.vision_model, opts)?;
        let text = runtime::session(&paths.text_model, opts)?;
        let mut tokenizer =
            Tokenizer::from_file(&paths.tokenizer).map_err(|e| Error::Tokenizer(e.to_string()))?;
        tokenizer
            .with_truncation(Some(tokenizers::TruncationParams {
                max_length: MAX_TEXT_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        tokenizer.with_padding(None);
        let dense = DenseLayer::load(&paths.dense_weights, paths.dense_config.as_deref())?;
        if dense.out_features() != EMBED_DIM {
            return Err(Error::Shape(format!(
                "dense projection outputs {} values, expected {EMBED_DIM}",
                dense.out_features()
            )));
        }

        let vision_input = vision
            .inputs()
            .first()
            .ok_or_else(|| Error::Shape("vision model has no inputs".into()))?
            .name()
            .to_string();
        let out_names: Vec<&str> = vision.outputs().iter().map(|o| o.name()).collect();
        let vision_output = pick_vision_output(&out_names)
            .ok_or_else(|| Error::Shape("vision model has no outputs".into()))?;

        let mut text_inputs = Vec::new();
        for input in text.inputs() {
            let kind = text_input_kind(input.name()).ok_or_else(|| {
                Error::Shape(format!("unknown text model input {:?}", input.name()))
            })?;
            text_inputs.push(TextInput {
                name: input.name().to_string(),
                kind,
            });
        }
        if !text_inputs
            .iter()
            .any(|i| i.kind == TextInputKind::InputIds)
        {
            return Err(Error::Shape("text model has no input_ids input".into()));
        }

        Ok(Self {
            vision,
            text,
            tokenizer,
            dense,
            vision_input,
            vision_output,
            text_inputs,
        })
    }

    /// The Dense projection read from `2_Dense`.
    pub fn dense(&self) -> &DenseLayer {
        &self.dense
    }

    /// Embeds one image. The result has [`EMBED_DIM`] values and unit length.
    pub fn encode_image(&mut self, img: &DynamicImage) -> Result<Vec<f32>> {
        Ok(self.encode_images(std::slice::from_ref(img))?.remove(0))
    }

    /// Embeds several images in one ONNX Runtime call.
    pub fn encode_images(&mut self, imgs: &[DynamicImage]) -> Result<Vec<Vec<f32>>> {
        if imgs.is_empty() {
            return Ok(Vec::new());
        }
        let per = (3 * IMAGE_SIZE * IMAGE_SIZE) as usize;
        let mut data = Vec::with_capacity(per * imgs.len());
        for img in imgs {
            data.extend(preprocess_image(img));
        }
        let s = IMAGE_SIZE as i64;
        let input = Tensor::from_array((vec![imgs.len() as i64, 3, s, s], data))?;
        let outputs = self.vision.run(vec![(
            Cow::Borrowed(self.vision_input.as_str()),
            SessionInputValue::from(input.into_dyn()),
        )])?;
        let value = outputs
            .get(&self.vision_output)
            .ok_or_else(|| Error::Shape(format!("no output {:?}", self.vision_output)))?;
        let (shape, flat) = value.try_extract_tensor::<f32>()?;
        if shape.len() != 2 || shape[1] as usize != EMBED_DIM || shape[0] as usize != imgs.len() {
            return Err(Error::Shape(format!(
                "vision output {:?} has shape {:?}, expected [{}, {EMBED_DIM}]",
                self.vision_output,
                &shape[..],
                imgs.len()
            )));
        }
        Ok(flat
            .as_chunks::<EMBED_DIM>()
            .0
            .iter()
            .map(|c| {
                let mut v = c.to_vec();
                l2_normalize(&mut v);
                v
            })
            .collect())
    }

    /// Embeds a text in any of the 50+ languages the model was distilled on.
    /// The result has [`EMBED_DIM`] values and unit length.
    ///
    /// Pipeline: tokenizer (truncated to [`MAX_TEXT_TOKENS`]) -> DistilBERT
    /// (ONNX) -> masked mean pooling -> Dense 768->512 -> L2 normalize.
    pub fn encode_text(&mut self, text: &str) -> Result<Vec<f32>> {
        let mut v = self.encode_text_unprojected(text)?;
        if v.len() != EMBED_DIM {
            if v.len() != self.dense.in_features() {
                return Err(Error::Shape(format!(
                    "text encoder gives {} values; dense expects {}",
                    v.len(),
                    self.dense.in_features()
                )));
            }
            v = self.dense.forward(&v);
        }
        l2_normalize(&mut v);
        Ok(v)
    }

    /// Text tower up to mean pooling (768-d for multilingual-v1), before the
    /// Dense projection and normalization.
    pub fn encode_text_unprojected(&mut self, text: &str) -> Result<Vec<f32>> {
        let enc = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| Error::Tokenizer(e.to_string()))?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
        let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&x| x as i64).collect();
        let n = ids.len() as i64;

        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::new();
        for input in &self.text_inputs {
            let values = match input.kind {
                TextInputKind::InputIds => ids.clone(),
                TextInputKind::AttentionMask => mask.clone(),
                TextInputKind::TokenTypeIds => vec![0; ids.len()],
            };
            let t = Tensor::from_array((vec![1i64, n], values))?;
            inputs.push((
                Cow::Owned(input.name.clone()),
                SessionInputValue::from(t.into_dyn()),
            ));
        }
        let outputs = self.text.run(inputs)?;
        let (shape, flat) = outputs[0].try_extract_tensor::<f32>()?;
        match shape.len() {
            // Already pooled: [1, dim]
            2 => Ok(flat.to_vec()),
            // Token level: [1, seq, dim]
            3 => {
                let dim = shape[2] as usize;
                Ok(mean_pool(flat, &mask, dim))
            }
            _ => Err(Error::Shape(format!(
                "unexpected text output shape {:?}",
                &shape[..]
            ))),
        }
    }
}

/// CLIP preprocessing: resize the short side to 224 (bicubic), center-crop to
/// 224x224, scale to [0, 1], normalize with [`CLIP_MEAN`] / [`CLIP_STD`].
/// Returns `3 * 224 * 224` values in CHW order.
pub fn preprocess_image(img: &DynamicImage) -> Vec<f32> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let short = w.min(h).max(1) as f32;
    let scale = IMAGE_SIZE as f32 / short;
    let nw = ((w as f32 * scale).round() as u32).max(IMAGE_SIZE);
    let nh = ((h as f32 * scale).round() as u32).max(IMAGE_SIZE);
    let resized = image::imageops::resize(&rgb, nw, nh, FilterType::CatmullRom);
    let cx = (nw - IMAGE_SIZE) / 2;
    let cy = (nh - IMAGE_SIZE) / 2;
    let crop = image::imageops::crop_imm(&resized, cx, cy, IMAGE_SIZE, IMAGE_SIZE).to_image();

    let n = (IMAGE_SIZE * IMAGE_SIZE) as usize;
    let mut out = vec![0.0f32; 3 * n];
    for (i, px) in crop.pixels().enumerate() {
        for c in 0..3 {
            out[c * n + i] = (px.0[c] as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn preprocess_shape_and_normalization() {
        // A solid colour survives resize and crop unchanged, so every value of
        // a channel equals (c/255 - mean) / std.
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(300, 500, Rgb([255, 0, 128])));
        let x = preprocess_image(&img);
        let n = (IMAGE_SIZE * IMAGE_SIZE) as usize;
        assert_eq!(x.len(), 3 * n);
        let expect = |c: usize, v: f32| (v / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        assert!((x[0] - expect(0, 255.0)).abs() < 1e-5);
        assert!((x[n] - expect(1, 0.0)).abs() < 1e-5);
        assert!((x[2 * n + n - 1] - expect(2, 128.0)).abs() < 1e-5);
    }

    #[test]
    fn preprocess_center_crops_long_side() {
        // Left third black, middle white, right third black (wide image).
        // After resize to height 224 the crop keeps only the middle.
        let mut img = RgbImage::from_pixel(672, 224, Rgb([0, 0, 0]));
        for y in 0..224 {
            for x in 224..448 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let x = preprocess_image(&DynamicImage::ImageRgb8(img));
        let white = (1.0 - CLIP_MEAN[0]) / CLIP_STD[0];
        // Allow the edge columns to be blended by the bicubic filter.
        let row = &x[100 * 224..101 * 224];
        assert!(row[2..222].iter().all(|v| (v - white).abs() < 1e-3));
    }

    #[test]
    fn tiny_images_are_upscaled() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 3, Rgb([10, 20, 30])));
        assert_eq!(preprocess_image(&img).len(), 3 * 224 * 224);
    }

    #[test]
    fn text_inputs_detected_by_name() {
        assert_eq!(text_input_kind("input_ids"), Some(TextInputKind::InputIds));
        assert_eq!(
            text_input_kind("attention_mask"),
            Some(TextInputKind::AttentionMask)
        );
        assert_eq!(
            text_input_kind("token_type_ids"),
            Some(TextInputKind::TokenTypeIds)
        );
        assert_eq!(text_input_kind("pixel_values"), None);
    }

    #[test]
    fn vision_output_prefers_image_embeds() {
        assert_eq!(
            pick_vision_output(&["last_hidden_state", "image_embeds"]).as_deref(),
            Some("image_embeds")
        );
        assert_eq!(pick_vision_output(&["out"]).as_deref(), Some("out"));
        assert_eq!(pick_vision_output(&[]), None);
    }

    #[test]
    fn paths_in_dir() {
        let p = ClipPaths::in_dir("m");
        assert!(p.vision_model.ends_with("vision_model.onnx"));
        assert!(p.dense_config.unwrap().ends_with("dense_config.json"));
    }
}
