//! Automatic tagging with WD ViT Tagger v3 (`SmilingWolf/wd-vit-tagger-v3`).
//!
//! The model predicts Danbooru-style tags for illustrations: general tags
//! (objects, colours, composition), character tags and rating tags. Each tag
//! has its own sigmoid score; a tag is kept when its score reaches the
//! threshold for its category.

use crate::error::{Error, Result};
use crate::runtime::{self, SessionOptions};
use image::{imageops::FilterType, DynamicImage, Rgb, RgbImage};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// Side of the square input of wd-vit-tagger-v3.
pub const TAGGER_INPUT_SIZE: u32 = 448;

/// Tag category, from the `category` column of `selected_tags.csv`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TagCategory {
    /// Category 0.
    General,
    /// Category 4.
    Character,
    /// Category 9 (content rating).
    Rating,
    /// Any other category number.
    Other(u32),
}

impl From<u32> for TagCategory {
    fn from(c: u32) -> Self {
        match c {
            0 => TagCategory::General,
            4 => TagCategory::Character,
            9 => TagCategory::Rating,
            n => TagCategory::Other(n),
        }
    }
}

/// Per-category score thresholds.
///
/// The defaults are the defaults of the model author's demo
/// (`SmilingWolf/wd-tagger` Space: `--score-general-threshold 0.35`,
/// `--score-character-threshold 0.85`). They were not re-tuned for this crate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    /// General tags (and unknown categories).
    pub general: f32,
    /// Character tags. High, because a wrong character name is worse than none.
    pub character: f32,
    /// Rating tags. `None` drops them, which is the default.
    pub rating: Option<f32>,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            general: 0.35,
            character: 0.85,
            rating: None,
        }
    }
}

impl Thresholds {
    fn for_category(&self, c: TagCategory) -> f32 {
        match c {
            TagCategory::Character => self.character,
            TagCategory::Rating => self.rating.unwrap_or(f32::INFINITY),
            TagCategory::General | TagCategory::Other(_) => self.general,
        }
    }
}

/// A predicted tag.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    /// Tag name as in the CSV (underscores, e.g. `long_hair`).
    pub name: String,
    /// Category of the tag.
    pub category: TagCategory,
    /// Sigmoid score in `[0, 1]`.
    pub score: f32,
}

/// One row of `selected_tags.csv`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagDef {
    /// Tag name.
    pub name: String,
    /// Category of the tag.
    pub category: TagCategory,
}

/// Locations of the tagger files.
#[derive(Debug, Clone)]
pub struct TaggerPaths {
    /// `model.onnx`.
    pub model: PathBuf,
    /// `selected_tags.csv`.
    pub tags_csv: PathBuf,
}

impl TaggerPaths {
    /// The file names [`crate::download::fetch_tagger`] writes, inside `dir`.
    pub fn in_dir(dir: impl AsRef<Path>) -> Self {
        let d = dir.as_ref();
        Self {
            model: d.join("model.onnx"),
            tags_csv: d.join("selected_tags.csv"),
        }
    }
}

/// WD-Tagger v3 session.
pub struct Tagger {
    session: Session,
    input: String,
    tags: Vec<TagDef>,
    /// Thresholds used by [`Tagger::tag`].
    pub thresholds: Thresholds,
}

impl Tagger {
    /// Loads the model and the tag list with default thresholds.
    pub fn load(paths: &TaggerPaths) -> Result<Self> {
        Self::load_with(paths, &SessionOptions::default())
    }

    /// Loads the model and the tag list.
    pub fn load_with(paths: &TaggerPaths, opts: &SessionOptions) -> Result<Self> {
        let text = std::fs::read_to_string(&paths.tags_csv)
            .map_err(crate::error::io_err(&paths.tags_csv))?;
        let tags = parse_tags_csv(&text).map_err(|message| Error::ModelFile {
            path: paths.tags_csv.clone(),
            message,
        })?;
        let session = runtime::session(&paths.model, opts)?;
        let input = session
            .inputs()
            .first()
            .ok_or_else(|| Error::Shape("tagger model has no inputs".into()))?
            .name()
            .to_string();
        Ok(Self {
            session,
            input,
            tags,
            thresholds: Thresholds::default(),
        })
    }

    /// The tag vocabulary, in model output order.
    pub fn tags(&self) -> &[TagDef] {
        &self.tags
    }

    /// Scores for every tag, in the order of [`Tagger::tags`].
    pub fn scores(&mut self, img: &DynamicImage) -> Result<Vec<f32>> {
        let s = TAGGER_INPUT_SIZE as i64;
        let input = Tensor::from_array((vec![1i64, s, s, 3], preprocess(img, TAGGER_INPUT_SIZE)))?;
        let outputs = self.session.run(vec![(
            Cow::Borrowed(self.input.as_str()),
            SessionInputValue::from(input.into_dyn()),
        )])?;
        let (_, probs) = outputs[0].try_extract_tensor::<f32>()?;
        if probs.len() != self.tags.len() {
            return Err(Error::Shape(format!(
                "model gives {} scores, tag list has {}",
                probs.len(),
                self.tags.len()
            )));
        }
        Ok(probs.to_vec())
    }

    /// Tags whose score reaches [`Tagger::thresholds`], highest score first.
    pub fn tag(&mut self, img: &DynamicImage) -> Result<Vec<Tag>> {
        let scores = self.scores(img)?;
        Ok(select_tags(&self.tags, &scores, &self.thresholds))
    }
}

/// Applies per-category thresholds and sorts by score, highest first.
pub fn select_tags(tags: &[TagDef], scores: &[f32], th: &Thresholds) -> Vec<Tag> {
    let mut out: Vec<Tag> = tags
        .iter()
        .zip(scores)
        .filter(|(t, &s)| s >= th.for_category(t.category))
        .map(|(t, &s)| Tag {
            name: t.name.clone(),
            category: t.category,
            score: s,
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// Parses `selected_tags.csv` (columns include `name` and `category`).
pub fn parse_tags_csv(text: &str) -> std::result::Result<Vec<TagDef>, String> {
    let mut rdr = csv::Reader::from_reader(text.as_bytes());
    let headers = rdr.headers().map_err(|e| e.to_string())?.clone();
    let col = |name: &str| {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| format!("missing column {name:?}"))
    };
    let (ni, ci) = (col("name")?, col("category")?);
    rdr.records()
        .map(|r| {
            let r = r.map_err(|e| e.to_string())?;
            let cat: u32 = r
                .get(ci)
                .unwrap_or("")
                .parse()
                .map_err(|_| format!("bad category in row {:?}", r.position()))?;
            Ok(TagDef {
                name: r.get(ni).unwrap_or("").to_string(),
                category: cat.into(),
            })
        })
        .collect()
}

/// Pads to a white square (image centred), resizes to `size`, and returns
/// BGR values in `[0, 255]`, NHWC order, as the WD taggers expect.
pub fn preprocess(img: &DynamicImage, size: u32) -> Vec<f32> {
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let side = w.max(h).max(1);
    let mut padded = RgbImage::from_pixel(side, side, Rgb([255, 255, 255]));
    image::imageops::overlay(
        &mut padded,
        &rgb,
        ((side - w) / 2).into(),
        ((side - h) / 2).into(),
    );
    let resized = image::imageops::resize(&padded, size, size, FilterType::Lanczos3);
    resized
        .pixels()
        .flat_map(|p| [p.0[2] as f32, p.0[1] as f32, p.0[0] as f32])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CSV: &str = "tag_id,name,category,count\n\
                       1,general,9,100\n\
                       2,1girl,0,90\n\
                       3,smile,0,80\n\
                       4,some_character,4,10\n\
                       5,artist_x,1,5\n";

    #[test]
    fn parses_csv() {
        let tags = parse_tags_csv(CSV).unwrap();
        assert_eq!(tags.len(), 5);
        assert_eq!(tags[0].category, TagCategory::Rating);
        assert_eq!(tags[3].category, TagCategory::Character);
        assert_eq!(tags[4].category, TagCategory::Other(1));
        assert!(parse_tags_csv("name\nx\n").is_err());
    }

    #[test]
    fn thresholds_per_category_and_rating_dropped() {
        let tags = parse_tags_csv(CSV).unwrap();
        let scores = [0.99, 0.9, 0.34, 0.80, 0.5];
        let got = select_tags(&tags, &scores, &Thresholds::default());
        let names: Vec<_> = got.iter().map(|t| t.name.as_str()).collect();
        // rating dropped, smile below 0.35, character below 0.85
        assert_eq!(names, vec!["1girl", "artist_x"]);

        let th = Thresholds {
            rating: Some(0.5),
            character: 0.5,
            ..Default::default()
        };
        let got = select_tags(&tags, &scores, &th);
        let names: Vec<_> = got.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["general", "1girl", "some_character", "artist_x"]
        );
    }

    #[test]
    fn preprocess_pads_white_and_is_bgr() {
        // 2x1 red image -> padded to 2x2 with white rows, resized to 4x4.
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(4, 2, Rgb([255, 0, 0])));
        let x = preprocess(&img, 4);
        assert_eq!(x.len(), 4 * 4 * 3);
        // Top-left pixel is padding: white.
        assert_eq!(&x[0..3], &[255.0, 255.0, 255.0]);
        // A middle-row pixel is red, stored as B, G, R.
        let mid = (2 * 4 + 1) * 3;
        assert!(
            x[mid] < 30.0 && x[mid + 1] < 30.0 && x[mid + 2] > 225.0,
            "{:?}",
            &x[mid..mid + 3]
        );
    }
}
