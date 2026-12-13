//! Tests that need the real models. Skipped by default:
//!
//! ```text
//! CLIP_MODELS_DIR=models cargo test --release -- --ignored
//! ```
//!
//! `CLIP_MODELS_DIR` is the same directory the examples use (`--models`);
//! missing files are downloaded into it.

#![cfg(feature = "download")]

use clip_multilingual_ort::dense::Activation;
use clip_multilingual_ort::image::{DynamicImage, Rgb, RgbImage};
use clip_multilingual_ort::{download, embed, ClipModel, EMBED_DIM};
use std::path::PathBuf;
use std::sync::OnceLock;

fn models_dir() -> PathBuf {
    std::env::var_os("CLIP_MODELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models"))
}

/// Downloads run once per process: tests run in parallel and must not write
/// the same files at the same time.
fn clip_paths() -> &'static clip_multilingual_ort::ClipPaths {
    static PATHS: OnceLock<clip_multilingual_ort::ClipPaths> = OnceLock::new();
    PATHS.get_or_init(|| {
        #[cfg(feature = "load-dynamic")]
        {
            let lib = download::fetch_onnxruntime(models_dir(), |_, _, _| {}).unwrap();
            clip_multilingual_ort::runtime::init_from(lib).unwrap();
        }
        download::fetch_clip(models_dir().join("clip"), &Default::default(), |_, _, _| {}).unwrap()
    })
}

fn load() -> ClipModel {
    ClipModel::load(clip_paths()).unwrap()
}

fn solid(r: u8, g: u8, b: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(256, 256, Rgb([r, g, b])))
}

#[test]
#[ignore = "needs the CLIP models (~890 MB)"]
fn embeddings_are_unit_512() {
    let mut m = load();
    for v in [
        m.encode_text("犬の写真").unwrap(),
        m.encode_image(&solid(10, 200, 30)).unwrap(),
    ] {
        assert_eq!(v.len(), EMBED_DIM);
        let n: f32 = v.iter().map(|x| x * x).sum();
        assert!((n - 1.0).abs() < 1e-4);
    }
}

#[test]
#[ignore = "needs the CLIP models (~890 MB)"]
fn dense_follows_model_config() {
    let m = load();
    assert_eq!(m.dense().activation(), Activation::Identity);
    assert!(!m.dense().has_bias());
    assert_eq!(
        (m.dense().in_features(), m.dense().out_features()),
        (768, 512)
    );
}

#[test]
#[ignore = "needs the CLIP models (~890 MB)"]
fn japanese_and_english_agree() {
    let mut m = load();
    let ja = m.encode_text("犬の写真").unwrap();
    let en = m.encode_text("a photo of a dog").unwrap();
    let other = m.encode_text("a photo of a car").unwrap();
    assert!(embed::cosine(&ja, &en) > embed::cosine(&ja, &other));
}

#[test]
#[ignore = "needs the CLIP models (~890 MB)"]
fn colour_words_match_solid_images() {
    let mut m = load();
    let red = m.encode_image(&solid(220, 20, 20)).unwrap();
    let blue = m.encode_image(&solid(20, 40, 220)).unwrap();
    for (r, b) in [("赤い色", "青い色"), ("red", "blue")] {
        let tr = m.encode_text(r).unwrap();
        let tb = m.encode_text(b).unwrap();
        assert!(embed::cosine(&tr, &red) > embed::cosine(&tr, &blue), "{r}");
        assert!(embed::cosine(&tb, &blue) > embed::cosine(&tb, &red), "{b}");
    }
}

#[test]
#[ignore = "needs the CLIP models (~890 MB)"]
fn batch_matches_single() {
    let mut m = load();
    let imgs = [solid(200, 0, 0), solid(0, 200, 0), solid(0, 0, 200)];
    let batch = m.encode_images(&imgs).unwrap();
    for (img, b) in imgs.iter().zip(&batch) {
        let single = m.encode_image(img).unwrap();
        assert!(embed::cosine(&single, b) > 0.9999);
    }
}

#[cfg(feature = "tagger")]
#[test]
#[ignore = "needs the WD-Tagger v3 model (~380 MB)"]
fn tagger_runs() {
    clip_paths(); // initializes the runtime for load-dynamic builds
    let paths = download::fetch_tagger(
        models_dir().join("wd-vit-tagger-v3"),
        &Default::default(),
        |_, _, _| {},
    )
    .unwrap();
    let mut t = clip_multilingual_ort::tagger::Tagger::load(&paths).unwrap();
    let scores = t.scores(&solid(255, 255, 255)).unwrap();
    assert_eq!(scores.len(), t.tags().len());
    assert!(scores.iter().all(|s| (0.0..=1.0).contains(s)));
}
