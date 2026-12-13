//! Multilingual text-to-image search with CLIP ViT-B/32 on ONNX Runtime.
//!
//! Images and texts are embedded into the same 512-dimensional space, so a
//! sentence in Japanese, English or any of 50+ languages can find the images
//! it describes. Everything runs in Rust on ONNX Runtime; Python is not
//! needed at run time.
//!
//! - Image tower: OpenAI CLIP ViT-B/32 (ONNX export by Xenova).
//! - Text tower: `sentence-transformers/clip-ViT-B-32-multilingual-v1`, a
//!   multilingual DistilBERT distilled into CLIP's text space. Its ONNX export
//!   stops at the transformer, so this crate does the mean pooling and the
//!   768->512 Dense projection itself ([`dense`]).
//!
//! ```no_run
//! use clip_multilingual_ort::{download, search, ClipModel};
//!
//! # fn main() -> clip_multilingual_ort::Result<()> {
//! let paths = download::fetch_clip("models/clip", &Default::default(), |_, _, _| {})?;
//! let mut model = ClipModel::load(&paths)?;
//!
//! let images = ["a.jpg", "b.jpg"];
//! let mut index = Vec::new();
//! for p in images {
//!     index.push((p, model.encode_image(&image::open(p)?)?));
//! }
//! let q = model.encode_text("海辺で遊ぶ犬")?;
//! for hit in search::top_k(&q, index.iter().map(|(k, v)| (*k, v.as_slice())), 5) {
//!     println!("{:.3} {}", hit.score, hit.key);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Cargo features
//!
//! | feature | default | what it adds |
//! | --- | --- | --- |
//! | `download-binaries` | yes | link an ONNX Runtime that `ort` downloads at build time |
//! | `load-dynamic` | no | load ONNX Runtime at run time ([`runtime::init_from`]) |
//! | `download` | yes | [`download`]: fetch models (and ONNX Runtime) over HTTPS |
//! | `tagger` | no | `tagger`: WD-Tagger v3 automatic tags |
//! | `phash` | no | `phash`: perceptual hash and near-duplicate groups |

#![warn(missing_docs)]

mod clip;
pub mod dense;
#[cfg(feature = "download")]
pub mod download;
pub mod embed;
mod error;
#[cfg(feature = "phash")]
pub mod phash;
pub mod runtime;
pub mod search;
#[cfg(feature = "tagger")]
pub mod tagger;

pub use clip::{
    preprocess_image, ClipModel, ClipPaths, CLIP_MEAN, CLIP_STD, EMBED_DIM, IMAGE_SIZE,
    MAX_TEXT_TOKENS,
};
pub use error::{Error, Result};
pub use image;
