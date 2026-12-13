//! Fetching model files (and, for `load-dynamic`, ONNX Runtime) into a cache
//! directory.
//!
//! Files already present are not downloaded again. Each file is written to
//! `<name>.part` first and renamed when complete, so an interrupted download
//! never leaves a truncated model behind.
//!
//! Do not run two fetches into the same directory at the same time; they
//! would write the same `.part` files.
//!
//! The Hugging Face URLs are pinned to a commit so that the bytes you get do
//! not change under you. Override any URL (for a mirror or a different
//! revision) by editing the fields of [`ClipUrls`] / [`TaggerUrls`].

use crate::clip::ClipPaths;
use crate::error::{io_err, Error, Result};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Default host for model files.
pub const HF_BASE: &str = "https://huggingface.co";

/// `Xenova/clip-vit-base-patch32` revision (ONNX export of `openai/clip-vit-base-patch32`).
pub const CLIP_VISION_REVISION: &str = "6b7c523703ae26e39be4b03774966f8571c7f523";
/// `sentence-transformers/clip-ViT-B-32-multilingual-v1` revision.
pub const CLIP_TEXT_REVISION: &str = "58edf8cada9e398793dca955574a48cbb7f18be2";
/// `SmilingWolf/wd-vit-tagger-v3` revision.
pub const TAGGER_REVISION: &str = "7f6b584d0bd3f55c4531f14ba3d4761b2bccdc0f";

/// ONNX Runtime release fetched by [`fetch_onnxruntime`]. Matches the
/// version the pinned `ort` crate downloads with `download-binaries`.
pub const ONNXRUNTIME_VERSION: &str = "1.31.1";

const USER_AGENT: &str = concat!("clip-multilingual-ort/", env!("CARGO_PKG_VERSION"));

/// Where the four CLIP files come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipUrls {
    /// CLIP image tower ONNX.
    pub vision_model: String,
    /// Multilingual DistilBERT ONNX.
    pub text_model: String,
    /// `tokenizer.json`.
    pub tokenizer: String,
    /// `2_Dense/model.safetensors`.
    pub dense_weights: String,
    /// `2_Dense/config.json`.
    pub dense_config: String,
}

impl Default for ClipUrls {
    fn default() -> Self {
        Self::with_base(HF_BASE)
    }
}

impl ClipUrls {
    /// The pinned files on another Hugging Face-compatible host.
    pub fn with_base(base: &str) -> Self {
        let base = base.trim_end_matches('/');
        let v = format!("{base}/Xenova/clip-vit-base-patch32/resolve/{CLIP_VISION_REVISION}");
        let t = format!(
            "{base}/sentence-transformers/clip-ViT-B-32-multilingual-v1/resolve/{CLIP_TEXT_REVISION}"
        );
        Self {
            vision_model: format!("{v}/onnx/vision_model.onnx"),
            text_model: format!("{t}/onnx/model.onnx"),
            tokenizer: format!("{t}/tokenizer.json"),
            dense_weights: format!("{t}/2_Dense/model.safetensors"),
            dense_config: format!("{t}/2_Dense/config.json"),
        }
    }
}

/// Where the tagger files come from.
#[cfg(feature = "tagger")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaggerUrls {
    /// `model.onnx`.
    pub model: String,
    /// `selected_tags.csv`.
    pub tags_csv: String,
}

#[cfg(feature = "tagger")]
impl Default for TaggerUrls {
    fn default() -> Self {
        Self::with_base(HF_BASE)
    }
}

#[cfg(feature = "tagger")]
impl TaggerUrls {
    /// The pinned files on another Hugging Face-compatible host.
    pub fn with_base(base: &str) -> Self {
        let r = format!(
            "{}/SmilingWolf/wd-vit-tagger-v3/resolve/{TAGGER_REVISION}",
            base.trim_end_matches('/')
        );
        Self {
            model: format!("{r}/model.onnx"),
            tags_csv: format!("{r}/selected_tags.csv"),
        }
    }
}

/// Downloads the CLIP files into `dir` (about 890 MB) and returns their paths.
///
/// `on_progress(file_name, bytes_done, bytes_total)` is called while each
/// file downloads.
pub fn fetch_clip(
    dir: impl AsRef<Path>,
    urls: &ClipUrls,
    mut on_progress: impl FnMut(&str, u64, Option<u64>),
) -> Result<ClipPaths> {
    let dir = dir.as_ref();
    let paths = ClipPaths::in_dir(dir);
    let cfg = paths
        .dense_config
        .clone()
        .expect("in_dir sets dense_config");
    for (url, dest) in [
        (&urls.dense_config, &cfg),
        (&urls.dense_weights, &paths.dense_weights),
        (&urls.tokenizer, &paths.tokenizer),
        (&urls.vision_model, &paths.vision_model),
        (&urls.text_model, &paths.text_model),
    ] {
        download_file(url, dest, &mut on_progress)?;
    }
    Ok(paths)
}

/// Downloads the WD-Tagger v3 files into `dir` (about 380 MB).
#[cfg(feature = "tagger")]
pub fn fetch_tagger(
    dir: impl AsRef<Path>,
    urls: &TaggerUrls,
    mut on_progress: impl FnMut(&str, u64, Option<u64>),
) -> Result<crate::tagger::TaggerPaths> {
    let paths = crate::tagger::TaggerPaths::in_dir(dir);
    download_file(&urls.tags_csv, &paths.tags_csv, &mut on_progress)?;
    download_file(&urls.model, &paths.model, &mut on_progress)?;
    Ok(paths)
}

/// Downloads one URL to `dest` unless `dest` already exists.
pub fn download_file(
    url: &str,
    dest: &Path,
    on_progress: &mut impl FnMut(&str, u64, Option<u64>),
) -> Result<()> {
    let label = dest
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if dest.exists() {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(io_err(parent))?;
    }
    let fail = |message: String| Error::Download {
        url: url.to_string(),
        message,
    };
    let mut resp = ureq::get(url)
        .header("User-Agent", USER_AGENT)
        .call()
        .map_err(|e| fail(e.to_string()))?;
    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());
    let tmp = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("")
    ));
    let mut out = std::fs::File::create(&tmp).map_err(io_err(&tmp))?;
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    loop {
        let n = reader.read(&mut buf).map_err(|e| fail(e.to_string()))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(io_err(&tmp))?;
        done += n as u64;
        on_progress(&label, done, total);
    }
    out.sync_all().map_err(io_err(&tmp))?;
    drop(out);
    if let Some(t) = total {
        if t != done {
            let _ = std::fs::remove_file(&tmp);
            return Err(fail(format!("got {done} bytes, expected {t}")));
        }
    }
    std::fs::rename(&tmp, dest).map_err(io_err(dest))?;
    Ok(())
}

/// The official ONNX Runtime CPU release archive for the platform this crate
/// is compiled for, or `None` if Microsoft does not publish one.
pub fn onnxruntime_url() -> Option<String> {
    let platform = if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        "win-x64"
    } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
        "win-arm64"
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        "linux-x64"
    } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        "linux-aarch64"
    } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        "osx-arm64"
    } else {
        return None;
    };
    let ext = if cfg!(windows) { "zip" } else { "tgz" };
    let v = ONNXRUNTIME_VERSION;
    Some(format!(
        "https://github.com/microsoft/onnxruntime/releases/download/v{v}/onnxruntime-{platform}-{v}.{ext}"
    ))
}

/// File name of the ONNX Runtime shared library on this platform.
pub fn onnxruntime_lib_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Downloads the official ONNX Runtime release for this platform and extracts
/// the shared library to `dir/onnxruntime-<version>/`. Returns its path, ready
/// for [`crate::runtime::init_from`]. Only needed with the `load-dynamic`
/// feature.
pub fn fetch_onnxruntime(
    dir: impl AsRef<Path>,
    mut on_progress: impl FnMut(&str, u64, Option<u64>),
) -> Result<PathBuf> {
    let url = onnxruntime_url().ok_or_else(|| Error::Download {
        url: String::new(),
        message: "no official ONNX Runtime build for this platform".into(),
    })?;
    let out_dir = dir
        .as_ref()
        .join(format!("onnxruntime-{ONNXRUNTIME_VERSION}"));
    let lib = out_dir.join(onnxruntime_lib_name());
    if lib.exists() {
        return Ok(lib);
    }
    let archive = out_dir.join(url.rsplit('/').next().unwrap_or("onnxruntime.archive"));
    download_file(&url, &archive, &mut on_progress)?;
    let bad = |message: String| Error::Download {
        url: url.clone(),
        message,
    };
    let file = std::fs::File::open(&archive).map_err(io_err(&archive))?;
    let mut found = false;
    if url.ends_with(".zip") {
        let mut zip = zip::ZipArchive::new(file).map_err(|e| bad(e.to_string()))?;
        for i in 0..zip.len() {
            let mut entry = zip.by_index(i).map_err(|e| bad(e.to_string()))?;
            if entry
                .name()
                .ends_with(&format!("lib/{}", onnxruntime_lib_name()))
            {
                let mut out = std::fs::File::create(&lib).map_err(io_err(&lib))?;
                std::io::copy(&mut entry, &mut out).map_err(io_err(&lib))?;
                found = true;
                break;
            }
        }
    } else {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(file));
        for entry in tar.entries().map_err(|e| bad(e.to_string()))? {
            let mut entry = entry.map_err(|e| bad(e.to_string()))?;
            if !entry.header().entry_type().is_file() {
                continue; // skip the libonnxruntime.so -> .so.1 symlinks
            }
            let path = entry.path().map_err(|e| bad(e.to_string()))?.into_owned();
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            let in_lib = path.parent().is_some_and(|p| p.ends_with("lib"));
            if in_lib && name.starts_with("libonnxruntime.") && !name.contains("providers") {
                entry.unpack(&lib).map_err(io_err(&lib))?;
                found = true;
                break;
            }
        }
    }
    let _ = std::fs::remove_file(&archive);
    if !found {
        return Err(bad(format!(
            "{} not found in the archive",
            onnxruntime_lib_name()
        )));
    }
    Ok(lib)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_are_pinned_and_rebasable() {
        let u = ClipUrls::default();
        assert!(u.text_model.contains(CLIP_TEXT_REVISION));
        assert!(u.vision_model.ends_with("/onnx/vision_model.onnx"));
        let m = ClipUrls::with_base("https://mirror.example/");
        assert!(m
            .dense_config
            .starts_with("https://mirror.example/sentence-transformers/"));
    }

    #[test]
    fn runtime_url_for_this_platform() {
        if let Some(u) = onnxruntime_url() {
            assert!(u.contains(ONNXRUNTIME_VERSION));
        }
    }
}
