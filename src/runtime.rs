//! ONNX Runtime setup.
//!
//! How ONNX Runtime itself gets into the process is chosen with a cargo
//! feature:
//!
//! - `download-binaries` (default): `ort` downloads a prebuilt ONNX Runtime at
//!   build time and links it. Nothing to do at run time.
//! - `load-dynamic`: the shared library (`onnxruntime.dll`, `libonnxruntime.so`,
//!   `libonnxruntime.dylib`) is loaded at run time. Call [`init_from`] with its
//!   path before loading any model, or set `ORT_DYLIB_PATH`.
//!   `download::fetch_onnxruntime` fetches the official release for the
//!   current platform.

use crate::error::Result;
use ort::environment::Environment;
use std::sync::OnceLock;

static ENV: OnceLock<Environment> = OnceLock::new();

/// Options for creating ONNX Runtime sessions.
#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    /// Threads used inside one operator. `None` lets ONNX Runtime decide
    /// (one per physical core).
    pub intra_threads: Option<usize>,
}

/// Returns the process-wide ONNX Runtime environment, creating it on first use.
pub fn environment() -> Result<Environment> {
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init().with_name("clip-multilingual-ort").build()?;
    Ok(ENV.get_or_init(|| env).clone())
}

/// Loads ONNX Runtime from `dylib` and creates the environment.
///
/// Must be called before the first model is loaded. Calling it again after
/// the environment exists has no effect.
#[cfg(feature = "load-dynamic")]
pub fn init_from(dylib: impl AsRef<std::path::Path>) -> Result<()> {
    if ENV.get().is_some() {
        return Ok(());
    }
    let env = ort::init_from(dylib.as_ref())
        .map_err(|e| crate::Error::Ort(e.to_string()))?
        .with_name("clip-multilingual-ort")
        .build()?;
    let _ = ENV.set(env);
    Ok(())
}

pub(crate) fn session(
    path: &std::path::Path,
    opts: &SessionOptions,
) -> Result<ort::session::Session> {
    if !path.exists() {
        return Err(crate::Error::MissingFile(path.to_path_buf()));
    }
    let env = environment()?;
    let mut builder = ort::session::Session::builder(&env)?;
    if let Some(n) = opts.intra_threads {
        builder = builder.with_intra_threads(n)?;
    }
    Ok(builder.commit_from_file(path)?)
}
