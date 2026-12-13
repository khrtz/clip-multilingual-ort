use std::path::PathBuf;

/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// File system error, with the path that failed when known.
    #[error("{path}: {source}")]
    Io {
        /// The file or directory.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// ONNX Runtime returned an error (loading a model or running it).
    #[error("onnx runtime: {0}")]
    Ort(String),
    /// The tokenizer could not be loaded or failed to encode the text.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// The image could not be decoded.
    #[error("image: {0}")]
    Image(#[from] image::ImageError),
    /// A safetensors file or a JSON config could not be read.
    #[error("model file {path}: {message}")]
    ModelFile {
        /// The file.
        path: PathBuf,
        /// What was wrong.
        message: String,
    },
    /// A tensor or vector had a shape this crate does not expect.
    #[error("shape: {0}")]
    Shape(String),
    /// A model file was not found where it was expected.
    #[error("missing model file: {0}")]
    MissingFile(PathBuf),
    /// Download failed.
    #[cfg(feature = "download")]
    #[error("download {url}: {message}")]
    Download {
        /// The URL.
        url: String,
        /// What went wrong.
        message: String,
    },
}

impl<R> From<ort::Error<R>> for Error {
    fn from(e: ort::Error<R>) -> Self {
        Error::Ort(e.to_string())
    }
}

/// Result alias for this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

pub(crate) fn io_err(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> Error {
    let path = path.into();
    move |source| Error::Io { path, source }
}
