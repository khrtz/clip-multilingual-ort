//! The sentence-transformers `Dense` module, computed in plain Rust.
//!
//! `clip-ViT-B-32-multilingual-v1` is three sentence-transformers modules:
//! a DistilBERT transformer (exported to ONNX), mean pooling, and a `Dense`
//! projection from 768 to 512 dimensions. The ONNX export only contains the
//! transformer, so the projection is read from `2_Dense/model.safetensors`
//! and applied here: `y = activation(W x + b)`.
//!
//! The activation and the presence of a bias come from `2_Dense/config.json`.
//! For this model the config says `"bias": false` and
//! `"activation_function": "torch.nn.modules.linear.Identity"`, so the
//! projection is a plain matrix product. sentence-transformers' own default
//! for `Dense` is `Tanh`, which is why the config should be read rather than
//! assumed (see the README, "Design notes").

use crate::error::{io_err, Error, Result};
use std::path::{Path, PathBuf};

/// Activation applied after the affine map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `y = Wx + b`
    Identity,
    /// `y = tanh(Wx + b)` (the sentence-transformers default for `Dense`)
    Tanh,
}

impl Activation {
    /// Maps the `activation_function` string of a sentence-transformers
    /// `Dense` config (for example `"torch.nn.modules.linear.Identity"`).
    /// Returns `None` for activations this crate does not implement.
    pub fn from_torch_name(name: &str) -> Option<Self> {
        match name.rsplit('.').next()? {
            "Identity" => Some(Activation::Identity),
            "Tanh" => Some(Activation::Tanh),
            _ => None,
        }
    }
}

/// A fully connected layer `y = activation(W x + b)` with `W` stored row-major
/// as `[out_features, in_features]` (the PyTorch `nn.Linear` layout).
#[derive(Debug, Clone)]
pub struct DenseLayer {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    in_features: usize,
    out_features: usize,
    activation: Activation,
}

#[derive(serde::Deserialize)]
struct DenseConfig {
    in_features: usize,
    out_features: usize,
    #[serde(default = "default_true")]
    bias: bool,
    #[serde(default)]
    activation_function: Option<String>,
}

fn default_true() -> bool {
    true
}

impl DenseLayer {
    /// Builds a layer from raw parts.
    ///
    /// Returns [`Error::Shape`] if `weight.len() != out_features * in_features`
    /// or the bias length is not `out_features`.
    pub fn new(
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        in_features: usize,
        out_features: usize,
        activation: Activation,
    ) -> Result<Self> {
        if weight.len() != in_features * out_features {
            return Err(Error::Shape(format!(
                "dense weight has {} values, expected {out_features}x{in_features}",
                weight.len()
            )));
        }
        if let Some(b) = &bias {
            if b.len() != out_features {
                return Err(Error::Shape(format!(
                    "dense bias has {} values, expected {out_features}",
                    b.len()
                )));
            }
        }
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            activation,
        })
    }

    /// Loads `model.safetensors` and, if given, the sibling `config.json`.
    ///
    /// Without a config the layer uses [`Activation::Identity`] and whatever
    /// bias tensor the file contains.
    pub fn load(weights: &Path, config: Option<&Path>) -> Result<Self> {
        let bytes = std::fs::read(weights).map_err(io_err(weights))?;
        let cfg = match config {
            Some(p) => {
                let text = std::fs::read_to_string(p).map_err(io_err(p))?;
                let cfg: DenseConfig =
                    serde_json::from_str(&text).map_err(|e| Error::ModelFile {
                        path: p.to_path_buf(),
                        message: e.to_string(),
                    })?;
                Some(cfg)
            }
            None => None,
        };
        let activation = match cfg.as_ref().and_then(|c| c.activation_function.as_deref()) {
            Some(name) => Activation::from_torch_name(name).ok_or_else(|| Error::ModelFile {
                path: config.map(Path::to_path_buf).unwrap_or_default(),
                message: format!("unsupported activation {name:?}"),
            })?,
            None => Activation::Identity,
        };
        let layer = Self::from_safetensors(&bytes, activation).map_err(|e| match e {
            Error::ModelFile { message, .. } => Error::ModelFile {
                path: weights.to_path_buf(),
                message,
            },
            other => other,
        })?;
        if let Some(cfg) = cfg {
            if cfg.in_features != layer.in_features || cfg.out_features != layer.out_features {
                return Err(Error::Shape(format!(
                    "dense config says {}->{}, weights are {}->{}",
                    cfg.in_features, cfg.out_features, layer.in_features, layer.out_features
                )));
            }
            if cfg.bias != layer.bias.is_some() {
                return Err(Error::Shape(format!(
                    "dense config bias={} but the weights file {} a bias tensor",
                    cfg.bias,
                    if layer.bias.is_some() {
                        "has"
                    } else {
                        "has no"
                    }
                )));
            }
        }
        Ok(layer)
    }

    /// Parses a safetensors buffer holding one 2-D `f32` weight and an
    /// optional 1-D `f32` bias. Tensor names `linear.weight` / `linear.bias`
    /// are preferred; otherwise the first 2-D and 1-D tensors are used.
    pub fn from_safetensors(bytes: &[u8], activation: Activation) -> Result<Self> {
        let bad = |message: String| Error::ModelFile {
            path: PathBuf::from("<safetensors>"),
            message,
        };
        let st = safetensors::SafeTensors::deserialize(bytes).map_err(|e| bad(e.to_string()))?;
        let mut names = st.names();
        // Prefer the canonical names; fall back to rank-based lookup.
        names.sort_by_key(|n| !n.ends_with("weight") && !n.ends_with("bias"));
        let mut weight: Option<(usize, usize, Vec<f32>)> = None;
        let mut bias: Option<Vec<f32>> = None;
        for name in names {
            let view = st.tensor(name).map_err(|e| bad(e.to_string()))?;
            if view.dtype() != safetensors::Dtype::F32 {
                return Err(bad(format!(
                    "tensor {name} is {:?}, expected F32",
                    view.dtype()
                )));
            }
            let floats = crate::embed::from_le_bytes(view.data());
            match view.shape() {
                [o, i] if weight.is_none() => weight = Some((*o, *i, floats)),
                [_] if bias.is_none() => bias = Some(floats),
                _ => {}
            }
        }
        let (out_features, in_features, w) =
            weight.ok_or_else(|| bad("no 2-D weight tensor".into()))?;
        Self::new(w, bias, in_features, out_features, activation)
    }

    /// Applies the layer to one input vector.
    ///
    /// # Panics
    /// If `input.len() != self.in_features()`.
    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        assert_eq!(input.len(), self.in_features, "dense: input length");
        self.weight
            .chunks_exact(self.in_features)
            .enumerate()
            .map(|(o, row)| {
                let mut sum: f32 = row.iter().zip(input).map(|(w, x)| w * x).sum();
                if let Some(b) = &self.bias {
                    sum += b[o];
                }
                match self.activation {
                    Activation::Identity => sum,
                    Activation::Tanh => sum.tanh(),
                }
            })
            .collect()
    }

    /// Input dimension (768 for multilingual-v1).
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    /// Output dimension (512 for multilingual-v1).
    pub fn out_features(&self) -> usize {
        self.out_features
    }

    /// Activation applied after the affine map.
    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Whether the layer adds a bias.
    pub fn has_bias(&self) -> bool {
        self.bias.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st_bytes(tensors: &[(&str, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, s, d)| (n.to_string(), s.clone(), crate::embed::to_le_bytes(d)))
            .collect();
        let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = owned
            .iter()
            .map(|(n, s, d)| {
                (
                    n.clone(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), d)
                        .unwrap(),
                )
            })
            .collect();
        safetensors::serialize(views, None).unwrap()
    }

    #[test]
    fn forward_identity_with_bias() {
        // W = [[1, 2], [3, 4], [0, -1]], b = [0.5, 0, 1]
        let l = DenseLayer::new(
            vec![1.0, 2.0, 3.0, 4.0, 0.0, -1.0],
            Some(vec![0.5, 0.0, 1.0]),
            2,
            3,
            Activation::Identity,
        )
        .unwrap();
        assert_eq!(l.forward(&[1.0, 1.0]), vec![3.5, 7.0, 0.0]);
    }

    #[test]
    fn forward_tanh_without_bias() {
        let l = DenseLayer::new(vec![1.0, -1.0], None, 1, 2, Activation::Tanh).unwrap();
        let y = l.forward(&[0.5]);
        assert!((y[0] - 0.5f32.tanh()).abs() < 1e-7);
        assert!((y[1] + 0.5f32.tanh()).abs() < 1e-7);
    }

    #[test]
    fn new_rejects_wrong_sizes() {
        assert!(DenseLayer::new(vec![0.0; 5], None, 2, 3, Activation::Identity).is_err());
        assert!(
            DenseLayer::new(vec![0.0; 6], Some(vec![0.0; 2]), 2, 3, Activation::Identity).is_err()
        );
    }

    #[test]
    fn activation_names_from_sentence_transformers() {
        assert_eq!(
            Activation::from_torch_name("torch.nn.modules.linear.Identity"),
            Some(Activation::Identity)
        );
        assert_eq!(
            Activation::from_torch_name("torch.nn.modules.activation.Tanh"),
            Some(Activation::Tanh)
        );
        assert_eq!(
            Activation::from_torch_name("torch.nn.modules.activation.ReLU"),
            None
        );
    }

    #[test]
    fn reads_weight_only_safetensors() {
        // Same layout as multilingual-v1: a single `linear.weight`, no bias.
        let bytes = st_bytes(&[("linear.weight", vec![2, 3], vec![1., 0., 0., 0., 1., 0.])]);
        let l = DenseLayer::from_safetensors(&bytes, Activation::Identity).unwrap();
        assert_eq!((l.in_features(), l.out_features()), (3, 2));
        assert!(!l.has_bias());
        assert_eq!(l.forward(&[7.0, 8.0, 9.0]), vec![7.0, 8.0]);
    }

    #[test]
    fn reads_weight_and_bias_safetensors() {
        let bytes = st_bytes(&[
            ("linear.bias", vec![1], vec![10.0]),
            ("linear.weight", vec![1, 2], vec![1.0, 1.0]),
        ]);
        let l = DenseLayer::from_safetensors(&bytes, Activation::Identity).unwrap();
        assert!(l.has_bias());
        assert_eq!(l.forward(&[1.0, 2.0]), vec![13.0]);
    }

    #[test]
    fn load_checks_config() {
        let dir = std::env::temp_dir().join(format!("cmo-dense-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let w = dir.join("model.safetensors");
        std::fs::write(
            &w,
            st_bytes(&[("linear.weight", vec![2, 2], vec![1., 2., 3., 4.])]),
        )
        .unwrap();

        let ok = dir.join("ok.json");
        std::fs::write(
            &ok,
            r#"{"in_features": 2, "out_features": 2, "bias": false,
                "activation_function": "torch.nn.modules.activation.Tanh"}"#,
        )
        .unwrap();
        let l = DenseLayer::load(&w, Some(&ok)).unwrap();
        assert_eq!(l.activation(), Activation::Tanh);

        let wrong_bias = dir.join("bias.json");
        std::fs::write(
            &wrong_bias,
            r#"{"in_features": 2, "out_features": 2, "bias": true}"#,
        )
        .unwrap();
        assert!(DenseLayer::load(&w, Some(&wrong_bias)).is_err());

        let l = DenseLayer::load(&w, None).unwrap();
        assert_eq!(l.activation(), Activation::Identity);
        std::fs::remove_dir_all(&dir).ok();
    }
}
