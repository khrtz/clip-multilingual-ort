<h1 align="center">clip-multilingual-ort</h1>

<h3 align="center">Search images with sentences in Japanese, English and 50+ other languages: multilingual CLIP on Rust and ONNX Runtime alone.</h3>

<p align="center">
  <a href="README.md">日本語</a> ・ English
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-257de0?style=flat-square">
  <img alt="Rust 1.92 or later" src="https://img.shields.io/badge/Rust-%E2%89%A5%201.92-257de0?style=flat-square">
  <img alt="ONNX Runtime 1.31" src="https://img.shields.io/badge/ONNX%20Runtime-1.31-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="Three Japanese queries and the top 3 of 24 photos for each: a bicycle in the snow, a building lit up at night and a dog resting near the sea each come first" width="900">
</p>

<p align="center"><sub>The figure shows real results from <code>examples/evaluate.rs</code> (24 CC0 / public-domain photos from Wikimedia Commons).</sub></p>

---

Images and texts are embedded into the same 512-dimensional space and ranked by cosine similarity.

- Image tower: OpenAI CLIP ViT-B/32 (ONNX export by Xenova)
- Text tower: `sentence-transformers/clip-ViT-B-32-multilingual-v1`, a multilingual DistilBERT distilled into CLIP's text space; it covers 50+ languages including Japanese

The ONNX export of the text model contains only the transformer. **This crate computes the remaining mean pooling and the 768→512 Dense layer in Rust**, so neither Python nor PyTorch is needed at run time.

It also includes automatic tagging with WD-Tagger v3 (feature `tagger`) and near-duplicate grouping with a perceptual hash (feature `phash`).

## What it solves

| Approach | Search with Japanese sentences | Needs at run time | Where the images go |
| --- | --- | --- | --- |
| sentence-transformers (Python) | yes | Python and PyTorch | stays local |
| English CLIP on ONNX | no (English-only text tower) | ONNX Runtime | stays local |
| Cloud embedding API | yes | network and an API key | a remote server |
| **this crate** | **yes** | **ONNX Runtime only** | **stays local** |

It is meant for desktop apps and CLIs that need on-device, multilingual image search.

## Installation

Not published on crates.io; depend on the git repository.

```toml
[dependencies]
clip-multilingual-ort = { git = "https://github.com/khrtz/clip-multilingual-ort" }
```

| feature | default | what it adds |
| --- | --- | --- |
| `download-binaries` | on | `ort` downloads ONNX Runtime at build time and links it |
| `load-dynamic` | off | load ONNX Runtime (`onnxruntime.dll` / `.so` / `.dylib`) at run time; pass its path to `runtime::init_from` |
| `download` | on | the `download` module: fetch models (and ONNX Runtime) over HTTPS |
| `tagger` | off | WD-Tagger v3 automatic tags |
| `phash` | off | 64-bit perceptual hash and duplicate groups; uses no model and no ONNX Runtime |

To ship ONNX Runtime with your app, use `default-features = false, features = ["load-dynamic", "download"]` and fetch the official release (Windows x64 / arm64, Linux x64 / aarch64, macOS arm64) with `download::fetch_onnxruntime`.

Models are downloaded on first use and are not part of the repository.

| File | Size |
| --- | --- |
| image tower `vision_model.onnx` | 352 MB |
| text tower `onnx/model.onnx` | 539 MB |
| `tokenizer.json`, `2_Dense/model.safetensors`, `2_Dense/config.json` | 3.5 MB together |
| (`tagger`) WD-Tagger v3 `model.onnx` and `selected_tags.csv` | 379 MB |

The URLs are pinned to Hugging Face commits (`download::CLIP_TEXT_REVISION` and so on). For a mirror, use `ClipUrls::with_base("https://...")`.

## Usage

```rust
use clip_multilingual_ort::{download, image, search, ClipModel};

fn main() -> clip_multilingual_ort::Result<()> {
    // Downloads about 890 MB the first time; later runs use the cache.
    let paths = download::fetch_clip("models/clip", &Default::default(), |_, _, _| {})?;
    let mut model = ClipModel::load(&paths)?;

    let mut index = Vec::new();
    for path in ["photos/a.jpg", "photos/b.jpg"] {
        index.push((path, model.encode_image(&image::open(path)?)?));
    }

    let query = model.encode_text("海の近くで休んでいる犬")?; // "a dog resting near the sea"
    for hit in search::top_k(&query, index.iter().map(|(k, v)| (*k, v.as_slice())), 5) {
        println!("{:.3} {}", hit.score, hit.key);
    }
    Ok(())
}
```

Embeddings are L2-normalized, so cosine similarity is the dot product. To store them in a database, `embed::to_le_bytes` / `embed::from_le_bytes` turn a vector into a 2048-byte BLOB and back.

### examples

A CLI that indexes a folder and searches it with sentences:

```bash
cargo run --release --example search -- photos "海辺の犬" "雪の中の自転車" "a cat" -k 3 --models models
```

Actual output on the 24 CC0 photos (the queries mean "a dog at the seaside" and "a bicycle in the snow"):

```
model loaded in 2.05s
indexed 24 images in 1.32s (54.9 ms/image, decode included)

海辺の犬  (text encode 8.5ms)
  0.290  dog_2.jpg
  0.254  beach_2.jpg
  0.246  beach_1.jpg

雪の中の自転車  (text encode 9.7ms)
  0.342  bicycle_1.jpg
  0.328  bicycle_2.jpg
  0.222  mountain_1.jpg

a cat  (text encode 7.7ms)
  0.278  cat_1.jpg
  0.269  cat_2.jpg
  0.215  bird_1.jpg
```

A CLI that groups near-duplicates (no model needed). Run on the same 24 photos plus a JPEG re-encode, a half-size copy and a 4% crop:

```bash
cargo run --release --example dedup --features phash -- photos
```

```
27 images, 2 groups of near-duplicates (threshold 8 bits)

group 1:
   0 bits  dog_2.jpg
   0 bits  dog_2_half.jpg
   0 bits  dog_2_q30.jpg

group 2:
   0 bits  forest_1.jpg
   4 bits  forest_1_crop.jpg
```

There are also `tag` (prints WD-Tagger v3 tags) and `evaluate` (produces every measurement below).

## API overview

| Item | Purpose |
| --- | --- |
| `ClipModel::load(&ClipPaths)` | loads the four files; the text inputs (`input_ids`, `attention_mask`, `token_type_ids`) and the image output (`image_embeds`) are found by name in the graph |
| `ClipModel::encode_image(&DynamicImage)` / `encode_images(&[..])` | 512-d unit vector; the latter runs one batched inference |
| `ClipModel::encode_text(&str)` | 512-d unit vector |
| `dense::DenseLayer` | sentence-transformers `Dense`, read from safetensors and `config.json`; computes `activation(Wx + b)` |
| `embed::{mean_pool, l2_normalize, cosine}` | masked mean, normalization, dot product |
| `search::top_k(query, items, k)` | brute-force top k; `O(n log k)` time, `O(k)` memory |
| `download::{fetch_clip, fetch_tagger, fetch_onnxruntime}` | download into a cache directory; existing files are skipped |
| `runtime::{init_from, SessionOptions}` | ONNX Runtime loading for `load-dynamic`, thread count |
| `tagger::Tagger` | WD-Tagger v3, filtered by `Thresholds` (general 0.35 / character 0.85 / rating dropped) |
| `phash::{phash, hamming, cluster_duplicates}` | 64-bit hash, bit difference, single-link groups |

`ClipModel` methods take `&mut self` because ONNX Runtime sessions must not run concurrently; create one `ClipModel` per thread for parallel work.

## Pipeline

<p align="center"><img src="docs/images/pipeline.png" alt="Text tower: tokenizer, DistilBERT (ONNX), mean pooling, Dense 768→512, L2 normalize. Image tower: preprocess, CLIP ViT-B/32 (ONNX), L2 normalize. Then cosine and top_k" width="900"></p>

Text tower:

1. Tokenize with `tokenizer.json`, truncated at 128 tokens (the model's `max_seq_length`). Texts are encoded one at a time, so no padding is added.
2. DistilBERT (ONNX) produces 768 values per token.
3. Average only the positions where `attention_mask` is 1 (sentence-transformers `pooling_mode_mean_tokens`).
4. Multiply by the `2_Dense` weight `W` (512×768). This model's `config.json` says `"bias": false` and `"activation_function": "torch.nn.modules.linear.Identity"`, so there is no activation.
5. Normalize to unit length.

Image tower: resize the short side to 224 (bicubic), center-crop 224×224, normalize with CLIP's mean and standard deviation, run the ONNX model.

<p align="center"><img src="docs/images/phash.png" alt="pHash steps (photo, 32×32 grayscale, lowest 8×8 DCT coefficients, 63 bits against the median), how single-link grouping works, and the Hamming distances measured per type of edit" width="900"></p>

The perceptual hash runs a DCT-II on a 32×32 grayscale image, takes the lowest 8×8 frequencies without the DC term, and turns each of the 63 coefficients into one bit by comparing it with their median. The distance between two images is the number of differing bits (Hamming distance). `cluster_duplicates` treats every pair within the threshold as an edge and returns the connected groups (single-link). Along a chain, the two ends can be further apart than the threshold and still share a group (A and C in the figure).

## Measurements

All numbers come from one run of `examples/evaluate.rs`, saved in `docs/data/eval.json`. `scripts/make_figures.py` draws the figures from that JSON.

```bash
python scripts/fetch_samples.py samples
cargo run --release --example evaluate --features phash -- samples docs/data/eval.json --teacher models/teacher
CJK_FONT_DIR=fonts python scripts/make_figures.py samples
```

`--teacher` is a directory holding `onnx/text_model.onnx` and `tokenizer.json` of `Xenova/clip-vit-base-patch32`, used for the teacher comparison (skipped when omitted).

**Conditions**: 24 CC0 / public-domain photos from Wikimedia Commons (12 topics × 2 photos, 640 px wide thumbnails, fetched by `scripts/fetch_samples.py`). AMD Ryzen 9 5900X (12 cores), Windows 11, `--release`, ONNX Runtime 1.31 CPU execution, default session options. **24 photos is a very small set: the accuracy below checks that the pipeline works and gives sensible results; it is not an evaluation of the model's accuracy.**

### Retrieval

For each topic, one Japanese and one English query (e.g. 「器に入った麺料理」 / "a bowl of noodles") were searched against the 24 photos.

| Queries | top hit from the topic | topic photos in the top 2 (of 24) |
| --- | --- | --- |
| 12 Japanese | 11 / 12 | 22 / 24 |
| 12 English | 12 / 12 | 24 / 24 |
| reference: 12 English with the original CLIP text tower | 12 / 12 | 24 / 24 |

The two Japanese misses: for 「夜の街並み」 ("a city at night") the top hit was a photo of someone cycling through a snowy city at night (topic "bicycle"), and for 「雪山の風景」 ("a snowy mountain landscape") the second hit was a bicycle in the snow. Neither is wrong about the photo's content.

Comparing the query vectors directly, for 10 of the 12 Japanese queries the closest English query was the one on the same topic.

### Dense activation

<p align="center"><img src="docs/images/teacher.png" alt="For 12 English queries, cosine between the multilingual model's vector and the original CLIP text tower's vector: mean 0.974 with an identity Dense layer, mean 0.758 with tanh" width="900"></p>

The multilingual model was trained to reproduce the output of CLIP's own text tower (the teacher). For the same English sentence, the cosine to the teacher's vector is 0.974 on average with the Dense layer as `config.json` specifies (identity) and 0.758 with tanh.

### Speed

| Step | Time |
| --- | --- |
| load both models | 2.7 s |
| embed one image (one at a time) | 59 ms |
| embed one image (batches of 8) | 37 ms |
| embed one sentence | 12 ms |
| `top_k` (k = 10), 10,000 items | 5.8 ms |
| `top_k` (k = 10), 100,000 items | 67 ms |

Image times start from decoded images (the `search` example's 54.9 ms/image includes decoding).

### pHash

| Edit | median distance | max | ≤ 8 bits |
| --- | --- | --- | --- |
| JPEG re-encode at quality 30 | 0 | 2 | 24 / 24 |
| resize to 50% | 0 | 0 | 24 / 24 |
| brightness +20% | 0 | 4 | 24 / 24 |
| crop 5% from each side | 9 | 16 | 12 / 24 |
| crop 10% from each side | 18 | 26 | 0 / 24 |
| white box over 10% of the area, in a corner | 16 | 24 | 3 / 24 |
| horizontal flip | 30 | 36 | 0 / 24 |
| rotate 90° | 30 | 42 | 0 / 24 |
| different photos (276 pairs) | 32 | — | 0 / 276 (min 18) |

Re-encoding, resizing and brightness changes are always grouped, and different photos were at least 18 bits apart. Even a 5% crop is grouped only half of the time. With a threshold of 12, 19 / 24 of the 5% crops are grouped and, on these 24 photos, no different photos are merged; with more photos the chance of merging different photos grows (not measured here). The default stays at 8, the value of the original implementation.

## Design notes and what was dropped

- **The Dense activation is read from `config.json`.** The code this crate was extracted from hard-coded `tanh(Wx + b)` and required a bias. This model's weights have no bias, so that code failed to load the projection at all. tanh is the sentence-transformers default for `Dense`, but this model's config says identity; the comparison with the teacher above (0.974 vs 0.758) confirms identity. On the 24-photo retrieval test tanh did not lose accuracy (12 / 12 Japanese, 12 / 12 English): a small test set does not show the difference.
- **No padding.** The original padded every query to 128 tokens. With a masked mean the result is the same (unit test `mean_pool_matches_padding_free_mean`), so only the real tokens are run.
- **Truncation at 128 tokens is left to the tokenizer.** The original cut the id list directly, which dropped the final `[SEP]` of long texts.
- **The image output is chosen by name.** The original took "the first 512 values of the first output". This crate picks `image_embeds` and stops unless its shape is `[N, 512]`.
- **No OS-specific ONNX Runtime download.** The original only handled the Windows zip. `download-binaries` and `load-dynamic` are features, and the `load-dynamic` fetcher covers the official Windows, Linux and macOS (arm64) releases.
- **Brute-force search.** 100,000 vectors of 512 dimensions take 67 ms, so no index structure is needed for a personal collection.
- **pHash is a `u64`.** The original used `i64` for its database. The bit layout is unchanged, so `as i64` / `as u64` converts between them. The original comment claimed that every pair in a group is within the threshold, which single-link does not guarantee; the documentation now says so.
- **WD-Tagger thresholds (general 0.35, character 0.85) are the defaults of the model author's demo** (Hugging Face Space `SmilingWolf/wd-tagger`). They were not re-tuned for this crate.

## Limitations and known issues

- Retrieval was evaluated on 24 photos and 24 queries only; accuracy on a large benchmark was not measured.
- There is no numeric comparison with the Python sentence-transformers output. Correctness is checked indirectly, through agreement with the teacher (the original CLIP) and between Japanese and English results.
- Short katakana food names and the like can miss: searching 「ラーメン」 ("ramen") did not put either noodle photo in the top 3 (「器に入った麺料理」, "noodles in a bowl", ranks them first and second).
- pHash does not group crops of 10% or more, flips or rotations.
- The text ONNX is 539 MB in fp32. The same repository has quantized variants (`model_qint8_*.onnx` and others) that the input-name detection should load, but they were not tested.
- `fetch_onnxruntime` has no release for macOS x86_64 (`download-binaries` works there).
- Do not run two downloads into the same directory at once (they write the same `.part` files).
- OpenAI's CLIP model card puts untested deployment out of scope ("Any deployed use case of the model ... is currently out of scope"). Test it for your use case before shipping it in a product.

## License

The code is MIT ([LICENSE](LICENSE)).

### Models

| Model | Used for | License |
| --- | --- | --- |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) (ONNX export [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32)) | image tower | MIT ([openai/CLIP](https://github.com/openai/CLIP); the ONNX export's card is MIT too). The model card restricts uses (see above) |
| [sentence-transformers/clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) | text tower | Apache-2.0 |
| [SmilingWolf/wd-vit-tagger-v3](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3) | `tagger` | Apache-2.0. Trained on Danbooru images; the tag vocabulary is Danbooru's |

No model weights are included in this repository; the `download` module fetches them from Hugging Face.

### Dependencies

| crate | License |
| --- | --- |
| ort / ort-sys | MIT OR Apache-2.0 |
| ONNX Runtime (fetched by ort or by `fetch_onnxruntime`) | MIT |
| tokenizers | Apache-2.0 |
| onig / onig_sys (regex for tokenizers) | MIT |
| safetensors | Apache-2.0 |
| image, serde, serde_json, thiserror, ureq, tar, flate2 | MIT OR Apache-2.0 |
| zip | MIT |
| csv | Unlicense OR MIT |

### Photos in the figures

24 CC0 or public-domain photos from Wikimedia Commons, not included in the repository. `scripts/fetch_samples.py` downloads them, checking each licence through the Commons API, and writes source, author and licence to `credits.tsv`. Sources and licences of the photos shown in the figures are in [docs/images/photo-credits.tsv](docs/images/photo-credits.tsv).
