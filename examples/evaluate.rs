//! Measurements behind the README numbers and figures.
//!
//! ```text
//! python scripts/fetch_samples.py samples          # 24 CC0 photos, 12 topics
//! cargo run --release --example evaluate --features phash -- samples docs/data/eval.json \
//!     [--models DIR] [--teacher DIR]
//! ```
//!
//! `--teacher DIR` holds `onnx/text_model.onnx` (saved as `text_model.onnx`) and
//! `tokenizer.json` of `Xenova/clip-vit-base-patch32`, the original CLIP text
//! tower. Without it the teacher comparison is skipped.
//!
//! Writes one JSON file with:
//! - retrieval: for each topic, one Japanese and one English query; whether
//!   the top hit is from the topic and how many of the topic's two photos are
//!   in the top 2. Run twice: with the Dense activation from the model's
//!   config (identity) and with tanh, the sentence-transformers default.
//! - cross_lingual: cosine between the Japanese and English query of the
//!   same topic, and between different topics.
//! - timing: model load, image encode (batch 1 and 8), text encode, top_k.
//! - phash: Hamming distance from each photo to edited copies of itself, and
//!   between different photos.
//! - hero: top 3 photos for a few Japanese queries (for the README figure).

use clip_multilingual_ort::dense::{Activation, DenseLayer};
use clip_multilingual_ort::{download, embed, image, phash, search, ClipModel};
use image::{imageops::FilterType, DynamicImage};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

const QUERIES: &[(&str, &str, &str)] = &[
    ("dog", "犬の写真", "a photo of a dog"),
    ("cat", "猫の写真", "a photo of a cat"),
    ("beach", "海辺の砂浜", "a sandy beach by the sea"),
    ("mountain", "雪山の風景", "a snowy mountain landscape"),
    ("city_night", "夜の街並み", "a city at night"),
    ("train", "電車の写真", "a photo of a train"),
    ("bicycle", "自転車の写真", "a photo of a bicycle"),
    ("flower", "花のクローズアップ", "a close-up of a flower"),
    ("food", "器に入った麺料理", "a bowl of noodles"),
    ("car", "車の写真", "a photo of a car"),
    ("forest", "森の中の小道", "a path through a forest"),
    ("bird", "枝にとまる鳥", "a bird on a branch"),
];

const HERO_QUERIES: &[&str] = &[
    "雪の中に停めてある自転車",
    "夜にライトアップされた建物",
    "海の近くで休んでいる犬",
];

fn topic_of(p: &Path) -> String {
    let stem = p.file_stem().unwrap().to_string_lossy();
    stem.rsplit_once('_')
        .map(|(t, _)| t.to_string())
        .unwrap_or_default()
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn retrieval(query_vecs: &[(String, String, Vec<f32>)], index: &[(PathBuf, Vec<f32>)]) -> Value {
    let mut rows = Vec::new();
    let mut top1 = BTreeMap::<String, usize>::new();
    let mut r2 = BTreeMap::<String, usize>::new();
    for (topic, lang, q) in query_vecs {
        let hits = search::top_k(q, index.iter().map(|(p, v)| (p, v.as_slice())), 3);
        let hit1 = topic_of(hits[0].key) == *topic;
        let in2 = hits[..2]
            .iter()
            .filter(|h| topic_of(h.key) == *topic)
            .count();
        *top1.entry(lang.clone()).or_default() += hit1 as usize;
        *r2.entry(lang.clone()).or_default() += in2;
        rows.push(json!({
            "topic": topic, "lang": lang, "top1_correct": hit1, "relevant_in_top2": in2,
            "top3": hits.iter().map(|h| json!({
                "file": h.key.file_name().unwrap().to_string_lossy(), "score": h.score
            })).collect::<Vec<_>>(),
        }));
    }
    json!({ "top1_correct": top1, "relevant_in_top2": r2, "queries_per_lang": QUERIES.len(), "rows": rows })
}

fn edits(img: &DynamicImage) -> Vec<(&'static str, DynamicImage)> {
    let (w, h) = (img.width(), img.height());
    let crop = |f: f32| {
        let (dx, dy) = ((w as f32 * f) as u32, (h as f32 * f) as u32);
        img.crop_imm(dx, dy, w - 2 * dx, h - 2 * dy)
    };
    let jpeg = |q: u8| {
        let mut buf = Vec::new();
        let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, q);
        img.to_rgb8().write_with_encoder(enc).unwrap();
        image::load_from_memory(&buf).unwrap()
    };
    let mut bright = img.to_rgb8();
    for p in bright.pixels_mut() {
        for c in p.0.iter_mut() {
            *c = (*c as f32 * 1.2).min(255.0) as u8;
        }
    }
    let mut stamp = img.to_rgb8();
    // Opaque box over 10% of the area in a corner (like a watermark or caption).
    let (bw, bh) = ((w as f32 * 0.32) as u32, (h as f32 * 0.32) as u32);
    for y in h - bh..h {
        for x in w - bw..w {
            stamp.put_pixel(x, y, image::Rgb([255, 255, 255]));
        }
    }
    vec![
        ("jpeg_q30", jpeg(30)),
        (
            "resize_50",
            img.resize_exact(w / 2, h / 2, FilterType::Triangle),
        ),
        ("brightness_+20%", DynamicImage::ImageRgb8(bright)),
        ("crop_5%", crop(0.05)),
        ("crop_10%", crop(0.10)),
        ("corner_box_10%", DynamicImage::ImageRgb8(stamp)),
        ("flip_horizontal", img.fliph()),
        ("rotate_90", img.rotate90()),
    ]
}

fn main() -> clip_multilingual_ort::Result<()> {
    let mut args = std::env::args().skip(1);
    let samples = PathBuf::from(args.next().expect("samples dir"));
    let out = PathBuf::from(args.next().expect("output json"));
    let mut models = PathBuf::from("models");
    let mut teacher_dir: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        if a == "--models" {
            models = args.next().expect("--models <dir>").into();
        } else if a == "--teacher" {
            teacher_dir = Some(args.next().expect("--teacher <dir>").into());
        }
    }

    #[cfg(feature = "load-dynamic")]
    {
        let lib = download::fetch_onnxruntime(&models, |_, _, _| {})?;
        clip_multilingual_ort::runtime::init_from(lib)?;
    }
    let paths = download::fetch_clip(models.join("clip"), &Default::default(), |_, _, _| {})?;

    let t = Instant::now();
    let mut model = ClipModel::load(&paths)?;
    let load_ms = ms(t.elapsed());

    let mut files: Vec<PathBuf> = std::fs::read_dir(&samples)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "jpg"))
        .collect();
    files.sort();
    let imgs: Vec<DynamicImage> = files.iter().map(|f| image::open(f).unwrap()).collect();

    // Warm-up run, then timed passes.
    model.encode_image(&imgs[0])?;
    let t = Instant::now();
    let mut index = Vec::new();
    for (f, img) in files.iter().zip(&imgs) {
        index.push((f.clone(), model.encode_image(img)?));
    }
    let img_b1 = ms(t.elapsed()) / imgs.len() as f64;
    let t = Instant::now();
    for chunk in imgs.chunks(8) {
        model.encode_images(chunk)?;
    }
    let img_b8 = ms(t.elapsed()) / imgs.len() as f64;

    // Text: identity (from config) vs tanh (sentence-transformers default).
    let tanh = DenseLayer::from_safetensors(
        &std::fs::read(&paths.dense_weights).unwrap(),
        Activation::Tanh,
    )?;
    let mut q_identity = Vec::new();
    let mut q_tanh = Vec::new();
    let t = Instant::now();
    let mut n_text = 0;
    for (topic, ja, en) in QUERIES {
        for (lang, text) in [("ja", ja), ("en", en)] {
            q_identity.push((
                topic.to_string(),
                lang.to_string(),
                model.encode_text(text)?,
            ));
            n_text += 1;
        }
    }
    let text_ms = ms(t.elapsed()) / n_text as f64;
    for (topic, ja, en) in QUERIES {
        for (lang, text) in [("ja", ja), ("en", en)] {
            let mut v = tanh.forward(&model.encode_text_unprojected(text)?);
            embed::l2_normalize(&mut v);
            q_tanh.push((topic.to_string(), lang.to_string(), v));
        }
    }

    // Cross-lingual agreement.
    let mut same = Vec::new();
    let mut diff = Vec::new();
    for a in q_identity.iter().filter(|q| q.1 == "ja") {
        for b in q_identity.iter().filter(|q| q.1 == "en") {
            let c = embed::cosine(&a.2, &b.2);
            if a.0 == b.0 {
                same.push(c)
            } else {
                diff.push(c)
            }
        }
    }

    // For each Japanese query, is the closest English query the same topic?
    let mut ja_en_nearest = 0;
    for a in q_identity.iter().filter(|q| q.1 == "ja") {
        let best = q_identity
            .iter()
            .filter(|q| q.1 == "en")
            .max_by(|x, y| embed::cosine(&a.2, &x.2).total_cmp(&embed::cosine(&a.2, &y.2)))
            .unwrap();
        ja_en_nearest += (best.0 == a.0) as usize;
    }
    // How far apart the identity and tanh variants of the same query are.
    let id_vs_tanh: Vec<f32> = q_identity
        .iter()
        .zip(&q_tanh)
        .map(|(a, b)| embed::cosine(&a.2, &b.2))
        .collect();

    // Optional: compare with the teacher, OpenAI CLIP's own text encoder
    // (Xenova/clip-vit-base-patch32 onnx/text_model.onnx + tokenizer.json).
    // The multilingual model was distilled to reproduce it, so the correct
    // pipeline should be the one closest to it on English text.
    let teacher = match &teacher_dir {
        Some(dir) => Some(teacher_compare(dir, &q_identity, &q_tanh, &index)?),
        None => None,
    };

    // top_k over random unit vectors.
    let mut seed = 7u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let mut topk_ms = BTreeMap::new();
    for n in [10_000usize, 100_000] {
        let store: Vec<Vec<f32>> = (0..n)
            .map(|_| {
                let mut v: Vec<f32> = (0..512).map(|_| rnd()).collect();
                embed::l2_normalize(&mut v);
                v
            })
            .collect();
        let q = &q_identity[0].2;
        let t = Instant::now();
        let reps = 5;
        for _ in 0..reps {
            std::hint::black_box(search::top_k(
                q,
                store.iter().enumerate().map(|(i, v)| (i, v.as_slice())),
                10,
            ));
        }
        topk_ms.insert(n.to_string(), ms(t.elapsed()) / reps as f64);
    }

    // Hero queries.
    let mut hero = Vec::new();
    for q in HERO_QUERIES {
        let v = model.encode_text(q)?;
        let hits = search::top_k(&v, index.iter().map(|(p, v)| (p, v.as_slice())), 3);
        hero.push(json!({
            "query": q,
            "hits": hits.iter().map(|h| json!({
                "file": h.key.file_name().unwrap().to_string_lossy(), "score": h.score
            })).collect::<Vec<_>>(),
        }));
    }

    // pHash.
    let mut edit_dist = BTreeMap::<&str, Vec<u32>>::new();
    let mut hashes = Vec::new();
    for img in &imgs {
        let h = phash::phash(img);
        hashes.push(h);
        for (name, e) in edits(img) {
            edit_dist
                .entry(name)
                .or_default()
                .push(phash::hamming(h, phash::phash(&e)));
        }
    }
    let mut unrelated = Vec::new();
    for i in 0..hashes.len() {
        for j in i + 1..hashes.len() {
            unrelated.push(phash::hamming(hashes[i], hashes[j]));
        }
    }

    let result = json!({
        "conditions": {
            "images": imgs.len(),
            "topics": QUERIES.len(),
            "image_source": "Wikimedia Commons, CC0 / public domain, 640 px thumbnails (scripts/fetch_samples.py)",
            "build": "cargo --release, CPU execution provider, default session options",
        },
        "retrieval_identity": retrieval(&q_identity, &index),
        "retrieval_tanh": retrieval(&q_tanh, &index),
        "cross_lingual": {
            "same_topic": same, "different_topic": diff,
            "ja_nearest_en_is_same_topic": ja_en_nearest,
        },
        "identity_vs_tanh_cosine": id_vs_tanh,
        "timing_ms": {
            "model_load": load_ms,
            "image_encode_batch1_per_image": img_b1,
            "image_encode_batch8_per_image": img_b8,
            "text_encode_per_query": text_ms,
            "top_k_10": topk_ms,
        },
        "hero": hero,
        "teacher": teacher,
        "phash": { "edits": edit_dist, "unrelated_pairs": unrelated, "default_threshold": phash::DEFAULT_THRESHOLD },
    });
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&out, serde_json::to_string_pretty(&result).unwrap()).unwrap();
    eprintln!("wrote {}", out.display());
    Ok(())
}

fn teacher_compare(
    dir: &Path,
    q_identity: &[(String, String, Vec<f32>)],
    q_tanh: &[(String, String, Vec<f32>)],
    index: &[(PathBuf, Vec<f32>)],
) -> clip_multilingual_ort::Result<Value> {
    use ort::session::{Session, SessionInputValue};
    use ort::value::Tensor;
    use std::borrow::Cow;
    let env = clip_multilingual_ort::runtime::environment()?;
    let mut sess = Session::builder(&env)?.commit_from_file(dir.join("text_model.onnx"))?;
    let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let names: Vec<String> = sess.inputs().iter().map(|i| i.name().to_string()).collect();
    let out_name = sess
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .find(|n| n == "text_embeds")
        .expect("teacher has text_embeds");
    let mut encode = |text: &str| -> clip_multilingual_ort::Result<Vec<f32>> {
        let enc = tok.encode(text, true).unwrap();
        let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
        let n = ids.len() as i64;
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = Vec::new();
        for name in &names {
            let v = if name.contains("mask") {
                vec![1i64; ids.len()]
            } else {
                ids.clone()
            };
            let t = Tensor::from_array((vec![1i64, n], v))?;
            inputs.push((
                Cow::Owned(name.clone()),
                SessionInputValue::from(t.into_dyn()),
            ));
        }
        let out = sess.run(inputs)?;
        let (_, data) = out[out_name.as_str()].try_extract_tensor::<f32>()?;
        let mut v = data.to_vec();
        embed::l2_normalize(&mut v);
        Ok(v)
    };
    let mut rows = Vec::new();
    let mut q_teacher = Vec::new();
    for (topic, _, en) in QUERIES {
        let t = encode(en)?;
        let id = &q_identity
            .iter()
            .find(|q| q.0 == *topic && q.1 == "en")
            .unwrap()
            .2;
        let th = &q_tanh
            .iter()
            .find(|q| q.0 == *topic && q.1 == "en")
            .unwrap()
            .2;
        rows.push(json!({
            "text": en,
            "cos_identity": embed::cosine(&t, id),
            "cos_tanh": embed::cosine(&t, th),
        }));
        q_teacher.push((topic.to_string(), "en".to_string(), t));
    }
    Ok(json!({ "rows": rows, "retrieval_teacher_en": retrieval(&q_teacher, index) }))
}
