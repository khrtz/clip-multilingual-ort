//! Index a folder of images and search it with sentences in any language.
//!
//! ```text
//! cargo run --release --example search -- <image_dir> "海辺の犬" "a red car" [-k 5]
//!     [--models DIR]   model cache (default: ./models)
//!     [--index FILE]   reuse / save embeddings between runs
//! ```

use clip_multilingual_ort::{download, embed, image, search, ClipModel};
use std::path::{Path, PathBuf};
use std::time::Instant;

struct Args {
    dir: PathBuf,
    queries: Vec<String>,
    k: usize,
    models: PathBuf,
    index: Option<PathBuf>,
}

fn parse_args() -> Args {
    let mut it = std::env::args().skip(1);
    let mut pos = Vec::new();
    let mut k = 5;
    let mut models = PathBuf::from("models");
    let mut index = None;
    while let Some(a) = it.next() {
        match a.as_str() {
            "-k" => k = it.next().and_then(|v| v.parse().ok()).expect("-k <number>"),
            "--models" => models = it.next().expect("--models <dir>").into(),
            "--index" => index = Some(it.next().expect("--index <file>").into()),
            _ => pos.push(a),
        }
    }
    if pos.len() < 2 {
        eprintln!("usage: search <image_dir> <query>... [-k N] [--models DIR] [--index FILE]");
        std::process::exit(2);
    }
    Args {
        dir: pos.remove(0).into(),
        queries: pos,
        k,
        models,
        index,
    }
}

fn list_images(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("read image dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .map(|e| {
                    matches!(
                        e.to_ascii_lowercase().as_str(),
                        "jpg" | "jpeg" | "png" | "webp" | "gif" | "bmp"
                    )
                })
                .unwrap_or(false)
        })
        .collect();
    out.sort();
    out
}

/// Index file: per line `<path>\t<512 floats as hex little-endian bytes>`.
fn load_index(path: &Path) -> Option<Vec<(PathBuf, Vec<f32>)>> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines()
        .map(|l| {
            let (p, hex) = l.split_once('\t')?;
            let bytes: Option<Vec<u8>> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
                .collect();
            Some((PathBuf::from(p), embed::from_le_bytes(&bytes?)))
        })
        .collect()
}

fn save_index(path: &Path, items: &[(PathBuf, Vec<f32>)]) {
    let mut s = String::new();
    for (p, v) in items {
        s.push_str(&p.to_string_lossy());
        s.push('\t');
        for b in embed::to_le_bytes(v) {
            s.push_str(&format!("{b:02x}"));
        }
        s.push('\n');
    }
    std::fs::write(path, s).expect("write index");
}

fn main() -> clip_multilingual_ort::Result<()> {
    let args = parse_args();

    #[cfg(feature = "load-dynamic")]
    {
        let lib = download::fetch_onnxruntime(&args.models, |_, _, _| {})?;
        clip_multilingual_ort::runtime::init_from(lib)?;
    }

    let paths = download::fetch_clip(
        args.models.join("clip"),
        &Default::default(),
        |name, done, total| {
            if let Some(t) = total {
                eprint!("\rdownloading {name}: {:>3}%", done * 100 / t.max(1));
                if done == t {
                    eprintln!();
                }
            }
        },
    )?;

    let t = Instant::now();
    let mut model = ClipModel::load(&paths)?;
    eprintln!("model loaded in {:.2?}", t.elapsed());

    let cached = args.index.as_deref().and_then(load_index);
    let items = match cached {
        Some(items) => {
            eprintln!("loaded {} embeddings from the index file", items.len());
            items
        }
        None => {
            let files = list_images(&args.dir);
            let t = Instant::now();
            let mut items = Vec::with_capacity(files.len());
            for f in files {
                match image::open(&f) {
                    Ok(img) => items.push((f, model.encode_image(&img)?)),
                    Err(e) => eprintln!("skip {}: {e}", f.display()),
                }
            }
            let dt = t.elapsed();
            eprintln!(
                "indexed {} images in {:.2?} ({:.1} ms/image, decode included)",
                items.len(),
                dt,
                dt.as_secs_f64() * 1000.0 / items.len().max(1) as f64
            );
            if let Some(p) = &args.index {
                save_index(p, &items);
            }
            items
        }
    };

    for q in &args.queries {
        let t = Instant::now();
        let qv = model.encode_text(q)?;
        let te = t.elapsed();
        let hits = search::top_k(&qv, items.iter().map(|(p, v)| (p, v.as_slice())), args.k);
        println!("\n{q}  (text encode {:.1?})", te);
        for h in hits {
            let name = h.key.file_name().unwrap_or_default().to_string_lossy();
            println!("  {:.3}  {}", h.score, name);
        }
    }
    Ok(())
}
