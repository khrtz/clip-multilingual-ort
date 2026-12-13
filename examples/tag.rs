//! Print WD-Tagger v3 tags for images.
//!
//! ```text
//! cargo run --release --example tag --features tagger -- <image>... [--models DIR]
//! ```

use clip_multilingual_ort::tagger::Tagger;
use clip_multilingual_ort::{download, image};
use std::path::PathBuf;

fn main() -> clip_multilingual_ort::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut models = PathBuf::from("models");
    let mut images = Vec::new();
    while let Some(a) = args.next() {
        if a == "--models" {
            models = args.next().expect("--models <dir>").into();
        } else {
            images.push(PathBuf::from(a));
        }
    }
    if images.is_empty() {
        eprintln!("usage: tag <image>... [--models DIR]");
        std::process::exit(2);
    }

    #[cfg(feature = "load-dynamic")]
    {
        let lib = download::fetch_onnxruntime(&models, |_, _, _| {})?;
        clip_multilingual_ort::runtime::init_from(lib)?;
    }

    let paths = download::fetch_tagger(
        models.join("wd-vit-tagger-v3"),
        &Default::default(),
        |_, _, _| {},
    )?;
    let mut tagger = Tagger::load(&paths)?;
    for p in images {
        let tags = tagger.tag(&image::open(&p)?)?;
        println!("{}", p.display());
        for t in tags.iter().take(15) {
            println!("  {:.2}  {:?}  {}", t.score, t.category, t.name);
        }
    }
    Ok(())
}
