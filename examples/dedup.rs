//! Group near-duplicate images in a folder by perceptual hash.
//!
//! ```text
//! cargo run --release --example dedup --features phash -- <image_dir> [--threshold 8]
//! ```
//!
//! Does not need any model or ONNX Runtime at run time.

use clip_multilingual_ort::phash::{cluster_duplicates, hamming, phash_file, DEFAULT_THRESHOLD};
use std::path::PathBuf;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut dir = None;
    let mut threshold = DEFAULT_THRESHOLD;
    while let Some(a) = args.next() {
        if a == "--threshold" {
            threshold = args
                .next()
                .and_then(|v| v.parse().ok())
                .expect("--threshold <bits>");
        } else {
            dir = Some(PathBuf::from(a));
        }
    }
    let Some(dir) = dir else {
        eprintln!("usage: dedup <image_dir> [--threshold N]");
        std::process::exit(2);
    };

    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();

    let mut hashes = Vec::new();
    for f in files {
        match phash_file(&f) {
            Ok(h) => hashes.push((f, h)),
            Err(_) => continue, // not an image
        }
    }
    let groups = cluster_duplicates(&hashes, threshold);
    println!(
        "{} images, {} groups of near-duplicates (threshold {threshold} bits)",
        hashes.len(),
        groups.len()
    );
    let hash_of = |p: &PathBuf| {
        hashes
            .iter()
            .find(|(q, _)| q == p)
            .map(|x| x.1)
            .unwrap_or(0)
    };
    for (i, g) in groups.iter().enumerate() {
        println!("\ngroup {}:", i + 1);
        let first = hash_of(&g[0]);
        for p in g {
            let d = hamming(first, hash_of(p));
            println!(
                "  {:>2} bits  {}",
                d,
                p.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
}
