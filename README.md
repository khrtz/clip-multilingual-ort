<h1 align="center">clip-multilingual-ort</h1>

<h3 align="center">日本語などの文で画像を探す、CLIP の多言語版を Rust と ONNX Runtime だけで動かす crate。</h3>

<p align="center">
  日本語 ・ <a href="README.en.md">English</a>
</p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-257de0?style=flat-square">
  <img alt="Rust 1.92 以上" src="https://img.shields.io/badge/Rust-%E2%89%A5%201.92-257de0?style=flat-square">
  <img alt="ONNX Runtime 1.31" src="https://img.shields.io/badge/ONNX%20Runtime-1.31-666666?style=flat-square">
</p>

<p align="center">
  <img src="docs/images/hero.png" alt="日本語の質問文 3 つと、24 枚の写真から選ばれた上位 3 枚。雪の中の自転車、夜にライトアップされた建物、海の近くで休んでいる犬が、それぞれ 1 位に来ている" width="900">
</p>

<p align="center"><sub>上の図は <code>examples/evaluate.rs</code> の実際の検索結果です（写真は Wikimedia Commons の CC0 / パブリックドメイン 24 枚）。</sub></p>

---

画像とテキストを同じ 512 次元の空間に埋め込み、文と画像の近さ（cosine）で並べます。

- 画像側: OpenAI の CLIP ViT-B/32（Xenova による ONNX 版）
- テキスト側: `sentence-transformers/clip-ViT-B-32-multilingual-v1`。多言語 DistilBERT を CLIP のテキスト空間に蒸留したモデルで、日本語を含む 50 以上の言語に対応します

テキスト側の ONNX 版は transformer の部分しか入っていません。残りの **mean pooling と 768→512 の Dense 層を、この crate が Rust で計算します**。そのため、実行時に Python も PyTorch も要りません。

おまけとして、WD-Tagger v3 による自動タグ付け（feature `tagger`）と、pHash による重複画像のまとめ（feature `phash`）が入っています。

## 何が解けるのか

| 手段 | 日本語の文で検索 | 実行に要るもの | 画像の送り先 |
| --- | --- | --- | --- |
| sentence-transformers（Python） | できる | Python と PyTorch | 手元 |
| 英語の CLIP を ONNX で動かす | できない（テキスト側が英語だけ） | ONNX Runtime | 手元 |
| クラウドの埋め込み API | できる | ネット接続と API キー | 外部のサーバー |
| **この crate** | **できる** | **ONNX Runtime だけ** | **手元** |

デスクトップアプリや CLI に、端末の中だけで動く日本語の画像検索を入れたいときのためのものです。

## インストール

crates.io には登録していません。git から入れます。

```toml
[dependencies]
clip-multilingual-ort = { git = "https://github.com/khrtz/clip-multilingual-ort" }
```

| feature | 既定 | 中身 |
| --- | --- | --- |
| `download-binaries` | 有効 | ビルド時に `ort` が ONNX Runtime を取得してリンクする |
| `load-dynamic` | 無効 | ONNX Runtime（`onnxruntime.dll` / `.so` / `.dylib`）を実行時に読む。`runtime::init_from` で場所を渡す |
| `download` | 有効 | モデル（と ONNX Runtime）を HTTPS で取得する `download` モジュール |
| `tagger` | 無効 | WD-Tagger v3 の自動タグ付け |
| `phash` | 無効 | 64 bit の知覚ハッシュと重複のまとめ。モデルも ONNX Runtime も使わない |

アプリに ONNX Runtime を同梱したいときは `default-features = false, features = ["load-dynamic", "download"]` にし、`download::fetch_onnxruntime` で公式の配布物（Windows x64 / arm64、Linux x64 / aarch64、macOS arm64）を取得します。

モデルは初回に取得します。リポジトリには入っていません。

| ファイル | 大きさ |
| --- | --- |
| 画像側 `vision_model.onnx` | 352 MB |
| テキスト側 `onnx/model.onnx` | 539 MB |
| `tokenizer.json`、`2_Dense/model.safetensors`、`2_Dense/config.json` | 合わせて 3.5 MB |
| （`tagger`）WD-Tagger v3 `model.onnx` と `selected_tags.csv` | 379 MB |

URL は Hugging Face のコミットに固定しています（`download::CLIP_TEXT_REVISION` など）。ミラーを使うときは `ClipUrls::with_base("https://...")` で差し替えます。

## 使い方

```rust
use clip_multilingual_ort::{download, image, search, ClipModel};

fn main() -> clip_multilingual_ort::Result<()> {
    // 初回だけ約 890 MB を取得する。2 回目からはキャッシュを使う
    let paths = download::fetch_clip("models/clip", &Default::default(), |_, _, _| {})?;
    let mut model = ClipModel::load(&paths)?;

    let mut index = Vec::new();
    for path in ["photos/a.jpg", "photos/b.jpg"] {
        index.push((path, model.encode_image(&image::open(path)?)?));
    }

    let query = model.encode_text("海の近くで休んでいる犬")?;
    for hit in search::top_k(&query, index.iter().map(|(k, v)| (*k, v.as_slice())), 5) {
        println!("{:.3} {}", hit.score, hit.key);
    }
    Ok(())
}
```

埋め込みは長さ 1 に正規化済みなので、cosine は内積です。DB に保存するときは `embed::to_le_bytes` / `embed::from_le_bytes` で 2048 バイトの BLOB にできます。

### examples

フォルダの画像を索引して、文で検索する CLI です。

```bash
cargo run --release --example search -- photos "海辺の犬" "雪の中の自転車" "a cat" -k 3 --models models
```

24 枚の CC0 写真での実際の出力です。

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

重複画像をまとめる CLI です（モデル不要）。上の 24 枚に、JPEG で再圧縮したもの・半分に縮めたもの・周りを 4% 切ったものを足して実行しました。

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

ほかに `tag`（WD-Tagger v3 のタグを表示）と `evaluate`（下の実測をすべて出す）があります。

## API の要点

| 名前 | 役割 |
| --- | --- |
| `ClipModel::load(&ClipPaths)` | 4 つのファイルを読む。テキスト側の入力（`input_ids`、`attention_mask`、`token_type_ids`）と画像側の出力（`image_embeds`）は名前をグラフから読んで判定する |
| `ClipModel::encode_image(&DynamicImage)` / `encode_images(&[..])` | 512 次元・長さ 1 のベクトル。後者は 1 回の推論でまとめて処理する |
| `ClipModel::encode_text(&str)` | 512 次元・長さ 1 のベクトル |
| `dense::DenseLayer` | sentence-transformers の `Dense`。safetensors と `config.json` から読み、`activation(Wx + b)` を計算する |
| `embed::{mean_pool, l2_normalize, cosine}` | mask 付き平均、正規化、内積 |
| `search::top_k(query, items, k)` | 総当たりで上位 k 件。`O(n log k)`、メモリは `O(k)` |
| `download::{fetch_clip, fetch_tagger, fetch_onnxruntime}` | キャッシュ dir に取得。あるファイルは取得しない |
| `runtime::{init_from, SessionOptions}` | `load-dynamic` での ONNX Runtime の読み込み、スレッド数 |
| `tagger::Tagger` | WD-Tagger v3。`Thresholds`（general 0.35 / character 0.85 / rating は捨てる）で絞る |
| `phash::{phash, hamming, cluster_duplicates}` | 64 bit のハッシュ、ビット差、single-link のまとめ |

`ClipModel` のメソッドは `&mut self` を取ります。ONNX Runtime のセッションは同時に実行できないためで、並列にしたいときはスレッドごとに `ClipModel` を作ります。

## パイプライン

<p align="center"><img src="docs/images/pipeline.png" alt="テキスト側は tokenizer、DistilBERT（ONNX）、mean pooling、Dense 768→512、L2 正規化。画像側は前処理、CLIP ViT-B/32（ONNX）、L2 正規化。最後に cosine と top_k" width="900"></p>

テキスト側:

1. `tokenizer.json` で分割する。128 トークンで切る（モデルの `max_seq_length`）。1 文ずつ処理するので埋め草（padding）は入れない
2. DistilBERT（ONNX）でトークンごとの 768 次元を出す
3. `attention_mask` が 1 の位置だけを平均する（sentence-transformers の `pooling_mode_mean_tokens`）
4. `2_Dense` の重み `W`（512×768）を掛ける。このモデルの `config.json` は `"bias": false`、`"activation_function": "torch.nn.modules.linear.Identity"` なので、活性化はない
5. 長さ 1 に正規化する

画像側は、短辺を 224 に縮め（bicubic）、中央を 224×224 で切り、CLIP の平均・標準偏差で正規化してから ONNX に渡します。

<p align="center"><img src="docs/images/phash.png" alt="pHash の手順（写真、32×32 のグレースケール、DCT の低周波 8×8、中央値で 63 bit）と single-link のまとめ方、編集の種類ごとのハミング距離の分布" width="900"></p>

pHash は、32×32 のグレースケールに DCT-II をかけ、低い周波数の 8×8 から直流を除いた 63 個を中央値と比べて 1 bit ずつにします。2 枚の近さはビットの差（ハミング距離）です。`cluster_duplicates` は、しきい値以下の組を辺とみなしてつながったものを 1 つにまとめます（single-link）。鎖のようにつながると、両端の 2 枚はしきい値より離れていても同じ組になります（図の A と C）。

## 実測

すべて `examples/evaluate.rs` の 1 回の実行で測り、`docs/data/eval.json` に残しています。図は `scripts/make_figures.py` がその JSON から作ります。

```bash
python scripts/fetch_samples.py samples
cargo run --release --example evaluate --features phash -- samples docs/data/eval.json --teacher models/teacher
CJK_FONT_DIR=fonts python scripts/make_figures.py samples
```

`--teacher` には、教師との比較に使う `Xenova/clip-vit-base-patch32` の `onnx/text_model.onnx` と `tokenizer.json` を置いたディレクトリを渡します（省略すると比較を飛ばします）。

**条件**: 写真は Wikimedia Commons の CC0 / パブリックドメイン 24 枚（12 の話題 × 2 枚、幅 640 px の縮小版。`scripts/fetch_samples.py` で取得）。AMD Ryzen 9 5900X（12 コア）、Windows 11、`--release`、ONNX Runtime 1.31 の CPU 実行、セッションの設定は既定のまま。**24 枚は検索の評価としてはごく小さく、下の正解率は「動いていて意味が通る」ことの確認であり、モデルの精度の評価ではありません。**

### 検索

話題ごとに日本語と英語の質問を 1 つずつ（例: 「器に入った麺料理」/ "a bowl of noodles"）作り、24 枚から探しました。

| 質問 | 1 位がその話題の写真 | 上位 2 件に入った、その話題の写真（全 24 枚中） |
| --- | --- | --- |
| 日本語 12 問 | 11 / 12 | 22 / 24 |
| 英語 12 問 | 12 / 12 | 24 / 24 |
| 参考: 英語 12 問を元の CLIP のテキスト側で | 12 / 12 | 24 / 24 |

日本語で外れた 2 問は、「夜の街並み」の 1 位が夜の雪の街を自転車で走る写真（話題は「自転車」）、「雪山の風景」の 2 位が雪の中の自転車の写真でした。どちらも写真の中身としては外れていません。

日本語の質問と英語の質問のベクトルを比べると、12 問中 10 問で、いちばん近い英語の質問が同じ話題のものでした。

### Dense 層の活性化

<p align="center"><img src="docs/images/teacher.png" alt="英語の質問 12 個について、多言語モデルのベクトルと元の CLIP のテキスト側のベクトルの cosine。Dense を恒等写像にすると平均 0.974、tanh にすると平均 0.758" width="900"></p>

多言語モデルは、元の CLIP のテキスト側（教師）の出力をまねるように学習されています。そこで、同じ英語の文について、教師のベクトルとの cosine を比べました。Dense 層を `config.json` のとおり恒等写像にすると平均 0.974、tanh を挟むと平均 0.758 です。

### 速さ

| 処理 | 時間 |
| --- | --- |
| モデルの読み込み（画像側とテキスト側） | 2.7 s |
| 画像 1 枚の埋め込み（1 枚ずつ） | 59 ms |
| 画像 1 枚の埋め込み（8 枚ずつまとめて） | 37 ms |
| 文 1 つの埋め込み | 12 ms |
| `top_k`（k = 10）、1 万件 | 5.8 ms |
| `top_k`（k = 10）、10 万件 | 67 ms |

画像の時間はデコード済みの画像からの時間です（`search` の例の 54.9 ms/枚はデコード込み）。

### pHash

| 編集 | 距離の中央値 | 最大 | 8 bit 以下 |
| --- | --- | --- | --- |
| JPEG 品質 30 で再圧縮 | 0 | 2 | 24 / 24 |
| 50% に縮小 | 0 | 0 | 24 / 24 |
| 明るさ +20% | 0 | 4 | 24 / 24 |
| 上下左右を 5% ずつ切る | 9 | 16 | 12 / 24 |
| 上下左右を 10% ずつ切る | 18 | 26 | 0 / 24 |
| 面積 10% の白い四角で隅を隠す | 16 | 24 | 3 / 24 |
| 左右反転 | 30 | 36 | 0 / 24 |
| 90 度回転 | 30 | 42 | 0 / 24 |
| 別の写真どうし（276 組） | 32 | — | 0 / 276（最小 18） |

再圧縮・縮小・明るさの変化は確実にまとまり、別の写真とは最小でも 18 bit 離れていました。切り取りは 5% でも半分しかまとまりません。しきい値を 12 にすると「5% 切る」は 19 / 24 がまとまり、この 24 枚では別の写真どうしは混ざりませんでしたが、写真の数が増えると、別の写真どうしが誤ってまとまる可能性は上がります（この crate では測っていません）。既定は元の実装と同じ 8 にしています。

## 設計の判断と試して捨てたもの

- **Dense 層の活性化は `config.json` から読む。** 元の実装は `tanh(Wx + b)` と決め打ちで、しかも bias を必須にしていました。このモデルの重みには bias がないので、元の実装では投影層の読み込み自体が失敗します。sentence-transformers の `Dense` の既定は tanh ですが、このモデルの設定は恒等写像です。上の教師との比較（0.974 と 0.758）で恒等写像が正しいと確かめました。なお 24 枚の検索では tanh でも正解率は落ちませんでした（日本語 12 / 12、英語 12 / 12）。小さな集合の正解率では、この違いは見えません。
- **埋め草を入れない。** 元の実装は毎回 128 トークンまで 0 で埋めていました。mask 付きの平均なら結果は変わらないので（単体テスト `mean_pool_matches_padding_free_mean`）、実際の長さだけを流します。
- **128 トークンで切るのは tokenizer に任せる。** 元の実装は id の列をそのまま切っていたので、長い文では末尾の `[SEP]` が落ちていました。
- **画像側の出力は名前で選ぶ。** 元の実装は「最初の出力の先頭 512 個」を使っていました。`image_embeds` を名前で選び、形が `[N, 512]` でなければ止めます。
- **ONNX Runtime の取得を OS ごとに決め打ちしない。** 元の実装は Windows の zip だけを扱っていました。`download-binaries` と `load-dynamic` を feature で選べるようにし、`load-dynamic` 用の取得は Windows・Linux・macOS（arm64）の公式配布に対応させました。
- **検索は総当たり。** 512 次元なら 10 万件で 67 ms でした。個人の画像の数なら索引の構造は要らないと判断しました。
- **pHash は `u64`。** 元の実装は DB に入れるため `i64` でした。ビットの並びは同じなので、`as i64` / `as u64` で行き来できます。元のコメントにあった「組の中のどの 2 枚もしきい値以内」は single-link では成り立たないので、説明を直しました。
- **WD-Tagger のしきい値（general 0.35、character 0.85）は、モデル作者のデモ（Hugging Face Space `SmilingWolf/wd-tagger`）の既定値です。** この crate で調整し直してはいません。

## 制限と既知の課題

- 検索の評価は 24 枚・24 問だけです。大きな評価データでの精度は測っていません。
- Python の sentence-transformers の出力と数値で突き合わせてはいません。正しさは、教師（元の CLIP）との一致と、日本語と英語の結果の一致で間接的に確かめています。
- 短いカタカナの料理名などでは外れることがあります。「ラーメン」で探したとき、24 枚の中の麺料理の 2 枚は上位 3 件に入りませんでした（「器に入った麺料理」では 1 位と 2 位）。
- pHash は 10% 以上の切り取り、反転、回転を同じ画像とみなしません。
- テキスト側の ONNX は fp32 で 539 MB あります。同じリポジトリに量子化版（`model_qint8_*.onnx` など）があり入力名の判定で読めるはずですが、試していません。
- macOS の x86_64 には `fetch_onnxruntime` の配布物がありません（`download-binaries` は使えます）。
- 同じディレクトリへの取得を同時に 2 つ走らせないでください（同じ `.part` に書きます）。
- OpenAI の CLIP のモデルカードは、検証していない用途への配備を対象外としています（"Any deployed use case of the model ... is currently out of scope"）。製品に入れるときは、その用途で試してください。

## ライセンス

コードは MIT です（[LICENSE](LICENSE)）。

### モデル

| モデル | 使い方 | ライセンス |
| --- | --- | --- |
| [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)（ONNX 版 [Xenova/clip-vit-base-patch32](https://huggingface.co/Xenova/clip-vit-base-patch32)） | 画像側 | MIT（[openai/CLIP](https://github.com/openai/CLIP)。ONNX 版のモデルカードも MIT）。モデルカードに用途の注意あり（上記） |
| [sentence-transformers/clip-ViT-B-32-multilingual-v1](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1) | テキスト側 | Apache-2.0 |
| [SmilingWolf/wd-vit-tagger-v3](https://huggingface.co/SmilingWolf/wd-vit-tagger-v3) | `tagger` | Apache-2.0。Danbooru の画像で学習されており、タグの語彙も Danbooru のもの |

どのモデルの重みもこのリポジトリには含めていません。`download` モジュールが Hugging Face から取得します。

### 依存

| crate | ライセンス |
| --- | --- |
| ort / ort-sys | MIT OR Apache-2.0 |
| ONNX Runtime（ort が取得、または `fetch_onnxruntime`） | MIT |
| tokenizers | Apache-2.0 |
| onig / onig_sys（tokenizers の正規表現） | MIT |
| safetensors | Apache-2.0 |
| image、serde、serde_json、thiserror、ureq、tar、flate2 | MIT OR Apache-2.0 |
| zip | MIT |
| csv | Unlicense OR MIT |

### 図に使った写真

Wikimedia Commons の CC0 またはパブリックドメインの写真 24 枚です。リポジトリには含めていません。`scripts/fetch_samples.py` が Commons の API でライセンスを確かめながら取得し、出典・作者・ライセンスを `credits.tsv` に書き出します。図に写っている写真の出典とライセンスは [docs/images/photo-credits.tsv](docs/images/photo-credits.tsv) にあります。
