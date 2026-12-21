# asr-ja-bench

日本語の文字起こしモデルを、**正解テキストが分かる音声**で比較するための検証コード一式。

`nvidia/parakeet-tdt_ctc-0.6b-ja` と `faster-whisper large-v3` を、同じハーネス・同じ CER 計算で
測るために書いた。台本と音声を差し替えれば、自分の音源でそのまま測れる。

記事: 「日本語の文字起こし、Whisperより良いモデルはあるのか」（bugattialpha.com）

## できること

- 音声合成で**正解付きのテスト音声**を作る（素直な読み上げ / 意図的な反復 / 音楽とノイズ / 声の重なり）
- 日本語向けに正規化した **CER**（文字誤り率）を計算する
- 両モデルを同じ条件で複数回実行し、結果を集計する
- 反復ループ（同じ語で埋まる現象）を検出する

## 必要なもの

- Windows / CUDA GPU（RTX 2070 SUPER・VRAM 8GB で動作を確認）
- Python 3.12、[uv](https://github.com/astral-sh/uv)
- ffmpeg / ffprobe（PATH に通っていること）
- faster-whisper を GPU で動かすには、CUDA 12 の cuBLAS と cuDNN 9 が要る
  （[faster-whisper の README](https://github.com/SYSTRAN/faster-whisper#gpu)）。
  このリポジトリの環境（`uv sync`）では CUDA 12.6 版の PyTorch が入り、`run_whisper.py` は先に torch を読み込むので、
  cuBLAS と cuDNN は `torch\lib` のものが使われる。CUDA Toolkit を PATH から外しても動いた（2026-12-21・Windows）。
  torch の無い環境では、cuBLAS と cuDNN 9 を別に入れて PATH を通す（無いと `cublas64_12.dll is not found` で止まった）
- 音声合成を使う場合は [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT）

Irodori-TTS と、実録音の評価に使う録音アプリ（mic_test_recorder）は、既定ではこのリポジトリと
同じフォルダに並べて置いた `IrodoriTTS` / `mic_test_recorder` を見る。別の場所に置いたときは環境変数で指定する。

```powershell
$env:IRODORI_DIR = "D:\tools\IrodoriTTS"
$env:MIC_TEST_RECORDER_DIR = "D:\tools\mic_test_recorder"
```

```bash
uv sync
```

## 使い方

```bash
# 1. テスト音声を作る（正解テキストも一緒に出力される）
uv run python scripts/make_test_audio.py --engine irodori

# 2. 両モデルで文字起こしする（3回ずつ）
uv run python scripts/run_parakeet.py data/testset/clean.wav --runs 3 --outdir data/results
uv run python scripts/run_whisper.py  data/testset/clean.wav --runs 3 --outdir data/results
uv run python scripts/run_whisper.py  data/testset/clean.wav --runs 3 --vad --outdir data/results

# 3. 集計する
uv run python scripts/compare.py
```

読み上げ原稿がある実録音を評価する場合は `scripts/compare_mictest.py` を使う。

## Cohere Transcribe 2 を測る（2026-12-21 追加）

`scripts/run_cohere.py` は、Cohere の文字起こしモデル
[Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（2B）と
[Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)（450M）で書き起こし、
`run_whisper.py` と同じ形の txt / srt / json を書く。出力の形がそろっているので、
同じ音声を両方で書き起こせば、そのまま並べて比べられる。

記事: 「cohere transcribe 2.0｜日本語でWhisperと精度と速度を比べた」（bugattialpha.com）

### 1. 専用の仮想環境を作る

本体の環境（`uv sync`）には NeMo の依存で Transformers 4.x が入る。Transcribe 2 には
Transformers 5.27 以上が要るので、本体は上げずに別の環境を作る。
CUDA 版の torch を先に入れてから Transformers を入れる（PyPI の torch だと CPU 版になることがある）。

```powershell
uv venv .venv-transcribe2 --python 3.12
uv pip install --python .venv-transcribe2\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-transcribe2\Scripts\python.exe "transformers[audio]>=5.27.0" accelerate huggingface_hub soundfile pykakasi
```

動作を確認した版: Python 3.12.13 / Transformers 5.27.1 / torch 2.14.1+cu126 / RTX 2070 SUPER（VRAM 8GB）。

### 2. 書き起こす

```powershell
# 2B（既定）。重みは初回に Hugging Face から取得される（約4.3GB）
.venv-transcribe2\Scripts\python.exe scripts\run_cohere.py 録音.wav --outdir data\outputs

# Nano（約0.9GB）
.venv-transcribe2\Scripts\python.exe scripts\run_cohere.py 録音.wav --config cohere2nano --outdir data\outputs
```

`録音.wav` は自分の音声ファイルに置き換える（名前に空白があれば `"..."` で囲む）。
`data\outputs\録音__cohere2__run1.txt` などができる（Nano は `cohere2nano`）。
比べる相手の Whisper は、本体の環境で `uv run python scripts/run_whisper.py 録音.wav --outdir data\outputs`。

| オプション | 意味 |
|---|---|
| `--config cohere2\|cohere2nano` | モデルの選択（既定 `cohere2`） |
| `--dtype auto\|bf16\|fp16\|fp32` | 読み込む精度。`auto` は配布形式の BF16 |
| `--num-beams 5` | ビーム探索。既定はモデルカードどおり greedy（Whisper 側の beam_size=5 とそろえるときに使う） |
| `--runs N` / `--run-offset N` | 同じプロセスで N 回 / 出力の run 番号をずらす（速度は1プロセス1回で測る） |

### 3. 正解テキストがあるなら誤りの率を出す

読み上げ原稿のように正解が分かる音声なら、`scripts/cer.py` の `cer()` で文字誤り率を出せる
（正規化は下の「CER の正規化について」）。

```powershell
.venv-transcribe2\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); from cer import cer; print(cer(open(sys.argv[1], encoding='utf-8').read(), open(sys.argv[2], encoding='utf-8').read()))" 正解.txt data\outputs\録音__cohere2__run1.txt
.venv-transcribe2\Scripts\python.exe -c "import sys; sys.path.insert(0, 'scripts'); from cer import cer; print(cer(open(sys.argv[1], encoding='utf-8').read(), open(sys.argv[2], encoding='utf-8').read()))" 正解.txt data\outputs\録音__whisper__run1.txt
```

1行目が Transcribe 2、2行目が Whisper（large-v3）の誤りの率。

### 気をつけること

- **triton を入れていない Windows の環境では、モデルカードの使用例のままだと読み込みで止まる。**
  Transformers 5.27 は指定しないと Hub の高速化カーネル（liger-kernels）を読み込み、それが triton を要求する
  （`ModuleNotFoundError: No module named 'triton'`）。`run_cohere.py` は `use_kernels=False` で読み込むので止まらない。
- **同じ文字が長く続く出力が出ることがある。** 筆者の録音の1本では「あ」が481文字続いた。
  使う前に、出力に同じ文字が何十も続いていないかを見る。
- 時間はモデルの読み込みを含めず、音声ファイルを渡してから文字列ができるまでを測る（`run_whisper.py` と同じ）。
- 35秒より長い音声は、プロセッサが静かな箇所で自動で区切ってつなぎ直す。srt は全体で1区間になる（区切りごとの時刻は出していない）。
- **音声は wav（または flac）で渡す。** 長さを soundfile で読むので、m4a・mp4 などは止まる
  （Transcribe 2 のプロセッサも、torchcodec と FFmpeg が無いと m4a を読めなかった）。ffmpeg で変換してから渡す。
  Whisper 側も同じ wav を使えば、両方が同じ音声を書き起こしたことになる。

  ```powershell
  ffmpeg -i 録音.m4a -ar 16000 -ac 1 録音.wav
  ```

- **区切った断片はまとめて GPU に載るので、録音が長いほど VRAM を使う。** 合成音声をつないで測った PyTorch の最大確保量（2B・BF16・RTX 2070 SUPER）:

  | 音声の長さ | 36.3秒 | 109.2秒 | 363秒（約6分） | 726秒（約12分） |
  |---|---|---|---|---|
  | 最大確保量 | 4,348MiB | 4,587MiB | 5,393MiB | 6,641MiB |

  GPU 全体ではこれにほかのアプリのぶんが乗る。VRAM 8GB なら、長い録音は数分ずつに切ってから渡す。
- モデルを読む前に、次の場合は止める。
  - 同じファイル名（拡張子を除く）の音声が2つある。出力が上書きされるため。Windows のフォルダは大文字と小文字を区別しないので、`Test.wav` と `test.flac` も同じ名前として扱う
  - 0.1秒より短い音声（0.01秒の音声ではプロセッサの特徴量に NaN が出た）
  - CUDA の GPU が使えない（VRAM の計測に `torch.cuda` を使う）
  - `--runs`・`--num-beams` が1未満、`--run-offset` が0未満
- 時間と VRAM を記事の条件で測るなら、1プロセス1回（`--runs 1`）で流す。

## スクリプト

| ファイル | 役割 |
|---|---|
| `scripts/make_test_audio.py` | 正解付きテスト音声の生成（`--engine irodori\|sapi`）|
| `scripts/run_parakeet.py` | NeMo で文字起こし。txt / srt / json を出力 |
| `scripts/run_whisper.py` | faster-whisper で文字起こし。`--vad` で VAD フィルタ。`--chunk-length` は 1〜30（30 秒より長い窓は faster-whisper 1.2.1 が先頭 30 秒しか見ず、残りを飛ばすため）。同じ名前の音声・1 未満の `--runs` はモデルを読む前に止める |
| `scripts/cli_checks.py` | `run_whisper.py`・`run_cohere.py` 共通の引数と入力の検査 |
| `scripts/run_cohere.py` | Cohere Transcribe 2 / Nano で文字起こし（専用の仮想環境で動かす）|
| `scripts/report_real.py` | 実録音の結果を設定ごとに集計（誤り文字数・CER・実行ごとの揺れ）|
| `scripts/report_speed.py` | 1プロセス1回で測った時間の集計（中央値・開きの警告）|
| `scripts/cer.py` | 日本語向けに正規化した CER |
| `scripts/metrics.py` | 反復スコア・ウィンドウループ検出・かな正規化 |
| `scripts/compare.py` | 合成音声セットの集計 |
| `scripts/compare_mictest.py` | 読み上げ原稿つき実録音の評価 |

## CER の正規化について

日本語では表記のゆれがそのまま「誤り」に化けるので、比較の前に次を畳んでいる。

- **かな漢字**: pykakasi で読みに変換（「京都市」と「きょうとし」を同一視）
- **数字表記**: 台本側をアラビア数字で書く前提（仮名で書くと不当に悪化する）
- **大文字小文字**: `AI` と `ai` を同一視
- **句読点・空白**: 除去

**長音符「ー」は残す。** 句読点と違って音韻的に弁別的で、落とすと「ビール」と「ビル」が同じになり、
ASR がよくやる長音の脱落が計上されなくなる。

代償として**同音異義語の取り違えを見逃す**（「橋」「箸」「端」がすべて「はし」になる）。
この正規化は独自なので、**モデルカードが公表している CER と直接は比較できない**。

正規化のテストは `tests/test_cer.py` にある。

```bash
uv run pytest
```

## 実行環境とデコード設定

- Windows 11 / RTX 2070 SUPER (VRAM 8GB)
- faster-whisper 1.2.1 / `large-v3` / `compute_type=float16` / `beam_size=5` / `language="ja"`
  / `condition_on_previous_text=False` / `no_speech_threshold=0.6` / `log_prob_threshold=-1.0`
  / `compression_ratio_threshold=2.4`
- NeMo 2.7.3 / `nvidia/parakeet-tdt_ctc-0.6b-ja`
- torch 2.13.0+cu126 / torchaudio 2.11.0+cu126（2026-07-28 に cu124 / torch 2.6.0 から更新）
- Cohere Transcribe 2 は別環境: Transformers 5.27.1 / torch 2.14.1+cu126 / greedy（モデルカードの既定）
  / `language="ja"` / `use_kernels=False`（2026-12-21）

CUDA チャンネルを上げても **CER は変わらなかった**（合成音声4条件は完全一致、実録音は
`v2_broadcast`×turbo の1組だけが動いたが、この組は旧環境でも実行ごとに 0.2996〜0.3230 と
揺れるもので、新環境も同じ帯に収まる）。速度は parakeet だけ約16%速くなり
（同日・同条件で 1.01秒 → 0.87秒）、CTranslate2 で動く whisper 系3つは変わらない。

モデルは `HF_HOME` のキャッシュへ落ちる。faster-whisper のモデルだけ別の場所に置くなら、環境変数 `FASTER_WHISPER_CACHE` で指定する
（`run_whisper.py` の `download_root` に渡る）。

**2026-12-21 より前の版を使っていた場合**: 以前の `run_whisper.py` は、モデルを `E:\ModelCache\faster-whisper` に
決め打ちで保存していた。そこにだけモデルがあると、いまの版は見つけられずに取り直す（`HF_HUB_OFFLINE=1` のときは失敗する）。
取り直さずに使い続けるなら、その場所を指定してから流す。

```powershell
$env:FASTER_WHISPER_CACHE = "E:\ModelCache\faster-whisper"
```

## NeMo を Windows に入れるとき詰まるところ

素直に `uv add "nemo_toolkit[asr]"` を叩くと、4回別々の理由で失敗した。

**1. texterrors がビルドできない**

NeMo が固定する `texterrors==0.5.1` はソース配布しかなく、C 拡張のビルドに Visual Studio が要る。
WER 採点用のライブラリだから外せると思ったら、`nemo.collections.asr` のインポート連鎖に入っていて
外せなかった。wheel が存在する 1.1.8 で上書きして通した。

```toml
[tool.uv]
override-dependencies = ["texterrors==1.1.8"]
```

**2. PyTorch のインデックスを既定にすると、無関係な解決が壊れる**

CUDA 版 torch のためにインデックスを足すと、以後 `setuptools` のような共通パッケージまで
そこから探しにいって解決に失敗する。torch 系だけに限定する。

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchaudio = { index = "pytorch-cu126" }
```

**3. onnx と ml_dtypes の不整合** — `AttributeError: module 'ml_dtypes' has no attribute 'float4_e2m1fn'`。
`uv add "ml_dtypes>=0.5.1"` で解決。

**4. datasets と pyarrow の不整合** — `AttributeError: module 'pyarrow' has no attribute 'PyExtensionType'`。
`uv add "datasets>=3.0"` で解決。

## 日本語固有の落とし穴

分かち書きしない言語なので、NeMo で**単語単位のタイムスタンプを取ると全文が1語**として返ってくる。
句読点もほとんど出力されないため、句読点ベースのセグメント分割も機能しない。
文字単位のタイムスタンプ（`timestamp['char']`）を無音で区切ってセグメントを作っている。

## 音声とデータについて

生成した音声（`data/testset/*.wav`）と、録音・録音を書き起こした結果はリポジトリに含めていない（`.gitignore`）。
音声は `make_test_audio.py` を実行すれば再生成できる。

`data/results/` だけは例外で、合成音声を書き起こした結果（記事の数字の元）を入れてある。
「使い方」のとおり `--outdir data/results` で流すと、これらのファイルが書き換わって git の差分になる。
自分で試すときは、追跡していない `data/outputs` を出力先にする（`run_*.py` の既定）。

テスト音声の生成に使った Irodori-TTS は MIT ライセンス。生成音声の公開に制限はないが、
モデルカードには「本人の同意なく個人の声をクローンしない」「誤解を招くディープフェイクに使わない」
という倫理的制限がある。

## ライセンス

MIT License. 詳細は [LICENSE](LICENSE) を参照。
