"""Cohere Transcribe 2（2B / Nano）で文字起こしし、run_whisper.py と同じ形式で出力する。

設定はモデルカードの Quick Start に合わせる（2026-12-21 確認）:
- `AutoModelForSpeechSeq2Seq` + `AutoProcessor`、`device_map="auto"`
- `processor.apply_transcription_request(audio, language="ja")`
- 35 秒より長い音声はプロセッサが静かな箇所で自動分割し、`audio_chunk_index` でつなぎ直す
- デコードは greedy（モデルカードの既定。`num_beams` を渡さない）
- transcript_mode は既定の verbatim（言いよどみ・繰り返しを残す）

必要なもの: Python 3.11 以上・`transformers[torch,audio]>=5.27.0`（モデルカード）。
このリポジトリの本体の環境は NeMo の依存で Transformers 4.x が入るので、本体は上げずに
別の仮想環境で動かす（README の「Cohere Transcribe 2 を測る」）。

時間は run_whisper.py と同じく、モデル読み込みを含めない。音声ファイルのパスを渡して、
プロセッサの前処理（読み込み・分割）から文字列ができるまでを測る（Whisper 側も
transcribe の中で音声を読むので、条件をそろえる）。速度は1プロセス1回で測る（report_speed.py の注意）。

使い方:
    python scripts/run_cohere.py <音声ファイル> [--config cohere2|cohere2nano]
                                 [--dtype auto|bf16|fp16|fp32] [--runs N] [--run-offset N] [--outdir DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

MODELS = {
    "cohere2": "CohereLabs/cohere-transcribe-2.0",
    "cohere2nano": "CohereLabs/cohere-transcribe-2.0-nano",
}

DTYPES = ("auto", "bf16", "fp16", "fp32")
MIN_SEC = 0.1  # これより短い音声は止める（check_inputs の説明）

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_parakeet import to_srt  # noqa: E402  同じ srt 整形を使う（NeMo は main の中でだけ読む）


def tag_for(config: str, dtype: str, tag: str | None) -> str:
    if tag:
        return tag
    return config if dtype == "auto" else f"{config}-{dtype}"


def _int_at_least(low: int):
    def conv(s: str) -> int:
        v = int(s)
        if v < low:
            raise argparse.ArgumentTypeError(f"{low} 以上の整数を渡す（{s} は使えない）")
        return v
    return conv


def check_inputs(paths: list[str], info=None) -> list[tuple[str, str, float]]:
    """モデルを読む前に、全部の音声を (パス, 出力名に使う名前, 秒数) にする。

    - 出力名はファイル名（拡張子なし）だけで作るので、別のフォルダでも同じ名前の音声が2つあると
      後の結果で先の結果が上書きされる。その場合は止める。Windows のフォルダは大文字と小文字を
      区別しないので、Test.wav と test.flac も同じ名前として扱う。
    - MIN_SEC 秒より短い音声は止める。0.01 秒の音声では Transcribe 2 のプロセッサの特徴量に NaN・inf が出た
      （0.05 秒以上は有限。2026-12-21 実測・transformers 5.27.1）。
    - 長さは soundfile で読む。m4a など soundfile が読めない形式は、Transcribe 2 のプロセッサも
      （torchcodec と FFmpeg が無いと）読めないので、wav への変換を案内して止める（2026-12-21 実測）。
    """
    if info is None:
        import soundfile as sf
        info = sf.info
    seen: dict[str, str] = {}
    out = []
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        key = stem.casefold()
        if key in seen:
            raise ValueError(f"同じ名前の音声が2つある（大文字と小文字の違いだけでも、出力が上書きされる）: "
                             f"{seen[key]} と {path}。ファイル名を変えるか、別々に実行して --outdir を分ける")
        seen[key] = path
        try:
            duration = float(info(path).duration)
        except Exception as e:  # noqa: BLE001  形式・存在しないなど、理由はそのまま添える
            raise ValueError(f"{path} を読めない（{e}）。m4a・mp4 などは "
                             f"ffmpeg -i \"{path}\" -ar 16000 -ac 1 \"{stem}.wav\" で wav に変換してから渡す") from e
        if duration < MIN_SEC:
            raise ValueError(f"{path} は短すぎる（{duration:.3f}秒）。{MIN_SEC}秒以上の音声を渡す")
        out.append((path, stem, duration))
    return out


def require_cuda(torch_mod) -> None:
    """VRAM の計測に torch.cuda を使うので、GPU が無ければモデルを読む前に止める。"""
    if not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA の GPU が見つからない。CUDA 版の torch が入っているか"
                           "（torch.cuda.is_available() が True になるか）を確かめる")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", help="音声ファイル（複数可・モデルは1回だけ読む）")
    parser.add_argument("--config", default="cohere2", choices=sorted(MODELS))
    parser.add_argument("--dtype", default="auto", choices=DTYPES,
                        help="auto はモデルカードの例と同じく指定しない（配布形式の BF16 で読まれる）")
    parser.add_argument("--runs", type=_int_at_least(1), default=1)
    parser.add_argument("--run-offset", type=_int_at_least(0), default=0,
                        help="出力の run 番号の開始位置-1。プロセスを分けて計測するときに使う")
    parser.add_argument("--outdir", default="data/outputs")
    parser.add_argument("--tag", default=None, help="出力ファイル名の識別子（既定は config と dtype から作る）")
    parser.add_argument("--num-beams", type=_int_at_least(1), default=None,
                        help="generate に渡すビーム数。既定はモデルカードどおり greedy（渡さない）。"
                             "Whisper 側（beam_size=5）とそろえて比べるときに 5 を渡す")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    try:
        inputs_checked = check_inputs(args.audio)
    except ValueError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2

    import torch
    try:
        require_cuda(torch)
    except RuntimeError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    os.makedirs(args.outdir, exist_ok=True)
    model_id = MODELS[args.config]
    tag = tag_for(args.config, args.dtype, args.tag)
    gen_kwargs = {}
    if args.num_beams:
        gen_kwargs["num_beams"] = args.num_beams
        if not args.tag:
            tag = f"{tag}-beam{args.num_beams}"

    # ⚠️ Transformers 5.27 は use_kernels を指定しないと Hub のカーネル（kernels-community/liger-kernels）を
    #    自動で読み込む。これが triton を import し、triton を入れていない Windows の環境では from_pretrained が
    #    ModuleNotFoundError で止まる（2026-12-21 実測・transformers 5.27.1 / kernels 0.19）。
    #    モデルカードの例は既定のままだが、その環境では切らないと動かないので切って測る
    #    （Windows 向けに別配布の triton を入れた場合は試していない）。
    load_kwargs = {"device_map": "auto", "use_kernels": False}
    if args.dtype != "auto":
        load_kwargs["dtype"] = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    print(f"モデル読み込み: {model_id} (dtype={args.dtype})")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **load_kwargs)
    print(f"  読み込んだ dtype: {model.dtype} / device: {model.device}")

    for audio, stem, audio_sec in inputs_checked:
        print(f"=== {stem} ===")
        for i in range(1, args.runs + 1):
            run = i + args.run_offset
            print(f"--- run {run} ---")
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            inputs = processor.apply_transcription_request(audio, language="ja").to(
                model.device, dtype=model.dtype
            )
            outputs = model.generate(**inputs, **gen_kwargs)
            text = processor.decode(
                outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
            )[0]
            elapsed = time.perf_counter() - started
            peak_mb = torch.cuda.max_memory_allocated() / 2**20
            # 次の回・次の音声の入力を GPU に載せる前に、この回の入力と出力を手放す
            # （残したままだと、次の回の転送中に2回分が同時に載る）
            del inputs, outputs
            text = text.strip()
            segments = [{"start": 0.0, "end": round(audio_sec, 3), "text": text}]

            base = os.path.join(args.outdir, f"{stem}__{tag}__run{run}")
            with open(f"{base}.txt", "w", encoding="utf-8") as fh:
                fh.write(text)
            with open(f"{base}.srt", "w", encoding="utf-8") as fh:
                fh.write(to_srt(segments))
            with open(f"{base}.json", "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "text": text,
                        "segments": segments,
                        "units": [],
                        "model": model_id,
                        "dtype": str(model.dtype).replace("torch.", ""),
                        "chunk_length": 35,
                        "num_beams": args.num_beams or 1,
                        "elapsed_sec": round(elapsed, 3),
                        "audio_sec": round(audio_sec, 3),
                        "torch_peak_allocated_mb": round(peak_mb, 1),  # 単位は MiB（2**20 で割っている。キー名は既存のデータに合わせて残す）
                        "transformers": __import__("transformers").__version__,
                        "torch": torch.__version__,
                    },
                    fh, ensure_ascii=False, indent=1,
                )
            rtf = elapsed / audio_sec if audio_sec else float("nan")
            print(f"  文字数: {len(text)} / 転写 {elapsed:.2f}s（音声 {audio_sec:.1f}s・実時間比 {rtf:.3f}）"
                  f" / torch の最大確保 {peak_mb:.0f}MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
