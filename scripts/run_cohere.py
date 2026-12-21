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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_parakeet import to_srt  # noqa: E402  同じ srt 整形を使う（NeMo は main の中でだけ読む）


def tag_for(config: str, dtype: str, tag: str | None) -> str:
    if tag:
        return tag
    return config if dtype == "auto" else f"{config}-{dtype}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", help="音声ファイル（複数可・モデルは1回だけ読む）")
    parser.add_argument("--config", default="cohere2", choices=sorted(MODELS))
    parser.add_argument("--dtype", default="auto", choices=DTYPES,
                        help="auto はモデルカードの例と同じく指定しない（配布形式の BF16 で読まれる）")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--run-offset", type=int, default=0,
                        help="出力の run 番号の開始位置-1。プロセスを分けて計測するときに使う")
    parser.add_argument("--outdir", default="data/outputs")
    parser.add_argument("--tag", default=None, help="出力ファイル名の識別子（既定は config と dtype から作る）")
    parser.add_argument("--num-beams", type=int, default=None,
                        help="generate に渡すビーム数。既定はモデルカードどおり greedy（渡さない）。"
                             "Whisper 側（beam_size=5）とそろえて比べるときに 5 を渡す")
    args = parser.parse_args()

    import soundfile as sf
    import torch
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

    for audio in args.audio:
        stem = os.path.splitext(os.path.basename(audio))[0]
        audio_sec = float(sf.info(audio).duration)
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
