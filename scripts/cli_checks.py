"""run_*.py で共通に使う、モデルを読む前の引数と入力の検査。"""

from __future__ import annotations

import argparse
import os


def int_in_range(low: int, high: int | None = None):
    """argparse の type に渡す。low 以上（high があれば high 以下）の整数だけを通す。"""
    def conv(s: str) -> int:
        try:
            v = int(s)
        except ValueError:
            raise argparse.ArgumentTypeError(f"整数を渡す（{s} は使えない）") from None
        if v < low or (high is not None and v > high):
            rng = f"{low} 以上" if high is None else f"{low}〜{high}"
            raise argparse.ArgumentTypeError(f"{rng}の整数を渡す（{s} は使えない）")
        return v
    return conv


def unique_stems(paths: list[str]) -> list[tuple[str, str]]:
    """(パス, 出力名に使う名前) の並びを返す。出力名が重なる音声があれば止める。

    出力名はファイル名（拡張子なし）だけで作るので、別のフォルダでも同じ名前の音声が2つあると、
    後の結果で先の結果が上書きされる。Windows のフォルダは大文字と小文字を区別しないので、
    Test.wav と test.flac も同じ名前として扱う。
    """
    seen: dict[str, str] = {}
    out = []
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        key = stem.casefold()
        if key in seen:
            raise ValueError(f"同じ名前の音声が2つある（大文字と小文字の違いだけでも、出力が上書きされる）: "
                             f"{seen[key]} と {path}。ファイル名を変えるか、別々に実行して --outdir を分ける")
        seen[key] = path
        out.append((path, stem))
    return out
