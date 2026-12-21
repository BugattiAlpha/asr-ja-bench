"""run_cohere.py の入力の検査（モデルを読む前に止めるもの）のテスト。

torch / transformers / soundfile は CI に入れていないので、引数の解釈と入力の検査だけを試す。
音声の情報を返す関数は差し替えて渡す。
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_cohere as rc  # noqa: E402


def fake_info(path):
    if path.endswith(".m4a"):
        raise RuntimeError("Format not recognised.")
    if "short" in path:
        return SimpleNamespace(duration=0.01)
    if "empty" in path:
        return SimpleNamespace(duration=0.0)
    return SimpleNamespace(duration=12.5)


@pytest.mark.parametrize("argv", [
    ["a.wav", "--runs", "0"],
    ["a.wav", "--runs", "-1"],
    ["a.wav", "--num-beams", "0"],
    ["a.wav", "--run-offset", "-1"],
])
def test_bad_numbers_stop_before_loading(argv):
    with pytest.raises(SystemExit) as e:
        rc.parse_args(argv)
    assert e.value.code == 2


def test_good_numbers_pass():
    a = rc.parse_args(["a.wav", "--runs", "3", "--num-beams", "5", "--run-offset", "0"])
    assert (a.runs, a.num_beams, a.run_offset) == (3, 5, 0)


def test_same_name_inputs_are_rejected():
    with pytest.raises(ValueError, match="同じ名前"):
        rc.check_inputs([os.path.join("left", "test.wav"), os.path.join("right", "test.wav")], info=fake_info)


def test_names_differing_only_in_case_are_rejected():
    # Windows のフォルダは大文字と小文字を区別しないので、Test__… と test__… は同じファイルになる
    with pytest.raises(ValueError, match="同じ名前"):
        rc.check_inputs([os.path.join("a", "Test.wav"), os.path.join("b", "test.flac")], info=fake_info)


@pytest.mark.parametrize("name", ["empty.wav", "short.wav"])
def test_too_short_audio_is_rejected(name):
    with pytest.raises(ValueError, match="短すぎる"):
        rc.check_inputs([name], info=fake_info)


def test_missing_cuda_is_reported_before_loading():
    no_gpu = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    with pytest.raises(RuntimeError, match="CUDA"):
        rc.require_cuda(no_gpu)
    rc.require_cuda(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))


def test_unreadable_format_names_the_file_and_ffmpeg():
    with pytest.raises(ValueError) as e:
        rc.check_inputs(["voice.m4a"], info=fake_info)
    msg = str(e.value)
    assert "voice.m4a" in msg and "ffmpeg" in msg


def test_check_inputs_returns_stem_and_duration():
    got = rc.check_inputs([os.path.join("d", "a.wav"), os.path.join("d", "b.flac")], info=fake_info)
    assert got == [(os.path.join("d", "a.wav"), "a", 12.5), (os.path.join("d", "b.flac"), "b", 12.5)]
