"""run_whisper.py の引数と入力の検査（モデルを読む前に止めるもの）のテスト。

faster_whisper は main の中でだけ読むので、CI（faster_whisper なし）でも試せる。
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import cli_checks  # noqa: E402
import run_whisper as rw  # noqa: E402


@pytest.mark.parametrize("argv", [
    ["a.wav", "--runs", "0"],
    ["a.wav", "--run-offset", "-1"],
    ["a.wav", "--chunk-length", "0"],
    # faster-whisper 1.2.1 は 30 秒より長い窓でも先頭 30 秒しか見ず、残りを黙って飛ばす
    ["a.wav", "--chunk-length", "31"],
])
def test_bad_numbers_stop_before_loading(argv):
    with pytest.raises(SystemExit) as e:
        rw.parse_args(argv)
    assert e.value.code == 2


def test_good_numbers_pass():
    a = rw.parse_args(["a.wav", "--runs", "5", "--run-offset", "4", "--chunk-length", "30"])
    assert (a.runs, a.run_offset, a.chunk_length) == (5, 4, 30)
    assert rw.parse_args(["a.wav", "--chunk-length", "15"]).chunk_length == 15


def test_same_name_inputs_stop_before_loading():
    with pytest.raises(ValueError, match="同じ名前"):
        cli_checks.unique_stems([os.path.join("a", "sample.wav"), os.path.join("b", "sample.flac")])
    with pytest.raises(ValueError, match="同じ名前"):
        cli_checks.unique_stems([os.path.join("a", "Test.wav"), os.path.join("b", "test.wav")])
    assert cli_checks.unique_stems(["x.wav", "y.wav"]) == [("x.wav", "x"), ("y.wav", "y")]


def test_main_refuses_same_names_without_loading_the_model(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_whisper.py", os.path.join("a", "s.wav"), os.path.join("b", "S.wav")])
    assert rw.main() == 2
    assert "同じ名前" in capsys.readouterr().err
