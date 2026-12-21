"""run_whisper.py のモデルの保存先が、特定の PC のドライブに決め打ちされていないことを確かめる。

2026-12-21 まで E:\\ModelCache\\faster-whisper を直に書いていて、E: の無い PC では動かなかった。
既定は Hugging Face の標準のキャッシュ（HF_HOME / HF_HUB_CACHE）で、FASTER_WHISPER_CACHE で変えられる。
faster_whisper は main の中でだけ読むので、CI（faster_whisper なし）でも import できる。
"""

from __future__ import annotations

import importlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _load(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("FASTER_WHISPER_CACHE", raising=False)
    else:
        monkeypatch.setenv("FASTER_WHISPER_CACHE", value)
    import run_whisper
    return importlib.reload(run_whisper)


def test_default_is_the_standard_hf_cache(monkeypatch):
    # None を download_root に渡すと、faster-whisper は Hugging Face の標準のキャッシュを使う
    assert _load(monkeypatch, None).CACHE_DIR is None


def test_env_var_overrides_the_cache(monkeypatch):
    assert _load(monkeypatch, os.path.join("D:", "models", "fw")).CACHE_DIR == os.path.join("D:", "models", "fw")


def test_empty_env_var_means_default(monkeypatch):
    assert _load(monkeypatch, "").CACHE_DIR is None
