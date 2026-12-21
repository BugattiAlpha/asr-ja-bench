"""公開リポジトリのコードと文書に、個人のホームフォルダの絶対パスが入っていないことを確かめる。

2026-12-21 まで、3 つのファイルが筆者の Windows のユーザー名入りのパスで兄弟フォルダを指していた。
同じ書き方を戻さないためのテスト。見るのは Windows（C:\\Users\\<名前>）・macOS（/Users/<名前>）・
Linux（/home/<名前>）の形。
"""

from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# このファイル自身が引っかからないよう、パターンは部品から組み立てる
_SEP = r"[\\/]+"
HOME_PATH = re.compile(
    r"(?i)(?:\b[a-z]:" + _SEP + "users" + _SEP + r"|(?<![\w.])/(?:users|home)/)"
    r"(?!username\b|<|\{|%|\$)[^\\/\s\"'`]+"
)

TARGETS = ["scripts", "tests"]
TOP_FILES = ["README.md", "main.py", "pyproject.toml"]


def _files():
    for d in TARGETS:
        for dirpath, _, names in os.walk(os.path.join(ROOT, d)):
            if "__pycache__" in dirpath:
                continue
            for n in names:
                if n.endswith((".py", ".md", ".toml", ".json", ".txt")):
                    yield os.path.join(dirpath, n)
    for n in TOP_FILES:
        p = os.path.join(ROOT, n)
        if os.path.exists(p):
            yield p


def test_pattern_catches_the_shapes_it_should():
    who = "someone"  # 例の行そのものが下の検査に引っかからないよう、名前を後から差し込む
    bad = ["C:\\Users\\" + who + "\\x", "c:/users/" + who + "/x", "/home/" + who + "/x", "/Users/" + who + "/x"]
    ok = [r"C:\Users\username\x", "/home/username/x", r"%USERPROFILE%\x", "~/x", "data/users.json"]
    assert all(HOME_PATH.search(s) for s in bad)
    assert not any(HOME_PATH.search(s) for s in ok)


def test_no_home_paths_in_repository_files():
    hits = []
    for path in _files():
        with open(path, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                if HOME_PATH.search(line):
                    hits.append(f"{os.path.relpath(path, ROOT)}:{i}: {line.strip()[:120]}")
    assert not hits, "個人のホームフォルダのパスが入っている:\n" + "\n".join(hits)
