"""公開リポジトリのコードと文書に、個人のホームフォルダの絶対パスが入っていないことを確かめる。

2026-12-21 まで、3 つのファイルが筆者の Windows のユーザー名入りのパスで兄弟フォルダを指していた。
同じ書き方を戻さないためのテスト。見るのは Windows（C:\\Users\\<名前>）・macOS（/Users/<名前>）・
Linux（/home/<名前>）の形。
"""

from __future__ import annotations

import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# このファイル自身が引っかからないよう、パターンは部品から組み立てる
_SEP = r"[\\/]+"
HOME_PATH = re.compile(
    r"(?i)(?:\b[a-z]:" + _SEP + "users" + _SEP + r"|(?<![\w.])/(?:users|home)/)"
    r"(?!username\b|<|\{|%|\$)[^\\/\s\"'`]+"
)

TEXT_EXT = (".py", ".md", ".toml", ".json", ".txt", ".srt", ".yml", ".yaml", ".ini", ".cfg")
# git が使えないときだけ見る場所（コードと文書・生成して追跡している manifest）
FALLBACK_DIRS = ["scripts", "tests", "data/testset", "claudedocs", ".github"]
FALLBACK_TOP = ["README.md", "main.py", "pyproject.toml", "pytest.ini"]


def _tracked_files():
    """git が追跡しているファイル（公開されるもの）を返す。git が使えなければ None。

    data/testset/manifest.json のように、スクリプトが書き出して追跡しているファイルも対象にする
    （--outdir に絶対パスを渡して生成すると、そのパスが manifest に入るため）。
    """
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [os.path.join(ROOT, p) for p in out.decode("utf-8").split("\0") if p]


def _files():
    tracked = _tracked_files()
    if tracked is not None:
        yield from (p for p in tracked if p.endswith(TEXT_EXT) and os.path.exists(p))
        return
    for d in FALLBACK_DIRS:
        for dirpath, _, names in os.walk(os.path.join(ROOT, d)):
            if "__pycache__" in dirpath:
                continue
            for n in names:
                if n.endswith(TEXT_EXT):
                    yield os.path.join(dirpath, n)
    for n in FALLBACK_TOP:
        p = os.path.join(ROOT, n)
        if os.path.exists(p):
            yield p


def test_pattern_catches_the_shapes_it_should():
    who = "someone"  # 例の行そのものが下の検査に引っかからないよう、名前を後から差し込む
    bad = ["C:\\Users\\" + who + "\\x", "c:/users/" + who + "/x", "/home/" + who + "/x", "/Users/" + who + "/x"]
    ok = [r"C:\Users\username\x", "/home/username/x", r"%USERPROFILE%\x", "~/x", "data/users.json"]
    assert all(HOME_PATH.search(s) for s in bad)
    assert not any(HOME_PATH.search(s) for s in ok)


def test_tracked_manifest_is_inspected():
    files = {os.path.relpath(p, ROOT).replace(os.sep, "/") for p in _files()}
    assert "data/testset/manifest.json" in files
    assert "scripts/make_test_audio.py" in files


def test_no_home_paths_in_repository_files():
    hits = []
    for path in _files():
        with open(path, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                if HOME_PATH.search(line):
                    hits.append(f"{os.path.relpath(path, ROOT)}:{i}: {line.strip()[:120]}")
    assert not hits, "個人のホームフォルダのパスが入っている:\n" + "\n".join(hits)
