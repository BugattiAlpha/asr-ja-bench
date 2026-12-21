"""公開リポジトリのファイルに、個人のホームフォルダの絶対パスが入っていないことを確かめる。

2026-12-21 まで、3 つのファイルが筆者の Windows のユーザー名入りのパスで兄弟フォルダを指していた。
同じ書き方を戻さないためのテスト。見るのは Windows（C:\\Users\\<名前>）・macOS（/Users/<名前>）・
Linux（/home/<名前>）の形。共有のフォルダ（C:\\Users\\Public・/Users/Shared など）と、
Web のパス（/users/settings のような小文字の /users/）は個人のフォルダではないので対象外。
見るのは git が追跡している全ファイル（公開されるもの）。UTF-16 のテキストも読み、バイナリは飛ばす。
"""

from __future__ import annotations

import codecs
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# このファイル自身が引っかからないよう、パターンは部品から組み立てる
_SEP = r"[\\/]+"
_STOP = r"(?:username|<|\{|%|\$)"
# Windows: ドライブ名つき・大文字小文字を区別しない。共有のフォルダは除く
# ユーザー名は文字か数字で始まるもの（「。」などの記号で始まる並びは名前とみなさない）
WIN_HOME = re.compile(
    r"(?i)\b[a-z]:" + _SEP + "users" + _SEP
    + r"(?!(?:public|default|default user|all users)(?!\w)|" + _STOP + r")\w[^\\/\s\"'`]*"
)
# macOS・Linux: 大文字小文字を区別する（/Users/ と /home/。Web の /users/ は対象外）。共有のフォルダは除く
UNIX_HOME = re.compile(
    r"(?<![\w.])/(?:Users|home)/(?!Shared(?!\w)|" + _STOP + r")\w[^/\s\"'`]*"
)


def has_home_path(line: str) -> bool:
    return bool(WIN_HOME.search(line) or UNIX_HOME.search(line))


def decode_text(data: bytes) -> str | None:
    """テキストなら文字列にする。UTF-16（BOM あり・なし）も読む。バイナリなら None。"""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    if b"\x00" in data:
        odd = data[1::2].count(0) / max(1, len(data) // 2)
        even = data[0::2].count(0) / max(1, len(data) // 2)
        if odd > 0.3 and even < 0.05:
            return data.decode("utf-16-le", errors="replace")
        if even > 0.3 and odd < 0.05:
            return data.decode("utf-16-be", errors="replace")
        return None
    return data.decode("utf-8", errors="replace")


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
        yield from (p for p in tracked if os.path.isfile(p))
        return
    # git が使えないときは、隠しフォルダ・仮想環境・キャッシュを除いて全部を見る
    for dirpath, dirnames, names in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        for n in names:
            yield os.path.join(dirpath, n)


def test_pattern_catches_the_shapes_it_should():
    who = "someone"  # 例の行そのものが下の検査に引っかからないよう、名前を後から差し込む
    bad = ["C:\\Users\\" + who + "\\x", "c:/users/" + who + "/x", "/home/" + who + "/x", "/Users/" + who + "/x",
           "C:\\Users\\" + who]
    ok = ["C:\\Users\\username\\x", "/home/username/x", "%USERPROFILE%\\x", "~/x", "data/users.json",
          "C:\\Users\\Public\\Documents", "C:\\Users\\Default\\x", "/Users/Shared/x", "/users/settings",
          "https://example.com/users/" + who, "C:\\Users\\Public・", "/home/。"]
    bad += ["C:\\Users\\" + "Public" + "ity\\x", "/Users/" + "Shared" + "user/x"]  # 共有名で始まるだけの個人名は拾う
    assert all(has_home_path(s) for s in bad), [s for s in bad if not has_home_path(s)]
    assert not any(has_home_path(s) for s in ok), [s for s in ok if has_home_path(s)]


def test_utf16_text_is_read_and_binary_is_skipped():
    line = "C:\\Users\\" + "someone" + "\\x"
    assert has_home_path(decode_text(codecs.BOM_UTF16_LE + line.encode("utf-16-le")) or "")
    assert has_home_path(decode_text(line.encode("utf-16-le")) or "")
    assert decode_text(bytes(range(256)) * 4) is None


def test_tracked_files_are_all_inspected():
    files = {os.path.relpath(p, ROOT).replace(os.sep, "/") for p in _files()}
    for name in ["data/testset/manifest.json", "scripts/make_test_audio.py", "uv.lock", "README.md"]:
        assert name in files, name


def test_no_home_paths_in_repository_files():
    hits = []
    for path in _files():
        with open(path, "rb") as fh:
            text = decode_text(fh.read())
        if text is None:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if has_home_path(line):
                hits.append(f"{os.path.relpath(path, ROOT)}:{i}: {line.strip()[:120]}")
    assert not hits, "個人のホームフォルダのパスが入っている:\n" + "\n".join(hits)
