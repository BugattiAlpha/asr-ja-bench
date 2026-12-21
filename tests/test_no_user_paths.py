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
# 名前がそこで終わる（文字・数字・「.」「-」が続かない）ことを表す。public.backup や username2 は別の名前
_END = r"(?![\w.\-])"
# 伏せ字（username ちょうど）と、変数・プレースホルダ（<名前>・{x}・%X%・$X）は除く
_STOP = r"(?:username" + _END + r"|<|\{|%|\$)"
# Windows: ドライブ名つき・大文字小文字を区別しない。共有のフォルダ（名前ちょうど）は除く
# ユーザー名は文字か数字で始まるもの（「。」などの記号で始まる並びは名前とみなさない）
WIN_HOME = re.compile(
    r"(?i)\b[a-z]:" + _SEP + "users" + _SEP
    + r"(?!(?:public|default|default user|all users)" + _END + "|" + _STOP + r")\w[^\\/\s\"'`]*"
)
# macOS・Linux: 大文字小文字を区別する（Web の /users/ は対象外）。共有の /Users/Shared は macOS だけの例外
# 直前が「:」のもの（C:/Users/... のようにスラッシュで書いた Windows のパス）は Windows の形で見るので除く
MAC_HOME = re.compile(r"(?<![\w.:])/Users/(?!Shared" + _END + "|" + _STOP + r")\w[^/\s\"'`]*")
LINUX_HOME = re.compile(r"(?<![\w.:])/home/(?!" + _STOP + r")\w[^/\s\"'`]*")


def has_home_path(line: str) -> bool:
    return bool(WIN_HOME.search(line) or MAC_HOME.search(line) or LINUX_HOME.search(line))


def _printable_ratio(text: str) -> float:
    return sum(ch.isprintable() or ch in "\r\n\t" for ch in text) / max(1, len(text))


def decode_text(data: bytes) -> str | None:
    """テキストなら文字列にする。UTF-16（BOM あり・なし）も読む。バイナリなら None。

    BOM の無い UTF-16 は、NUL の割合や位置では決めない。日本語が多いと NUL は ASCII の文字のぶんしか
    無く、「一」（U+4E00）のように下位バイトが 0 の文字は反対側にも NUL を作るため。LE と BE の両方で
    読んでみて、読める文字の割合が高いほうを採る。どちらも 95% に届かなければバイナリとみなす
    （バイナリや逆の並びで読んだ日本語は、対にならない代用文字や私用領域の文字だらけになる）。
    """
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    if b"\x00" not in data:
        return data.decode("utf-8", errors="replace")
    if len(data) % 2:
        return None
    # 同点（ASCII だけのファイルは、逆の並びで読んでも読める文字になる）のときは、NUL の位置で決める。
    # UTF-16LE なら ASCII の文字の NUL は奇数番目、BE なら偶数番目に並ぶ
    odd, even = data[1::2].count(0), data[0::2].count(0)
    best, best_key = None, (0.0, 0)
    for enc, parity in (("utf-16-le", odd - even), ("utf-16-be", even - odd)):
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        key = (_printable_ratio(text), parity)
        if best is None or key > best_key:
            best, best_key = text, key
    return best if best is not None and best_key[0] >= 0.95 else None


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


# git が使えないとき（ソースの zip など）に見る場所。公開しているフォルダだけにする。
# 仮想環境・出力先（data/outputs など）・録音由来の手元のデータは、追跡していないので見ない。
FALLBACK_DIRS = ["scripts", "tests", ".github", "claudedocs", "data/testset", "data/results"]


def _files(tracked=None):
    tracked = _tracked_files() if tracked is None else tracked
    if tracked:
        yield from (p for p in tracked if os.path.isfile(p))
        return
    for name in os.listdir(ROOT):
        p = os.path.join(ROOT, name)
        if os.path.isfile(p):
            yield p
    for d in FALLBACK_DIRS:
        for dirpath, dirnames, names in os.walk(os.path.join(ROOT, d)):
            dirnames[:] = [x for x in dirnames if x != "__pycache__"]
            for n in names:
                yield os.path.join(dirpath, n)


def test_pattern_catches_the_shapes_it_should():
    who = "someone"  # 例の行そのものが下の検査に引っかからないよう、名前を後から差し込む
    bad = ["C:\\Users\\" + who + "\\x", "c:/users/" + who + "/x", "/home/" + who + "/x", "/Users/" + who + "/x",
           "C:\\Users\\" + who]
    ok = ["C:\\Users\\username\\x", "/home/username/x", "%USERPROFILE%\\x", "~/x", "data/users.json",
          "C:\\Users\\Public\\Documents", "C:\\Users\\Default\\x", "/Users/Shared/x", "/users/settings",
          "https://example.com/users/" + who, "C:\\Users\\Public・", "/home/。",
          "C:/Users/" + "Public" + "/Documents", "c:/users/default/x"]  # スラッシュで書いた Windows の共有フォルダ
    bad += ["C:\\Users\\" + "Public" + "ity\\x", "/Users/" + "Shared" + "user/x"]  # 共有名で始まるだけの個人名は拾う
    # 伏せ字・共有名に何かが続く名前と、Linux のホームの Shared という名前は、個人のフォルダとして拾う
    bad += ["/home/" + "username" + "2/x", "C:\\Users\\" + "public" + ".backup\\x", "/home/" + "Shared" + "/x",
            "C:\\Users\\" + "username" + ".old\\x"]
    assert all(has_home_path(s) for s in bad), [s for s in bad if not has_home_path(s)]
    assert not any(has_home_path(s) for s in ok), [s for s in ok if has_home_path(s)]


def test_utf16_text_is_read_and_binary_is_skipped():
    line = "C:\\Users\\" + "someone" + "\\x"
    assert has_home_path(decode_text(codecs.BOM_UTF16_LE + line.encode("utf-16-le")) or "")
    assert has_home_path(decode_text(line.encode("utf-16-le")) or "")
    assert decode_text(bytes(range(256)) * 4) is None
    # BOM の無い、日本語が多い UTF-16（NUL は ASCII のぶんだけ）も読む
    ja = "日本語の文章がしばらく続いたあとに、パスが一つだけ出てくる。" * 8 + line
    for enc in ("utf-16-le", "utf-16-be"):
        assert has_home_path(decode_text(ja.encode(enc)) or ""), enc
    # ASCII だけの UTF-16 は LE・BE のどちらで読んでも読める文字になるので、NUL の位置で決める
    ascii_only = "C:/Users/" + "example" + "/x"  # 改行を入れると逆の並びで読めない文字ができて同点にならない
    for enc in ("utf-16-le", "utf-16-be"):
        assert has_home_path(decode_text(ascii_only.encode(enc)) or ""), "ASCII " + enc


def test_fallback_without_git_skips_untracked_places():
    # git が使えないときは、仮想環境や出力先を見ない
    rel = {os.path.relpath(p, ROOT).replace(os.sep, "/") for p in _files(tracked=[])}
    assert "README.md" in rel and "scripts/run_whisper.py" in rel
    assert not any(p.startswith((".venv", "data/outputs", "data/mictest", "data/speed_results")) for p in rel)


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
