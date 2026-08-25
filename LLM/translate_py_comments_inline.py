import argparse
import io
import re
import tokenize
import time
from pathlib import Path

from deep_translator import GoogleTranslator


ROOT = Path(r"D:\4.source\Study\LLM\LLMs-from-scratch")
BATCH_SIZE = 40
PAUSE_SECONDS = 0.2
RETRY_PAUSE = 0.6
MAX_LINE_LEN = 500

translator = GoogleTranslator(source="en", target="ko")
cache: dict[str, str] = {}


def has_ascii(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def is_url_or_path(text: str) -> bool:
    s = text.strip()
    return bool(re.fullmatch(r"https?://\S+", s)) or s.startswith("http") or s.startswith("www.")


def should_translate(text: str) -> bool:
    if not text or not text.strip():
        return False
    if len(text) > MAX_LINE_LEN:
        return False
    if is_url_or_path(text):
        return False
    if not has_ascii(text):
        return False
    return True


def _translate_batch(texts: list[str]) -> list[str]:
    if not texts:
        return []

    missing = []
    idx_map: list[tuple[int, str]] = []
    out = ["" for _ in texts]

    for i, t in enumerate(texts):
        if t in cache:
            out[i] = cache[t]
            continue
        missing.append(t)
        idx_map.append((i, t))

    if not missing:
        return out

    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        try:
            translated_batch = translator.translate_batch(batch)
        except Exception:
            time.sleep(RETRY_PAUSE)
            try:
                translated_batch = translator.translate_batch(batch)
            except Exception:
                translated_batch = list(batch)

        for (global_i, original), translated in zip(idx_map[start : start + BATCH_SIZE], translated_batch):
            if not translated:
                translated = original
            if len(cache) < 100000:
                cache[original] = translated
            out[global_i] = translated

        time.sleep(PAUSE_SECONDS)

    return out


def split_comment(comment: str) -> tuple[str, str, str]:
    # '#' + optional spaces + body
    if not comment.startswith("#"):
        return "", "", comment

    prefix = "#"
    body = comment[1:]
    m = re.match(r"([ \t]*)(.*)", body)
    if not m:
        return "#", "", ""
    spaces = m.group(1)
    content = m.group(2)
    return prefix, spaces, content


def translate_comment(comment: str) -> str:
    if not should_translate(comment):
        return comment

    prefix, spaces, content = split_comment(comment)
    if not content.strip():
        return comment

    translated = _translate_batch([content])[0]
    if not translated:
        return comment

    return f"{prefix}{spaces}{translated}"


def process_python(path: Path) -> int:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines(keepends=True)
    if not any("#" in line for line in lines):
        return 0

    comment_locs: list[tuple[int, int, int, str, str]] = []

    tokens = tokenize.generate_tokens(io.StringIO(raw).readline)
    for tok in tokens:
        if tok.type != tokenize.COMMENT:
            continue
        if tok.start[0] != tok.end[0]:
            # 멀티라인 문자열처럼 동작하는 경우 건너뜀
            continue
        lineno, start_col = tok.start
        end_col = tok.end[1]
        comment = tok.string
        if not should_translate(comment):
            continue
        if is_url_or_path(comment):
            continue
        _, spaces, body = split_comment(comment)
        comment_locs.append((lineno - 1, start_col, end_col, body, spaces))
    if not comment_locs:
        return 0

    comments = [loc[3] for loc in comment_locs]
    translated_comments = _translate_batch(comments)

    changed = 0
    for idx, (lineno0, start_col, end_col, original_body, spaces) in enumerate(comment_locs):
        translated = translated_comments[idx]
        if not translated or translated == original_body:
            continue
        new_comment = f"#{spaces}{translated}"
        line = lines[lineno0]
        lines[lineno0] = f"{line[:start_col]}{new_comment}{line[end_col:]}"
        changed += 1

    if changed:
        path.write_text("".join(lines), encoding="utf-8")

    return changed


def collect_python_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    targets = paths if paths else [str(ROOT)]
    for target in targets:
        p = Path(target)
        if p.is_file() and p.suffix.lower() == ".py" and ".git" not in p.parts:
            files.append(p)
        elif p.is_dir():
            for child in p.rglob("*.py"):
                if child.is_file() and ".git" not in child.parts:
                    files.append(child)

    if not files:
        files = list(ROOT.rglob("*.py"))

    unique = {str(p): p for p in files}
    return [unique[k] for k in sorted(unique)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Python 코드의 주석을 한국어로 번역")
    parser.add_argument("--root", default=str(ROOT), help="기준 디렉터리")
    parser.add_argument("--paths", nargs="*", default=None, help="번역 대상 파일/디렉터리")
    args = parser.parse_args()

    target_paths = args.paths if args.paths else [args.root]
    files = collect_python_files(target_paths)
    total_changed = 0

    for i, file in enumerate(files, 1):
        changed = process_python(file)
        if changed:
            total_changed += changed
            print(f"[{i}/{len(files)}] {file} (+{changed}줄)")
        time.sleep(0.05)

    print(f"결과: 주석 라인 {total_changed}개 번역")


if __name__ == "__main__":
    main()
