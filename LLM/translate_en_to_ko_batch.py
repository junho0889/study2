import argparse
import re
import time
from pathlib import Path

from deep_translator import GoogleTranslator


ROOT = Path(r"D:\\4.source\\Study\\LLM\\LLMs-from-scratch")
MAX_LINE_LEN = 500
BATCH_SIZE = 40
PAUSE_SECONDS = 0.2
RETRY_PAUSE = 0.6

translator = GoogleTranslator(source="en", target="ko")
cache: dict[str, str] = {}


def has_ascii(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]", text))


def is_url_or_path(text: str) -> bool:
    s = text.strip()
    return bool(re.fullmatch(r"https?://\S+", s)) or s.startswith("http")


def should_translate(text: str) -> bool:
    if not text or not text.strip():
        return False
    if len(text) > MAX_LINE_LEN:
        return False
    if not has_ascii(text):
        return False
    if is_url_or_path(text):
        return False
    return True


def _translate_batch(texts: list[str]) -> list[str]:
    if not texts:
        return []

    # cache 먼저 조회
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
            if not translated or has_ascii(translated):
                translated = original
            if len(cache) < 10000:
                cache[original] = translated
            out[global_i] = translated

        time.sleep(PAUSE_SECONDS)

    return out


def translate_text(text: str) -> str:
    if not should_translate(text):
        return text

    # 단일 라인도 배치 유틸 활용(일관된 캐시 정책)
    return _translate_batch([text])[0]


def process_markdown(path: Path) -> int:
    raw = path.read_text(encoding="utf-8")
    if not has_ascii(raw):
        return 0

    lines = raw.splitlines(keepends=True)
    out: list[str] = list(lines)
    changed = 0

    in_fence = False
    fence_re = re.compile(r"^\s*```")
    inline_code_re = re.compile(r"`[^`\n]+`")

    candidates: list[str] = []
    candidate_idx: list[int] = []

    # 먼저 변환 대상 라인 수집
    protected: dict[int, dict[str, str]] = {}
    for i, raw_line in enumerate(lines):
        line = raw_line.rstrip("\n")
        if not line:
            continue
        if fence_re.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if is_url_or_path(line):
            continue

        placeholder: dict[str, str] = {}
        def protect(m: re.Match[str]) -> str:
            key = f"__CODE_{len(placeholder)}__"
            placeholder[key] = m.group(0)
            return key

        masked = inline_code_re.sub(protect, line)
        if should_translate(masked):
            protected[i] = placeholder
            candidate_idx.append(i)
            candidates.append(masked)

    translated = _translate_batch(candidates)

    for i, masked in zip(candidate_idx, translated):
        # 원형 문자열에서 플레이스홀더 복원
        restored = masked
        for key, value in protected[i].items():
            restored = restored.replace(key, value)

        eol = "\n" if lines[i].endswith("\n") else ""
        original = lines[i].rstrip("\n")

        if restored != original:
            out[i] = f"{restored}{eol}"
            changed += 1
        else:
            out[i] = lines[i]

    if changed:
        path.write_text("".join(out), encoding="utf-8")

    return changed


def process_python(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = 0
    out = []

    for line in lines:
        match = re.match(r"^(?P<indent>\s*)#(?P<comment>.*)$", line)
        if match:
            indent = match.group("indent")
            body = match.group("comment")
            stripped_body = body.lstrip()
            if should_translate(stripped_body):
                translated = translate_text(stripped_body)
            else:
                translated = stripped_body

            if translated != stripped_body:
                body_sep = " " if stripped_body and body.startswith(" ") else ""
                eol = "\n" if line.endswith("\n") else ""
                out.append(f"{indent}#{body_sep}{translated}{eol}")
                changed += 1
            else:
                out.append(line)
        else:
            out.append(line)

    if changed:
        path.write_text("".join(out), encoding="utf-8")

    return changed


def collect_files(paths: list[str], suffixes: set[str]) -> list[Path]:
    files: list[Path] = []
    for target in paths:
        p = Path(target)
        if p.is_file():
            if p.suffix.lower() in suffixes and ".git" not in p.parts:
                files.append(p)
            continue
        if p.is_dir():
            for child in p.rglob("*"):
                if child.is_file() and child.suffix.lower() in suffixes and ".git" not in child.parts:
                    files.append(child)

    if not files:
        for child in ROOT.rglob("*"):
            if child.is_file() and child.suffix.lower() in suffixes and ".git" not in child.parts:
                files.append(child)

    # 중복 제거 + 정렬
    unique = {str(p): p for p in files}
    return [unique[k] for k in sorted(unique)]


def run(paths: list[str] | None = None, exts: set[str] = {".py", ".md"}) -> tuple[int, int]:
    targets = paths if paths else [str(ROOT)]

    md_files = collect_files(targets, {".md"}) if ".md" in exts else []
    py_files = collect_files(targets, {".py"}) if ".py" in exts else []

    md_changed = 0
    py_changed = 0

    for i, p in enumerate(py_files, 1):
        changed = process_python(p)
        if changed:
            py_changed += changed
            print(f"[py {i}/{len(py_files)}] {p} (+{changed}줄)")
        time.sleep(0.05)

    for i, p in enumerate(md_files, 1):
        changed = process_markdown(p)
        if changed:
            md_changed += changed
            print(f"[md {i}/{len(md_files)}] {p} (+{changed}줄)")
        time.sleep(0.05)

    return py_changed, md_changed


def main() -> None:
    parser = argparse.ArgumentParser(description="텍스트와 코드 주석을 한국어로 번역")
    parser.add_argument("--root", default=str(ROOT), help="기준 디렉터리")
    parser.add_argument("--paths", nargs="*", default=None, help="번역 대상 파일/디렉터리")
    parser.add_argument(
        "--exts",
        nargs="*",
        default=[".md", ".py"],
        help="번역할 확장자 (예: --exts .md .py)",
    )
    args = parser.parse_args()

    target_paths = args.paths if args.paths else [args.root]
    exts = set(args.exts) if args.exts else {".md", ".py"}
    py_changed, md_changed = run(target_paths, exts)
    print(f"결과: py 주석 {py_changed}줄, markdown {md_changed}줄 번역")


if __name__ == "__main__":
    main()
