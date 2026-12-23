"""Clean and ANSI-colored text formatters for readable terminal / curl output."""

from __future__ import annotations

import re
from typing import List, Literal

FormatMode = Literal["clean", "color", "md", "raw"]

QUICK_CLEAN_SYSTEM_PROMPT = (
    "Trả lời rõ ràng, mạch lạc, dễ đọc trên màn hình terminal. "
    "Trả lời cùng ngôn ngữ với câu hỏi (ưu tiên tiếng Việt khi hỏi bằng tiếng Việt). "
    "Quy tắc trình bày:\n"
    "- Mở đầu ngắn gọn 1 câu tóm tắt trọng tâm (nếu câu hỏi cần giải thích).\n"
    "- Chia các ý rõ ràng bằng đánh số (1., 2., 3.) hoặc gạch đầu dòng (- ), có dòng trống giữa các phần.\n"
    "- Không dùng ký hiệu Markdown rối mắt như **, __, ###.\n"
    "- Nếu có lệnh hoặc code, đặt gọn trong khối riêng rõ ràng."
)

QUICK_MD_SYSTEM_PROMPT = (
    "Trả lời rõ ràng, có cấu trúc Markdown gọn gàng (tiêu đề ngắn, gạch đầu dòng, khối code rõ ràng), "
    "cùng ngôn ngữ với câu hỏi."
)

# ANSI escape codes for ?fmt=color
_RESET = "\033[0m"
_BOLD = "\033[1m"
_CYAN_BOLD = "\033[1;36m"
_YELLOW = "\033[33m"
_GREEN = "\033[32m"
_DIM = "\033[2m"

_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_BULLET_RE = re.compile(r"^(\s*)[*+-]\s+(.*)$")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


def _format_inline(line: str, color: bool) -> str:
    line = _LINK_RE.sub(r"\1 (\2)", line)

    if color:
        line = _BOLD_RE.sub(
            lambda m: f"{_BOLD}{m.group(1) or m.group(2)}{_RESET}",
            line,
        )
        line = _INLINE_CODE_RE.sub(lambda m: f"{_YELLOW}{m.group(1)}{_RESET}", line)
    else:
        line = _BOLD_RE.sub(lambda m: m.group(1) or m.group(2), line)
        line = _INLINE_CODE_RE.sub(lambda m: m.group(1), line)
    return line


def _format_table_block(rows: List[str], color: bool) -> List[str]:
    parsed: List[List[str]] = []
    for row in rows:
        if _TABLE_SEP_RE.match(row):
            continue
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        parsed.append([_format_inline(c, color=False) for c in cells])

    if not parsed:
        return []

    num_cols = max(len(r) for r in parsed)
    for r in parsed:
        while len(r) < num_cols:
            r.append("")

    widths = [max(len(r[i]) for r in parsed) for i in range(num_cols)]
    out: List[str] = []
    for idx, r in enumerate(parsed):
        formatted = "  |  ".join(r[i].ljust(widths[i]) for i in range(num_cols)).rstrip()
        if idx == 0 and color:
            out.append(f"{_BOLD}{formatted}{_RESET}")
        else:
            out.append(formatted)
        if idx == 0 and len(parsed) > 1:
            sep = "--+--".join("-" * w for w in widths)
            out.append(f"{_DIM}{sep}{_RESET}" if color else sep)
    return out


def format_terminal_text(text: str, mode: FormatMode = "clean") -> str:
    """Format model response into clean, structured text suitable for curl / terminal display."""
    if not text or mode in ("md", "raw"):
        return text

    color = mode == "color"
    lines = text.replace("\r\n", "\n").split("\n")
    result: List[str] = []
    in_code = False
    code_lang = ""
    i = 0

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        # Fenced code blocks: keep code completely untouched
        if stripped.startswith("```"):
            if not in_code:
                in_code = True
                code_lang = stripped[3:].strip()
                header = f"--- {code_lang} ---" if code_lang else "--- code ---"
                result.append(f"{_DIM}{header}{_RESET}" if color else header)
            else:
                in_code = False
                code_lang = ""
                result.append(f"{_DIM}---{_RESET}" if color else "---")
            i += 1
            continue

        if in_code:
            result.append(f"  {raw}")
            i += 1
            continue

        # Markdown table block detection
        if (
            "|" in raw
            and i + 1 < len(lines)
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            table_lines = [raw, lines[i + 1]]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                table_lines.append(lines[i])
                i += 1
            result.extend(_format_table_block(table_lines, color=color))
            continue

        if _HR_RE.match(raw):
            rule = "────────────────────────────────────────"
            result.append(f"{_DIM}{rule}{_RESET}" if color else rule)
            i += 1
            continue

        heading_match = _HEADING_RE.match(raw)
        if heading_match:
            title = _format_inline(heading_match.group(2), color=False)
            if result and result[-1] != "":
                result.append("")
            if color:
                result.append(f"{_CYAN_BOLD}{title}{_RESET}")
            else:
                result.append(f"[{title}]")
            i += 1
            continue

        bullet_match = _BULLET_RE.match(raw)
        if bullet_match:
            indent = bullet_match.group(1)
            body = _format_inline(bullet_match.group(2), color=color)
            marker = f"{_GREEN}•{_RESET}" if color else "-"
            result.append(f"{indent}{marker} {body}")
            i += 1
            continue

        if not stripped:
            if result and result[-1] != "":
                result.append("")
            i += 1
            continue

        result.append(_format_inline(raw, color=color))
        i += 1

    # Collapse trailing blank lines
    while result and result[-1] == "":
        result.pop()
    return "\n".join(result)
