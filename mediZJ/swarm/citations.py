"""工具引用的编号校验。只校验来源归属，证据能否支持论点由应答审查判断。"""

import re
from typing import Any, Iterator, Mapping

# 与客户端保持相同的展开预算。先在子任务局部展开，再映射，不能只替换区间端点。
_MAX_COUNT = 50
_MAX_LENGTH = 128
CITATION_RE = re.compile(r"\[([ \t]*[0-9][0-9,， \t–—-]*)\]")
# 跳过代码、追问标记、链接和 Markdown 引用定义。相邻的 [1][2] 是两条标注。
_TOKENS = re.compile(
    r"^ {0,3}(?P<fence>`{3}|~{3})[^\n]*(?:\n.*?(?:^ {0,3}(?P=fence)[^\n]*$|\Z)|\Z)"
    r"|<!--.*?(?:-->|\Z)"
    r"|`+[^\n`]*`+"
    r"|\\\["
    r"|^ {0,3}\[[^\]\n]+\]:[ \t]+[^\n]*"
    r"|!?\[(?:[^\[\]\n]|\[[^\[\]\n]*\])*\]\([^\n)]*\)"
    r"|\[[^0-9\[\]\n][^\[\]\n]*\]\[[0-9]+\]"
    r"|\[[0-9]+\]\[[^0-9\[\]\n][^\[\]\n]*\]"
    r"|https?://[^\s<>，。；、！？]+"
    r"|(?P<marker>" + CITATION_RE.pattern + r")",
    re.DOTALL | re.MULTILINE,
)


def _expand(marker: str) -> list[int]:
    body = marker[1:-1]
    if len(body) > _MAX_LENGTH:
        return []
    numbers: list[int] = []
    for part in re.split("[,，]", body):
        bounds = re.fullmatch(r"[ \t]*([0-9]+)(?:[ \t]*[-–—][ \t]*([0-9]+))?[ \t]*", part)
        if not bounds:
            return []
        start = int(bounds[1])
        end = int(bounds[2] or bounds[1])
        if start < 1 or end < start or end - start + 1 > _MAX_COUNT - len(numbers):
            return []
        numbers.extend(range(start, end + 1))
    return numbers


def _unique_sources(citations: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """同一编号对应不同来源时不猜测，也不让后写入的来源覆盖前者。"""
    sources: dict[int, dict[str, Any]] = {}
    conflicts: set[int] = set()
    for ref in citations or ():
        if not isinstance(ref, dict):
            continue
        index = ref.get("index")
        if type(index) is not int or index <= 0:
            continue
        if sources.setdefault(index, ref) != ref:
            conflicts.add(index)
    for index in conflicts:
        del sources[index]
    return sources


def _rewrite(text: str, mapping: Mapping[int, int]) -> str:
    def replace(match: re.Match[str]) -> str:
        marker = match["marker"]
        if not marker:
            return match[0]
        numbers = dict.fromkeys(mapping[n] for n in _expand(marker) if n in mapping)
        # 区间展开后可能超过单个标注的长度预算，分成相邻标注以保证再次解析结果一致。
        groups: list[str] = []
        for number in numbers:
            value = str(number)
            if groups and len(groups[-1]) + len(value) + 1 <= _MAX_LENGTH:
                groups[-1] += "," + value
            else:
                groups.append(value)
        return "".join(f"[{group}]" for group in groups)

    return _TOKENS.sub(replace, text) if text and "[" in text else text


def renumber_citations(text: str, citations: list[dict[str, Any]], indexes: Mapping[str, int]) -> str:
    """仅以当前子任务实际取回的 doc_id 为桥梁，将局部编号映射到全局编号。"""
    mapping = {}
    for index, ref in _unique_sources(citations).items():
        doc_id = ref.get("doc_id")
        if isinstance(doc_id, str) and doc_id and doc_id in indexes:
            mapping[index] = indexes[doc_id]
    return _rewrite(text, mapping)


def normalize_citations(text: str, citations: list[dict[str, Any]]) -> str:
    """清理最终回答中的无效标注。保留实际来源的编号和顺序，不重新编号。"""
    return _rewrite(text, {n: n for n in _unique_sources(citations)})


def citation_spans(text: str) -> Iterator[tuple[int, int, list[int]]]:
    """正文引用的位置和编号，忽略链接、追问与代码，允许逐处校验。"""
    for match in _TOKENS.finditer(text or ""):
        if match["marker"]:
            yield match.start(), match.end(), _expand(match["marker"])


def used_citation_indexes(text: str) -> set[int]:
    """返回正文引用的编号，忽略代码和追问中的数字。"""
    return {
        n for match in _TOKENS.finditer(text or "") if match["marker"]
        for n in _expand(match["marker"])
    }


def filter_used_citations(text: str, citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """保留正文用到的来源，不把稀疏的编号重排成连续值。"""
    if not citations:
        return []
    used = used_citation_indexes(text)
    return [ref for n, ref in _unique_sources(citations).items() if n in used]
