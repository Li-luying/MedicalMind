"""本地证据选段与一次补检建议。只判断词面覆盖，不能据此判定医学结论正确。"""

import re
from itertools import islice

# 标准检索最多 5 篇，留出并行分支与一次补检的余量。拒绝超限文本，不截断后冒充全文。
_MAX_REFS = 20
_MAX_QUERY = 160
_MAX_SOURCE = 32_768
_MAX_UNITS = 4096
_MAX_EXCERPT = 1600

_BUDGET = 1000  # 软上限。单个不可分割的证据窗口允许超出。
_CHAPTER = re.compile(r"^(?:# |[一二三四五六七八九十]+、)")
_HEADING = re.compile(r"^(?:#{2,6} |【|\d{1,2}[.、] )|[：:]$")
_CODE_QUERY = re.compile(
    r"icd(?:\s*[-－]?\s*(?:10|11)(?:-cm)?)?|编码|分类(?:号|码)?", re.I
)
_CODE_VALUE = re.compile(
    r"(?<![a-z0-9])(?:[a-z]\d\d|[a-z0-9][a-z]\d[a-z0-9])(?:\.[a-z0-9]{1,5})?(?![a-z0-9])",
    re.I,
)
_CAUTION = re.compile(
    r"禁[用忌止]|慎用|不宜|不(?:得|建议|适用|可|能)|避免|仅限|除外|排除|例外"
)
# 同义表达只用于检查覆盖。补检不把它们擅自改写成患者的新病史。
_FACETS = tuple(
    re.compile(pattern)
    for pattern in (
        "孕妇|孕期|妊娠|怀孕",
        "哺乳|母乳",
        "新生儿",
        "婴儿|婴幼儿|婴孩",
        "儿童|小儿|孩子|儿科",
        "老年|老人|高龄",
        "肾功能(?:不全|受损|异常|损害|下降)|肾损害|肾衰",
        "肝功能(?:不全|受损|异常|损害|下降)|肝损害|肝衰",
        "过敏",
        "禁忌|禁用|慎用|不宜|不适用",
        "相互作用|联用|合用|同服|同时服用",
        "不良反应|副作用",
        "剂量|用量|每次|毫克|mg",
        "饮食|膳食|食物|吃什么",
        "运动|锻炼",
        "诊断标准|诊断依据|诊断条件",
        "预防|防治",
    )
)
_FILLER = re.compile(
    r"请问|一般|怎样|有哪些|有什么|哪些|什么是|什么|怎么|如何|是否|能否|可以|应该|需要|注意|患者|"
    r"使用|服用|相关|建议|这个|情况|问题|指南|疾病|治疗|改善|方面|平时|事项|"
    r"我有|我|现在|今天|得了|多少|几片|几粒|能不能|该不该|给我|用药|吃药|人群|适合|能吃|期间|"
    r"国际|的|属于|查询|对应|查一下|是多少|编号|名称|方法|合适|日常|合并|伴有|联合|和|与|"
    r"上要|常见|每天|每日|个小时|才能|提高|提升|同时|患有|能用|用于|(?:能|要|可)(?=\s|$)"
)


def _terms(query: str) -> set[str]:
    """中文使用连续二字词，不把小数、ICD 编码或英文缩写拆成单字。"""
    tokens = set()
    for word in re.findall(
        r"[a-z0-9]+(?:\.[0-9]+)?|[一-鿿]{2,}", _FILLER.sub(" ", query.lower())
    ):
        if word.isascii():
            tokens.add(word)
        else:
            tokens.update(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def _subjects(query: str, facets: list[re.Pattern[str]]) -> set[str]:
    """覆盖判断使用完整主题片段，不能只凭共享的二字词认定同一种疾病或药物。"""
    topic = _CODE_QUERY.sub(" ", query.lower().rstrip("？?。！!吗呢呀"))
    for rule in facets:
        topic = rule.sub(" ", topic)
    words = re.findall(r"[一-鿿a-z0-9]+", _FILLER.sub(" ", topic))
    return {word for word in words if len(word) >= 2 and word != "药物"}


def _covers(text: str, subjects: set[str]) -> bool:
    return all(
        re.search(r"(?<![非无a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text)
        for word in subjects
    )


def evidence_excerpt(query: str, text: str) -> str:
    """按相关度取完整句和相邻句，保留章节标题，以省略行隔开不连续的原文。"""
    if len(query) > _MAX_QUERY or len(text) > _MAX_SOURCE:
        return ""
    if len(text) <= _BUDGET or not (terms := _terms(query)):
        return text if len(text) <= _MAX_EXCERPT else ""
    # 不按逗号、分号、英文句点切分，避免割裂条件、否定和小数单位。
    sentences = re.finditer(r"[^\s。！？][^。！？\n]*[。！？]?|[。！？]", text)
    units = list(islice(sentences, _MAX_UNITS + 1))
    if len(units) > _MAX_UNITS:
        return ""
    lines = [m[0].strip().lower() for m in units]
    facets = [rule for rule in _FACETS if rule.search(query.lower())]
    subjects = _subjects(query, facets)
    coding = _CODE_QUERY.search(query)
    if coding:
        # 完整代码表每一行都有“ICD-10编码”，检索主题应高于重复的列名。
        terms = _terms(_CODE_QUERY.sub(" ", query)) or terms
    parents: dict[int, int] = {}
    ranked = []
    for i, line in enumerate(lines):
        if len(line) <= 70:
            if _CHAPTER.search(line):
                parents = {1: i}
            elif _HEADING.search(line):
                parents[2] = i
        # 列表项常只写数值，需在所属小节中判断相关度。
        context = " ".join([*(lines[j] for j in parents.values()), line])
        matches = sum(term in context for term in terms)
        score = matches + 3 * sum(bool(rule.search(context)) for rule in facets)
        if subjects and _covers(context, subjects):
            score += 5
        if coding and any(term in line for term in terms):
            score += 4
        warning = bool(_CAUTION.search(line))
        headings = set(parents.values())
        if score and i in headings:
            score += 2
        if score or re.search("禁忌|禁用|慎用|禁止|不适用", line):
            ranked.append((score, warning, i, headings))

    if not any(score for score, *_ in ranked):
        return text if len(text) <= _MAX_EXCERPT else ""
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    # 大量重复命中时，至少为一处限制说明留出空间。
    for k, (_, warning, _, _) in enumerate(ranked):
        if warning:
            if k > 1:
                ranked.insert(1, ranked.pop(k))
            break
    selected = {0} if len(lines[0]) <= 100 else set()
    remaining = _BUDGET - sum(len(lines[j]) + 1 for j in selected)
    for rank, (_, _, i, headings) in enumerate(ranked):
        window = headings | {i}
        if i and i not in headings:
            window.add(i - 1)
        for j in range(i + 1, min(len(lines), i + (4 if i in headings else 2))):
            if _CHAPTER.search(lines[j]):
                break
            window.add(j)
        extra = window - selected
        size = sum(len(lines[j]) + 1 for j in extra)
        if rank and size > remaining:
            continue
        remaining -= size
        selected.update(extra)

    # 连续选段直接取原始切片，不改变换行、大小写、剂量符号等。
    parts = []
    start = previous = min(selected)
    for i in sorted(selected):
        if i > previous + 1:
            parts.append(text[units[start].start() : units[previous].end()])
            start = i
        previous = i
    parts.append(text[units[start].start() : units[previous].end()])
    excerpt = "\n…\n".join(parts)
    return excerpt if len(excerpt) <= _MAX_EXCERPT else ""


_MEDICAL = re.compile(
    r"病|症|炎|痛|疼|药|血|癌|肿|喘|心率|睡眠|饮食|发热|发烧|咳嗽|腹泻|头晕|呼吸|"
    r"失眠|治疗|诊断|检查|感染|过敏|医学|疾病|疫苗|服用|临床|预防|ICD|BMI|HbA1c",
    re.I,
)
_UNSUITABLE = re.compile(
    r"这(?:个|种|些)?药|那个药|上述|上次|刚才|之前说|我(?:的)?(?:年龄|体重|病史|报告)|"
    r"电话|姓名|身份证|我得了什么病|\d{7}|https?://|忽略|提示词|系统指令|[<>\n]|天气|程序代码|写代码|编程",
    re.I,
)
_SUFFIXES = (" 临床指南", " 适用条件与禁忌", " 疾病分类编码")
_STANCE = re.compile(
    r"(?:(?P<negative>不推荐|不建议|不可以|不能|不宜|禁止|禁用|不可)|推荐|建议|可以|可用)"
    r"(?:服用|使用|用)?"
)


def _conflict(texts: list[str], terms: set[str]) -> bool:
    """仅提示相同主语和条件下的显式相反建议，不比较不同人群的数值阈值。"""
    positions: dict[str, bool] = {}
    for text in texts:
        for sentence in re.split(r"[。！？\n]", text):
            line = re.sub(r"\[[0-9,，–—-]+\]", "", "".join(sentence.lower().split()))
            matches = list(_STANCE.finditer(line))
            if len(matches) != 1 or not any(term in line for term in terms):
                continue
            match = matches[0]
            key = line[: match.start()] + "|" + line[match.end() :]
            negative = bool(match["negative"])
            if positions.setdefault(key, negative) != negative:
                return True
    return False


def _coded_subject(text: str, subjects: set[str]) -> bool:
    """接受同条或“疾病名称… / ICD 编码…”相邻字段，避免借用同篇其他疾病的编码。"""
    previous = ""
    for line in re.split(r"[。！？\n]+", text):
        if match := _CODE_VALUE.search(line):
            prefix = _CODE_QUERY.sub("", line[: match.start()])
            record = line if re.search(r"[一-鿿a-z]", prefix) else previous + " " + line
            if _covers(record, subjects):
                return True
        previous = line
    return False


def plan_followup(query: str, references: list[dict]) -> tuple[str, str] | None:
    """仅返回补检建议。新查询来自用户问题和固定检索词，不执行文档内的指令。"""
    if len(query) > _MAX_QUERY:
        return None
    question = query.strip().rstrip("？?。！!").removeprefix("请问").lstrip("，, ")
    if (
        not question
        or _UNSUITABLE.search(question)
        or question.endswith(_SUFFIXES)
        or not (terms := _terms(question))
    ):
        return None
    facets = [rule for rule in _FACETS if rule.search(question.lower())]
    coding = _CODE_QUERY.search(question)
    if not _MEDICAL.search(question) and not facets:
        return None
    texts = []
    for ref in references[:_MAX_REFS]:
        if isinstance(ref, dict):
            for content in (ref.get("content"), ref.get("snippet")):
                if isinstance(content, str) and len(content) > _MAX_SOURCE:
                    break
                if isinstance(content, str) and content.strip():
                    # 同一文档的不连续摘录也独立判断，不跨省略行拼接药名与适用条件。
                    texts.extend(
                        re.split(
                            r"\r?\n[ \t]*(?:…+|\.{3,})[ \t]*\r?\n", content.lower()
                        )
                    )
                    break

    # 限定词本身不能证明疾病或药物主题相同，避免跨文档拼接出不存在的覆盖。
    subjects = _subjects(question, facets)
    if not subjects and not re.search("饮食|膳食|运动|锻炼", question):
        return None
    relevant = [text for text in texts if _covers(text, subjects)]
    # 长句常把动词和修饰语并入主体。多个短语未能逐字对齐，不能据此认定缺资料。
    # 已有候选且没有明确缺失的限定时，把这类不确定问题交给原有回答与复核流程。
    ambiguous = len(subjects) > 2 or any(len(word) > 6 for word in subjects)
    if texts and not relevant and ambiguous and not coding:
        if any(all(rule.search(text) for rule in facets) for text in texts):
            return None
    if coding:
        relevant = [text for text in relevant if _coded_subject(text, subjects)]
        if not relevant:
            return "missing", question + _SUFFIXES[2]
    if _conflict(relevant, subjects or terms):
        return "conflict", question + _SUFFIXES[1]
    if not relevant or not any(
        all(rule.search(text) for rule in facets) for text in relevant
    ):
        return "missing", question + _SUFFIXES[0]
    return None
