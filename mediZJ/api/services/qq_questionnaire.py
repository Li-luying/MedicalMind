"""将网页问卷逐题呈现为 QQ 纯文本，答案沿用 q0、q1 等原始键。"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from mediZJ.api.services.qq_group_policy import contains_private, emergency

_SENSITIVE_QUESTION = re.compile(
    r"姓名|真名|全名|身份证|证件号|出生日期|生日|电话|手机号|联系方式|微信号|邮箱|住址|家庭地址|"
    r"详细地址|病历号|就诊号|住院号|医保号|社保号|银行卡|验证码|密码|上传|发.{0,4}(?:照片|图片|检查单|报告单)"
)
_UNSAFE = re.compile(r"<[^>]*>|@|https?://|www\.|\[CQ:|\[\[MEDICAL\]\]", re.I)
_SELECT = re.compile(
    r"(?:[a-z]{1,12}|\d{1,2})(?:[\s,、/+和]+(?:[a-z]{1,12}|\d{1,2}))*", re.I
)
_SKIP = frozenset({"跳过", "跳过本题", "不回答", "不方便说", "不想说"})
_YES = frozenset({"有", "有的", "是", "是的", "对", "会", "是这样", "出现过", "有过"})
_NEGATIVE = re.compile(r"^(?:没有|否认|无(?:上述|以上|明显)?|没出现|从未|均无|都没有)")
# 只有题干和本人的短回答同时匹配才进入问卷，例如地点题的“肚脐周围”。
_ANSWER_HINTS = (
    (
        r"多久|持续|时间|何时|开始|几天|发作|频率",
        r"(?:大约|大概|差不多|将近|快|已有|有|约|从|每天|每隔|已经|就)?(?:[零一二三四五六七八九十百两半几数\d.]+\s*(?:分[钟]?|小时|天|个?月|周|年|次)|刚才|今早|昨晚|[今昨前]天|上周)",
    ),
    (
        r"部位|位置|哪里|哪儿|哪边|哪一[块侧]|哪[个里]",
        r"(?:左|右|上|下|正中|两侧|后脑|太阳穴|额头|眼|耳|鼻|喉|咽|颈|脖|肩|胳膊|手|脚|膝|腿|胸|前胸|背|腰|肚|小腹|腹|胃|心口|全身|四肢|头顶|头部|说不清|不固定)",
    ),
    (
        r"诱因|什么情况|加重|缓解|进食|饭前|饭后|有关",
        r"(?:饭前|饭后|吃完|空腹|饿了|躺[下着]|站[起着]|起床|翻身|活动|跑步|休息|按压|喝水|深呼吸|运动|无明显)",
    ),
    (
        r"程度|性质|什么样|什么感觉|哪种感觉",
        r"(?:比较|有一点|很|像|有些|有点|稍微)?(?:一阵|钝|刺|胀|绞|闷|酸|紧|轻|中等|剧烈|重|灼热|麻|隐隐|跳动|能忍)",
    ),
    (
        r"体温|多少度|心率|血压|血糖|体重|身高|岁|年龄",
        r"(?:大约|大概|差不多|约)?\d{1,3}(?:\.\d{1,2})?\s*(?:°C|度|岁|周岁|斤|kg|cm|mmHg|次|公斤|厘米|斤|/\d+)",
    ),
)
_SHORT_ANSWERS = tuple(
    (re.compile(question), re.compile(answer, re.I))
    for question, answer in _ANSWER_HINTS
)


class InvalidQuestionnaire(ValueError):
    """拒绝向群内展示无法安全转换的内容。"""


class EmergencyAnswer(ValueError):
    """选择的选项或肯定性回答命中高风险，停止问卷。"""


def _safe_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        raise InvalidQuestionnaire
    text = " ".join(value.split())
    if (
        not text
        or len(text) > limit
        or contains_private(text)
        or _UNSAFE.search(text)
        or _SENSITIVE_QUESTION.search(text)
    ):
        raise InvalidQuestionnaire
    return text


@dataclass(frozen=True, repr=False)
class Item:
    title: str
    multiple: bool
    choices: tuple[str, ...]
    descriptions: tuple[str, ...]

    @classmethod
    def parse(cls, row: dict) -> Item:
        if not isinstance(row, dict) or row.get("type") not in {
            "enum",
            "multi",
            "input",
        }:
            raise InvalidQuestionnaire
        title = _safe_text(row.get("text"), 240)
        _safe_text(row.get("header") or title, 240)
        options = row.get("options", [])
        if (
            not isinstance(options, list)
            or len(options) > 12
            or not all(isinstance(o, dict) for o in options)
        ):
            raise InvalidQuestionnaire
        choices = tuple(_safe_text(o.get("label"), 80) for o in options)
        descriptions = tuple(
            _safe_text(o["description"], 140) if o.get("description") else ""
            for o in options
        )
        return cls(title, row["type"] == "multi", choices, descriptions)

    def decode(self, raw: str) -> str | list[str] | None:
        text = unicodedata.normalize("NFKC", raw).strip().strip("。！!")
        if not text:
            return None
        if text in _SKIP:
            return "未回答"
        selected: list[int] = []
        if text in self.choices:
            selected = [self.choices.index(text)]
        elif self.choices and len(text) <= 48 and _SELECT.fullmatch(text):
            for token in re.findall(r"[a-zA-Z]|\d{1,2}", text.upper()):
                number = int(token) - 1 if token.isdigit() else ord(token) - ord("A")
                if not 0 <= number < len(self.choices):
                    return None
                if number not in selected:
                    selected.append(number)
            if len(selected) > 1 and not self.multiple:
                return None
        values = [self.choices[i] for i in selected] or [text]
        for value in values:
            # 不能只检查表面上的 A/B。某些题目的危险信号只写在题干中。
            if emergency(value) and not _NEGATIVE.match(value):
                raise EmergencyAnswer
            if value in _YES and emergency(self.title):
                raise EmergencyAnswer
        if any(
            emergency(self.descriptions[i]) and not _NEGATIVE.match(self.choices[i])
            for i in selected
            if self.descriptions[i]
        ):
            raise EmergencyAnswer
        return values if self.multiple else values[0]


@dataclass(repr=False)
class GroupQuestionnaire:
    items: tuple[Item, ...]
    answers: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, data: dict) -> GroupQuestionnaire:
        rows = data.get("questions") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not 1 <= len(rows) <= 5:
            raise InvalidQuestionnaire
        return cls(tuple(Item.parse(row) for row in rows))

    @property
    def current(self) -> Item:
        return self.items[len(self.answers)]

    def display(self) -> str:
        item = self.current
        lines = [f"补充信息 {len(self.answers) + 1}/{len(self.items)}  {item.title}"]
        for i, (label, description) in enumerate(zip(item.choices, item.descriptions)):
            suffix = f"（{description}）" if description else ""
            lines.append(f"{chr(65 + i)}. {label}{suffix}")
        hint = (
            "可多选，如 A、C，也可直接描述" if item.multiple else "回复字母或直接描述"
        )
        lines.append(
            (hint if item.choices else "请直接描述")
            + "。可回复「跳过」或「结束问诊」。未识别时请加上「417」再回答。"
        )
        return "\n".join(lines)

    def accepts_short_reply(self, text: str) -> bool:
        return bool(
            text in _SKIP
            or text in _YES
            or text in self.current.choices
            or (
                len(text) <= 48
                and any(
                    title.search(self.current.title) and pattern.match(text)
                    for title, pattern in _SHORT_ANSWERS
                )
            )
            or (
                self.current.choices
                and len(text) <= 24
                and _SELECT.fullmatch(text)
                and not re.search(r"[a-z]{4}", text, re.I)
            )
        )

    def submit(self, text: str) -> str | None:
        answer = self.current.decode(text)
        if answer is None:
            return "没有识别出这个选项，请按下面的题目再答一次。\n" + self.display()
        self.answers[f"q{len(self.answers)}"] = answer
        return self.display() if len(self.answers) < len(self.items) else None
