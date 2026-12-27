"""合成文本，避免使用真实群消息。"""

import pytest

from mediZJ.api.services.qq_group_policy import (
    auto_cooldown,
    choose_turn,
    contains_private,
)


@pytest.mark.parametrize(
    ("text", "natural", "lively"),
    [
        ("你好", "chat", "chat"),
        ("早安呀！", "chat", "chat"),
        ("大家周末想去哪里玩", "chat", "chat"),
        ("晚上一起开黑吗？", "chat", "chat"),
        ("今天心情好烦", "chat", "chat"),
        ("谁知道怎么用 Python 排序", "chat", "chat"),
        ("通过了！我终于上岸啦", None, "chat"),
        ("下班了，打游戏去", None, "chat"),
        ("这也太离谱了哈哈", None, "chat"),
        ("早上运动后怎么补水", "health", "health"),
        ("朋友最近总是失眠", "health", "health"),
        ("今天有点咳嗽", "health", "health"),
        ("好像过敏了", "health", "health"),
        ("血压有点高怎么办", "health", "health"),
        ("喘不上气了", "urgent", "urgent"),
        ("小管家，陪我聊聊", "direct", "direct"),
        ("４１７ 健康管家，在吗", "direct", "direct"),
        ("417", "direct", "direct"),
        ("41701", None, None),
        ("啊啊啊", None, None),
        ("嗯", None, None),
        ("+1", None, None),
        ("[分享]今天", None, None),
        ("", None, None),
        ("请不要接话，今天的会取消了", None, None),
        ("啦" * 1201, None, None),
    ],
)
def test_local_selection(text, natural, lively):
    for mode, expected in (("mention", None), ("natural", natural), ("lively", lively)):
        picked = choose_turn(text, addressed=False, mode=mode)
        assert (picked[0] if picked else None) == expected


def test_mention_paths_and_limits():
    assert choose_turn("你好", addressed=True, mode="mention") == ("direct", "你好")
    assert choose_turn("417，今天吃啥", addressed=False, mode="lively") == (
        "direct",
        "今天吃啥",
    )
    assert choose_turn("/绑定 abc", addressed=True, mode="lively") is None
    assert choose_turn("玩" * 1200, addressed=True, mode="lively") is not None
    assert choose_turn("玩" * 1201, addressed=True, mode="lively") is None
    assert auto_cooldown("natural", "health") == ("health", 15)
    assert auto_cooldown("natural", "chat") == ("chat", 90)
    assert auto_cooldown("lively", "direct") is None
    assert auto_cooldown("natural", "urgent") is None


@pytest.mark.parametrize(
    "text",
    [
        "身份证：示例",
        "邮箱：u@example.test",
        "138-0000-0000",
        "密码是测试",
        "取件码: 示例",
        "病历号为测试",
    ],
)
def test_sensitive_fields_not_forwarded(text):
    assert contains_private(text)
    assert choose_turn("今天" + text, addressed=False, mode="lively") is None
