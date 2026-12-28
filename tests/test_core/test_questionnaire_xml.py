"""Tests for resilient questionnaire XML parsing."""

import pytest

from mediZJ.core.tools.questionnaire import parse_questionnaire


def test_parse_questionnaire_escapes_raw_lt_and_ampersand():
    xml = (
        '<questions>'
        '<question header="孕周" type="enum" required="true">'
        '<text>目前怀孕多久？</text>'
        '<suggest><37周</suggest>'
        '<suggest>>40周 & 伴腹痛</suggest>'
        '</question>'
        '</questions>'
    )
    questions = parse_questionnaire(xml)
    assert len(questions) == 1
    assert questions[0].header == "孕周"
    assert [opt.label for opt in questions[0].options] == ["<37周", ">40周 & 伴腹痛"]


def test_parse_questionnaire_preserves_valid_entities():
    xml = (
        '<questions>'
        '<question header="症状" type="enum">'
        '<text>是否&lt;2小时 &amp; 剧烈？</text>'
        '<suggest>是</suggest>'
        '</question>'
        '</questions>'
    )
    questions = parse_questionnaire(xml)
    assert questions[0].text == "是否<2小时 & 剧烈？"


def test_parse_questionnaire_raises_on_unrecoverable_xml():
    with pytest.raises(Exception):
        parse_questionnaire("<questions><question header='bad'><text>未闭合")
