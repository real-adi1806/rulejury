import pytest

from rulejury.rules import Rule, RulesFileError, clean_rule_text, format_rules, parse_rules


def test_parses_ids_text_and_notes():
    rules = parse_rules("# memory\n\nintro line\n- [dmy-1] Read dates day first. <!-- select 7->9 -->\n"
                        "* [rows-2] Skip the total line.\n")
    assert [r.id for r in rules] == ["dmy-1", "rows-2"]
    assert rules[0].text == "Read dates day first."
    assert rules[0].note == "select 7->9"
    assert rules[0].family == "dmy"
    assert rules[1].family == "rows"


def test_bullet_without_id_is_an_error():
    with pytest.raises(RulesFileError, match="line 2"):
        parse_rules("# memory\n- no id here\n")


def test_duplicate_id_is_an_error():
    with pytest.raises(RulesFileError, match="duplicate"):
        parse_rules("- [a-1] one\n- [a-1] two\n")


def test_id_without_family_has_no_family():
    assert parse_rules("- [r7] text\n")[0].family is None


def test_round_trip():
    rules = [Rule("eu-1", "Read 1.250 as 1250.", "kept"), Rule("posts-3", "Add one post.")]
    again = parse_rules(format_rules(rules, "memory", "intro"))
    assert [(r.id, r.text, r.note) for r in again] == [(r.id, r.text, r.note) for r in rules]


def test_empty_file_is_empty_memory():
    assert parse_rules("") == []


def test_clean_rule_text_strips_labels_bullets_and_dashes():
    assert clean_rule_text("Rule: Count both ends.\nExtra line") == "Count both ends."
    assert clean_rule_text("- \"Skip nulls\"") == "Skip nulls"
    assert clean_rule_text("Convert first" + chr(0x2014) + "then add") == "Convert first, then add"
    assert chr(0x2013) not in clean_rule_text("1" + chr(0x2013) + "2")
