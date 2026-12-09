import pytest

from rulejury.jury import jury, kept_rules, verdict
from rulejury.models import FakeModel
from rulejury.rules import Rule
from rulejury.runner import Store
from rulejury.splits import MAX_CONTROL_LOSS, MIN_SELECT_GAIN, build_sets


def test_thresholds_are_the_ones_fixed_in_advance():
    assert (MIN_SELECT_GAIN, MAX_CONTROL_LOSS) == (2, 1)


def test_keeps_a_rule_that_fixes_two_and_breaks_nothing():
    v = verdict([0] * 10, [1, 1] + [0] * 8, [1] * 10, [1] * 10)
    assert v["keep"] and v["select_gain"] == 2 and v["control_loss"] == 0


def test_deletes_a_rule_that_fixes_only_one():
    v = verdict([0] * 10, [1] + [0] * 9, [1] * 10, [1] * 10)
    assert not v["keep"] and "below +2" in v["why"]


def test_gain_is_net_of_tasks_the_rule_breaks():
    v = verdict([1, 1, 0, 0, 0], [0, 0, 1, 1, 1], [1] * 4, [1] * 4)
    assert v["select_fixed"] == 3 and v["select_broke"] == 2 and v["select_gain"] == 1 and not v["keep"]


def test_allows_one_control_loss_but_not_two():
    assert verdict([0] * 4, [1] * 4, [1] * 5, [1, 1, 1, 1, 0])["keep"]
    v = verdict([0] * 4, [1] * 4, [1] * 5, [1, 1, 1, 0, 0])
    assert not v["keep"] and "broke 2 control" in v["why"]


def test_unpaired_vectors_are_rejected():
    with pytest.raises(ValueError):
        verdict([0, 1], [1], [1], [1])


def test_jury_deletes_a_helpful_rule_that_breaks_controls(tmp_path):
    sets = build_sets()
    model = FakeModel({"dmy": "day first"}, helpful={"dmy"}, base_pass={"arith", "word"})
    model.register(sets["select"] + sets["control"])
    good, harmful, useless = Rule("dmy-1", "day first"), Rule("dmy-2", "day first BREAK"), Rule("dmy-3", "be careful")
    verdicts = jury(model, Store(tmp_path, "fake"), [good, harmful, useless], sets["select"], sets["control"])
    by = {v["id"]: v for v in verdicts}
    assert by["dmy-1"]["keep"]
    assert not by["dmy-2"]["keep"] and by["dmy-2"]["select_gain"] == 10 and by["dmy-2"]["control_loss"] == 20
    assert not by["dmy-3"]["keep"]
    assert [r.id for r in kept_rules([good, harmful, useless], verdicts)] == ["dmy-1"]
