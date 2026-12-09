from pathlib import Path

import pytest

from rulejury.jury import jury, learn
from rulejury.models import FakeModel
from rulejury.runner import Store, run
from rulejury.splits import SplitLeak, build_sets, check_phase, verify_splits

ROOT = Path(__file__).resolve().parents[1]


def test_no_prompt_or_seed_is_shared_between_sets():
    sets = build_sets()
    seen = {}
    for name, rows in sets.items():
        for t in rows:
            assert t["prompt"] not in seen, (t["id"], seen.get(t["prompt"]))
            seen[t["prompt"]] = name
    train_seeds = {(t["family"], t["seed"]) for n, rows in sets.items() if n.startswith("train") for t in rows}
    test_seeds = {(t["family"], t["seed"]) for t in sets["test"]}
    assert not train_seeds & test_seeds


def test_frozen_task_files_match_their_hashes():
    spec = verify_splits(ROOT / "tasks", ROOT / "splits" / "splits.json")
    assert spec["files"]["test"]["n"] == 300 and spec["files"]["select"]["n"] == 80


def test_frozen_files_equal_a_fresh_build():
    import json
    sets = build_sets()
    for name, rows in sets.items():
        on_disk = [json.loads(x) for x in (ROOT / "tasks" / f"{name}.jsonl").read_text().splitlines()]
        assert on_disk == rows


def test_phase_guard_refuses_test_tasks_outside_evaluation():
    sets = build_sets()
    with pytest.raises(SplitLeak):
        check_phase("learn", sets["test"][:1])
    with pytest.raises(SplitLeak):
        check_phase("jury", sets["select"][:3] + sets["test"][:1])
    with pytest.raises(SplitLeak):
        check_phase("learn", sets["select"][:1])
    check_phase("evaluate", sets["test"])


def test_learn_and_jury_never_send_a_test_task(tmp_path):
    sets = build_sets()
    model = FakeModel({"dmy": "day first", "rows": "skip header"}, helpful={"dmy", "rows"}, base_pass={"arith"})
    model.register([t for rows in sets.values() for t in rows])
    store = Store(tmp_path, "fake")
    cands = learn(model, store, sets["train_p0"])
    jury(model, store, cands, sets["select"], sets["control"])
    test_ids = {t["id"] for t in sets["test"]}
    assert model.seen_task_ids, "the fake model saw nothing"
    assert not test_ids & set(model.seen_task_ids)
    with pytest.raises(SplitLeak):
        run(model, store, sets["test"], [], phase="jury")
