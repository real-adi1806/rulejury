import json
from pathlib import Path

import pytest

from rulejury.cli import main
from rulejury.models import DEFAULT_MLX_LABEL, DEFAULT_MLX_MODEL, DEFAULT_MLX_REVISION, parse_model_spec
from rulejury.replicate import SMOKE_PER_FAMILY, default_out, make_workspace
from rulejury.splits import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def test_model_spec_default_and_custom():
    assert parse_model_spec("mlx") == {"kind": "mlx", "path": DEFAULT_MLX_MODEL, "revision": DEFAULT_MLX_REVISION,
                                       "label": DEFAULT_MLX_LABEL}
    s = parse_model_spec("mlx:some-org/My_Model-1.5B-4bit")
    assert s["path"] == "some-org/My_Model-1.5B-4bit" and s["revision"] is None and s["label"] == "my_model-1.5b-4bit"
    s = parse_model_spec("mlx:some-org/Model@abc1234")
    assert s["path"] == "some-org/Model" and s["revision"] == "abc1234" and s["label"] == "model-abc1234"
    assert parse_model_spec("fake")["label"] == "fake"
    for bad in ("mlx:", "mlx:@abc", "gpt-4", "", "MLX"):
        with pytest.raises(ValueError):
            parse_model_spec(bad)


def test_another_model_never_reads_the_stored_qwen_replies():
    # Replies are stored per model label, so a second model must get a label of its own, even when
    # it is the default model named by path.
    assert parse_model_spec(f"mlx:{DEFAULT_MLX_MODEL}")["label"] != DEFAULT_MLX_LABEL
    assert parse_model_spec("mlx:other/qwen3-4b-2507-4bit@v2")["label"] != DEFAULT_MLX_LABEL


def test_bad_model_flag_exits_with_a_message(capsys):
    with pytest.raises(SystemExit) as e:
        main(["replicate", "--model", "gpt-4", "--smoke"])
    assert "unknown model" in str(e.value.code)


def test_replicate_smoke_with_fake_model(tmp_path, capsys):
    stored = (ROOT / "results" / "results.json").read_bytes()
    out = tmp_path / "run"
    main(["--root", str(ROOT), "replicate", "--model", "fake", "--smoke", "--out", str(out)])
    printed = capsys.readouterr().out
    assert "model fake: 1 run(s), 20 TEST tasks" in printed
    assert "run 0: no memory 4/20, every rule 10/20, tested rules 10/20" in printed
    res = json.loads((out / "results" / "results.json").read_text())
    h = res["headline"]
    # the fake writes a useful rule only for dmy, rows and days, 2 TRAIN failures per family
    assert h["test_tasks"] == 20 and h["pipelines"] == 1
    assert h["rules_naive_per_pipeline"] == [16] and h["rules_tested_per_pipeline"] == [6]
    assert (h["none_rate"], h["naive_rate"], h["tested_rate"]) == (4 / 20, 10 / 20, 10 / 20)
    test = read_jsonl(out / "tasks" / "test.jsonl")
    assert len(test) == 10 * SMOKE_PER_FAMILY["test"]
    assert (ROOT / "results" / "results.json").read_bytes() == stored  # the stored results are untouched
    main(["--root", str(ROOT), "replicate", "--model", "fake", "--smoke", "--out", str(out)])  # resumes
    assert "tested rules 10/20" in capsys.readouterr().out


def test_replicate_refuses_to_mix_two_runs_in_one_folder(tmp_path):
    out = tmp_path / "run"
    make_workspace(ROOT, out, "fake", smoke=True)
    with pytest.raises(SystemExit, match="holds a run"):
        make_workspace(ROOT, out, "fake", smoke=False)
    with pytest.raises(SystemExit, match="holds a run"):
        make_workspace(ROOT, out, "other-model", smoke=True)
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("not a run")
    with pytest.raises(SystemExit, match="not empty"):
        make_workspace(ROOT, foreign, "fake", smoke=False)


def test_full_mode_copies_the_frozen_tasks_unchanged(tmp_path):
    make_workspace(ROOT, tmp_path / "run", "fake", smoke=False)
    for p in sorted((ROOT / "tasks").glob("*.jsonl")):
        assert (tmp_path / "run" / "tasks" / p.name).read_bytes() == p.read_bytes()
    assert default_out(ROOT, "m", smoke=False) == ROOT / "runs" / "m"
    assert default_out(ROOT, "m", smoke=True) == ROOT / "runs" / "m-smoke"
