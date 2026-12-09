import json

from rulejury.cli import main
from rulejury.report import build_report
from rulejury.rules import read_rules


def test_cli_end_to_end_with_fake_model(tmp_path, capsys):
    root = str(tmp_path)
    main(["--root", root, "split"])
    main(["--root", root, "learn", "--model", "fake", "--tasks", f"{root}/tasks/train_p0.jsonl",
          "--out", f"{root}/cands.md"])
    cands = read_rules(f"{root}/cands.md")
    assert len(cands) == 24  # 8 families x 3 failures, every trap task fails without memory
    main(["--root", root, "test", "--model", "fake", "--rules", f"{root}/cands.md",
          "--select", f"{root}/tasks/select.jsonl", "--control", f"{root}/tasks/control.jsonl",
          "--out", f"{root}/tested.md", "--verdicts", f"{root}/verdicts.json"])
    kept = read_rules(f"{root}/tested.md")
    assert {r.family for r in kept} == {"dmy", "rows", "days"}  # the fake writes useful rules only for these
    main(["--root", root, "run", "--model", "fake", "--tasks", f"{root}/tasks/test.jsonl",
          "--rules", f"{root}/tested.md", "--phase", "evaluate"])
    out = capsys.readouterr().out
    assert "150/300 passed (9 rules)" in out  # 3 families x 30 + 2 control families x 30


def test_experiment_and_report_with_fake_model(tmp_path):
    root = str(tmp_path)
    main(["--root", root, "split"])
    main(["--root", root, "experiment", "--model", "fake", "--pipelines", "0", "1"])
    res = build_report(tmp_path, "fake")
    h = res["headline"]
    assert h["test_tasks"] == 300 and h["pipelines"] == 2
    assert h["none_rate"] == 60 / 300 and h["tested_rate"] == 150 / 300 and h["naive_rate"] == 150 / 300
    assert h["rules_naive_per_pipeline"] == [24, 24] and h["rules_tested_per_pipeline"] == [9, 9]
    abl = res["pipelines"]["0"]["ablation"]
    assert len(abl) == 9 and all(a["tested_minus_this"]["diff"] == 0 for a in abl)  # three copies per family
    saved = json.loads((tmp_path / "results" / "results.json").read_text())
    assert saved["headline"]["tested_rate"] == 0.5
