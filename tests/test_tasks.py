from rulejury.tasks import CONTROL_FAMILIES, GENERATORS, RULE_FAMILIES, TEST_ONLY_TEMPLATE, _fmt_eu, make_task


def test_ten_families_eight_with_traps():
    assert len(GENERATORS) == 10 and len(RULE_FAMILIES) == 8 and set(CONTROL_FAMILIES) == {"arith", "word"}


def test_same_seed_same_task():
    for f in GENERATORS:
        assert make_task(f, 5, "train") == make_task(f, 5, "train")


def test_template_two_only_in_test():
    assert all(make_task(f, s, "select")["template"] != TEST_ONLY_TEMPLATE for f in GENERATORS for s in range(20))
    assert any(make_task("eu", s, "test")["template"] == TEST_ONLY_TEMPLATE for s in range(3))


def test_european_number_format():
    assert _fmt_eu(1250.5) == "1.250,50"
    assert _fmt_eu(980.0) == "980,00"


def test_answers_follow_from_the_prompt():
    for s in range(30):
        t = make_task("posts", s, "train")
        nums = [int(x) for x in t["prompt"].replace("m", " ").split() if x.isdigit()]
        length, gap = nums[0], nums[1]
        if "every" in t["prompt"].split(str(length))[0]:
            gap, length = nums[0], nums[1]
        assert t["grader"]["answer"] == length // gap + 1
        d = make_task("days", s, "train")
        nums = [int(x.strip(",.")) for x in d["prompt"].split() if x.strip(",.").isdigit()]
        assert d["grader"]["answer"] == nums[1] - nums[0] + 1


def test_dmy_answer_reads_day_first():
    t = make_task("dmy", 3, "train")
    job = t["prompt"].split("'")[1] if "'" in t["prompt"] else None
    line = next(ln for ln in t["prompt"].splitlines() if job and job in ln and "/" in ln)
    day_month = line.split("/")
    month = int(day_month[1])
    from rulejury.tasks import MONTHS
    assert t["grader"]["answer"] == MONTHS[month - 1]
