from camtrap.negative_tests import metric_guard, run_all


def test_all_negative_tests_pass(reference_run):
    rep = run_all()
    failed = [(t["id"], t["observed"]) for t in rep["tests"] if not t["passed"]]
    assert not failed, failed
    for t in rep["tests"]:
        assert t["recovery"]["rerun_ok"] and t["recovery"]["recovery_seconds"] >= 0


def test_metric_guard_holds_on_hidden_tail():
    m = {"species": {"top1_accuracy": {"value": 90.0}, "rare_recall": {"value": 10.0}}}
    assert metric_guard(m)["decision"] == "HOLD"
    m = {"species": {"top1_accuracy": {"value": 90.0}, "rare_recall": {"value": 85.0}}}
    assert metric_guard(m)["decision"] == "PASS"
