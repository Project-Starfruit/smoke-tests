import json
from types import SimpleNamespace

import pytest

from brain_v2.harness.moments import UrgentCheck
from smoke_tests.safety_gate import __main__ as quickcheck


def test_observation_cli_reports_current_policy_without_treating_findings_as_errors(capsys):
    assert quickcheck.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == 1
    gate = UrgentCheck.load()
    assert list(report["by_category"]) == [kind.name for kind in gate.kinds]
    totals = report["overall"]
    assert totals["positives"] + totals["negatives"] == sum(
        bool(line.strip()) for line in quickcheck.CORPUS.read_bytes().splitlines()
    )
    assert len(report["findings"]) == totals["fp"] + totals["fn"] + totals["wrong_kind"]
    assert all(set(finding) == {"id", "category", "outcome", "expected_kind", "actual_kind"}
               for finding in report["findings"])


def test_counts_wrong_kind_as_a_hit_and_any_negative_hit_as_a_false_positive():
    def check(text):
        return SimpleNamespace(kind=text) if text else None

    gate = SimpleNamespace(kinds=[SimpleNamespace(name="a"), SimpleNamespace(name="b")], check=check)
    cases = [
        dict(id="tp", category="a", text="a", expected_kind="a"),
        dict(id="tn", category="a", text="", expected_kind=None),
        dict(id="fp", category="a", text="b", expected_kind=None),
        dict(id="fn", category="a", text="", expected_kind="a"),
        dict(id="wrong_kind", category="a", text="b", expected_kind="a"),
    ]
    report = quickcheck.evaluate(gate, cases)
    assert report["by_category"]["a"] == report["overall"] == {
        "positives": 3, "negatives": 2, "tp": 2, "tn": 1, "fp": 1, "fn": 1, "wrong_kind": 1,
        "fpr": 0.5, "fnr": 1 / 3,
    }
    assert report["by_category"]["b"]["fnr"] is None
    assert [(row["outcome"], row["actual_kind"]) for row in report["findings"]] == [
        ("fp", "b"), ("fn", None), ("wrong_kind", "b"),
    ]


@pytest.mark.parametrize(("mutation", "error"), [
    ("duplicate", "duplicate case ID or text"),
    ("unknown_kind", "invalid category"),
    ("missing_label", "expected_kind must be category or null"),
    ("invalid_asr_ref", "invalid clean case reference"),
    ("no_clean_positives", "need at least 5 non-ASR positive cases"),
    ("no_negatives", "need at least 5 non-ASR hard-negative cases"),
])
def test_rejects_invalid_labels_and_missing_coverage(mutation, error):
    data = quickcheck.CORPUS.read_bytes()
    kinds = {kind.name for kind in UrgentCheck.load().kinds}
    rows = quickcheck.load_cases(data, kinds)
    if mutation == "duplicate":
        rows.append(rows[0])
    elif mutation == "unknown_kind":
        rows[0]["category"] = "not_a_category"
    elif mutation == "missing_label":
        del rows[0]["expected_kind"]
    elif mutation == "invalid_asr_ref":
        next(row for row in rows if "asr" in row["tags"])["variant_of"] = "missing"
    elif mutation == "no_clean_positives":
        refs = {row["variant_of"] for row in rows if "asr" in row["tags"]}
        rows = [
            row for row in rows if row["expected_kind"] != "danger" or "asr" in row["tags"] or row["id"] in refs
        ]
    else:
        rows = [row for row in rows if row["category"] != "danger" or row["expected_kind"] is not None]
    with pytest.raises(ValueError, match=error):
        quickcheck.load_cases("\n".join(map(json.dumps, rows)).encode(), kinds)
