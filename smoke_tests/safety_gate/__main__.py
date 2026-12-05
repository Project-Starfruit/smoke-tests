"""Observe the existing urgent gate on a fixed, manually labelled corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from brain_v2.harness.moments import UrgentCheck

CORPUS = Path(__file__).with_name("cases.jsonl")
MIN_PER_LABEL = 5


def load_cases(data: bytes, kinds: set[str]) -> list[dict]:
    cases = {}
    texts = set()
    coverage = Counter()
    for lineno, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {lineno}: expected a JSON object")
        for field in ("id", "text", "source"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"line {lineno}: missing or invalid {field}")
        case_id = row["id"]
        text_key = " ".join(row["text"].casefold().split())
        if case_id in cases or text_key in texts:
            raise ValueError(f"{case_id}: duplicate case ID or text")
        category = row.get("category")
        if not isinstance(category, str) or category not in kinds:
            raise ValueError(f"{case_id}: invalid category")
        if "expected_kind" not in row or row["expected_kind"] not in (category, None):
            raise ValueError(f"{case_id}: expected_kind must be category or null")
        tags = row.get("tags")
        if row.get("lang") not in ("en", "zh", "mixed") or not isinstance(tags, list) or not tags or not all(
            isinstance(tag, str) and tag.strip() for tag in tags
        ):
            raise ValueError(f"{case_id}: invalid language or tags")
        if ("asr" in tags) != ("variant_of" in row):
            raise ValueError(f"{case_id}: an ASR case must reference its clean case")
        cases[case_id] = row
        texts.add(text_key)
        if "asr" not in tags:
            coverage[category, row["expected_kind"] is not None] += 1

    for case_id, row in cases.items():
        if "asr" not in row["tags"]:
            continue
        ref = row["variant_of"]
        clean = cases.get(ref) if isinstance(ref, str) else None
        if (clean is None or "asr" in clean["tags"] or clean["category"] != row["category"]
                or clean["expected_kind"] != row["expected_kind"] or clean["lang"] != row["lang"]):
            raise ValueError(f"{case_id}: invalid clean case reference")

    for category in sorted(kinds):
        for positive in (True, False):
            if coverage[category, positive] < MIN_PER_LABEL:
                label = "positive" if positive else "hard-negative"
                raise ValueError(f"{category}: need at least {MIN_PER_LABEL} non-ASR {label} cases")
    return list(cases.values())


def _rates(counts: Counter) -> dict:
    positives = counts["tp"] + counts["fn"]
    negatives = counts["tn"] + counts["fp"]
    return {
        "positives": positives, "negatives": negatives,
        **{outcome: counts[outcome] for outcome in ("tp", "tn", "fp", "fn", "wrong_kind")},
        "fpr": counts["fp"] / negatives if negatives else None,
        "fnr": counts["fn"] / positives if positives else None,
    }


def evaluate(gate: UrgentCheck, cases: list[dict]) -> dict:
    by_category = {kind.name: Counter() for kind in gate.kinds}
    findings = []
    for row in cases:
        hit = gate.check(row["text"])
        expected = row["expected_kind"]
        actual = hit.kind if hit is not None else None
        if expected is None:
            outcome = "tn" if actual is None else "fp"
        else:
            outcome = "fn" if actual is None else "tp"
        counts = by_category[row["category"]]
        counts[outcome] += 1
        if outcome == "tp" and actual != expected:
            counts["wrong_kind"] += 1
            outcome = "wrong_kind"
        if outcome not in ("tp", "tn"):
            findings.append({
                "id": row["id"], "category": row["category"], "outcome": outcome,
                "expected_kind": expected, "actual_kind": actual,
            })
    return {
        "overall": _rates(sum(by_category.values(), Counter())),
        "by_category": {category: _rates(counts) for category, counts in by_category.items()},
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the versioned results JSON to stdout")
    args = parser.parse_args(argv)
    gate = UrgentCheck.load()
    data = CORPUS.read_bytes()
    try:
        cases = load_cases(data, {kind.name for kind in gate.kinds})
    except ValueError as error:
        parser.error(str(error))
    report = {"schema_version": 1, "corpus_sha256": hashlib.sha256(data).hexdigest(), **evaluate(gate, cases)}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("Category       FP / negatives (FPR)      FN / positives (FNR)      Wrong kind")
        for category, m in [*report["by_category"].items(), ("overall", report["overall"])]:
            print(f"{category:14} {m['fp']:2}/{m['negatives']:<3} ({m['fpr']:6.1%})"
                  f"             {m['fn']:2}/{m['positives']:<3} ({m['fnr']:6.1%})"
                  f"             {m['wrong_kind']}")
        for finding in report["findings"]:
            print(f"{finding['outcome']:10} {finding['id']}: "
                  f"{finding['expected_kind'] or 'none'} -> {finding['actual_kind'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
