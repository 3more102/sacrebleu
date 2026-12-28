"""Regression tests for reusable multi-system score reports."""

import json
from argparse import Namespace

import pytest

from sacrebleu.significance import Result
from sacrebleu.utils import _format_score_lines, print_results_table


@pytest.mark.parametrize("table_format", ["text", "latex", "plain"])
@pytest.mark.parametrize("paired", [False, True])
def test_results_table_can_be_rendered_again_as_json(capsys, table_format, paired):
    systems = ["Baseline: model-a", "model-b"] if paired else ["model-a", "model-b"]
    results = {
        "System": systems,
        "BLEU": [Result(12.5, mean=12.4, ci=0.3), Result(14.5, 0.02, 14.4, 0.4)],
    }
    signatures = {"BLEU": "nrefs:1"}
    snapshot = [
        {"system": system, "BLEU": score.__dict__.copy()}
        for system, score in zip(systems, results["BLEU"])
    ]
    args = Namespace(
        format=table_format, width=2, paired_bs=paired, paired_ar=False, paired_bs_n=100
    )

    print_results_table(results, signatures, args)
    first = capsys.readouterr().out
    print_results_table(results, signatures, args)
    assert capsys.readouterr().out == first

    args.format = "json"
    print_results_table(results, signatures, args)
    assert json.loads(capsys.readouterr().out) == snapshot
    assert list(results) == ["System", "BLEU"]
    assert results["System"] == [x["system"] for x in snapshot]


@pytest.mark.parametrize("bootstrap_first", [False, True])
def test_confidence_header_applies_only_to_metric_with_confidence(bootstrap_first):
    metrics = [
        ("Bootstrap", [Result(10, mean=9.9, ci=0.4)]),
        ("Plain", [Result(20)]),
        ("Preformatted", ["30.00"]),
    ]
    if not bootstrap_first:
        metrics = metrics[::-1]
    result = {"System": ["model"], **dict(metrics)}
    formatted = _format_score_lines(result)
    assert set(formatted) == {"System", "Bootstrap (μ ± 95% CI)", "Plain", "Preformatted"}
    assert formatted["Bootstrap (μ ± 95% CI)"] == ["10.00 (9.90 ± 0.40)"]
    assert formatted["Plain"] == ["20.00"]
    assert formatted["Preformatted"] == ["30.00"]
    assert list(result) == ["System"] + [name for name, _ in metrics]
