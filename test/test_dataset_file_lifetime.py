"""Regression coverage for deterministic release of dataset text streams."""
from unittest.mock import patch

import pytest

from sacrebleu.dataset import base
from sacrebleu.dataset.plain_text import PlainTextDataset


@pytest.mark.parametrize("method", ["references", "__iter__"])
@pytest.mark.parametrize("exit_kind", ["exhaust", "close", "open_failure"])
def test_dataset_streams_close(tmp_path, method, exit_kind):
    paths = [tmp_path / name for name in ("source", "ref1", "ref2")]
    for path in paths:
        path.write_text("line one\nline two\n", encoding="utf-8")
    if exit_kind == "open_failure":
        paths[-1].unlink()
    dataset = PlainTextDataset("fixture")
    opened = []
    original = base.smart_open

    def tracked_open(path):
        handle = original(path)
        opened.append(handle)
        return handle

    with patch.object(dataset, "get_files", return_value=list(map(str, paths))), patch.object(
        dataset, "fieldnames", return_value=["src", "ref:1", "ref:2"]
    ), patch.object(base, "smart_open", tracked_open):
        iterator = getattr(dataset, method)("en-de")
        if exit_kind == "open_failure":
            with pytest.raises(FileNotFoundError):
                next(iterator)
        elif exit_kind == "close":
            assert next(iterator) == ("line one\n",) * (2 if method == "references" else 3)
            iterator.close()
        else:
            assert list(iterator) == [
                ("line one\n",) * (2 if method == "references" else 3),
                ("line two\n",) * (2 if method == "references" else 3),
            ]
    try:
        assert opened
        assert all(handle.closed for handle in opened)
    finally:
        for handle in opened:
            handle.close()
