"""Missing metadata is not inherited from a previous document."""

import pytest

from sacrebleu.dataset.fake_sgml import FakeSGMLDataset


@pytest.mark.parametrize("field", ["docid", "genre", "origlang"])
def test_missing_metadata_is_reset_per_document(tmp_path, field):
    ds = FakeSGMLDataset("local", langpairs={"en-de": ["src.sgm", "ref.sgm"]})
    ds._outdir = str(tmp_path)
    ds._rawdir = str(tmp_path)
    ds.maybe_download = lambda: None
    content = (
        f'<doc {field}="first">\n<seg id="1">alpha</seg>\n'
        '<seg id="2">beta</seg>\n</doc>\n'
        '<doc other="unrelated">\n<seg id="3">gamma</seg>\n</doc>\n'
        f'<doc {field}="third">\n<seg id="4">delta</seg>\n</doc>\n'
        '<doc other="absent">\n<seg id="5">epsilon</seg>\n</doc>\n'
    )
    for file in ("src.sgm", "ref.sgm"):
        (tmp_path / file).write_text(content, encoding="utf-8")
    paths = ds.get_files("en-de")
    path = paths[ds.fieldnames("en-de").index(field)]
    with open(path, encoding="utf-8") as stream:
        assert stream.read().splitlines() == ["first", "first", "", "third", ""]
    assert list(ds.source("en-de")) == ["alpha", "beta", "gamma", "delta", "epsilon"]
