import hashlib

import pytest

from sacrebleu.dataset.plain_text import PlainTextDataset


@pytest.mark.parametrize("count", [1, 3])
def test_mismatched_checksums_rejected_before_download(tmp_path, count):
    sources = [tmp_path / f"part-{i}.txt" for i in range(2)]
    for source in sources:
        source.write_text(source.name)
    checksums = [hashlib.md5(path.read_bytes()).hexdigest() for path in sources]
    ds = PlainTextDataset("fixture", data=[p.as_uri() for p in sources],
                          md5=(checksums * 2)[:count])
    ds._rawdir = str(tmp_path / "raw")
    with pytest.raises(ValueError, match="checksum"):
        ds.maybe_download()
    assert not (tmp_path / "raw").exists()


@pytest.mark.parametrize("checksums_enabled", [True, False])
def test_all_files_downloaded_with_matching_or_absent_checksums(tmp_path, checksums_enabled):
    sources = [tmp_path / f"part-{i}.txt" for i in range(2)]
    for source in sources:
        source.write_text(source.name)
    checksums = [hashlib.md5(path.read_bytes()).hexdigest() for path in sources]
    urls = [p.as_uri() for p in sources]
    ds = PlainTextDataset("fixture", data=urls, md5=checksums if checksums_enabled else None)
    ds._rawdir = str(tmp_path / "raw")
    ds.maybe_download()
    for source, url in zip(sources, urls):
        target = tmp_path / "raw" / ds._get_tarball_filename(url)
        assert target.read_bytes() == source.read_bytes()
