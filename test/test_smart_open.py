"""Tests of the public plain/compressed text-file helper."""

import gzip

import pytest

from sacrebleu import smart_open


@pytest.mark.parametrize('compressed', [False, True])
@pytest.mark.parametrize('mode', ['r', 'rt'])
def test_text_read(tmp_path, compressed, mode):
    path = tmp_path / ('input.txt.gz' if compressed else 'input.txt')
    content = 'caf\u00e9\r\nna\u00efve\n'
    opener = gzip.open if compressed else open
    with opener(path, 'wt', encoding='latin-1', newline='') as stream:
        stream.write(content)

    with smart_open(str(path), mode, encoding='latin-1') as stream:
        assert stream.read() == content


@pytest.mark.parametrize('compressed', [False, True])
@pytest.mark.parametrize('mode', ['w', 'wt', 'a', 'at', 'x', 'xt'])
def test_text_write(tmp_path, compressed, mode):
    path = tmp_path / ('output.txt.gz' if compressed else 'output.txt')
    opener = gzip.open if compressed else open
    original = 'ancien\n'
    content = 'caf\u00e9\n'
    if mode[0] in ('a', 'w'):
        with opener(path, 'wt', encoding='latin-1', newline='') as stream:
            stream.write(original)

    with smart_open(str(path), mode, encoding='latin-1') as stream:
        stream.write(content)

    expected = original + content if mode[0] == 'a' else content
    with opener(path, 'rt', encoding='latin-1', newline='') as stream:
        assert stream.read() == expected
    if mode[0] == 'x':
        with pytest.raises(FileExistsError), smart_open(str(path), mode, encoding='latin-1'):
            pytest.fail('exclusive creation must not overwrite an existing file')
