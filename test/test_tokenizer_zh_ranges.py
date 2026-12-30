import pytest

from sacrebleu.metrics import BLEU
from sacrebleu.tokenizers.tokenizer_zh import TokenizerZh


@pytest.mark.parametrize("codepoint", [0x20000, 0x20001, 0x2A6D6, 0x2F800, 0x2FA1D])
def test_supplementary_cjk_range(codepoint):
    char = chr(codepoint)
    assert TokenizerZh()(f"a{char}b") == f"a {char} b"
    assert BLEU(tokenize="zh", effective_order=True).sentence_score(
        f"a{char}b", [f"a {char} b"]
    ).score == pytest.approx(100)


@pytest.mark.parametrize("codepoint", [0x1FFFF, 0x2A6D7, 0x2F7FF, 0x2FA1E])
def test_outside_declared_supplementary_ranges(codepoint):
    char = chr(codepoint)
    assert TokenizerZh()(f"a{char}b") == f"a{char}b"


@pytest.mark.parametrize("codepoint", [0x200B, 0x2211, 0x2500, 0x2A00, 0x2F90])
def test_non_cjk_bmp_symbols_are_not_treated_as_ideographs(codepoint):
    char = chr(codepoint)
    expected = f"a{char}b"
    # Kangxi radicals are intentionally a CJK range; separate ordinary control.
    if codepoint == 0x2F90:
        expected = f"a {char} b"
    assert TokenizerZh()(f"a{char}b") == expected


def test_regular_bmp_chinese_and_ascii_controls():
    tokenizer = TokenizerZh()
    assert tokenizer("hello世界！") == "hello 世 界 ！"
    assert tokenizer("3.14, 2026") == "3.14 , 2026"
