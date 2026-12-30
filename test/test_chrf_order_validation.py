"""chrF cannot score a negative or absent n-gram order."""
import pytest

from sacrebleu.metrics import CHRF


@pytest.mark.parametrize('char,word',[(-1,2),(6,-1),(-1,0),(0,-1),(0,0),(1.5,0),(2,0.5)])
def test_invalid_order_fails_at_construction(char,word):
    with pytest.raises(ValueError,match='order'):
        CHRF(char_order=char,word_order=word)


@pytest.mark.parametrize('char,word',[(1,0),(6,0),(0,1),(0,2),(6,2)])
def test_char_only_word_only_and_combined_order_valid(char,word):
    metric=CHRF(char_order=char,word_order=word)
    score=metric.corpus_score(['one two three'],[['one two three']]).score
    assert score==pytest.approx(100.)
