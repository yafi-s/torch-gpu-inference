"""Deterministic arrival inputs for the serving comparison."""

import pytest

from bench.traffic import trace


@pytest.mark.parametrize("launch", [1, 2, 3])
def test_document_pairs_change_prefix_only(launch):
    corpus = list(range(290000))
    a = trace(corpus, "independent", launch)
    b = trace(corpus, "shared", launch)
    assert len(a) == len(b) == 16
    assert len({tuple(t[:640]) for _, t in a}) == 16
    assert len({tuple(t[:640]) for _, t in b}) == 1
    for row, other in zip(a, b, strict=True):
        assert row[0] == other[0] == 0
        assert len(row[1]) == len(other[1]) == 768
        assert row[1][640:] == other[1][640:]
    stream = trace(corpus, "arrivals", launch)
    assert [ms for ms, _ in stream] == list(range(0, 3600, 150))
    assert [len(ids) for _, ids in stream] == [128, 512, 768, 256, 1024, 384] * 4
    assert len({t[0] for _, t in stream if len(t) >= 512}) == 2
    assert stream == trace(corpus, "arrivals", launch)
