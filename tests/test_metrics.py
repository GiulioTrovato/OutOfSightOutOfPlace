from oosoop.metrics import above_chance_threshold, decompose, summarize


def test_decompose_roundtrip():
    b, s = decompose(3.0, -1.0)
    assert (b, s) == (1.0, 2.0)
    assert b + s == 3.0 and b - s == -1.0


def test_correct_both_iff_signal_exceeds_bias():
    # s > |b|  -> correct in both orders
    assert summarize([(3.0, -1.0)]).answer == 100.0   # b=1, s=2
    # |b| > |s| -> same answer in both orders (half right)
    r = summarize([(5.0, 1.0)])                         # b=3, s=2
    assert r.answer == 0.0 and r.score == 100.0 and r.single == 50.0


def test_thresholds_match_paper():
    # Section 4.3: answers need 11/24 or 39/120 (chance 25%),
    # scores need 17/24 or 70/120 (chance 50%).
    assert above_chance_threshold(24, 0.25) == 11
    assert above_chance_threshold(120, 0.25) == 39
    assert above_chance_threshold(24, 0.5) == 17
    assert above_chance_threshold(120, 0.5) == 70
    # Table 3 (V-JEPA 2): 10 of 12 pairs.
    assert above_chance_threshold(12, 0.5) == 10
