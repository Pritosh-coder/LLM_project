from code_watermarking.training.selection import should_select


def test_tie_prefers_coverage_then_earlier_cursor():
    base={'mean_reward':.7,'coverage':.2,'correctness':.5,'detectability':.1,'robustness':.1,'cursor':1}
    assert not should_select({**base,'cursor':38},base)
    assert should_select({**base,'coverage':.3,'cursor':38},base)
