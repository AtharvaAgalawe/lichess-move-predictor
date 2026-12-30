import pandas as pd

from move_predictor.deep_baseline import _compare


def test_compare_counts_wins_losses_and_net() -> None:
    base = pd.Series([True, True, False, False, True, False])
    other = pd.Series([False, True, True, True, False, False])
    result = _compare(base, other)
    # other wins where base wrong & other right: positions 2 and 3 (0-based)
    assert result["wins"] == 2
    # base wins where base right & other wrong: positions 0 and 4
    assert result["losses"] == 2
    assert result["net"] == 0
    assert result["discordant"] == 4


def test_compare_identical_predictors_is_not_significant() -> None:
    same = pd.Series([True, False, True, False])
    result = _compare(same, same)
    assert result["wins"] == 0
    assert result["losses"] == 0
    assert result["p"] == 1.0
