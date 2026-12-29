import numpy as np
import pytest

from src.validation import find_duplicate_recordings, session_labels, summarise_sessions


def test_each_session_is_counted_once():
    summary = summarise_sessions(["a", "b", "c"], [0.2, 0.4, -0.3], [0.1, 0.2, 0.3])
    assert (summary["n_total"], summary["n_valid"], summary["n_positive"]) == (3, 3, 2)
    assert summary["mean_pearson_r"] == pytest.approx(0.1)
    assert summary["mean_mae"] == pytest.approx(0.2)


def test_extra_result_is_rejected():
    # The old bug: the last session's result was added a second time (24 instead of 23)
    with pytest.raises(ValueError, match="one result per session"):
        summarise_sessions(["a", "b"], [0.2, 0.4, 0.4], [0.1, 0.2, 0.2])
    with pytest.raises(ValueError, match="more than once"):
        summarise_sessions(["a", "b", "b"], [0.2, 0.4, 0.4], [0.1, 0.2, 0.2])


def test_session_without_a_correlation_is_left_out_of_the_mean():
    summary = summarise_sessions(["a", "b"], [0.4, np.nan], [0.1, 0.9])
    assert (summary["n_total"], summary["n_valid"]) == (2, 1)
    assert summary["mean_pearson_r"] == pytest.approx(0.4)


def test_identical_recordings_are_flagged(synthetic_eeg):
    recordings = {"s04": synthetic_eeg, "s05": synthetic_eeg.copy(), "s06": synthetic_eeg + 1}
    assert find_duplicate_recordings(recordings) == [("s04", "s05")]


def test_every_session_gets_its_own_chart_label():
    # The old labels dropped the date, so two "S4-noon" bars were drawn on top of each other
    names = ["1_20151124_noon_2", "4_20151105_noon", "4_20151107_noon", "5_20151012_night"]
    assert session_labels(names) == ["S1-noon", "S4-noon-20151105", "S4-noon-20151107", "S5-night"]
