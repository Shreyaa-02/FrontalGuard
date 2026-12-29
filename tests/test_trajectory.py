import numpy as np
import pytest

from src.trajectory.engine import analyse_trajectory, detect_alert_zones, detect_fatigue_onset

T = np.arange(60) * 15.0        # 60 windows, one every 15 s


def test_onset_is_found_where_fatigue_rises():
    scores = np.full(60, 0.2)
    scores[30:] = 0.5
    assert detect_fatigue_onset(scores) == 30


def test_short_spike_is_not_reported_as_onset():
    scores = np.full(60, 0.2)
    scores[30:32] = 0.9         # only 2 windows; 3 in a row are needed
    assert detect_fatigue_onset(scores) is None


def test_alert_zone_times_are_right_and_short_spikes_are_ignored():
    scores = np.full(60, 0.2)
    scores[20:29] = 0.8         # 9 windows = 120 s from first to last
    scores[40] = 0.9            # a single window is too short to count
    zones = detect_alert_zones(scores, T)
    assert len(zones) == 1
    assert (zones[0].start_sec, zones[0].end_sec, zones[0].duration_sec) == (300, 420, 120)
    assert zones[0].risk_tier == "critical"


def test_calm_session_has_no_onset_or_alerts():
    result = analyse_trajectory(np.full(60, 0.2), T, subject_id=1)
    assert result.inflection_idx is None
    assert result.alert_zones == []
    assert result.degradation_pct == 0
    assert result.baseline_mean == pytest.approx(0.2)
