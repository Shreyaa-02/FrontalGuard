from pathlib import Path

import numpy as np

from src.reports.session_report import generate_report
from src.trajectory.engine import analyse_trajectory


def test_pdf_report_is_created(tmp_path):
    scores = np.concatenate([np.full(30, 0.2), np.full(30, 0.8)])
    result = analyse_trajectory(scores, np.arange(60) * 15.0, subject_id=7)
    path = Path(generate_report(result, output_dir=str(tmp_path)))
    assert path.parent == tmp_path and path.name.startswith("FrontalGuard_Sub07_")
    content = path.read_bytes()
    assert content.startswith(b"%PDF") and len(content) > 10_000
