# src/validation.py
# Small helpers for checking results and data quality. No dataset needed.

import numpy as np


def summarise_sessions(names, rs, maes) -> dict:
    """
    Summarise per-session results, counting each session exactly once.

    Sessions with an undefined correlation (constant labels) are left out of the means.
    Raises ValueError if the lists differ in length or a session appears twice.
    """
    names = list(names)
    rs    = np.array(rs, dtype=float)
    maes  = np.array(maes, dtype=float)

    if not (len(names) == len(rs) == len(maes)):
        raise ValueError(f"Expected one result per session, got {len(names)} names, "
                         f"{len(rs)} r values and {len(maes)} MAE values")
    if len(set(names)) != len(names):
        raise ValueError("A session appears more than once")

    valid = ~np.isnan(rs)
    if not valid.any():
        raise ValueError("No session has a defined correlation")

    return {
        "sessions": [
            {"name": n, "pearson_r": round(float(r), 4), "mae": round(float(m), 4)}
            for n, r, m, ok in zip(names, rs, maes, valid) if ok
        ],
        "mean_pearson_r": round(float(np.mean(rs[valid])), 4),
        "mean_mae":       round(float(np.mean(maes[valid])), 4),
        "n_total":        len(names),
        "n_valid":        int(valid.sum()),
        "n_positive":     int((rs[valid] > 0).sum()),
    }


def find_duplicate_recordings(recordings: dict) -> list:
    """
    Return pairs of names whose EEG arrays are identical.

    recordings : {name: array of shape (n_channels, n_samples)}
    """
    names = sorted(recordings)
    return [
        (a, b)
        for i, a in enumerate(names)
        for b in names[i + 1:]
        if np.array_equal(recordings[a], recordings[b])
    ]


def session_labels(names) -> list:
    """
    Short, unique chart labels for SEED-VIG names such as "4_20151105_noon".

    The date is added only when two sessions would otherwise share a label.
    """
    parts  = [n.split("_") for n in names]
    short  = [f"S{p[0]}-" + ("night" if "night" in p else "noon" if "noon" in p else "session")
              for p in parts]
    labels = [f"{s}-{p[1]}" if short.count(s) > 1 else s for s, p in zip(short, parts)]
    if len(set(labels)) != len(labels):
        raise ValueError("Two sessions have the same label")
    return labels
