# Testing

```bash
pip install -r requirements-dev.txt
pytest -v
```

20 tests, about 10 seconds. They use made-up signals only, so neither dataset is needed. GitHub runs them on every push (`.github/workflows/tests.yml`).

They check that the code behaves correctly. They do not check how accurate the model is on real EEG; that is what `run_loso.py` and `run_seedvig_validation.py` are for.

## What each test checks

**Loader** (`tests/test_loader.py`)
| Test | What it checks | Why it matters |
|---|---|---|
| EEG is in microvolts | A made-up recording in volts comes out in microvolts, and no feature is stuck at a default value | A real bug, see below |

**Features** (`tests/test_features.py`)
| Test | What it checks | Why it matters |
|---|---|---|
| Sine wave lands in the right band (3 tests) | A 6 Hz wave counts as theta, 10 Hz as alpha, 20 Hz as beta | Every feature is built on band power |
| Alpha asymmetry | Doubling the amplitude at Fp2 gives ln(4) | Catches swapped channels or a wrong formula |
| Rolling windows | 2 minutes of signal gives 7 windows, 7 features, no missing values, and the right labels | A wrong window or label time would train the model on the wrong answers |

**Model** (`tests/test_model.py`)
| Test | What it checks | Why it matters |
|---|---|---|
| Learns a simple pattern | It predicts an easy made-up pattern, and scores stay between 0 and 1 | Shows that training and prediction work together |
| Predicting before training | Gives a clear error | Better than returning a meaningless score |
| LOSO | Each subject is tested exactly once | Skipping or repeating a subject would change the headline result |
| SHAP | The feature contributions add up to the prediction | Shows that the explanation matches the model |

**Trajectory** (`tests/test_trajectory.py`)
| Test | What it checks | Why it matters |
|---|---|---|
| Onset | Fatigue that starts rising at window 30 is found at window 30 | Onset is a main output |
| Short spike | Two high windows are not called an onset | Avoids false alarms |
| Alert zones | Start, end and length are right, and single spikes are ignored | These times appear in the report |
| Calm session | No onset and no alerts | Avoids false alarms |

**Results and data checks** (`tests/test_validation.py`)
| Test | What it checks | Why it matters |
|---|---|---|
| Each session counted once | Totals and means are right | Basic check on the reported numbers |
| Extra result rejected | A repeated session raises an error | A real bug: the last session was counted twice, giving 24 sessions instead of 23 |
| Undefined correlation | That session is left out of the mean | One bad session should not break the result |
| Identical recordings | Two copies of the same EEG are flagged | A real problem: two files in the public Cao dataset contain the same EEG |
| Chart labels | Every session gets its own label | A real bug: two sessions shared a label, so their bars overlapped |

**Report** (`tests/test_report.py`): a PDF is created and is not empty.

## The bug found while writing the tests

The Cao EEG was loaded in volts, so its band power was usually smaller than the `1e-10` safety floor in `src/features/extractor.py`. On most Cao windows, frontal alpha asymmetry was stuck at 0 and beta suppression at 0.5.

It came up while writing the tests, and a test comparing features in volts and microvolts confirmed it. The fix is one line in `src/loaders/Cao_loader.py`, which now converts to microvolts. The loader test above fails if that line is removed.

| Mean r | Before the fix | After the fix |
|---|---|---|
| Cao LOSO, 13 recordings | 0.199 | 0.200 |
| Cao LOSO, without the duplicate | 0.082 | 0.095 |
| SEED-VIG | 0.448 (23/23 positive) | 0.382 (21/23 positive) |
| SEED-VIG, trained without the duplicate | 0.438 (23/23 positive) | 0.302 (19/23 positive) |
