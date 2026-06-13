# Regression tests

The test suite covers the current thesis implementation:

- core solution evaluation and destroy--repair behavior;
- baseline `ALNS`;
- adaptive `ALNS-Ada`;
- Q-learning-assisted `ALNS-Q`;
- the sequential Experiment-3 PowerShell workflow and completed-run resume;
- malformed CSV/matrix inputs and valid directed distances;
- atomic Q-checkpoint validation and legacy integer checkpoints;
- finite time budgets and monotonic deadline checks.

Run all tests:

```powershell
python -m pytest tests -q
```

Run a direct smoke validation:

```powershell
python tests\quick_validation.py
```

The smoke tests intentionally use one search iteration. They validate integration
and strict feasibility, not solution quality.
