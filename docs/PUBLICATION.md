# Publication review

## Published scope

This repository contains the routing solver, local experiment runners, regression
tests, and the reproducible synthetic benchmark. Superseded datasets and thesis
working files are excluded from every published revision. The original research
history is retained separately in a private archive; it is not a public data
source. Historical author names are retained, with private commit email addresses
replaced by non-personal noreply addresses.

The benchmark generator reproduced all 180 CSVs byte for byte and all numeric
matrices within `rtol=1e-12, atol=1e-10`. See the benchmark README for provenance.
Do not add source documents, contact details, private experiment inputs or
credentials to this repository. Ignored paths are a precaution, not a scanner.

## Checks performed

- Regression suite: 59 passing tests in the isolated Python 3.12 environment.
- Three-policy bounded smoke run: all routes feasible; ten iterations per policy.
- Repeating the CLI smoke command skipped completed runs without changing CSVs.
- Ruff fatal/error and unused-symbol checks (`E9,F`) passed on solver modules,
  the input loader and tests.
- Gitleaks v8.30.1 default rules, with inline allow comments disabled: no findings
  in published history or the publication tree.
- Legacy input paths, commit email metadata and generated numeric matrices were
  checked before the visibility change.

The review did not rerun the full paper experiments, validate external thesis
claims, or establish performance superiority. Automated scanning cannot prove
the absence of every kind of sensitive information.

## Rechecking locally

```bash
python -m pip install -r requirements-lock.txt
python -m pytest tests -q
gitleaks git . --log-opts="--all --full-history" --ignore-gitleaks-allow --redact=100
gitleaks dir . --ignore-gitleaks-allow --redact=100
```

Run the scanner with default rules and no local suppression file. Keep detailed
scan output private; share only redacted summaries. New experiment runs belong
in ignored `results/` directories.
