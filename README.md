# SEParity

SEParity is a lightweight Python package for experimenting with **Socio-Economic Parity** constraints in fairness-aware machine learning. It is the official implementation of the SEP and CSEP fairness notions introduced in the paper [Achieving Socio-Economic Parity through the Lens of EU AI Act](https://dl.acm.org/doi/full/10.1145/3715275.3732125), published in the *Proceedings of the 2025 ACM Conference on Fairness, Accountability, and Transparency (FAccT '25)*.


The repository provides:

- `SEParity`: a custom Fairlearn `UtilityParity` moment that can be used with `fairlearn.reductions.ExponentiatedGradient`.
- `SEParityDifference`: a lightweight evaluator for weighted socio-economic parity differences.
- Metric helpers for positive prediction rate, true positive rate, and false positive rate.
- An end-to-end training and evaluation notebook in `examples/sep_train_example.ipynb`.

## Installation

```bash
python -m pip install -e .
```

For development:

```bash
python -m pip install -e '.[dev]'
pytest
```

## Quick start

```python
from fairlearn.reductions import ExponentiatedGradient
from sklearn.ensemble import RandomForestClassifier

from separity import SEParity

constraint = SEParity(
    tau=0.95,
    lambda_e=0.5,
    f_privilege="capital-gain",  # privilege attribute
    f_effort="hours-per-week",  # effort attribute
    f_a="sex",  # sensitive attribute
)

model = ExponentiatedGradient(
    RandomForestClassifier(random_state=0),
    constraints=constraint,
    eps=0.05,
)

model.fit(X, y, sensitive_features=sensitive_features)
```

## Example
A complete end-to-end training and evaluation example is available in `examples/sep_train_example.ipynb`.

## Concept

SEParity modifies the positive-label utility for socio-economically underprivileged samples using an effort feature. This allows reduction-based fair classification to account for both protected-group membership and socio-economic context.

A typical use case is income prediction where:

- protected attribute: sex, race, or another sensitive feature;
- privilege feature: capital gain, income proxy, or another socio-economic indicator;
- effort feature: hours worked, qualification score, or another effort proxy.

## Repository layout

```text
separity/
├── src/separity/
│   ├── __init__.py
│   ├── constraints.py
│   ├── metrics.py
│   └── evaluation.py
├── examples/
│   └── sep_train_example.ipynb
├── tests/
├── pyproject.toml
├── LICENSE
└── README.md
```

## Notes

This package currently depends on Fairlearn internals for custom moment construction. Pinning `fairlearn` to a compatible version is recommended for reproducible experiments.
