# Configuration roles

`model_registry.json` and the CLI/training configurations are consumed by their
named tools. `evaluation_cohorts.json` and `quality_strategy.json` are archival
research plans, not runtime settings or authorization to acquire data or train.
Their explicit plan-only statuses are checked by `tests/test_hardening.py`.
Changes to those plans cannot change application behavior or establish validation.
