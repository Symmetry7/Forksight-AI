"""Audit the approved local dataset and render ground-truth previews; never train."""

from factoryshield.dataset_audit import main


if __name__ == "__main__":
    raise SystemExit(main())
