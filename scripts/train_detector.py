"""Print a fine-tuning plan unless training is explicitly requested with --execute."""

from factoryshield.fine_tuning import main


if __name__ == "__main__":
    raise SystemExit(main())
