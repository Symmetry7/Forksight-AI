"""Allow FactoryShield to run with python -m factoryshield."""

from factoryshield.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
