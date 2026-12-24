"""Prepare an explicitly reviewed V2 corpus without modifying any raw source."""

import argparse
from pathlib import Path

from factoryshield.research_dataset import prepare


def main():
    """Require a source/review manifest and a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    report = prepare(args.manifest, args.output, args.seed)
    print({'accepted': len(report['records']), 'splits': report['split_images'], 'training_ready': report['training_ready']})


if __name__ == '__main__':
    main()
