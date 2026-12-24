"""Import a manually corrected CVAT export with an explicit exhaustive frame review ledger."""

import argparse
from factoryshield.research_annotations import import_verified


def main():
    """Convert checked annotations without allowing predictions to approve themselves."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('task', 'xml', 'review', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    result = import_verified(args.task, args.xml, args.review, args.output)
    print({'reviewed_frames': len(result['frames']), 'complete_tracking_gt': result['complete_continuous_tracking_gt']})


if __name__ == '__main__':
    main()
