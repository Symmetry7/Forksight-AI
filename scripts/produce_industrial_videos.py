"""Render silent technical/social demonstrations from actual completed analysis and a real dashboard recording."""

import argparse
import json
from factoryshield.video_production import produce


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--dashboard-recording', required=True)
    parser.add_argument('--logo')
    arguments = parser.parse_args()
    print(json.dumps(produce(arguments.manifest, arguments.output, arguments.dashboard_recording, logo_path=arguments.logo), indent=2))
