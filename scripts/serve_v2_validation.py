"""Run the actual application against a fresh isolated archive for non-destructive browser integration tests."""

import argparse
from pathlib import Path

import uvicorn

from factoryshield.cctv_analysis import CCTVJobs
from factoryshield.cctv_store import CCTVStore
from factoryshield.dashboard_api import create_app


def main():
    """Keep production uploads/sessions untouched while serving the current built frontend and real model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8002)
    args = parser.parse_args()
    args.archive.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    store = CCTVStore(args.archive)
    store.root = root
    app = create_app(root=root, cctv=CCTVJobs(store))
    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
