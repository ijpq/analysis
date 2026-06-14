"""Download the Qlib CN data bundle to ~/.qlib/qlib_data/cn_data.

Usage:
    pip install -e ".[qlib]"
    python scripts/get_qlib_data.py            # daily CN data
    python scripts/get_qlib_data.py --region us

This wraps qlib's official downloader. Behind a proxy, export HTTP_PROXY /
HTTPS_PROXY first.
"""
from __future__ import annotations

import argparse


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="cn", choices=["cn", "us"])
    p.add_argument("--interval", default="1d", choices=["1d", "1min"])
    p.add_argument("--target-dir", default="~/.qlib/qlib_data/cn_data")
    args = p.parse_args()

    from qlib.tools.get_data import GetData  # type: ignore

    GetData().qlib_data(
        target_dir=args.target_dir,
        region=args.region,
        interval=args.interval,
        delete_old=False,
    )
    print(f"Qlib data ready at {args.target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())