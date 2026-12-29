"""
fetch_drive.py — pull every pour backed up to Google Drive into the local
journal (data/journal/), so pours saved on any machine or phone become
training data here.

    python scripts/fetch_drive.py                 # uses POUR_WEBHOOK_URL
    python scripts/fetch_drive.py --url <web app url> --root data/journal

Then retrain on everything:

    python -m latte_coach.model.retrain --history-csv data/journal/pours.csv \\
        --images-dir data/journal/images
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from latte_coach import cloud, store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull Drive-backed pours into the local journal.")
    ap.add_argument("--url", default="", help="Apps Script web app URL (default: POUR_WEBHOOK_URL)")
    ap.add_argument("--root", default=str(store.STORE_ROOT), help="journal folder")
    ap.add_argument("--tidy", action="store_true",
                    help="first file any root-level photos in Drive into images/<Design>/")
    args = ap.parse_args()

    url = args.url.strip() or cloud.webhook_url()
    if not url:
        print("No endpoint. Set POUR_WEBHOOK_URL (env or .streamlit/secrets.toml) "
              "or pass --url. See integrations/apps_script.gs for the one-time setup.")
        return 2
    root = Path(args.root)
    try:
        if args.tidy:
            print(f"Tidied Drive: {cloud.tidy_remote(url)} photo(s) moved into images/<Design>/.")
    except cloud.CloudError as exc:
        print(f"Backup endpoint error: {exc}")
        return 1
    print(f"Pulling from {url[:60]}... into {root}/")
    try:
        stats = cloud.pull(url, root, progress=lambda i, n, rid: print(f"  {i}/{n}  {rid}"))
    except cloud.CloudError as exc:
        print(f"Backup endpoint error: {exc}")
        return 1
    print(f"Drive has {stats['remote']} pour(s): {stats['new']} new, "
          f"{stats['skipped']} already local, {stats['failed']} failed.")
    print(f"Local journal now holds {store.count(root)} pour(s).")
    if stats["new"]:
        print("\nRetrain on them:\n  python -m latte_coach.model.retrain "
              f"--history-csv {root}/pours.csv --images-dir {root}/images")
    return 0


if __name__ == "__main__":
    sys.exit(main())
