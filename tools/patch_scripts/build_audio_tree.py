#!/usr/bin/env python3
"""Build a <video_id>/<filename> symlink tree over a flat audio folder.

The ParlaSpeech v4 JSONL stores `audio` as `<video_id>/<video_id>_<ts_s>-<ts_e>.flac`.
On the remote the real files live in that nested shape; locally the smoke-test
flacs are flat. This script reads a JSONL, parses the `audio` prefix, and creates
one subdir per video_id containing a relative symlink back to the flat file.

Dry-run only. Idempotent — skips existing symlinks.

Usage:
    python3 ivan_dev/scripts/build_audio_tree.py \\
        --jsonl data/ParlaSpeech-HR_v4-sample_15.jsonl \\
        --flat  data/ParlaSpeech-HR-v4_15/sample_15_audios
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--flat", required=True, help="dir containing the flat .flac files")
    a = ap.parse_args()

    flat = os.path.abspath(a.flat)
    if not os.path.isdir(flat):
        sys.exit(f"flat dir not found: {flat}")

    made, skipped, missing = 0, 0, 0
    for line in open(a.jsonl, encoding="utf-8"):
        audio_rel = json.loads(line)["audio"]
        sub, base = os.path.split(audio_rel)
        if not sub:
            print(f"audio path {audio_rel!r} has no video_id prefix, skipping")
            continue
        flat_file = os.path.join(flat, base)
        if not os.path.exists(flat_file):
            print(f"missing flat file: {flat_file}")
            missing += 1
            continue
        nested_dir = os.path.join(flat, sub)
        os.makedirs(nested_dir, exist_ok=True)
        link = os.path.join(nested_dir, base)
        if os.path.lexists(link):
            skipped += 1
            continue
        os.symlink(os.path.join("..", base), link)
        made += 1

    print(f"created {made}, already present {skipped}, missing flat files {missing}")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    main()
