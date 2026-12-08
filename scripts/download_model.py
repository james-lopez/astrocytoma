#!/usr/bin/env python3
"""Download google/cellgemma-e4b to a local folder and record the exact revision.

``./setup.sh`` runs this for you. To run it by hand from the repository root::

    .venv/bin/python scripts/download_model.py --local-dir models/cellgemma-e4b
    .venv/bin/python scripts/download_model.py --local-dir models/cellgemma-e4b --helpers-only

The full download is about 15.6 GB (three BF16 safetensors shards plus ~140 MB of
helper files). ``--helpers-only`` fetches just the decoders, control cells, knowledge-graph
sentences and tokenizer, which is all that is needed once a converted MLX model exists.

An interrupted download resumes when you run the same command again. The commit hash
is written to ``<local-dir>/.cellgemma_revision`` and is reported in every result's
provenance record. Pass ``--revision <sha>`` to use a different revision. The model is
not gated: no Hugging Face account or token is required.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

HELPER_PATTERNS = [
    "decoders/*", "controls_sample.json", "kg_sentences.json",
    "tokenizer.json", "tokenizer_config.json", "config.json", "generation_config.json", "README.md",
]
TESTED_REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", required=True, type=Path)
    ap.add_argument("--repo-id", default="google/cellgemma-e4b")
    ap.add_argument("--revision", help="Branch, tag or commit (default: tested commit for Google, main for other repos)")
    ap.add_argument("--helpers-only", action="store_true", help="Skip the 15.5 GB of weights")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    revision = args.revision or (TESTED_REVISION if args.repo_id == "google/cellgemma-e4b" else None)
    sha = HfApi().model_info(args.repo_id, revision=revision).sha
    marker = args.local_dir / ".cellgemma_revision"
    if marker.exists() and marker.read_text().strip() != sha:
        ap.error("Destination contains a different revision. Use a new directory or specify the original --revision.")
    print(f"Downloading {args.repo_id}@{sha} to {args.local_dir} "
          f"({'helper files only' if args.helpers_only else 'full model, ~15.6 GB'})...", flush=True)
    os.makedirs(args.local_dir, exist_ok=True)
    snapshot_download(
        args.repo_id,
        revision=sha,
        local_dir=args.local_dir,
        allow_patterns=HELPER_PATTERNS if args.helpers_only else None,
    )
    (args.local_dir / ".cellgemma_revision").write_text(sha + "\n")
    size = sum(f.stat().st_size for f in args.local_dir.rglob("*") if f.is_file()) / 1e9
    print(f"Done: {size:.1f} GB in {args.local_dir} (revision {sha}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
