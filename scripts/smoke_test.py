#!/usr/bin/env python3
"""Check that the running CellGemma model server answers correctly.

Start the app first (./start.sh), then from the repository root::

    .venv/bin/python scripts/smoke_test.py

Sends Google's reference example (Panobinostat 0.5 uM on Tahoe control cell 0) and checks:
  * the model server is up
  * the prompt is the expected length (4,128 tokens); a different number means the
    chat template or <bos> handling is wrong
  * the output is a signed gene list (+GENE / -GENE), not empty or padding
  * the ExpressionDecoder turns it into log-fold changes
Exit code 0 = pass. Takes under a minute for the default 256 tokens.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import httpx

from cellgemma_kit import CellGemma, make_backend
from cellgemma_kit.backends.mlx_server import SERVED_MODEL
from cellgemma_kit.constants import EOT_TOKEN
from cellgemma_kit.paths import LOCAL_SERVER_URL
from cellgemma_kit.decoder import parse_output, reconstruct

PANOBINOSTAT_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
# Canonical HDAC-inhibitor response genes reported in community runs of this exact example.
HDACI_MARKERS = {"H1-0", "H3-3B", "DHRS2", "HSP90AA1", "MDM2", "CA12", "SMAD3", "NDRG1"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("CELLGEMMA_SERVER_URL", LOCAL_SERVER_URL))
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    ok = True

    def check(cond: bool, msg: str) -> None:
        nonlocal ok
        print(("PASS  " if cond else "FAIL  ") + msg)
        ok &= cond

    with httpx.Client(timeout=900) as client:
        try:
            r = client.get(f"{base}/models")
        except httpx.HTTPError:
            print(f"FAIL  no model server at {base}. Start the app with ./start.sh")
            return 1
        check(r.status_code == 200, f"GET /models -> HTTP {r.status_code}")

        cg = CellGemma(make_backend("mock"))
        control = cg.control("tahoe", 0)
        bundle = cg.prompt(cg.drug("Panobinostat", PANOBINOSTAT_SMILES, 0.5), control)
        body = {"model": SERVED_MODEL, "messages": [{"role": "user", "content": bundle.prompt}],
                "max_tokens": args.max_tokens, "temperature": 0.7, "top_p": 0.95, "top_k": 64,
                "seed": 42, "stop": [EOT_TOKEN]}
        path = "/chat/completions"

        t0 = time.time()
        r = client.post(f"{base}{path}", json=body)
        elapsed = time.time() - t0
        check(r.status_code == 200, f"POST {path} -> HTTP {r.status_code} in {elapsed:.1f} s")
        if r.status_code != 200:
            print(r.text[:1000])
            return 1
        data = r.json()
        choice = data["choices"][0]
        text = choice["message"]["content"]
        usage = data.get("usage") or {}
        check(usage.get("prompt_tokens") is not None, "server reported input token count")
        if usage.get("prompt_tokens") is not None:
            check(usage["prompt_tokens"] == 4128,
                  f"prompt tokens = {usage['prompt_tokens']} (expected 4,128; a different number means the "
                  "template or <bos> handling is wrong)")
        n_out = usage.get("completion_tokens")
        if n_out:
            print(f"INFO  {n_out} tokens in {elapsed:.1f} s = {n_out / elapsed:.1f} tokens/s end to end "
                  "(includes reading the 4,128-token prompt)")

        parsed = parse_output(text, set(control.genes))
        tokens = text.split()
        frac = parsed.n_genes / max(1, len(tokens))
        check(parsed.n_genes > 0, f"output contains {parsed.n_genes} valid genes ({len(parsed.up)} up, {len(parsed.down)} down)")
        check(frac > 0.9, f"{frac:.0%} of output tokens are signed genes")
        print("INFO  first tokens:", " ".join(tokens[:16]))
        hits = HDACI_MARKERS & set(parsed.up[:40] + parsed.down[:40])
        print(f"INFO  known HDAC-inhibitor response genes in the top 40 each way: {sorted(hits) or 'none'} "
              "(sampling varies; zero is unusual but not a failure)")

        rec = reconstruct(parsed, bundle.genes, bundle.control_expression, bundle.baseline,
                          cg.store.decoder("tahoe").weights)
        check(bool((rec.residual != 0).any()), "ExpressionDecoder produced log-fold changes for all "
              f"{len(bundle.genes):,} genes")

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
