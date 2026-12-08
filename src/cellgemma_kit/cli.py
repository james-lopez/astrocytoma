"""``cellgemma`` command-line interface.

Examples::

    # Google's reference example: Panobinostat on an A549 control cell
    cellgemma predict --drug Panobinostat --smiles 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1' \\
        --concentration 0.5 --replicates 3 --max-new-tokens 1024 --seed 42

    # MYC knockdown on a K562 control cell
    cellgemma predict --decoder k562 --knockdown MYC --readout GYPB HBZ NPM1

    # A screen from a CSV. Re-run the same command to resume after an interruption.
    cellgemma screen --perturbations panels/idh1_panel_0.5uM.csv \\
        --replicates 3 --readout CD274 --out results/screen1

    # Your own control cells from an .h5ad file
    cellgemma preprocess --h5ad screen.h5ad --decoder tahoe --control-key treatment \\
        --control-value DMSO --layer counts --out my_control.json

By default the model runs through the web app's model server when the app is running
(``./start.sh``), and is loaded into this process otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .backends import SamplingConfig, make_backend
from .constants import DECODERS, DEFAULT_MAX_NEW_TOKENS, MODEL_ID
from .controls import ControlProfile, list_bundled_controls
from .hub import AssetStore


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("backend")
    g.add_argument("--backend", default=os.environ.get("CELLGEMMA_BACKEND", "auto"),
                   choices=["auto", "mlx", "mlx-server", "mock"],
                   help="auto = the running web app's model server if there is one, otherwise load "
                        "MLX in this process; default from CELLGEMMA_BACKEND")
    g.add_argument("--mlx-model", default=os.environ.get("CELLGEMMA_MLX_MODEL"),
                   help="Converted MLX model folder (default: the one ./setup.sh created)")
    g.add_argument("--server-url", default=os.environ.get("CELLGEMMA_SERVER_URL"),
                   help="Model server for the mlx-server backend (default http://127.0.0.1:18790/v1)")


def _add_sampling_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("sampling")
    g.add_argument("--replicates", type=int, default=3, help="Independent samples per perturbation (default 3)")
    g.add_argument("--max-new-tokens", type=int, default=1024,
                   help=f"1024 ~ top 512 genes (fast); {DEFAULT_MAX_NEW_TOKENS} = full length as in Google's evaluation")
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--seed", type=int, default=None)


def _add_control_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("control cell")
    g.add_argument("--decoder", choices=list(DECODERS), help="Defaults to the profile decoder or tahoe for bundled cells")
    g.add_argument("--cell-index", type=int, default=0, help="Bundled control cell index (tahoe, k562)")
    g.add_argument("--control-json", help="Control profile JSON from `cellgemma preprocess`")


def _backend(args: argparse.Namespace):
    kind = args.backend
    if kind == "mock":
        print("MOCK OUTPUT - synthetic data only", file=sys.stderr)
        return make_backend("mock")
    try:
        if kind == "mlx-server":
            return make_backend("mlx-server", base_url=args.server_url)
        if kind == "mlx" or args.mlx_model:
            return make_backend("mlx", model_path=args.mlx_model)
        return make_backend("auto")
    except FileNotFoundError as exc:
        sys.exit(str(exc))


def _control(cg, args: argparse.Namespace) -> ControlProfile:
    if args.control_json:
        return ControlProfile.load(args.control_json, cg.store, decoder=args.decoder)
    return cg.control(args.decoder or "tahoe", args.cell_index)


def _sampling(args: argparse.Namespace) -> SamplingConfig:
    return SamplingConfig(temperature=args.temperature, max_new_tokens=args.max_new_tokens, seed=args.seed)


def _perturbation(cg, args: argparse.Namespace):
    if args.drug:
        if not (args.smiles and args.concentration):
            sys.exit("--drug needs --smiles and --concentration")
        return cg.drug(args.drug, args.smiles, args.concentration, args.unit)
    if args.knockdown:
        return cg.knockdown(*args.knockdown)
    if args.activation:
        return cg.activation(*args.activation)
    if args.cytokine:
        return cg.cytokine(*args.cytokine)
    if args.clinical:
        return cg.clinical(args.clinical)
    if args.raw_text:
        return cg.raw(Path(args.raw_text).read_text() if Path(args.raw_text).exists() else args.raw_text)
    sys.exit("Specify a perturbation: --drug, --knockdown, --activation, --cytokine, --clinical or --raw-text")


def _add_perturbation_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("perturbation (choose one)")
    g.add_argument("--drug", help="Drug name")
    g.add_argument("--smiles", help="Verified SMILES (for example from PubChem)")
    g.add_argument("--concentration", help="Number, in --unit (default uM)")
    g.add_argument("--unit", default="uM")
    g.add_argument("--knockdown", nargs="+", metavar="GENE", help="One gene, or several for a combination")
    g.add_argument("--activation", nargs="+", metavar="GENE", help="CRISPRa (norman decoder)")
    g.add_argument("--cytokine", nargs="+", metavar="GENE", help="Cytokine gene symbol(s), e.g. IFNG")
    g.add_argument("--clinical", help="Clinical treatment name (tisch decoder)")
    g.add_argument("--raw-text", help="Pre-formatted perturbation text, or a file containing it")


# ------------------------------------------------------------------ commands
def cmd_info(args: argparse.Namespace) -> None:
    print(f"cellgemma_kit {__version__}   model: {MODEL_ID}\n")
    print(f"{'decoder':<11} {'modality':<15} {'dataset':<32} {'field':<11} {'depth S':>8}  bundled")
    for d in DECODERS.values():
        depth = str(d.library_depth) if d.library_depth else "-"
        print(f"{d.name:<11} {d.modality:<15} {d.dataset:<32} {d.perturbation_field:<11} {depth:>8}  "
              f"{'yes' if d.bundled_controls else ''}")
    if args.controls:
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "cell_ids"}
                          for k, v in list_bundled_controls(AssetStore.from_env()).items()}, indent=2))


def cmd_kg(args: argparse.Namespace) -> None:
    print(AssetStore.from_env().kg_sentence(args.gene))


def cmd_prompt(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma
    from .prompts import wrap_turn

    cg = CellGemma(make_backend("mock"))
    bundle = cg.prompt(_perturbation(cg, args), _control(cg, args))
    print(wrap_turn(bundle.prompt) if args.wrapped else bundle.prompt)


def cmd_predict(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma

    cg = CellGemma(_backend(args))
    control = _control(cg, args)
    pert = _perturbation(cg, args)
    print(f"Predicting {pert.label} on {control.decoder}:{control.cell_id} "
          f"({args.replicates} replicate(s), max {args.max_new_tokens} tokens)...", file=sys.stderr)
    result = cg.predict(pert, control, args.replicates, _sampling(args))
    if args.out:
        Path(args.out).write_text(json.dumps(result.to_dict(top=args.top, include_vectors=True), indent=2))
        print(f"Wrote {args.out}", file=sys.stderr)
    _print_table(result.gene_table(args.top))
    for g in args.readout or []:
        print(f"\nReadout {g.upper()}: {json.dumps(result.readout(g))}")


def cmd_screen(args: argparse.Namespace) -> None:
    from .pipeline import CellGemma
    from .screen import read_perturbation_csv, run_screen

    cg = CellGemma(_backend(args))
    control = _control(cg, args)
    perts = [cg.from_spec(row) for row in read_perturbation_csv(args.perturbations)]

    def progress(done: int, total: int) -> None:
        print(f"[screen] {done}/{total} perturbations complete", file=sys.stderr, flush=True)

    summary = run_screen(cg, perts, control, args.out, replicates=args.replicates, sampling=_sampling(args),
                         readout_genes=args.readout or [], chunk_size=args.chunk_size,
                         save_vectors=not args.no_vectors, progress=progress,
                         extra_provenance={"command": " ".join(sys.argv)})
    print(f"Summary: {summary}")


def cmd_preprocess(args: argparse.Namespace) -> None:
    from .preprocess import profiles_from_anndata

    profiles = profiles_from_anndata(
        args.h5ad, args.decoder, control_key=args.control_key, control_values=args.control_value,
        layer=args.layer, use_raw=args.use_raw, gene_symbol_column=args.gene_symbol_column,
        mode=args.mode, k=args.k, max_profiles=args.max_profiles, library_depth=args.library_depth,
        seed=args.seed, id_prefix=args.id_prefix,
    )
    out = Path(args.out)
    if len(profiles) == 1:
        profiles[0].save(out)
        written = [out]
    else:
        out.mkdir(parents=True, exist_ok=True)
        written = [p.save(out / f"{p.cell_id}.json") for p in profiles]
    meta = profiles[0].metadata
    print(f"Wrote {len(written)} control profile(s) to {out}")
    print(f"Decoder gene coverage: {meta['decoder_gene_coverage']:.1%} "
          f"({meta['decoder_genes_matched']}/{meta['decoder_genes']}); "
          f"counts kept in decoder genes: {meta['fraction_counts_in_decoder_genes']:.1%}")
    if meta["decoder_gene_coverage"] < 0.7:
        print("WARNING: under 70% of decoder genes matched. Check that var names are HGNC symbols.", file=sys.stderr)


def cmd_smiles(args: argparse.Namespace) -> None:
    from .chem import canonical_smiles, pubchem_smiles

    for name in args.names:
        if args.from_smiles:
            print(f"{name}\t{canonical_smiles(name)}")
            continue
        info = pubchem_smiles(name, canonicalize=not args.no_canonical)
        print(f"{info['name']}\tCID {info['cid']}\t{info['smiles']}")


def _print_table(rows: list[dict[str, Any]]) -> None:
    print(f"\n{'dir':<5}{'gene':<12}{'freq':>6}{'rank':>7}{'mean LFC':>11}{'sd':>9}")
    for r in rows:
        sd = "not estimated" if r["sd_lfc"] is None else f"{r['sd_lfc']:.4f}"
        print(f"{r['direction']:<5}{r['gene']:<12}{r['frequency']:>6.2f}{r['mean_rank']:>7.1f}"
              f"{r['mean_lfc']:>11.4f} {sd:>8}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cellgemma", description="CellGemma on Apple silicon (research use only)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("info", help="List decoders (and bundled control cells with --controls)")
    p.add_argument("--controls", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("kg", help="Print a gene's knowledge-graph sentence")
    p.add_argument("gene")
    p.set_defaults(func=cmd_kg)

    p = sub.add_parser("prompt", help="Print the exact prompt that would be sent (no model needed)")
    _add_control_args(p)
    _add_perturbation_args(p)
    p.add_argument("--wrapped", action="store_true", help="Include the Gemma 4 turn wrapper")
    p.set_defaults(func=cmd_prompt)

    p = sub.add_parser("predict", help="Predict one perturbation")
    _add_backend_args(p)
    _add_control_args(p)
    _add_perturbation_args(p)
    _add_sampling_args(p)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--readout", nargs="*", metavar="GENE", help="Report LFC for these genes")
    p.add_argument("--out", help="Write full JSON result (with LFC vectors) here")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("screen", help="Run a resumable screen from a CSV of perturbations")
    _add_backend_args(p)
    _add_control_args(p)
    _add_sampling_args(p)
    p.add_argument("--perturbations", required=True, help="CSV: id,type,name,smiles,concentration,unit,genes,text")
    p.add_argument("--readout", nargs="*", metavar="GENE", help="Genes to score across the screen (e.g. GPNMB)")
    p.add_argument("--out", required=True, help="Output directory (re-run the same command to resume)")
    p.add_argument("--chunk-size", type=int, default=1, help="Perturbations per checkpoint (default 1)")
    p.add_argument("--no-vectors", action="store_true", help="Skip saving full LFC vectors")
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("smiles", help="Look up verified SMILES in PubChem (RDKit-canonicalized)")
    p.add_argument("names", nargs="+", help="Drug names (sent to PubChem), or SMILES with --from-smiles")
    p.add_argument("--no-canonical", action="store_true", help="Return PubChem's SMILES unchanged")
    p.add_argument("--from-smiles", action="store_true", help="Only canonicalize the given SMILES locally")
    p.set_defaults(func=cmd_smiles)

    p = sub.add_parser("preprocess", help="Build control profile(s) from an .h5ad of raw counts")
    p.add_argument("--h5ad", required=True)
    p.add_argument("--decoder", required=True, choices=list(DECODERS))
    p.add_argument("--control-key", help="obs column that marks controls (e.g. treatment)")
    p.add_argument("--control-value", nargs="+", help="Value(s) in that column for control cells (e.g. DMSO)")
    p.add_argument("--layer", help="Layer with raw counts (default: X)")
    p.add_argument("--use-raw", action="store_true", help="Use adata.raw")
    p.add_argument("--gene-symbol-column", help="var column with HGNC symbols if var_names are Ensembl IDs")
    p.add_argument("--mode", choices=["pool", "micro"], default="pool")
    p.add_argument("--k", type=int, help="Cells per micro-pseudobulk")
    p.add_argument("--max-profiles", type=int)
    p.add_argument("--library-depth", type=float, help="Override target library size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--id-prefix", default="control")
    p.add_argument("--out", required=True, help="JSON file (pool) or directory (micro)")
    p.set_defaults(func=cmd_preprocess)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
