"""Command line.

    python -m accent_asr evaluate --model tiny --data /content/data --limit 62
    python -m accent_asr evaluate --model small --data /content/data
    python -m accent_asr summarise --results results/evaluation
"""
import argparse

from .evaluate import evaluate_model, summarise_models


def main(argv=None):
    parser = argparse.ArgumentParser(prog="accent_asr", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="transcribe the evaluation set with one model")
    ev.add_argument("--model", default="tiny", help="tiny, base, small, or a model path")
    ev.add_argument("--data", required=True, help="folder holding manifest.csv and the audio")
    ev.add_argument("--results", default="results/evaluation")
    ev.add_argument("--sentences", type=int, default=100, help="sentences per speaker")
    ev.add_argument("--limit", type=int, help="quick test: about this many clips in total")
    ev.add_argument("--batch-size", type=int, default=16)
    ev.add_argument("--label", help="name used in output files (default: the model name)")

    sm = sub.add_parser("summarise", help="WER by accent and speaker, with confidence intervals")
    sm.add_argument("--results", default="results/evaluation")
    sm.add_argument("--bootstrap", type=int, default=2000)

    ft = sub.add_parser("finetune", help="fine-tune whisper-tiny on one accent (Part 2).")
    ft.add_argument("--setup", required=True, choices=["full", "encoder", "decoder", "lora"])
    ft.add_argument("--data", required=True, help="folder containing manifest.csv and the audio")
    ft.add_argument("--results", default="results/finetune",
                    help="checkpoints go to <results>/<setup>")
    ft.add_argument("--epochs", type=int, default=5)
    ft.add_argument("--patience", type=int, default=2)
    ft.add_argument("--lr", type=float, default=None, help="default: 1e-5, or 1e-3 for lora")
    ft.add_argument("--batch-size", type=int, default=16)
    ft.add_argument("--seed", type=int, default=42)


    fg = sub.add_parser("figures", help="draw the README charts and tables from the results CSVs.")
    fg.add_argument("--results", default="results")
    fg.add_argument("--out", default="figures")


    args = parser.parse_args(argv)
    if args.command == "evaluate":
        evaluate_model(args.model, args.data, f"{args.data}/manifest.csv", args.results,
                       n_sentences=args.sentences, limit=args.limit,
                       batch_size=args.batch_size, label=args.label)
    elif args.command == "summarise":
        by_accent, _ = summarise_models(args.results, n_boot=args.bootstrap)
        cols = ["model", "accent", "speakers", "utterances", "wer", "ci_low", "ci_high"]
        print(by_accent[cols].to_string(index=False, float_format="%.3f"))


    elif args.command == "finetune":
        from .data import load_manifest
        from .finetune import fine_tune
        from .splits import make_splits


        train, val, _ = make_splits(load_manifest(f"{args.data}/manifest.csv"))
        fine_tune(args.setup, train, val, args.data, f"{args.results}/{args.setup}",
                  epochs=args.epochs, patience=args.patience, lr=args.lr,
                  batch_size=args.batch_size, seed=args.seed)

    elif args.command == "figures":
        from .figures import make_all
        make_all(args.results, args.out)


if __name__ == "__main__":
    main()
