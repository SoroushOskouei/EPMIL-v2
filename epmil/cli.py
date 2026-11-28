"""python -m epmil {preprocess,train,predict,extractors} [--config file.yaml] [--flags]"""
from __future__ import annotations

import argparse
import importlib

from .config import PredictConfig, PreprocessConfig, TrainConfig, add_dataclass_args, build_config

COMMANDS = {
    "preprocess": (PreprocessConfig, "epmil.preprocess", "run_preprocess",
                   "Segment tissue (infer.py), tile at a chosen MPP and extract features."),
    "train": (TrainConfig, "epmil.train", "train", "Train EP-MIL on extracted features."),
    "predict": (PredictConfig, "epmil.predict", "predict", "Classify slides, optionally with heatmaps."),
}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="epmil", description="Evolving prototype-based MIL for WSIs")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (cls, _, _, help_text) in COMMANDS.items():
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--config", default=None, help="YAML/JSON file with default values")
        add_dataclass_args(sp, cls)
    sub.add_parser("extractors", help="List available feature extractors")
    args = parser.parse_args(argv)

    if args.command == "extractors":
        from .extractors import list_extractors
        print(list_extractors())
        return
    cls, module, fn, _ = COMMANDS[args.command]
    getattr(importlib.import_module(module), fn)(build_config(cls, args))


if __name__ == "__main__":
    main()
