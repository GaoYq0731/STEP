"""Command line interface for STEP."""

import argparse
from importlib import import_module

from . import __version__

COMMANDS = {
    "preprocess": ("fit", "Prepare graph files for training or evaluation"),
    "train": ("fit", "Train an FC or UVU potential"),
    "evaluate": ("evaluation", "Measure errors on labelled structures"),
    "md": ("jax_backend.md", "Run JAX-MD dynamics with a STEP checkpoint"),
    "export-lammps": ("export_lammps", "Export and verify a TorchScript potential"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="step-potential",
        description="STEP magnetic interatomic potentials",
        epilog="Use step-potential COMMAND --help for command options.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "command",
        choices=COMMANDS,
        metavar="COMMAND",
        help="\n".join(f"{key:16}{desc}" for key, (_, desc) in COMMANDS.items()),
    )
    parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    module = import_module(f".{COMMANDS[args.command][0]}", __package__)
    run = module.preprocess_main if args.command == "preprocess" else module.main
    run(args.args)
