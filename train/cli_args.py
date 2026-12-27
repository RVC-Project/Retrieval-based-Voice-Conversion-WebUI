"""Training CLI options, including the positional forms used by older launchers."""

import argparse
import math
import sys


def boolean(text):
    value = text.lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def arguments(argv):
    return sys.argv[1:] if argv is None else argv


def legacy(argv):
    return bool(argv and not argv[0].startswith("-"))


def option(parser, positional, name, **kwargs):
    if positional:
        parser.add_argument(name.replace("-", "_"), **kwargs)
    else:
        parser.add_argument("--" + name, required="default" not in kwargs, **kwargs)


def preprocess_args(argv=None):
    argv = arguments(argv)
    old = legacy(argv)
    p = argparse.ArgumentParser(
        description="Slice a dataset into training and 16 kHz WAV pairs.",
        epilog="Legacy: INPUT SR WORKERS EXP_DIR NOPARALLEL SECONDS [MANIFEST]",
    )
    option(p, old, "input", default="")
    option(p, old, "sr", type=positive)
    option(p, old, "workers", type=positive, default=1)
    option(p, old, "exp-dir")
    if old:
        p.add_argument("noparallel", type=boolean)
        p.add_argument("seconds", type=float)
        p.add_argument("manifest", nargs="?", default="")
    else:
        p.add_argument("--noparallel", action="store_true")
        p.add_argument("--seconds", type=float, default=3.7)
        p.add_argument("--manifest", default="")
    args = p.parse_args(argv)
    if not args.input and not args.manifest:
        p.error("provide --input or --manifest")
    if not math.isfinite(args.seconds) or args.seconds <= 0.3:
        p.error("seconds must exceed the 0.3 s overlap")
    return args


def extraction_parser(description, epilog):
    # @LebedevIV (#2850): named options and an explicit way to regenerate caches.
    p = argparse.ArgumentParser(description=description, epilog=epilog)
    p.add_argument(
        "--force",
        "--force-regenerate",
        action="store_true",
        help="Regenerate even current features for this stage.",
    )
    return p


def partition(p, old):
    option(p, old, "parts", type=positive, default=1)
    option(p, old, "part", type=int, default=0)


def parse_partition(p, argv):
    args = p.parse_args(argv)
    if not 0 <= args.part < args.parts:
        p.error("part must be in [0, parts)")
    return args


def f0_args(argv=None):
    p = extraction_parser(
        "Extract AstraF0 pitch on the automatically selected CUDA device or CPU.",
        "Example: --exp-dir logs/demo --force",
    )
    p.add_argument("--exp-dir", required=True)
    return p.parse_args(argv)


def hubert_args(argv=None):
    argv = arguments(argv)
    old = legacy(argv)
    p = extraction_parser(
        "Extract HuBERT features.",
        "Legacy: DEVICE PARTS PART [GPU] EXP_DIR VERSION HALF",
    )
    option(p, old, "device", default="cpu", help="cpu, cuda[:N], or privateuseone:0")
    partition(p, old)
    if old:
        p.add_argument("gpu", nargs="?", type=int)
    else:
        p.add_argument("--gpu", type=int)
    option(p, old, "exp-dir")
    option(p, old, "version", choices=("v1", "v2"))
    if old:
        p.add_argument("half", type=boolean)
    else:
        p.add_argument("--half", type=boolean, nargs="?", const=True, default=False)
    return parse_partition(p, argv)


def index_args(argv=None):
    argv = arguments(argv)
    old = legacy(argv)
    p = argparse.ArgumentParser(
        description="Build FAISS feature indexes.",
        epilog="Legacy: EXPERIMENT VERSION OUTPUT WORKERS [MODE]",
    )
    option(p, old, "experiment")
    option(p, old, "version", choices=("v1", "v2"))
    option(p, old, "output", default="assets/indices")
    option(p, old, "workers", type=positive, default=1)
    p.add_argument(
        "mode" if old else "--mode",
        nargs="?" if old else None,
        default="auto",
        choices=("auto", "single", "multi"),
    )
    p.add_argument("--force", action="store_true", help="Rebuild existing indexes.")
    return p.parse_args(argv)
