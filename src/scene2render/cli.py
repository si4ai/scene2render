"""Minimal command line for the bootstrap skeleton."""

from __future__ import annotations

import argparse

from scene2render import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scene2render")
    parser.add_argument("--version", action="version", version=f"scene2render {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
