"""Execute a notebook in-place with nbclient."""

from __future__ import annotations

import argparse

import nbformat
from nbclient import NotebookClient


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    notebook = nbformat.read(args.path, as_version=4)
    client = NotebookClient(notebook, timeout=args.timeout, kernel_name="python3")
    client.execute()
    nbformat.write(notebook, args.path)


if __name__ == "__main__":
    main()
