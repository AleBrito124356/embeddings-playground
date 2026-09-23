#!/usr/bin/env python3
"""Checkout shim: ``python cli.py ...`` keeps working from the repo root.

The real CLI lives in :mod:`embeddings_playground.cli`. After ``pip install .``
the same commands are available as the ``embeddings-playground`` console
script (or ``python -m embeddings_playground``).
"""

from embeddings_playground.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
