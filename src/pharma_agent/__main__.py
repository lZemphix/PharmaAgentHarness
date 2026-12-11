"""Module entry point for `python -m pharma_agent`."""

from __future__ import annotations

import sys

from pharma_agent.cli import main

if __name__ == "__main__":
    sys.exit(main())
