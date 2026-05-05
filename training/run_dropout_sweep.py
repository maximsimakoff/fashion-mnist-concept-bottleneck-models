"""Module wrapper for the hybrid dropout sweep."""

from __future__ import annotations

from config import Config
from training.train_hybrid import run_dropout_sweep


def main() -> None:
    """Run the configured hybrid dropout sweep."""
    # Use the default Config.DROPOUT_VALUES list so the run matches the report.
    run_dropout_sweep(Config())


if __name__ == "__main__":
    main()
