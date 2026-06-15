"""Entry point for ``python -m mofu`` and the ``mofu`` console script."""

from __future__ import annotations

from mofu.cli import app


def main() -> None:
    app()


if __name__ == "__main__":
    main()
