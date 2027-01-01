"""Allow invoking the CLI via ``python -m golfo_lab``."""

from .cli import main


if __name__ == "__main__":
    raise SystemExit(main())
