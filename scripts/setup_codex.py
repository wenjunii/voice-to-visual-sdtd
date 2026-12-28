"""Set up optional Codex defaults for this checkout only."""

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRESET = 'model = "gpt-6.3-astra"\nmodel_reasoning_effort = "xhigh"\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show", action="store_true",
        help="Print the suggested TOML without reading or writing any settings.",
    )
    if parser.parse_args(argv).show:
        print(PRESET, end="")
        return 0

    directory = PROJECT_ROOT / ".codex"
    config = directory / "config.toml"
    try:
        # A linked directory could point to the user's global Codex settings.
        if directory.resolve() != directory:
            print("Refusing to write through a linked .codex directory.", file=sys.stderr)
            return 1
        directory.mkdir(exist_ok=True)
        try:
            with config.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(PRESET)
        except FileExistsError:
            if not config.is_file():
                raise
            print("Existing .codex/config.toml left unchanged. Use --show to see the preset.")
            return 0
    except (OSError, RuntimeError) as exc:
        print(f"Could not create local Codex settings: {exc}", file=sys.stderr)
        return 1

    print("Created .codex/config.toml for this checkout (GPT-6.3 Astra, Extra High).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
