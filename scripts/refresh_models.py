"""Write the image model TOMLs and standby profiles from OpenRouter's image model list.

    python scripts/refresh_models.py                # asks OpenRouter
    python scripts/refresh_models.py --list FILE    # reads FILE (the JSON of GET /api/v1/images/models)
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOMLS = ROOT / "engine_openrouter" / "endpoints" / "IMG-Models"
STANDBY = ROOT / "engine_openrouter" / "profiles" / "standby" / "IMG"
URL = "https://openrouter.ai/api/v1/images/models"
LISTS = {"aspect_ratio": "Aspect ratio", "resolution": "Resolution", "quality": "Quality",
         "background": "Background", "output_format": "Output format"}


def value(v) -> str:
    """A string, number or boolean; JSON writes each as TOML and YAML read it."""
    return json.dumps(v, ensure_ascii=False)


def render(model: dict) -> tuple[str, str]:
    """The TOML and the standby profile of one model."""
    mid, label = model["id"], model["name"]
    short = mid.split("/")[-1]
    sp = model["supported_parameters"]
    lines = [f"id = {value(short)}", f"label = {value(label)}", 'category = "IMG"', 'platform = "openrouter"',
             f"endpoint = {value(mid)}", f"description = {value(model['description'])}"]
    for name, title in LISTS.items():
        if name in sp:
            lines += ["", f"[params.{name}]", f"label = {value(title)}", 'type = "select"', "options = ["]
            lines += [f"  {{ value = {value(v)}, label = {value(str(v))} }}," for v in sp[name]["values"]]
            lines.append("]")
    if "seed" in sp:
        lines += ["", "[params.seed]", 'label = "Seed"', 'type = "integer"']
    profile = ["platform: openrouter", "media_type: image", f"endpoint: {value(mid)}",
               f"description: {value(label)}", "parameters: {}",
               f"max_references: {sp.get('input_references', {}).get('max', 0)}",
               'prompt_prefix: ""', 'prompt_suffix: ""']
    return "\n".join(lines) + "\n", "\n".join(profile) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", type=Path, metavar="FILE", help="JSON file of the image model list")
    path = parser.parse_args().list
    if path:
        text = path.read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(URL) as r:
            text = r.read().decode("utf-8")
    # Everything is rendered before anything is removed, so a failed run leaves the list as it was.
    files = {m["id"].split("/")[-1]: render(m) for m in json.loads(text)["data"]}
    if not files:
        sys.exit("no image models found; nothing changed")
    for old in [*TOMLS.glob("*.toml"), *STANDBY.glob("*.yaml")]:
        old.unlink()
    for short, (toml, profile) in files.items():
        (TOMLS / f"{short}.toml").write_text(toml, encoding="utf-8", newline="\n")
        (STANDBY / f"{short}.yaml").write_text(profile, encoding="utf-8", newline="\n")
    print(f"{len(files)} IMG models written")


if __name__ == "__main__":
    main()
