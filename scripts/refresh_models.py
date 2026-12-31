"""Write the model TOMLs from OpenRouter's lists: image and video models with standby profiles, chat (TXT) and vision models.

    python scripts/refresh_models.py                # asks OpenRouter (/images/models and /models)
    python scripts/refresh_models.py --list FILE    # reads FILE (the JSON of GET /api/v1/models or /images/models); writes only what it holds
    python scripts/refresh_models.py --videos [FILE]  # the video models only: asks OpenRouter (/videos/models), or reads FILE (its JSON)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from decimal import Decimal
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENDPOINTS = ROOT / "engine_openrouter" / "endpoints"
TXT = ENDPOINTS / "TXT-Models"
VISION = ENDPOINTS / "Vision-Models"
STANDBY = ROOT / "engine_openrouter" / "profiles" / "standby"
URL = "https://openrouter.ai/api/v1/images/models"
MODELS_URL = "https://openrouter.ai/api/v1/models"
VIDEOS_URL = "https://openrouter.ai/api/v1/videos/models"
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


def render_video(model: dict) -> tuple[str, str]:
    """The TOML and the standby profile of one video model."""
    mid, label = model["id"], model["name"]
    lines = [f"id = {value(mid.split('/')[-1])}", f"label = {value(label)}", 'category = "VID"', 'platform = "openrouter"',
             f"endpoint = {value(mid)}", f"description = {value(model['description'])}"]
    for output in model["output_modalities"]:
        for name, spec in output["supported_parameters"].items():
            if spec["type"] == "enum":
                lines += ["", f"[params.{name}]", f"label = {value(name.replace('_', ' ').capitalize())}",
                          'type = "select"', "options = ["]
                lines += [f"  {{ value = {value(v)}, label = {value(str(v))} }}," for v in spec["values"]]
                lines.append("]")
    takes_still = "first_frame" in (model["supported_frame_images"] or [])
    profile = ["platform: openrouter", "media_type: video", f"endpoint: {value(mid)}",
               f"description: {value(label)}", "parameters: {}", f"max_references: {int(takes_still)}",
               'prompt_prefix: ""', 'prompt_suffix: ""']
    return "\n".join(lines) + "\n", "\n".join(profile) + "\n"


def is_chat(m: dict) -> bool:
    """A chat call that answers in text; not a batch entry, not a "~...-latest" alias."""
    return ("/api/v1/chat/completions" in (m.get("endpoints") or []) and "text" in m["architecture"]["output_modalities"]
            and not m["id"].endswith(":batch") and not m["id"].startswith("~"))


def per_million(price) -> float | None:
    """USD per 1M tokens from OpenRouter's per-token price; None for the routers priced -1."""
    v = Decimal(price or 0)
    return None if v < 0 else float(v * 1000000)


def render_chat(m: dict, stem: str, category: str) -> str:
    """The TXT or Vision TOML of one chat model."""
    sp = m["supported_parameters"]
    lines = [f"id = {value(stem)}", f"label = {value(m['name'])}", f"category = {value(category)}", 'platform = "openrouter"',
             f"endpoint = {value(m['id'])}", f"description = {value(m['description'])}", "", "[pricing]", 'type = "real_time"']
    for key, src in (("input", "prompt"), ("output", "completion")):
        price = per_million(m["pricing"].get(src))
        if price is not None:
            lines.append(f"{key} = {value(price)}")
    lines.append('currency = "USD per 1M tokens"')
    if category == "VISION":
        lines += ["", "[general]", "batch_mode = false", "enabled = true"]
    if "temperature" in sp:
        lines += ["", "[params.temperature]", 'label = "Temperature"', 'type = "number"', "default = 0.5", "min = 0.0",
                  "max = 2.0", "step = 0.1"]
    if "max_tokens" in sp:
        cap = m["top_provider"].get("max_completion_tokens") or m["context_length"]
        lines += ["", "[params.max_tokens]", 'label = "Max Output Tokens"', 'type = "integer"',
                  f"default = {min(4096, cap)}", "min = 1", f"max = {cap}"]
    efforts = (m.get("reasoning") or {}).get("supported_efforts") or []
    if efforts:
        lines += ["", "[params.reasoning_effort]", 'label = "Reasoning effort"', 'type = "select"', "options = ["]
        lines += [f"  {{ value = {value(e)}, label = {value(e)} }}," for e in efforts]
        lines.append("]")
    return "\n".join(lines) + "\n"


def write_chat(text: str) -> None:
    """TXT and Vision TOMLs of every chat model; a model that already has a file keeps its name."""
    models = [m for m in json.loads(text)["data"] if is_chat(m)]
    if not models:
        sys.exit("no chat models found; nothing changed")
    kept = {}
    for old in [*TXT.glob("*.toml"), *VISION.glob("*.toml")]:
        kept[tomllib.loads(old.read_text(encoding="utf-8"))["endpoint"]] = old.stem
    files = {}
    for m in models:
        stem = kept.get(m["id"]) or re.sub(r"[/:]", "_", m["id"])
        files[TXT / f"{stem}.toml"] = render_chat(m, stem, "TXT")
        if "image" in m["architecture"]["input_modalities"]:
            files[VISION / f"{stem}.toml"] = render_chat(m, stem, "VISION")
    for old in [*TXT.glob("*.toml"), *VISION.glob("*.toml")]:
        old.unlink()
    for path, toml in files.items():
        path.write_text(toml, encoding="utf-8", newline="\n")
    print(f"{len(models)} TXT and {sum(p.parent == VISION for p in files)} Vision models written")


def write_shelf(text: str, shelf: str, draw) -> None:
    """TOMLs and standby profiles of one shelf, IMG or VID."""
    tomls, standby = ENDPOINTS / f"{shelf}-Models", STANDBY / shelf
    # Everything is rendered before anything is removed, so a failed run leaves the list as it was.
    files = {m["id"].split("/")[-1]: draw(m) for m in json.loads(text)["data"]}
    if not files:
        sys.exit(f"no {shelf} models found; nothing changed")
    for old in [*tomls.glob("*.toml"), *standby.glob("*.yaml")]:
        old.unlink()
    for short, (toml, profile) in files.items():
        (tomls / f"{short}.toml").write_text(toml, encoding="utf-8", newline="\n")
        (standby / f"{short}.yaml").write_text(profile, encoding="utf-8", newline="\n")
    print(f"{len(files)} {shelf} models written")



def fetch(url: str) -> str:
    with urllib.request.urlopen(url) as r:
        return r.read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", type=Path, metavar="FILE", help="JSON file of the model list: chat models (TXT, Vision) or image models (IMG)")
    parser.add_argument("--videos", metavar="FILE", nargs="?", const="", help="refresh only the video models (VID), from FILE if given")
    args = parser.parse_args()
    if args.videos is not None:
        write_shelf(Path(args.videos).read_text(encoding="utf-8") if args.videos else fetch(VIDEOS_URL), "VID", render_video)
        return
    path = args.list
    if path:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)["data"]
        if any(is_chat(m) for m in data):
            write_chat(text)
        else:
            write_shelf(text, "IMG", render)
        return
    write_chat(fetch(MODELS_URL))
    write_shelf(fetch(URL), "IMG", render)


if __name__ == "__main__":
    main()
