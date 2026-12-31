# engine-openrouter — OpenRouter Engine for the host app

Engine wrapping the [OpenRouter](https://openrouter.ai) API via the
OpenAI-compatible SDK behind the host app's uniform Engine interface.
Generators call this Engine instead of importing the OpenAI SDK directly.
OpenRouter routes to 300+ LLM and vision models (Claude, ChatGPT, Gemini,
DeepSeek, etc.) through a single API.

## Quick Start

```bash
# Clone into a host app project
git clone https://github.com/vivid-allusion/engine-openrouter.git \
  .00_TOOLS/GENERATORS/ENGINES/engine-openrouter/

# Or pip install
pip install git+https://github.com/vivid-allusion/engine-openrouter.git
```

## Usage

```python
from engine_openrouter import Engine, InputFile
from pathlib import Path

profile = {
    "platform": "openrouter",
    "endpoint": "deepseek/deepseek-chat",
    "media_type": "text",
    "parameters": {"temperature": 0.7, "max_tokens": 1024},
}

engine = Engine(profile, "/tmp/output", api_key="sk-or-...")
results = engine.run([InputFile(path=Path("prompt.md"), prompt="Write a haiku")])

for r in results:
    print(r.status, r.path)
```

## API Key

Set `OPENROUTER_API_KEY` in your environment or `.env` file:

```bash
export OPENROUTER_API_KEY=sk-or-v1-your_key_here
```

Get a key at https://openrouter.ai/keys

## Repo Structure

```
engine-openrouter/
├── engine.py          ← Engine class wrapping openai SDK (OpenRouter base_url)
├── datatypes.py       ← InputFile, OutputFile, ProgressEvent, EngineError
├── metadata.py        ← Zero-dependency identity constants
├── __init__.py        ← Re-exports
├── pyproject.toml     ← pip install definition
├── requirements.txt   ← openai>=1.0
├── endpoints/
│   ├── IMG-Models/    ← 67 image models (written by scripts/refresh_models.py)
│   ├── VID-Models/    ← 37 video models (written by scripts/refresh_models.py --videos)
│   ├── TXT-Models/    ← 369 chat models (written by scripts/refresh_models.py)
│   └── Vision-Models/ ← 247 vision models (written by scripts/refresh_models.py)
└── tests/
    └── test_engine.py ← 23 unit tests
```

## Supported Models

### TXT-Models (LLM)
- every chat model on OpenRouter's list of 30 Dec 2026, one file each

### Vision-Models
- those of them that read pictures

More models can be added by dropping TOML files into `endpoints/TXT-Models/`
or `endpoints/Vision-Models/`.

## Contract

See the Transceiver's engine contract for the full Engine specification.

## License

MIT, see [LICENSE](LICENSE).
