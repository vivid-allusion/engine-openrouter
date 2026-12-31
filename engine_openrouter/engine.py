import base64
import json
import os
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from .datatypes import EngineError, InputFile, OutputFile, ProgressEvent
from .runner import sampling


class Engine:
    PLATFORM: str = "openrouter"
    PROVIDER_NAME: str = "OpenRouter"
    PROVIDER_HOMEPAGE: str = "https://openrouter.ai"
    API_KEY_ENV_VAR: str = "OPENROUTER_API_KEY"
    API_KEY_PATTERN: str = r"^sk-or-[A-Za-z0-9-]{20,}$"

    def __init__(
        self,
        profile: dict,
        output_dir: str | Path,
        api_key: str | None = None,
        on_progress: "Callable[[str], None] | None" = None,
    ):
        self._profile = profile
        self._output_dir = Path(output_dir)
        self._api_key = api_key
        self._on_progress = on_progress
        self._prefix = profile.get("prompt_prefix", "")
        self._suffix = profile.get("prompt_suffix", "")
        self._concurrency = profile.get("concurrency", 1)

    def run(self, inputs: list[InputFile]) -> list[OutputFile]:
        self._validate_preflight()

        from openai import OpenAI

        if self._concurrency > 1:
            client = OpenAI(
                base_url=self._base_url(),
                api_key=self._resolve_api_key(),
                max_retries=0,
            )
        else:
            client = OpenAI(
                base_url=self._base_url(),
                api_key=self._resolve_api_key(),
            )
        endpoint = self._profile["endpoint"]
        params = dict(self._profile.get("parameters", {}))
        media_type = self._profile.get("media_type", "")
        self._output_dir.mkdir(parents=True, exist_ok=True)

        if self._concurrency > 1:
            from . import runner

            return runner.run_batch(self, inputs, client)

        results: list[OutputFile] = []
        total = len(inputs)

        for idx, item in enumerate(inputs):
            self._emit(f"Processing Markdown file {idx + 1}/{total}...")
            prompt = f"{self._prefix}{item.prompt}{self._suffix}".strip()
            if not prompt:
                output = OutputFile(
                    source_path=item.path,
                    status="error",
                    error_msg="Empty prompt after applying prefix/suffix",
                    media_type=media_type,
                )
                results.append(output)
                continue

            try:
                if media_type in ("image", "video"):
                    make = self._make_image if media_type == "image" else self._make_video
                    dest = make(client, prompt, item, idx)
                    results.append(
                        OutputFile(
                            source_path=item.path,
                            path=dest,
                            status="ok",
                            media_type=media_type,
                        )
                    )
                    continue
                messages = self._build_messages(prompt, item, media_type)
                completion = client.chat.completions.create(
                    model=endpoint,
                    messages=messages,
                    **sampling(params),
                )

                content = completion.choices[0].message.content
                if not content:
                    output = OutputFile(
                        source_path=item.path,
                        status="error",
                        error_msg="No content returned from OpenRouter",
                        media_type=media_type,
                    )
                else:
                    ts = self._now_string()
                    dest = self._output_dir / f"{ts}-{item.path.stem}-{idx}.txt"
                    dest.write_text(content, encoding="utf-8")
                    output = OutputFile(
                        source_path=item.path,
                        path=dest,
                        status="ok",
                        media_type=media_type,
                    )

            except Exception as exc:
                output = OutputFile(
                    source_path=item.path,
                    status="error",
                    error_msg=str(exc),
                    media_type=media_type,
                )

            results.append(output)

        return results

    def _validate_preflight(self):
        if not self._profile.get("endpoint"):
            raise EngineError("Missing 'endpoint' in profile")
        if (
            isinstance(self._concurrency, bool)
            or not isinstance(self._concurrency, int)
            or self._concurrency < 1
        ):
            raise EngineError(
                f"Invalid 'concurrency' in profile: {self._concurrency!r} — "
                "must be a whole number >= 1"
            )
        try:
            from openai import OpenAI  # noqa: F401
        except ImportError:
            raise EngineError(
                "openai SDK not installed. Run: pip install openai"
            ) from None
        if not self._resolve_api_key():
            raise EngineError(
                f"{self.API_KEY_ENV_VAR} not set in environment or .env file"
            )

    def _resolve_api_key(self) -> str:
        if self._api_key:
            return self._api_key
        return os.environ.get(self.API_KEY_ENV_VAR, "")

    def _base_url(self) -> str:
        return os.environ.get("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1"

    def _make_image(self, client, prompt: str, item: InputFile, idx: int) -> Path:
        params = {
            k: v
            for k, v in self._profile.get("parameters", {}).items()
            if v is not None and v != ""
        }
        # Each model takes only so many reference pictures; the profile carries its limit.
        urls = item.reference_urls[: self._profile.get("max_references", 0)]
        body = {"model": self._profile["endpoint"], "prompt": prompt, **params}
        if urls:
            body["input_references"] = [
                {"type": "image_url", "image_url": {"url": u}} for u in urls
            ]
        reply = client.post("/images", body=body, cast_to=object)
        picture = reply["data"][0]
        if picture.get("url"):
            with urllib.request.urlopen(picture["url"]) as r:
                data = r.read()
        elif picture.get("b64_json"):
            data = base64.b64decode(picture["b64_json"])
        else:
            raise ValueError("No image returned from OpenRouter")
        ext = params.get("output_format", "png")
        dest = self._output_dir / f"{self._now_string()}-{item.path.stem}-{idx}.{ext}"
        dest.write_bytes(data)
        return dest

    def _make_video(self, client, prompt: str, item: InputFile, idx: int) -> Path:
        from openai import HttpxBinaryResponseContent

        body = {
            "model": self._profile["endpoint"],
            "prompt": prompt,
            **sampling(self._profile.get("parameters", {})),
        }
        urls = item.reference_urls[: self._profile.get("max_references", 0)]
        if urls:
            body["frame_images"] = [
                {"type": "image_url", "image_url": {"url": urls[0]}, "frame_type": "first_frame"}
            ]
        # A replayed submit could bill a second video.
        job = client.with_options(max_retries=0).post("/videos", body=body, cast_to=object)
        # The job is already paid for, so one failed request must not lose it.
        client = client.with_options(max_retries=4)
        path = f"/videos/{job['id']}"
        while (state := client.get(path, cast_to=object))["status"] in ("pending", "in_progress"):
            time.sleep(5)
        if state["status"] != "completed":
            raise ValueError(f"OpenRouter video {state['status']}: {state.get('error') or 'no reason given'}")
        video = client.get(f"{path}/content?index=0", cast_to=HttpxBinaryResponseContent)
        dest = self._output_dir / f"{self._now_string()}-{item.path.stem}-{idx}.mp4"
        dest.write_bytes(video.content)
        return dest

    def _now_string(self) -> str:
        return datetime.now().strftime("%y%m%d_%H%M%S")

    def _build_messages(
        self, prompt: str, item: InputFile, media_type: str
    ) -> list[dict]:
        system = self._profile.get("system_prompt", "")
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})

        if media_type == "vision" and item.reference_urls:
            content_blocks: list[dict] = [
                {"type": "text", "text": prompt}
            ]
            for url in item.reference_urls:
                content_blocks.append({
                    "type": "image_url",
                    "image_url": {"url": url},
                })
            messages.append({"role": "user", "content": content_blocks})
        else:
            messages.append({"role": "user", "content": prompt})

        return messages

    def _emit(self, message: str, level: str = "info"):
        if self._on_progress:
            self._on_progress(message)
