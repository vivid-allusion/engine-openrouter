from pathlib import Path

from .engine import Engine
from .datatypes import InputFile, OutputFile, ProgressEvent, EngineError

_STANDBY_DIR = Path(__file__).parent / "profiles" / "standby"


def list_standby_profiles(media_type: str) -> list[Path]:
    """Sorted standby YAML paths of one shelf ('IMG', 'VID'); empty if there is none."""
    return sorted((_STANDBY_DIR / media_type.upper()).glob("*.yaml"))


__all__ = ["Engine", "InputFile", "OutputFile", "ProgressEvent", "EngineError", "list_standby_profiles"]
