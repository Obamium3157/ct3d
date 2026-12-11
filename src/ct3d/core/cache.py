"""Content-based cache keys for case stages."""

import json
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from threading import Event

from pydantic import JsonValue

from .cancellation import check_cancelled
from .manifest import Stage


def hash_inputs(
    inputs: Mapping[str, Path], *, cancelled: Event | None = None
) -> dict[str, str]:
    """Hash inputs in bounded memory. Raises OSError or CancelledError."""
    hashes = {}
    for name, path in inputs.items():
        check_cancelled(cancelled)
        digest = sha256()
        try:
            if not path.is_file():
                raise OSError
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    check_cancelled(cancelled)
                    digest.update(block)
        except OSError:
            raise OSError("cannot read a stage input") from None
        hashes[name] = digest.hexdigest()
    return hashes


def stage_cache_key(
    stage: Stage,
    version: str,
    profile: str | None,
    parameters: dict[str, JsonValue],
    input_hashes: dict[str, str],
) -> str:
    """Return a SHA-256 key for a stage's provenance and finite JSON parameters."""
    payload = json.dumps(
        [stage, version, profile, parameters, input_hashes],
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(payload.encode("ascii")).hexdigest()
