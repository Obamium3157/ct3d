"""Cooperative cancellation shared by background operations."""

from concurrent.futures import CancelledError
from threading import Event


def check_cancelled(cancelled: Event | None) -> None:
    """Raise CancelledError if cancellation has been requested."""
    if cancelled is not None and cancelled.is_set():
        raise CancelledError
