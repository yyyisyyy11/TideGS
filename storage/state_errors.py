"""Shared lightweight exception types for optimizer state migration."""


class DecoderBusy(RuntimeError):
    """Raised when bounded GPU decode/stage workspaces are temporarily exhausted."""
