"""Minimal ChatML formatting constants and helpers for FWEM inference and evaluation."""

SYSTEM = "You are a helpful assistant."
ENDS = ("<|im_end|>", "<|endoftext|>")


def turn(role: str, text: str) -> str:
    """Formats one ChatML turn."""
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def start() -> str:
    """Returns the system turn prefix."""
    return turn("system", SYSTEM)


def write_start() -> str:
    """Returns the prefix of a memory write chunk: system turn and open user turn."""
    return start() + "<|im_start|>user\n"
