"""Overlapping character windows with recursive boundary selection."""
import re
from collections.abc import Iterator


def boundary(window: str, minimum: int, separators: tuple[str, ...]) -> int:
    """Prefer lines, then sentences, then words, finally a hard cut."""
    if not separators:
        return len(window)
    ends = [m.end() for m in re.finditer(separators[0], window) if m.end() >= minimum]
    return ends[-1] if ends else boundary(window, minimum, separators[1:])


def split(text: str, size: int = 800, overlap: int = 150) -> Iterator[str]:
    """Yield bounded passages without dropping non-whitespace characters."""
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    start = 0
    while start < len(text):
        window = text[start:start + size]
        end = len(window)
        if start + size < len(text):
            end = boundary(window, max(overlap + 1, size // 2),
                           (r"\n", r"(?<=[.!?])\s", r"\s"))
        if chunk := window[:end].strip():
            yield chunk
        if start + end == len(text):
            break
        start += end - overlap
