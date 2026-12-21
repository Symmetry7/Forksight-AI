"""Small helpers shared by dataset and model experiment tooling."""

import hashlib
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Identify exact local artifact bytes with a streaming digest and bounded RAM."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
