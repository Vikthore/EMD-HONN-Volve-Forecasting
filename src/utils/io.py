# src/utils/io.py
import os
import yaml
from pathlib import Path

def ensure_parent(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def load_yaml(path: str):
    """Robust YAML loader: tolerate utf-8/utf-8-sig/cp1252 and smart quotes."""
    with open(path, "rb") as f:
        raw = f.read()
    text = None
    for enc in ("utf-8", "utf-8-sig", "cp1252"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        # last resort: replace undecodable bytes
        text = raw.decode("utf-8", errors="replace")

    # normalize “smart quotes” to plain ASCII
    text = (text
            .replace("\u2018", "'").replace("\u2019", "'")
            .replace("\u201c", '"').replace("\u201d", '"')
            .replace("\u00a0", " "))  # non-breaking space → space

    return yaml.safe_load(text)
