"""Offline explorer uses exact manifest text, never re-renders templates in JS."""
import json
from pathlib import Path


def render(rows, manifest_hash):
    data = json.dumps(dict(rows=rows, manifest_sha256=manifest_hash), ensure_ascii=False).replace('<', '\\u003c')
    return Path(__file__).with_name('review_template.html').read_text().replace('MANIFEST_DATA', data)
