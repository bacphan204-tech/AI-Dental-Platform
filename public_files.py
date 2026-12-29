"""Shared static allowlist for FastAPI and the stdlib fallback server."""
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
ROOT_FILES = frozenset({
    'index.html', 'real-cbct.html', 'app.js', 'scene.js', 'lesion-models.js',
    'region-drag.js', 'real-cbct.js', 'style.css', 'real-cbct.css',
})
ASSET_SUFFIXES = frozenset({'.js', '.css', '.json', '.glb', '.gltf', '.bin', '.gz',
                            '.png', '.jpg', '.jpeg', '.webp', '.svg', '.ico',
                            '.woff', '.woff2', '.ttf', '.md'})


def public_path(path: str, root: Path = ROOT) -> Path | None:
    """Resolve files only, rejecting traversal, hidden components and escaping symlinks."""
    path = unquote(urlsplit(path).path).replace('\\', '/')
    parts = path.lstrip('/').split('/') if path.strip('/') else ['index.html']
    if any(p in ('', '.', '..') or p.startswith('.') or ':' in p for p in parts):
        return None
    root = root.resolve()
    target = root.joinpath(*parts).resolve()
    if len(parts) == 1:
        allowed = parts[0] in ROOT_FILES and target.parent == root
    else:
        base = root / parts[0]
        allowed = (parts[0] in ('assets', 'vendor') and not base.is_symlink()
                   and target.is_relative_to(base) and target.suffix.lower() in ASSET_SUFFIXES)
    return target if allowed and target.is_file() else None
