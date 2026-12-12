"""Languages generated tasks can come from besides Python (see ``base.Adapter``)."""

from __future__ import annotations

from opentrain.data.lang.base import Adapter, Function, Outcome

ADAPTERS: dict[str, Adapter] = {}
_loaded = False


def register(adapter: Adapter) -> Adapter:
    ADAPTERS[adapter.name] = adapter
    return adapter


def _load() -> None:
    """Every adapter, once (one imported directly registers itself, the rest must still load)."""
    global _loaded
    import importlib

    _loaded = True

    for mod in ("js", "go", "rust", "java"):
        try:
            importlib.import_module(f"opentrain.data.lang.{mod}")
        except ModuleNotFoundError as e:  # an adapter not written yet, or tree-sitter not installed
            if e.name not in (f"opentrain.data.lang.{mod}", "tree_sitter", "tree_sitter_language_pack"):
                raise


def for_file(path: str) -> Adapter | None:
    if not _loaded:
        _load()
    return next((a for a in ADAPTERS.values() if path.endswith(a.extensions)), None)


__all__ = ["ADAPTERS", "Adapter", "Function", "Outcome", "for_file", "register"]
