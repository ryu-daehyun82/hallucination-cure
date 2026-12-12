"""Named factories and optional entry points. No entry points run on import."""
from importlib import metadata

_registries = {kind: {} for kind in ("source", "verifier", "language", "llm")}
_loaded = False


def _register(kind, name, value=None):
    def install(factory):
        _registries[kind][name] = factory
        return factory
    return install(value) if value is not None else install


def register_source(name, factory=None):
    return _register("source", name, factory)


def register_verifier(name, factory=None):
    return _register("verifier", name, factory)


def register_language(name, factory=None):
    return _register("language", name, factory)


def register_llm(name, factory=None):
    return _register("llm", name, factory)


def get_plugin(kind, name):
    try:
        return _registries[kind][name]
    except KeyError as exc:
        raise KeyError("Unknown plugin: %s/%s" % (kind, name)) from exc


def get_source(name):
    return get_plugin("source", name)


def get_verifier(name):
    return get_plugin("verifier", name)


def get_language(name):
    return get_plugin("language", name)


def get_llm(name):
    return get_plugin("llm", name)


def plugin_names(kind):
    return tuple(_registries[kind])


def load_plugins():
    """Entry point values are zero-argument registration functions."""
    global _loaded
    if _loaded:
        return
    entries = metadata.entry_points()
    if hasattr(entries, "select"):
        selected = entries.select(group="hallucination_cure.plugins")
    else:  # Python 3.9's mapping interface
        selected = entries.get("hallucination_cure.plugins", ())
    for entry in selected:
        entry.load()()
    _loaded = True
