"""Object-backed lazy package export resolver."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from types import ModuleType
from typing import Any


class LazyExports(ModuleType):
    """Module object that keeps public exports stable while loading them lazily."""

    @classmethod
    def install(cls, package_name: str, exports: Mapping[str, tuple[str, str | None]]) -> None:
        """Upgrade an existing package module and attach its lazy export map."""
        package = sys.modules[package_name]
        package.__class__ = cls
        package.__dict__["_lazy_exports"] = dict(exports)

    def __getattribute__(self, name: str) -> Any:
        """Resolve configured names before ordinary module attribute lookup."""
        namespace = ModuleType.__getattribute__(self, "__dict__")
        exports = namespace.get("_lazy_exports", {})
        if name in exports:
            current = namespace.get(name)
            module_name, attribute_name = exports[name]
            if attribute_name is None:
                if current is None:
                    current = importlib.import_module(module_name)
                    namespace[name] = current
                return current
            if current is None or isinstance(current, ModuleType):
                module = importlib.import_module(module_name)
                current = getattr(module, attribute_name)
                namespace[name] = current
            return current
        return ModuleType.__getattribute__(self, name)

    def __dir__(self) -> list[str]:
        """Keep lazy public exports discoverable without importing their implementations."""
        namespace = ModuleType.__getattribute__(self, "__dict__")
        return sorted(set(namespace) | set(namespace.get("_lazy_exports", {})))
