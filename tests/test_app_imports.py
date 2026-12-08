"""Catch the 8 December 2026 crash: app.py stopped with an ImportError on line 9.

Every name that app.py (or one of our own files) imports from another of our
own files must exist, and the app must recover if the server kept an older
copy of weekly.py in memory after an update.
"""
import ast
import importlib
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
LOCAL = {path.stem for path in ROOT.glob("*.py")}


def local_imports(path):
    """Yield (module, name) for each `from <our file> import name` in a file."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module in LOCAL:
            for alias in node.names:
                yield node.module, alias.name


def app_dependencies():
    """Our own files that app.py loads, directly or through other files."""
    found, todo = set(), ["app"]
    while todo:
        for module, _ in local_imports(ROOT / f"{todo.pop()}.py"):
            if module not in found:
                found.add(module)
                todo.append(module)
    return found


class AppImportTests(unittest.TestCase):
    def test_every_imported_name_exists(self):
        sys.path.insert(0, str(ROOT))
        missing = []
        for path in sorted(ROOT.glob("*.py")):
            for module, name in local_imports(path):
                if not hasattr(importlib.import_module(module), name):
                    missing.append(f"{path.name}: {name} is not in {module}.py")
        self.assertEqual(missing, [])

    def test_refresh_list_covers_every_file_the_app_loads(self):
        tree = ast.parse(APP.read_text(encoding="utf-8"))
        listed = next(
            ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "LOCAL_MODULES"
        )
        self.assertEqual(set(listed), app_dependencies())
        # Each file comes after the files it imports, so a reload picks up fresh code.
        for position, module in enumerate(listed):
            for dependency, _ in local_imports(ROOT / f"{module}.py"):
                self.assertLess(listed.index(dependency), position, f"{dependency} must come before {module}")

    def test_app_recovers_from_an_old_weekly_in_memory(self):
        sys.path.insert(0, str(ROOT))
        weekly = importlib.import_module("weekly")
        stale = types.ModuleType("weekly")
        stale.__file__ = weekly.__file__
        stale.__spec__ = weekly.__spec__
        stale.__loader__ = weekly.__loader__
        for name in ("render_model_research", "render_weekly", "validated_predictions"):
            setattr(stale, name, getattr(weekly, name))  # uk_kickoffs is missing, as on the live server
        try:
            with patch.dict(sys.modules, {"weekly": stale}), patch(
                "pandas.read_parquet", side_effect=OSError("offline"),
            ), patch("pandas.read_csv", return_value=pd.DataFrame()):
                app = AppTest.from_file(APP, default_timeout=60).run()
                self.assertFalse(list(app.exception), str(list(app.exception)))
                self.assertTrue(hasattr(sys.modules["weekly"], "uk_kickoffs"))
        finally:
            sys.modules["weekly"] = weekly


if __name__ == "__main__":
    unittest.main()
