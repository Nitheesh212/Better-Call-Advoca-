"""Backwards-compatible entry point pointing to the root `app.py`."""

import runpy
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Reload `src.*` automatically if any source file changed on disk since last run
# (prevents stale cached submodules on Streamlit Community Cloud hot-reloads)
src_dir = ROOT_DIR / "src"
latest_mtime = max((p.stat().st_mtime for p in src_dir.glob("*.py")), default=0.0)
if getattr(sys, "_advoca_src_mtime", None) != latest_mtime:
    for mod_name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[mod_name]
    sys._advoca_src_mtime = latest_mtime

runpy.run_path(str(ROOT_DIR / "app.py"), run_name="__main__")
