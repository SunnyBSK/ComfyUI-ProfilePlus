import logging
from pathlib import Path

from .config import load_config
from .integration.bootstrap import safe_install
from .integration.progress_adapter import ProgressAdapter
from .storage.sqlite_store import SQLiteStore
from .ui.terminal import render


PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG = load_config(PACKAGE_DIR)

if CONFIG.mode != "off":
    try:
        STORE = SQLiteStore(CONFIG.database)
        HANDLER = ProgressAdapter(CONFIG, STORE, render)
        safe_install(HANDLER)
    except (OSError, RuntimeError) as error:
        logging.getLogger("ProfilePlus").warning("ProfilePlus disabled: %s", error)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
