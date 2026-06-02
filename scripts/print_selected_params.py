"""Print the selected paper parameters for PowerShell experiment runners."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def _stringify(values):
    return {key: str(value) for key, value in values.items()}


payload = {
    "common": _stringify(config.SELECTED_ALNS_COMMON_CONFIG),
    "alns_ada": _stringify(config.SELECTED_ALNS_ADA_CONFIG),
    "alns_q": {
        **_stringify(config.SELECTED_ALNS_Q_CONFIG),
        "stagnation_bins": ",".join(map(str, config.SELECTED_ALNS_Q_CONFIG["stagnation_bins"])),
    },
}

print(json.dumps(payload))
