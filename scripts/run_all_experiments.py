from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CONFIGS = [
    "configs/mobilevit_xxs_baseline.yaml",
    "configs/mobilevit_xxs_strong_aug.yaml",
    "configs/mobilevit_xs_strong_aug.yaml",
    "configs/mobilevit_s_strong_aug.yaml",
]


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent

    for config_path in CONFIGS:
        full_config_path = project_root / config_path
        print(f"\n=== Running {full_config_path} ===")
        subprocess.run(
            [sys.executable, str(project_root / "src" / "train.py"), "--config", str(full_config_path)],
            check=True,
        )


if __name__ == "__main__":
    main()