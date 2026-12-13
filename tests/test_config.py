from pathlib import Path

import pytest

from factcheck.config import load_config


def test_yaml_and_cli_overrides() -> None:
    config = load_config(Path("configs/dev.yaml"), ["eval_size=20", "numeric=true"])
    assert (config.device, config.eval_size, config.numeric) == ("cpu", 20, True)


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="threshold"):
        load_config("configs/dev.yaml", ["threshold=1.5"])
