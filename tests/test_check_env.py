import subprocess
import sys
from pathlib import Path


def test_check_environment_help() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"
    result = subprocess.run([sys.executable, str(script), "--help"], check=True, capture_output=True, text=True)
    assert "--config" in result.stdout and "--limit" in result.stdout
