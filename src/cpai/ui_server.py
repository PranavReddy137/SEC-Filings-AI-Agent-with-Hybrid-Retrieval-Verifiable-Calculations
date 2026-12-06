"""Launch Streamlit with cpai's project configuration and no secrets file."""

import sys
from pathlib import Path

from streamlit import config
from streamlit.web import bootstrap


def project_config(file_name: str) -> list[str]:
    return [str(Path(".streamlit/config.toml").resolve())] if file_name == "config.toml" else []


def main() -> None:
    args = sys.argv[1:]
    if args not in ([], ["--container"]):
        raise SystemExit("Usage: python -m cpai.ui_server [--container]")
    config.get_config_files = project_config
    bootstrap.run(
        str(Path(__file__).with_name("ui.py")),
        False,
        [],
        {
            "server.address": "0.0.0.0" if args else "127.0.0.1",
            "server.port": 8501,
            "browser.serverAddress": "127.0.0.1",
            "browser.gatherUsageStats": False,
        },
    )


if __name__ == "__main__":
    main()
