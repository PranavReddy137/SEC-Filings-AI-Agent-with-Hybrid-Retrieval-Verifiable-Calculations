import sys

blocked: list[str] = []


def _audit(event: str, args: tuple[object, ...]) -> None:
    if event.startswith("socket.") or event in {"http.client.connect", "urllib.Request"}:
        # Count only event names. Never retain endpoints or HTTP arguments.
        blocked.append(event)
        raise PermissionError("cpai fixture tests deny network access")


def install() -> None:
    sys.addaudithook(_audit)
