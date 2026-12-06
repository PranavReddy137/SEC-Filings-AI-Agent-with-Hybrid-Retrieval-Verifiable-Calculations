import socket
import sys

blocked: list[str] = []


def _audit(event: str, args: tuple[object, ...]) -> None:
    if event.startswith("socket.") or event in {"http.client.connect", "urllib.Request"}:
        # urllib3 probes kernel IPv6 support on import. Deny the socket before its
        # loopback bind, without classifying this capability probe as outbound I/O.
        if event == "socket.__new__":
            caller = sys._getframe(2)
            # asyncio uses an unnamed AF_UNIX socket pair for its wakeup pipe.
            # Connecting to any named socket, TCP endpoint or DNS stays blocked.
            if caller.f_code is socket.socketpair.__code__ and args[1] == socket.AF_UNIX:
                return
            if (
                caller.f_globals.get("__name__") == "urllib3.util.connection"
                and caller.f_code.co_name == "_has_ipv6"
            ):
                raise PermissionError("cpai fixture tests deny the IPv6 capability probe")
        # Count only event names. Never retain endpoints or HTTP arguments.
        blocked.append(event)
        raise PermissionError("cpai fixture tests deny network access")


def install() -> None:
    sys.addaudithook(_audit)
