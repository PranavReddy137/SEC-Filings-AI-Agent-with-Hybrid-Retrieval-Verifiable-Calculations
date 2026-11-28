from collections.abc import Iterator

import pytest
from offline_guard import blocked, install

install()


@pytest.fixture(autouse=True)
def no_network_attempts() -> Iterator[None]:
    assert not blocked, f"Unexpected blocked network activity before test: {blocked}"
    yield
    assert not blocked, f"Unexpected blocked network activity: {blocked}"
