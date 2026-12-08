from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.api import request_log


@pytest.fixture(autouse=True)
def _isolate_request_log():
    """Prevent tests from writing to ./localforge.db unless they explicitly test DB logging."""
    with patch.object(request_log, "log_request", new_callable=AsyncMock):
        yield
