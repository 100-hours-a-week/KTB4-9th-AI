import pytest

from src.core.config import get_settings
from src.evaluation_mq.consumer import start_consumer


@pytest.mark.asyncio
async def test_disabled_by_default_starts_nothing(monkeypatch) -> None:
    """스위치가 꺼져 있으면 큐에 붙지 않는다. 기본값이 꺼짐이다."""
    monkeypatch.setattr(get_settings(), "evaluation_mq_enabled", False)

    assert await start_consumer() is None
