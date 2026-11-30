import json
from contextlib import nullcontext

import pytest

from src.core.config import get_settings
from src.evaluation_mq.consumer import handle_message, start_consumer
from src.problem import evaluation as evaluation_service
from src.problem.evaluation import ScoredEvaluation


class FakeExchange:
    def __init__(self) -> None:
        self.published: list[tuple[object, str]] = []

    async def publish(self, message: object, routing_key: str) -> None:
        self.published.append((message, routing_key))


class FakeChannel:
    def __init__(self) -> None:
        self.default_exchange = FakeExchange()


class FakeMessage:
    """aio_pika 메시지 중 소비자가 쓰는 부분만 흉내낸다."""

    def __init__(self, body: bytes, correlation_id: str = "req-1") -> None:
        self.body = body
        self.correlation_id = correlation_id

    def process(self):
        return nullcontext()


def published_body(channel: FakeChannel) -> dict:
    [(message, _)] = channel.default_exchange.published
    return json.loads(message.body)


@pytest.mark.asyncio
async def test_disabled_by_default_starts_nothing(monkeypatch) -> None:
    """스위치가 꺼져 있으면 큐에 붙지 않는다. 기본값이 꺼짐이다."""
    monkeypatch.setattr(get_settings(), "evaluation_mq_enabled", False)

    assert await start_consumer() is None


@pytest.mark.asyncio
async def test_unreadable_message_still_gets_a_result() -> None:
    """읽을 수 없는 요청에도 결과를 돌려준다. 안 그러면 백엔드가 계속 기다린다."""
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(b"not json at all"))

    body = published_body(channel)
    assert body["success"] is False
    assert body["errorCode"] == "EVALUATION_FAILED"
    assert body["score"] is None


@pytest.mark.asyncio
async def test_failed_evaluation_still_gets_a_result(monkeypatch) -> None:
    """채점이 터져도 결과를 돌려준다."""

    async def boom(_request):
        raise RuntimeError("LLM 장애")

    monkeypatch.setattr(evaluation_service, "evaluate", boom)
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(b"{}"))

    body = published_body(channel)
    assert body["success"] is False
    assert body["errorCode"] == "EVALUATION_FAILED"


@pytest.mark.asyncio
async def test_result_carries_the_correlation_id(monkeypatch) -> None:
    """결과에 요청의 식별자를 그대로 붙인다. 큐에서는 이것만이 둘을 잇는다."""

    async def scored(_request):
        return ScoredEvaluation(
            score=95,
            approach_score=40,
            category_score=20,
            keyword_score=25,
            order_score=10,
            feedback="좋습니다",
            keywords=[],
        )

    monkeypatch.setattr(evaluation_service, "evaluate", scored)
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(b"{}", correlation_id="req-42"))

    [(message, routing_key)] = channel.default_exchange.published
    assert message.correlation_id == "req-42"
    assert routing_key == get_settings().evaluation_mq_result_queue
