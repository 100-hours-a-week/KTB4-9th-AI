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

    def __init__(self, body: bytes) -> None:
        self.body = body
        self.rejected_without_requeue = False

    def process(self):
        return nullcontext()

    async def reject(self, requeue: bool = True) -> None:
        self.rejected_without_requeue = not requeue


def task_body(task_id: int = 123) -> bytes:
    return json.dumps(
        {"taskId": task_id, "naturalSolution": "해시맵에 넣는다"}
    ).encode()


def published_body(channel: FakeChannel) -> dict:
    [(message, _)] = channel.default_exchange.published
    return json.loads(message.body)


async def scored(_request) -> ScoredEvaluation:
    return ScoredEvaluation(
        score=95,
        approach_score=40,
        category_score=20,
        keyword_score=25,
        order_score=10,
        feedback="좋습니다",
        keywords=[],
    )


@pytest.mark.asyncio
async def test_disabled_by_default_starts_nothing(monkeypatch) -> None:
    """스위치가 꺼져 있으면 큐에 붙지 않는다. 기본값이 꺼짐이다."""
    monkeypatch.setattr(get_settings(), "evaluation_mq_enabled", False)

    assert await start_consumer() is None


@pytest.mark.asyncio
async def test_unreadable_message_goes_to_dlq() -> None:
    """taskId를 읽을 수 없으면 결과를 짝지을 수 없다. 발행하지 않고 DLQ로 보낸다."""
    channel = FakeChannel()
    message = FakeMessage(b"not json at all")

    await handle_message(channel, message)

    assert message.rejected_without_requeue is True
    assert channel.default_exchange.published == []


@pytest.mark.asyncio
async def test_missing_task_id_goes_to_dlq() -> None:
    """JSON이 읽혀도 taskId가 없으면 결과를 보낼 곳이 없다."""
    channel = FakeChannel()
    message = FakeMessage(b'{"naturalSolution": "hash map"}')

    await handle_message(channel, message)

    assert message.rejected_without_requeue is True
    assert channel.default_exchange.published == []


@pytest.mark.asyncio
async def test_successful_result_shape(monkeypatch) -> None:
    """성공 결과는 taskId와 status를 싣고, 실패용 자리는 빠진다."""
    monkeypatch.setattr(evaluation_service, "evaluate", scored)
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(task_body(123)))

    assert published_body(channel) == {
        "taskId": 123,
        "status": "SUCCESS",
        "score": 95,
        "llmFeedback": "좋습니다",
        "keywords": [],
    }


@pytest.mark.asyncio
async def test_failed_evaluation_reports_failure(monkeypatch) -> None:
    """채점이 터져도 taskId를 실은 실패 결과를 돌려준다."""

    async def boom(_request):
        raise RuntimeError("LLM 장애")

    monkeypatch.setattr(evaluation_service, "evaluate", boom)
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(task_body(456)))

    body = published_body(channel)
    assert body["taskId"] == 456
    assert body["status"] == "FAILURE"
    assert body["errorCode"] == "AI_SERVER_UNAVAILABLE"
    assert "score" not in body


@pytest.mark.asyncio
async def test_result_goes_to_the_result_queue(monkeypatch) -> None:
    """결과는 결과 큐로 간다. 요청 큐로 되돌아가면 자기가 다시 꺼내게 된다."""
    monkeypatch.setattr(evaluation_service, "evaluate", scored)
    channel = FakeChannel()

    await handle_message(channel, FakeMessage(task_body()))

    [(_, routing_key)] = channel.default_exchange.published
    assert routing_key == get_settings().evaluation_mq_result_queue
