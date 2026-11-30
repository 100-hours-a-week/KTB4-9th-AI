"""자연어 풀이 채점 요청을 RabbitMQ에서 꺼내 채점하고 결과를 발행한다.

HTTP 경로(/api/llm/evaluation)와 같은 evaluate()를 쓴다. 입구만 다르다.
"""

import logging
import time
from functools import partial

import aio_pika
from aio_pika.abc import (
    AbstractIncomingMessage,
    AbstractRobustChannel,
    AbstractRobustConnection,
)

from src.core.config import get_settings
from src.problem import evaluation as evaluation_service
from src.schema.evaluation import EvaluationRequest, EvaluationResponse

logger = logging.getLogger(__name__)


async def handle_message(
    channel: AbstractRobustChannel, message: AbstractIncomingMessage
) -> None:
    """요청 하나를 채점하고 결과를 결과 큐에 넣는다.

    본문에는 유저가 쓴 풀이가 들어 있어 로그로 남기지 않는다.
    message.process()가 정상 종료 시 ACK를, 예외 시 거절을 보낸다.
    """
    settings = get_settings()

    async with message.process():
        started = time.perf_counter()
        request = EvaluationRequest.model_validate_json(message.body)
        evaluation = await evaluation_service.evaluate(request)

        response = EvaluationResponse(
            score=evaluation.score,
            llm_feedback=evaluation.feedback,
            keywords=evaluation.keywords,
        )
        await channel.default_exchange.publish(
            aio_pika.Message(
                body=response.model_dump_json(by_alias=True).encode(),
                content_type="application/json",
                # 요청과 결과를 잇는 유일한 끈이다. 그대로 돌려준다
                correlation_id=message.correlation_id,
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            ),
            routing_key=settings.evaluation_mq_result_queue,
        )

        logger.info(
            "채점 완료 (%.2f초, score=%d, correlation_id=%s)",
            time.perf_counter() - started,
            evaluation.score,
            message.correlation_id,
        )


async def start_consumer() -> AbstractRobustConnection | None:
    """큐 소비를 시작하고 연결을 돌려준다. 닫는 것은 부른 쪽의 몫이다.

    Returns:
        AbstractRobustConnection | None: 시작한 연결. 꺼져 있으면 None
    """
    settings = get_settings()
    if not settings.evaluation_mq_enabled:
        logger.info("EVALUATION_MQ_ENABLED가 꺼져 있어 채점 소비자를 띄우지 않음")
        return None

    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    channel = await connection.channel()

    # 한 번에 쥐는 메시지 수. 이것이 곧 동시 처리 수가 된다
    await channel.set_qos(prefetch_count=settings.evaluation_mq_prefetch)

    # durable=True면 브로커가 재시작해도 큐가 남는다.
    # 백엔드가 다른 옵션으로 이미 선언했다면 여기서 PRECONDITION_FAILED가 난다
    await channel.declare_queue(settings.evaluation_mq_result_queue, durable=True)
    queue = await channel.declare_queue(
        settings.evaluation_mq_request_queue, durable=True
    )
    await queue.consume(partial(handle_message, channel))

    logger.info(
        "채점 소비자 시작 (request=%s, result=%s, prefetch=%d)",
        settings.evaluation_mq_request_queue,
        settings.evaluation_mq_result_queue,
        settings.evaluation_mq_prefetch,
    )
    return connection
