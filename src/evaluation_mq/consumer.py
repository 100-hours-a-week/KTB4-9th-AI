"""자연어 풀이 채점 요청을 RabbitMQ에서 꺼내 채점하고 결과를 발행한다.

HTTP 경로(/api/llm/evaluation)와 같은 evaluate()를 쓴다. 입구만 다르다.
큐와 옵션(TTL, DLX)은 백엔드가 선언한다. 여기서는 구독만 한다.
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
from pydantic import ValidationError

from src.core.config import get_settings
from src.core.enums import EvaluationErrorCode, TaskStatus
from src.problem import evaluation as evaluation_service
from src.schema.evaluation_mq import EvaluationTask, EvaluationTaskResult

logger = logging.getLogger(__name__)


async def publish_result(
    channel: AbstractRobustChannel, result: EvaluationTaskResult
) -> None:
    """채점 결과를 결과 큐에 넣는다. 성공이든 실패든 같은 길로 보낸다.

    채널이 publisher_confirms로 열려 있어 이 await는 브로커 확인까지 기다린다.
    ACK는 이 함수가 끝난 뒤에 나가므로 계약의 발행 확인 → ACK 순서가 지켜진다.
    """
    await channel.default_exchange.publish(
        aio_pika.Message(
            body=result.model_dump_json(by_alias=True, exclude_none=True).encode(),
            content_type="application/json",
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
        ),
        routing_key=get_settings().evaluation_mq_result_queue,
    )


async def handle_message(
    channel: AbstractRobustChannel, message: AbstractIncomingMessage
) -> None:
    """요청 하나를 채점하고 결과를 결과 큐에 넣는다.

    본문에는 유저가 쓴 풀이가 들어 있어 로그로 남기지 않는다.
    """
    try:
        task = EvaluationTask.model_validate_json(message.body)
    except ValidationError:
        # taskId를 읽지 못하면 결과를 어느 작업의 것이라고 보낼 수가 없다.
        # 결과를 발행하지 않고 DLQ로 보낸다. 백엔드가 DLQ를 보고 실패 처리한다
        logger.warning("읽을 수 없는 채점 요청 (%d바이트)", len(message.body))
        await message.reject(requeue=False)
        return

    async with message.process():
        started = time.perf_counter()

        try:
            evaluation = await evaluation_service.evaluate(task)
        except Exception:
            # 일시 오류를 가려내 재시도하는 것은 2단계에서 한다
            logger.exception("채점 실패 (taskId=%d)", task.task_id)
            await publish_result(
                channel,
                EvaluationTaskResult(
                    task_id=task.task_id,
                    status=TaskStatus.FAILURE,
                    error_code=EvaluationErrorCode.AI_SERVER_UNAVAILABLE,
                    message="채점에 실패했습니다",
                ),
            )
            return

        await publish_result(
            channel,
            EvaluationTaskResult(
                task_id=task.task_id,
                status=TaskStatus.SUCCESS,
                score=evaluation.score,
                llm_feedback=evaluation.feedback,
                keywords=evaluation.keywords,
            ),
        )
        logger.info(
            "채점 완료 (%.2f초, score=%d, taskId=%d)",
            time.perf_counter() - started,
            evaluation.score,
            task.task_id,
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

    # 큐는 백엔드가 TTL·DLX와 함께 선언한다. 여기서 선언하면 옵션이 달라
    # PRECONDITION_FAILED가 나므로 찾기만 한다. 없으면 여기서 에러가 난다
    queue = await channel.get_queue(settings.evaluation_mq_request_queue)
    await queue.consume(partial(handle_message, channel))

    logger.info(
        "채점 소비자 시작 (request=%s, result=%s, prefetch=%d)",
        settings.evaluation_mq_request_queue,
        settings.evaluation_mq_result_queue,
        settings.evaluation_mq_prefetch,
    )
    return connection
