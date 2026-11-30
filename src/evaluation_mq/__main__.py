"""채점 소비자를 손으로 띄운다. 서버와 따로 큐 동작을 볼 때 쓴다.

    EVALUATION_MQ_ENABLED=true uv run python -m src.evaluation_mq

Ctrl+C로 멈춘다.
"""

import asyncio
import logging

from src.core.logging import setup_logging
from src.evaluation_mq.consumer import start_consumer

logger = logging.getLogger(__name__)


async def main() -> None:
    connection = await start_consumer()
    if connection is None:
        logger.warning("EVALUATION_MQ_ENABLED=true로 켜야 소비자가 돈다")
        return
    try:
        await asyncio.Future()  # Ctrl+C까지 기다린다
    finally:
        await connection.close()


if __name__ == "__main__":
    setup_logging()
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("채점 소비자 종료")
