import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.batch.launcher import stop_all
from src.batch.scheduler import start_scheduler
from src.core.exception_handler import register_exception_handlers
from src.core.logging import setup_logging
from src.core.telemetry import (
    init_telemetry,
    install_metrics_endpoint,
    shutdown_telemetry,
)
from src.db.session import close_engine, engine
from src.evaluation_mq.consumer import start_consumer
from src.router.admin import router as admin_router
from src.router.evaluation import router as evaluation_router
from src.router.health import router as health_router
from src.router.problem import router as problem_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    setup_logging()
    init_telemetry(app=app, engine=engine)
    logger.info("애플리케이션 시작")
    scheduler = start_scheduler()
    try:
        mq_connection = await start_consumer()
    except Exception:
        # 큐에 못 붙어도 HTTP 경로는 떠야 한다. 재시도는 2단계에서 다룬다
        logger.exception("채점 소비자를 시작하지 못했다")
        mq_connection = None
    try:
        yield
    finally:
        if mq_connection is not None:
            # 처리 중이던 메시지는 ACK 전이라 큐로 돌아간다
            await mq_connection.close()
        if scheduler is not None:
            scheduler.shutdown(wait=False)  # 실행 중인 배치는 취소된다
        await stop_all()
        await close_engine()  # 커넥션 풀 정리
        shutdown_telemetry(timeout_millis=5000)
        logger.info("애플리케이션 종료")


app = FastAPI(lifespan=lifespan)
install_metrics_endpoint(app)
init_telemetry(app=app, engine=engine)

register_exception_handlers(app)

app.include_router(health_router)
app.include_router(problem_router)
app.include_router(evaluation_router)
app.include_router(admin_router)
