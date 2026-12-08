"""MQ로 주고받는 채점 요청·결과 형식. 백엔드와 합의한 계약이다.

HTTP(/api/llm/evaluation)와 모양이 달라 따로 둔다.
요청은 HTTP 본문에 taskId가 붙은 것이고, 결과는 status로 성패를 알린다.
"""

from src.core.enums import EvaluationErrorCode, TaskStatus
from src.schema.base import CamelBaseModel
from src.schema.evaluation import EvaluationRequest, Keyword


class EvaluationTask(EvaluationRequest):
    """MQ 채점 요청. HTTP 요청에 taskId만 더한 것이다."""

    task_id: int


class EvaluationTaskResult(CamelBaseModel):
    """MQ 채점 결과. 성공과 실패가 같은 큐로 간다.

    쓰지 않는 자리는 빼고 보낸다(exclude_none). 그래야 계약서의 두 모양과 같다.
    """

    task_id: int
    status: TaskStatus
    # 성공일 때
    score: int | None = None
    llm_feedback: str | None = None
    keywords: list[Keyword] | None = None
    # 실패일 때
    error_code: EvaluationErrorCode | None = None
    message: str | None = None
