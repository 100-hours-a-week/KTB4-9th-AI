import uuid
from typing import Annotated

from pydantic import BaseModel, Field, field_validator

from src.client.llm import LLMConfig
from src.core.enums import (
    ConstraintDataType,
    ConstraintScope,
    Difficulty,
    DiscardReason,
    ExecutionStatus,
    Language,
    ProblemPurpose,
    Trigger,
)

HIDDEN_TEST_CASE_COUNT = 7  # 문제당 보관할 비공개 테스트 케이스 수

# Spring problems 테이블의 컬럼 길이. 넘으면 Spring이 저장하지 못한다.
MAX_TITLE_LENGTH = 30
MAX_CONTENT_LENGTH = 2048
MAX_CATEGORY_REASON_LENGTH = 100


def normalize_io_text(text: str) -> str:
    """
    LLM이 이스케이프해 넣은 줄바꿈을 실제 줄바꿈으로 되돌린다.
    실제 줄바꿈이 하나도 없을 때만 바꾼다.
    입력에 백슬래시가 원래 들어가는 문자열 문제를 깨뜨리지 않기 위해서다.

    Parameters:
        text (str): 예시 입출력 또는 테스트 케이스 입력

    Returns:
        str: 줄바꿈을 되돌린 문자열
    """
    text = text.replace("\r\n", "\n")
    if "\n" not in text and "\\n" in text:
        text = text.replace("\\r\\n", "\n").replace("\\n", "\n")

    return text


class ProblemExample(BaseModel):
    """problem_examples. 문제당 최대 3개 (display_order 1~3)"""

    input: str
    description: str = Field(
        description=(
            "input을 지문의 규칙대로 한 단계씩 계산하는 과정. output보다 먼저 쓴다."
        )
    )
    output: str = Field(description="description의 계산 결과와 일치해야 한다.")

    @field_validator("input", "output")
    @classmethod
    def unescape_newlines(cls, value: str) -> str:
        return normalize_io_text(value)


class InputConstraint(BaseModel):
    """problems.constraints (JSON, 화면 표시용)"""

    target: str
    scope: ConstraintScope
    data_type: ConstraintDataType
    # data_type이 숫자형일 때만 값이 있다. 문자열·문자·불이면 비워 둔다.
    min_value: float | None = None
    max_value: float | None = None
    data_count: int | None = None
    special_conditions: list[str] = Field(default_factory=list)


class ExecutionLimit(BaseModel):
    """running_limits. 문제·언어별 한 행"""

    language: Language
    time_limit_ms: int
    memory_limit_kb: int


class HiddenTestCase(BaseModel):
    """test_cases. 문제당 HIDDEN_TEST_CASE_COUNT개 (display_order 1부터)"""

    input: str
    output: str


class HintComment(BaseModel):
    language: Language
    content: str | None = None


class SolutionCode(BaseModel):
    language: Language
    content: str | None = None


class RejectedApproach(BaseModel):
    """이 문제에서 통과하면 안 되는 풀이와, 막은 방법.

    출제 의도를 가진 카테고리에서만 생성한다. check_intent가 이 목록을
    실제 코드로 옮겨 돌려 보고, 통과해 버리면 의도를 잃은 문제로 폐기한다.
    """

    approach: str  # 통과하면 안 되는 풀이
    blocked_by: str  # 어떤 제약으로 막았는지


class IntentProbe(BaseModel):
    """의도 검증에 쓸 코드 묶음. generate_counterexample이 한 번에 받는다.

    반례 풀이를 돌리려면 제약 최대 크기의 입력이 필요한데, LLM은 숫자
    10만 개를 글자로 쓸 수 없다. 그래서 입력 자체가 아니라 입력을 찍어내는
    스크립트를 받는다. judge0 안에서 돌려 큰 입력을 얻는다.
    """

    input_generator: str  # 제약 최대 크기 입력을 표준 출력으로 찍는 파이썬 코드
    counterexample_codes: list[str]  # rejected_approaches와 같은 순서, 같은 개수


class IntentCheck(BaseModel):
    """반례 풀이 하나를 돌려 본 결과."""

    approach: str  # 어떤 풀이였는지. rejected_approaches에서 그대로 가져온다
    status: ExecutionStatus
    blocked: bool  # 정답을 못 냈으면 True. 오답도 시간 초과도 막힌 것이다


def find_limit(
    limits: list[ExecutionLimit], language: Language
) -> ExecutionLimit | None:
    """언어에 해당하는 실행 제한을 찾는다. 없으면 None."""
    return next((limit for limit in limits if limit.language is language), None)


def keep_discard_flag(left: bool, right: bool) -> bool:
    """리듀서가 없으면 병렬 노드 둘이 동시에 폐기할 때 그래프가 죽는다.

    폐기는 되돌리지 않으므로 한 번 True가 되면 그대로 둔다.
    """
    return left or right


def keep_first_discard[T](left: T | None, right: T | None) -> T | None:
    """먼저 기록된 폐기 정보를 남긴다.

    reason과 detail에 같은 규칙을 써야 둘이 짝을 유지한다.
    같은 단계에서 다른 노드도 실패했다면 그 사유는 버려진다.
    """
    return left if left is not None else right


def merge_node_models(
    left: dict[str, LLMConfig],
    right: dict[str, LLMConfig],
) -> dict[str, LLMConfig]:
    """리듀서가 없으면 병렬 노드가 node_models를 동시에 덮어써 충돌한다."""
    return {**left, **right}


def discard(reason: DiscardReason, detail: str) -> dict:
    """폐기 처리 공통 반환값."""
    return {
        "is_discarded": True,
        "discard_reason": reason,
        "discard_detail": detail,
    }


class GraphState(BaseModel):
    # ---- input
    requested_difficulty: Difficulty
    requested_category: str
    # 노드는 읽지 않는다. finalize가 저장할 때 전송 대상을 가르는 데만 쓴다.
    trigger: Trigger = Trigger.ON_DEMAND
    purpose: ProblemPurpose = ProblemPurpose.NORMAL

    # ---- problem
    difficulty: Difficulty | None = None
    category: str | None = None
    category_select_reason: str | None = None
    problem_title: str | None = None
    problem_content: str | None = None
    input_format: str | None = None
    output_format: str | None = None
    problem_examples: list[ProblemExample] = Field(default_factory=list)
    input_constraints: list[InputConstraint] = Field(default_factory=list)
    execution_limits: list[ExecutionLimit] = Field(default_factory=list)

    # ---- 출제 의도 (check_intent가 읽는다)
    rejected_approaches: list[RejectedApproach] = Field(default_factory=list)
    input_generator: str | None = None
    counterexample_codes: list[str] = Field(default_factory=list)
    intent_checks: list[IntentCheck] = Field(default_factory=list)
    # True면 반례가 전부 막혔다. None이면 판정하지 못했다
    # (레퍼런스가 최대 입력에서 못 끝냈거나 채점 서버 장애)
    intent_enforced: bool | None = None

    # ---- testcase
    hidden_test_cases: list[HiddenTestCase] = Field(default_factory=list)

    # ---- 정답 코드와 힌트 (generate_solution_code가 함께 채운다)
    solution_codes: list[SolutionCode] = Field(default_factory=list)
    hint_comments: list[HintComment] = Field(default_factory=list)

    # ---- nl keywords
    solution_keywords: list[str] = Field(default_factory=list)

    # ---- 정적 검증
    is_statically_validated: bool = False

    # ---- 중복 검사
    algorithm_core: str | None = None
    # check_duplicate가 만들어 finalize가 색인에 다시 쓴다. 두 번 부르지 않는다.
    algorithm_core_embedding: list[float] | None = None

    # ---- 검증용 예시 코드
    reference_code: str | None = None
    reference_language: Language | None = None

    # ---- 의미 검증
    is_semantically_valid: bool = False
    semantic_validation_attempt: int = 0
    semantic_validation_max_attempt: int = 3
    # 직전 시도의 실패 지점(예시 번호 + 실행 결과 또는 실행 상태).
    # 같은 실패가 반복되면 재시도해도 소용없다고 보고 바로 폐기한다.
    last_semantic_failure: str | None = None

    # ---- 폐기 이유 (병렬 노드가 동시에 써도 되도록 리듀서를 둔다)
    is_discarded: Annotated[bool, keep_discard_flag] = False
    discard_reason: Annotated[DiscardReason | None, keep_first_discard] = None
    discard_detail: Annotated[str | None, keep_first_discard] = None
    # 어느 노드에서 걸렸는지. build_graph가 노드마다 자동으로 채운다.
    discard_stage: Annotated[str | None, keep_first_discard] = None

    # ---- 저장 결과
    problem_id: uuid.UUID | None = None  # finalize가 채운다

    # ---- 분석용
    node_models: Annotated[dict[str, LLMConfig], merge_node_models] = Field(
        default_factory=dict
    )
