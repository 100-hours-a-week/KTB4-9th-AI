import logging
import random

from pydantic import BaseModel, Field

from src.client.llm import (
    LLMConfig,
    batch_local_model,
    call_llm_with_fallback,
)
from src.core.config import get_settings
from src.core.enums import Category, Difficulty, Language, Trigger
from src.db.repository import FewshotSeedRepository
from src.db.session import session_scope
from src.problem.intents import render_intent
from src.problem.state import (
    MAX_CATEGORY_REASON_LENGTH,
    MAX_CONTENT_LENGTH,
    MAX_TITLE_LENGTH,
    ExecutionLimit,
    GraphState,
    InputConstraint,
    ProblemExample,
    RejectedApproach,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "generate_problem/v13"

GENERATE_PROBLEM_PROMPT = """당신은 코딩 테스트 문제 출제자다.

[요청]
난이도: {difficulty}
카테고리: {category} (category에 그대로 적는다)
{category_intent}
[참고 문제] (형식과 난이도 감각만 참고하고 내용을 복제하지 않는다)
{few_shot}

[규칙]
- 요청 난이도와 카테고리에 맞는 새로운 문제를 한국어로 만든다.
- problem_title은 {max_title}자 이하, problem_content는 {max_content}자 이하로 쓴다.
- problem_content는 상황 설명, 요구할 것, 추가 조건을 각각 빈 줄로 나눠 쓴다.
  한 덩어리로 이어 쓰지 않는다. 사용자가 모바일 화면에서 읽는다.
- difficulty에는 요청 난이도 {difficulty}를 그대로 적는다.
- input_format과 output_format은 표준 입력·출력 형식으로 적는다.
  프로그램이 읽을 값을 줄 단위로 설명한다.
  변수명 대입(N=3), 대괄호 목록([1, 2, 3]),
  타입 표기(List[INT])를 쓰지 않는다.
  나쁜 예: "budget (INT), prices (LIST[INT])"
  좋은 예: "첫째 줄에 예산 B와 물건 개수 N이 공백으로 구분되어
  주어진다. 둘째 줄에 N개의 가격이 공백으로 구분되어 주어진다."
- 예시 input은 그 형식대로 실제 입력될 내용만 적는다.
  등호나 변수명을 쓰지 않고, 줄이 나뉘면 줄바꿈으로 나눈다.
  나쁜 예: "budget=10, prices=[5, 2, 3]"
  좋은 예: 첫 줄 "10 3", 둘째 줄 "5 2 3"
- 공개 예시는 1~3개이며, 모든 예시는 앞서 적은 input_constraints를 만족해야 한다.
- 예시는 input, description, output을 이 순서로 적는다.
  input: 손으로 계산할 수 있는 작은 크기로 만든다.
    큰 입력은 hidden_test_cases에서 다룬다.
  description: 이 input을 지문의 규칙대로 한 단계씩 계산하는 과정을 적는다.
    중간 값을 모두 드러내고 마지막에 최종 결과를 쓴다. 비워 두지 않는다.
  output: description에서 나온 최종 결과를 그대로 적는다.
    계산 없이 짐작으로 적지 않는다.
- input_constraints에는 입력 항목(scope: INPUT)과
  출력(scope: OUTPUT, target: output)을 모두 적는다.
- data_type이 숫자형(INT, LONG, FLOAT, DOUBLE)일 때만
  min_value, max_value를 숫자로 적는다.
- 정수는 INT, 범위가 크면 LONG, 실수는 DOUBLE을 쓴다.
  FLOAT는 명시적으로 단정밀도가 필요할 때만 쓴다.
- 숫자형이 아니면(STRING, CHAR, BOOLEAN) min_value, max_value를 비워 둔다.
- 값들이 서로 달라야 하면 special_conditions에 "서로 다른 값"이라고 적는다.
- execution_limits는 {languages} 네 언어를 모두 적는다.
- category_select_reason에는 이 카테고리로 판단한 근거를
  {max_reason}자 이하의 한 문장으로 적는다.
- algorithm_core에는 이야기 설정을 빼고, 이 문제만의 조건과 계산 대상을
  한 문장으로 적는다. 자료구조·알고리즘 이름만 적지 않는다.
  같은 알고리즘을 쓰는 다른 문제와 구분되는 조건을 반드시 포함한다.
  나쁜 예: "BFS로 최단 거리를 구한다"
  좋은 예: "벽을 최대 한 번 부술 수 있다는 조건에서 BFS로 최단 거리를 구한다"
"""

RESPONSE_CATEGORIES = [c for c in Category if c != Category.RANDOM]


class GeneratedProblem(BaseModel):
    """문제 생성 응답 형식. 모델은 이 구조와 enum 값으로만 응답한다."""

    difficulty: Difficulty
    category: Category
    category_select_reason: str
    algorithm_core: str = Field(description="입출력 형식을 뺀 핵심 풀이 한 문장")
    problem_title: str
    problem_content: str
    input_format: str
    output_format: str
    input_constraints: list[InputConstraint]
    execution_limits: list[ExecutionLimit]
    # 출제 의도가 있는 카테고리만 채운다. 없으면 빈 목록
    rejected_approaches: list[RejectedApproach] = Field(
        default_factory=list, max_length=3
    )
    problem_examples: list[ProblemExample]


def resolve_category(requested: str) -> Category:
    """
    생성할 카테고리를 정한다.

    RANDOM이면 응답 카테고리 중 하나를 고른다.

    Parameters:
        requested (str): 요청 카테고리

    Returns:
        Category: RANDOM이 아닌 실제 카테고리
    """
    if requested == Category.RANDOM:
        return random.choice(RESPONSE_CATEGORIES)
    return Category(requested)


async def fetch_few_shot(
    difficulty: Difficulty, category: Category, k: int
) -> list[dict]:
    """
    같은 난이도·카테고리의 활성 few-shot 시드를 무작위로 조회한다.

    참고 문제는 선택 사항이므로 조회에 실패해도 빈 목록으로 진행한다.

    Parameters:
        difficulty (Difficulty): 요청 난이도
        category (Category): 생성할 카테고리
        k (int): 조회할 문제 수

    Returns:
        list[dict]: 참고 문제 목록
    """
    if category == Category.RANDOM:
        return []
    try:
        async with session_scope() as session:
            seeds = await FewshotSeedRepository(session).sample(category, difficulty, k)
    except Exception as error:
        logger.warning(
            "few-shot 조회 실패, 참고 문제 없이 진행: %s", error, exc_info=True
        )
        return []
    return [
        {
            "problem_title": seed.problem_title,
            "problem_content": seed.problem_content,
            "input_format": seed.input_format,
            "output_format": seed.output_format,
        }
        for seed in seeds
    ]


def render_few_shot(problems: list[dict]) -> str:
    """참고 문제 목록을 프롬프트용 텍스트로 만든다."""
    if not problems:
        return "(참고 문제 없음)"
    blocks = []
    for idx, problem in enumerate(problems, start=1):
        blocks.append(
            f"[예시 {idx}]\n"
            f"제목: {problem.get('problem_title')}\n"
            f"지문: {problem.get('problem_content')}\n"
            f"입력 형식: {problem.get('input_format')}\n"
            f"출력 형식: {problem.get('output_format')}"
        )
    return "\n\n".join(blocks)


def build_prompt(
    difficulty: Difficulty, category: Category, few_shot: list[dict]
) -> str:
    """
    문제 생성 프롬프트를 만든다.

    Parameters:
        difficulty (Difficulty): 요청 난이도
        category (Category): 생성할 카테고리
        few_shot (list[dict]): 참고 문제 목록

    Returns:
        str: 완성된 프롬프트
    """
    return GENERATE_PROBLEM_PROMPT.format(
        difficulty=difficulty.value,
        category=category.value,
        category_intent=render_intent(category),
        few_shot=render_few_shot(few_shot),
        languages=", ".join(lang.value for lang in Language),
        max_title=MAX_TITLE_LENGTH,
        max_content=MAX_CONTENT_LENGTH,
        max_reason=MAX_CATEGORY_REASON_LENGTH,
    )


async def generate_problem(state: GraphState) -> dict:
    """
    요청 난이도·카테고리로 문제 지문, 제약, 공개 예시, 핵심 풀이 아이디어를 생성한다.

    배치(Trigger.BATCH)면 vLLM 모델로 만들고, 안 되면 Gemini로 폴백한다.

    카테고리는 resolve_category가 정한 값을 쓴다. 요청이 RANDOM이어도
    requested_category는 그대로 두어 폐기 로그에 요청 값이 남게 한다.

    Parameters:
        state (GraphState): 요청 난이도·카테고리가 담긴 상태

    Returns:
        dict: 생성한 문제 필드와 호출 설정

    Raises:
        LLMOutputParseError: 응답이 형식에 맞지 않는 경우
    """
    # temperature는 넘기지 않는다. 이 모델은 고정 샘플링이라 값을 무시한다.
    cfg = LLMConfig(
        model_name=get_settings().llm_models.generate_problem,
        prompt_version=PROMPT_VERSION,
        top_k=1,
    )

    category = resolve_category(state.requested_category)
    few_shot = await fetch_few_shot(state.requested_difficulty, category, cfg.top_k)
    prompt = build_prompt(state.requested_difficulty, category, few_shot)
    # 배치만 vLLM으로 만든다. 온디맨드는 지금처럼 Gemini
    local = batch_local_model() if state.trigger is Trigger.BATCH else None
    problem, called = await call_llm_with_fallback(prompt, cfg, GeneratedProblem, local)

    if problem.category != category:
        # 드문 경우라 생성 결과를 버리지 않고 코드가 정한 카테고리를 쓴다.
        logger.warning(
            "응답 카테고리 불일치: 요청 %s, 응답 %s", category, problem.category
        )

    return {
        "difficulty": problem.difficulty,
        "category": category.value,
        "category_select_reason": problem.category_select_reason,
        "algorithm_core": problem.algorithm_core,
        "problem_title": problem.problem_title,
        "problem_content": problem.problem_content,
        "input_format": problem.input_format,
        "output_format": problem.output_format,
        "input_constraints": problem.input_constraints,
        "execution_limits": problem.execution_limits,
        "problem_examples": problem.problem_examples,
        "rejected_approaches": problem.rejected_approaches,
        "node_models": {"generate_problem": called},
    }
