import logging

from src.client.llm import LLMConfig, call_llm_structured, strip_code_fence
from src.core.config import get_settings
from src.core.enums import Language
from src.problem.render import render_problem
from src.problem.state import GraphState, IntentProbe

logger = logging.getLogger(__name__)

PROMPT_VERSION = "generate_counterexample/v3"
COUNTEREXAMPLE_LANGUAGE = Language.PYTHON
# 채점 서버(judge0 language_id 71)의 파이썬 버전. 서버를 올리면 같이 바꾼다.
COUNTEREXAMPLE_RUNTIME = "Python 3.8"

GENERATE_COUNTEREXAMPLE_PROMPT = """당신은 알고리즘 문제의 검증 코드를 만드는 사람이다.
아래 문제가 의도한 풀이를 정말로 강제하는지 확인하려 한다.

[문제]
{problem}

[통과하면 안 되는 풀이]
{rejected}

[만들 것]

1. input_generator
   이 문제의 제약을 가장 크게 채운 입력 하나를 표준 출력으로 찍는 코드.
   - 제약에 적힌 최댓값을 그대로 쓴다. N의 최댓값이 100000이면 100000을 쓴다.
     작은 값으로 줄이면 느린 풀이가 통과해 버려 검증이 성립하지 않는다.
   - 정답이 탐색 범위의 양 끝에서 모두 멀리 떨어지게 만든다.
     정답이 범위의 맨 아래(0이나 1)나 맨 위에 있으면 1부터 훑는 풀이가
     두세 번 만에 끝나 버려서 느린 풀이를 걸러내지 못한다.
     입력이 커도 정답이 작으면 검증이 성립하지 않는다.
   - 입력 형식을 글자 그대로 지킨다. 줄 수, 공백, 값의 순서가 같아야 한다.
   - 값은 random으로 만들되 맨 앞에 random.seed(20261231)을 둔다.
   - 값을 고르게 두지 않는다. 치우친 값이 섞여야 평균 같은 간단한 식으로
     답을 맞히는 풀이가 걸러진다.
   - 표준 입력을 읽지 않는다. 아무 인자도 받지 않는다.

2. counterexample_codes
   위 [통과하면 안 되는 풀이]를 하나씩 그대로 구현한 코드. {count}개다.
   - 순서와 개수를 [통과하면 안 되는 풀이]와 똑같이 맞춘다.
   - 선언이 "1부터 1씩"이면 정말 1부터 시작한다. 더 나은 시작점을 고르거나
     탐색 범위를 좁히지 않는다. 느리게 도는 것이 목적이다.
   - 설명대로만 구현한다. 더 빠르게 고치거나 올바른 풀이로 바꾸지 않는다.
     이 코드들은 떨어지는 것이 목적이다. 올바르게 고치면 검증이 무의미해진다.
   - 표준 입력으로 읽고 표준 출력으로 쓴다. 출력 형식을 지킨다.
   - 느린 것은 괜찮지만 끝나지 않으면 안 된다. 무한 루프를 만들지 않는다.

[공통 규칙]
- {language}로 쓴다. 표준 라이브러리만 사용한다.
- {runtime}에서 실행된다. 이후 버전에서 추가된 문법과 함수는 쓰지 않는다.
  (list[int] 같은 타입 힌트, int | None, match 문, math.lcm,
   itertools.pairwise, functools.cache, str.removeprefix 등)
- 타입 힌트는 쓰지 않는다.
- 설명과 주석 없이 실행 가능한 소스 코드만 넣는다.
"""


def build_prompt(state: GraphState) -> str:
    """
    의도 검증용 코드 생성 프롬프트를 만든다.

    카테고리는 넣지 않는다. 반례 풀이는 지문과 제약만으로 쓸 수 있어야 한다.

    Parameters:
        state (GraphState): 막은 풀이가 채워진 상태

    Returns:
        str: 완성된 프롬프트
    """
    rejected = "\n".join(
        f"{idx}. {item.approach}\n   (막은 방법: {item.blocked_by})"
        for idx, item in enumerate(state.rejected_approaches, start=1)
    )
    return GENERATE_COUNTEREXAMPLE_PROMPT.format(
        problem=render_problem(state, include_category=False),
        rejected=rejected,
        count=len(state.rejected_approaches),
        language=COUNTEREXAMPLE_LANGUAGE,
        runtime=COUNTEREXAMPLE_RUNTIME,
    )


async def generate_counterexample(state: GraphState) -> dict:
    """
    의도 검증에 쓸 입력 생성기와 반례 풀이 코드를 만든다.

    실행과 판정은 하지 않는다. 다음 노드(check_intent)가 돌려 본다.

    막은 풀이가 없는 카테고리는 아무것도 하지 않는다. 생성에 실패해도
    문제를 폐기하지 않는다. 의도 검증은 아직 기록만 하는 단계라,
    검증 코드를 못 만든 것이 문제의 흠은 아니다.

    레퍼런스 코드와 같은 모델 설정을 쓴다. 둘 다 코드 생성이라 지금은
    나눌 이유가 없다. 품질이 모자라는 게 확인되면 그때 설정을 뗀다.

    Parameters:
        state (GraphState): 의미 검증을 통과한 상태

    Returns:
        dict: 입력 생성기, 반례 코드 목록, 호출 설정.
              만들지 못했으면 호출 설정만
    """
    if not state.rejected_approaches:
        return {}

    cfg = LLMConfig(
        model_name=get_settings().llm_models.generate_ref_code,
        prompt_version=PROMPT_VERSION,
        temperature=0.2,
    )

    try:
        response = await call_llm_structured(build_prompt(state), cfg, IntentProbe)
    except Exception as error:
        logger.warning("의도 검증 코드 생성 실패: %r", error)
        return {"node_models": {"generate_counterexample": cfg}}

    generator = strip_code_fence(response.input_generator)
    codes = [strip_code_fence(code) for code in response.counterexample_codes]
    expected = len(state.rejected_approaches)

    if not generator or not all(codes) or len(codes) != expected:
        logger.warning(
            "의도 검증 코드가 온전하지 않음: 생성기 %s, 반례 %d개(%d개 기대)",
            "있음" if generator else "없음",
            len(codes),
            expected,
        )
        return {"node_models": {"generate_counterexample": cfg}}

    return {
        "input_generator": generator,
        "counterexample_codes": codes,
        "node_models": {"generate_counterexample": cfg},
    }
