import asyncio
import logging
import re

from src.client.judge0 import RunResult, run_code
from src.core.enums import ExecutionStatus, Language
from src.problem.state import ExecutionLimit, GraphState, IntentCheck, find_limit

logger = logging.getLogger(__name__)

INTENT_LANGUAGE = Language.PYTHON

# 입력 생성기용 제한. 문제의 제한은 푸는 시간이고 10만 개를 찍는 건 다른 일이다.
# judge0 MAX_CPU_TIME_LIMIT(15초) 안에 둔다.
GENERATOR_LIMIT = ExecutionLimit(
    language=INTENT_LANGUAGE, time_limit_ms=10_000, memory_limit_kb=512_000
)
# 정답이 이보다 작으면 1부터 훑는 풀이도 금방 끝나서 느린 풀이를 가려낼 수 없다.
# 판정 함수가 O(N)이고 N이 10^5까지면 1000번은 훑어야 10^8 연산이 되어 비로소
# 느려진다. 그 아래는 반례가 통과해도 문제가 허술한 건지 입력이 시시한 건지
# 구분할 수 없다.
MIN_ANSWER_FOR_JUDGMENT = 1000


def answer_too_small(answer: str) -> bool:
    """정답이 탐색 범위 아래쪽에 붙어 있어 판정이 성립하지 않는지 본다."""
    try:
        return abs(int(answer.strip().split()[0])) < MIN_ANSWER_FOR_JUDGMENT
    except ValueError, IndexError:
        return False  # 숫자가 아니면 판단하지 않는다


# 선형 탐색이라 선언해 놓고 이분 탐색을 써 놓은 반례를 걸러낸다.
# 그대로 돌리면 정답을 빠르게 내서 "의도 미강제"로 오판되고 멀쩡한 문제가 버려진다.
# 한 가지 패턴만 잡는 임시 방편이다. 폐기를 켤 때는 모델을 올리는 쪽이 맞다.
_LINEAR_CLAIM = re.compile(r"1씩|1부터 1|선형 탐색|순차 탐색|하나씩|증가시키며")
_BSEARCH_SHAPE = re.compile(
    r"while\s+(lo|low|l|left|start)\s*<=?\s*(hi|high|r|right|end)"
)


def looks_like_cheating(approach: str, code: str) -> bool:
    """선형 탐색이라 선언한 반례가 이분 탐색으로 쓰였는지 본다."""
    return bool(_LINEAR_CLAIM.search(approach) and _BSEARCH_SHAPE.search(code))


def is_blocked(result: RunResult, answer: str) -> bool:
    """반례가 막혔는지 본다.

    시간 초과만이 아니라 오답도 막힌 것이다. 평균 공식 같은 반례는 빠르게
    돌고 틀린 답을 낸다. 둘 다 "이 풀이로는 통과하지 못한다"는 뜻이다.
    """
    return not result.succeeded or result.stdout.strip() != answer


async def check_intent(state: GraphState) -> dict:
    """반례 풀이를 최대 크기 입력으로 돌려 의도가 강제되는지 판정한다.

    아직 폐기하지 않는다. 몇 %가 뚫리는지 모르는 채로 임계값을 정할 수 없다.
    기록만 남기고, 비율을 재고 나서 DiscardReason.INTENT_NOT_ENFORCED를 켠다.

    intent_enforced가 None이면 판정하지 못한 것이다. False("안 막혔다")와
    구분해야 비율이 틀리지 않는다. 생성기가 실패했거나, 레퍼런스가 최대
    입력에서 못 끝냈거나, 채점 서버가 죽은 경우다.

    Parameters:
        state (GraphState): 의도 검증 코드가 채워진 상태

    Returns:
        dict: 반례별 결과와 판정. 검증할 것이 없으면 빈 dict
    """
    if not state.input_generator or not state.counterexample_codes:
        return {}

    if len(state.rejected_approaches) != len(state.counterexample_codes):
        logger.warning("의도 검증 건너뜀: 막은 풀이와 반례 코드 개수가 다름")
        return {}

    limit = find_limit(state.execution_limits, INTENT_LANGUAGE)
    if limit is None or not state.reference_code:
        logger.warning("의도 검증 건너뜀: 실행 제한 또는 레퍼런스 코드 없음")
        return {}

    generated = await run_code(
        state.input_generator, INTENT_LANGUAGE, "", GENERATOR_LIMIT
    )
    if not generated.succeeded or not generated.stdout.strip():
        logger.warning("의도 검증 불가: 입력 생성기 %s", generated.status)
        return {"intent_enforced": None}

    big_input = generated.stdout

    reference = await run_code(state.reference_code, INTENT_LANGUAGE, big_input, limit)
    if not reference.succeeded:
        # 문제가 자기 제한 안에서 자기 정답 풀이로 풀리지 않는다. 그 자체로
        # 들여다볼 신호지만, 정답을 모르니 반례와 비교할 수 없다.
        logger.warning("의도 검증 불가: 레퍼런스가 최대 입력에서 %s", reference.status)
        return {"intent_enforced": None}

    answer = reference.stdout.strip()
    if answer_too_small(answer):
        logger.info(
            "의도 검증 불가: 정답이 작아 느린 풀이도 금방 끝남 (%s)", answer[:20]
        )
        return {"intent_enforced": None}

    pairs = list(
        zip(state.rejected_approaches, state.counterexample_codes, strict=True)
    )
    honest = [(a, c) for a, c in pairs if not looks_like_cheating(a.approach, c)]
    if len(honest) < len(pairs):
        logger.info("반례 %d개를 치팅으로 보고 뺌", len(pairs) - len(honest))
    if not honest:
        return {"intent_enforced": None}

    results = await asyncio.gather(
        *[run_code(code, INTENT_LANGUAGE, big_input, limit) for _, code in honest]
    )

    # 채점 서버가 죽은 반례가 하나라도 있으면 판정하지 않는다.
    # 그 반례가 뚫렸는지 막혔는지 알 수 없다.
    if any(r.status is ExecutionStatus.INTERNAL_ERROR for r in results):
        logger.warning("의도 검증 불가: 반례 실행 중 채점 서버 오류")
        return {"intent_enforced": None}

    checks = [
        IntentCheck(
            approach=approach.approach,
            status=result.status,
            blocked=is_blocked(result, answer),
        )
        for (approach, _), result in zip(honest, results, strict=True)
    ]
    enforced = all(check.blocked for check in checks)

    logger.info(
        "의도 검증: %s (반례 %d개 중 %d개 막힘) %s",
        "강제됨" if enforced else "미강제",
        len(checks),
        sum(1 for c in checks if c.blocked),
        state.problem_title,
    )
    return {"intent_checks": checks, "intent_enforced": enforced}
