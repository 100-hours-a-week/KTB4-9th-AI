import pytest

from src.client.judge0 import RunResult
from src.core.enums import ExecutionStatus
from src.problem.nodes import check_intent as module
from src.problem.nodes.check_intent import (
    answer_too_small,
    check_intent,
    looks_like_cheating,
)
from src.problem.state import GraphState, RejectedApproach
from tests import fake_nodes

LINEAR = RejectedApproach(
    approach="답 후보를 1부터 1씩 늘리며 확인한다",
    blocked_by="답의 범위를 10^9로 잡아 시간 초과가 나게 함",
)
AVERAGE = RejectedApproach(
    approach="전체 합을 M으로 나눈 몫을 바로 출력한다",
    blocked_by="값이 고르지 않아 평균과 정답이 달라지게 함",
)


def ok(stdout: str) -> RunResult:
    return RunResult(status=ExecutionStatus.SUCCEEDED, stdout=stdout)


def failed(status: ExecutionStatus) -> RunResult:
    return RunResult(status=status)


async def make_state(**overrides) -> GraphState:
    """의도 검증 코드까지 채워진 상태를 만든다."""
    base = GraphState(requested_difficulty="LV2", requested_category="DP")
    state = base.model_copy(update=await fake_nodes.generate_problem(base))
    return state.model_copy(
        update={
            "reference_code": "print(42)",
            "rejected_approaches": [LINEAR, AVERAGE],
            "input_generator": "print(100000)",
            "counterexample_codes": ["print(1)", "print(2)"],
            **overrides,
        }
    )


def fix_run(monkeypatch: pytest.MonkeyPatch, *results: RunResult) -> list[str]:
    """run_code가 넘겨준 결과를 순서대로 돌려주도록 바꿔 끼운다.

    순서는 생성기 → 레퍼런스 → 반례들이다.

    Returns:
        list[str]: 실행된 코드가 쌓이는 목록
    """
    seen: list[str] = []
    queue = list(results)

    async def fake(code, language, stdin, limit):
        seen.append(code)
        return queue.pop(0)

    monkeypatch.setattr(module, "run_code", fake)
    return seen


# ── 판정 ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_반례가_전부_막히면_의도가_강제된_것이다(monkeypatch):
    fix_run(
        monkeypatch,
        ok("1 2 3"),  # 생성기
        ok("50000"),  # 레퍼런스 = 정답
        failed(ExecutionStatus.TIMED_OUT),  # 반례 1: 시간 초과
        ok("49999"),  # 반례 2: 오답
    )
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is True
    assert [c.blocked for c in result["intent_checks"]] == [True, True]


@pytest.mark.asyncio
async def test_반례_하나라도_정답을_내면_의도가_강제되지_않은_것이다(monkeypatch):
    fix_run(monkeypatch, ok("1 2 3"), ok("50000"), ok("50000"), ok("49999"))
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is False
    assert [c.blocked for c in result["intent_checks"]] == [False, True]


@pytest.mark.asyncio
async def test_오답도_막힌_것으로_센다(monkeypatch):
    """평균 공식 같은 반례는 빠르게 돌고 틀린 답을 낸다. 그것도 막힌 것이다."""
    fix_run(monkeypatch, ok("1 2 3"), ok("50000"), ok("49999"), ok("49998"))
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is True
    assert all(c.status is ExecutionStatus.SUCCEEDED for c in result["intent_checks"])


# ── 판정 불가 ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_생성기가_실패하면_판정하지_않는다(monkeypatch):
    fix_run(monkeypatch, failed(ExecutionStatus.RUNTIME_ERROR))
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is None
    assert "intent_checks" not in result


@pytest.mark.asyncio
async def test_레퍼런스가_최대_입력에서_못_끝내면_판정하지_않는다(monkeypatch):
    """정답을 모르니 반례와 비교할 수 없다. 안 막힌 것과는 다르다."""
    fix_run(monkeypatch, ok("1 2 3"), failed(ExecutionStatus.TIMED_OUT))
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is None


@pytest.mark.asyncio
async def test_반례_실행에_서버_오류가_나면_판정하지_않는다(monkeypatch):
    """막힌 건지 뚫린 건지 알 수 없다. 막힘으로 세면 강제율이 부풀려진다."""
    fix_run(
        monkeypatch,
        ok("1 2 3"),
        ok("50000"),
        failed(ExecutionStatus.INTERNAL_ERROR),
        ok("49999"),
    )
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is None


@pytest.mark.asyncio
async def test_정답이_작으면_판정하지_않는다(monkeypatch):
    """1부터 훑는 풀이도 금방 끝나서 느린 풀이를 가려낼 수 없다.

    생성기가 입력은 크게 만들었는데 정답이 범위 맨 아래에 놓인 경우다.
    반례가 통과해도 문제가 허술한 건지 입력이 시시한 건지 구분할 수 없다.
    """
    seen = fix_run(monkeypatch, ok("1 2 3"), ok("7"))
    result = await check_intent(await make_state())

    assert result["intent_enforced"] is None
    assert "intent_checks" not in result
    assert len(seen) == 2  # 생성기와 레퍼런스까지만 돌고 반례는 안 돈다


def test_숫자가_아닌_정답은_크기를_따지지_않는다():
    assert answer_too_small("7") is True
    assert answer_too_small("50000") is False
    assert answer_too_small("YES") is False


# ── 건너뛰기와 치팅 ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_검증할_코드가_없으면_아무것도_하지_않는다(monkeypatch):
    seen = fix_run(monkeypatch, ok("x"))
    result = await check_intent(await make_state(counterexample_codes=[]))

    assert result == {}
    assert seen == []


@pytest.mark.asyncio
async def test_막은_풀이와_반례_개수가_다르면_건너뛴다(monkeypatch):
    seen = fix_run(monkeypatch, ok("x"))
    result = await check_intent(await make_state(counterexample_codes=["print(1)"]))

    assert result == {}
    assert seen == []


def test_선형_탐색_선언인데_이분_탐색이면_치팅이다():
    bsearch = "while low <= high:\n    mid = (low + high) // 2"
    assert looks_like_cheating(LINEAR.approach, bsearch) is True
    assert looks_like_cheating(LINEAR.approach, "for x in range(10**9):") is False
    assert looks_like_cheating(AVERAGE.approach, bsearch) is False


@pytest.mark.asyncio
async def test_치팅한_반례는_판정에서_뺀다(monkeypatch):
    """이분 탐색은 정답을 빠르게 내서 멀쩡한 문제를 미강제로 오판시킨다."""
    seen = fix_run(
        monkeypatch,
        ok("1 2 3"),  # 생성기
        ok("50000"),  # 레퍼런스
        ok("49999"),  # 정직한 반례 하나만 돈다
    )
    cheating = "while low <= high:\n    mid = (low + high) // 2\nprint(42)"
    result = await check_intent(
        await make_state(counterexample_codes=[cheating, "print(41)"])
    )

    assert len(result["intent_checks"]) == 1
    assert result["intent_checks"][0].approach == AVERAGE.approach
    assert result["intent_enforced"] is True
    assert len(seen) == 3  # 치팅한 반례는 실행하지 않았다
