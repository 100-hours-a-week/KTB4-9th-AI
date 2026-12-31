import pytest

from src.problem.nodes import generate_counterexample as module
from src.problem.nodes.generate_counterexample import generate_counterexample
from src.problem.state import GraphState, IntentProbe, RejectedApproach
from tests import fake_nodes

REJECTED = [
    RejectedApproach(
        approach="답 후보를 1부터 1씩 늘리며 확인한다",
        blocked_by="답의 범위를 10^9로 잡아 시간 초과가 나게 함",
    ),
    RejectedApproach(
        approach="전체 합을 M으로 나눈 몫을 바로 출력한다",
        blocked_by="값이 고르지 않아 평균과 정답이 달라지게 함",
    ),
]

PROBE = IntentProbe(
    input_generator="import random\nrandom.seed(20261231)\nprint(100000)",
    counterexample_codes=["print(1)", "print(2)"],
)


async def make_state(rejected=REJECTED) -> GraphState:
    """의미 검증까지 통과하고 막은 풀이가 채워진 상태를 만든다."""
    base = GraphState(requested_difficulty="LV2", requested_category="DP")
    state = base.model_copy(update=await fake_nodes.generate_problem(base))
    return state.model_copy(update={"rejected_approaches": rejected})


def fix_structured_response(
    monkeypatch: pytest.MonkeyPatch,
    probe: IntentProbe | None = None,
    error: Exception | None = None,
) -> list[str]:
    """
    구조화 호출 대신 정해진 응답이나 에러를 돌려주도록 바꿔 끼운다.

    Returns:
        list[str]: 호출 시 전달된 프롬프트가 쌓이는 목록. 비어 있으면 안 불린 것
    """
    prompts: list[str] = []

    async def fake(prompt: str, cfg, schema):
        prompts.append(prompt)
        if error:
            raise error
        return probe

    monkeypatch.setattr(module, "call_llm_structured", fake)
    return prompts


@pytest.mark.asyncio
async def test_생성기와_반례_코드를_상태로_옮긴다(monkeypatch):
    fix_structured_response(monkeypatch, PROBE)
    result = await generate_counterexample(await make_state())

    assert result["input_generator"].startswith("import random")
    assert result["counterexample_codes"] == ["print(1)", "print(2)"]
    assert "generate_counterexample" in result["node_models"]


@pytest.mark.asyncio
async def test_코드_안의_코드펜스를_벗긴다(monkeypatch):
    fix_structured_response(
        monkeypatch,
        IntentProbe(
            input_generator="```python\nprint(100000)\n```",
            counterexample_codes=["```python\nprint(1)\n```", "print(2)"],
        ),
    )
    result = await generate_counterexample(await make_state())

    assert result["input_generator"] == "print(100000)"
    assert result["counterexample_codes"] == ["print(1)", "print(2)"]


@pytest.mark.asyncio
async def test_막은_풀이가_없으면_모델을_부르지_않는다(monkeypatch):
    """의도를 쓰지 않은 15개 카테고리가 여기서 비용을 내면 안 된다."""
    prompts = fix_structured_response(monkeypatch, PROBE)
    result = await generate_counterexample(await make_state(rejected=[]))

    assert prompts == []
    assert result == {}


@pytest.mark.asyncio
async def test_반례_개수가_다르면_코드를_버린다(monkeypatch):
    """막은 풀이 2개에 코드 1개면 어느 쪽 반례인지 알 수 없다."""
    fix_structured_response(
        monkeypatch,
        IntentProbe(input_generator="print(1)", counterexample_codes=["print(1)"]),
    )
    result = await generate_counterexample(await make_state())

    assert "counterexample_codes" not in result
    assert "is_discarded" not in result


@pytest.mark.asyncio
async def test_생성기가_비어_있으면_코드를_버린다(monkeypatch):
    fix_structured_response(
        monkeypatch,
        IntentProbe(input_generator="   ", counterexample_codes=["print(1)", "p"]),
    )
    result = await generate_counterexample(await make_state())

    assert "input_generator" not in result
    assert "is_discarded" not in result


@pytest.mark.asyncio
async def test_호출이_실패해도_문제를_폐기하지_않는다(monkeypatch):
    """의도 검증은 아직 기록만 한다. 검증 코드를 못 만든 게 문제의 흠은 아니다."""
    fix_structured_response(monkeypatch, error=RuntimeError("모델 오류"))
    result = await generate_counterexample(await make_state())

    assert "is_discarded" not in result
    assert "generate_counterexample" in result["node_models"]


@pytest.mark.asyncio
async def test_프롬프트에_막은_풀이를_넣고_카테고리는_빼다(monkeypatch):
    prompts = fix_structured_response(monkeypatch, PROBE)
    state = await make_state()
    await generate_counterexample(state)

    assert "답 후보를 1부터 1씩 늘리며 확인한다" in prompts[0]
    assert "답의 범위를 10^9로 잡아 시간 초과가 나게 함" in prompts[0]
    assert state.problem_title in prompts[0]
    assert "카테고리:" not in prompts[0]


@pytest.mark.asyncio
async def test_프롬프트가_최댓값과_채점_서버_버전을_못박는다(monkeypatch):
    """작은 입력을 만들면 느린 풀이가 통과해 검증이 성립하지 않는다."""
    prompts = fix_structured_response(monkeypatch, PROBE)
    await generate_counterexample(await make_state())

    assert "제약에 적힌 최댓값을 그대로 쓴다" in prompts[0]
    assert "올바른 풀이로 바꾸지 않는다" in prompts[0]
    assert f"{module.COUNTEREXAMPLE_RUNTIME}에서 실행된다" in prompts[0]
