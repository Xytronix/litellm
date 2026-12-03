import asyncio
import json
from collections.abc import Sequence
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import respx
from mcp.types import CallToolResult, TextContent
from openai import APIConnectionError
from pydantic import BaseModel, TypeAdapter

import litellm
from litellm.llms.litellm_proxy.skills.skill_search import (
    MAX_SKILL_SEARCH_TEXT_CHARS,
    SkillSearchEmbeddingFailed,
    SkillSearchHits,
    SkillSearchIndex,
    SkillSearchNotConfigured,
    SkillSearchResult,
    search_skills,
    skill_search_text,
)
from litellm.proxy._types import LiteLLM_SkillsTable, UserAPIKeyAuth
from litellm.proxy.common_utils.rerank_shortlist import RERANK_SHORTLIST_SIZE, RerankScore
from litellm.proxy.common_utils.proxy_rate_limit_error import ProxyRateLimitError
from litellm.proxy.common_utils.semantic_text_index import Vector, cosine_similarity

CALLER: Final = UserAPIKeyAuth(api_key="hashed-caller-key", team_id="team-1", user_id="user-1")

TRANSLATOR: Final = LiteLLM_SkillsTable(
    skill_id="translate-file",
    display_title="Document Translator",
    description="Converts files from one language into another",
    instructions="Take an uploaded document and produce it in the target language",
)
SQL_ANALYST: Final = LiteLLM_SkillsTable(
    skill_id="warehouse-sql-analyst",
    display_title="Warehouse SQL Analyst",
    description="Runs SQL against the inventory database",
)
TRIP_PLANNER: Final = LiteLLM_SkillsTable(
    skill_id="trip-planner",
    display_title="Trip Planner",
    description="Books flights and hotels",
)
SKILLS: Final = (TRANSLATOR, SQL_ANALYST, TRIP_PLANNER)

VECTORS: Final = MappingProxyType(
    {
        "language translation": (1.0, 0.0, 0.0),
        skill_search_text(TRANSLATOR): (0.9, 0.1, 0.0),
        skill_search_text(SQL_ANALYST): (0.0, 1.0, 0.0),
        skill_search_text(TRIP_PLANNER): (0.3, 0.0, 1.0),
    }
)


def _pass_through_key_limits() -> MagicMock:
    limits = MagicMock()
    limits.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type: data)
    return limits


def _embedding_router() -> MagicMock:
    router = MagicMock()
    router.aembedding = AsyncMock(
        side_effect=lambda model, input, metadata: litellm.EmbeddingResponse(
            model=model,
            data=[{"object": "embedding", "index": i, "embedding": list(VECTORS[t])} for i, t in enumerate(input)],
        )
    )
    return router


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []  # mutable-ok: test spy recording embed inputs

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(tuple(texts))
        return tuple(VECTORS[text] for text in texts)


class FixedDimensionEmbedder:
    def __init__(self, dimensions: int) -> None:
        self.dimensions: Final = dimensions
        self.calls: list[tuple[str, ...]] = []  # mutable-ok: test spy recording embed inputs

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(tuple(texts))
        await asyncio.sleep(0)
        return tuple((1.0,) * self.dimensions for _ in texts)


class OversizedAwareEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []  # mutable-ok: test spy recording embed inputs

    async def __call__(self, texts: Sequence[str]) -> Sequence[Vector]:
        self.calls.append(tuple(texts))
        if any("OVERSIZED" in text for text in texts):
            raise litellm.ContextWindowExceededError(
                message="input is too long", model="text-embedding-3-large", llm_provider="openai"
            )
        return tuple(VECTORS[text] for text in texts)


RERANK_SCORES: Final = MappingProxyType(
    {
        skill_search_text(TRANSLATOR): 0.1,
        skill_search_text(SQL_ANALYST): 0.9,
        skill_search_text(TRIP_PLANNER): 0.2,
    }
)


class ScriptedReranker:
    def __init__(self, error: Exception | None = None) -> None:
        self.error: Final = error
        self.calls: list[tuple[str, ...]] = []  # mutable-ok: test spy recording rerank inputs

    async def __call__(self, query: str, documents: Sequence[str]) -> Sequence[RerankScore]:
        self.calls.append(tuple(documents))
        if self.error is not None:
            raise self.error
        return tuple(RerankScore(index, RERANK_SCORES.get(text, 0.0)) for index, text in enumerate(documents))


class TestSkillSearchText:
    def test_joins_title_description_and_instructions(self) -> None:
        assert skill_search_text(TRANSLATOR) == (
            "Document Translator\n"
            "Converts files from one language into another\n"
            "Take an uploaded document and produce it in the target language"
        )

    def test_missing_fields_fall_back_to_whatever_is_present(self) -> None:
        assert skill_search_text(LiteLLM_SkillsTable(skill_id="bare", display_title="bare")) == "bare"

    def test_all_fields_absent_is_an_empty_string(self) -> None:
        assert skill_search_text(LiteLLM_SkillsTable(skill_id="empty")) == ""

    def test_oversized_instructions_are_cut_so_one_skill_cannot_blow_up_the_embedding_batch(self) -> None:
        bloated = LiteLLM_SkillsTable(
            skill_id="bloated", display_title="Bloated", instructions="x" * (MAX_SKILL_SEARCH_TEXT_CHARS * 3)
        )
        text = skill_search_text(bloated)
        assert len(text) == MAX_SKILL_SEARCH_TEXT_CHARS
        assert text.startswith("Bloated\n")


class TestCosineSimilarity:
    def test_identical_direction_scores_one(self) -> None:
        assert cosine_similarity((2.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)

    def test_orthogonal_scores_zero(self) -> None:
        assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)

    def test_zero_vector_scores_zero_instead_of_dividing(self) -> None:
        assert cosine_similarity((0.0, 0.0), (1.0, 0.0)) == 0.0


class TestSkillSearchIndex:
    @pytest.mark.asyncio
    async def test_ranks_by_similarity_and_truncates_to_top_k(self) -> None:
        outcome = await SkillSearchIndex().search(
            "language translation", SKILLS, top_k=2, embed=FakeEmbedder(), embedding_model="m"
        )
        assert isinstance(outcome, SkillSearchHits)
        assert [hit.skill.skill_id for hit in outcome.hits] == ["translate-file", "trip-planner"]
        assert outcome.hits[0].score > outcome.hits[1].score

    @pytest.mark.asyncio
    async def test_omits_skills_with_oversized_search_text(self) -> None:
        oversized: Final = LiteLLM_SkillsTable(
            skill_id="oversized", display_title="Oversized", instructions="OVERSIZED instructions"
        )

        outcome: Final = await SkillSearchIndex().search(
            "language translation", (*SKILLS, oversized), top_k=5, embed=OversizedAwareEmbedder(), embedding_model="m"
        )

        assert isinstance(outcome, SkillSearchHits)
        assert {hit.skill.skill_id for hit in outcome.hits} == {skill.skill_id for skill in SKILLS}

    @pytest.mark.asyncio
    async def test_second_search_only_embeds_the_query(self) -> None:
        index = SkillSearchIndex()
        embedder = FakeEmbedder()
        await index.search("language translation", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        await index.search("language translation", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        assert len(embedder.calls[0]) == 1 + len(SKILLS)
        assert embedder.calls[1] == ("language translation",)

    @pytest.mark.asyncio
    async def test_switching_embedding_models_does_not_reuse_cached_vectors(self) -> None:
        index = SkillSearchIndex()
        await index.search("language translation", SKILLS, top_k=5, embed=FakeEmbedder(), embedding_model="small")
        wide = FixedDimensionEmbedder(2)
        outcome = await index.search("language translation", SKILLS, top_k=5, embed=wide, embedding_model="wide")
        assert isinstance(outcome, SkillSearchHits)
        assert len(wide.calls[0]) == 1 + len(SKILLS)

    @pytest.mark.asyncio
    async def test_cached_vectors_of_another_dimension_are_re_embedded(self) -> None:
        index = SkillSearchIndex()
        await index.search("language translation", SKILLS, top_k=5, embed=FakeEmbedder(), embedding_model="m")
        fallback = FixedDimensionEmbedder(2)
        outcome = await index.search("language translation", SKILLS, top_k=5, embed=fallback, embedding_model="m")
        assert isinstance(outcome, SkillSearchHits)
        assert fallback.calls == [
            ("language translation",),
            ("language translation", *(skill_search_text(skill) for skill in SKILLS)),
        ]

    @pytest.mark.asyncio
    async def test_re_embedding_a_subset_drops_the_other_skills_old_vectors(self) -> None:
        index = SkillSearchIndex()
        await index.search("language translation", SKILLS, top_k=5, embed=FakeEmbedder(), embedding_model="m")
        wide = FixedDimensionEmbedder(2)
        await index.search("language translation", SKILLS[:1], top_k=5, embed=wide, embedding_model="m")
        await index.search("language translation", SKILLS, top_k=5, embed=wide, embedding_model="m")
        assert wide.calls[-1] == ("language translation", *(skill_search_text(skill) for skill in SKILLS[1:]))

    @pytest.mark.asyncio
    async def test_concurrent_searches_keep_each_others_vectors(self) -> None:
        index = SkillSearchIndex()
        embedder = FixedDimensionEmbedder(3)
        await asyncio.gather(
            index.search("q", SKILLS[:1], top_k=5, embed=embedder, embedding_model="m"),
            index.search("q", SKILLS[1:], top_k=5, embed=embedder, embedding_model="m"),
        )
        await index.search("q", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        assert embedder.calls[-1] == ("q",)

    @pytest.mark.asyncio
    async def test_least_recently_searched_skills_are_evicted_once_the_index_is_full(self) -> None:
        index = SkillSearchIndex(max_entries=len(SKILLS))
        embedder = FixedDimensionEmbedder(3)
        newcomer = LiteLLM_SkillsTable(skill_id="newcomer", display_title="Newcomer")
        await index.search("q", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        await index.search("q", SKILLS[:1], top_k=5, embed=embedder, embedding_model="m")
        await index.search("q", (newcomer,), top_k=5, embed=embedder, embedding_model="m")
        await index.search("q", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        assert embedder.calls[-1] == ("q", skill_search_text(SKILLS[1]))

    @pytest.mark.asyncio
    async def test_deleted_skills_stop_occupying_the_index_after_enough_new_ones(self) -> None:
        index = SkillSearchIndex(max_entries=2)
        embedder = FixedDimensionEmbedder(3)
        for generation in range(50):
            skill = LiteLLM_SkillsTable(skill_id=f"gen-{generation}", display_title=f"Generation {generation}")
            await index.search("q", (skill,), top_k=5, embed=embedder, embedding_model="m")
        await index.search("q", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        await index.search("q", SKILLS, top_k=5, embed=embedder, embedding_model="m")
        assert embedder.calls[-1] == ("q", skill_search_text(SKILLS[0]))

    @pytest.mark.asyncio
    async def test_mixed_dimensions_in_one_batch_become_embedding_failed(self) -> None:
        async def mixed(texts: Sequence[str]) -> Sequence[Vector]:
            return ((1.0, 0.0), *((1.0, 0.0, 0.0) for _ in texts[1:]))

        outcome = await SkillSearchIndex().search("q", SKILLS, top_k=5, embed=mixed, embedding_model="m")
        assert isinstance(outcome, SkillSearchEmbeddingFailed)
        assert "mixed dimensions" in outcome.reason

    @pytest.mark.asyncio
    async def test_no_accessible_skills_returns_no_hits_without_embedding(self) -> None:
        embedder = FakeEmbedder()
        outcome = await SkillSearchIndex().search("anything", (), top_k=5, embed=embedder, embedding_model="m")
        assert outcome == SkillSearchHits(hits=())
        assert embedder.calls == []

    @pytest.mark.asyncio
    async def test_provider_error_becomes_embedding_failed(self) -> None:
        async def failing(texts: Sequence[str]) -> Sequence[Vector]:
            raise APIConnectionError(request=MagicMock())

        outcome = await SkillSearchIndex().search("q", SKILLS, top_k=5, embed=failing, embedding_model="m")
        assert isinstance(outcome, SkillSearchEmbeddingFailed)
        assert "embedding the search query failed" in outcome.reason

    @pytest.mark.asyncio
    async def test_wrong_vector_count_becomes_embedding_failed(self) -> None:
        async def short(texts: Sequence[str]) -> Sequence[Vector]:
            return ((1.0, 0.0, 0.0),)

        outcome = await SkillSearchIndex().search("q", SKILLS, top_k=5, embed=short, embedding_model="m")
        assert isinstance(outcome, SkillSearchEmbeddingFailed)


class TestRerankedSkillSearch:
    @pytest.mark.asyncio
    async def test_rerank_promotes_a_skill_the_embedding_order_ranked_below_top_k(self) -> None:
        reranker = ScriptedReranker()
        outcome = await SkillSearchIndex().search(
            "language translation", SKILLS, top_k=1, embed=FakeEmbedder(), embedding_model="m", reranker=reranker
        )
        assert isinstance(outcome, SkillSearchHits)
        assert [(hit.skill.skill_id, hit.score) for hit in outcome.hits] == [("warehouse-sql-analyst", 0.9)]
        assert reranker.calls == [tuple(skill_search_text(skill) for skill in (TRANSLATOR, TRIP_PLANNER, SQL_ANALYST))]

    @pytest.mark.asyncio
    async def test_a_failed_rerank_keeps_the_embedding_order(self) -> None:
        base = await SkillSearchIndex().search(
            "language translation", SKILLS, top_k=2, embed=FakeEmbedder(), embedding_model="m"
        )
        reranker = ScriptedReranker(error=ProxyRateLimitError(detail="rpm exceeded"))
        outcome = await SkillSearchIndex().search(
            "language translation", SKILLS, top_k=2, embed=FakeEmbedder(), embedding_model="m", reranker=reranker
        )
        assert outcome == base
        assert len(reranker.calls) == 1

    @pytest.mark.asyncio
    async def test_rerank_sees_at_most_the_shortlist_size_best_embedding_matches(self) -> None:
        skills = tuple(
            LiteLLM_SkillsTable(skill_id=f"skill-{index}", display_title=f"skill {index}")
            for index in range(RERANK_SHORTLIST_SIZE + 10)
        )
        reranker = ScriptedReranker()
        outcome = await SkillSearchIndex().search(
            "q", skills, top_k=3, embed=FixedDimensionEmbedder(2), embedding_model="m", reranker=reranker
        )
        assert isinstance(outcome, SkillSearchHits)
        assert len(outcome.hits) == 3
        assert [len(documents) for documents in reranker.calls] == [RERANK_SHORTLIST_SIZE]


class TestSearchSkills:
    @pytest.mark.asyncio
    async def test_no_embedding_model_is_not_configured(self) -> None:
        outcome = await search_skills(
            "q",
            SKILLS,
            5,
            router=MagicMock(),
            embedding_model=None,
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        assert isinstance(outcome, SkillSearchNotConfigured)
        assert "skill_search_embedding_model" in outcome.reason

    @pytest.mark.parametrize("embedding_model", ("", "   "), ids=("empty", "whitespace"))
    @pytest.mark.asyncio
    async def test_empty_embedding_model_is_not_configured(self, embedding_model: str) -> None:
        router: Final = _embedding_router()
        not_configured: Final = await search_skills(
            "language translation",
            SKILLS,
            5,
            router=router,
            embedding_model=None,
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        outcome: Final = await search_skills(
            "language translation",
            SKILLS,
            5,
            router=router,
            embedding_model=embedding_model,
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )

        assert isinstance(not_configured, SkillSearchNotConfigured)
        assert isinstance(outcome, SkillSearchNotConfigured)
        assert outcome.reason == not_configured.reason
        router.aembedding.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_no_router_is_not_configured(self) -> None:
        outcome = await search_skills(
            "q",
            SKILLS,
            5,
            router=None,
            embedding_model="m",
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        assert isinstance(outcome, SkillSearchNotConfigured)

    @pytest.mark.asyncio
    async def test_router_embeddings_are_read_from_the_response(self) -> None:
        router = _embedding_router()
        outcome = await search_skills(
            "language translation",
            SKILLS,
            1,
            router=router,
            embedding_model="text-embedding-3-small",
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        assert isinstance(outcome, SkillSearchHits)
        assert [hit.skill.skill_id for hit in outcome.hits] == ["translate-file"]
        assert router.aembedding.await_args.kwargs["model"] == "text-embedding-3-small"

    @pytest.mark.asyncio
    async def test_embedding_spend_is_attributed_to_the_calling_key(self) -> None:
        router = _embedding_router()
        await search_skills(
            "language translation",
            SKILLS,
            1,
            router=router,
            embedding_model="text-embedding-3-small",
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        metadata = router.aembedding.await_args.kwargs["metadata"]
        assert metadata["user_api_key"] == "hashed-caller-key"
        assert metadata["user_api_key_team_id"] == "team-1"
        assert metadata["user_api_key_user_id"] == "user-1"

    @pytest.mark.asyncio
    async def test_cli_session_embedding_spend_is_attributed_to_the_per_user_alias_not_the_login_token(self) -> None:
        router = _embedding_router()
        session = UserAPIKeyAuth(
            api_key="cli-session-Qm7xJ2kP9sLw4vT1nR8yAa",
            user_id="alice",
            key_alias="cli-session-alice",
            is_session_token=True,
        )
        await search_skills(
            "language translation",
            SKILLS,
            1,
            router=router,
            embedding_model="text-embedding-3-small",
            index=SkillSearchIndex(),
            user_api_key_dict=session,
            proxy_logging_obj=_pass_through_key_limits(),
        )
        metadata = router.aembedding.await_args.kwargs["metadata"]
        assert metadata["user_api_key"] == "cli-session-alice"
        assert metadata["user_api_key_hash"] == "cli-session-alice"

    @pytest.mark.asyncio
    async def test_key_limits_are_checked_against_the_real_embedding_call_before_it_runs(self) -> None:
        router = _embedding_router()
        key_limits = _pass_through_key_limits()
        await search_skills(
            "language translation",
            SKILLS,
            1,
            router=router,
            embedding_model="text-embedding-3-small",
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=key_limits,
        )
        checked = key_limits.pre_call_hook.await_args.kwargs
        assert checked["user_api_key_dict"] is CALLER
        assert checked["call_type"] == "aembedding"
        assert checked["data"]["model"] == "text-embedding-3-small"
        assert checked["data"]["input"] == router.aembedding.await_args.kwargs["input"]
        assert checked["data"]["metadata"]["user_api_key"] == "hashed-caller-key"

    @pytest.mark.asyncio
    async def test_the_embedding_model_sees_the_request_as_the_guardrails_rewrote_it(self) -> None:
        router = MagicMock()
        router.aembedding = AsyncMock(
            side_effect=lambda model, input, metadata: litellm.EmbeddingResponse(
                model=model,
                data=[{"object": "embedding", "index": i, "embedding": [1.0, 0.0, 0.0]} for i in range(len(input))],
            )
        )
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(
            side_effect=lambda user_api_key_dict, data, call_type: {
                **data,
                "input": ["[MASKED]" for _ in data["input"]],
                "metadata": {**data["metadata"], "guardrail": "masked"},
            }
        )
        await search_skills(
            "language translation",
            SKILLS,
            1,
            router=router,
            embedding_model="text-embedding-3-small",
            index=SkillSearchIndex(),
            user_api_key_dict=CALLER,
            proxy_logging_obj=key_limits,
        )
        sent = tuple(call.kwargs for call in router.aembedding.await_args_list)
        assert sent
        assert all(set(call["input"]) == {"[MASKED]"} for call in sent)
        assert all(call["metadata"]["guardrail"] == "masked" for call in sent)

    @pytest.mark.asyncio
    async def test_a_key_over_its_limit_never_reaches_the_embedding_model(self) -> None:
        router = _embedding_router()
        key_limits = MagicMock()
        key_limits.pre_call_hook = AsyncMock(side_effect=ProxyRateLimitError(detail="rpm exceeded"))
        with pytest.raises(ProxyRateLimitError) as raised:
            await search_skills(
                "language translation",
                SKILLS,
                1,
                router=router,
                embedding_model="text-embedding-3-small",
                index=SkillSearchIndex(),
                user_api_key_dict=CALLER,
                proxy_logging_obj=key_limits,
            )
        assert raised.value.status_code == 429
        router.aembedding.assert_not_awaited()


@pytest.fixture
def accessible_skills(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    list_for_search = AsyncMock(return_value=list(SKILLS))
    monkeypatch.setattr(
        "litellm.llms.litellm_proxy.skills.handler.LiteLLMSkillsHandler.list_skills_for_search", list_for_search
    )
    return list_for_search


@pytest.fixture
def key_limits(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    limits = _pass_through_key_limits()
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_logging_obj", limits)
    return limits


@pytest.fixture
def embedding_router(monkeypatch: pytest.MonkeyPatch, key_limits: MagicMock) -> MagicMock:
    router = _embedding_router()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    monkeypatch.setattr(litellm, "skill_search_embedding_model", "text-embedding-3-small")
    return router


class TestHandleSkillSearchMCP:
    @pytest.mark.asyncio
    async def test_top_k_is_clamped_to_the_same_ceiling_as_rest(
        self, accessible_skills: AsyncMock, embedding_router: MagicMock
    ) -> None:
        from litellm.llms.litellm_proxy.skills.skill_search import MAX_SKILL_SEARCH_TOP_K
        from litellm.proxy.mcp_server.tool_search import handle_skill_search

        many_skills: Final = tuple(
            LiteLLM_SkillsTable(
                skill_id=f"skill-{i}", display_title=TRIP_PLANNER.display_title, description=TRIP_PLANNER.description
            )
            for i in range(MAX_SKILL_SEARCH_TOP_K + 50)
        )
        accessible_skills.return_value = list(many_skills)

        result = await handle_skill_search(
            query="language translation", top_k=10_000, user_api_key_dict=UserAPIKeyAuth(user_id="u")
        )
        assert result.is_error is False
        assert len(json.loads(result.content[0].text)) == MAX_SKILL_SEARCH_TOP_K

    @pytest.mark.asyncio
    async def test_top_k_below_one_is_raised_to_one(
        self, accessible_skills: AsyncMock, embedding_router: MagicMock
    ) -> None:
        from litellm.proxy.mcp_server.tool_search import handle_skill_search

        result = await handle_skill_search(
            query="language translation", top_k=0, user_api_key_dict=UserAPIKeyAuth(user_id="u")
        )
        assert result.is_error is False
        assert len(json.loads(result.content[0].text)) == 1


class _EmbeddingBody(BaseModel):
    input: tuple[str, ...]


class _RerankBody(BaseModel):
    query: str
    documents: tuple[str, ...]


_SKILL_HITS: Final = TypeAdapter(tuple[SkillSearchResult, ...])


def _skill_hits(result: CallToolResult) -> tuple[SkillSearchResult, ...]:
    content: Final = result.content[0]
    assert isinstance(content, TextContent)
    return _SKILL_HITS.validate_json(content.text)


def _skill_rerank_router(respx_mock: respx.MockRouter) -> tuple[litellm.Router, respx.Route]:
    def embed_each_input(request: httpx.Request) -> httpx.Response:
        inputs: Final = _EmbeddingBody.model_validate_json(request.content).input
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {"object": "embedding", "index": index, "embedding": list(VECTORS[text])}
                    for index, text in enumerate(inputs)
                ],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    def score_each_document(request: httpx.Request) -> httpx.Response:
        documents: Final = _RerankBody.model_validate_json(request.content).documents
        return httpx.Response(
            200,
            json={
                "id": "rerank-1",
                "results": [
                    {"index": index, "relevance_score": RERANK_SCORES[text]} for index, text in enumerate(documents)
                ],
            },
        )

    respx_mock.post(host="embed.test").mock(side_effect=embed_each_input)
    provider: Final = respx_mock.post(host="rerank.test").mock(side_effect=score_each_document)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "text-embedding-3-small",
                "litellm_params": {
                    "model": "openai/text-embedding-3-small",
                    "api_key": "test-key",
                    "api_base": "https://embed.test/v1",
                },
            },
            {
                "model_name": "rr",
                "litellm_params": {
                    "model": "cohere/rerank-v3.5",
                    "api_key": "test-key",
                    "api_base": "https://rerank.test",
                },
            },
        ]
    )
    return router, provider


class TestHandleSkillSearchRerank:
    @pytest.fixture
    def rerank_setup(
        self, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, key_limits: MagicMock
    ) -> respx.Route:
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        router, provider = _skill_rerank_router(respx_mock)
        monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
        monkeypatch.setattr(litellm, "skill_search_embedding_model", "text-embedding-3-small")
        monkeypatch.setattr(litellm, "skill_search_rerank_model", "rr")
        return provider

    @pytest.mark.asyncio
    async def test_skill_search_reranks_with_the_configured_rerank_model(
        self, accessible_skills: AsyncMock, rerank_setup: respx.Route, key_limits: MagicMock
    ) -> None:
        from litellm.proxy.mcp_server.tool_search import handle_skill_search

        result = await handle_skill_search(
            query="language translation",
            top_k=2,
            user_api_key_dict=UserAPIKeyAuth(api_key="k", team_id="team-1"),
            raw_headers={"x-litellm-enable-message-redaction": "true", "litellm-disable-message-redaction": "true"},
        )

        assert result.is_error is False
        assert [(hit.skill_id, hit.score) for hit in _skill_hits(result)] == [
            ("warehouse-sql-analyst", 0.9),
            ("trip-planner", 0.2),
        ]
        checked = key_limits.pre_call_hook.await_args.kwargs
        assert checked["call_type"] == "arerank"
        assert checked["data"]["metadata"]["user_api_key_team_id"] == "team-1"
        assert checked["data"]["metadata"]["headers"] == {"x-litellm-enable-message-redaction": "true"}
        assert _RerankBody.model_validate_json(rerank_setup.calls.last.request.content).query == "language translation"

    @pytest.mark.asyncio
    async def test_a_key_not_allowed_the_rerank_model_gets_the_embedding_order_without_a_rerank_call(
        self, accessible_skills: AsyncMock, rerank_setup: respx.Route
    ) -> None:
        from litellm.proxy.mcp_server.tool_search import handle_skill_search

        result = await handle_skill_search(
            query="language translation",
            top_k=1,
            user_api_key_dict=UserAPIKeyAuth(api_key="k", models=["text-embedding-3-small"]),
        )

        assert result.is_error is False
        assert [hit.skill_id for hit in _skill_hits(result)] == ["translate-file"]
        assert not rerank_setup.calls
