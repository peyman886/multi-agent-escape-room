"""Producer agent: proposes the next action as a JSON object (it does not check its own output)."""

from __future__ import annotations

from escape_room.llm import BudgetedLLM, ChatRequest, Completion
from escape_room.prompts import AgentContext, Feedback, PromptBook

# Forces the reply to start inside the JSON object, so there is no free text before it (local models only).
PRODUCER_PREFILL = '{"action": "'


class Producer:
    def __init__(self, llm: BudgetedLLM, prompts: PromptBook, max_new_tokens: int) -> None:
        self._llm = llm
        self._prompts = prompts
        self._max_new_tokens = max_new_tokens

    def propose(self, ctx: AgentContext, feedback: Feedback | None, seed: int) -> Completion:
        """Initial proposal when ``feedback`` is None, otherwise the single revision."""
        request = ChatRequest(
            system=self._prompts.producer_system,
            user=self._prompts.producer_user(ctx, feedback),
            max_new_tokens=self._max_new_tokens,
            seed=seed,
            prefill=PRODUCER_PREFILL,
        )
        return self._llm.complete(request, role="producer")
