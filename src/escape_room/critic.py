"""Critic agent: strategic review of one proposal, given the Validator's report."""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from escape_room.contracts import CriticReview
from escape_room.llm import BudgetedLLM, ChatRequest, Completion
from escape_room.prompts import AgentContext, PromptBook
from escape_room.validator import ValidationReport, extract_json_object

# The reason comes first so the model argues before it decides (format-restriction studies: reasoning before
# the verdict degrades less than a bare verdict).
CRITIC_PREFILL = '{"reason": "'


@dataclass(frozen=True)
class CriticVerdict:
    review: CriticReview
    completion: Completion
    parse_error: str | None  # set when the reply was not a valid review; the review is then a rejection


class Critic:
    def __init__(self, llm: BudgetedLLM, prompts: PromptBook, max_new_tokens: int) -> None:
        self._llm = llm
        self._prompts = prompts
        self._max_new_tokens = max_new_tokens

    def review(
        self, ctx: AgentContext, proposal: str, validation: ValidationReport, seed: int
    ) -> CriticVerdict:
        request = ChatRequest(
            system=self._prompts.critic_system,
            user=self._prompts.critic_user(ctx, proposal, validation),
            max_new_tokens=self._max_new_tokens,
            seed=seed,
            prefill=CRITIC_PREFILL,
        )
        completion = self._llm.complete(request, role="critic")
        payload, error = extract_json_object(completion.text)
        if payload is not None:
            try:
                return CriticVerdict(CriticReview.model_validate(payload).normalised(), completion, None)
            except ValidationError as exc:
                error = f"critic JSON does not match the contract: {exc.errors(include_url=False)[0]['msg']}"
        # Conservative: an unreadable review cannot approve anything.
        rejection = CriticReview(
            issue="critic reply unreadable", reason=error or "", suggestion="", approved=False
        )
        return CriticVerdict(rejection, completion, error)
