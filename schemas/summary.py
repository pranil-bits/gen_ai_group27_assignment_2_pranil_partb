"""Prompt 4 - summariser: hand-off note for the engineer who picks the ticket up."""
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import TicketInput
from .extraction import ExtractedFacts
from .triage import TriageResult
from .validation import RuleCheck


class SummarizerInput(BaseModel):
    ticket: TicketInput
    facts: ExtractedFacts
    triage: TriageResult
    rule_check: RuleCheck


class HandoffNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    headline: str = Field(min_length=10, max_length=120)
    summary: str = Field(min_length=40, max_length=600)
    next_steps: list[str] = Field(min_length=1, max_length=5)
    missing_info: list[str] = Field(default_factory=list, max_length=8)
    needs_followup: bool

    @model_validator(mode="after")
    def followup_requires_missing_info(self):
        if self.needs_followup and not self.missing_info:
            raise ValueError("needs_followup=true requires at least one missing_info item")
        return self
