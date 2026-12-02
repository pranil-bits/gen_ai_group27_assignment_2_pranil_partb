"""Prompt 3 - validator: checks the six business rules."""
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import RuleId, TicketInput
from .extraction import ExtractedFacts
from .triage import TriageResult


class ValidatorInput(BaseModel):
    ticket: TicketInput
    facts: ExtractedFacts
    triage: TriageResult


class RuleCheck(BaseModel):
    model_config = ConfigDict(extra="forbid")
    violations: list[RuleId] = Field(default_factory=list)
    overall: str = Field(pattern=r"^(pass|fail)$")
    missing_info: list[str] = Field(default_factory=list, max_length=8)
    explanation: str = Field(min_length=20, max_length=400)

    @model_validator(mode="after")
    def overall_matches_violations(self):
        if len(set(self.violations)) != len(self.violations):
            raise ValueError("violations must not repeat a rule id")
        if bool(self.violations) != (self.overall == "fail"):
            raise ValueError("overall must be 'fail' exactly when violations is non-empty")
        return self
