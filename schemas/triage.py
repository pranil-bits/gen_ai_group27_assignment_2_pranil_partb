"""Prompt 2 - classifier: ticket + facts -> category, priority, routing, SLA."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .common import SLA_RESPONSE_HOURS, Category, Priority, Route, TicketInput
from .extraction import ExtractedFacts


class ClassifierInput(BaseModel):
    ticket: TicketInput
    facts: ExtractedFacts


class TriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    category: Category
    priority: Priority
    route: Route
    escalation_team: Optional[str] = Field(default=None, max_length=80)
    response_sla_hours: int = Field(ge=1, le=96)
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=20, max_length=400)

    # Business rule R1
    @model_validator(mode="after")
    def p1_requires_escalation_team(self):
        if self.priority == Priority.P1 and not (self.escalation_team and self.escalation_team.strip()):
            raise ValueError("R1: a P1 ticket must name an escalation_team")
        return self

    # SLA table: priority decides the response SLA
    @model_validator(mode="after")
    def sla_matches_priority(self):
        expected = SLA_RESPONSE_HOURS[self.priority]
        if self.response_sla_hours != expected:
            raise ValueError(f"SLA: {self.priority.value} requires response_sla_hours={expected}, got {self.response_sla_hours}")
        return self
