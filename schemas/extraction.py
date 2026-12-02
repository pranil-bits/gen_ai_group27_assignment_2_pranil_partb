"""Prompt 1 - extractor: free-text ticket -> structured facts."""
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .common import Environment, TicketInput

_BLANKS = {"", "null", "none", "n/a", "na", "not mentioned", "unknown", "-"}
_TEXT_FIELDS = ("approver", "data_owner", "domain", "activity", "ledger", "service_account", "change_number", "error_message")


class ExtractorInput(BaseModel):
    ticket: TicketInput


class ObjectRefs(BaseModel):
    """Platform objects mentioned in the ticket (nested model)."""
    model_config = ConfigDict(extra="forbid")
    warehouses: list[str] = Field(default_factory=list, max_length=10)
    databases_schemas: list[str] = Field(default_factory=list, max_length=15)
    roles: list[str] = Field(default_factory=list, max_length=10)
    azure_resources: list[str] = Field(default_factory=list, max_length=10)


class ExtractedFacts(BaseModel):
    model_config = ConfigDict(extra="forbid")     # a hallucinated extra field is a validation failure, on purpose
    approver: Optional[str] = Field(default=None, max_length=80)
    data_owner: Optional[str] = Field(default=None, max_length=80)
    domain: Optional[str] = Field(default=None, max_length=80)
    activity: Optional[str] = Field(default=None, max_length=80)
    ledger: Optional[str] = Field(default=None, max_length=80)
    service_account: Optional[str] = Field(default=None, max_length=80)
    change_number: Optional[str] = Field(default=None, pattern=r"^CHG\d{7}$")
    architecture_guild_approval: Literal["yes", "no", "not_mentioned"] = "not_mentioned"
    environment: Environment = "unknown"
    objects: ObjectRefs = Field(default_factory=ObjectRefs)
    error_message: Optional[str] = Field(default=None, max_length=300)
    requested_action: str = Field(min_length=5, max_length=200)

    @field_validator(*_TEXT_FIELDS, mode="before")
    @classmethod
    def blank_to_none(cls, v):
        """Treat '', 'N/A', 'none' ... as 'not present'. (Documented normalisation, applied to every model equally.)"""
        if isinstance(v, str) and v.strip().lower() in _BLANKS:
            return None
        return v
