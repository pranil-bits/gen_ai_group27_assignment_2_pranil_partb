"""Shared enums, SLA table and the ServiceNow ticket model (Pydantic v2).

Business vocabulary comes from the DPS (Data Platform Services) ticket process.
Edit the enums/constants here if your real values differ - everything else reads from this file.
"""
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class TicketType(str, Enum):
    INC = "INC"      # incident
    RITM = "RITM"    # service request item


class Category(str, Enum):
    ACCESS_REQUEST = "access_request"
    WAREHOUSE_SIZING = "warehouse_sizing"
    PIPELINE_FAILURE = "pipeline_failure"
    COST_QUERY = "cost_query"
    DATA_QUALITY = "data_quality"
    NEW_DATABASE_SCHEMA = "new_database_schema"
    AZURE_BUCKET_CREATION = "azure_bucket_creation"
    SNOWFLAKE_ROLE_ACCESS = "snowflake_role_access"
    STREAMLIT_APP_MIGRATION = "streamlit_app_migration"
    OTHER = "other"          # out of scope for DPS


class Priority(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


Environment = Literal["prod", "uat", "dev", "unknown"]
Route = Literal["data_platform_services", "central_assignment_team", "other_team"]
RuleId = Literal["R1", "R2", "R3", "R4", "R5", "R6"]

# Response SLA in hours per priority (P1: 1h, P2: 4h, P3: within a day, P4: 4 days)
SLA_RESPONSE_HOURS = {Priority.P1: 1, Priority.P2: 4, Priority.P3: 24, Priority.P4: 96}

# The six business rules (text is reused in prompts and in the golden-set checker)
RULES = {
    "R1": "A P1 ticket must name an escalation team.",
    "R2": "Access requests need an approver and a data owner.",
    "R3": "Cost incidents must name domain, activity and ledger.",
    "R4": "Production tickets cannot be closed without a change number.",
    "R5": "A service account must be associated with domain, activity and ledger for chargeback.",
    "R6": "A new database or schema needs approval from the architecture guild.",
}


class Attachment(BaseModel):
    file_name: str = Field(min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=200)


class TicketInput(BaseModel):
    """A ServiceNow INC/RITM as it reaches the pipeline (synthetic or masked)."""
    number: str = Field(pattern=r"^(INC|RITM)\d{7}$")
    ticket_type: TicketType
    short_description: str = Field(min_length=5, max_length=160)
    description: str = Field(min_length=10, max_length=6000)
    requester: str = Field(min_length=2, max_length=80)
    portal_category: Optional[str] = Field(default=None, max_length=80)     # category picked in the portal (may be wrong)
    priority_set: Optional[Priority] = None                                 # priority set by the requester (may be wrong)
    assignment_group: Optional[str] = Field(default=None, max_length=80)
    affected_service: Optional[str] = Field(default=None, max_length=120)
    environment: Environment = "unknown"
    attachments: list[Attachment] = Field(default_factory=list)
    close_requested: bool = False

    @model_validator(mode="after")
    def number_matches_type(self):
        if not self.number.startswith(self.ticket_type.value):
            raise ValueError("ticket number prefix must match ticket_type (INC... or RITM...)")
        return self
