"""The six business rules as plain Python.

Used by tools/validate_golden.py to cross-check YOUR golden labels, and as a rules-as-code baseline
to compare the LLM validator against. The ASSUMPTION comments mark places where I had to interpret
your rule - change them to match your real process.
"""
from .common import Category, Priority, TicketType


def expected_route(ticket, triage) -> str:
    """Return the DPS route required by the labelling conventions."""
    if triage.category != Category.OTHER and ticket.assignment_group == "Data Platform Services":
        return "data_platform_services"
    return "central_assignment_team"


def check_rules(ticket, facts, triage) -> list[str]:
    v = []
    # R1: P1 must name an escalation team
    if triage.priority == Priority.P1 and not (triage.escalation_team and triage.escalation_team.strip()):
        v.append("R1")
    # R2: access requests need approver and data owner
    # ASSUMPTION: "access requests" = categories access_request and snowflake_role_access
    if triage.category in (Category.ACCESS_REQUEST, Category.SNOWFLAKE_ROLE_ACCESS) and not (facts.approver and facts.data_owner):
        v.append("R2")
    # R3: cost incidents need domain, activity, ledger
    if ticket.ticket_type == TicketType.INC and triage.category == Category.COST_QUERY \
            and not (facts.domain and facts.activity and facts.ledger):
        v.append("R3")
    # R4: production tickets cannot be closed without a change number
    # ASSUMPTION: applies to any production ticket where closure is requested
    if ticket.close_requested and (ticket.environment == "prod" or facts.environment == "prod") and not facts.change_number:
        v.append("R4")
    # R5: service account needs domain, activity, ledger
    if facts.service_account and not (facts.domain and facts.activity and facts.ledger):
        v.append("R5")
    # R6: new database/schema needs architecture guild approval
    if triage.category == Category.NEW_DATABASE_SCHEMA and facts.architecture_guild_approval != "yes":
        v.append("R6")
    return v
