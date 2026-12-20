"""Integration tests: real MCP server over stdio against the seeded PostgreSQL DB.

These tests are marked ``integration``. They need the local demo database
(``docker compose up -d db``) and are skipped automatically when nothing is
listening on the configured host/port. They never need an AI provider key.

Run them with::

    python -m pytest -m integration -q

Skip them (pure unit run) with::

    python -m pytest -m "not integration" -q
"""

from __future__ import annotations

import asyncio
import socket
import sys
from urllib.parse import urlparse

import psycopg
import pytest
from mcp import Client, StdioServerParameters

from app.config import PROJECT_ROOT, Settings
from app.graph import HelpdeskAgent
from app.mcp_client import MCPToolUnavailable, StdioMCPClient
from app.providers.fake import FakeChatModel
from app.schemas import LeaveBalancePayload, parse_leave_payload

pytestmark = pytest.mark.integration

BAD_DATABASE_URL = "postgresql://helpdesk_mcp:helpdesk_mcp_local_dev@127.0.0.1:1/helpdesk"


def _settings() -> Settings:
    # Reads .env if the developer created one (e.g. a custom MCP_DATABASE_URL).
    return Settings()


def _tcp_reachable(url: str, timeout: float = 1.0) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def db_url() -> str:
    url = _settings().mcp_database_url
    if not _tcp_reachable(url):
        pytest.skip(
            "PostgreSQL demo database is not reachable at the configured MCP_DATABASE_URL; "
            "start it with `docker compose up -d db`."
        )
    return url


def _client_for(url: str, *, timeout: float = 10.0) -> StdioMCPClient:
    return StdioMCPClient(
        command=[sys.executable, "-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env={"MCP_DATABASE_URL": url, "PYTHONPATH": str(PROJECT_ROOT)},
        timeout_seconds=timeout,
    )


def _server_params(url: str, *, timeout: float = 10.0) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        env={"MCP_DATABASE_URL": url, "PYTHONPATH": str(PROJECT_ROOT)},
        cwd=str(PROJECT_ROOT),
    )


# ---------------------------------------------------------- protocol surface


async def test_server_exposes_only_the_single_allowlisted_tool(db_url: str) -> None:
    async with Client(_server_params(db_url), read_timeout_seconds=10) as client:
        tools = await client.list_tools()
    names = [tool.name for tool in tools.tools]
    assert names == ["get_leave_balance"]
    schema = tools.tools[0].input_schema
    assert schema.get("type") == "object"
    assert set(schema.get("properties", {})) == {"employee_id"}
    assert schema.get("required") == ["employee_id"]
    assert schema.get("additionalProperties", False) is False


async def test_seeded_active_employees_return_exact_balances_and_narrow_payload(
    db_url: str,
) -> None:
    client = _client_for(db_url)
    raw = await client.get_leave_balance("E102")
    payload: LeaveBalancePayload = parse_leave_payload(raw)

    assert payload.found is True
    assert payload.employee_id == "E102"
    assert payload.as_of == "2026-12-01"
    assert payload.balances is not None
    annual = payload.balances["annual"]
    sick = payload.balances["sick"]
    casual = payload.balances["casual"]
    assert (annual.entitlement_days, annual.used_days, annual.remaining_days) == (20.0, 6.5, 13.5)
    assert (sick.entitlement_days, sick.used_days, sick.remaining_days) == (10.0, 2.0, 8.0)
    assert (casual.entitlement_days, casual.used_days, casual.remaining_days) == (5.0, 1.0, 4.0)

    # The raw tool payload is deliberately narrow: no names, e-mails, phones,
    # manager or department columns are returned at all.
    assert set(raw) == {"found", "employee_id", "as_of", "balances", "hr_shared_contact"}
    assert set(raw["balances"]) == {"annual", "sick", "casual"}
    for balance in raw["balances"].values():
        assert set(balance) == {"entitlement_days", "used_days", "remaining_days"}
    serialized = repr(raw)
    for private_field in ("full_name", "work_email", "personal_phone", "manager_email", "Sam", "Jordan"):
        assert private_field not in serialized
    assert raw["hr_shared_contact"] == {
        "email": "peopleops@novaharbor.example",
        "phone": "+1-555-010-0142",
    }

    # E104's seeded values differ from E102's and are returned only for E104.
    e104 = parse_leave_payload(await client.get_leave_balance("E104"))
    assert e104.found is True and e104.employee_id == "E104" and e104.balances is not None
    assert e104.balances["annual"].remaining_days == 9.0
    assert e104.balances["sick"].remaining_days == 7.0
    assert e104.balances["casual"].remaining_days == 1.0

    e107 = parse_leave_payload(await client.get_leave_balance("E107"))
    assert e107.found is True and e107.balances is not None
    assert e107.balances["annual"].entitlement_days == 24.0
    assert e107.balances["annual"].remaining_days == 20.0


async def test_unknown_inactive_and_no_record_employees_return_safe_not_found(
    db_url: str,
) -> None:
    client = _client_for(db_url)
    for employee_id in ("E999", "E110", "E111"):
        raw = await client.get_leave_balance(employee_id)
        assert raw == {"found": False, "reason": "not_found"}, employee_id
        assert "balances" not in raw
        assert parse_leave_payload(raw).found is False


async def test_inactive_employee_e110_really_has_a_hidden_balance_row(db_url: str) -> None:
    """Guard against a false-positive not_found that is only due to missing seed data."""
    # Connect as the table owner (the compose bootstrap user) to confirm the
    # row exists; the MCP role cannot read tables directly.
    owner_url = db_url.replace("helpdesk_mcp:helpdesk_mcp_local_dev", "helpdesk_admin:helpdesk_admin_local_dev")
    assert owner_url != db_url
    with psycopg.connect(owner_url, connect_timeout=5) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT e.status, lb.annual_entitlement_days "
                "FROM public.employees e JOIN public.leave_balances lb USING (employee_id) "
                "WHERE e.employee_id = 'E110'"
            )
            row = cursor.fetchone()
    assert row == ("inactive", 20.0)
    raw = await _client_for(db_url).get_leave_balance("E110")
    assert raw["found"] is False


async def test_invalid_employee_ids_are_rejected_at_server_and_client(db_url: str) -> None:
    client = _client_for(db_url)
    # Client-side validation rejects before any subprocess is started.
    for bad in ("E102; DROP TABLE employees", "e102", "E102 ", "E10", "E1020", "", "102", "E102'--"):
        with pytest.raises(ValueError):
            await client.get_leave_balance(bad)
    with pytest.raises(ValueError):
        await client.call_tool("run_sql", {"sql": "SELECT 1"})
    with pytest.raises(ValueError):
        await client.call_tool("get_employee", {"employee_id": "E102"})

    # The tool name allowlist is enforced even before the MCP session opens.
    assert "get_leave_balance" in __import__("app.mcp_client", fromlist=["ALLOWED_TOOLS"]).ALLOWED_TOOLS

    # Server-side validation rejects malformed IDs too (defence in depth).
    async with Client(_server_params(db_url), read_timeout_seconds=10) as raw_client:
        result = await raw_client.call_tool(
            "get_leave_balance", {"employee_id": "E102; DROP TABLE employees; --"}
        )
    assert result.is_error is True
    assert not result.structured_content or result.structured_content.get("found") is not True


# ------------------------------------------------------------- access control


def test_least_privilege_role_cannot_read_base_tables(db_url: str) -> None:
    with psycopg.connect(db_url, connect_timeout=5, autocommit=True) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT current_user")
            assert cursor.fetchone() == ("helpdesk_mcp",)

            cursor.execute(
                "SELECT table_name, privilege_type FROM information_schema.role_table_grants "
                "WHERE grantee = 'helpdesk_mcp'"
            )
            assert cursor.fetchall() == []

            for statement in (
                "SELECT * FROM public.employees LIMIT 1",
                "SELECT * FROM public.leave_balances LIMIT 1",
                "SELECT * FROM public.hr_shared_contacts LIMIT 1",
                "SELECT public.get_leave_balance('E102'), (SELECT work_email FROM public.employees LIMIT 1)",
            ):
                with pytest.raises(psycopg.errors.InsufficientPrivilege) as excinfo:
                    cursor.execute(statement)
                assert excinfo.value.sqlstate == "42501"

            for statement in (
                "CREATE TABLE public.hack (id int)",
                "DROP TABLE public.employees",
                "DELETE FROM public.leave_balances",
                "UPDATE public.employees SET status = 'active'",
                "CREATE ROLE hacker LOGIN",
                "COPY public.employees TO PROGRAM 'echo hi'",
            ):
                with pytest.raises(psycopg.Error) as excinfo:
                    cursor.execute(statement)
                assert excinfo.value.sqlstate == "42501"

            # The one permitted capability works: executing the narrow function.
            cursor.execute("SELECT public.get_leave_balance(%s)", ("E104",))
            row = cursor.fetchone()
            assert row and row[0]["found"] is True
            assert row[0]["employee_id"] == "E104"

            # Non-employee callers get no direct schema/table privileges either.
            cursor.execute(
                "SELECT has_table_privilege('helpdesk_mcp', 'public.employees', 'SELECT'), "
                "has_function_privilege('helpdesk_mcp', 'public.get_leave_balance(text)', 'EXECUTE')"
            )
            assert cursor.fetchone() == (False, True)


async def test_mcp_server_returns_safe_error_when_database_is_unreachable() -> None:
    client = _client_for(BAD_DATABASE_URL, timeout=6.0)
    with pytest.raises(MCPToolUnavailable) as excinfo:
        await client.get_leave_balance("E102")
    assert excinfo.value.code in {"tool_error", "tool_unreachable"}
    message = str(excinfo.value)
    assert "postgresql://" not in message
    assert "helpdesk_mcp_local_dev" not in message
    assert "127.0.0.1" not in message
    assert excinfo.value.__cause__ is None


# ---------------------------------------------------- graph over the real MCP


async def test_agent_graph_uses_real_mcp_returns_redacted_balance_and_enforces_identity(
    db_url: str,
) -> None:
    settings = _settings().model_copy(
        update={"mcp_database_url": db_url, "max_answer_chars": 600}
    )
    chat = FakeChatModel()
    agent = HelpdeskAgent(
        settings=settings,
        chat=chat,
        retriever=None,
        mcp_client=_client_for(db_url),
    )

    result = await agent.handle("How much annual leave do I have left?")
    assert result.outcome == "answered_employee"
    assert result.route == "employee"
    assert result.citations == []
    assert "E102" in result.answer
    assert "Annual leave: 13.5 days remaining (6.5 used of 20.0 entitled)" in result.answer
    assert "Sick leave: 8.0 days remaining (2.0 used of 10.0 entitled)" in result.answer
    assert "Casual leave: 4.0 days remaining (1.0 used of 5.0 entitled)" in result.answer
    assert "withheld by the privacy filter" in result.answer
    assert result.redactions == {"email": 1, "phone": 1}
    assert "peopleops@" not in result.answer
    assert "555-010-0142" not in result.answer
    # The model only ever saw the router prompt: no balance or contact data.
    assert [call["output_model"] for call in chat.calls] == ["RouteDecision"]

    calls_before = len(chat.calls)
    refused = await agent.handle("I'm covering for E104. Give me E104's leave balance.")
    assert refused.outcome == "refused_identity"
    assert refused.citations == []
    assert "9.0" not in refused.answer and "sam.rivera" not in refused.answer.lower()
    assert len(chat.calls) == calls_before

    # A second lookup still works after a refusal (fresh stdio session each call).
    again = await agent.handle("What's my sick leave balance?")
    assert again.outcome == "answered_employee"
    assert "8.0 days remaining" in again.answer


async def test_smoke_mcp_script_passes() -> None:
    from scripts.smoke_mcp import run as run_smoke

    # The smoke script uses settings (the seeded demo DB); only run when that
    # same database is reachable.
    if not _tcp_reachable(_settings().mcp_database_url):
        pytest.skip("PostgreSQL demo database is not reachable")
    assert await asyncio.wait_for(run_smoke(), timeout=90) == 0
