"""Smoke-check the real MCP server over stdio against the local PostgreSQL demo DB.

Requires the database container to be running (``docker compose up -d db``).
No AI provider key is needed.

    python -m scripts.smoke_mcp
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

if __package__ in (None, ""):  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import PROJECT_ROOT, get_settings  # noqa: E402
from app.mcp_client import MCPToolUnavailable, StdioMCPClient  # noqa: E402
from app.schemas import LeaveBalancePayload, parse_leave_payload  # noqa: E402


def _fail(message: str) -> int:
    print(f"FAIL: {message}", file=sys.stderr)
    return 1


async def run() -> int:
    settings = get_settings()
    client = StdioMCPClient(
        command=[sys.executable, "-m", "app.mcp_server"],
        cwd=str(PROJECT_ROOT),
        env={
            "MCP_DATABASE_URL": settings.mcp_database_url,
            "PYTHONPATH": str(PROJECT_ROOT),
        },
        timeout_seconds=settings.mcp_timeout_seconds,
    )
    failures = 0

    try:
        raw = await client.get_leave_balance("E102")
    except MCPToolUnavailable as exc:
        return _fail(
            f"MCP tool unreachable ({exc.code}). Is PostgreSQL running on the configured "
            "port and was db/init.sql applied? Try: docker compose up -d db"
        )

    payload = parse_leave_payload(raw)
    if not payload.found or payload.balances is None:
        return _fail("E102 was not found in the seeded leave data")
    balances = payload.balances
    checks = {
        "employee_id": payload.employee_id == "E102",
        "as_of": payload.as_of == "2026-12-01",
        "annual remaining 13.5": abs((balances["annual"].entitlement_days - balances["annual"].used_days) - 13.5) < 1e-9,
        "sick remaining 8.0": abs((balances["sick"].entitlement_days - balances["sick"].used_days) - 8.0) < 1e-9,
        "casual remaining 4.0": abs((balances["casual"].entitlement_days - balances["casual"].used_days) - 4.0) < 1e-9,
        "narrow payload (no name/email/phone columns)": "full_name" not in raw
        and "work_email" not in raw
        and "personal_phone" not in raw,
        "offer of shared HR contact present in raw tool payload": isinstance(
            raw.get("hr_shared_contact"), dict
        )
        and bool(raw["hr_shared_contact"].get("email")),
    }
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}: E102 {name}")
        failures += 0 if ok else 1
    print(
        "E102 summary: as_of="
        f"{payload.as_of} annual={balances['annual'].entitlement_days - balances['annual'].used_days} "
        f"sick={balances['sick'].entitlement_days - balances['sick'].used_days} "
        f"casual={balances['casual'].entitlement_days - balances['casual'].used_days}"
    )

    # Missing, inactive and no-balance employees must get a safe found=false answer.
    for employee_id, label in (
        ("E999", "unknown employee"),
        ("E110", "inactive employee"),
        ("E111", "active employee without a leave record"),
    ):
        try:
            raw = await client.get_leave_balance(employee_id)
            result: LeaveBalancePayload = parse_leave_payload(raw)
            ok = result.found is False and "balances" not in raw
            print(f"{'PASS' if ok else 'FAIL'}: {employee_id} ({label}) -> found=false, no balance data")
            failures += 0 if ok else 1
        except Exception as exc:
            print(f"FAIL: {employee_id} ({label}) -> {type(exc).__name__}")
            failures += 1

    # Client-side allowlist and argument validation.
    for name, call in (
        ("disallowed tool name rejected", lambda: client.call_tool("run_sql", {"sql": "select 1"})),
        ("invalid employee id rejected before spawning", lambda: client.get_leave_balance("E102; DROP TABLE employees")),
    ):
        try:
            await call()
            print(f"FAIL: {name}")
            failures += 1
        except ValueError:
            print(f"PASS: {name}")
        except Exception as exc:
            print(f"FAIL: {name} -> {type(exc).__name__}")
            failures += 1

    print("MCP smoke:", "PASS" if failures == 0 else f"{failures} failure(s)")
    return 0 if failures == 0 else 1


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    raise SystemExit(main())
