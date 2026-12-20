"""Stdio MCP server exposing one narrow, read-only tool: ``get_leave_balance``.

Run directly (``python -m app.mcp_server``) or spawned by the app's MCP client
over stdio. It connects to PostgreSQL as the least-privilege ``helpdesk_mcp``
role, which has no table privileges and can only execute the
``public.get_leave_balance(text)`` SQL function (see ``db/init.sql``).
The database URL is read from the ``MCP_DATABASE_URL`` environment variable.

Nothing is logged to stdout (stdout carries the MCP protocol); warnings go to
stderr and contain only exception class names.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
from typing import Any

import psycopg
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

_EMPLOYEE_ID_RE = re.compile(r"^E\d{3}$")
_DATABASE_ERROR = "leave_datastore_unavailable"

logger = logging.getLogger("helpdesk.mcp_server")

mcp = MCPServer(
    "nova-harbor-helpdesk",
    instructions=(
        "Read-only HR helpdesk tools for the synthetic Nova Harbor Labs demo. "
        "Only get_leave_balance is available."
    ),
    log_level=None,
)


def _database_url() -> str:
    url = os.environ.get("MCP_DATABASE_URL", "").strip()
    if not url:
        raise ToolError(_DATABASE_ERROR)
    return url


def _fetch_leave_balance(url: str, employee_id: str) -> dict[str, Any]:
    """Blocking database call, executed in a worker thread.

    psycopg's async connection refuses to run on Windows' default Proactor
    event loop, which the MCP server uses. Sync psycopg in a thread works on
    every platform and keeps the tool handler non-blocking.

    The SQL is a single parameterised SELECT of the SECURITY DEFINER function
    through the least-privilege ``helpdesk_mcp`` role, inside a read-only
    transaction with a server-side statement timeout.
    """
    with psycopg.connect(
        url,
        connect_timeout=5,
        options="-c statement_timeout=3000",
    ) as connection:
        connection.read_only = True
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT public.get_leave_balance(%s) AS result", (employee_id,)
            )
            row = cursor.fetchone()
    if not row or not isinstance(row[0], dict):
        raise ValueError("unexpected payload shape")
    return row[0]


@mcp.tool(
    name="get_leave_balance",
    description=(
        "Return the approved leave balance summary (annual, sick, casual days: "
        "entitlement, used, remaining) for one employee ID in the form E###. "
        "Returns {found: false, reason: 'not_found'} when no active leave record exists. "
        "Read-only; only the fields needed for a leave answer are returned."
    ),
)
async def get_leave_balance(employee_id: str) -> dict[str, Any]:
    """Fetch one employee's leave balance through the restricted SQL function."""
    if not isinstance(employee_id, str) or not _EMPLOYEE_ID_RE.fullmatch(employee_id):
        raise ToolError("invalid_employee_id")

    try:
        url = _database_url()
        return await asyncio.to_thread(_fetch_leave_balance, url, employee_id)
    except ToolError:
        raise
    except Exception as exc:  # connection refused, auth failure, timeout, ...
        logger.warning("leave datastore error: %s", type(exc).__name__)
        raise ToolError(_DATABASE_ERROR) from None


def main() -> None:
    logging.basicConfig(
        level=logging.WARNING,
        stream=sys.stderr,
        format="%(levelname)s %(name)s %(message)s",
    )
    mcp.run()


if __name__ == "__main__":
    main()
