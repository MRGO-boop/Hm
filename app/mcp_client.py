"""Stdio MCP client used by the agent's employee-lookup node.

* Tool allowlist: only ``get_leave_balance`` can be called.
* Argument validation: employee IDs must match ``^E\\d{3}$`` before a subprocess
  is started.
* Error containment: connection, protocol, timeout and tool errors become
  :class:`MCPToolUnavailable` with a short code. No database URL, stderr or
  vendor error text is exposed to callers or logs.
* Each call opens a short-lived stdio session (one subprocess) and tears it
  down afterwards. The child process only receives an allowlisted environment
  (``MCP_DATABASE_URL`` plus ``PYTHONPATH`` for module resolution).
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Protocol

from mcp import Client, StdioServerParameters

ALLOWED_TOOLS: frozenset[str] = frozenset({"get_leave_balance"})
_EMPLOYEE_ID_RE = re.compile(r"^E\d{3}$")


class MCPToolUnavailable(RuntimeError):
    """The MCP tool could not be reached or returned an error. Message is a safe code."""

    def __init__(self, code: str = "tool_unavailable") -> None:
        super().__init__(code)
        self.code = code


class LeaveToolClient(Protocol):
    async def get_leave_balance(self, employee_id: str) -> dict[str, Any]: ...


def _parse_text_content(result: Any) -> Any:
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
    return None


def _extract_payload(result: Any) -> dict[str, Any]:
    data = getattr(result, "structured_content", None)
    if data is None:
        data = _parse_text_content(result)
    if not isinstance(data, dict):
        raise MCPToolUnavailable("unexpected_tool_response")
    # MCP SDK structured output may wrap non-object results under "result";
    # this server returns an object, but unwrap defensively if needed.
    if "found" not in data and set(data.keys()) == {"result"} and isinstance(data["result"], dict):
        data = data["result"]
    return data


class StdioMCPClient:
    """Real MCP client speaking to ``python -m app.mcp_server`` over stdio."""

    def __init__(
        self,
        *,
        command: list[str],
        cwd: str,
        env: dict[str, str],
        timeout_seconds: float = 10.0,
    ) -> None:
        if not command:
            raise ValueError("command must not be empty")
        self._command = list(command)
        self._cwd = cwd
        self._env = dict(env)
        self._timeout = float(timeout_seconds)

    def _server_parameters(self) -> StdioServerParameters:
        return StdioServerParameters(
            command=self._command[0],
            args=self._command[1:],
            env=dict(self._env),
            cwd=self._cwd,
        )

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in ALLOWED_TOOLS:
            raise ValueError(f"tool not allowed: {name}")
        params = self._server_parameters()
        try:
            async with asyncio.timeout(self._timeout + 2.0):
                async with Client(params, read_timeout_seconds=self._timeout) as client:
                    result = await client.call_tool(
                        name, arguments, read_timeout_seconds=self._timeout
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            # Deliberately drop the original exception: it may contain the
            # database URL or child-process details.
            raise MCPToolUnavailable("tool_unreachable") from None

        if getattr(result, "is_error", False):
            raise MCPToolUnavailable("tool_error")
        return _extract_payload(result)

    async def get_leave_balance(self, employee_id: str) -> dict[str, Any]:
        if not isinstance(employee_id, str) or not _EMPLOYEE_ID_RE.fullmatch(employee_id):
            raise ValueError("invalid employee_id")
        return await self.call_tool("get_leave_balance", {"employee_id": employee_id})
