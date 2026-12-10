"""The `wait_async_task` tool: block on an async subagent's next update.

The other async-subagent tools return immediately; this one polls a task's run
and thread until it finishes, fails, or asks a human for input — then returns
exactly what `check_async_task` returns and records the outcome in `async_tasks`
the same way. Useful when the parent has nothing else to do and wants the
subagent's result in the same turn (e.g. long campaigns behind a supervisor).

The tool lives in its own module (rather than inside `async_subagents.py`) to
keep this fork's diff against that fast-moving file minimal: the only change
there is the wiring in `_build_async_subagent_tools`.
"""

import asyncio
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import StructuredTool
from langgraph.types import Command
from langgraph_sdk.schema import Run, Thread
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from deepagents.middleware.async_subagents import _ClientCache

_WAITING_STATUSES = ("pending", "running")
"""Task statuses that can still change, so waiting continues."""

_POLL_SECONDS = 5.0
"""How long to sleep between status checks while a task is still running."""


class WaitAsyncTaskSchema(BaseModel):
    """Input schema for the `wait_async_task` tool."""

    task_id: str = Field(description="The exact task_id string returned by start_async_task. Pass it verbatim.")
    timeout_secs: int = Field(
        default=1800,
        ge=1,
        description=(
            "How long to wait at most, in seconds. Pass at least the task's expected remaining "
            "duration; if the timeout expires while the task is still running, its current status "
            "is returned and you can call this tool again to keep waiting."
        ),
    )


def _wait_loop(
    observe: Callable[[], tuple[Run, Thread | None]],
    to_result: Callable[[Run, Thread | None], dict[str, Any]],
    sleep: Callable[[float], Any],
    timeout_secs: int,
) -> tuple[dict[str, Any] | str, str | None]:
    """Poll `observe` until `to_result` reports an outcome or the timeout expires.

    Returns the check result with the run it came from, or an error string with
    no run when the task can't be read.
    """
    deadline = time.monotonic() + timeout_secs
    while True:
        try:
            run, thread = observe()
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            return f"Failed to get run status: {e}", None
        result = to_result(run, thread)
        if result["status"] not in _WAITING_STATUSES or time.monotonic() >= deadline:
            return result, run["run_id"]
        sleep(_POLL_SECONDS)


async def _await_wait_loop(
    observe: Callable[[], Any],
    to_result: Callable[[Run, Thread | None], dict[str, Any]],
    timeout_secs: int,
) -> tuple[dict[str, Any] | str, str | None]:
    """Async version of `_wait_loop`."""
    deadline = time.monotonic() + timeout_secs
    while True:
        try:
            run, thread = await observe()
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            return f"Failed to get run status: {e}", None
        result = to_result(run, thread)
        if result["status"] not in _WAITING_STATUSES or time.monotonic() >= deadline:
            return result, run["run_id"]
        await asyncio.sleep(_POLL_SECONDS)


def _build_wait_tool(clients: "_ClientCache") -> StructuredTool:
    """Build the `wait_async_task` tool (see the module docstring)."""
    # Deferred to build time: this module is imported by async_subagents, whose
    # check internals the tool reuses.
    from deepagents.middleware.async_subagents import (  # noqa: PLC0415  # deferred: async_subagents imports this module
        _aobserve,
        _build_check_command,
        _build_check_result,
        _keep_cancelled,
        _observe,
        _resolve_tracked_task,
    )

    def wait_async_task(
        task_id: str,
        timeout_secs: int = 1800,
        *,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked
        result, run_id = _wait_loop(
            lambda: _observe(clients.get_sync(tracked["agent_name"]), tracked),
            lambda run, thread: _keep_cancelled(tracked, _build_check_result(run, tracked["thread_id"], thread)),
            time.sleep,
            timeout_secs,
        )
        if run_id is None:
            return str(result)
        return _build_check_command(result, tracked, run_id, runtime.tool_call_id)

    async def await_async_task(
        task_id: str,
        timeout_secs: int = 1800,
        *,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked

        async def observe() -> tuple[Run, Thread | None]:
            return await _aobserve(clients.get_async(tracked["agent_name"]), tracked)

        result, run_id = await _await_wait_loop(
            observe,
            lambda run, thread: _keep_cancelled(tracked, _build_check_result(run, tracked["thread_id"], thread)),
            timeout_secs,
        )
        if run_id is None:
            return str(result)
        return _build_check_command(result, tracked, run_id, runtime.tool_call_id)

    return StructuredTool.from_function(
        name="wait_async_task",
        func=wait_async_task,
        coroutine=await_async_task,
        description=(
            "Block until an async subagent task has its next update — the final report, an error, "
            "or a request for human input — then return the same result `check_async_task` would. "
            "Pass `timeout_secs` at least the task's expected remaining duration; if it expires while "
            "the task is still running, the task's current status is returned and you can call this "
            "tool again to keep waiting. Waiting holds your turn, so use it when you have nothing "
            "else to do; use `check_async_task` for a quick status peek."
        ),
        infer_schema=False,
        args_schema=WaitAsyncTaskSchema,
    )
