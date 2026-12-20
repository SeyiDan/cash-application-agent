"""Which model the Pydantic AI agent talks to.

With ANTHROPIC_API_KEY set, Pydantic AI calls the Anthropic API directly. Without one,
`agent_sdk_model` runs each model turn through the Claude Agent SDK, which uses the local
Claude Code sign-in. Pydantic AI still owns the loop, the tools, validation and approvals.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from typing import Any

from pydantic_ai.messages import ModelMessage, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}
TRANSIENT = ("429", "529", "overloaded", "rate limit", "rate_limit", "timeout", "temporarily", "econnreset")


class ModelCallError(RuntimeError):
    pass


def get_model(name: str, costs: list[float] | None = None) -> Model | str:
    model_id = MODELS.get(name, name)
    return f"anthropic:{model_id}" if os.environ.get("ANTHROPIC_API_KEY") else agent_sdk_model(model_id, costs)


def render(messages: list[ModelMessage]) -> str:
    """The conversation as text. JSON-encoding each part keeps memo text from posing as a new turn."""
    lines = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                lines.append(f"TASK {json.dumps(part.content)}")
            elif isinstance(part, ToolCallPart):
                lines.append(f"YOU CHOSE {part.tool_name} {json.dumps(part.args_as_dict())}")
            elif isinstance(part, ToolReturnPart):
                lines.append(f"RESULT {part.tool_name} {json.dumps(part.model_response_str())}")
            elif isinstance(part, RetryPromptPart):
                lines.append(f"ERROR {json.dumps(part.model_response())}")
    return "\n".join(lines)


def agent_sdk_model(model_id: str, costs: list[float] | None = None, max_retries: int = 3) -> FunctionModel:
    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tools = [*info.function_tools, *info.output_tools]
        system = (
            f"{info.instructions or ''}\n\nYou work by choosing one action at a time. Answer with the name of the next action and its "
            "arguments. The program carries it out and shows you the result on your next turn.\nActions:\n"
            # Called actions, not tools: told it has tools, the model tries to call them itself and is refused.
            + "\n".join(
                json.dumps({"action": t.name, "description": t.description, "args": t.parameters_json_schema}) for t in tools
            )
        )
        schema = {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": [t.name for t in tools]}, "args": {"type": "object"}},
            "required": ["action", "args"],
            "additionalProperties": False,
        }
        data, usage = await _complete(model_id, system, render(messages), schema, max_retries, costs)
        return ModelResponse(parts=[ToolCallPart(data["action"], data["args"])], usage=usage, model_name=model_id)

    return FunctionModel(respond, model_name=model_id)


async def _complete(
    model_id: str, system: str, prompt: str, schema: dict[str, Any], max_retries: int, costs: list[float] | None
) -> tuple[dict[str, Any], RequestUsage]:
    from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, ResultMessage, ToolUseBlock, query

    options = ClaudeAgentOptions(
        model=model_id,
        system_prompt=system,
        tools=[],
        setting_sources=[],  # ignore the local user's settings, hooks and MCP servers
        strict_mcp_config=True,
        env={"ENABLE_CLAUDEAI_MCP_SERVERS": "false"},
        max_turns=3,
        output_format={"type": "json_schema", "schema": schema},
    )
    actions = schema["properties"]["action"]["enum"]
    for attempt in range(max_retries + 1):
        error = "no result"
        try:
            result, direct = None, None
            async for message in query(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage) and direct is None:
                    # Sometimes the model calls an action as if it were a real tool. The SDK refuses the call and
                    # the model may then report the tool as broken, so take the call itself as its answer.
                    direct = next(
                        ({"action": b.name, "args": b.input} for b in message.content
                         if isinstance(b, ToolUseBlock) and b.name in actions), None)
                if isinstance(message, ResultMessage):
                    result = message
            if result is not None:
                if costs is not None:
                    costs.append(result.total_cost_usd or 0.0)
                answer = direct or (None if result.is_error else result.structured_output)
                if answer is not None:
                    u = result.usage or {}
                    tokens_in = sum(
                        int(u.get(k, 0)) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
                    )
                    return answer, RequestUsage(input_tokens=tokens_in, output_tokens=int(u.get("output_tokens", 0)))
                error = f"{result.subtype}: {result.errors or result.result or 'no structured output'}"
        except Exception as exc:  # the SDK raises on CLI, sign-in and process errors
            error = f"{type(exc).__name__}: {exc}"
        transient = any(t in error.lower() for t in TRANSIENT)
        if attempt == max_retries or (not transient and attempt >= 1):
            break
        if transient:
            await asyncio.sleep(4 * 2**attempt + random.random())
    raise ModelCallError(error[:500])
