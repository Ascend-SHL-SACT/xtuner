# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 chat template.

Renders the official ``chat_template.jinja`` of DeepSeek-V4.1 for SFT. Every
assistant message ends with ``<｜end▁of▁sentence｜>`` unless it sets
``wo_eos=True``, which the official template emits itself, so the sample needs
no training-only stop suffix.

The official template's branches, rendered here:

1. ``thinking_mode`` selects the form of an assistant turn: ``"thinking"`` opens
   it with the reasoning followed by ``</think>``, ``"chat"`` opens it with
   ``</think>`` alone. When omitted it is derived from the ``thinking`` or
   ``enable_thinking`` aliases, and otherwise ``"none"`` for
   ``reasoning_effort="none"`` and ``"thinking"`` by default.
2. In ``"thinking"`` mode the sample opens with a system message stating the
   reasoning budget: ``Reasoning Effort: {budget} (range 1-100, ...)``. The
   budget comes from the effort map (``minimal``/``low`` -> 50,
   ``none``/``medium``/``high``/``xhigh`` -> 75, ``max`` -> 100) or an integer in
   ``[1, 100]``.
3. ``drop_thinking`` (default on) drops the reasoning of the assistant messages
   before the last user message: their reasoning is replaced by ``</think>``.
   Conversations carrying tool definitions keep it.
4. Consecutive user messages are merged into one turn unless the earlier turn
   has a ``task``, their texts separated by a blank line. ``tool`` messages are
   rendered as user turns holding tool results in the order of the preceding
   assistant's ``tool_calls``.
5. A system message may carry tool definitions (rendered as a JSON schema block)
   and a ``response_format`` schema. Mid-conversation system messages,
   ``latest_reminder`` turns and ``task`` transition tokens are rendered too.

Loss is on every model-generated part of an assistant message: its reasoning, its
content, its tool calls and its closing ``<｜end▁of▁sentence｜>``. A message with
``loss=False`` masks all of them. The role tokens, the reasoning budget, the
system/user/tool text, the tool definitions, the task/transition tokens and the
generation prompt are masked.
"""

import json
from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.utils import IGNORE_INDEX

from .qwen35_chat import get_offset_mapping


_BEGIN = "<｜begin▁of▁sentence｜>"
_END = "<｜end▁of▁sentence｜>"
_SYSTEM = "<｜System｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_LATEST_REMINDER = "<｜latest_reminder｜>"
_CLOSE_THINK = "</think>"
_OPEN_THINK = "<think>"
_IMAGE = "<｜deepseek_image｜>"
_DSML = "｜DSML｜"

_MEDIA_TYPES = {"image", "image_url"}
_UNSET = object()
#: The reasoning budget of each ``reasoning_effort`` name, from the official template.
_BUDGETS = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
_NEEDS_TASK = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
_TOOL_PROMPT = (
    "## Tools\n\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "
    '"<｜DSML｜ calls>" block like the following:\n\n'
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="$TOOL_NAME">\n'
    '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>\n'
    "...\n"
    "</｜DSML｜ invoke>\n"
    '<｜DSML｜ invoke name="$TOOL_NAME2">\n'
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n\n"
    'String parameters should be specified as is and set `string="true"`. For all other types (numbers, '
    'booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\n'
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n\n"
    "### Available Tool Schemas\n\n"
)


def _json(value: Any) -> str:
    """JSON the way Jinja's ``tojson`` writes it (spaces after separators, no ASCII escaping)."""
    return json.dumps(value, ensure_ascii=False)


def _resolve_thinking_mode(
    thinking_mode: Any, thinking: Optional[bool], enable_thinking: Optional[bool], reasoning_effort: Any
) -> str:
    """Resolve ``thinking_mode`` and its official aliases."""
    if thinking_mode is _UNSET:
        if thinking is not None:
            thinking_mode = "thinking" if thinking else "chat"
        elif enable_thinking is not None:
            thinking_mode = "thinking" if enable_thinking else "chat"
        elif reasoning_effort == "none":
            thinking_mode = "chat"
        else:
            thinking_mode = "thinking"
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f'Invalid thinking_mode `{thinking_mode}`, should be "chat" or "thinking"')
    return thinking_mode


def _budget(reasoning_effort: Any) -> int:
    """The reasoning budget of a ``reasoning_effort`` setting."""
    if reasoning_effort is None:
        reasoning_effort = "high"
    if isinstance(reasoning_effort, str) and reasoning_effort in _BUDGETS:
        return _BUDGETS[reasoning_effort]
    if isinstance(reasoning_effort, int) and not isinstance(reasoning_effort, bool) and 1 <= reasoning_effort <= 100:
        return reasoning_effort
    raise ValueError(
        f'Invalid reasoning effort: {reasoning_effort}, should be int within [1,100] or one of "low", "high", "max"'
    )


def _is_blocks(content: Any) -> bool:
    """Whether a content value is a list of content blocks."""
    return hasattr(content, "__iter__") and not isinstance(content, (str, bytes, Mapping))


def _joined_text(content: Any) -> str:
    """The text of a message's content, as the official ``joined_text`` macro renders it.

    Text parts and image placeholders are separated by a blank line; other block
    types are dropped.
    """
    if isinstance(content, str):
        if _IMAGE in content:
            raise ValueError("Message content contains image special token <｜deepseek_image｜>.")
        return content
    parts = []
    for item in content if _is_blocks(content) else []:
        if not isinstance(item, Mapping):
            continue
        kind = item.get("type")
        if kind == "text":
            text = item.get("text") or ""
            if _IMAGE in text:
                raise ValueError(
                    "Text block contains image placeholder <｜deepseek_image｜>. "
                    "Images should be separate content blocks."
                )
            parts.append(text)
        elif kind in _MEDIA_TYPES:
            parts.append(_IMAGE)
    return "\n\n".join(parts)


def _result_text(content: Any) -> str:
    """The text of one tool result, as the official template renders it."""
    if not _is_blocks(content):
        return content if isinstance(content, str) else str(content)
    parts = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            text = part.get("text") or ""
            if _IMAGE in text:
                raise ValueError(
                    "Text block contains image placeholder <｜deepseek_image｜>. "
                    "Images should be separate content blocks."
                )
            parts.append(text)
        elif kind in _MEDIA_TYPES:
            parts.append(_IMAGE)
        else:
            parts.append(f"[Unsupported {kind}]")
    return "\n\n".join(parts)


def _qualified_name(name: str, namespace: Any) -> str:
    """Split/validate ``ns::name`` against an explicit namespace."""
    if isinstance(namespace, Mapping):
        if "name" not in namespace:
            raise ValueError("Tool namespace mapping must contain 'name'")
        namespace = namespace.get("name")
    parts = name.split("::", 1)
    if len(parts) == 2:
        if namespace is not None and namespace != parts[0]:
            raise ValueError(f"Conflicting tool namespaces: {namespace} != {parts[0]}")
        namespace = parts[0]
        name = parts[1]
    if "::" in name:
        raise ValueError(f"Tool name must not contain '::': {name}")
    if namespace is not None and "::" in namespace:
        raise ValueError(f"Tool namespace must not contain '::': {namespace}")
    return name if namespace is None else f"{namespace}::{name}"


def _render_tools(tool_list: List[Dict[str, Any]]) -> str:
    """The ``## Tools`` schema block of a system message."""
    schemas = []
    for tool in tool_list:
        fn = tool["function"] if "function" in tool else tool
        namespace = tool["namespace"] if tool.get("namespace") is not None else fn.get("namespace")
        schema = {key: value for key, value in fn.items() if key != "namespace"}
        schema["name"] = _qualified_name(fn["name"], namespace)
        if isinstance(namespace, Mapping) and namespace.get("description"):
            schema["description"] = namespace["description"] + "\n" + (fn.get("description") or "")
        schemas.append(_json(schema))
    return (
        _TOOL_PROMPT
        + "\n".join(schemas)
        + ("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
    )


def _render_tool_calls(tool_calls: List[Dict[str, Any]]) -> str:
    """The DSML tool call block of an assistant message."""
    lines = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            raise ValueError("Tool call arguments must be a dict, not a JSON string")
        arguments = arguments if isinstance(arguments, Mapping) else {"arguments": arguments}
        params = []
        for key, value in arguments.items():
            is_string = isinstance(value, str)
            rendered = value if is_string else _json(value)
            params.append(
                f'<{_DSML} parameter name="{key}" string="{"true" if is_string else "false"}">'
                f"{rendered}</{_DSML} parameter>"
            )
        name = _qualified_name(function["name"], tool_call.get("namespace") or function.get("namespace"))
        lines.append(f'<{_DSML} invoke name="{name}">\n' + "\n".join(params) + f"\n</{_DSML} invoke>")
    return f"\n\n<{_DSML} calls>\n" + "\n".join(lines) + f"\n</{_DSML} calls>"


def _merge_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge tool results and consecutive user turns into user content blocks."""
    merged: List[Dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role == "user" and message.get("content_blocks") is not None:
            content = message["content_blocks"]
        elif role == "tool" and message.get("content_blocks") and not isinstance(content, str):
            content = message["content_blocks"]
        is_blocks = _is_blocks(content)
        if isinstance(content, str) and _IMAGE in content:
            raise ValueError(
                "Message content contains image special token <｜deepseek_image｜>. "
                "Images should be provided as image content blocks."
            )
        reasoning = message.get("reasoning_content")
        if reasoning is None:
            reasoning = message.get("thinking")
        if isinstance(reasoning, str) and _IMAGE in reasoning:
            raise ValueError("reasoning_content contains image special token <｜deepseek_image｜>")
        previous = merged[-1] if merged else None
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.get("tool_call_id", ""),
                "content": content if is_blocks else (content or ""),
            }
            if previous is not None and previous.get("role") == "user":
                merged[-1] = dict(previous, content_blocks=previous["content_blocks"] + [block])
            else:
                merged.append({"role": "user", "content_blocks": [block]})
        elif role == "user":
            blocks = content if is_blocks else [{"type": "text", "text": content or ""}]
            if previous is not None and previous.get("role") == "user" and previous.get("task") is None:
                merged[-1] = dict(previous, content_blocks=previous["content_blocks"] + blocks)
            else:
                merged.append(dict(message, content_blocks=blocks))
        else:
            merged.append(message)
    return merged


def _attach_tools(messages: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> None:
    """Attach top-level tools to a leading system message, or prepend one."""
    if messages and messages[0].get("role") == "system":
        if not messages[0].get("tools"):
            messages[0] = dict(messages[0], tools=tools)
    else:
        messages.insert(0, {"role": "system", "content": "", "tools": tools})


def _reorder_tool_results(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order tool results as the preceding assistant's ``tool_calls``."""
    ordered: List[Dict[str, Any]] = []
    ids: List[str] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            ids = [tc.get("id") or tc.get("function", {}).get("id", "") for tc in message["tool_calls"]]
            ordered.append(message)
        elif message.get("role") == "user" and message.get("content_blocks"):
            blocks = message["content_blocks"]
            results = []
            for block in blocks:
                if block.get("type") != "tool_result":
                    continue
                index = 0
                for position, tc_id in enumerate(ids):
                    if tc_id and tc_id == block.get("tool_use_id", ""):
                        index = position
                results.append(dict(block, _order=index))
            if len(results) > 1:
                results.sort(key=lambda block: block.get("_order", 0))
                cursor = 0
                new_blocks = []
                for block in blocks:
                    if block.get("type") == "tool_result":
                        new_blocks.append(results[cursor])
                        cursor += 1
                    else:
                        new_blocks.append(block)
                ordered.append(dict(message, content_blocks=new_blocks))
            else:
                ordered.append(message)
        else:
            ordered.append(message)
    return ordered


def _starts_turn(turn: Dict[str, Any]) -> bool:
    """Whether a user turn holds text or an image, and not only tool results."""
    blocks = turn.get("content_blocks")
    if not blocks:
        return True
    return any(block.get("type") in ("text", "image", "image_url") for block in blocks)


def _render_user_blocks(blocks: List[Dict[str, Any]]) -> str:
    """Render a user turn's content blocks."""
    parts = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text":
            text = block.get("text") or ""
            if _IMAGE in text:
                raise ValueError(
                    "Text block contains image placeholder <｜deepseek_image｜>. "
                    "Images should be separate content blocks."
                )
            parts.append(text)
        elif kind in _MEDIA_TYPES:
            parts.append(_IMAGE)
        elif kind == "tool_result":
            content = block.get("content", "")
            if _is_blocks(content):
                content = _result_text(content)
            parts.append(f"<tool_result>{content}</tool_result>")
        else:
            parts.append(f"[Unsupported {kind}]")
    return "\n\n".join(parts)


def render_deepseek_v41_chat(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    thinking_mode: Any = _UNSET,
    reasoning_effort: Any = _UNSET,
    drop_thinking: bool = True,
    thinking: Optional[bool] = None,
    enable_thinking: Optional[bool] = None,
) -> tuple[str, list[bool]]:
    """Render a conversation the way the official template does.

    Returns:
        tuple[str, list[bool]]: The rendered text, and a per-character loss mask.
    """
    if reasoning_effort is _UNSET:
        reasoning_effort = "high"
    budget = _budget(reasoning_effort)
    mode = _resolve_thinking_mode(thinking_mode, thinking, enable_thinking, reasoning_effort)
    thinking = mode == "thinking"

    turns = _merge_messages(messages)
    if tools:
        _attach_tools(turns, tools)
    turns = _reorder_tool_results(turns)

    last_user = -1
    has_tools = False
    for index, turn in enumerate(turns):
        role = turn.get("role")
        starts_turn = role == "system" and index > 0
        if role == "user":
            starts_turn = _starts_turn(turn)
        if starts_turn:
            last_user = index
        if turn.get("tools"):
            has_tools = True
    effective_drop = drop_thinking and not has_tools

    text = ""
    loss_mask: list[bool] = []

    def append(value: str, loss: bool = False) -> None:
        nonlocal text
        text += value
        loss_mask.extend([loss] * len(value))

    append(_BEGIN)
    total = len(turns)
    for index, turn in enumerate(turns):
        role = turn.get("role")
        content = turn.get("content")
        if role != "user" and not isinstance(content, str) and turn.get("content_blocks"):
            content = turn["content_blocks"]
        if _is_blocks(content):
            content = _joined_text(content)

        if index == 0:
            if thinking or role == "system":
                append(_SYSTEM)
            if thinking:
                append(
                    f"Reasoning Effort: {budget} (range 1-100, the higher the value, "
                    "the more thorough the reasoning)\n\n"
                )

        if role == "system":
            if index > 0:
                append(_SYSTEM)
            append(content or "")
            if turn.get("tools"):
                append("\n\n" + _render_tools(turn["tools"]))
            if turn.get("response_format"):
                append(
                    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                    + _json(turn["response_format"])
                )
        elif role == "user":
            append(_USER)
            append(_render_user_blocks(turn["content_blocks"]))
        elif role == "latest_reminder":
            rendered = content if isinstance(content, str) else ("None" if content is None else str(content))
            append(_LATEST_REMINDER + rendered)
        elif role == "assistant":
            loss = bool(turn.get("loss", True))
            previous_has_task = index > 0 and turns[index - 1].get("task") is not None
            reasoning = turn.get("reasoning_content")
            if reasoning is None:
                reasoning = turn.get("thinking")
            if thinking and not previous_has_task and (not effective_drop or index > last_user):
                append((reasoning if isinstance(reasoning, str) else "") + _CLOSE_THINK, loss)
            append(content or "", loss)
            if turn.get("tool_calls"):
                append(_render_tool_calls(turn["tool_calls"]), loss)
            if not turn.get("wo_eos", False):
                append(_END, loss)
        else:
            raise ValueError(f"Unknown role: {role}")

        next_role = turns[index + 1].get("role") if index + 1 < total else None
        if index == total - 1 or next_role in ("assistant", "latest_reminder"):
            task = turn.get("task")
            if task is not None:
                if task not in _NEEDS_TASK:
                    raise ValueError(f"Invalid task: '{task}'")
                if task == "action":
                    append(_ASSISTANT + (_OPEN_THINK if thinking else _CLOSE_THINK))
                append(_NEEDS_TASK[task])
            elif (role == "user" or (role == "system" and index > 0)) and (add_generation_prompt or index < total - 1):
                opens_with_reasoning = thinking and (not effective_drop or index >= last_user)
                append(_ASSISTANT + (_OPEN_THINK if opens_with_reasoning else _CLOSE_THINK))

    return text, loss_mask


def _tokenize_with_loss_mask(
    tokenizer: PreTrainedTokenizer, text: str, loss_mask: list[bool]
) -> tuple[list[int], list[int]]:
    """Tokenize a rendered sample and label the tokens the model generates.

    The text is tokenized the way the official template tokenizes it: a special
    token's spelling is one token wherever it appears.
    """
    try:
        encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        input_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    except Exception:
        input_ids, offsets = get_offset_mapping(tokenizer, text)
    labels = [
        token_id if start < end and any(loss_mask[start:end]) else IGNORE_INDEX
        for token_id, (start, end) in zip(input_ids, offsets)
    ]
    return input_ids, labels


def deepseek_v41_tokenize_fn_fastspeed(
    tokenizer: PreTrainedTokenizer,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    thinking_mode: Any = _UNSET,
    reasoning_effort: Any = _UNSET,
    drop_thinking: bool = True,
    thinking: Optional[bool] = None,
    enable_thinking: Optional[bool] = None,
    **kwargs,
) -> tuple[list[int], list[int]]:
    """Tokenize a conversation with its loss mask."""
    text, loss_mask = render_deepseek_v41_chat(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
        drop_thinking=drop_thinking,
        thinking=thinking,
        enable_thinking=enable_thinking,
    )
    return _tokenize_with_loss_mask(tokenizer, text, loss_mask)


class DeepSeekV41ChatMessages(BaseModel):
    """A conversation in the message format, tokenized with the DeepSeek-V4.1 template."""

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template=None,
        add_generation_prompt: bool = False,
        thinking_mode: Any = _UNSET,
        reasoning_effort: Any = _UNSET,
        drop_thinking: bool = True,
        thinking: Optional[bool] = None,
        enable_thinking: Optional[bool] = None,
        **kwargs,
    ) -> Dict:
        """Tokenize the conversation and return its ``input_ids`` and ``labels``."""
        input_ids, labels = deepseek_v41_tokenize_fn_fastspeed(
            tokenizer,
            self.messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            drop_thinking=drop_thinking,
            thinking=thinking,
            enable_thinking=enable_thinking,
            **kwargs,
        )
        return {"input_ids": input_ids, "labels": labels}
