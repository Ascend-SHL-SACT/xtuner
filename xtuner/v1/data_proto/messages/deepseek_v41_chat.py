# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 chat template.

Renders the official ``chat_template.jinja`` of DeepSeek-V4.1 for SFT. Every
assistant message ends with ``<｜end▁of▁sentence｜>``, which the official
template emits itself, so the sample needs no training-only stop suffix.

The official template's text branches, rendered here:

1. ``thinking_mode`` selects the form of an assistant turn: ``"thinking"`` opens it
   with the reasoning followed by ``</think>``, ``"chat"`` opens it with
   ``</think>`` alone. It defaults to ``"thinking"``, the template's default.
2. In ``"thinking"`` mode the sample opens with a system message stating the
   reasoning budget: ``Reasoning Effort: {budget} (range 1-100, ...)``. The budget is
   50 for ``reasoning_effort`` ``"minimal"``/``"low"``, 75 for ``"medium"``/``"high"``/
   ``"xhigh"`` and 100 for ``"max"``.
3. ``drop_thinking`` (default on) drops the reasoning of the assistant messages
   before the last user message: their reasoning is replaced by ``</think>``.
4. Consecutive user messages are merged into one turn, their texts separated by
   a blank line. ``tool`` messages are rendered as user turns holding tool results.

Loss is on every model-generated part of an assistant message: its reasoning, its
content, its tool calls and its closing ``<｜end▁of▁sentence｜>``. A message with
``loss=False`` masks all of them. The role tokens, the reasoning budget, the user
and system text and the generation prompt are masked.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict
from transformers import PreTrainedTokenizer

from xtuner.v1.utils import IGNORE_INDEX

from .qwen35_chat import get_offset_mapping

_BEGIN = "<｜begin▁of▁sentence｜>"
_END = "<｜end▁of▁sentence｜>"
_SYSTEM = "<｜System｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_CLOSE_THINK = "</think>"
_OPEN_THINK = "<think>"
_IMAGE = "<｜deepseek_image｜>"
_DSML = "｜DSML｜"

_MEDIA_TYPES = {"image", "image_url"}
#: The reasoning budget of each ``reasoning_effort``, from the official template.
_BUDGETS = {"minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}


def _budget(reasoning_effort: str) -> int:
    """The reasoning budget of a ``reasoning_effort`` setting.

    Args:
        reasoning_effort (str): One of ``"minimal"``, ``"low"``, ``"medium"``, ``"high"``,
            ``"xhigh"`` or ``"max"``.

    Returns:
        int: The budget the official template states in its system message.
    """
    if reasoning_effort not in _BUDGETS:
        raise ValueError(f"Invalid reasoning effort: {reasoning_effort!r}, expected one of {sorted(_BUDGETS)}")
    return _BUDGETS[reasoning_effort]


def _joined_text(content: Any) -> str:
    """The text of a message's content, as the official ``joined_text`` macro renders it.

    Text parts and image placeholders are separated by a blank line.

    Args:
        content (Any): The content of one message.

    Returns:
        str: The rendered content.
    """
    if isinstance(content, str):
        if _IMAGE in content:
            raise ValueError("Message content contains the image special token. Use image content blocks.")
        return content
    parts = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            text = item.get("text") or ""
            if _IMAGE in text:
                raise ValueError("A text block contains the image special token. Use image content blocks.")
            parts.append(("text", text))
        elif kind in _MEDIA_TYPES:
            parts.append(("image", _IMAGE))
        else:
            parts.append(("other", f"[Unsupported {kind}]"))
    text = ""
    for index, (kind, value) in enumerate(parts):
        if index:
            text += "\n\n"
        text += value
    return text


def _starts_turn(content: Any) -> bool:
    """Whether a user turn holds text or an image, and not only tool results.

    Args:
        content (Any): The content of a user turn.

    Returns:
        bool: Whether the turn starts a new conversation turn.
    """
    return any(block.get("type") in ("text", "image", "image_url") for block in content)


def _result_text(content: Any) -> str:
    """The text of one tool result, as the official template renders it.

    Args:
        content (Any): The content of a tool result block.

    Returns:
        str: The rendered text.
    """
    if not isinstance(content, list):
        return content if isinstance(content, str) else ""
    parts = []
    for part in content:
        kind = part.get("type")
        if kind == "text":
            parts.append(part.get("text") or "")
        elif kind in _MEDIA_TYPES:
            parts.append(_IMAGE)
        else:
            parts.append(f"[Unsupported {kind}]")
    return "\n\n".join(parts)


def _result_block(content: Any) -> dict:
    """Wrap a tool message's content as a tool result block.

    Args:
        content (Any): The content of a tool message.

    Returns:
        dict: The block.
    """
    return {"type": "tool_result", "content": content if isinstance(content, list) else content or ""}


def _blocks(content: Any) -> list:
    """The content blocks of a user message.

    Args:
        content (Any): The content of a user message, a string or a list of blocks.

    Returns:
        list: The content blocks.
    """
    return [{"type": "text", "text": content or ""}] if not isinstance(content, list) else content


def _render_tool_calls(tool_calls: List[Dict[str, Any]]) -> str:
    """The DSML tool call block of an assistant message.

    Args:
        tool_calls (List[Dict[str, Any]]): The message's ``tool_calls``.

    Returns:
        str: The rendered block.
    """
    lines = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            raise ValueError("Tool call arguments must be a dict, not a JSON string")
        arguments = arguments if isinstance(arguments, dict) else {"arguments": arguments}
        params = []
        for key, value in arguments.items():
            is_string = isinstance(value, str)
            rendered = value if is_string else _json(value)
            params.append(
                f'<{_DSML} parameter name="{key}" string="{"true" if is_string else "false"}">'
                f"{rendered}</{_DSML} parameter>"
            )
        lines.append(f'<{_DSML} invoke name="{function["name"]}">\n' + "\n".join(params) + f"\n</{_DSML} invoke>")
    block = f"\n\n<{_DSML} calls>\n" + "\n".join(lines) + f"\n</{_DSML} calls>"
    return block


def render_deepseek_v41_chat(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    thinking_mode: str = "thinking",
    reasoning_effort: str = "high",
    drop_thinking: bool = True,
) -> tuple[str, list[bool]]:
    """Render a conversation the way the official template does.

    Args:
        messages (List[Dict[str, Any]]): The conversation.
        tools (Optional[List[Dict[str, Any]]]): Tool definitions, attached to the first
            system message.
        add_generation_prompt (bool): Whether to end with the assistant turn opener.
        thinking_mode (str): ``"chat"`` or ``"thinking"``.
        reasoning_effort (str): One of ``"minimal"``, ``"low"``, ``"medium"``, ``"high"``,
            ``"xhigh"`` or ``"max"``.
        drop_thinking (bool): Whether to drop the reasoning of earlier assistant messages.

    Returns:
        tuple[str, list[bool]]: The rendered text, and a per-character loss mask.
    """
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError(f"Invalid thinking mode: {thinking_mode!r}, expected 'chat' or 'thinking'")
    text = ""
    loss_mask: list[bool] = []

    def append(value: str, loss: bool) -> None:
        nonlocal text
        text += value
        loss_mask.extend([loss] * len(value))

    thinking = thinking_mode == "thinking"

    # 1. Tool results become user turns; consecutive user messages merge into one turn.
    turns: List[Dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            turn = {"role": "user", "content": [_result_block(message.get("content", ""))]}
        elif role == "user":
            turn = {"role": "user", "content": _blocks(message.get("content"))}
        else:
            turns.append(dict(message))
            continue
        if turns and turns[-1]["role"] == "user":
            turns[-1]["content"] = turns[-1]["content"] + turn["content"]
        else:
            turns.append(turn)
    if tools:
        if turns and turns[0].get("role") == "system":
            turns[0].setdefault("tools", tools)
        else:
            turns.insert(0, {"role": "system", "content": "", "tools": tools})

    # The index of the last user turn that holds text or an image, not only tool results.
    last_user = -1
    for index, turn in enumerate(turns):
        if turn["role"] == "user" and _starts_turn(turn.get("content")):
            last_user = index
        elif turn.get("role") == "system" and index > 0:
            last_user = index
    drop = drop_thinking and not tools
    budget = _budget(reasoning_effort)

    append(_BEGIN, False)
    for index, turn in enumerate(turns):
        role = turn.get("role")
        if index == 0:
            if thinking or role == "system":
                append(_SYSTEM, False)
            if thinking:
                append(
                    f"Reasoning Effort: {budget} (range 1-100, the higher the value, "
                    "the more thorough the reasoning)\n\n",
                    False,
                )
        if role == "system":
            if index > 0:
                append(_SYSTEM, False)
            append(turn.get("content") or "", False)
            if turn.get("tools"):
                raise NotImplementedError("Tool definitions are not rendered by this template yet")
        elif role == "user":
            append(_USER, False)
            parts = []
            for block in turn["content"]:
                if block.get("type") == "tool_result":
                    parts.append(f"<tool_result>{_result_text(block.get('content'))}</tool_result>")
                elif block.get("type") == "text":
                    if _IMAGE in (block.get("text") or ""):
                        raise ValueError("A text block contains the image special token. Use image content blocks.")
                    parts.append(block.get("text") or "")
                elif block.get("type") in _MEDIA_TYPES:
                    parts.append(_IMAGE)
                else:
                    parts.append(f"[Unsupported {block.get('type')}]")
            append("\n\n".join(parts), False)
        elif role == "assistant":
            loss = bool(turn.get("loss", True))
            reasoning = turn.get("reasoning_content")
            if reasoning is None:
                reasoning = turn.get("thinking")
            # The turn opened with the reasoning and its closing tag, or with the closing tag
            # alone when the reasoning is dropped or the mode is not thinking.
            if thinking and (not drop or index > last_user):
                append(reasoning if isinstance(reasoning, str) else "", loss)
                append(_CLOSE_THINK, loss)
            content = turn.get("content")
            if not isinstance(content, str) and content is not None:
                content = _joined_text(content)
            append(content or "", loss)
            if turn.get("tool_calls"):
                append(_render_tool_calls(turn["tool_calls"]), loss)
            append(_END, loss)
        else:
            raise ValueError(f"Unknown role: {role}")

        # The transition into an assistant turn: after a user turn, or after a system message
        # that is not the first.
        next_is_assistant = index + 1 < len(turns) and turns[index + 1].get("role") == "assistant"
        after_user_or_later_system = role in ("user", "system") and (index > 0 or role == "user")
        if after_user_or_later_system and (add_generation_prompt or next_is_assistant):
            opens_with_reasoning = thinking and (not drop or index >= last_user)
            append(_ASSISTANT + (_OPEN_THINK if opens_with_reasoning else _CLOSE_THINK), False)

    return text, loss_mask


def _json(value: Any) -> str:
    """JSON without the spaces around separators, the way Jinja's ``tojson`` writes it.

    Args:
        value (Any): A tool call argument that is not a string.

    Returns:
        str: The argument as JSON text.
    """
    import json

    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _tokenize_with_loss_mask(
    tokenizer: PreTrainedTokenizer, text: str, loss_mask: list[bool]
) -> tuple[list[int], list[int]]:
    """Tokenize a rendered sample and label the tokens the model generates.

    The text is tokenized the way the official template tokenizes it: a special
    token's spelling is one token wherever it appears.

    Args:
        tokenizer (PreTrainedTokenizer): The model's tokenizer.
        text (str): The rendered sample.
        loss_mask (list[bool]): A loss flag per character of the text.

    Returns:
        tuple[list[int], list[int]]: The token ids and their labels.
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
    thinking_mode: str = "thinking",
    reasoning_effort: str = "high",
    drop_thinking: bool = True,
    **kwargs,
) -> tuple[list[int], list[int]]:
    """Tokenize a conversation with its loss mask.

    Args:
        tokenizer (PreTrainedTokenizer): The model's tokenizer.
        messages (List[Dict[str, Any]]): The conversation.
        tools (Optional[List[Dict[str, Any]]]): Tool definitions.
        add_generation_prompt (bool): Whether to end with the assistant turn opener.
        thinking_mode (str): ``"chat"`` or ``"thinking"``.
        reasoning_effort (str): One of ``"minimal"``, ``"low"``, ``"medium"``, ``"high"``,
            ``"xhigh"`` or ``"max"``.
        **kwargs (Any): Accepted and unused.

    Returns:
        tuple[list[int], list[int]]: The token ids and their labels.
    """
    text, loss_mask = render_deepseek_v41_chat(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
        drop_thinking=drop_thinking,
    )
    return _tokenize_with_loss_mask(tokenizer, text, loss_mask)


class DeepSeekV41ChatMessages(BaseModel):
    """A conversation in the message format, tokenized with the DeepSeek-V4.1 template.

    Args:
        messages (List[Dict[str, Any]]): The conversation.
        tools (Optional[List[Dict[str, Any]]]): Tool definitions.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template=None,
        add_generation_prompt: bool = False,
        thinking_mode: str = "thinking",
        reasoning_effort: str = "high",
        drop_thinking: bool = True,
        **kwargs,
    ) -> Dict:
        """Tokenize the conversation.

        Args:
            tokenizer (PreTrainedTokenizer): The model's tokenizer.
            chat_template: The XTuner chat template the sample names; unused.
            add_generation_prompt (bool): Whether to end with the assistant turn opener.
            thinking_mode (str): ``"chat"`` or ``"thinking"``.
            reasoning_effort (str): One of ``"minimal"``, ``"low"``, ``"medium"``, ``"high"``,
            ``"xhigh"`` or ``"max"``.
            drop_thinking (bool): Whether to drop the reasoning of earlier assistant messages.
            **kwargs (Any): Accepted and unused.

        Returns:
            Dict: ``input_ids`` and ``labels``.
        """
        input_ids, labels = deepseek_v41_tokenize_fn_fastspeed(
            tokenizer,
            self.messages,
            tools=self.tools,
            add_generation_prompt=add_generation_prompt,
            thinking_mode=thinking_mode,
            reasoning_effort=reasoning_effort,
            drop_thinking=drop_thinking,
            **kwargs,
        )
        return {"input_ids": input_ids, "labels": labels}
