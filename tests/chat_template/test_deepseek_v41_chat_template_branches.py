"""DeepSeek-V4.1 chat template branches beyond the official-tokenizer comparison.

Expected text is derived from the official ``chat_template.jinja`` semantics; the
loss mask labels only the model-generated part of an assistant message and masks
roles, prompts, tool schemas, task tokens and the generation prompt.

TestDeepSeekV41ThinkingMode
    test_thinking_aliases_select_the_mode: thinking / enable_thinking / reasoning_effort="none" aliases pick chat or thinking.
    test_explicit_thinking_mode_overrides_aliases: an explicit thinking_mode wins over aliases and "none".
    test_invalid_thinking_mode_is_rejected: an unknown thinking_mode raises ValueError.

TestDeepSeekV41ReasoningEffort
    test_effort_names_map_to_budgets: every named effort maps to its official budget.
    test_integer_effort_is_used_directly: an integer in [1, 100] becomes the budget verbatim.
    test_invalid_effort_is_rejected: unknown names, out-of-range ints and bools raise ValueError.
    test_default_effort_is_75: the omitted effort renders budget 75.

TestDeepSeekV41Tools
    test_tools_render_into_the_system_prompt: tool definitions render after "## Tools" with the schema JSON and trailing rule.
    test_tool_namespace_qualification: string, mapping (with description) and ns::name namespaces qualify tool names.
    test_conflicting_tool_namespaces_are_rejected: conflicting or nested "::" namespaces raise ValueError.
    test_namespace_mapping_without_name_is_rejected: a mapping namespace without a name raises ValueError.
    test_drop_thinking_is_disabled_with_tools: a conversation carrying tools keeps earlier assistant reasoning.

TestDeepSeekV41ToolCalls
    test_tool_calls_render_as_dsml_blocks: arguments render as DSML parameter lines, strings verbatim and others as JSON.
    test_tool_call_string_arguments_are_rejected: JSON-string arguments raise ValueError.
    test_tool_call_namespace_qualifies_the_name: a tool call namespace prefixes the invoke name.

TestDeepSeekV41ToolResults
    test_tool_results_reorder_to_the_tool_calls_order: tool results render in the preceding assistant's tool_calls order.
    test_tool_result_content_blocks_render: text and image tool result blocks join with blank lines.

TestDeepSeekV41TaskTransitions
    test_action_task_emits_assistant_and_task_tokens: task="action" emits the assistant, think and action tokens, masked.
    test_other_task_emits_only_its_token: task="query" emits only its token, masked.
    test_invalid_task_is_rejected: an unknown task raises ValueError.

TestDeepSeekV41MessageBranches
    test_wo_eos_omits_the_end_token: wo_eos=True drops the closing end-of-sentence token and its loss.
    test_latest_reminder_renders_its_token: a latest_reminder turn renders the role token and text, masked.
    test_system_response_format_renders_its_schema: a system response_format appends the schema block, masked.
    test_user_content_blocks_render_text_and_images: user text and image blocks join with blank lines.
    test_assistant_loss_false_masks_the_whole_turn: loss=False masks reasoning, content, tool calls and EOS.
    test_assistant_loss_true_labels_reasoning_content_tool_calls_and_eos: generated parts carry loss, prompt does not.
"""

import pytest

from xtuner.v1.data_proto.messages.deepseek_v41_chat import render_deepseek_v41_chat


BEGIN = "<｜begin▁of▁sentence｜>"
END = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT = "<｜Assistant｜>"
REMINDER = "<｜latest_reminder｜>"
IMAGE = "<｜deepseek_image｜>"
DSML = "｜DSML｜"


def _budget_line(budget: int) -> str:
    return f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"


def _render(messages, **kwargs):
    text, mask = render_deepseek_v41_chat(messages, **kwargs)
    assert len(mask) == len(text)
    return text, mask


def _supervised(text, mask):
    return "".join(char for char, loss in zip(text, mask) if loss)


def _assert_region_mask(text, mask, region, expected):
    start = text.index(region)
    assert all(loss is expected for loss in mask[start : start + len(region)]), region


class TestDeepSeekV41ThinkingMode:
    def test_thinking_aliases_select_the_mode(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
        thinking = f"{BEGIN}{SYSTEM}{_budget_line(75)}{USER}Hi{ASSISTANT}<think></think>Hello!{END}"
        chat = f"{BEGIN}{USER}Hi{ASSISTANT}</think>Hello!{END}"
        assert _render(messages, thinking=True)[0] == thinking
        assert _render(messages, thinking=False)[0] == chat
        assert _render(messages, enable_thinking=True)[0] == thinking
        assert _render(messages, enable_thinking=False)[0] == chat
        assert _render(messages, reasoning_effort="none")[0] == chat

    def test_explicit_thinking_mode_overrides_aliases(self):
        messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
        assert _render(messages, thinking_mode="chat", thinking=True)[0].startswith(
            f"{BEGIN}{USER}Hi{ASSISTANT}</think>"
        )
        assert _render(messages, thinking_mode="thinking", reasoning_effort="none")[0].startswith(
            f"{BEGIN}{SYSTEM}{_budget_line(75)}"
        )

    def test_invalid_thinking_mode_is_rejected(self):
        with pytest.raises(ValueError, match="Invalid thinking_mode"):
            _render([{"role": "user", "content": "Hi"}], thinking_mode="reasoning")


class TestDeepSeekV41ReasoningEffort:
    @pytest.mark.parametrize(
        ("effort", "budget"),
        [("minimal", 50), ("low", 50), ("none", 75), ("medium", 75), ("high", 75), ("xhigh", 75), ("max", 100)],
    )
    def test_effort_names_map_to_budgets(self, effort, budget):
        text, _ = _render([{"role": "user", "content": "Hi"}], thinking_mode="thinking", reasoning_effort=effort)
        assert text.startswith(f"{BEGIN}{SYSTEM}{_budget_line(budget)}")

    @pytest.mark.parametrize("effort", [1, 50, 100])
    def test_integer_effort_is_used_directly(self, effort):
        text, _ = _render([{"role": "user", "content": "Hi"}], thinking_mode="thinking", reasoning_effort=effort)
        assert text.startswith(f"{BEGIN}{SYSTEM}{_budget_line(effort)}")

    @pytest.mark.parametrize("effort", ["ultra", 0, 101, -1, True, 1.5])
    def test_invalid_effort_is_rejected(self, effort):
        with pytest.raises(ValueError, match="Invalid reasoning effort"):
            render_deepseek_v41_chat(
                [{"role": "user", "content": "Hi"}], thinking_mode="thinking", reasoning_effort=effort
            )

    def test_default_effort_is_75(self):
        text, _ = _render([{"role": "user", "content": "Hi"}], thinking_mode="thinking")
        assert text.startswith(f"{BEGIN}{SYSTEM}{_budget_line(75)}")


TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "w",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


class TestDeepSeekV41Tools:
    def test_tools_render_into_the_system_prompt(self):
        text, mask = _render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok"}], tools=[TOOL])
        expected_schema = '{"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}'
        assert text.startswith(
            f"{BEGIN}{SYSTEM}{_budget_line(75)}\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question."
        )
        assert f"### Available Tool Schemas\n\n{expected_schema}\n\n" in text
        assert (
            "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n"
            f"{USER}Hi{ASSISTANT}<think></think>ok{END}"
        ) in text
        # The tool prompt is masked; only the assistant turn carries loss.
        assert _supervised(text, mask) == "</think>ok" + END

    def test_tool_namespace_qualification(self):
        tools = [
            {
                "type": "function",
                "namespace": "ns",
                "function": {"name": "tool", "description": "d", "parameters": {}},
            },
            {
                "type": "function",
                "namespace": {"name": "ns2", "description": "nsdesc"},
                "function": {"name": "t2", "description": "d2", "parameters": {}},
            },
            {"type": "function", "function": {"name": "ns3::t3", "description": "d3", "parameters": {}}},
        ]
        text, _ = _render([{"role": "user", "content": "q"}], tools=tools, thinking_mode="chat")
        assert '{"name": "ns::tool", "description": "d", "parameters": {}}' in text
        assert '{"name": "ns2::t2", "description": "nsdesc\\nd2", "parameters": {}}' in text
        assert '{"name": "ns3::t3", "description": "d3", "parameters": {}}' in text

    @pytest.mark.parametrize(
        "tool",
        [
            {"type": "function", "namespace": "a", "function": {"name": "b::tool", "parameters": {}}},
            {"type": "function", "function": {"name": "a::b::tool", "parameters": {}}},
            {"type": "function", "namespace": "a::b", "function": {"name": "tool", "parameters": {}}},
        ],
    )
    def test_conflicting_tool_namespaces_are_rejected(self, tool):
        with pytest.raises(ValueError):
            render_deepseek_v41_chat([{"role": "user", "content": "q"}], tools=[tool])

    def test_namespace_mapping_without_name_is_rejected(self):
        tool = {"type": "function", "namespace": {"description": "d"}, "function": {"name": "foo", "parameters": {}}}
        with pytest.raises(ValueError, match="Tool namespace mapping must contain 'name'"):
            render_deepseek_v41_chat([{"role": "user", "content": "q"}], tools=[tool])

    def test_drop_thinking_is_disabled_with_tools(self):
        messages = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "reasoning_content": "old reasoning", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
        with_tools, _ = _render(messages, tools=[TOOL], thinking_mode="thinking")
        assert "old reasoning" in with_tools
        without_tools, _ = _render(messages, thinking_mode="thinking")
        assert "old reasoning" not in without_tools
        system_tools, _ = _render(
            [{"role": "system", "content": "s", "tools": [TOOL]}] + messages, thinking_mode="thinking"
        )
        assert "old reasoning" in system_tools


class TestDeepSeekV41ToolCalls:
    def test_tool_calls_render_as_dsml_blocks(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "f", "arguments": {"x": "s", "n": 3, "arr": [1, 2]}},
                    }
                ],
            },
        ]
        expected_block = (
            f"\n\n<{DSML} calls>\n"
            f'<{DSML} invoke name="f">\n'
            f'<{DSML} parameter name="x" string="true">s</{DSML} parameter>\n'
            f'<{DSML} parameter name="n" string="false">3</{DSML} parameter>\n'
            f'<{DSML} parameter name="arr" string="false">[1, 2]</{DSML} parameter>\n'
            f"</{DSML} invoke>\n"
            f"</{DSML} calls>"
        )
        text, mask = _render(messages, thinking_mode="chat")
        assert text == f"{BEGIN}{USER}Hi{ASSISTANT}</think>{expected_block}{END}"
        assert _supervised(text, mask) == f"{expected_block}{END}"

    def test_tool_call_string_arguments_are_rejected(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
            },
        ]
        with pytest.raises(ValueError, match="Tool call arguments must be a dict"):
            render_deepseek_v41_chat(messages, thinking_mode="chat")

    def test_tool_call_namespace_qualifies_the_name(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "namespace": "ns",
                        "function": {"name": "f", "arguments": {"x": "s"}},
                    }
                ],
            },
        ]
        text, _ = _render(messages, thinking_mode="chat")
        assert f'<{DSML} invoke name="ns::f">' in text


class TestDeepSeekV41ToolResults:
    def test_tool_results_reorder_to_the_tool_calls_order(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}},
                    {"id": "t2", "type": "function", "function": {"name": "g", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "t2", "content": "r2"},
            {"role": "tool", "tool_call_id": "t1", "content": "r1"},
            {"role": "assistant", "content": "done"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert text.endswith(
            f"{USER}<tool_result>r1</tool_result>\n\n<tool_result>r2</tool_result>{ASSISTANT}</think>done{END}"
        )
        assert _supervised(text, mask).endswith(f"</｜DSML｜ calls>{END}done{END}")

    def test_tool_result_content_blocks_render(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": [{"type": "text", "text": "r1"}, {"type": "image", "source": {"x": 1}}],
            },
            {"role": "assistant", "content": "done"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert f"{USER}<tool_result>r1\n\n{IMAGE}</tool_result>{ASSISTANT}</think>done{END}" in text
        _assert_region_mask(text, mask, f"<tool_result>r1\n\n{IMAGE}</tool_result>", False)


class TestDeepSeekV41TaskTransitions:
    def test_action_task_emits_assistant_and_task_tokens(self):
        messages = [
            {"role": "user", "content": "q", "task": "action"},
            {"role": "assistant", "content": "ans"},
        ]
        text, mask = _render(messages, thinking_mode="thinking")
        assert text == f"{BEGIN}{SYSTEM}{_budget_line(75)}{USER}q{ASSISTANT}<think><｜action｜>ans{END}"
        assert _supervised(text, mask) == f"ans{END}"
        _assert_region_mask(text, mask, f"{ASSISTANT}<think><｜action｜>", False)

    def test_other_task_emits_only_its_token(self):
        messages = [
            {"role": "user", "content": "q", "task": "query"},
            {"role": "assistant", "content": "ans"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert text == f"{BEGIN}{USER}q<｜query｜>ans{END}"
        assert _supervised(text, mask) == f"ans{END}"
        _assert_region_mask(text, mask, "<｜query｜>", False)

    def test_invalid_task_is_rejected(self):
        messages = [
            {"role": "user", "content": "q", "task": "bogus"},
            {"role": "assistant", "content": "ans"},
        ]
        with pytest.raises(ValueError, match="Invalid task"):
            render_deepseek_v41_chat(messages, thinking_mode="chat")


class TestDeepSeekV41MessageBranches:
    def test_wo_eos_omits_the_end_token(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "ok", "wo_eos": True},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert text == f"{BEGIN}{USER}Hi{ASSISTANT}</think>ok"
        assert _supervised(text, mask) == "ok"

    def test_latest_reminder_renders_its_token(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "latest_reminder", "content": "rem"},
            {"role": "assistant", "content": "ok"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert text == f"{BEGIN}{USER}Hi{ASSISTANT}</think>{REMINDER}remok{END}"
        assert _supervised(text, mask) == f"ok{END}"
        _assert_region_mask(text, mask, REMINDER, False)

    def test_system_response_format_renders_its_schema(self):
        messages = [
            {"role": "system", "content": "S", "response_format": {"type": "json_object"}},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "ok"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        expected = (
            f"{BEGIN}{SYSTEM}S\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to "
            f'reply:\n{{"type": "json_object"}}{USER}Hi{ASSISTANT}</think>ok{END}'
        )
        assert text == expected
        _assert_region_mask(text, mask, '{"type": "json_object"}', False)

    def test_user_content_blocks_render_text_and_images(self):
        messages = [
            {
                "role": "user",
                "content_blocks": [
                    {"type": "text", "text": "a"},
                    {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "text", "text": "b"},
                    {"type": "video", "path": "v"},
                ],
            },
            {"role": "assistant", "content": "ok"},
        ]
        text, mask = _render(messages, thinking_mode="chat")
        assert text == f"{BEGIN}{USER}a\n\n{IMAGE}\n\nb\n\n[Unsupported video]{ASSISTANT}</think>ok{END}"
        assert _supervised(text, mask) == f"ok{END}"

    def test_assistant_loss_false_masks_the_whole_turn(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "loss": False,
                "reasoning_content": "R",
                "content": "C",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}],
            },
        ]
        text, mask = _render(messages, thinking_mode="thinking")
        assert "R</think>C" in text and f"<{DSML} calls>" in text
        assert not any(mask)

    def test_assistant_loss_true_labels_reasoning_content_tool_calls_and_eos(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "reasoning_content": "R",
                "content": "C",
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}],
            },
        ]
        text, mask = _render(messages, thinking_mode="thinking")
        prefix = f"{BEGIN}{SYSTEM}{_budget_line(75)}{USER}Hi{ASSISTANT}<think>"
        assert text.startswith(prefix)
        generated = text[len(prefix) :]
        assert generated.startswith("R</think>C") and generated.endswith(END)
        assert _supervised(text, mask) == generated
        _assert_region_mask(text, mask, prefix, False)
