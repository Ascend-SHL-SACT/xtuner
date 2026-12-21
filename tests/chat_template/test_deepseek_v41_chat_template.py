"""DeepSeek-V4.1 chat template against the official tokenizer's template.

The official renderer is ``tokenizer.apply_chat_template`` of the model
repository. A test compares XTuner's public tokenize path with it token by
token: the same token ids, and labels only on what the model generates.
"""

import os

import pytest
from transformers import AutoTokenizer

from xtuner.v1.data_proto.messages import DeepSeekV41ChatMessages
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.sft_tokenize_fn.openai import OpenaiTokenizeFunctionConfig
from xtuner.v1.utils import IGNORE_INDEX

DEEPSEEK_V41_PATH = os.environ.get("DEEPSEEK_V41_PATH")

USER = {"role": "user", "content": "Hi"}
ANSWER = {"role": "assistant", "content": "Hello!"}
SYSTEM = {"role": "system", "content": "Be brief."}

CONVERSATIONS = {
    "user-assistant": [USER, ANSWER],
    "multi-turn": [USER, ANSWER, {"role": "user", "content": "Again?"}, {"role": "assistant", "content": "Fine."}],
    "leading-system": [SYSTEM, USER, ANSWER],
    "system-in-the-middle": [USER, ANSWER, {"role": "system", "content": "Note."}, ANSWER],
    "consecutive-users": [USER, {"role": "user", "content": "Second"}, ANSWER],
    "empty-content": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
    "content-blocks": [
        {"role": "user", "content": [{"type": "text", "text": "Part one"}, {"type": "text", "text": "Part two"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "List answer"}]},
    ],
    "unicode-and-special-tokens": [
        {"role": "user", "content": "café ünïcode <｜User｜> "},
        {"role": "assistant", "content": "Answer: <｜end▁of▁sentence｜> done."},
    ],
    "reasoning": [USER, {"role": "assistant", "content": "Answer", "reasoning_content": "Let me think."}],
    "earlier-reasoning": [
        USER,
        {"role": "assistant", "content": "Old", "reasoning_content": "Old reasoning."},
        {"role": "user", "content": "New"},
        {"role": "assistant", "content": "New answer"},
    ],
}
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
END = "<｜end▁of▁sentence｜>"


@pytest.fixture(scope="module")
def tokenizer():
    path = DEEPSEEK_V41_PATH
    if path is None:
        pytest.skip("Set DEEPSEEK_V41_PATH to the DeepSeek-V4.1 model directory.")
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


@pytest.fixture(scope="module")
def tokenize(tokenizer):
    return OpenaiTokenizeFunctionConfig(chat_template="deepseek_v41").build(tokenizer=tokenizer)


def _assistant_turn(tokenizer, answer):
    """The tokens of one assistant turn that carry loss: its closing think tag, its
    answer and its end-of-sentence token. The default mode opens a turn with the
    tag that closes the reasoning block."""
    close_think = tokenizer.convert_tokens_to_ids("</think>")
    end = tokenizer.convert_tokens_to_ids(END)
    return [close_think] + tokenizer(answer, add_special_tokens=False)["input_ids"] + [end]


def _official_ids(tokenizer, messages, **kwargs):
    return [int(token) for token in tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)["input_ids"]]


def _rendered(tokenizer, messages, **kwargs):
    """The ids and labels of the message class, which takes the template's settings."""
    output = DeepSeekV41ChatMessages(messages=messages).tokenize(tokenizer, **kwargs)
    return [int(token) for token in output["input_ids"]], [int(label) for label in output["labels"]]


def _xtuner(tokenize, messages):
    """The ids and labels of the public tokenize path, with the template's default settings."""
    output = tokenize({"messages": messages})
    data = getattr(output, "data", output)
    return [int(token) for token in data["input_ids"]], [int(label) for label in data["labels"]]


class TestDeepSeekV41ChatTemplate:
    def test_is_registered_with_its_stop_token(self):
        assert CHAT_TEMPLATE_MAP["deepseek_v41"].stop_words == [END]

    @pytest.mark.parametrize("name", sorted(CONVERSATIONS))
    @pytest.mark.parametrize("thinking_mode", ["chat", "thinking"])
    @pytest.mark.parametrize("add_generation_prompt", [False, True])
    def test_token_ids_match_the_official_template(self, tokenizer, name, thinking_mode, add_generation_prompt):
        messages = CONVERSATIONS[name]
        settings = {"thinking_mode": thinking_mode, "add_generation_prompt": add_generation_prompt}
        assert _rendered(tokenizer, messages, **settings)[0] == _official_ids(tokenizer, messages, **settings)

    @pytest.mark.parametrize("effort", EFFORTS)
    def test_every_reasoning_effort_matches_the_official_template(self, tokenizer, effort):
        messages = CONVERSATIONS["reasoning"]
        settings = {"thinking_mode": "thinking", "reasoning_effort": effort}
        assert _rendered(tokenizer, messages, **settings)[0] == _official_ids(tokenizer, messages, **settings)

    def test_public_path_matches_the_official_defaults(self, tokenizer, tokenize):
        """The public tokenize path renders the official template's default settings."""
        for name, messages in CONVERSATIONS.items():
            assert _xtuner(tokenize, messages)[0] == _official_ids(tokenizer, messages), name

    def test_labels_are_token_ids_or_ignored(self, tokenize):
        for name, messages in CONVERSATIONS.items():
            input_ids, labels = _xtuner(tokenize, messages)
            assert len(input_ids) == len(labels), name
            assert all(label in (IGNORE_INDEX, token) for token, label in zip(input_ids, labels)), name

    def test_assistant_output_has_loss_by_default(self, tokenizer, tokenize):
        input_ids, labels = _xtuner(tokenize, [USER, ANSWER])
        supervised = [token for token, label in zip(input_ids, labels) if label != IGNORE_INDEX]
        assert supervised == _assistant_turn(tokenizer, "Hello!")

    def test_loss_false_masks_the_whole_assistant_message(self, tokenize):
        input_ids, labels = _xtuner(tokenize, [USER, dict(ANSWER, loss=False)])
        assert labels == [IGNORE_INDEX] * len(input_ids)

    def test_prompt_is_masked(self, tokenizer, tokenize):
        """The system message, the user text, the role tokens and the budget get no loss."""
        input_ids, labels = _xtuner(tokenize, [SYSTEM, {"role": "user", "content": "SECRET USER TEXT"}, ANSWER])
        supervised = [token for token, label in zip(input_ids, labels) if label != IGNORE_INDEX]
        assert supervised == _assistant_turn(tokenizer, "Hello!")
        text = tokenizer.decode(input_ids)
        assert "SECRET USER TEXT" in text and "Be brief." in text and "Reasoning Effort: 75" in text

    def test_every_assistant_message_closes_with_a_supervised_end_token(self, tokenizer, tokenize):
        messages = CONVERSATIONS["multi-turn"]
        input_ids, labels = _xtuner(tokenize, messages)
        end = tokenizer.convert_tokens_to_ids(END)
        assert labels[-1] == end and labels.count(end) == 2

    def test_generation_prompt_is_masked(self, tokenizer):
        input_ids, labels = _rendered(tokenizer, [USER], add_generation_prompt=True)
        assert labels == [IGNORE_INDEX] * len(input_ids)
        assert tokenizer.decode(input_ids).endswith("<｜Assistant｜><think>")

    def test_reasoning_is_dropped_before_the_last_turn(self, tokenizer):
        """With ``drop_thinking`` on, an earlier assistant's reasoning is left out."""
        dropped_ids, _ = _rendered(tokenizer, CONVERSATIONS["earlier-reasoning"])
        assert "Old reasoning." not in tokenizer.decode(dropped_ids)
        kept_ids, _ = _rendered(tokenizer, CONVERSATIONS["earlier-reasoning"], drop_thinking=False)
        assert "Old reasoning." in tokenizer.decode(kept_ids)

    def test_image_token_in_text_is_rejected(self, tokenizer):
        with pytest.raises(ValueError, match="image special token"):
            _rendered(tokenizer, [{"role": "user", "content": "Look <｜deepseek_image｜> here"}])
