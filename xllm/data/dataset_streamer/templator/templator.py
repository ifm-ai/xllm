import copy
import json
import os
from typing import Any, Dict, List, Optional

from xllm.data.dataset_streamer.tokenizer import Tokenizer

try:
    from jinja2.exceptions import TemplateError as _JinjaTemplateError
except ImportError:  # jinja2 is only needed for chat templates
    class _JinjaTemplateError(Exception):
        pass

# Errors that mean "this sample cannot be rendered by the chat template" (bad or unusual
# data): jinja errors (including the template's own raise_exception) and malformed fields.
# They are deterministic, so every rank skips the same samples.
# Anything else (e.g. ValueError / AttributeError from transformers internals, such as the
# AssistantTracker thread-safety bug) is NOT a data problem and must propagate: silently
# skipping it made the skipped samples depend on thread timing and desynchronized TP ranks.
_EXPECTED_TEMPLATE_ERRORS = (_JinjaTemplateError, TypeError, KeyError)

# The chat-bricks backend (optional) reports the same kind of data problems with its own
# errors: a malformed conversation, a template argument it does not accept, or an assistant
# turn that does not fit the thinking setting. They are deterministic too.
try:
    from chat_bricks import ConversationError, PrefillMismatchError, TemplateArgumentError
except ImportError:  # chat-bricks is only needed for chat_template.backend "chat_bricks"
    pass
else:
    _EXPECTED_TEMPLATE_ERRORS += (ConversationError, PrefillMismatchError, TemplateArgumentError)


class Templator:
    def render(self, raw_record: Any) -> str:
        """Render a raw record into a single text string."""
        raise NotImplementedError


class SimpleJsonlTemplator(Templator):
    """
    Pretraining templator: extract a text field from a JSON record.
    All tokens contribute to the loss.
    """

    def __init__(self, content_key: str):
        self.content_key = content_key

    def render(self, raw_record: Any) -> str:
        if not isinstance(raw_record, dict):
            raise TypeError(f"Expected a JSON object, got {type(raw_record).__name__}")
        if self.content_key not in raw_record:
            raise KeyError(f"Missing required text key {self.content_key!r}")
        text = raw_record[self.content_key]
        if not isinstance(text, str):
            raise TypeError(
                f"Expected {self.content_key!r} to contain a string, got {type(text).__name__}"
            )
        return text


IGNORE_INDEX = -100

SYSTEM = (
    "You are K2, a helpful assistant created by Mohamed bin Zayed University of Artificial Intelligence "
    "(MBZUAI) Institute of Foundation Models (IFM)."
)

TOOL_PRESENTATION_FORMATS = None
TOOL_CALL_FORMATS = None


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if value is None:
        raise RuntimeError(f"Environment variable {name} is not set")
    return value


def _field(obj: Any, name: str) -> Any:
    if hasattr(obj, name):
        return getattr(obj, name)
    return obj[name]


def _repair_tool_schema(conversation: List[Dict[str, Any]]) -> None:
    if not conversation:
        return
    for tool in conversation[0].get("tools", []):
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        params = fn.get("parameters") if isinstance(fn, dict) else None
        if isinstance(params, dict):
            if params.get("required", False) is None:
                params.pop("required", None)
            props = params.get("properties")
            if isinstance(props, dict):
                for key, value in list(props.items()):
                    if value is None:
                        props[key] = {}


def _detect_think_key(conversation: List[Dict[str, Any]]) -> str:
    for turn in conversation:
        if turn.get("role") != "assistant":
            continue
        for key in ("think", "think_fast", "think_faster"):
            if key in turn:
                return key
    return "think"


class ChatTemplateError(RuntimeError):
    """A record could not be rendered by the configured chat template."""


def _tokenize(
    conversation: List[Dict[str, Any]],
    tokenizer: Tokenizer,
    text_format: str,
    kwargs: Dict[str, Any],
    chat_bricks_template: Optional[str],
) -> Any:
    """Token ids and assistant mask of a prepared conversation.

    By default the tokenizer's chat template named ``text_format`` does it. With
    ``chat_bricks_template`` set, that chat-bricks template does it instead, returning the
    same two fields.
    """
    if chat_bricks_template is None:
        return tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=False,
            return_assistant_tokens_mask=True,
            return_dict=True,
            chat_template=text_format,
            **kwargs,
        )
    from chat_bricks.utils import tokenize_conversation

    # chat-bricks works on the Hugging Face tokenizer that xllm's tokenizer wraps.
    out = tokenize_conversation(
        conversation,
        tokenizer._tokenizer,
        chat_bricks_template,
        max_length=None,
        return_tensors=None,
        **kwargs,
    )
    return {"input_ids": out["input_ids"], "assistant_masks": out["action_mask"]}


def apply_chat_template_randomized(
    conversation: List[Dict[str, Any]],
    tokenizer: Tokenizer,
    text_format: str,
    rng: Optional[Any] = None,
    chat_bricks_template: Optional[str] = None,
) -> Any:
    """
    dl1-compatible HF chat-template path for BBQ mid data.

    The old dataloader called tokenizer.apply_chat_template for chat_assistant
    records so tokenizer templates could handle fields such as think/tools.
    Keep that behavior here instead of reconstructing ChatML by hand.
    """
    if rng is None:
        import numpy as np
        rng = np.random.RandomState()
    if not isinstance(conversation, list):
        raise ChatTemplateError(
            f"conversation must be a list, got {type(conversation).__name__}"
        )
    conversation = copy.deepcopy(conversation)
    if not conversation:
        raise ChatTemplateError("conversation is empty")
    for turn_idx, turn in enumerate(conversation):
        if not isinstance(turn, dict):
            raise ChatTemplateError(
                f"conversation turn {turn_idx} must be an object, got {type(turn).__name__}"
            )
        if not isinstance(turn.get("role"), str) or not turn["role"]:
            raise ChatTemplateError(f"conversation turn {turn_idx} has no valid role")

    tools = conversation[0].get("tools")
    if tools:
        if not isinstance(tools, list):
            raise ChatTemplateError(
                f"conversation tools must be a list, got {type(tools).__name__}"
            )
        if any(not isinstance(tool, dict) for tool in tools):
            raise ChatTemplateError("every conversation tool must be an object")

    do_insert_system_prompt = rng.random() < 0.0001
    tools_to_insert = []
    do_insert_tools = len(tools_to_insert) > 0

    if conversation[0]["role"] == "system":
        if do_insert_system_prompt and not conversation[0].get("content", False):
            conversation[0]["content"] = SYSTEM
        if do_insert_tools and not conversation[0].get("tools", False):
            conversation[0]["tools"] = tools_to_insert
    elif do_insert_system_prompt or do_insert_tools:
        new_system_message: Dict[str, Any] = {"role": "system"}
        if do_insert_system_prompt:
            new_system_message["content"] = SYSTEM
        if do_insert_tools:
            new_system_message["tools"] = tools_to_insert
        conversation.insert(0, new_system_message)

    has_tools = bool(conversation[0].get("tools", False))
    if has_tools:
        # load Tool format
        global TOOL_PRESENTATION_FORMATS
        global TOOL_CALL_FORMATS
        if TOOL_PRESENTATION_FORMATS is None:
            assert TOOL_CALL_FORMATS is None
            TOOL_PRESENTATION_FORMATS = json.loads(_require_env("TOOL_PRESENTATION_FORMATS"))
            TOOL_CALL_FORMATS = json.loads(_require_env("TOOL_CALL_FORMATS"))

        if rng.random() < 0.0001:
            for i, tool in enumerate(conversation[0]["tools"]):
                if not ("type" in tool and tool["type"] == "function"):
                    conversation[0]["tools"][i] = {"type": "function", "function": tool}
        tool_presentation_format = TOOL_PRESENTATION_FORMATS[rng.randint(len(TOOL_PRESENTATION_FORMATS))]
        tool_call_format = TOOL_CALL_FORMATS[rng.randint(len(TOOL_CALL_FORMATS))]
        kwargs = {
            "tool_presentation_format": tool_presentation_format,
            "tool_call_format": tool_call_format,
        }
    else:
        kwargs = {}

    try:
        return _tokenize(conversation, tokenizer, text_format, kwargs, chat_bricks_template)
    except _EXPECTED_TEMPLATE_ERRORS as initial_error:
        if not has_tools:
            raise ChatTemplateError(f"chat template rendering failed: {initial_error}") from initial_error
        _repair_tool_schema(conversation)
        try:
            return _tokenize(conversation, tokenizer, text_format, kwargs, chat_bricks_template)
        except _EXPECTED_TEMPLATE_ERRORS as retry_error:
            raise ChatTemplateError(
                f"chat template rendering failed after tool-schema repair: {initial_error}"
            ) from retry_error


def tokenize_multiturn_template(
    sample: Dict[str, Any],
    tokenizer: Tokenizer,
    text_format: str,
    conversation_key: str = "conversation",
    rng: Optional[Any] = None,
    chat_bricks_template: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(sample, dict):
        raise ChatTemplateError(f"Expected a JSON object, got {type(sample).__name__}")
    if conversation_key not in sample:
        raise ChatTemplateError(f"Missing required conversation key {conversation_key!r}")

    conversations = sample[conversation_key]
    tokenized_output = apply_chat_template_randomized(
        conversations, tokenizer, text_format, rng=rng, chat_bricks_template=chat_bricks_template
    )
    input_ids = _field(tokenized_output, "input_ids")
    assistant_masks = _field(tokenized_output, "assistant_masks")

    target_mask = [mask == 1 for mask in assistant_masks]

    # add BOS & EOS
    input_ids = list(input_ids) + [tokenizer.eos_id]
    target_mask = target_mask + [True]
    if tokenizer.use_bos:
        input_ids.insert(0, tokenizer.bos_id)
        # The mask value at a document's first position is never used as a target:
        # the packer builds targets from positions 1..seq_len (y = tokens[1:], masks =
        # target_mask[1:]), and for documents packed after the first one it forces
        # target_mask[0] = False so EOS of the previous document never predicts BOS.
        target_mask.insert(0, True)

    return {
        "input_ids": input_ids,
        "target_mask": target_mask,
    }
