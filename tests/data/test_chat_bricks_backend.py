"""The optional chat-bricks backend for chat tokenization (``chat_template.backend``)."""

import numpy as np
import pytest

from xllm.config import ChatTemplateConf
from xllm.data.data_types import Instance
from xllm.data.dataset_streamer.feature_builder.feature_builder import ChatTemplateFeatureBuilder
from xllm.data.dataset_streamer.templator.templator import (
    ChatTemplateError,
    tokenize_multiturn_template,
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_default_backend_is_hf():
    conf = ChatTemplateConf()
    assert conf.backend == "hf"
    assert conf.chat_bricks_template is None


def test_chat_bricks_backend_uses_template_name():
    conf = ChatTemplateConf(backend="chat_bricks", template_name="k2-horizon")
    assert conf.chat_bricks_template == "k2-horizon"


def test_template_name_is_ignored_by_hf_backend():
    assert ChatTemplateConf(template_name="k2-horizon").chat_bricks_template is None


def test_chat_bricks_backend_needs_template_name():
    with pytest.raises(ValueError):
        ChatTemplateConf(backend="chat_bricks")


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        ChatTemplateConf(backend="jinja")


# ---------------------------------------------------------------------------
# Default path is unchanged
# ---------------------------------------------------------------------------
class _RecordingTokenizer:
    bos_id = 1
    eos_id = 2
    use_bos = False

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": [5, 6, 7], "assistant_masks": [0, 1, 1]}


def test_default_path_calls_apply_chat_template():
    tokenizer = _RecordingTokenizer()
    sample = {"conversation": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]}
    result = tokenize_multiturn_template(sample, tokenizer, "chat_assistant", rng=np.random.RandomState(0))
    assert tokenizer.calls[0]["chat_template"] == "chat_assistant"
    assert result == {"input_ids": [5, 6, 7, 2], "target_mask": [False, True, True, True]}


# ---------------------------------------------------------------------------
# chat-bricks path against the official K2-Horizon template
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def k2_tokenizer():
    pytest.importorskip("chat_bricks")
    transformers = pytest.importorskip("transformers")
    from chat_bricks.registry.k2_horizon_template import K2_HORIZON_CHAT_TEMPLATE

    try:
        hf = transformers.AutoTokenizer.from_pretrained("IFM/K2-Horizon-7B", trust_remote_code=False)
    except Exception as error:  # no network and no local copy
        pytest.skip(f"K2-Horizon tokenizer not available: {error}")

    class Wrapper:
        """Stands in for HuggingFaceTokenizer with the official K2 template for every name."""

        _tokenizer = hf
        bos_id = hf.bos_token_id
        eos_id = hf.eos_token_id
        use_bos = False

        def apply_chat_template(self, conversation, **kwargs):
            kwargs["chat_template"] = K2_HORIZON_CHAT_TEMPLATE
            return hf.apply_chat_template(conversation, **kwargs)

    return Wrapper()


SAMPLES = [
    [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "reasoning_content": "Greet.", "content": "Hello!"},
    ],
    [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "reasoning_content": "Add.", "content": "4"},
        {"role": "user", "content": "3+3?"},
        {"role": "assistant", "reasoning_content": "Add again.", "content": "6"},
    ],
]


@pytest.mark.parametrize("conversation", SAMPLES)
def test_backends_give_the_same_tokens(conversation, k2_tokenizer):
    sample = {"conversation": conversation}
    hf = tokenize_multiturn_template(sample, k2_tokenizer, "chat_assistant", rng=np.random.RandomState(0))
    cb = tokenize_multiturn_template(
        sample, k2_tokenizer, "chat_assistant", rng=np.random.RandomState(0),
        chat_bricks_template="k2-horizon",
    )
    assert cb["input_ids"] == hf["input_ids"]
    # Known difference: the official template trains the opening "<ifm|think>\n" of each
    # assistant turn; chat-bricks treats it as prompt, since the generation prompt ends with it.
    tokens = k2_tokenizer._tokenizer.convert_ids_to_tokens(hf["input_ids"])
    differ = [i for i, (a, b) in enumerate(zip(hf["target_mask"], cb["target_mask"])) if a != b]
    assert all(hf["target_mask"][i] and not cb["target_mask"][i] for i in differ)
    assert all(tokens[i] == "<ifm|think>" or tokens[i - 1] == "<ifm|think>" for i in differ)


def test_chat_bricks_rejection_skips_the_record(k2_tokenizer):
    builder = ChatTemplateFeatureBuilder("chat_assistant", chat_bricks_template="k2-horizon")
    instance = Instance(
        raw_data={"conversation": [{"role": "narrator", "content": "x"}]},
        filename="chat.jsonl",
        file_pos=0,
        line_num=1,
    )
    assert builder.build(instance, k2_tokenizer) is None


def test_chat_bricks_rejection_is_a_chat_template_error(k2_tokenizer):
    with pytest.raises(ChatTemplateError):
        tokenize_multiturn_template(
            {"conversation": [{"role": "narrator", "content": "x"}]},
            k2_tokenizer, "chat_assistant", rng=np.random.RandomState(0),
            chat_bricks_template="k2-horizon",
        )


@pytest.mark.parametrize(
    "installed, message",
    [(None, "needs the chat-bricks package"), ("0.1.5", "needs chat-bricks>=0.2.0, found 0.1.5")],
)
def test_config_refuses_a_missing_or_old_chat_bricks(monkeypatch, installed, message):
    import importlib.metadata

    def version(name):
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(ValueError, match=message):
        ChatTemplateConf(backend="chat_bricks", template_name="k2-horizon")
    ChatTemplateConf()  # the hf backend does not need chat-bricks
