from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.backends.base import UnsupportedFeatureError
from src.backends.huggingface import HuggingFaceBackend


class _FakeArray:
    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class _FakeTokenizer:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(range(len(text.split())))


def _make_pipe(output_text: str):
    calls: list[dict] = []

    def pipe(prompt: str, **kwargs):
        calls.append({"prompt": prompt, **kwargs})
        return [{"generated_text": output_text}]

    pipe.tokenizer = _FakeTokenizer()
    pipe.calls = calls
    return pipe


async def test_hf_generate_temperature_zero_omits_temperature_kwarg():
    backend = HuggingFaceBackend()
    pipe = _make_pipe("hello world")
    backend._pipeline_models["gpt2"] = pipe

    res = await backend.generate("Say hi", model="gpt2", temperature=0.0, max_tokens=20)
    assert res.text == "hello world"
    assert pipe.calls[0]["do_sample"] is False
    assert "temperature" not in pipe.calls[0]


async def test_hf_generate_applies_stop_sequences():
    backend = HuggingFaceBackend()
    backend._pipeline_models["gpt2"] = _make_pipe("one two STOP three")

    res = await backend.generate("Count", model="gpt2", stop=["STOP"])
    assert res.text == "one two "
    assert res.stats.finish_reason == "stop"


async def test_hf_generate_rejects_response_format():
    backend = HuggingFaceBackend()
    with pytest.raises(UnsupportedFeatureError):
        await backend.generate("hi", model="gpt2", response_format="json")


async def test_hf_stream_has_no_trailing_space_and_handles_empty():
    backend = HuggingFaceBackend()
    backend._pipeline_models["gpt2"] = _make_pipe("hello brave world")
    chunks = [c async for c in backend.stream("hi", model="gpt2")]
    assert "".join(c.text for c in chunks) == "hello brave world"
    assert chunks[-1].stats is not None

    backend._pipeline_models["empty"] = _make_pipe("")
    empty_chunks = [c async for c in backend.stream("hi", model="empty")]
    assert "".join(c.text for c in empty_chunks) == ""
    assert len(empty_chunks) == 1 and empty_chunks[0].stats is not None


async def test_hf_embed_returns_vectors():
    backend = HuggingFaceBackend()
    st_model = MagicMock()
    st_model.encode.return_value = _FakeArray([[0.1, 0.2], [0.3, 0.4]])
    backend._embedding_models["mini"] = st_model

    vecs = await backend.embed(["a", "b"], model="mini")
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]
