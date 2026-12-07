"""
OpenAI Chat Completions wire format (the subset localforge supports).

Unknown request fields are ignored, as OpenAI SDKs send many optional ones. Fields that would
change the answer and that localforge can't honour (n > 1, tools, JSON mode) are rejected with
a 400 instead of being silently ignored. See src/api/openai_compat.py.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from src.models.schemas import DEFAULT_MODEL


class ContentPart(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str
    text: Optional[str] = None


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Union[str, list[ContentPart], None] = None


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = Field(default=DEFAULT_MODEL, description="Any localforge model name, e.g. 'gemma4:12b' or 'ollama/qwen2.5:7b'")
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=32768)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=32768, description="Preferred over max_tokens if both are set")
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    n: int = 1
    tools: Optional[list] = None
    response_format: Optional[dict] = None
    reasoning_effort: Optional[str] = Field(default=None, description="'none' turns thinking off; any other value turns it on")
    think: Optional[bool] = Field(default=None, description="localforge extension; overrides reasoning_effort")


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str
    reasoning_content: Optional[str] = Field(default=None, description="The model's reasoning, for thinking models")


class Choice(BaseModel):
    index: int = 0
    message: AssistantMessage
    finish_reason: Literal["stop", "length"]


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletion(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage
    timings: Optional[dict] = Field(default=None, description="localforge extension: load/prefill/decode timings")
