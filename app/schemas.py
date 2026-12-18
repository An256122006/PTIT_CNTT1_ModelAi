"""Pydantic schemas for OpenAI-compatible and convenience Q&A endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Single message in OpenAI chat format."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: Union[str, List[Dict[str, Any]], None] = ""
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions request body."""

    model_config = ConfigDict(extra="allow")

    model: Optional[str] = Field(
        default=None,
        description="Model ID or Ollama model name (defaults to default_model in models.yaml).",
    )
    messages: List[ChatMessage] = Field(..., min_length=1)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    seed: Optional[int] = None
    response_format: Optional[Dict[str, Any]] = None
    user: Optional[str] = None


class SimpleAskRequest(BaseModel):
    """Lightweight Q&A request for quick curl usage (/v1/ask)."""

    question: str = Field(..., min_length=1, description="The question or prompt to ask.")
    model: Optional[str] = Field(
        default=None,
        description="Optional model alias or Ollama tag (uses default_model if omitted).",
    )
    system: Optional[str] = Field(
        default=None,
        description="Optional system instruction (e.g. language or role).",
    )
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)


class SimpleAskResponse(BaseModel):
    """Clean JSON response from /v1/ask."""

    model: str
    backend: str
    answer: str
    reasoning: Optional[str] = None
    continued_by: Optional[List[str]] = None
    models_chain: Optional[List[str]] = None
    usage: Optional[Dict[str, Any]] = None
    latency_ms: int


class PullModelRequest(BaseModel):
    """Admin request to pull a model into Ollama."""

    model: str = Field(..., min_length=1, examples=["qwen2.5:7b", "llama3.1:8b"])
    stream: bool = Field(
        default=False,
        description="If true, streams NDJSON download progress from Ollama.",
    )
