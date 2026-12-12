from uuid import uuid4

from openai import AsyncOpenAI, RateLimitError
from openai.types.chat import ChatCompletion


class GeminiClient(AsyncOpenAI):
    """Round-trip Gemini tool metadata across the course SDK's message conversion."""

    def __init__(self, *, tool_metadata, **kwargs):
        super().__init__(**kwargs)
        self.tool_metadata = tool_metadata

    async def post(self, path, *, body=None, **kwargs):
        if path != "/chat/completions":
            return await super().post(path, body=body, **kwargs)

        for message in body["messages"]:
            for call in message.get("tool_calls", []):
                if metadata := self.tool_metadata.get(call["id"]):
                    call["extra_content"] = metadata

        try:
            result = await super().post(path, body=body, **kwargs)
        except RateLimitError:
            if body.get("model") != "gemini-flash-latest":
                raise
            result = await super().post(
                path, body={**body, "model": "gemini-flash-lite-latest"}, **kwargs
            )
        if isinstance(result, ChatCompletion):
            for choice in result.choices:
                for call in choice.message.tool_calls or []:
                    # Gemini may reuse IDs across specialist runs in one conversation.
                    call.id = uuid4().hex
                    if metadata := getattr(call, "extra_content", None):
                        self.tool_metadata[call.id] = metadata
        return result
