"""Provider boundary and Claude Messages API adapter."""
import json
import logging
from collections.abc import Iterator
from typing import Protocol

import httpx

from app.config import Settings


class ProviderError(Exception):
    """Safe client-facing generation failure."""


class Provider(Protocol):
    """Implement one streaming method to replace Claude."""

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Yield assistant text deltas."""
        ...


class Claude:
    """Consume Claude's streaming API for both response modes."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Reject truncated streams and avoid exposing provider details."""
        key = self.cfg.anthropic_api_key.get_secret_value()
        if not key:
            raise ProviderError("Set ANTHROPIC_API_KEY in .env and restart.")
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = {"model": self.cfg.claude_model, "max_tokens": 1200, "stream": True,
                "system": system, "messages": [{"role": "user", "content": prompt}]}
        try:
            with httpx.stream("POST", "https://api.anthropic.com/v1/messages",
                              headers=headers, json=body, timeout=60) as response:
                response.raise_for_status()
                seen = False
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    kind = event["type"]
                    if kind == "error":
                        break
                    if kind == "content_block_delta" and event["delta"]["type"] == "text_delta":
                        token = event["delta"]["text"]
                        seen |= bool(token.strip())
                        yield token
                    if kind == "message_stop" and seen:
                        return
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logging.getLogger(__name__).warning("Claude request failed: %s", type(exc).__name__)
            raise ProviderError("Claude request failed. Check key, model, quota and connection.") from exc
        raise ProviderError("Claude returned an incomplete response.")


class Gemini:
    """Stream Gemini responses for both rewrites and grounded answers."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Read text parts, skipping internal reasoning and blocked outputs."""
        from dotenv import dotenv_values
        from app.config import ROOT

        key = self.cfg.gemini_api_key.get_secret_value()
        if not key:
            key = dotenv_values(ROOT / ".env").get("GEMINI_API_KEY")
        if not key:
            raise ProviderError("Set GEMINI_API_KEY in .env and save the file.")
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.cfg.gemini_model}:streamGenerateContent?alt=sse")
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        seen = False
        try:
            with httpx.stream("POST", url, headers={"x-goog-api-key": key},
                              json=body, timeout=90) as response:
                if response.status_code == 429:
                    raise ProviderError("Gemini quota or rate limit reached. Try again later.")
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:])
                    if "error" in event or event.get("promptFeedback", {}).get("blockReason"):
                        raise ProviderError("Gemini could not process this request.")
                    for candidate in event.get("candidates", []):
                        for part in candidate.get("content", {}).get("parts", []):
                            if part.get("text") and not part.get("thought"):
                                seen |= bool(part["text"].strip())
                                yield part["text"]
                        if candidate.get("finishReason") == "STOP" and seen:
                            return
        except httpx.TimeoutException as exc:
            raise ProviderError("Gemini timed out. Please retry.") from exc
        except httpx.ConnectError as exc:
            if "10013" in str(exc):
                raise ProviderError(
                    "Windows blocked the Gemini connection (10013). "
                    "Run Start Assistant.cmd from File Explorer in a network-enabled session."
                ) from exc
            raise ProviderError("Could not connect to Gemini. Check network, DNS and TLS settings.") from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            detail = {
                400: "Check the API key and request settings.",
                401: "Check GEMINI_API_KEY in .env.",
                403: "Check the API key's permissions and project access.",
                404: "Check GEMINI_MODEL in .env and its availability for your account.",
            }.get(code, "Try again later." if code >= 500 else "Check the provider settings.")
            raise ProviderError(f"Gemini returned HTTP {code}. {detail}") from exc
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            logging.getLogger(__name__).warning("Gemini failure: %s", type(exc).__name__)
            raise ProviderError("Gemini response could not be read. Please retry.") from exc
        raise ProviderError("Gemini returned an incomplete or blocked response.")


class Groq:
    """Use Groq chat completions for answering and standalone rewrites."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg

    def stream(self, system: str, prompt: str) -> Iterator[str]:
        """Yield visible assistant text and reject incomplete generations."""
        key = self.cfg.groq_api_key.get_secret_value().strip()
        if not key:
            raise ProviderError("Set GROQ_API_KEY in .env and restart the app.")
        body = {"model": self.cfg.groq_model, "stream": True,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": prompt}]}
        seen = False
        try:
            with httpx.stream("POST", "https://api.groq.com/openai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}"}, json=body,
                              timeout=90) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        if seen:
                            return
                        break
                    event = json.loads(data)
                    if "error" in event:
                        break
                    for choice in event.get("choices", []):
                        if choice.get("finish_reason") not in (None, "stop"):
                            raise ProviderError("Groq stopped early. Try a shorter question.")
                        token = choice.get("delta", {}).get("content")
                        if token:
                            seen |= bool(token.strip())
                            yield token
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            message = {401: "Check GROQ_API_KEY and restart.",
                       403: "Check your Groq project permissions.",
                       404: "Check GROQ_MODEL in .env.",
                       429: "Rate limit reached. Please wait before retrying.",
                       413: "Reduce top_k or shorten the question."}
            raise ProviderError(f"Groq HTTP {code}. " + message.get(code, "Check the model and retry.")) from exc
        except httpx.RequestError as exc:
            if "10013" in str(exc):
                detail = "Windows blocked this server's outbound connection (10013)."
            elif isinstance(exc, httpx.TimeoutException):
                detail = "The request timed out. Retry in a moment."
            elif "CERTIFICATE_VERIFY_FAILED" in str(exc):
                detail = "TLS certificate verification failed. Check the system clock and network certificate settings."
            else:
                detail = f"Network failure ({type(exc).__name__}). Check internet or proxy settings."
            raise ProviderError("Groq chat failed. " + detail) from exc
        except (ValueError, AttributeError, TypeError) as exc:
            raise ProviderError("Unable to read the Groq response.") from exc
        raise ProviderError("Groq returned an empty or incomplete response.")
