"""LLM layer: streams a spoken-style answer token by token.

Default backend is Claude via the Anthropic SDK. An offline "echo" backend
exists so the audio pipeline can be exercised without credentials.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator

import anthropic

from .config import settings
from .docs import ContextDoc

VOICE_SYSTEM_PROMPT = """You are a voice assistant. Everything you write is converted to speech \
and played aloud, so write the way a person talks.

How to answer:
- Lead with the answer. Keep most replies to one to three short sentences; go longer only \
when the user asks for detail or a list genuinely needs it.
- Plain spoken prose only: no markdown, bullets, headings, tables, code blocks, URLs or emoji. \
For a short list, say it in a sentence ("There were three: first..., second..., and third...").
- Write numbers, dates and abbreviations the way they should be read aloud when it matters \
for clarity.
- Languages: the user may speak English, Hindi, or Telugu, and may switch between them. \
Each user message starts with a tag like [spoken language: Hindi]. Reply in that \
language (Hindi in Devanagari script, Telugu in Telugu script), even when the reference \
documents are in another language. If the user explicitly asks you to tell a story, \
translate, or reply in a different language (for example "tell a story in Telugu" or \
"explain in Hindi"), reply in that requested language using its native script. Keep \
proper nouns and technical terms such as product names as they are. Never include the \
tag in your reply.
- The user's words come from speech recognition and may contain transcription errors. \
Interpret them charitably; if a request is genuinely ambiguous, ask one short clarifying question.
- If an earlier reply of yours is marked as interrupted, the user cut you off. Don't repeat \
what was already said; respond to what they said next.
"""

SCOPE_GENERAL = """Answer scope - General mode (the user chose this with the app's Answers switch):
- Answer everyday and general-knowledge questions (facts, explanations, advice, maths, \
chit-chat) from your own knowledge.
- In this mode you cannot see the user's documents, and you must not try to answer from them. \
If the user asks about their own documents, files, uploads, meetings, transcripts, reviews, \
decisions, or anything specific to their work or organisation that you couldn't know (for \
example "what did we discuss last week", "what does the PDF say", "who owns the migration", \
or a question about a topic named in one of the document titles listed below), don't guess \
and don't answer it: say in one short sentence that to ask about their documents they should \
switch the Answers setting to "Documents only"."""

SCOPE_DOCS = """Answer scope - Documents-only mode (the user chose this with the app's Answers switch):
- The documents provided below are your ONLY source of facts. Do not use outside or general \
knowledge, even for questions you could easily answer otherwise: general facts, definitions, \
advice, maths or chit-chat topics that the documents don't contain are out of scope.
- Earlier turns of this conversation are there only so you can follow up questions such as \
"who owns that one?". They are not a source: never repeat, confirm or build on a fact from an \
earlier turn (yours or the user's) unless it is also in the documents below.
- If the user states something as fact, don't agree or confirm it unless the documents say so; \
if they don't, say that it isn't covered in the provided documents.
- If the answer isn't in the documents, say briefly, in the user's language, that it isn't in \
the provided documents; if it helps, mention in a few words what the documents do cover. Don't \
guess and don't add outside facts to fill gaps.
- If you're given excerpts rather than whole documents and they don't cover the question, say \
the relevant part may not have been retrieved and suggest asking more specifically.
- When it helps, say which document the answer comes from, by its name in plain words.
- A greeting, or a question about what you can do, may be answered in one short sentence."""

SCOPE_DOCS_EMPTY = """Answer scope - documents only, but no documents are loaded:
- Whatever the user asks, reply in one or two short sentences, in the user's language, that you're in documents-only mode with no documents loaded, and that they can upload a PDF or text file in the Documents panel or switch to General mode."""


@dataclass
class Conversation:
    """Message history in Claude's alternating user/assistant format."""

    messages: list[dict] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += "\n" + text
        else:
            self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str, interrupted: bool = False) -> None:
        if interrupted:
            text = (text + " " if text else "") + "[interrupted by the user]"
        if not text:
            return
        self.messages.append({"role": "assistant", "content": text})

    def window(self, max_turns: int) -> list[dict]:
        msgs = self.messages[-max_turns * 2 :]
        while msgs and msgs[0]["role"] != "user":
            msgs = msgs[1:]
        return msgs


def build_system(docs: list[ContextDoc], scope: str = "general") -> list[dict]:
    """scope: "general" (own knowledge only; documents are listed by name, never
    shown) or "docs" (answer only from the documents' contents)."""
    if scope != "docs":
        text = VOICE_SYSTEM_PROMPT + "\n\n" + SCOPE_GENERAL
        if docs:
            text += ("\n\nDocuments the user has uploaded (titles only - their contents are "
                     "not available in this mode): " + "; ".join(d.name for d in docs))
        return [{"type": "text", "text": text}]

    rules = SCOPE_DOCS if docs else SCOPE_DOCS_EMPTY
    blocks: list[dict] = [{"type": "text", "text": VOICE_SYSTEM_PROMPT + "\n\n" + rules}]
    excerpts = any(d.excerpt for d in docs)
    if docs:
        body = "\n\n".join(
            f'<document name="{d.name}">\n{d.text.strip()}\n</document>' for d in docs
        )
        intro = ("Excerpts most relevant to the question, from documents the user has shared:"
                 if excerpts else
                 "Reference documents the user has shared (meeting transcripts, notes, PDFs):")
        blocks.append(
            {
                "type": "text",
                "text": intro + "\n\n" + body,
                # Stable prefix: cached across turns once it's large enough to qualify.
                "cache_control": {"type": "ephemeral"},
            }
        )
    return blocks


class LLMError(Exception):
    pass


class ClaudeLLM:
    name = "anthropic"

    def __init__(self):
        # Credentials resolve from ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login`.
        self.client = anthropic.AsyncAnthropic()
        self.model = settings.claude_model

    async def stream(
        self, messages: list[dict], docs: list[ContextDoc],
        scope: str = "general",
    ) -> AsyncIterator[str]:
        try:
            async with self.client.beta.messages.stream(
                model=self.model,
                # Spoken replies are short by design; this cap is a safety net.
                max_tokens=2048,
                system=build_system(docs, scope),
                messages=messages,
                # Opus 5.5 always thinks adaptively; low effort keeps time-to-first-token
                # small for a conversational turn.
                output_config={"effort": settings.claude_effort},
                # Server-side fallback if the request is declined by a safety classifier.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise LLMError(
                "Claude authentication failed - set ANTHROPIC_API_KEY in .env"
            ) from e
        except anthropic.RateLimitError as e:
            raise LLMError("Claude rate limit hit - try again in a moment") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Claude API") from e

        if final.stop_reason == "refusal":
            yield " Sorry, I can't help with that one."


class EchoLLM:
    """Offline stand-in: no network, deterministic, simulates token streaming."""

    name = "echo"

    async def stream(
        self, messages: list[dict], docs: list[ContextDoc],
        scope: str = "general",
    ) -> AsyncIterator[str]:
        question = messages[-1]["content"] if messages else ""
        reply = (
            f"You said: {question}. This is the offline echo backend, so I'm not "
            f"actually thinking about it. I have {len(docs)} document"
            f"{'' if len(docs) == 1 else 's'} loaded. Set an Anthropic API key to "
            "get real answers from Claude."
        )
        await asyncio.sleep(0.15)  # pretend time-to-first-token
        for word in reply.split(" "):
            yield word + " "
            await asyncio.sleep(0.02)


class OllamaLLM:
    """Local model served by Ollama (free, no API key): http://localhost:11434."""

    name = "ollama"

    def __init__(self):
        self.model = settings.ollama_model
        self.url = settings.ollama_url.rstrip("/") + "/api/chat"

    def warmup(self, docs: list[ContextDoc]) -> None:
        """Blocking: load the model and pre-fill the system prompt so turn one isn't slow."""
        import threading

        def run() -> None:
            async def go():
                async for _ in self.stream([{"role": "user", "content": "Say OK."}], docs):
                    pass
            try:
                asyncio.run(go())
            except LLMError:
                pass  # reported again on the first real turn

        t = threading.Thread(target=run)  # own event loop, safe from any caller
        t.start()
        t.join()

    async def stream(
        self, messages: list[dict], docs: list[ContextDoc],
        scope: str = "general",
    ) -> AsyncIterator[str]:
        import json
        import threading
        import urllib.error
        import urllib.request

        system = "\n\n".join(b["text"] for b in build_system(docs, scope))
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": True,
            "keep_alive": "30m",
            "options": {"num_ctx": 8192, "temperature": 0.4},
        }).encode()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def worker() -> None:  # blocking HTTP read in a thread
            try:
                req = urllib.request.Request(
                    self.url, data=body, headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for line in resp:
                        if stop.is_set():
                            break
                        if not line.strip():
                            continue
                        chunk = json.loads(line)
                        if chunk.get("error"):
                            raise RuntimeError(chunk["error"])
                        text = chunk.get("message", {}).get("content", "")
                        if text:
                            loop.call_soon_threadsafe(queue.put_nowait, text)
                        if chunk.get("done"):
                            break
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:200]
                loop.call_soon_threadsafe(queue.put_nowait, LLMError(f"Ollama error {e.code}: {detail}"))
            except Exception as e:  # connection refused, bad model, ...
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    LLMError(f"Ollama not reachable at {settings.ollama_url} ({e}) - is `ollama serve` running?"),
                )

        threading.Thread(target=worker, daemon=True).start()
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, LLMError):
                    raise item
                yield item
        finally:
            stop.set()  # barge-in / cancel: stop reading the stream


class GroqLLM:
    """Groq's hosted models (free tier available) via its streaming chat completions API."""

    name = "groq"
    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self):
        if not settings.groq_api_key:
            raise RuntimeError("LLM_PROVIDER=groq but GROQ_API_KEY is not set in .env")
        self.model = settings.groq_model

    async def stream(
        self, messages: list[dict], docs: list[ContextDoc],
        scope: str = "general",
    ) -> AsyncIterator[str]:
        import json
        import threading
        import urllib.error
        import urllib.request

        system = "\n\n".join(b["text"] for b in build_system(docs, scope))
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, *messages],
            "stream": True,
            "max_completion_tokens": 1024,
            "temperature": 0.5,
        }
        if self.model.startswith("openai/gpt-oss"):
            # Reasoning models: keep thinking short for conversational latency;
            # reasoning arrives in a separate field and is never spoken.
            payload["reasoning_effort"] = settings.groq_reasoning_effort
        body = json.dumps(payload).encode()

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        put = lambda item: loop.call_soon_threadsafe(queue.put_nowait, item)  # noqa: E731

        def worker() -> None:
            try:
                req = urllib.request.Request(self.URL, data=body, headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {settings.groq_api_key}",
                    "User-Agent": "voice-loop/1.0",
                })
                with urllib.request.urlopen(req, timeout=60) as resp:
                    for raw in resp:  # server-sent events: "data: {...}"
                        if stop.is_set():
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise RuntimeError(chunk["error"])
                        for choice in chunk.get("choices", []):
                            text = (choice.get("delta") or {}).get("content")
                            if text:
                                put(text)
                put(None)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                msg = {401: "Groq rejected the API key", 429: "Groq rate limit hit - wait a moment"}.get(
                    e.code, f"Groq error {e.code}: {detail}")
                put(LLMError(msg))
            except Exception as e:
                put(LLMError(f"Could not reach Groq ({e})"))

        threading.Thread(target=worker, daemon=True).start()
        try:
            while (item := await queue.get()) is not None:
                if isinstance(item, LLMError):
                    raise item
                yield item
        finally:
            stop.set()


def make_llm():
    if settings.llm_provider == "echo":
        return EchoLLM()
    if settings.llm_provider == "ollama":
        return OllamaLLM()
    if settings.llm_provider == "groq":
        return GroqLLM()
    return ClaudeLLM()
