"""
AutoGen Multi-Agent Projects - one FastAPI app for ten projects.

    POST /autogen/agent1    Research Assistant         (one agent + tools)
    POST /autogen/agent2    Writer and Critic Loop     (RoundRobinGroupChat)
    POST /autogen/agent3    Trip Planner               (human in the loop)
    POST /autogen/agent4    Data Analyst               (CodeExecutorAgent)
    POST /autogen/agent5    Customer Support Desk      (Swarm + handoffs)
    POST /autogen/agent6    Newsroom Desk              (SelectorGroupChat)
    POST /autogen/agent7    Content Studio             (GraphFlow, parallel + conditional)
    POST /autogen/agent8    Company Intelligence Brief (nested SocietyOfMindAgent teams)
    POST /autogen/agent9    Feature Factory            (GraphFlow loops + saved state)
    POST /autogen/agent10   Autonomous Research Lab    (everything together)

Every route accepts   {"input": "..."}   and returns   {"output": "..."}.
Open the root URL ("/") in a browser for an interactive demo dashboard.
Interactive API docs are at "/docs".
"""
import os

# ----------------------------------------------------------------------------
# Secret handling. The Gemini key is read ONCE and then removed from the
# environment, so the Python code that the agents write and run (projects 4, 9
# and 10) can never see it. The process is also marked "not dumpable" so that
# other processes cannot read its memory or /proc/<pid>/environ.
# ----------------------------------------------------------------------------
_GEMINI_KEY = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)


def _lock_down_process() -> None:
    try:
        import ctypes
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)     # PR_SET_DUMPABLE = 4, value 0
    except Exception:
        pass                                        # not Linux: nothing to do


_lock_down_process()

import re
import ast
import sys
import json
import zlib
import hmac
import time
import base64
import hashlib
import asyncio
import logging
import tempfile
import ipaddress
import socket
from contextlib import asynccontextmanager
from urllib.parse import urlparse, urljoin

import httpx
import requests
from ddgs import DDGS
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from autogen_agentchat.agents import AssistantAgent as _AutoGenAssistantAgent
from autogen_agentchat.agents import (
    CodeExecutorAgent, MessageFilterAgent, MessageFilterConfig,
    PerSourceFilter, SocietyOfMindAgent, UserProxyAgent,
)
from autogen_agentchat.agents._code_executor_agent import ApprovalRequest, ApprovalResponse
from autogen_agentchat.base import Response, TaskResult
from autogen_agentchat.conditions import (
    HandoffTermination, MaxMessageTermination, SourceMatchTermination,
    TextMentionTermination, TimeoutTermination, TokenUsageTermination,
)
from autogen_agentchat.messages import BaseChatMessage, HandoffMessage, TextMessage, ThoughtEvent
from autogen_agentchat.teams import (
    DiGraphBuilder, GraphFlow, RoundRobinGroupChat, SelectorGroupChat, Swarm,
)
from autogen_core import CancellationToken
from autogen_core.code_executor import CodeBlock
from autogen_core.memory import ListMemory, MemoryContent, MemoryMimeType, MemoryQueryResult, UpdateContextResult
from autogen_core.models import AssistantMessage, FunctionExecutionResultMessage, ModelFamily, UserMessage
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_ext.models.openai import OpenAIChatCompletionClient

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("autogen-projects")

# ----------------------------------------------------------------------------
# Settings (all overridable with environment variables)
# ----------------------------------------------------------------------------
def _model_name(name: str) -> str:
    name = name.strip()
    return name[len("gemini/"):] if name.startswith("gemini/") else name


# NOTE: "gemini-3.1-flash-lite-preview" (used in the Colab notebook) was shut
# down by Google on 25 May 2026. The stable "gemini-3.1-flash-lite" replaces it.
PRIMARY_MODEL = _model_name(os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite"))
BACKUP_MODEL = _model_name(os.getenv("GEMINI_BACKUP_MODEL", "gemini-3.5-flash-lite"))   # 3.1 retires on 7 May 2027
BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")

MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "2"))
QUEUE_WAIT_SECONDS = int(os.getenv("QUEUE_WAIT_SECONDS", "90"))
RUN_TIMEOUT_SECONDS = int(os.getenv("RUN_TIMEOUT_SECONDS", "480"))
TOKEN_BUDGET = int(os.getenv("TOKEN_BUDGET", "90000"))     # hard stop for projects 8 and 10
CODE_TIMEOUT_SECONDS = int(os.getenv("CODE_TIMEOUT_SECONDS", "20"))
MAX_CSV_CHARS = 200_000

# Temporary folder for files the agents create. The server's disk is not permanent.
WORK_ROOT = os.getenv("OUTPUT_DIR") or os.path.join(tempfile.gettempdir(), "autogen_outputs")
os.makedirs(WORK_ROOT, exist_ok=True)

# Marker the human-in-the-loop projects use to say "I stopped and I am waiting for you".
WAIT = "[[WAIT_FOR_HUMAN]]"
REVIEW_MARKER = "\n\n---\n**Human review needed.**"


# ----------------------------------------------------------------------------
# Errors and the LLM client
# ----------------------------------------------------------------------------
class MissingKey(RuntimeError):
    """GEMINI_API_KEY is not configured."""


class UserError(Exception):
    """Something is wrong with the input the user sent (HTTP 400)."""


def require_key() -> str:
    if not _GEMINI_KEY:
        raise MissingKey("GEMINI_API_KEY is not set. Add it as an environment variable "
                         "(Render dashboard -> Environment) and restart the service.")
    return _GEMINI_KEY


# ----------------------------------------------------------------------------
# Gemini 3 "thought signatures"
#
# When a Gemini 3 model answers with a tool call, it attaches an opaque signature
# (tool_calls[].extra_content.google.thought_signature, on the first call of each step).
# The NEXT request must send it back unchanged, otherwise Gemini answers HTTP 400
# "Function call is missing a thought_signature". AutoGen's OpenAI client rebuilds
# tool calls from id/name/arguments only, so the signature is lost. This small HTTP layer
# remembers each signature and puts it back. If one is not available (for example after a
# server restart) it uses Google's documented placeholder, "skip_thought_signature_validator".
# Only Gemini 3 and newer models are touched.
# ----------------------------------------------------------------------------
_SIGNATURES: dict[str, dict] = {}                     # tool-call id -> extra_content from Gemini
_PLACEHOLDER = {"google": {"thought_signature": "skip_thought_signature_validator"}}


def _needs_signatures(model) -> bool:
    name = str(model or "")
    m = re.match(r"(?:models/)?gemini-(\d+)", name)
    return bool((m and int(m.group(1)) >= 3) or "latest" in name)


class GeminiSignatureTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    def _add_signatures(self, request: httpx.Request) -> httpx.Request:
        try:
            body = json.loads(request.content)
            if not _needs_signatures(body.get("model")):
                return request
            changed = False
            for message in body.get("messages", []):
                calls = message.get("tool_calls") if message.get("role") == "assistant" else None
                for i, call in enumerate(calls or []):
                    if "extra_content" in call:
                        continue
                    saved = _SIGNATURES.get(call.get("id"))
                    if saved:
                        call["extra_content"], changed = saved, True
                    elif i == 0:                                  # only the first call of a step needs one
                        call["extra_content"], changed = _PLACEHOLDER, True
            if changed:
                data = json.dumps(body).encode("utf-8")
                headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
                headers["content-length"] = str(len(data))
                return httpx.Request(request.method, request.url, headers=headers, content=data, extensions=request.extensions)
        except Exception:                                          # never let this helper break a request
            log.exception("Could not add thought signatures")
        return request

    @staticmethod
    def _remember_signatures(raw: bytes) -> None:
        try:
            for choice in json.loads(raw).get("choices", []):
                for call in (choice.get("message") or {}).get("tool_calls") or []:
                    if call.get("id") and call.get("extra_content"):
                        _SIGNATURES[call["id"]] = call["extra_content"]
            while len(_SIGNATURES) > 5000:
                _SIGNATURES.pop(next(iter(_SIGNATURES)))
        except Exception:
            pass

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        is_chat = request.method == "POST" and request.url.path.endswith("/chat/completions")
        if is_chat:
            request = self._add_signatures(request)
            request.headers["accept-encoding"] = "identity"         # plain JSON, so the reply can be read
        response = await self._inner.handle_async_request(request)
        if is_chat and response.status_code == 200:
            raw = b"".join([chunk async for chunk in response.stream])
            await response.stream.aclose()
            self._remember_signatures(raw)
            headers = [(k, v) for k, v in response.headers.raw if k.lower() not in (b"content-length", b"transfer-encoding")]
            return httpx.Response(response.status_code, headers=headers, content=raw, extensions=response.extensions)
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


def make_client(model: str | None = None) -> OpenAIChatCompletionClient:
    """Gemini through its OpenAI-compatible endpoint, exactly as in the Colab notebook."""
    return OpenAIChatCompletionClient(
        model=model or PRIMARY_MODEL,
        api_key=require_key(),
        base_url=BASE_URL,
        max_retries=4,          # waits and retries by itself on 429 / 503
        http_client=httpx.AsyncClient(transport=GeminiSignatureTransport(), timeout=httpx.Timeout(90.0, connect=15.0)),
        model_info={
            "vision": True,
            "function_calling": True,
            "json_output": True,
            "structured_output": True,
            "family": ModelFamily.UNKNOWN,
        },
    )


@asynccontextmanager
async def llm(model: str | None = None):
    client = make_client(model)
    try:
        yield client
    finally:
        await client.close()


def _exc_text(exc: Exception) -> str:
    """The error text plus the server's reply (Gemini often puts the real reason only in the body)."""
    parts = [str(exc)]
    try:
        parts.append(exc.response.text)
    except Exception:
        pass
    body = getattr(exc, "body", None)
    if body:
        parts.append(str(body))
    return " ".join(parts)


def friendly_error(exc: Exception) -> tuple[int, str]:
    text = _exc_text(exc)
    low = text.lower()
    if "429" in low or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        return 429, "The Gemini free-tier rate limit was reached. Please wait about a minute and try again."
    if "api key not valid" in low or "api_key_invalid" in low or "permission_denied" in low or "401" in low:
        return 503, "The Gemini API key was rejected. Check GEMINI_API_KEY in the server settings."
    if ("not found" in low or "404" in low) and "model" in low:
        return 503, ("The Gemini model name was not found. Set GEMINI_MODEL to a model that is "
                     "available to your key (for example gemini-3.1-flash-lite).")
    if "503" in low or "unavailable" in low or "overloaded" in low:
        return 503, "The Gemini service is busy right now. Please try again in a moment."
    if "thought_signature" in low or "thought signature" in low:
        return 503, ("Gemini rejected the saved tool-call history (missing thought signature). Please make sure the "
                     "latest version of app.py is deployed.")
    if "error code: 400" in low and len(low) < 60:
        return 503, ("Gemini rejected the request (HTTP 400). The most common cause is an invalid or missing "
                     "GEMINI_API_KEY; check it in the server settings.")
    detail = str(exc).strip()
    detail = detail[-500:] if "Traceback" in detail else detail[:400]      # the real reason is at the END of a traceback
    return 500, f"The agents could not finish this run. Details: {detail}"


def _can_try_backup(exc: Exception) -> bool:
    low = _exc_text(exc).lower()
    if "api key" in low or "api_key" in low or "permission" in low:
        return False
    return (("not found" in low or "404" in low) and "model" in low) or "503" in low \
        or "unavailable" in low or "overloaded" in low


# ----------------------------------------------------------------------------
# Review links: a signed, compressed bundle of "where we stopped"
#
# Projects 3, 5, 7, 9 and 10 wait for a human. A web server cannot sit and wait
# on a keyboard, so the pause is the gap between two requests: the first
# response ends with a review link ([[STATE:...]]); the second request sends
# that link back together with the human's feedback. Nothing is stored on the
# server, and the signature stops anyone from editing the saved state.
# ----------------------------------------------------------------------------
def _secret() -> bytes:
    return (os.getenv("STATE_SECRET") or hashlib.sha256(("autogen-demo|" + _GEMINI_KEY).encode()).hexdigest()).encode()


def pack_state(data: dict) -> str:
    raw = zlib.compress(json.dumps(data, separators=(",", ":")).encode("utf-8"), 6)
    body = base64.urlsafe_b64encode(raw).decode().rstrip("=")
    sig = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()[:24]
    return f"{body}.{sig}"


def unpack_state(token: str, kind: str) -> dict:
    try:
        body, sig = token.strip().rsplit(".", 1)
        good = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()[:24]
        if not hmac.compare_digest(sig, good):
            raise ValueError("bad signature")
        raw = base64.urlsafe_b64decode(body + "=" * (-len(body) % 4))
        d = zlib.decompressobj().decompress(raw, 8_000_000)
        data = json.loads(d.decode("utf-8"))
        if data.get("kind") != kind:
            raise ValueError("wrong project")
        return data
    except Exception:
        raise UserError("This review link is not valid for this project (or it was changed). "
                        "Please start the run again.")


def with_review(text: str, prompt: str, state: dict) -> str:
    """Add the 'your turn' line (above the agent log, so it is always visible) and the signed review link."""
    block = f"{REVIEW_MARKER} {prompt}"
    cut = text.find("\n\n---\n## How the agents worked")
    body = (text[:cut] + block + text[cut:]) if cut >= 0 else text + block
    return f"{body}\n\n[[STATE:{pack_state(state)}]]"


APPROVE_PHRASES = {"approve", "approved", "i approve", "approve it", "yes", "ok", "okay", "looks good",
                   "looks good to me", "lgtm", "publish", "publish it", "good", "all good", "fine",
                   "merge", "merge it", "continue", "go ahead", "confirm"}


def is_approval(feedback: str) -> bool:
    cleaned = re.sub(r"[^a-z ]", "", feedback.lower()).strip()
    return cleaned in APPROVE_PHRASES


def human_agent(name: str, feedback: str | None = None) -> UserProxyAgent:
    """A real UserProxyAgent. Its first answer is the human's feedback (if we have it);
    after that it answers WAIT, which stops the run so the human can review."""
    if feedback is None:
        answers: list[str] = []
    elif is_approval(feedback):
        answers = ["APPROVE"]
    else:
        answers = [feedback.replace("APPROVE", "approve")]

    async def ask(prompt: str, cancellation_token: CancellationToken | None = None) -> str:
        return answers.pop(0) if answers else WAIT

    return UserProxyAgent(name, description="The human reviewer", input_func=ask)


# ----------------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------------
def parse_input(raw: str) -> tuple[dict, str]:
    """The API takes one text field. Plain text works; JSON text gives named fields."""
    text = raw.strip()
    if text.startswith("{"):
        try:
            value = json.loads(text)
            if isinstance(value, dict):
                return value, text
        except json.JSONDecodeError:
            pass
    return {}, text


def as_text(value) -> str:
    return "" if value is None else str(value).strip()


def clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


# ----------------------------------------------------------------------------
# AssistantAgent that also works with Gemini when it "reflects" on tool results
#
# With reflect_on_tool_use=True, AutoGen makes one extra model call after the tools ran, to turn the results
# into a normal answer. It sends that call WITHOUT any tool declarations, and Gemini 3 answers it with yet another
# tool call, so AutoGen stops with "Reflect on tool use produced no valid text response". This subclass keeps the
# same behaviour but makes that step reliable:
#   1. the tools are declared again with tool_choice="none" (the model may see them but not call them),
#   2. if there is still no text, it asks once more with an explicit "write your final answer" instruction,
#   3. as a last resort it returns the raw tool results instead of crashing.
# Agents with tools also get up to 3 tool rounds, so the model normally answers on its own before this step.
# ----------------------------------------------------------------------------
_FINAL_ANSWER_NUDGE = ("Using the tool results above, write your final answer to the request now, as plain text. "
                       "Do not call any tool.")


class AssistantAgent(_AutoGenAssistantAgent):
    def __init__(self, *args, **kwargs):
        if kwargs.get("tools"):
            kwargs.setdefault("max_tool_iterations", 3)
        super().__init__(*args, **kwargs)

    @classmethod
    async def _reflect_on_tool_use_flow(cls, system_messages, model_client, model_client_stream, model_context, workbench,
                                        handoff_tools, agent_name, inner_messages, output_content_type, cancellation_token):
        if model_client_stream or output_content_type:                       # not used in this app: keep AutoGen's own flow
            async for item in super()._reflect_on_tool_use_flow(
                    system_messages=system_messages, model_client=model_client, model_client_stream=model_client_stream,
                    model_context=model_context, workbench=workbench, handoff_tools=handoff_tools, agent_name=agent_name,
                    inner_messages=inner_messages, output_content_type=output_content_type, cancellation_token=cancellation_token):
                yield item
            return

        history = cls._get_compatible_context(model_client=model_client,
                                              messages=system_messages + await model_context.get_messages())
        tools = []
        for wb in workbench:
            tools.extend(await wb.list_tools())
        tools.extend(handoff_tools)

        def has_text(r) -> bool:
            return r is not None and isinstance(r.content, str) and bool(r.content.strip())

        result, last_error = None, None
        for attempt, messages, declare in ((1, history, True),
                                           (2, history + [UserMessage(content=_FINAL_ANSWER_NUDGE, source="user")], False)):
            try:
                result = await model_client.create(messages, tools=tools if declare else [], tool_choice="none",
                                                   cancellation_token=cancellation_token)
                last_error = None
            except Exception as e:
                last_error = e
                log.warning("Reflection attempt %s failed: %s", attempt, str(e)[:160])
                continue
            if has_text(result):
                break
        if not has_text(result):
            if last_error is not None:
                raise last_error
            raw = []
            for m in reversed(history):                                      # the tool results of the last step
                if isinstance(m, FunctionExecutionResultMessage):
                    raw = [str(r.content) for r in m.content] + raw
                elif raw:
                    break
            text = ("The model did not write a final answer. These are the raw tool results:\n\n" + "\n\n".join(raw)) if raw \
                else "The model did not produce a final answer."
            log.warning("Reflection produced no text; returning raw tool results")
            result = type("Fallback", (), {"content": text, "usage": None, "thought": None})()

        if getattr(result, "thought", None):
            event = ThoughtEvent(content=result.thought, source=agent_name)
            yield event
            inner_messages.append(event)
        await model_context.add_message(AssistantMessage(content=result.content, source=agent_name,
                                                         thought=getattr(result, "thought", None)))
        yield Response(chat_message=TextMessage(content=result.content, source=agent_name, models_usage=result.usage),
                       inner_messages=inner_messages)


# ----------------------------------------------------------------------------
# Tools the agents can call (plain Python functions, as in the notebook)
# ----------------------------------------------------------------------------
def web_search(query: str) -> str:
    """Search the web. Returns up to 5 results with title, link and a short summary."""
    last_error = ""
    for backend in ("auto", "brave", "wikipedia"):                       # try other engines if one is blocked
        try:
            results = DDGS(timeout=8).text(query, max_results=5, backend=backend)
            if results:
                return "\n\n".join(f"Title: {r['title']}\nLink: {r['href']}\nSummary: {r['body']}" for r in results)
            last_error = "no results"
        except Exception as e:
            last_error = str(e)[:120]
    return ("SEARCH_UNAVAILABLE: live web search is not working right now (" + last_error + "). Do NOT call web_search again. "
            "Answer from your own knowledge, and clearly say that the information could not be checked against live sources.")


_MATH_FUNCS = {"sqrt": lambda x: x ** 0.5, "round": round, "abs": abs, "min": min, "max": max}
_MATH_CONSTS = {"pi": 3.141592653589793, "e": 2.718281828459045}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _MATH_CONSTS:
        return _MATH_CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval_node(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp):
        a, b = _eval_node(node.left), _eval_node(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Div):
            return a / b
        if isinstance(op, ast.FloorDiv):
            return a // b
        if isinstance(op, ast.Mod):
            return a % b
        if isinstance(op, ast.Pow):
            if abs(b) > 1000:
                raise ValueError("exponent too large")
            return a ** b
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _MATH_FUNCS and not node.keywords:
        return _MATH_FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError("only numbers, + - * / // % **, parentheses, sqrt, round, abs, min, max, pi and e are allowed")


def calculator(expression: str) -> str:
    """Calculate a maths expression, for example '125.7 / 83.3' or '(1200 - 950) / 950 * 100'. Returns the number."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        value = _eval_node(tree)
        return str(round(value, 6) if isinstance(value, float) else value)
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Error: {e}"


def get_weather(location: str) -> str:
    """Get the current weather and the 7-day forecast for a city. Input is a city name such as 'Lisbon'."""
    try:
        geo = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                           params={"name": location, "count": 1, "language": "en", "format": "json"},
                           timeout=10).json()
        if not geo.get("results"):
            return f"Could not find coordinates for '{location}'."
        place = geo["results"][0]
        data = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"], "current_weather": "true",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 7, "timezone": "auto"}, timeout=10).json()
        cur = data.get("current_weather")
        if not cur:
            return f"Could not retrieve weather data for {place['name']}."
        lines = [f"Now in {place['name']}, {place.get('country', '')}: {cur['temperature']} C, wind {cur['windspeed']} km/h."]
        d = data.get("daily", {})
        for i, day in enumerate(d.get("time", [])):
            lines.append(f"{day}: {d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]} C, "
                         f"rain chance {d['precipitation_probability_max'][i]}%")
        lines.append("(Forecast covers only the next 7 days. For later dates, use typical seasonal weather.)")
        return "\n".join(lines)
    except Exception as e:
        return f"An error occurred while fetching weather data: {e}"


def _is_public_host(host: str) -> bool:
    """Block localhost / private network addresses (protects the server)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        try:
            if not ipaddress.ip_address(info[4][0]).is_global:
                return False
        except ValueError:
            return False
    return bool(infos)


def fetch_page(url: str) -> str:
    """Download a public web page and return its readable text (first 6000 characters)."""
    try:
        current = url.strip()
        for _ in range(4):                                  # follow a few redirects, checking each hop
            p = urlparse(current)
            if p.scheme not in ("http", "https") or not p.hostname or not _is_public_host(p.hostname):
                return "Blocked: only public http(s) pages can be fetched."
            r = requests.get(current, timeout=10, allow_redirects=False, stream=True,
                             headers={"User-Agent": "Mozilla/5.0 (research-demo)"})
            if r.is_redirect and r.headers.get("location"):
                current = urljoin(current, r.headers["location"])
                continue
            body = r.raw.read(1_000_000, decode_content=True).decode(r.encoding or "utf-8", errors="ignore")
            body = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", body)
            text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body)).strip()
            return text[:6000] or "The page had no readable text."
        return "Too many redirects."
    except Exception as e:
        return f"Could not fetch the page: {e}"


# ----------------------------------------------------------------------------
# Running AI-written code safely (projects 4, 9 and 10)
#
# The notebook uses LocalCommandLineCodeExecutor, which runs code on the
# machine itself and copies the server's secrets into it. On a public link that
# is dangerous, so this subclass adds: Python only, a safety check before
# anything runs, a clean environment (no keys), time / memory / file limits and
# a temporary working folder. It is NOT a full sandbox: do not reuse it for
# anything sensitive, and rotate your API key after the demo period.
# ----------------------------------------------------------------------------
EXECUTION_OK = "EXECUTION_OK"
EXECUTION_FAILED = "EXECUTION_FAILED"

_BLOCKED_MODULES = {
    "os", "sys", "subprocess", "socket", "shutil", "ctypes", "importlib", "builtins", "requests", "urllib",
    "http", "ftplib", "smtplib", "telnetlib", "multiprocessing", "threading", "pty", "signal", "resource",
    "inspect", "gc", "glob", "pathlib", "tempfile", "pickle", "marshal", "shelve", "sqlite3", "webbrowser",
    "asyncio", "code", "codeop", "runpy", "pkgutil", "site", "platform", "getpass", "pwd", "grp", "fcntl",
    "mmap", "select", "selectors", "ssl", "xmlrpc", "imaplib", "poplib", "socketserver", "zipfile", "tarfile",
    "posix", "nt", "_io", "io", "linecache", "trace", "pdb", "timeit", "venv", "ensurepip", "pip",
}
_BLOCKED_NAMES = {"eval", "exec", "compile", "__import__", "globals", "locals", "vars", "getattr", "setattr",
                  "delattr", "input", "breakpoint", "exit", "quit", "help", "memoryview", "dir"}
_BLOCKED_ATTRS = {"sys", "os", "modules", "environ", "system", "popen", "mro", "f_globals", "f_back",
                  "gi_frame", "tb_frame", "tb_next", "cr_frame", "ag_frame", "co_code", "func_globals"}
_BAD_PATH = re.compile(r"(^|[\s'\"=:(,])(/(proc|etc|sys|root|home|mnt|var|usr|dev|tmp|bin|lib|run|opt|srv)\b|~/|\.\./)|/\.\./")


def check_code(code: str) -> str | None:
    """Return a short reason if the code is not allowed, otherwise None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None                                # a syntax error will simply fail when run
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _BLOCKED_MODULES:
                    return f"importing '{alias.name}' is not allowed here"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in _BLOCKED_MODULES or node.level:
                return f"importing from '{node.module or '.'}' is not allowed here"
        elif isinstance(node, ast.Name):
            if node.id in _BLOCKED_NAMES:
                return f"using '{node.id}' is not allowed here"
            if node.id.startswith("__") and node.id != "__name__":
                return f"using '{node.id}' is not allowed here"
        elif isinstance(node, ast.Attribute):
            if node.attr in _BLOCKED_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
                return f"using the attribute '{node.attr}' is not allowed here"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if _BAD_PATH.search(s) or ("__" in s and s != "__main__"):
                return "that text looks like a path or an attribute trick, which is not allowed here"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)
                    and not first.value.startswith(("/", "\\")) and ".." not in first.value):
                return "open() may only be used with a plain file name in the current folder"
    return None


def _limit_resources() -> None:                    # runs in the child process before the code starts
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (CODE_TIMEOUT_SECONDS, CODE_TIMEOUT_SECONDS + 2))
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (5 * 1024 * 1024, 5 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    except Exception:
        pass


def _clean_env() -> dict:
    """Only what Python needs to start. No API keys, no other secrets."""
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "LANG") if k in os.environ}
    env.setdefault("LANG", "C.UTF-8")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


async def _run_python(path: str, cwd: str) -> tuple[int, bytes, bytes, bool]:
    """Run a Python file in a child process. Returns (exit code, stdout, stderr, timed_out)."""
    opts: dict = {"cwd": cwd, "env": _clean_env()}
    if os.name == "posix":                                  # limits and a separate process group (Linux / macOS)
        opts.update(preexec_fn=_limit_resources, start_new_session=True)
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", path, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **opts)
    except NotImplementedError:                             # Windows event loop without subprocess support
        import subprocess

        def blocking():
            try:
                r = subprocess.run([sys.executable, "-I", "-B", path], capture_output=True, timeout=CODE_TIMEOUT_SECONDS, **opts)
                return r.returncode, r.stdout, r.stderr, False
            except subprocess.TimeoutExpired:
                return 124, b"", b"", True
        return await asyncio.to_thread(blocking)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), CODE_TIMEOUT_SECONDS)
        return proc.returncode or 0, out, err, False
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, b"", b"", True


class SafeCodeExecutor(LocalCommandLineCodeExecutor):
    """LocalCommandLineCodeExecutor with the protections described above."""

    async def _execute_code_dont_check_setup(self, code_blocks, cancellation_token):
        from autogen_ext.code_executors.local import CommandLineCodeResult
        logs, exit_code, first_file = "", 0, None
        for block in code_blocks:
            if block.language.lower() not in ("python", "py", "python3"):
                exit_code, logs = 1, logs + "Only Python code can be run here.\n"
                break
            problem = check_code(block.code)
            if problem:
                exit_code, logs = 1, logs + f"SecurityError: {problem}. Rewrite the code without it.\n"
                break
            path = self.work_dir / f"run_{hashlib.sha256(block.code.encode()).hexdigest()[:12]}.py"
            path.write_text(block.code, encoding="utf-8")
            first_file = first_file or str(path)
            exit_code, out, err, timed_out = await _run_python(str(path), str(self.work_dir))
            if timed_out:
                logs += f"Timeout: the code ran longer than {CODE_TIMEOUT_SECONDS} seconds.\n"
                break
            logs += err.decode(errors="replace") + out.decode(errors="replace")
            if exit_code != 0:
                break
        logs = clip(logs, 6000)
        footer = EXECUTION_OK if exit_code == 0 else EXECUTION_FAILED
        return CommandLineCodeResult(exit_code=exit_code, output=f"{logs}\n{footer}".strip(), code_file=first_file)


async def policy_approval(request: ApprovalRequest) -> ApprovalResponse:
    """Replaces the notebook's input() approval: on a server, the safety check decides."""
    problem = check_code(request.code)
    return ApprovalResponse(approved=problem is None,
                            reason=problem or "Passed the server safety check")


def code_runner(name: str, work_dir: str, coder_name: str) -> MessageFilterAgent:
    """A CodeExecutorAgent that only ever sees the latest message of the coder.

    Without the filter it would also run any code block it was shown earlier (for example the test
    writer's asserts, which cannot run alone), because it executes every block since its last turn."""
    runner = CodeExecutorAgent(
        name=name,
        code_executor=SafeCodeExecutor(work_dir=work_dir, timeout=CODE_TIMEOUT_SECONDS),
        approval_func=policy_approval,
        supported_languages=["python"],
    )
    return MessageFilterAgent(
        name=name, wrapped_agent=runner,
        filter=MessageFilterConfig(per_source=[PerSourceFilter(source=coder_name, position="last", count=1)]))


# ----------------------------------------------------------------------------
# Running a team and keeping a readable record of what each agent did
# ----------------------------------------------------------------------------
class Trace:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, str]] = []
        self.calls = 0
        self.tokens = 0
        self._task_skipped = False

    def add(self, ev) -> None:
        usage = getattr(ev, "models_usage", None)
        if usage:
            self.calls += 1
            self.tokens += (usage.prompt_tokens or 0) + (usage.completion_tokens or 0)
        kind, src = type(ev).__name__, getattr(ev, "source", "")
        if kind in ("TextMessage", "StopMessage", "MultiModalMessage", "HandoffMessage"):
            if not self._task_skipped and src == "user":
                self._task_skipped = True
                return
            if kind == "HandoffMessage":
                self.items.append(("handoff", src, f"hands the conversation to {ev.target}"))
                return
            text = ev.content if isinstance(ev.content, str) else ev.to_text()
            if text.strip() and WAIT not in text:
                self.items.append(("msg", src, text))
        elif kind == "ToolCallRequestEvent":
            for c in ev.content:
                self.items.append(("tool", src, f"{c.name}({clip(str(c.arguments), 140)})"))
        elif kind == "ToolCallExecutionEvent":
            for r in ev.content:
                self.items.append(("result", src, clip(str(r.content), 260)))
        elif kind == "ThoughtEvent":
            if ev.content.strip():
                self.items.append(("msg", src, ev.content))
        elif kind == "CodeExecutionEvent":
            self.items.append(("result", src, clip(ev.result.output, 500)))

    def markdown(self, per_message: int = 1400) -> str:
        out = []
        for kind, src, text in self.items:
            if kind == "msg":
                out.append(f"#### {src}\n\n{clip(text, per_message)}")
            elif kind == "tool":
                out.append(f"- **{src}** called the tool `{text}`")
            elif kind == "result":
                out.append(f"- result: {text}")
            else:
                out.append(f"- **{src}** {text}")
        return "\n\n".join(out)


async def stream_run(team, task, trace: Trace) -> TaskResult:
    result = None
    async for ev in team.run_stream(task=task):
        if isinstance(ev, TaskResult):
            result = ev
        else:
            trace.add(ev)
    if result is None:
        raise RuntimeError("The agents stopped without producing a result.")
    return result


def last_text_from(result: TaskResult, source: str | None = None) -> str:
    for m in reversed(result.messages):
        text = getattr(m, "content", None)
        if isinstance(text, str) and text.strip() and WAIT not in text and (source is None or m.source == source):
            return text.strip()
    return ""


def render(title: str, final: str, trace: Trace, extra: str = "") -> str:
    out = f"## {title}\n\n{final.strip() or '_The agents did not produce a final text._'}"
    if extra:
        out += "\n\n" + extra.strip()
    if trace.items:
        out += "\n\n---\n## How the agents worked\n\n" + trace.markdown()
        out += f"\n\n_Model calls: {trace.calls} - approximate tokens used: {trace.tokens}_"
    return out


def new_run_dir(prefix: str) -> str:
    return tempfile.mkdtemp(prefix=prefix + "_", dir=WORK_ROOT)


class GeminiSafeMemory(ListMemory):
    """A normal ListMemory, with one change: the notes reach the model as a regular message.

    The stock ListMemory adds its notes as a SECOND system message. Gemini's OpenAI-compatible
    endpoint only honours one system message (Google forum reports say the model then forgets
    the earlier one), so the agent would lose its role. This subclass keeps everything else the same.
    """

    async def update_context(self, model_context) -> UpdateContextResult:
        if not self._contents:
            return UpdateContextResult(memories=MemoryQueryResult(results=[]))
        lines = [f"{i}. {str(m.content)}" for i, m in enumerate(self._contents, 1)]
        text = "Relevant memory content (in chronological order):\n" + "\n".join(lines)
        existing = await model_context.get_messages()
        if not (existing and getattr(existing[-1], "source", "") == "memory" and getattr(existing[-1], "content", "") == text):
            await model_context.add_message(UserMessage(content=text, source="memory"))
        return UpdateContextResult(memories=MemoryQueryResult(results=self._contents))


async def make_memory(*notes: str) -> ListMemory:
    memory = GeminiSafeMemory()
    for n in notes:
        if n:
            await memory.add(MemoryContent(content=n, mime_type=MemoryMimeType.TEXT))
    return memory


def usage(title: str, text: str, example: str) -> str:
    return f"**{title}**\n\n{text}\n\nExample:\n\n`{example}`"


# ============================================================================
# PROJECT 1 - Research Assistant: one agent, two tools, reflect_on_tool_use
# ============================================================================
async def run_research_assistant(data: dict, text: str, model: str) -> str:
    question = as_text(data.get("question")) or (text if not data else "")
    if not question:
        return usage("Project 1 - Research Assistant", "Send a question.",
                     '{"input": "What is the population of Japan, and how many times bigger is it than Germany?"}')
    trace = Trace()
    async with llm(model) as client:
        agent = AssistantAgent(
            name="research_agent",
            model_client=client,
            tools=[web_search, calculator],
            reflect_on_tool_use=True,
            max_tool_iterations=5,
            system_message=(
                "You are a careful research assistant. Use web_search to find facts and the calculator tool "
                "for ALL arithmetic (never calculate in your head). Answer in a short, clear paragraph, show "
                "the calculation you did, and finish with a 'Sources:' list of the URLs you used. "
                "If the search finds nothing useful, say so instead of guessing."),
        )
        result = await stream_run(agent, question, trace)
    return render("Answer", last_text_from(result, "research_agent"), trace)


# ============================================================================
# PROJECT 2 - Writer and Critic loop: RoundRobinGroupChat + two stop rules
# ============================================================================
async def run_writer_critic(data: dict, text: str, model: str) -> str:
    task = as_text(data.get("task"))
    if not task and data.get("topic"):
        task = f"Write about: {as_text(data.get('topic'))}. Style: {as_text(data.get('style')) or 'clear and engaging'}."
    task = task or (text if not data else "")
    if not task:
        return usage("Project 2 - Writer and Critic Loop", "Send a topic and a style.",
                     '{"input": "Write a 100-word intro about remote work."}')
    trace = Trace()
    async with llm(model) as client:
        writer = AssistantAgent(
            "writer", model_client=client,
            system_message=("You are a writer. Write exactly what the user asked for. When the critic gives "
                            "feedback, rewrite the whole draft to fix it. Output only the draft, no commentary."))
        critic = AssistantAgent(
            "critic", model_client=client,
            system_message=("You are a strict but fair critic. Check the writer's draft against the user's request "
                            "(length, style, clarity). If it needs work, give 2 or 3 specific, short suggestions. "
                            "If it fully meets the request, reply with exactly the word APPROVE, then one short "
                            "sentence on why. Never write the word APPROVE in any other situation."))
        team = RoundRobinGroupChat(
            [writer, critic],
            termination_condition=TextMentionTermination("APPROVE") | MaxMessageTermination(9))
        result = await stream_run(team, task, trace)
    draft = last_text_from(result, "writer")
    approved = "APPROVE" in last_text_from(result, "critic")
    feedback = [t for k, s, t in trace.items if k == "msg" and s == "critic" and "APPROVE" not in t]
    note = "The critic approved this draft." if approved else "The critic did not approve within the turn limit; this is the latest draft."
    extra = f"_{note}_"
    if feedback:
        extra += "\n\n**Feedback history**\n\n" + "\n".join(f"{i}. {clip(f, 400)}" for i, f in enumerate(feedback, 1))
    return render("Final draft", draft, trace, extra)


# ============================================================================
# PROJECT 3 - Trip Planner: tool + ListMemory + UserProxyAgent (human in the loop)
# ============================================================================
async def run_trip_planner(data: dict, text: str, model: str) -> str:
    token = as_text(data.get("state"))
    plan, request, feedback_log, feedback = "", "", [], ""
    if token:
        st = unpack_state(token, "p3")
        request, plan, feedback_log = st["request"], st["plan"], st.get("feedback", [])
        feedback = as_text(data.get("feedback"))
        if not feedback:
            raise UserError("Type what you want changed, or APPROVE to confirm the itinerary.")
        if is_approval(feedback):
            return f"## Final itinerary (approved)\n\n{plan}\n\n_Confirmed by you with APPROVE._"
    else:
        request = as_text(data.get("request")) or (text if not data else "")
        if not request:
            return usage("Project 3 - Trip Planner", "Send a trip request. The planner checks the weather, then waits for your feedback.",
                         '{"input": "3 days in Lisbon in March, mid budget, loves food."}')

    trace = Trace()
    async with llm(model) as client:
        prefs = await make_memory(f"Traveller request and preferences: {request}",
                                  *[f"Traveller feedback to respect: {f}" for f in feedback_log + ([feedback] if feedback else [])])
        planner = AssistantAgent(
            "planner", model_client=client, tools=[get_weather], memory=[prefs], reflect_on_tool_use=True,
            system_message=("You are a friendly trip planner. Call get_weather for the destination and fit the plan "
                            "to the forecast. Write a day-by-day itinerary (morning, afternoon, evening) that "
                            "respects the traveller's budget and preferences from memory. When you receive feedback, "
                            "rewrite the full itinerary with the changes. End with one line asking the traveller "
                            "to confirm or to ask for changes."))
        user = human_agent("user_proxy", feedback if token else None)
        order = [user, planner] if token else [planner, user]
        team = RoundRobinGroupChat(
            order, termination_condition=TextMentionTermination("APPROVE") | TextMentionTermination(WAIT) | MaxMessageTermination(8))
        task = (f"Traveller request: {request}" if not token else
                f"Traveller request: {request}\n\nCurrent itinerary:\n{plan}\n\nThe traveller now gives feedback. Revise the itinerary.")
        result = await stream_run(team, task, trace)
    new_plan = last_text_from(result, "planner") or plan
    state = {"kind": "p3", "request": request, "plan": new_plan, "feedback": feedback_log + ([feedback] if feedback else [])}
    return with_review(render("Draft itinerary", new_plan, trace),
                       "Approve this itinerary, or tell the planner what to change.", state)


# ============================================================================
# PROJECT 4 - Data Analyst: CodeExecutorAgent runs the code the Coder writes
# ============================================================================
USAGE_4 = usage("Project 4 - Data Analyst that Runs Its Own Code",
                "Send a question and a CSV (pasted as text).",
                '{"input": "{\\"question\\": \\"Which region earned the most?\\", \\"csv\\": \\"region,amount\\\\nNorth,120\\\\nSouth,90\\"}"}')


async def run_data_analyst(data: dict, text: str, model: str) -> str:
    question, csv_text = as_text(data.get("question")), as_text(data.get("csv"))
    if not data and text:
        m = re.search(r"(?is)question\s*[:\-]\s*(.*?)\s*csv\s*[:\-]\s*(.+)$", text)
        if m:
            question, csv_text = m.group(1).strip(), m.group(2).strip()
    if not question or not csv_text:
        return USAGE_4
    if len(csv_text) > MAX_CSV_CHARS:
        raise UserError(f"The CSV is too large (limit {MAX_CSV_CHARS // 1000} KB).")
    lines = [l for l in csv_text.splitlines() if l.strip()]
    if len(lines) < 2 or "," not in lines[0]:
        raise UserError("The CSV needs a header row and at least one data row, separated by commas.")

    run_dir = new_run_dir("analyst")
    with open(os.path.join(run_dir, "data.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    trace = Trace()
    async with llm(model) as client:
        coder = AssistantAgent(
            "coder", model_client=client,
            system_message=("You are a Python data analyst. Write ONE ```python code block that reads the file data.csv "
                            "with the csv module and answers the question. Use only the Python standard library "
                            "(csv, statistics, collections, math, json, datetime). Convert numbers with float(). "
                            "Print clear results, and a small text bar chart made of '#' characters when it helps. "
                            "Never use input(), the network, or any other file. If the analyst reports an error, "
                            "fix the code and send the complete corrected block again."))
        runner = code_runner("code_runner", run_dir, "coder")
        analyst = AssistantAgent(
            "analyst", model_client=client,
            system_message=("You see the output of the code that was just run. If it shows an error (EXECUTION_FAILED, "
                            "a traceback or SecurityError), reply 'FIX NEEDED:' followed by one or two lines telling the "
                            "coder what to change. If it ran correctly, answer the user's question in plain English "
                            "using ONLY numbers that appear in the output, then write the word DONE on its own last "
                            "line. Never write DONE when there was an error."))
        team = RoundRobinGroupChat([coder, runner, analyst],
                                   termination_condition=TextMentionTermination("DONE") | MaxMessageTermination(13))
        task = (f"Question: {question}\n\nThe data is in the file data.csv in the current folder. "
                f"First lines of the file:\n" + "\n".join(lines[:6]))
        result = await stream_run(team, task, trace)

    runs = [m for m in result.messages if m.source == "code_runner" and isinstance(getattr(m, "content", None), str)]
    ok_runs = [m for m in runs if EXECUTION_OK in m.content]
    answer = last_text_from(result, "analyst").replace("DONE", "").strip()
    code_msgs = [m for m in result.messages if m.source == "coder" and isinstance(m.content, str)]
    if ok_runs and "DONE" in last_text_from(result, "analyst"):
        figures = ok_runs[-1].content.replace(EXECUTION_OK, "").strip()
        extra = f"**Figures computed by code that really ran**\n\n```\n{clip(figures, 3000)}\n```"
        if code_msgs:
            extra += f"\n\n**Final code**\n\n{code_msgs[-1].content.strip()}"
        return render("Analysis", answer, trace, extra)
    return render("Analysis", "The code did not run successfully within the turn limit, so I cannot give reliable figures. "
                  "The conversation below shows what was tried.", trace)


# ============================================================================
# PROJECT 5 - Customer Support Desk: Swarm, handoffs, a human approval for refunds
# ============================================================================
ORDERS_TEMPLATE = {
    "A-1042": {"item": "Wireless earbuds", "total": 49.00, "status": "Shipped", "carrier": "BlueDart", "eta": "2 days"},
    "A-1043": {"item": "Desk lamp", "total": 120.00, "status": "Delivered", "delivered_on": "last Tuesday"},
    "A-1044": {"item": "Phone case", "total": 15.50, "status": "Processing", "eta": "ships tomorrow"},
}
FAQ_NOTES = [
    "Returns: items can be returned within 30 days of delivery in original condition. Refunds go back to the original payment method in 5 to 7 business days.",
    "Shipping: standard delivery takes 3 to 5 business days. Express delivery takes 1 to 2 business days.",
    "Support hours: Monday to Saturday, 9 am to 6 pm. Closed on Sundays.",
    "Payments: we accept cards, UPI and cash on delivery for orders under 5000 rupees.",
    "Order changes: an order can be changed or cancelled only while its status is Processing.",
]


def _desk_tools(orders: dict, record: dict, approved: dict | None):
    def lookup_order(order_id: str) -> str:
        """Look up an order by its id (for example A-1042). Returns item, total and status."""
        o = orders.get(order_id.strip().upper())
        if not o:
            return f"No order found with id '{order_id}'."
        return f"Order {order_id.strip().upper()}: " + ", ".join(f"{k}={v}" for k, v in o.items())

    def issue_refund(order_id: str, amount: float, reason: str) -> str:
        """Refund an order. A human supervisor must approve every refund before it is issued."""
        oid = order_id.strip().upper()
        o = orders.get(oid)
        if not o:
            return "ERROR: unknown order id."
        if o["status"] != "Delivered":
            return f"ERROR: only delivered orders can be refunded; this order is {o['status']}."
        if o.get("refunded"):
            return "ERROR: this order was already refunded."
        if not (0 < amount <= o["total"]):
            return f"ERROR: the refund amount must be more than 0 and at most {o['total']}."
        if not approved or approved["order_id"] != oid or abs(approved["amount"] - amount) > 0.01:
            record["proposal"] = {"order_id": oid, "amount": round(float(amount), 2), "reason": reason, "item": o["item"]}
            return ("PENDING_APPROVAL: the refund has NOT been issued yet. A human supervisor must approve it. "
                    "Tell the customer it is waiting for approval, or hand off to the user.")
        o["refunded"] = True
        record["done"] = {"order_id": oid, "amount": approved["amount"]}
        return f"REFUND_ISSUED: {approved['amount']} for order {oid}."

    return lookup_order, issue_refund


async def run_support_desk(data: dict, text: str, model: str) -> str:
    token = as_text(data.get("state"))
    orders, record = {k: dict(v) for k, v in ORDERS_TEMPLATE.items()}, {}
    trace = Trace()

    if token:                                           # ---- request 2: the human decides about the refund
        st = unpack_state(token, "p5")
        decision = as_text(data.get("feedback"))
        if not decision:
            raise UserError("Reply APPROVE to issue the refund, or DENY to refuse it.")
        approve = is_approval(decision)
        if not approve and not re.match(r"(?i)\s*(deny|denied|no|reject|decline|refuse)", decision):
            raise UserError("Please reply APPROVE or DENY.")
        prop = st["proposal"]
        lookup_order, issue_refund = _desk_tools(orders, record, prop if approve else None)
        async with llm(model) as client:
            refund_agent = AssistantAgent(
                "refund_agent", model_client=client, tools=[lookup_order, issue_refund], reflect_on_tool_use=True,
                handoffs=["user"],
                system_message=("You are the refund specialist. Follow the supervisor's decision exactly. "
                                "Write a short, polite message to the customer."))
            team = Swarm([refund_agent], termination_condition=HandoffTermination(target="user")
                         | SourceMatchTermination(["refund_agent"]) | MaxMessageTermination(8))
            if approve:
                content = (f"Customer message: {st['message']}\nThe human supervisor APPROVED the refund of {prop['amount']} for order "
                           f"{prop['order_id']}. Call issue_refund now with exactly order_id={prop['order_id']}, amount={prop['amount']}, "
                           "then tell the customer the result.")
            else:
                content = (f"Customer message: {st['message']}\nThe human supervisor DENIED the refund for order {prop['order_id']}. "
                           "Do NOT call issue_refund. Politely tell the customer and suggest an exchange or store credit instead.")
            result = await stream_run(team, HandoffMessage(source="user", target="refund_agent", content=content), trace)
        reply = last_text_from(result, "refund_agent") or "Your request has been processed."
        if approve:
            status = (f"**Refund status:** issued {record['done']['amount']} for order {record['done']['order_id']} (demo data)."
                      if record.get("done") else "**Refund status:** the refund could not be issued. See the agent notes below.")
        else:
            status = "**Refund status:** denied by the supervisor."
        return render("Support reply", reply, trace, status)

    # ---- request 1: the customer writes in
    message = as_text(data.get("message")) or (text if not data else "")
    if not message:
        return usage("Project 5 - Customer Support Desk",
                     "Send a customer message. Demo orders: A-1042 (shipped), A-1043 (delivered), A-1044 (processing).",
                     '{"input": "Where is order A-1042?"}')
    lookup_order, issue_refund = _desk_tools(orders, record, None)
    async with llm(model) as client:
        faq = await make_memory(*FAQ_NOTES)
        triage = AssistantAgent(
            "triage", model_client=client, handoffs=["orders_agent", "faq_agent", "refund_agent"],
            system_message=("You are the front desk of an online shop. Read the customer's message and transfer it to "
                            "exactly one specialist: orders_agent (order status, shipping, tracking), faq_agent "
                            "(policies, delivery times, payments, how things work) or refund_agent (refund or return "
                            "requests). Never answer the customer yourself."))
        orders_agent = AssistantAgent(
            "orders_agent", model_client=client, tools=[lookup_order], reflect_on_tool_use=True,
            system_message=("You handle order questions. Use lookup_order with the order id from the customer's message and "
                            "reply with a short, friendly status. If there is no order id, ask for it."))
        faq_agent = AssistantAgent(
            "faq_agent", model_client=client, memory=[faq],
            system_message=("You answer shop policy questions using ONLY the notes in memory. If the answer is not there, "
                            "say you will pass the question to a human colleague. Keep it short and friendly."))
        refund_agent = AssistantAgent(
            "refund_agent", model_client=client, tools=[lookup_order, issue_refund], reflect_on_tool_use=True,
            handoffs=["user"],
            system_message=("You handle refund requests. Call lookup_order, then call issue_refund with the order id, the "
                            "amount to refund (at most the order total) and the reason. Refunds always need human approval: "
                            "if issue_refund answers PENDING_APPROVAL, tell the customer it is waiting for approval. "
                            "Never claim a refund was issued unless the tool says REFUND_ISSUED."))
        team = Swarm([triage, orders_agent, faq_agent, refund_agent],
                     termination_condition=HandoffTermination(target="user")
                     | SourceMatchTermination(["orders_agent", "faq_agent", "refund_agent"]) | MaxMessageTermination(12))
        result = await stream_run(team, message, trace)

    reply = last_text_from(result) or "A colleague will follow up with you shortly."
    prop = record.get("proposal")
    if prop:
        body = (f"**Refund approval needed.** The refund agent prepared a refund of **{prop['amount']}** for order "
                f"**{prop['order_id']}** ({prop['item']}). Nothing has been refunded yet.\n\n"
                f"Message to the customer so far:\n\n{reply}")
        return with_review(render("Support desk", body, trace),
                           "Reply APPROVE to issue this refund, or DENY to refuse it.",
                           {"kind": "p5", "message": message, "proposal": prop})
    return render("Support reply", reply, trace)


# ============================================================================
# PROJECT 6 - Newsroom Desk: SelectorGroupChat + selector_prompt + candidate_func
# ============================================================================
async def run_newsroom(data: dict, text: str, model: str) -> str:
    topic = as_text(data.get("topic")) or (text if not data else "")
    if not topic:
        return usage("Project 6 - Newsroom Desk", "Send a news topic.",
                     '{"input": "Latest changes to electric bike rules"}')
    notes: list[str] = []

    def save_note(note: str) -> str:
        """Save one verified fact (with its source URL) to the newsroom notes."""
        notes.append(note.strip())
        return f"Saved note {len(notes)}."

    def read_notes() -> str:
        """Read all saved notes."""
        return "\n".join(f"{i}. {n}" for i, n in enumerate(notes, 1)) or "No notes saved yet."

    trace = Trace()
    async with llm(model) as client:
        searcher = AssistantAgent(
            "searcher", model_client=client, tools=[web_search], reflect_on_tool_use=True,
            system_message=("You are a news researcher. Use web_search for the topic and report 3 to 5 concrete findings, "
                            "each with its source URL. Report only what the search results say."))
        note_keeper = AssistantAgent(
            "note_keeper", model_client=client, tools=[save_note, read_notes], reflect_on_tool_use=True,
            system_message=("You are the note keeper. Save each finding from the searcher with save_note (one call per "
                            "finding, keep the source URL), then call read_notes and reply with the numbered notes."))
        fact_checker = AssistantAgent(
            "fact_checker", model_client=client,
            system_message=("You are a fact checker. Look at the saved notes. If key facts are missing or contradict each "
                            "other, reply 'NEEDS_MORE_FACTS:' and say what to look for. Otherwise reply 'FACTS_OK:' and "
                            "list the verified facts. Do not use outside knowledge."))
        writer = AssistantAgent(
            "writer", model_client=client,
            system_message=("You are a news writer. Write a short news brief (120 to 150 words) with a headline, using ONLY "
                            "the verified facts, and cite the source URLs. When the editor asks for changes, rewrite it."))
        editor = AssistantAgent(
            "editor", model_client=client,
            system_message=("You are the editor. Check the brief for accuracy against the notes, clarity and tone. If it is "
                            "ready, reply with exactly the word APPROVE and one short sentence. Otherwise list the changes "
                            "needed. Never write the word APPROVE when you want changes."))

        def candidates(messages) -> list[str]:
            chat = [m for m in messages if isinstance(m, BaseChatMessage)]      # the thread also holds tool events
            last = next((m for m in reversed(chat) if m.source != "user"), None)
            if last is None:
                return ["searcher"]
            text_ = last.to_model_text()
            searches = sum(1 for m in chat if m.source == "searcher")
            return {
                "searcher": ["note_keeper"],
                "note_keeper": ["fact_checker"],
                "fact_checker": ["searcher", "writer"] if ("NEEDS_MORE_FACTS" in text_ and searches < 2) else ["writer"],
                "writer": ["editor"],
                "editor": ["writer"],
            }.get(last.source, ["searcher"])

        team = SelectorGroupChat(
            [searcher, note_keeper, fact_checker, writer, editor], model_client=client,
            termination_condition=TextMentionTermination("APPROVE") | MaxMessageTermination(20),
            candidate_func=candidates,
            selector_prompt=("You are the editor-in-chief of a newsroom. Roles:\n{roles}\n\nConversation so far:\n{history}\n\n"
                             "Choose who speaks next from {participants}. If the fact_checker said NEEDS_MORE_FACTS, "
                             "choose searcher; otherwise choose writer. Return only the role name."))
        result = await stream_run(team, f"Write a short, fact-checked news brief about: {topic}", trace)
    brief = last_text_from(result, "writer")
    approved = "APPROVE" in last_text_from(result, "editor")
    extra = ("_The editor approved this brief._" if approved else "_The editor did not approve within the message limit; this is the latest draft._")
    if notes:
        extra += "\n\n**Saved notes**\n\n" + "\n".join(f"{i}. {clip(n, 300)}" for i, n in enumerate(notes, 1))
    return render("News brief", brief, trace, extra)


def _has(token: str):
    return lambda m: token in m.to_model_text()


def _not_has(token: str):
    return lambda m: token not in m.to_model_text()


# ============================================================================
# PROJECT 7 - Content Studio: GraphFlow with parallel fan-out / fan-in, a
# conditional loop, MessageFilterAgent, ListMemory and a human approval
# ============================================================================
def _filtered(agent: AssistantAgent) -> MessageFilterAgent:
    """Show this agent only the original brief and the researcher's latest facts."""
    return MessageFilterAgent(
        name=agent.name, wrapped_agent=agent,
        filter=MessageFilterConfig(per_source=[
            PerSourceFilter(source="user", position="first", count=1),
            PerSourceFilter(source="researcher", position="last", count=1)]))


async def run_content_studio(data: dict, text: str, model: str) -> str:
    token = as_text(data.get("state"))
    if token:
        return await _studio_review(unpack_state(token, "p7"), as_text(data.get("feedback")), model)

    brief = as_text(data.get("brief"))
    if not brief and data.get("product"):
        brief = (f"Product: {as_text(data.get('product'))}\nAudience: {as_text(data.get('audience'))}\n"
                 f"Tone of voice: {as_text(data.get('tone'))}")
    brief = brief or (text if not data else "")
    if not brief:
        return usage("Project 7 - Content Studio", "Send a campaign brief with the product, the audience and the tone of voice.",
                     '{"input": "Product: a reusable water bottle that tracks hydration. Audience: college students. Tone of voice: playful and short."}')
    m = re.search(r"(?im)^\s*tone(?: of voice)?\s*[:\-]\s*(.+)$", brief)
    tone = m.group(1).strip() if m else "Follow the tone of voice described in the brief."

    trace = Trace()
    async with llm(model) as client:
        voice = await make_memory(f"Brand voice: {tone}")
        researcher = AssistantAgent(
            "researcher", model_client=client, tools=[web_search], reflect_on_tool_use=True,
            system_message=("You are a market researcher. Use web_search once or twice for the product and audience in the "
                            "brief. Return 5 short, concrete facts, each with its source URL. Do not invent facts."))
        copywriter = _filtered(AssistantAgent(
            "copywriter", model_client=client, memory=[voice],
            system_message="You are a copywriter. Write about 150 words of blog copy using the researcher's facts and the brand voice."))
        seo = _filtered(AssistantAgent(
            "seo_strategist", model_client=client,
            system_message="You are an SEO strategist. Give an SEO title (max 60 characters), a meta description (max 155 characters) and 8 keywords."))
        social = _filtered(AssistantAgent(
            "social_writer", model_client=client, memory=[voice],
            system_message="You are a social media writer. Write 3 posts (LinkedIn, X, Instagram), each under 280 characters with hashtags, in the brand voice."))
        editor = AssistantAgent(
            "editor", model_client=client, memory=[voice],
            system_message=("You are the editor. Combine the blog copy, the SEO details and the social posts into one CONTENT PACK "
                            "with the sections: Blog copy, SEO, Social posts. Check every claim against the researcher's facts and fix "
                            "the tone. If the facts are too thin to support the copy, reply ONLY with 'FACTS_MISSING:' and what to "
                            "look for. Do this at most once: if FACTS_MISSING already appears earlier in the conversation, never "
                            "write it again."))
        approver = human_agent("approver")

        b = DiGraphBuilder()
        for a in (researcher, copywriter, seo, social, editor, approver):
            b.add_node(a)
        for writer in (copywriter, seo, social):                       # parallel fan-out
            b.add_edge(researcher, writer)
            b.add_edge(writer, editor)                                 # fan-in: editor waits for all three
        b.add_edge(editor, researcher, condition=_has("FACTS_MISSING"),   # conditional loop
                   activation_group="more_facts", activation_condition="any")
        b.add_edge(editor, approver, condition=_not_has("FACTS_MISSING"))
        b.set_entry_point(researcher)
        flow = GraphFlow(b.get_participants(), graph=b.build(),
                         termination_condition=TextMentionTermination(WAIT) | MaxMessageTermination(30))
        result = await stream_run(flow, brief, trace)

    pack = last_text_from(result, "editor")
    if not pack:
        raise RuntimeError("The editor did not produce a content pack.")
    state = {"kind": "p7", "brief": brief, "tone": tone, "pack": pack}
    return with_review(render("Content pack (draft)", pack, trace),
                       "Approve this content pack, or tell the editor what to change.", state)


async def _studio_review(st: dict, feedback: str, model: str) -> str:
    if not feedback:
        raise UserError("Type what you want changed, or APPROVE to accept the content pack.")
    if is_approval(feedback):
        return f"## Approved content pack\n\n{st['pack']}\n\n_Approved by you._"
    trace = Trace()
    async with llm(model) as client:
        voice = await make_memory(f"Brand voice: {st['tone']}")
        approver = human_agent("approver", feedback)
        editor = AssistantAgent(
            "editor", model_client=client, memory=[voice],
            system_message=("You are the editor. Revise the content pack exactly as the reviewer asks. Keep all sections "
                            "(Blog copy, SEO, Social posts) and output the complete revised pack."))
        b = DiGraphBuilder()
        b.add_node(approver)
        b.add_node(editor)
        b.add_edge(approver, editor, condition=_not_has("APPROVE"))        # "revise" path
        b.set_entry_point(approver)
        flow = GraphFlow(b.get_participants(), graph=b.build(), termination_condition=MaxMessageTermination(6))
        task = f"Campaign brief:\n{st['brief']}\n\nCurrent content pack:\n{st['pack']}\n\nThe reviewer now gives feedback."
        result = await stream_run(flow, task, trace)
    pack = last_text_from(result, "editor") or st["pack"]
    return with_review(render("Revised content pack", pack, trace),
                       "Approve this version, or ask for more changes.", {**st, "pack": pack})


# ============================================================================
# PROJECT 8 - Company Intelligence Brief: teams wrapped as single agents
# (SocietyOfMindAgent), a shared ListMemory and a token budget
# ============================================================================
async def run_company_brief(data: dict, text: str, model: str) -> str:
    company = as_text(data.get("company")) or (text if not data else "")
    if not company:
        return usage("Project 8 - Company Intelligence Brief", "Send a company name.", '{"input": "Infosys"}')
    trace = Trace()
    async with llm(model) as client:
        shared = await make_memory()

        async def save_note(note: str) -> str:
            """Save one verified finding or figure (with its source) to the shared team notes."""
            await shared.add(MemoryContent(content=note.strip(), mime_type=MemoryMimeType.TEXT))
            return "Saved to the shared notes."

        searcher = AssistantAgent(
            "searcher", model_client=client, tools=[web_search], memory=[shared], reflect_on_tool_use=True,
            system_message=f"You are a market researcher. Use web_search to learn what {company} does, its market and main competitors. Report 4 facts with source URLs.")
        summariser = AssistantAgent(
            "summariser", model_client=client, tools=[save_note], memory=[shared], reflect_on_tool_use=True,
            system_message="You are a summariser. Save the 3 most important market findings with save_note (one call each, keep the source), then give a 3-line summary.")
        market_team = SocietyOfMindAgent(
            "market_research_team", team=RoundRobinGroupChat([searcher, summariser], max_turns=2), model_client=client,
            description="A team that researches the company's market, products and competitors.")

        collector = AssistantAgent(
            "numbers_collector", model_client=client, tools=[web_search], memory=[shared], reflect_on_tool_use=True,
            system_message=f"You collect key figures for {company} (revenue, profit, employees, growth) with web_search. Report each figure with its source URL and year. Never guess a number.")
        ratio_analyst = AssistantAgent(
            "ratio_analyst", model_client=client, tools=[calculator, save_note], memory=[shared], reflect_on_tool_use=True,
            system_message="You are a ratio analyst. Use the calculator tool for every ratio or growth rate (for example profit margin), then save the figures and results with save_note.")
        financials_team = SocietyOfMindAgent(
            "financials_team", team=RoundRobinGroupChat([collector, ratio_analyst], max_turns=2), model_client=client,
            description="A team that collects and analyses the company's key financial figures.")

        skeptic = AssistantAgent(
            "skeptic", model_client=client, memory=[shared],
            system_message="You are a skeptic. Read the shared notes and list up to 4 claims or figures that are weak, unsourced or possibly outdated. Be specific.")
        writer = AssistantAgent(
            "brief_writer", model_client=client, memory=[shared],
            system_message=(f"You write a one-page company brief about {company} with sections: Overview, Market, Key figures, Risks. "
                            "Use ONLY the shared notes. Address the skeptic's points: drop unverified figures or label them 'unverified'. "
                            "Cite sources. On the very last line write exactly: BRIEF COMPLETE"))

        def candidates(messages) -> list[str]:
            spoken = {m.source for m in messages if isinstance(m, BaseChatMessage)}
            teams = [n for n in ("market_research_team", "financials_team") if n not in spoken]
            if teams:
                return teams
            return ["skeptic"] if "skeptic" not in spoken else ["brief_writer"]

        orchestrator = SelectorGroupChat(
            [market_team, financials_team, skeptic, writer], model_client=client,
            termination_condition=TokenUsageTermination(max_total_token=TOKEN_BUDGET)       # budget guard
            | MaxMessageTermination(12) | TextMentionTermination("BRIEF COMPLETE"),
            candidate_func=candidates,
            selector_prompt=("You lead a company-research orchestrator. Roles:\n{roles}\n\nConversation so far:\n{history}\n\n"
                             "Choose who speaks next from {participants}. Both teams must report before the skeptic, and the "
                             "skeptic before the brief_writer. Return only the role name."))
        result = await stream_run(orchestrator, f"Prepare a one-page intelligence brief about the company: {company}", trace)
        notes = [c.content for c in (await shared.query()).results]

    brief = last_text_from(result, "brief_writer").replace("BRIEF COMPLETE", "").strip()
    note_md = "**Shared team notes**\n\n" + "\n".join(f"{i}. {clip(str(n), 300)}" for i, n in enumerate(notes, 1)) if notes else ""
    if not brief:
        brief = (f"The brief was not finished ({result.stop_reason}). The token budget of {TOKEN_BUDGET} is a hard stop. "
                 "The notes the teams collected so far are below.")
    return render("Company brief", brief, trace, note_md).replace("BRIEF COMPLETE", "").replace("\n\n\n", "\n\n")


# ============================================================================
# PROJECT 9 - Feature Factory: GraphFlow with conditional edges and loops,
# CodeExecutorAgent, save_state / load_state, write_file / read_file, a human OK
# ============================================================================
def _agent_states(team_state: dict) -> dict:
    return (team_state or {}).get("agent_states", {})


async def _restore_agents(agents, team_state: dict) -> bool:
    """Reload each agent's saved memory (AutoGen load_state). Returns True if everything loaded."""
    ok = True
    states = _agent_states(team_state)
    for a in agents:
        if a.name in states:
            try:
                await a.load_state(states[a.name])
            except Exception as e:
                log.warning("Could not restore %s: %s", a.name, e)
                ok = False
    return ok


async def run_feature_factory(data: dict, text: str, model: str) -> str:
    token = as_text(data.get("state"))
    st, feedback = {}, ""
    if token:
        st = unpack_state(token, "p9")
        feedback = as_text(data.get("feedback"))
        if not feedback:
            raise UserError("Type what you want changed, or APPROVE to merge.")
        if is_approval(feedback):
            return (f"## Merged\n\nThe feature was merged after your final OK.\n\n**Final code and tests**\n\n{st['code']}\n\n"
                    f"**Docs**\n\n{st['docs']}\n\n**Last test run**\n\n```\n{clip(st['run_output'], 1500)}\n```")
        request = st["request"]
    else:
        request = as_text(data.get("feature")) or (text if not data else "")
        if not request:
            return usage("Project 9 - Feature Factory", "Send a feature request in plain English.",
                         '{"input": "Add a function that validates email addresses."}')
    fresh = not token
    run_dir = new_run_dir("factory")
    trace = Trace()

    async with llm(model) as client:
        def write_file(filename: str, content: str) -> str:
            """Save a text file (for example the docs) in the project folder."""
            name = os.path.basename(filename) or "notes.txt"
            with open(os.path.join(run_dir, name), "w", encoding="utf-8") as f:
                f.write(content[:50_000])
            return f"Saved {name}."

        def read_file(filename: str) -> str:
            """Read a text file from the project folder."""
            try:
                with open(os.path.join(run_dir, os.path.basename(filename)), "r", encoding="utf-8") as f:
                    return f.read()[:20_000]
            except OSError:
                return "File not found."

        planner = AssistantAgent(
            "planner", model_client=client,
            system_message=("You are a planner. Turn the feature request into a short spec: function name and signature, "
                            "behaviour, and 3 to 5 edge cases (max 8 bullet points)."))
        test_writer = AssistantAgent(
            "test_writer", model_client=client,
            system_message=("You write tests FIRST. Output ONE ```python block of plain assert statements that call the function "
                            "by its name (do not define the function). 5 to 8 asserts including edge cases."))
        coder = AssistantAgent(
            "coder", model_client=client, tools=[read_file],
            system_message=("You are a Python developer. Output ONE ```python block that contains the implementation first, "
                            "followed by the test asserts copied exactly from the test writer. Standard library only, no input(), "
                            "no files, no network. If you receive failing test output or review feedback, fix the code and send the "
                            "complete corrected block again."))
        runner = code_runner("test_runner", run_dir, "coder")
        security = AssistantAgent(
            "security_reviewer", model_client=client,
            system_message=("You are a security reviewer. Check the code for injection, unsafe eval/exec, catastrophic regular "
                            "expressions and unbounded input. Reply 'SECURITY_FAIL:' plus the problems, or 'SECURITY_PASS:' plus one line."))
        reviewer = AssistantAgent(
            "reviewer", model_client=client,
            system_message=("You are a code reviewer. Check the code against the spec for correctness, readability and edge cases. "
                            "Reply 'CHANGES_NEEDED:' plus a short list, or 'LGTM:' plus one line."))
        doc_writer = AssistantAgent(
            "doc_writer", model_client=client, tools=[write_file], reflect_on_tool_use=True,
            system_message=("You are a technical writer. Write short Markdown docs: purpose, parameters, return value, an example, "
                            "and the final code in a ```python block. Save them with write_file as feature_docs.md, then output the docs."))
        approver = human_agent("final_approver")

        into_coder = dict(activation_group="into_coder", activation_condition="any")
        b = DiGraphBuilder()
        nodes = [coder, runner, security, reviewer, doc_writer, approver] if not fresh else \
            [planner, test_writer, coder, runner, security, reviewer, doc_writer, approver]
        for n in nodes:
            b.add_node(n)
        if fresh:
            b.add_edge(planner, test_writer)
            b.add_edge(test_writer, coder, **into_coder)
        b.add_edge(coder, runner)
        b.add_edge(runner, coder, condition=_not_has(EXECUTION_OK), **into_coder)     # tests failed: fix
        b.add_edge(runner, security, condition=_has(EXECUTION_OK))                    # tests passed
        b.add_edge(security, coder, condition=_has("SECURITY_FAIL"), **into_coder)    # vulnerable: fix
        b.add_edge(security, reviewer, condition=_has("SECURITY_PASS"))
        b.add_edge(reviewer, coder, condition=_has("CHANGES_NEEDED"), **into_coder)   # changes needed: fix
        b.add_edge(reviewer, doc_writer, condition=_has("LGTM"))
        b.add_edge(doc_writer, approver)
        b.set_entry_point(planner if fresh else coder)
        flow = GraphFlow(b.get_participants(), graph=b.build(),
                         termination_condition=TextMentionTermination(WAIT) | MaxMessageTermination(40))

        resumed = ""
        if not fresh:
            ok = await _restore_agents([coder, security, reviewer, doc_writer], st.get("team_state", {}))
            resumed = ("_Resumed from the saved state (AutoGen load_state)._" if ok
                       else "_Continued from the saved code and tests (the saved agent memory could not be fully restored)._")
            task = (f"Feature request: {request}\n\nSpec:\n{st['spec']}\n\nTests:\n{st['tests']}\n\nCurrent code:\n{st['code']}\n\n"
                    f"The human reviewer asked for these changes:\n{feedback}\n\nFix the code accordingly.")
        else:
            task = f"Feature request: {request}"
        result = await stream_run(flow, task, trace)
        team_state = await flow.save_state()                                          # resumable state

    by = lambda name: last_text_from(result, name)
    finished = any(m.source == "final_approver" for m in result.messages)
    if not finished:
        return render("The factory did not finish", "The tests, security check or review did not pass within the loop limit. "
                      "The conversation below shows each attempt. Try a simpler request.", trace, resumed)
    state = {"kind": "p9", "request": request, "spec": by("planner") or st.get("spec", ""),
             "tests": by("test_writer") or st.get("tests", ""), "code": by("coder"), "docs": by("doc_writer"),
             "run_output": by("test_runner"), "team_state": team_state}
    summary = (f"**Tests:** passed\n\n**Security review:** {clip(by('security_reviewer'), 200)}\n\n"
               f"**Code review:** {clip(by('reviewer'), 200)}\n\n**Final code and tests**\n\n{state['code']}\n\n"
               f"**Docs**\n\n{state['docs']}")
    return with_review(render("Feature ready for your final OK", summary, trace, resumed),
                       "Reply APPROVE to merge, or describe what to change.", state)


# ============================================================================
# PROJECT 10 - Autonomous Research Lab: an orchestrator over three nested teams
# (SocietyOfMind, GraphFlow, RoundRobin), shared ListMemory, a human checkpoint,
# saved state and a hard budget (tokens, time, messages)
# ============================================================================
async def run_research_lab(data: dict, text: str, model: str) -> str:
    token = as_text(data.get("state"))
    st, feedback = {}, ""
    if token:
        st = unpack_state(token, "p10")
        feedback = as_text(data.get("feedback"))
        if not feedback:
            raise UserError("Type your checkpoint feedback, or APPROVE to let the lab write the draft.")
        goal = st["goal"]
    else:
        goal = as_text(data.get("goal")) or (text if not data else "")
        if not goal:
            return usage("Project 10 - Autonomous Research Lab", "Send a research goal.",
                         '{"input": "Does caching reduce latency for repeated queries?"}')
    writing = bool(token)
    run_dir = new_run_dir("lab")
    trace = Trace()

    async with llm(model) as client:
        shared = await make_memory(*(st.get("notes", [])))

        async def save_note(note: str) -> str:
            """Save one finding or result (with its source) to the shared research notes."""
            await shared.add(MemoryContent(content=note.strip(), mime_type=MemoryMimeType.TEXT))
            return "Saved to the shared research notes."

        # --- Literature team (SocietyOfMindAgent around a RoundRobin team)
        searcher = AssistantAgent(
            "searcher", model_client=client, tools=[web_search], memory=[shared], reflect_on_tool_use=True,
            system_message="You search the web for sources on the research goal. Report 3 promising sources with URL and one line each.")
        reader = AssistantAgent(
            "paper_reader", model_client=client, tools=[fetch_page, save_note], memory=[shared], reflect_on_tool_use=True,
            system_message="You read ONE of the sources with fetch_page, then save the 2 key findings with save_note (keep the URL) and summarise them.")
        literature = SocietyOfMindAgent(
            "literature_team", team=RoundRobinGroupChat([searcher, reader], max_turns=2), model_client=client,
            description="Finds and reads sources about the research goal.")

        # --- Experiments team (SocietyOfMindAgent around a GraphFlow)
        hypothesis = AssistantAgent(
            "hypothesis_agent", model_client=client, memory=[shared],
            system_message="You write ONE testable hypothesis and a tiny experiment design that can be simulated in Python with the standard library.")
        exp_coder = AssistantAgent(
            "experiment_coder", model_client=client,
            system_message=("Write ONE ```python block that runs the experiment as a small simulation using only the standard library "
                            "(random, statistics, math, collections, time, json). Use random.seed(0), simulate delays by counting steps "
                            "instead of sleeping, print the measured results clearly. No files, no network, no input(). If you get an "
                            "error, fix the code and send the complete block again."))
        exp_runner = code_runner("experiment_runner", run_dir, "experiment_coder")
        analyst = AssistantAgent(
            "analyst", model_client=client, tools=[save_note], reflect_on_tool_use=True,
            system_message=("You analyse the experiment output. Use ONLY numbers in the output. Save the key result with save_note and "
                            "explain it in 3 lines. Only if the result is inconclusive, and only once, end with NEW_EXPERIMENT."))
        reporter = AssistantAgent(
            "experiment_reporter", model_client=client,
            system_message=("You write the final experiment report in 4 short lines: hypothesis, method, measured result, conclusion. "
                            "Use only the experiment output and the analysis."))
        gb = DiGraphBuilder()
        for a in (hypothesis, exp_coder, exp_runner, analyst, reporter):
            gb.add_node(a)
        gb.add_edge(hypothesis, exp_coder, activation_group="into_coder", activation_condition="any")
        gb.add_edge(exp_coder, exp_runner)
        gb.add_edge(exp_runner, exp_coder, condition=_not_has(EXECUTION_OK), activation_group="into_coder", activation_condition="any")
        gb.add_edge(exp_runner, analyst, condition=_has(EXECUTION_OK))
        gb.add_edge(analyst, hypothesis, condition=_has("NEW_EXPERIMENT"), activation_group="again", activation_condition="any")
        gb.add_edge(analyst, reporter, condition=_not_has("NEW_EXPERIMENT"))
        gb.set_entry_point(hypothesis)
        experiments = SocietyOfMindAgent(
            "experiments_team", team=GraphFlow(gb.get_participants(), graph=gb.build(), termination_condition=MaxMessageTermination(14)),
            model_client=client, description="Designs, runs and analyses a small experiment with real code.")

        # --- Review team (SocietyOfMindAgent around a RoundRobin team)
        paper_writer = AssistantAgent(
            "paper_writer", model_client=client, memory=[shared],
            system_message=("You write the research draft: Title, Question, Sources, Experiment and results, Conclusion, Limits. Use ONLY the shared "
                            "notes, the experiment results and the human feedback. Include the source URLs. When the critic comments, revise the draft."))
        critic = AssistantAgent(
            "critic", model_client=client, memory=[shared],
            system_message="You are a critic. Check the draft against the notes: list up to 3 unsupported claims or gaps.")
        review = SocietyOfMindAgent(
            "review_team", team=RoundRobinGroupChat([paper_writer, critic], max_turns=3), model_client=client,
            description="Writes the research draft and critiques it.")

        checkpoint = human_agent("checkpoint")

        def candidates(messages) -> list[str]:
            spoken = {m.source for m in messages if isinstance(m, BaseChatMessage)}
            if writing:
                return ["review_team"]
            if "literature_team" not in spoken:
                return ["literature_team"]
            if "experiments_team" not in spoken:
                return ["experiments_team"]
            return ["checkpoint"]

        stop = (SourceMatchTermination(["review_team"]) if writing else TextMentionTermination(WAIT))
        orchestrator = SelectorGroupChat(
            [literature, experiments, review, checkpoint], model_client=client,
            termination_condition=stop | TokenUsageTermination(max_total_token=TOKEN_BUDGET)   # budget guard
            | TimeoutTermination(RUN_TIMEOUT_SECONDS - 90) | MaxMessageTermination(10),
            candidate_func=candidates,
            selector_prompt=("You are the research-lab orchestrator. Roles:\n{roles}\n\nConversation so far:\n{history}\n\n"
                             "Order: literature_team, then experiments_team, then the human checkpoint, then review_team. "
                             "Choose the next speaker from {participants}. Return only the role name."))

        resumed = ""
        if writing:
            try:
                await orchestrator.load_state(st["team_state"])
                resumed = "_Resumed from the saved state (AutoGen load_state)._"
            except Exception as e:
                log.warning("load_state failed: %s", e)
                resumed = "_Continued from the saved notes (the saved team state could not be restored)._"
            notes_text = "\n".join(f"- {clip(n, 300)}" for n in st.get("notes", []))
            task = (f"Research goal: {goal}\n\nLiterature summary:\n{st.get('literature', '')}\n\nExperiment findings:\n{st.get('experiments', '')}\n\n"
                    f"Shared notes:\n{notes_text}\n\nHuman checkpoint feedback: {feedback}\n\nNow write the research draft.")
        else:
            task = (f"Research goal: {goal}\n\nFirst the literature team collects sources, then the experiments team runs a small real "
                    "experiment, then the human checkpoint reviews the findings.")
        result = await stream_run(orchestrator, task, trace)
        team_state = await orchestrator.save_state()                                      # resumable state
        notes = [str(c.content) for c in (await shared.query()).results]

    notes_md = ("**Saved research notes**\n\n" + "\n".join(f"{i}. {clip(n, 300)}" for i, n in enumerate(notes, 1))) if notes else ""
    if writing:
        draft = last_text_from(result, "review_team")
        if not draft:
            raise RuntimeError(f"The review team did not produce a draft ({result.stop_reason}).")
        return render("Research draft", draft, trace, "\n\n".join(x for x in (resumed, notes_md) if x))

    budget_note = "" if WAIT in str(result.stop_reason) else (
        f"_The hard budget stopped the lab early ({result.stop_reason}). Review what was found so far._")
    findings = (f"**Literature:** {clip(last_text_from(result, 'literature_team'), 900)}\n\n"
                f"**Experiment:** {clip(last_text_from(result, 'experiments_team'), 900)}")
    state = {"kind": "p10", "goal": goal, "notes": notes, "team_state": team_state,
             "literature": last_text_from(result, "literature_team"), "experiments": last_text_from(result, "experiments_team")}
    return with_review(render("Checkpoint: findings so far", findings, trace, "\n\n".join(x for x in (budget_note, notes_md) if x)),
                       "Approve to let the lab write the research draft, or add direction for the writer.", state)


# ============================================================================
# FastAPI app
# ============================================================================
app = FastAPI(
    title="AutoGen Multi-Agent Projects",
    description="Ten AutoGen projects behind one API. POST {\"input\": \"...\"} -> {\"output\": \"...\"}.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

RUN_SLOTS = asyncio.Semaphore(MAX_CONCURRENT_RUNS)


class Query(BaseModel):
    input: str = Field(..., min_length=1, max_length=8_000_000, description="Text input for the project")


async def execute(fn, query: Query) -> dict:
    """Run one project: parse input, limit concurrency, retry once on the backup model, give clear errors."""
    data, text = parse_input(query.input)
    try:
        await asyncio.wait_for(RUN_SLOTS.acquire(), QUEUE_WAIT_SECONDS)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=429, detail="The server is busy with other runs. Please try again in a minute.")
    try:
        try:
            output = await asyncio.wait_for(fn(data, text, PRIMARY_MODEL), RUN_TIMEOUT_SECONDS)
        except (UserError, MissingKey, HTTPException, asyncio.TimeoutError):
            raise
        except Exception as exc:
            if BACKUP_MODEL != PRIMARY_MODEL and _can_try_backup(exc):
                log.warning("Primary model failed (%s). Trying the backup model.", str(exc)[:120])
                output = await asyncio.wait_for(fn(data, text, BACKUP_MODEL), RUN_TIMEOUT_SECONDS)
            else:
                raise
        return {"output": output}
    except HTTPException:
        raise
    except UserError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except MissingKey as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="The agents took too long and were stopped. Try a simpler input.")
    except Exception as exc:
        log.exception("Project run failed")
        code, message = friendly_error(exc)
        raise HTTPException(status_code=code, detail=message)
    finally:
        RUN_SLOTS.release()


@app.post("/autogen/agent1")
async def autogen_agent1(query: Query):
    """Project 1 - Research Assistant."""
    return await execute(run_research_assistant, query)


@app.post("/autogen/agent2")
async def autogen_agent2(query: Query):
    """Project 2 - Writer and Critic Loop."""
    return await execute(run_writer_critic, query)


@app.post("/autogen/agent3")
async def autogen_agent3(query: Query):
    """Project 3 - Trip Planner with You in the Loop."""
    return await execute(run_trip_planner, query)


@app.post("/autogen/agent4")
async def autogen_agent4(query: Query):
    """Project 4 - Data Analyst that Runs Its Own Code."""
    return await execute(run_data_analyst, query)


@app.post("/autogen/agent5")
async def autogen_agent5(query: Query):
    """Project 5 - Customer Support Desk."""
    return await execute(run_support_desk, query)


@app.post("/autogen/agent6")
async def autogen_agent6(query: Query):
    """Project 6 - Newsroom Desk."""
    return await execute(run_newsroom, query)


@app.post("/autogen/agent7")
async def autogen_agent7(query: Query):
    """Project 7 - Content Studio."""
    return await execute(run_content_studio, query)


@app.post("/autogen/agent8")
async def autogen_agent8(query: Query):
    """Project 8 - Company Intelligence Brief."""
    return await execute(run_company_brief, query)


@app.post("/autogen/agent9")
async def autogen_agent9(query: Query):
    """Project 9 - Feature Factory."""
    return await execute(run_feature_factory, query)


@app.post("/autogen/agent10")
async def autogen_agent10(query: Query):
    """Project 10 - Autonomous Research Lab."""
    return await execute(run_research_lab, query)


@app.get("/health")
def health():
    return {"status": "ok", "gemini_key_configured": bool(_GEMINI_KEY), "model": PRIMARY_MODEL, "projects": 10}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard():
    return DASHBOARD_HTML


# ----------------------------------------------------------------------------
# Demo dashboard (served at "/")
# ----------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AutoGen Multi-Agent Projects</title>
<style>
:root{--bg:#f6f7fb;--card:#fff;--text:#1b2233;--muted:#667085;--line:#e3e6ef;--accent:#0e7490;--accent-soft:#e6f6fa;--ok:#059669;--warn:#b45309;--err:#b42318;--code:#f1f3f9}
@media (prefers-color-scheme:dark){:root{--bg:#0e1420;--card:#171e2e;--text:#e8ebf5;--muted:#9aa3bd;--line:#29324a;--accent:#38bdf8;--accent-soft:#12293a;--ok:#34d399;--warn:#fbbf24;--err:#f87171;--code:#202a40}}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);line-height:1.55}
header{padding:28px 20px 8px;max-width:1150px;margin:0 auto}
h1{margin:0 0 4px;font-size:1.7rem}
.sub{color:var(--muted);margin:0}
.badges{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
.badge{font-size:.78rem;padding:3px 10px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.ok{color:var(--ok);border-color:var(--ok)}.badge.bad{color:var(--err);border-color:var(--err)}
.layout{max-width:1150px;margin:16px auto 60px;padding:0 20px;display:grid;grid-template-columns:270px 1fr;gap:18px}
@media(max-width:850px){.layout{grid-template-columns:1fr}}
nav{display:flex;flex-direction:column;gap:7px}
@media(max-width:850px){nav{flex-direction:row;overflow-x:auto;padding-bottom:4px}nav button{min-width:200px}}
nav button{text-align:left;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:8px 12px;cursor:pointer;color:var(--text);font:inherit}
nav button.active{border-color:var(--accent);background:var(--accent-soft)}
nav .n{font-weight:700;color:var(--accent);margin-right:6px}
nav small{display:block;color:var(--muted)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;min-width:0}
.panel h2{margin:0 0 6px;font-size:1.3rem}
.tag{display:inline-block;font-size:.74rem;padding:2px 9px;border-radius:999px;background:var(--accent-soft);color:var(--accent);font-weight:600;margin-right:4px}
.tag.lvl{background:var(--code);color:var(--muted)}
.route{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.82rem;color:var(--muted);margin-left:6px}
.problem{color:var(--muted);margin:10px 0}
.concepts{margin:6px 0}
.steps{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:10px 0 16px}
.steps span{font-size:.78rem;background:var(--code);border-radius:8px;padding:3px 9px}
.steps i{color:var(--muted);font-style:normal}
label{display:block;font-weight:600;font-size:.88rem;margin:12px 0 4px}
input[type=text],textarea{width:100%;font:inherit;padding:9px 11px;border-radius:9px;border:1px solid var(--line);background:var(--bg);color:var(--text)}
textarea{min-height:90px;resize:vertical}
.hint{font-size:.78rem;color:var(--muted);margin-top:3px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px;align-items:center}
button.btn{font:inherit;font-weight:600;border-radius:9px;padding:9px 16px;cursor:pointer;border:1px solid var(--accent);background:var(--accent);color:#fff}
@media(prefers-color-scheme:dark){button.btn{color:#04212b}}
button.btn.ghost{background:transparent;color:var(--accent)}
button.btn.danger{background:transparent;color:var(--err);border-color:var(--err)}
button.btn:disabled{opacity:.55;cursor:not-allowed}
.mini{font-size:.8rem;padding:4px 10px}
.status{margin-top:14px;font-size:.9rem;color:var(--muted)}
.spin{display:inline-block;width:14px;height:14px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:s 1s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
.error{margin-top:14px;padding:10px 12px;border-radius:9px;border:1px solid var(--err);color:var(--err)}
.out{margin-top:16px;border:1px solid var(--line);border-radius:12px;padding:6px 18px 14px;background:var(--bg);overflow-x:auto}
.out h1,.out h2,.out h3,.out h4{margin:1em 0 .4em}
.out h4{font-size:.95rem;color:var(--accent)}
.out table{border-collapse:collapse;margin:10px 0;font-size:.9rem}
.out th,.out td{border:1px solid var(--line);padding:5px 9px;text-align:left;vertical-align:top}
.out code{background:var(--code);padding:1px 5px;border-radius:5px;font-size:.88em}
.out pre{background:var(--code);padding:10px;border-radius:8px;overflow-x:auto}
.out pre code{background:none;padding:0}
.out blockquote{border-left:3px solid var(--line);margin:8px 0;padding:2px 12px;color:var(--muted)}
.out a{color:var(--accent)}
.review{margin-top:14px;border:1px dashed var(--warn);border-radius:12px;padding:12px 16px}
.review b.t{color:var(--warn)}
details{margin-top:14px;font-size:.88rem}
summary{cursor:pointer;color:var(--accent);font-weight:600}
details .out{margin-top:8px;font-size:.9rem}
details pre.raw{background:var(--code);padding:10px;border-radius:8px;overflow-x:auto;white-space:pre-wrap;word-break:break-word}
.note{margin-top:10px;font-size:.82rem;color:var(--muted);border-left:3px solid var(--line);padding-left:10px}
footer{max-width:1150px;margin:0 auto 40px;padding:0 20px;color:var(--muted);font-size:.82rem}
footer a{color:var(--accent)}
</style>
</head>
<body>
<header>
  <h1>AutoGen Multi-Agent Projects</h1>
  <p class="sub">Ten multi-agent systems, from one agent with tools to an autonomous research lab. Pick a project, give it an input and watch the agents work.</p>
  <div class="badges"><span class="badge" id="b-api">checking API...</span><span class="badge" id="b-model"></span><span class="badge">AutoGen + Google Gemini</span></div>
</header>
<div class="layout">
  <nav id="nav"></nav>
  <main class="panel" id="panel"></main>
</div>
<footer>
  Runs take 20 seconds to a few minutes because several agents work one after another (the bigger projects use many model calls). The first request after a quiet period can also be slower while the free server wakes up.
  Projects 3, 5, 7, 9 and 10 pause for your decision. API docs: <a href="/docs">/docs</a> &middot; Health: <a href="/health">/health</a>
</footer>

<script>
"use strict";
var SAMPLE_CSV = "region,month,amount\nNorth,Jan,120\nSouth,Jan,90\nEast,Jan,75\nNorth,Feb,150\nSouth,Feb,60\nEast,Feb,110\nWest,Feb,95";

var PROJECTS = [
  {id:1, level:"Beginner", title:"Research Assistant", pattern:"One agent + tools",
   concepts:["AssistantAgent","Tools (Python functions)","reflect_on_tool_use"],
   problem:"Looking facts up and doing the maths by hand is slow and easy to get wrong.",
   steps:["question","research_agent","web_search / calculator","answer + sources"]},
  {id:2, level:"Beginner", title:"Writer and Critic Loop", pattern:"RoundRobinGroupChat",
   concepts:["RoundRobinGroupChat","AssistantAgent x 2","TextMentionTermination","MaxMessageTermination"],
   problem:"A first draft is rarely good enough, and reviewing it takes another person.",
   steps:["task","writer","critic","APPROVE or message limit","final draft"]},
  {id:3, level:"Beginner", title:"Trip Planner with You in the Loop", pattern:"Human in the loop",
   concepts:["UserProxyAgent","RoundRobinGroupChat","ListMemory","get_weather tool"],
   problem:"Trip plans ignore the weather and your taste, and you cannot steer them as they are written.",
   steps:["request","planner (weather + memory)","you (UserProxyAgent)","APPROVE","itinerary"], hitl:{approve:"Approve itinerary", change:"Request changes", ask:true}},
  {id:4, level:"Intermediate", title:"Data Analyst that Runs Its Own Code", pattern:"CodeExecutorAgent",
   concepts:["CodeExecutorAgent","Local code executor","Error-feedback loop","RoundRobinGroupChat"],
   problem:"Spreadsheet questions need code, and AI-written code often has bugs nobody runs.",
   steps:["question + CSV","coder","code runs for real","analyst (error? back to coder)","figures + summary"]},
  {id:5, level:"Intermediate", title:"Customer Support Desk", pattern:"Swarm + handoffs",
   concepts:["Swarm","Handoffs","HandoffTermination","UserProxyAgent"],
   problem:"Support tickets bounce between teams, and refunds need a person to approve them.",
   steps:["message","triage","orders / FAQ / refund agent","you approve refunds","reply"], hitl:{approve:"Approve refund", change:"Deny refund", ask:false, changeValue:"DENY"},
   note:"Demo orders: A-1042 (shipped), A-1043 (delivered), A-1044 (processing). Refunds only work on delivered orders."},
  {id:6, level:"Intermediate", title:"Newsroom Desk", pattern:"SelectorGroupChat",
   concepts:["SelectorGroupChat","selector_prompt","candidate_func","Combined termination"],
   problem:"A news brief needs gathering, checking, writing and editing, and someone has to decide who goes next.",
   steps:["topic","a model picks who speaks","searcher","note keeper","fact checker","writer","editor (APPROVE)"]},
  {id:7, level:"Advanced", title:"Content Studio", pattern:"GraphFlow",
   concepts:["GraphFlow + DiGraphBuilder","Parallel fan-out / fan-in","Conditional edge","MessageFilterAgent","ListMemory"],
   problem:"One campaign needs blog copy, SEO and social posts, written in parallel and checked together.",
   steps:["brief","researcher","copywriter + SEO + social (parallel)","editor (facts missing? loop)","you approve"], hitl:{approve:"Approve content pack", change:"Request changes", ask:true}},
  {id:8, level:"Advanced", title:"Company Intelligence Brief", pattern:"Nested teams",
   concepts:["SocietyOfMindAgent","Nested teams","SelectorGroupChat","ListMemory","TokenUsageTermination"],
   problem:"Researching a company means market work and numbers work, plus someone to challenge weak claims.",
   steps:["company","market team + financials team (shared memory)","skeptic","brief writer","token budget guard"]},
  {id:9, level:"Expert", title:"Feature Factory", pattern:"GraphFlow loops",
   concepts:["GraphFlow with conditional edges","Loops in a graph","CodeExecutorAgent","save_state / load_state"],
   problem:"Shipping a feature safely needs tests first, a security check, a review and docs.",
   steps:["feature","planner","test writer","coder","tests run (fail? fix)","security","review","docs","you merge"], hitl:{approve:"Approve and merge", change:"Request changes", ask:true}},
  {id:10, level:"Expert", title:"Autonomous Research Lab", pattern:"Orchestrated teams",
   concepts:["SelectorGroupChat orchestrator","SocietyOfMind + GraphFlow + RoundRobin","CodeExecutorAgent","ListMemory","save_state / load_state","TokenUsage | Timeout | MaxMessage"],
   problem:"Research needs reading, real experiments, review and a human check before anything is written up.",
   steps:["goal","literature team","experiments team (runs code)","you: checkpoint","review team","research draft"], hitl:{approve:"Continue to the draft", change:"Add direction and continue", ask:true}}
];
for (var k = 0; k < PROJECTS.length; k++) PROJECTS[k].route = "/autogen/agent" + PROJECTS[k].id;

var state = {active:1, running:false, last:{}};
var $ = function(id){return document.getElementById(id);};
function esc(s){return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}
function proj(id){return PROJECTS.filter(function(x){return x.id===id;})[0];}

/* ---------- tiny, safe markdown renderer (escapes HTML first) ---------- */
function inline(s){
  s = esc(s);
  s = s.replace(/`([^`]+)`/g,"<code>$1</code>");
  s = s.replace(/\*\*([^*]+)\*\*/g,"<strong>$1</strong>");
  s = s.replace(/(^|[^*\w])_([^_]+)_(?=[^*\w]|$)/g,"$1<em>$2</em>");
  s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*/g,"$1<em>$2</em>");
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,'<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+)/g,'$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
  return s;
}
function mdToHtml(md){
  var lines = String(md).replace(/\r\n/g,"\n").split("\n"), out = [], i = 0;
  function isRow(l){return /^\s*\|.*\|\s*$/.test(l);}
  while(i < lines.length){
    var l = lines[i], m;
    if(/^\s*```/.test(l)){
      var buf = []; i++;
      while(i < lines.length && !/^\s*```/.test(lines[i])){buf.push(lines[i]); i++;}
      i++; out.push("<pre><code>" + esc(buf.join("\n")) + "</code></pre>"); continue;
    }
    if((m = l.match(/^(#{1,6})\s+(.*)$/))){out.push("<h"+m[1].length+">"+inline(m[2])+"</h"+m[1].length+">"); i++; continue;}
    if(/^\s*(---+|\*\*\*+)\s*$/.test(l)){out.push("<hr>"); i++; continue;}
    if(isRow(l) && i+1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i+1])){
      var cells = function(r){return r.trim().replace(/^\||\|$/g,"").split("|").map(function(c){return c.trim();});};
      var h = cells(l), t = "<table><thead><tr>" + h.map(function(c){return "<th>"+inline(c)+"</th>";}).join("") + "</tr></thead><tbody>";
      i += 2;
      while(i < lines.length && isRow(lines[i])){t += "<tr>" + cells(lines[i]).map(function(c){return "<td>"+inline(c)+"</td>";}).join("") + "</tr>"; i++;}
      out.push(t + "</tbody></table>"); continue;
    }
    if(/^\s*>\s?/.test(l)){
      var q = [];
      while(i < lines.length && /^\s*>\s?/.test(lines[i])){q.push(lines[i].replace(/^\s*>\s?/,"")); i++;}
      out.push("<blockquote>" + inline(q.join(" ")) + "</blockquote>"); continue;
    }
    if(/^\s*[-*\u2022]\s+/.test(l)){
      var u = [];
      while(i < lines.length && /^\s*[-*\u2022]\s+/.test(lines[i])){u.push("<li>"+inline(lines[i].replace(/^\s*[-*\u2022]\s+/,""))+"</li>"); i++;}
      out.push("<ul>"+u.join("")+"</ul>"); continue;
    }
    if(/^\s*\d+[.)]\s+/.test(l)){
      var o = [];
      while(i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])){o.push("<li>"+inline(lines[i].replace(/^\s*\d+[.)]\s+/,""))+"</li>"); i++;}
      out.push("<ol>"+o.join("")+"</ol>"); continue;
    }
    if(/^\s*$/.test(l)){i++; continue;}
    var p = [];
    while(i < lines.length && !/^\s*$/.test(lines[i]) && !/^(#{1,6}\s|\s*```|\s*[-*\u2022]\s+|\s*\d+[.)]\s+|\s*>|\s*---+\s*$)/.test(lines[i]) && !isRow(lines[i])){p.push(lines[i]); i++;}
    if(!p.length){p.push(lines[i]); i++;}
    out.push("<p>" + inline(p.join(" ")) + "</p>");
  }
  return out.join("\n");
}

/* ---------- navigation ---------- */
function renderNav(){
  $("nav").innerHTML = PROJECTS.map(function(p){
    return '<button data-id="'+p.id+'" class="'+(p.id===state.active?"active":"")+'"><span class="n">'+String(p.id).padStart(2,"0")+'</span><b>'+esc(p.title)+'</b><small>'+esc(p.level)+' &middot; '+esc(p.pattern)+'</small></button>';
  }).join("");
  Array.prototype.forEach.call($("nav").querySelectorAll("button"), function(b){
    b.onclick = function(){ if(state.running) return; state.active = +b.getAttribute("data-id"); renderNav(); renderPanel(); };
  });
}

/* ---------- forms ---------- */
function formHtml(p){
  if(p.id===1) return '<label for="f-q">Your question</label><textarea id="f-q" placeholder="e.g. What is the population of Japan, and how many times bigger is it than Germany?"></textarea>';
  if(p.id===2) return '<label for="f-t">What should be written? (topic and style)</label><input type="text" id="f-t" placeholder="e.g. Write a 100-word intro about remote work.">';
  if(p.id===3) return '<label for="f-r">Your trip request</label><textarea id="f-r" placeholder="e.g. 3 days in Lisbon in March, mid budget, loves food."></textarea>';
  if(p.id===4) return '<label for="f-q">Question about the data</label><input type="text" id="f-q" placeholder="e.g. Which region earned the most?">'+
    '<label for="f-csv">CSV data (paste it, or choose a file)</label><textarea id="f-csv" style="min-height:120px" placeholder="region,month,amount&#10;North,Jan,120&#10;..."></textarea>'+
    '<input type="file" id="f-file" accept=".csv,text/csv,text/plain"><div class="hint">Plain comma-separated text, up to 200 KB. The code runs on the server in a restricted, temporary folder.</div>';
  if(p.id===5) return '<label for="f-m">Customer message</label><textarea id="f-m" placeholder="e.g. Where is order A-1042?"></textarea>'+
    '<div class="row" style="margin-top:8px"><span class="hint">Try:</span><button class="btn ghost mini" data-ex="order">Order status</button><button class="btn ghost mini" data-ex="faq">Delivery question</button><button class="btn ghost mini" data-ex="refund">Refund request</button></div>';
  if(p.id===6) return '<label for="f-t">News topic</label><input type="text" id="f-t" placeholder="e.g. Latest changes to electric bike rules">';
  if(p.id===7) return '<label for="f-prod">Product</label><input type="text" id="f-prod" placeholder="e.g. A reusable water bottle that tracks hydration">'+
    '<label for="f-aud">Audience</label><input type="text" id="f-aud" placeholder="e.g. College students">'+
    '<label for="f-tone">Tone of voice</label><input type="text" id="f-tone" placeholder="e.g. Playful and short">';
  if(p.id===8) return '<label for="f-c">Company name</label><input type="text" id="f-c" placeholder="e.g. Infosys">';
  if(p.id===9) return '<label for="f-f">Feature request (plain English)</label><textarea id="f-f" placeholder="e.g. Add a function that validates email addresses."></textarea>';
  if(p.id===10) return '<label for="f-g">Research goal</label><textarea id="f-g" placeholder="e.g. Does caching reduce latency for repeated queries?"></textarea>';
  return "";
}
function fillExample(p, which){
  var set = function(id,v){var e=$(id); if(e) e.value=v;};
  if(p.id===1) set("f-q","What is the population of Japan, and how many times bigger is it than Germany?");
  if(p.id===2) set("f-t","Write a 100-word intro about remote work.");
  if(p.id===3) set("f-r","3 days in Lisbon in March, mid budget, loves food.");
  if(p.id===4){set("f-q","Which region earned the most?"); set("f-csv",SAMPLE_CSV);}
  if(p.id===5){
    var ex = {order:"Where is order A-1042?", faq:"How long does delivery take?", refund:"I want a refund for order A-1043, the lamp stopped working."};
    set("f-m", ex[which||"order"]);
  }
  if(p.id===6) set("f-t","Latest changes to electric bike rules");
  if(p.id===7){set("f-prod","A reusable water bottle that tracks hydration"); set("f-aud","College students"); set("f-tone","Playful and short");}
  if(p.id===8) set("f-c","Infosys");
  if(p.id===9) set("f-f","Add a function that validates email addresses.");
  if(p.id===10) set("f-g","Does caching reduce latency for repeated queries?");
}

function renderPanel(){
  var p = proj(state.active);
  $("panel").innerHTML =
    '<h2>'+esc(p.title)+'</h2><span class="tag lvl">'+esc(p.level)+' &middot; '+p.id+'/10</span><span class="tag">'+esc(p.pattern)+'</span><span class="route">POST '+p.route+'</span>'+
    '<p class="problem">'+esc(p.problem)+'</p>'+
    '<div class="concepts">'+p.concepts.map(function(c){return '<span class="tag lvl">'+esc(c)+'</span>';}).join("")+'</div>'+
    '<div class="steps">'+p.steps.map(function(s){return "<span>"+esc(s)+"</span>";}).join("<i>&rarr;</i>")+'</div>'+
    (p.note ? '<div class="note">'+esc(p.note)+'</div>' : '')+
    '<div id="form">'+formHtml(p)+'</div>'+
    '<div class="row"><button class="btn" id="run">Run '+esc(p.title)+'</button><button class="btn ghost" id="ex">Use example</button></div>'+
    '<div id="status" class="status"></div><div id="err"></div><div id="result"></div>';
  $("run").onclick = function(){ run(p); };
  $("ex").onclick = function(){ fillExample(p, "order"); };
  Array.prototype.forEach.call($("panel").querySelectorAll("[data-ex]"), function(b){ b.onclick = function(){ fillExample(p, b.getAttribute("data-ex")); }; });
  var f = $("f-file");
  if(f) f.onchange = function(){
    var file = f.files[0]; if(!file) return;
    if(file.size > 200*1024){ showError("That file is larger than 200 KB."); f.value = ""; return; }
    var r = new FileReader(); r.onload = function(){ $("f-csv").value = String(r.result); }; r.readAsText(file);
  };
  if(state.last[p.id]) showResult(p, state.last[p.id]);
}

/* ---------- calling the API ---------- */
var timer = null;
function setBusy(on, label){
  state.running = on;
  Array.prototype.forEach.call(document.querySelectorAll("button.btn, nav button"), function(b){ b.disabled = on; });
  var st = $("status");
  if(timer){ clearInterval(timer); timer = null; }
  if(!st) return;
  if(on){
    var t0 = Date.now();
    var tick = function(){ st.innerHTML = '<span class="spin"></span>'+esc(label)+" "+Math.round((Date.now()-t0)/1000)+"s"; };
    tick(); timer = setInterval(tick, 1000);
  } else st.innerHTML = "";
}
function callApi(route, inputText){
  var ctrl = new AbortController(), to = setTimeout(function(){ctrl.abort();}, 10*60*1000);
  return fetch(route, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({input:inputText}), signal:ctrl.signal})
    .then(function(r){ return r.text().then(function(t){
      clearTimeout(to);
      var j = null; try{ j = JSON.parse(t); }catch(e){}
      if(!r.ok){
        var d = j && j.detail;
        if(Array.isArray(d)) d = d.map(function(x){return x.msg;}).join("; ");
        throw new Error(d || ("Server returned "+r.status+". "+t.slice(0,200)));
      }
      if(!j || typeof j.output !== "string") throw new Error("Unexpected response from the server.");
      return {output:j.output, raw:t};
    }); })
    .catch(function(e){ clearTimeout(to); throw (e.name==="AbortError" ? new Error("The request took too long and was stopped.") : e); });
}
function showError(msg){ var e = $("err"); if(e) e.innerHTML = '<div class="error"><b>Could not finish:</b> '+esc(msg)+'</div>'; }

/* ---------- results ---------- */
var LOG_MARK = "\n---\n## How the agents worked";
var STATE_RE = /\n*\[\[STATE:([A-Za-z0-9_\-\.]+)\]\]\s*$/;

function handleOutput(p, output, req, raw){
  var tok = null, m = output.match(STATE_RE);
  var clean = output;
  if(m){ tok = m[1]; clean = output.replace(STATE_RE, ""); }
  state.last[p.id] = {output:clean, token:tok, req:req, raw:raw};
  showResult(p, state.last[p.id]);
}
function showResult(p, r){
  var main = r.output, log = "", i = main.indexOf(LOG_MARK);
  if(i >= 0){ log = main.slice(i + 5); main = main.slice(0, i); }
  var html = '<div class="out">'+mdToHtml(main)+'</div>';
  if(log) html += '<details><summary>Show how the agents worked</summary><div class="out">'+mdToHtml(log)+'</div></details>';
  if(r.token && p.hitl){
    html += '<div class="review"><b class="t">Your decision.</b> '+
      (p.hitl.ask ? '<label for="f-fb">What should change? (optional if you approve)</label><textarea id="f-fb" placeholder="e.g. Make day 2 cheaper"></textarea>' : '')+
      '<div class="row"><button class="btn" id="approve">'+esc(p.hitl.approve)+'</button><button class="btn '+(p.hitl.changeValue?"danger":"ghost")+'" id="change">'+esc(p.hitl.change)+'</button></div></div>';
  }
  html += '<div class="row"><button class="btn ghost mini" id="copy">Copy output</button><button class="btn ghost mini" id="dl">Download .md</button></div>'+
    '<details><summary>Show the API request and response</summary><p class="hint">Request: POST '+esc(p.route)+'</p><pre class="raw">'+esc(shorten(JSON.stringify({input:r.req},null,2)))+'</pre><p class="hint">Response:</p><pre class="raw">'+esc(shorten(r.raw))+'</pre></details>';
  $("result").innerHTML = html;
  $("copy").onclick = function(){ if(navigator.clipboard){ navigator.clipboard.writeText(r.output); $("copy").textContent="Copied"; } };
  $("dl").onclick = function(){
    var a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([r.output],{type:"text/markdown"}));
    a.download = "autogen-project-"+p.id+".md"; a.click(); setTimeout(function(){URL.revokeObjectURL(a.href);},1000);
  };
  if($("approve")){
    $("approve").onclick = function(){ sendReview(p, "APPROVE"); };
    $("change").onclick = function(){
      var fb = p.hitl.changeValue || ($("f-fb") ? $("f-fb").value.trim() : "");
      if(!fb){ return showError("Type what you want changed, or press the approve button."); }
      sendReview(p, fb);
    };
  }
}
function shorten(s){ return s.length > 5000 ? s.slice(0,5000) + "\n... (shortened)" : s; }

/* ---------- running a project ---------- */
function buildInput(p){
  var v = function(id){ var e=$(id); return e ? e.value.trim() : ""; };
  var need = function(x, msg){ if(!x) throw new Error(msg); return x; };
  if(p.id===1) return need(v("f-q"),"Please type a question.");
  if(p.id===2) return need(v("f-t"),"Please say what should be written.");
  if(p.id===3) return JSON.stringify({request:need(v("f-r"),"Please type your trip request.")});
  if(p.id===4) return JSON.stringify({question:need(v("f-q"),"Please type a question."), csv:need(v("f-csv"),"Please paste CSV data or choose a file.")});
  if(p.id===5) return JSON.stringify({message:need(v("f-m"),"Please type the customer's message.")});
  if(p.id===6) return need(v("f-t"),"Please type a news topic.");
  if(p.id===7) return JSON.stringify({product:need(v("f-prod"),"Please describe the product."), audience:v("f-aud")||"general audience", tone:v("f-tone")||"clear and friendly"});
  if(p.id===8) return need(v("f-c"),"Please type a company name.");
  if(p.id===9) return JSON.stringify({feature:need(v("f-f"),"Please describe the feature.")});
  if(p.id===10) return JSON.stringify({goal:need(v("f-g"),"Please type a research goal.")});
}
function runLabel(p){
  return ({4:"Writing and running code...",9:"The factory is building and testing...",10:"The lab is researching and experimenting...",8:"The teams are researching..."})[p.id] || "Agents are working...";
}
function run(p){
  $("err").innerHTML = ""; $("result").innerHTML = ""; delete state.last[p.id];
  var inputText;
  try{ inputText = buildInput(p); }catch(e){ return showError(e.message); }
  setBusy(true, runLabel(p));
  callApi(p.route, inputText).then(function(r){ setBusy(false); handleOutput(p, r.output, inputText, r.raw); })
    .catch(function(e){ setBusy(false); showError(e.message); });
}
function sendReview(p, feedback){
  var last = state.last[p.id]; if(!last || !last.token) return;
  $("err").innerHTML = "";
  var body = JSON.stringify({state:last.token, feedback:feedback});
  setBusy(true, feedback==="APPROVE" ? "Finishing..." : "The agents are applying your decision...");
  callApi(p.route, body).then(function(r){ setBusy(false); handleOutput(p, r.output, body, r.raw); })
    .catch(function(e){ setBusy(false); showError(e.message); });
}

/* ---------- startup ---------- */
fetch("/health").then(function(r){return r.json();}).then(function(h){
  var b = $("b-api"); b.textContent = h.gemini_key_configured ? "API ready" : "Gemini key missing on server";
  b.className = "badge " + (h.gemini_key_configured ? "ok" : "bad");
  $("b-model").textContent = "Model: " + h.model;
}).catch(function(){ var b=$("b-api"); b.textContent="API not reachable"; b.className="badge bad"; });
renderNav(); renderPanel();
</script>
</body>
</html>
"""
