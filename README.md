# AutoGen Multi-Agent Projects

Ten AutoGen projects in **one FastAPI backend**, with a demo dashboard.
Open the deployed link in a browser, pick a project, give it an input and watch the agents work.

**Live demo:** `https://YOUR-AUTOGEN-SERVICE.onrender.com` (replace after deploying)

| Route | Project | AutoGen concepts |
|---|---|---|
| `POST /autogen/agent1` | Research Assistant | `AssistantAgent`, tools, `reflect_on_tool_use` |
| `POST /autogen/agent2` | Writer and Critic Loop | `RoundRobinGroupChat`, `TextMentionTermination`, `MaxMessageTermination` |
| `POST /autogen/agent3` | Trip Planner with You in the Loop | `UserProxyAgent`, `ListMemory`, weather tool |
| `POST /autogen/agent4` | Data Analyst that Runs Its Own Code | `CodeExecutorAgent`, error-feedback loop |
| `POST /autogen/agent5` | Customer Support Desk | `Swarm`, handoffs, `HandoffTermination`, refund approval |
| `POST /autogen/agent6` | Newsroom Desk | `SelectorGroupChat`, `selector_prompt`, `candidate_func` |
| `POST /autogen/agent7` | Content Studio | `GraphFlow`, parallel fan-out/fan-in, conditional edge, `MessageFilterAgent` |
| `POST /autogen/agent8` | Company Intelligence Brief | `SocietyOfMindAgent`, nested teams, shared `ListMemory`, `TokenUsageTermination` |
| `POST /autogen/agent9` | Feature Factory | `GraphFlow` loops, `CodeExecutorAgent`, `save_state` / `load_state` |
| `POST /autogen/agent10` | Autonomous Research Lab | orchestrator over `SocietyOfMind` + `GraphFlow` + `RoundRobin` teams, budget guards, saved state |

Other URLs: `/` dashboard, `/docs` interactive API docs, `/health` status.
The models are called through Gemini's OpenAI-compatible endpoint with `OpenAIChatCompletionClient`.

## API format

Every route is a **POST** with a JSON body containing one text field, and returns one text field.

```json
{ "input": "What is the population of Japan?" }
```
```json
{ "output": "...the agents' result in Markdown..." }
```

Plain text works for simple inputs. For projects with several fields, put JSON text inside `input`:

| Route | `input` |
|---|---|
| `/autogen/agent1` | a question |
| `/autogen/agent2` | what to write, e.g. `Write a 100-word intro about remote work.` |
| `/autogen/agent3` | a trip request, or `{"request": "..."}` |
| `/autogen/agent4` | `{"question": "...", "csv": "region,amount\nNorth,120\n..."}` or plain `QUESTION: ... CSV: ...` |
| `/autogen/agent5` | a customer message, e.g. `Where is order A-1042?` (demo orders: A-1042 shipped, A-1043 delivered, A-1044 processing) |
| `/autogen/agent6` | a news topic |
| `/autogen/agent7` | a brief, or `{"product": "...", "audience": "...", "tone": "..."}` |
| `/autogen/agent8` | a company name |
| `/autogen/agent9` | a feature request in plain English |
| `/autogen/agent10` | a research goal |

If the input is missing or unclear, the route replies with a short usage message instead of failing.

### Projects that wait for you (3, 5, 7, 9, 10)

A web server cannot wait on a keyboard, so the pause is the gap between two requests.
The first response ends with a review link, a line like `[[STATE:...]]`. To continue, send the same route
a second request with that link and your decision:

```json
{ "input": "{\"state\": \"<the link from the first response>\", \"feedback\": \"APPROVE\"}" }
```

`feedback` is `APPROVE` (or `yes`, `ok`, `looks good`, ...) to accept, or your change request in plain words
(project 5: `APPROVE` or `DENY`). The `UserProxyAgent` then returns your feedback as its turn in the team.
Nothing is stored on the server: the link is a compressed bundle of where the run stopped, signed with an HMAC so it cannot be
edited (for example, nobody can change the amount of a refund). Projects 9 and 10 put AutoGen's own `save_state()` inside it and
restore it with `load_state()` when you answer.

## Safety on a public link

- **Gemini key:** read once from `GEMINI_API_KEY`, then removed from the process environment, and the process is marked not-dumpable,
  so the code the agents run cannot read it.
- **Code the agents write (projects 4, 9, 10)** runs with `LocalCommandLineCodeExecutor`, hardened: Python only, a static safety check
  before anything runs (no `os`, `subprocess`, sockets, `eval`, file paths outside the working folder, ...), a clean environment,
  20-second time limit, memory and file-size limits, and a temporary working folder. The notebook's interactive approval prompt is
  replaced by this automatic safety check. **It is not a full sandbox**: use a dedicated Gemini key for this demo and delete or
  rotate it when the demo period is over.
- Refunds (project 5) are enforced inside the tool: only delivered orders, never more than the order total, and only after the signed approval.
- The web tools only fetch public websites (local and private addresses are blocked).
- Runs are limited to 2 at a time and have a hard time limit; projects 8 and 10 also stop at a token budget.

## Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
set GEMINI_API_KEY=your-key    # Windows (macOS/Linux: export GEMINI_API_KEY=your-key)
uvicorn app:app --reload
```

Open http://127.0.0.1:8000. Get a free key at https://aistudio.google.com/apikey.

## Deploy on Render

1. Push this folder to its own GitHub repo (only `app.py`, `requirements.txt`, `README.md`).
2. Render dashboard: **New + > Web Service**, connect the repo.
3. Settings: Runtime **Python 3**, Build Command `pip install -r requirements.txt`,
   Start Command `uvicorn app:app --host 0.0.0.0 --port $PORT`.
4. Environment variables: `GEMINI_API_KEY` = your key, `PYTHON_VERSION` = `3.11.9`.
5. Deploy. The backend URL (for example `https://autogen-xxxx.onrender.com`) is what you submit.

Optional variables: `GEMINI_MODEL` (default `gemini-3.1-flash-lite`), `GEMINI_BACKUP_MODEL`
(default `gemini-3.5-flash-lite`, used automatically if the main model is not found or overloaded),
`MAX_CONCURRENT_RUNS` (default 2), `TOKEN_BUDGET` (default 90000), `RUN_TIMEOUT_SECONDS` (default 480).

## Test in Postman

Method **POST**, URL `https://YOUR-AUTOGEN-SERVICE.onrender.com/autogen/agent5`, Body > raw > JSON:

```json
{ "input": "Where is order A-1042?" }
```

## Notes

- Free Render services sleep when idle, so the first request can take about a minute. Runs take 20 seconds to a few minutes
  because several agents work one after another (projects 8, 9 and 10 make the most model calls).
- Gemini's free tier has per-minute limits. If you see a rate-limit message, wait a minute and try again.
- Files the agents create are written to a temporary folder on the server and are lost on restart. The dashboard has Copy and Download buttons.
- Gemini 3 models return an opaque "thought signature" with every tool call and refuse the next request if it is not sent back.
  AutoGen's OpenAI client drops it, so `app.py` has a small HTTP layer (`GeminiSignatureTransport`) that sends it back. Without it every
  project that uses tools fails with `HTTP 400 ... missing a thought_signature`.
- `reflect_on_tool_use` makes AutoGen send one extra model call, without tool declarations, to turn tool results into an answer.
  Gemini 3 sometimes answers that call with another tool call, which makes AutoGen stop with "Reflect on tool use produced no valid
  text response". `app.py` therefore uses a small `AssistantAgent` subclass: it declares the tools again with `tool_choice="none"`,
  then asks once more with an explicit "write your final answer" reminder, and as a last resort returns the raw tool results.
  Agents with tools also get up to 3 tool rounds, so the model normally answers by itself before that step.
- Web search tries several engines. If all of them are blocked, the tool tells the model to stop searching and answer from its own knowledge.
- Agents with memory (`ListMemory`) get their notes as a normal message instead of a second system message, because Gemini's
  OpenAI-compatible endpoint only honours one system message.
