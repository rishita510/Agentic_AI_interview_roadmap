# LangGraph

LangGraph is a **low-level orchestration framework for stateful, long-running agents and workflows**. You model the app as a **graph**: nodes do work, edges decide what runs next, and a shared **state** flows through.

**Why LangGraph (vs plain chains)?**
- **Cycles and loops** (agent loops, critique -> revise)
- **Explicit state** shared across steps
- **Persistence** (checkpoints): memory, resume after failure, time travel
- **Human-in-the-loop** (pause, approve, edit, resume)
- **Streaming** of tokens and intermediate steps
- **Controllability**: you define the flow instead of letting the LLM decide everything

```
        +---------+      tool calls?      +---------+
START ->|  agent  |---------yes---------->|  tools  |
        +----+----+<----------------------+---------+
             | no
             v
            END
```

**Mental model: a graph runs in "super-steps"** (Pregel-style, message passing). In each step, active nodes run (in parallel if several), their updates are applied to state via reducers, and the next nodes are scheduled. A checkpoint is saved after each super-step.

---

## 1. StateGraph

`StateGraph` is the main graph class. You give it a **state schema**, add nodes and edges, then **compile**.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    question: str
    answer: str

def answer_node(state: State) -> dict:
    return {"answer": f"You asked: {state['question']}"}

builder = StateGraph(State)
builder.add_node("answer", answer_node)
builder.add_edge(START, "answer")
builder.add_edge("answer", END)

graph = builder.compile()
graph.invoke({"question": "What is LangGraph?"})
# {'question': 'What is LangGraph?', 'answer': 'You asked: What is LangGraph?'}
```

- `compile()` validates the graph and returns a **Runnable** (`invoke`, `stream`, `ainvoke`, `astream`, `batch`).
- `compile(checkpointer=..., interrupt_before=[...], store=...)` adds persistence and more.
- Visualize: `graph.get_graph().draw_mermaid_png()` or `.draw_mermaid()`.
- Config: `graph.invoke(inp, config={"configurable": {"thread_id": "1"}, "recursion_limit": 25})`.
- Runtime context (e.g., user_id, db connection) via `StateGraph(State, context_schema=Context)`, then `graph.invoke(inp, context=...)`.

---

## 2. State and TypedDict

State is the **shared data structure** every node reads and writes.

**Schema options:** `TypedDict` (most common), `dataclass`, or **Pydantic `BaseModel`** (runtime validation, slightly slower).

```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import MessagesState

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # reducer attached via Annotated
    user_id: str
    iterations: int

# Shortcut: MessagesState already has a `messages` key with add_messages
class MyState(MessagesState):
    summary: str
```

**Key rules**
- A node receives the **full state** and returns a **partial update (dict)**, and only returned keys are updated.
- **Input/output schemas**: `StateGraph(State, input_schema=In, output_schema=Out)` limits what callers pass and receive.
- **Private/internal state**: a node can declare its own input schema to read keys not part of the public state.
- Keep state **small and serializable** (it gets checkpointed). Store large blobs elsewhere and keep references.

---

## 3. Nodes and Edges

**Nodes** = functions (sync or async) of `(state, config?, runtime?) -> update`. They can also be Runnables.

```python
def my_node(state: State, config: RunnableConfig) -> dict:
    thread_id = config["configurable"]["thread_id"]
    return {"answer": "..."}
```

**Edges** define flow:

| Edge | Code | Meaning |
|---|---|---|
| Normal | `add_edge("a", "b")` | Always go a -> b |
| Entry | `add_edge(START, "a")` | First node |
| Finish | `add_edge("b", END)` | Terminate |
| Conditional | `add_conditional_edges(...)` | Route dynamically |
| Fan-out / join | `add_edge("a", "b")` and `add_edge("a", "c")`, then `add_edge(["b","c"], "d")` | Parallel branches, then wait for both |

- Several outgoing edges from one node run those targets **in parallel** in the same super-step.
- `builder.add_sequence([n1, n2, n3])` is a shortcut for a linear chain.
- Nodes without outgoing edges and without `END` are a common bug, so check the graph.

---

## 4. Conditional Edges

A **routing function** inspects state and returns the **name of the next node** (or several, or `END`).

```python
from typing import Literal

def route(state: AgentState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END

builder.add_conditional_edges("agent", route)                       # return value = node name
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})  # explicit path map
```

- **Type-hinting `Literal[...]`** on the router lets LangGraph infer possible destinations (for graph drawing).
- A router may return a **list** to fan out to several nodes.
- It may return `Send` objects (section 6).
- Prebuilt: `from langgraph.prebuilt import tools_condition, ToolNode`.

---

## 5. Reducers

A **reducer** defines **how a node's update is merged into existing state** for a key.

- **Default (no reducer): overwrite.**
- With a reducer: `new_value = reducer(old_value, update)`.

```python
import operator
from typing import Annotated, TypedDict

class State(TypedDict):
    count: int                                   # overwrite
    logs: Annotated[list[str], operator.add]     # append lists
    messages: Annotated[list, add_messages]      # smart message merge

def custom_max(old: int, new: int) -> int:
    return max(old, new)

class S2(TypedDict):
    best: Annotated[int, custom_max]
```

**`add_messages`**
- Appends new messages to the list
- **Updates a message in place if the `id` matches** (this is how edits and replacements work)
- Accepts dicts or tuples like `("user", "hi")` and coerces them to message objects
- Delete a message with `RemoveMessage(id=...)`

**Why reducers matter: parallel writes.** If two parallel nodes write the same key *without* a reducer, you get an `INVALID_CONCURRENT_GRAPH_UPDATE` error. A reducer resolves it by combining results deterministically.

---

## 6. Send API (dynamic fan-out / map-reduce)

When the **number of parallel tasks is unknown at build time**, return `Send(node_name, custom_state)` objects from a conditional edge. Each `Send` launches one instance of the node with its **own input state**.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.types import Send

class OverallState(TypedDict):
    topics: list[str]
    summaries: Annotated[list[str], operator.add]   # reducer collects worker outputs

class WorkerState(TypedDict):
    topic: str

def fan_out(state: OverallState):
    return [Send("summarize", {"topic": t}) for t in state["topics"]]

def summarize(state: WorkerState) -> dict:
    return {"summaries": [f"summary of {state['topic']}"]}

def combine(state: OverallState) -> dict:
    return {"final": "\n".join(state["summaries"])}

builder = StateGraph(OverallState)
builder.add_node("summarize", summarize)
builder.add_node("combine", combine)
builder.add_conditional_edges(START, fan_out, ["summarize"])
builder.add_edge("summarize", "combine")
builder.add_edge("combine", END)
```

**Use cases:** map-reduce over documents, parallel sub-agents (orchestrator-worker), parallel web searches, per-item processing.
**Remember:** workers write to a key that has a **reducer**, and `combine` runs after *all* workers finish.

---

## 7. Command API

`Command` lets a node **update state AND control the next step in one return value**. It also handles **resuming from interrupts**.

```python
from langgraph.types import Command
from typing import Literal

def decide(state: State) -> Command[Literal["approve", "reject"]]:
    ok = state["score"] > 0.8
    return Command(
        update={"decision": "ok" if ok else "bad"},   # state update
        goto="approve" if ok else "reject",           # routing
    )
```

| Use of `Command` | Purpose |
|---|---|
| `Command(update=..., goto=...)` | Update state and route (replaces a separate conditional edge) |
| `Command(resume=value)` | Resume a graph paused by `interrupt()` |
| `Command(goto=[Send(...), ...])` | Dynamic fan-out from inside a node |
| `Command(graph=Command.PARENT, goto=..., update=...)` | From a **subgraph** node, route in the **parent** graph (multi-agent handoffs) |

**Conditional edges vs Command**
- Conditional edges: routing logic is **separate** from the node (clean when many nodes share a router).
- `Command`: routing and update are **together** (good when the decision is made inside the node, and for agent handoffs). With `Command` you do not need `add_edge` for the dynamic destinations, but you must annotate the return type with `Literal[...]` for graph drawing.

---

## 8. Checkpointing

A **checkpointer** saves a **snapshot of graph state after every super-step**, organized by **thread**.

```python
from langgraph.checkpoint.memory import InMemorySaver   # (formerly MemorySaver)

graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "user-42"}}

graph.invoke({"messages": [("user", "Hi, I'm Asha")]}, config)
graph.invoke({"messages": [("user", "What's my name?")]}, config)   # remembers: same thread
```

| Concept | Meaning |
|---|---|
| **Thread** (`thread_id`) | A conversation or run. Each thread has its own sequence of checkpoints. |
| **Checkpoint** | Snapshot of state at a super-step (values, next nodes, metadata, id) |
| **StateSnapshot** | Object returned by `graph.get_state(config)` |

**Checkpointer backends:** `InMemorySaver` (dev/tests), `SqliteSaver` (local), `PostgresSaver` (production), plus async variants (`AsyncPostgresSaver`, ...). Postgres/SQLite savers need `.setup()` once to create tables.

**What checkpointing enables**
- **Short-term memory** across turns in a thread
- **Human-in-the-loop** (pause and resume)
- **Fault tolerance / durable execution**: resume from the last good step after a crash
- **Time travel**: inspect or replay past states, or **fork** from them
- **Debugging**: view state at every step

```python
snap = graph.get_state(config)              # current state, snap.next = next nodes
history = list(graph.get_state_history(config))   # all checkpoints (latest first)
graph.update_state(config, {"messages": [...]}, as_node="agent")   # edit state (goes through reducers)
graph.invoke(None, history[2].config)        # time travel: replay/fork from an earlier checkpoint
```

---

## 9. Persistence

Two kinds of memory in LangGraph:

| | Short-term | Long-term |
|---|---|---|
| Mechanism | **Checkpointer** | **Store** (`BaseStore`) |
| Scope | One **thread** | **Across threads** and sessions, per user or namespace |
| Holds | The conversation and graph state | User preferences, facts, learned knowledge |
| Access | Automatic via state | Explicit `store.put/get/search` in nodes |

```python
from langgraph.store.memory import InMemoryStore
store = InMemoryStore()                       # prod: PostgresStore, etc.
graph = builder.compile(checkpointer=checkpointer, store=store)

def remember(state, config, *, store):        # store is injected into nodes
    user_id = config["configurable"]["user_id"]
    ns = ("memories", user_id)
    store.put(ns, "pref-1", {"likes": "short answers"})
    items = store.search(ns, query="answer style")   # semantic search if an index is configured
    return {}
```

**Durable execution tips:** keep nodes **idempotent** where possible, wrap side effects (API calls, writes) in separate nodes or tasks so they are not repeated on resume, and use **pending writes** (checkpointer saves successful parallel branches so only the failed one reruns).

**Managing long histories:** trim (`trim_messages`), summarize old messages, or delete with `RemoveMessage`.

---

## 10. Interrupts

`interrupt(value)` **pauses the graph mid-node**, saves state, and surfaces `value` to the caller. Execution resumes when the caller passes `Command(resume=...)`. **A checkpointer is required.**

```python
from langgraph.types import interrupt, Command

def approval_node(state: State):
    decision = interrupt({                      # payload shown to the human
        "question": "Send this email?",
        "draft": state["draft"],
    })
    return {"approved": decision == "yes"}      # `decision` = value given on resume

graph = builder.compile(checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "t1"}}

result = graph.invoke({"draft": "Hello..."}, config)
print(result["__interrupt__"])                  # [Interrupt(value={...})]

graph.invoke(Command(resume="yes"), config)     # continue; same thread_id
```

**Important behavior**
- On resume, the **interrupted node restarts from the beginning**, and `interrupt()` now returns the resume value. So **code before `interrupt()` runs again**. Keep side effects (emails, DB writes) **after** the interrupt or make them idempotent.
- Multiple interrupts in one node are matched **by order**. Keep the order stable.
- Don't wrap `interrupt()` in a bare `try/except` (it works via an exception internally).
- Resume value can be any JSON-serializable data (approval, edited text, a dict).
- **Static interrupts** (`compile(interrupt_before=["node"], interrupt_after=[...])`, or at invoke time) are mainly for **debugging**. Use `interrupt()` for HITL logic.
- Parallel interrupts: you can resume several by id (`Command(resume={interrupt_id: value})`).

---

## 11. Human-in-the-Loop (HITL)

HITL = a human reviews, approves, edits, or supplies input during execution. It is built on **interrupt + checkpointer + Command(resume)**.

**Common patterns**

| Pattern | How |
|---|---|
| **Approve / reject** | `interrupt` before a risky action, then route with `Command(goto=...)` based on the answer |
| **Edit state** | Human returns edited content, and the node writes it to state (or `update_state`) |
| **Review tool calls** | `interrupt` before executing tools, and allow approve, edit args, or reject |
| **Ask for missing info** | `interrupt` with a question and use the answer as input |
| **Validate input loop** | Loop back to the interrupt node until the input is valid |

```python
def human_review(state) -> Command[Literal["send", "revise", "__end__"]]:
    answer = interrupt({"draft": state["draft"], "options": ["approve", "revise", "cancel"]})
    if answer["action"] == "approve":
        return Command(goto="send")
    if answer["action"] == "revise":
        return Command(goto="revise", update={"feedback": answer["feedback"]})
    return Command(goto=END)
```

**In production:** persist with Postgres, associate `thread_id` with the user or session, surface `__interrupt__` payloads to your UI or API, and resume with `Command(resume=...)` when the human responds (this can be hours or days later, since state is saved). The LangChain v1 `create_agent` also supports HITL middleware for tool approval.

---

## 12. Streaming

Stream **progress and tokens** instead of waiting for the final result.

```python
for chunk in graph.stream(inputs, config, stream_mode="updates"):
    print(chunk)    # {'node_name': {updated keys}}
```

| `stream_mode` | Emits |
|---|---|
| `"values"` | Full state after each step |
| `"updates"` | Only the **delta** each node returned (`{node: update}`) |
| `"messages"` | **LLM tokens** as `(message_chunk, metadata)` tuples, with the node and tags in metadata |
| `"custom"` | Arbitrary data you emit from inside nodes/tools |
| `"debug"` | Detailed trace of task start/finish and checkpoints |

Combine modes: `stream_mode=["updates", "messages"]` yields `(mode, chunk)` tuples.

**Token streaming**
```python
for token, meta in graph.stream(inputs, config, stream_mode="messages"):
    if token.content:
        print(token.content, end="", flush=True)    # meta["langgraph_node"] tells you which node
```

**Custom events (progress bars, status)**
```python
from langgraph.config import get_stream_writer

def long_node(state):
    writer = get_stream_writer()
    writer({"status": "fetching 1/3"})
    return {}

for chunk in graph.stream(inputs, stream_mode="custom"):
    print(chunk)
```

- Async: `async for chunk in graph.astream(...)`.
- Include subgraph output with `subgraphs=True` (chunks come as `(namespace, chunk)`).
- Also available: `astream_events` for LangChain-style event streams.
- Streaming tokens needs the LLM invoked inside nodes with streaming support (chat models stream automatically in `"messages"` mode).

---

## 13. Subgraphs

A **subgraph** is a compiled graph used **as a node** in another graph. It gives modularity, reuse, and independent state for **multi-agent systems and team-owned components**.

**Two ways to connect**

**A) Shared state keys: add the compiled subgraph directly as a node**
```python
sub_builder = StateGraph(State)            # shares keys with the parent
sub_builder.add_node("step1", step1)
sub_builder.add_edge(START, "step1")
subgraph = sub_builder.compile()

parent = StateGraph(State)
parent.add_node("sub", subgraph)           # parent and sub share keys (e.g., "messages")
parent.add_edge(START, "sub")
```

**B) Different schemas: call the subgraph inside a wrapper node and transform state**
```python
def call_sub(state: ParentState) -> dict:
    out = subgraph.invoke({"query": state["question"]})      # map parent -> sub input
    return {"answer": out["result"]}                         # map sub output -> parent update

parent.add_node("sub", call_sub)
```

**Details**
- **Checkpointer**: pass it only to the **parent** `compile()`, and it propagates to subgraphs automatically.
- Interrupts inside subgraphs work, and resuming restarts the **parent node that invoked the subgraph** and the subgraph node as well.
- Stream with `subgraphs=True` to see inner steps. Inspect with `get_state(config, subgraphs=True)`.
- Route out of a subgraph with `Command(graph=Command.PARENT, ...)`.
- Compile a subgraph with `checkpointer=True` to persist its own memory across calls (for per-agent memory in multi-agent setups).

**Multi-agent patterns built on subgraphs:** **supervisor** (a router agent delegates to worker agents), **hierarchical teams** (supervisors of supervisors), **handoffs** (`Command(goto=other_agent, graph=Command.PARENT)`), and **swarm**.

---

## Putting it together: ReAct agent from scratch

```python
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver

@tool
def search(query: str) -> str:
    """Search the web."""
    return f"results for {query}"

tools = [search]
llm = init_chat_model("gpt-4o-mini", model_provider="openai").bind_tools(tools)

def agent(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))        # executes tool_calls, returns ToolMessages
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)   # -> "tools" or END
builder.add_edge("tools", "agent")                # loop back

graph = builder.compile(checkpointer=InMemorySaver())
cfg = {"configurable": {"thread_id": "1"}}
graph.invoke({"messages": [("user", "Search for LangGraph docs")]}, cfg)
```

Prebuilt shortcut: `langchain.agents.create_agent(...)` (v1; older: `langgraph.prebuilt.create_react_agent`).

---

## Common workflow patterns

| Pattern | Structure |
|---|---|
| Prompt chaining | A -> B -> C |
| Routing | Classifier node, then conditional edges to specialists |
| Parallelization | Fan-out edges or `Send`, then a reducer-based join |
| Orchestrator-worker | Orchestrator plans, `Send` to workers, synthesizer |
| Evaluator-optimizer | Generate -> critique -> loop back until good (cap iterations!) |
| Agent | LLM + tools in a loop |
| Multi-agent | Supervisor/handoffs via subgraphs and `Command` |

## Common pitfalls

| Problem | Cause / fix |
|---|---|
| `GraphRecursionError` | Loop never ends. Add exit conditions, raise `recursion_limit` only if justified. |
| `INVALID_CONCURRENT_GRAPH_UPDATE` | Parallel nodes write the same key without a reducer. Add one. |
| State not persisting across calls | Missing checkpointer or different/missing `thread_id` |
| Interrupt does nothing / errors | No checkpointer, or no `thread_id` in config |
| Side effect runs twice after resume | Code before `interrupt()` re-executes. Move it after or make it idempotent. |
| Node returns the whole state or nothing | Return a **dict of updates** (or `Command`) |
| Messages duplicated | Returning the full list with `add_messages` re-appends. Return only new messages. |
| Non-serializable state | Checkpointers need serializable values. Don't store clients or file handles in state. |

---

## Interview Q&A

**Q: What is LangGraph and how is it different from LangChain?**
LangChain provides components and simple composition (LCEL chains). LangGraph is the orchestration layer for **stateful, cyclic, long-running** workflows with persistence, human-in-the-loop, streaming, and multi-agent control. You use LangChain components inside LangGraph nodes.

**Q: Explain StateGraph, nodes, and edges.**
A `StateGraph` is parameterized by a state schema. Nodes are functions that take the state and return partial updates. Edges define execution order (normal, conditional, START/END). `compile()` produces a runnable graph.

**Q: What is a reducer and why is it needed?**
It defines how updates merge into a state key. The default is overwrite. Reducers (`operator.add`, `add_messages`, custom) allow appending and combining, and they are required when parallel nodes write the same key.

**Q: What does `add_messages` do beyond appending?**
It merges by message `id` (an update replaces the existing message), coerces tuples/dicts to message objects, and supports `RemoveMessage` for deletion.

**Q: Conditional edges vs `Command`?**
Conditional edges put routing in a separate function. `Command` returns `update` and `goto` from the node itself, so the decision and state change are atomic. `Command` is also used for resume, parent-graph routing, and handoffs.

**Q: What is the Send API for?**
Dynamic fan-out when the number of parallel branches is only known at runtime (map-reduce). Each `Send(node, payload)` spawns a node run with its own state, and results are merged via a reducer.

**Q: How does checkpointing work? What is a thread?**
After each super-step, the graph state is saved as a checkpoint under a `thread_id`. Re-invoking with the same `thread_id` continues from the latest checkpoint. It enables memory, resume, time travel, and HITL.

**Q: Checkpointer vs Store?**
The checkpointer gives **short-term, per-thread** memory (graph state). The Store gives **long-term, cross-thread** memory (user facts and preferences) in namespaces, with optional semantic search.

**Q: How does `interrupt` work internally?**
It raises a special exception that stops execution and saves the checkpoint with the interrupt payload. On `Command(resume=value)`, the graph reruns the interrupted node from the start, and the `interrupt()` call returns `value`. That is why pre-interrupt side effects must be idempotent.

**Q: How would you implement human approval before a tool runs?**
Put an approval node before the tool node that calls `interrupt` with the pending tool call, then route with `Command(goto="tools")` on approve, or back to the agent with feedback on reject. Compile with a persistent checkpointer, and resume via `Command(resume=...)` using the same `thread_id`.

**Q: Explain the stream modes.**
`values` is full state per step, `updates` is per-node deltas, `messages` is LLM token streaming, `custom` is user-emitted events via `get_stream_writer`, and `debug` is detailed traces. They can be combined, and `subgraphs=True` includes inner graph events.

**Q: How do subgraphs share state with the parent?**
If the schemas share keys, add the compiled subgraph directly as a node. Otherwise wrap it in a function that maps parent state to subgraph input and back. The parent's checkpointer propagates to children.

**Q: How do you prevent infinite loops?**
Define clear exit conditions in routers, count iterations in state, and rely on `recursion_limit` (default 25) as a safety net. Handle `GraphRecursionError`.

**Q: What is time travel?**
Using `get_state_history` to list checkpoints, then invoking from an earlier checkpoint's config to replay, or with `update_state` to **fork** a new branch with modified state. It is useful for debugging and "what if" analysis.

**Q: How do you make a LangGraph app production-ready?**
Postgres checkpointer and store, idempotent nodes, retries (`RetryPolicy` on `add_node`), timeouts, recursion limits, LangSmith tracing, streaming to the UI, input/output schemas for clean APIs, evaluation, and deployment via LangGraph Platform or your own FastAPI service.

**Q: How would you design a multi-agent system?**
A supervisor graph routes to specialist agents (each a subgraph or `create_agent`). Use `Command(goto=..., graph=Command.PARENT)` for handoffs, shared `messages` state, a checkpointer for memory, and HITL on risky actions. Keep each agent's tool set small and use clear role prompts.

**Q: Explain a RAG agent in LangGraph (agentic / corrective RAG).**
Nodes: `rewrite_query`, `retrieve`, `grade_documents`, `generate`, `web_search`. A conditional edge after grading routes to `generate` if the documents are relevant, or to `rewrite_query`/`web_search` otherwise. A hallucination-check node can loop back to `generate`. Cap retries.

## Related topics

[LangChain](../langchain) | RAG: Basic, Advanced, Evaluation
