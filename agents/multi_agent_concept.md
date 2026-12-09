# Multi-Agent Concepts: The Mechanics

The architectures README covers *shapes* (supervisor, hierarchical, collaborative). This one covers the **mechanics** underneath: how control moves, how information is shared, how work is split, and how you know it works.

```
Supervisor vs Swarm -> who controls flow
Handoffs            -> how control moves
Shared state        -> what agents see
Comm. protocols     -> how agents talk
Task delegation     -> how work is split
Parallel execution  -> how work runs concurrently
Conflict resolution -> what happens when agents disagree
Evaluation          -> how you know it works
```

---

## 1. Supervisor vs Swarm

| | Supervisor | Swarm |
|---|---|---|
| **Control** | Central agent decides every next step | The *currently active* agent decides who is next |
| **Control flow** | Hub-and-spoke, always returns to hub | Peer-to-peer handoffs, no hub |
| **Who talks to the user** | Supervisor (workers are hidden) | Whichever agent is active |
| **LLM calls per hop** | +1 (the supervisor routing call) | No extra routing call |
| **State needed** | Messages + routing decision | Messages + `active_agent` (so the next turn resumes with the right agent) |
| **Predictability** | High, with one audit point | Lower, path emerges at runtime |
| **Failure mode** | Bad routing, bottleneck | Ping-pong loops, context drift |
| **Best for** | Multi-step tasks with a clear plan, compliance, auditability | Conversational flows where the user moves between specialists |

**Key insight:** the difference is **where the routing decision lives**. In a supervisor it lives in *one* agent. In a swarm it is *distributed* across all agents (each one only knows its own handoff options).

```python
# SUPERVISOR: routing lives in the hub
def supervisor(state) -> Command[Literal["billing", "support", "__end__"]]:
    decision = llm.with_structured_output(Route).invoke(state["messages"])
    return Command(goto=decision.next)

# SWARM: routing lives in each agent, as a handoff tool it can choose to call
billing = create_react_agent(llm, [refund_tool, handoff_to_support], name="billing")
support = create_react_agent(llm, [diagnose_tool, handoff_to_billing], name="support")
```

**Hybrid:** a swarm at the front desk handing off to a supervised team is very common.

---

## 2. Agent Handoffs

A **handoff** transfers control (and context) from one agent to another. In LangGraph it is a `Command` with `goto` and `update`.

```python
from typing import Annotated
from langchain_core.tools import tool, InjectedToolCallId
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

def make_handoff_tool(agent_name: str, description: str):
    @tool(f"transfer_to_{agent_name}", description=description)
    def handoff(
        task_description: Annotated[str, "What the next agent should do, with all needed context"],
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        tool_msg = ToolMessage(
            content=f"Transferred to {agent_name}",
            tool_call_id=tool_call_id,            # REQUIRED: closes the pending tool call
        )
        return Command(
            goto=agent_name,                      # which node next
            graph=Command.PARENT,                 # route in the PARENT graph (agent is a subgraph)
            update={"messages": state["messages"] + [tool_msg]},
        )
    return handoff
```

**Design decisions that matter**

| Decision | Options | Trade-off |
|---|---|---|
| **What context to pass** | Full message history / only a task description / a summary | Full = no info loss but token bloat. Task-only = cheap but the receiver may lack context. |
| **Who holds control after** | Receiver keeps it (swarm) / returns to caller (supervisor, agent-as-tool) | Return-to-caller is easier to reason about |
| **Return value** | Free text / structured object | Structured reduces misinterpretation |
| **Pairing rule** | Every tool call needs a matching `ToolMessage` | Skipping it causes provider API errors (a dangling tool call) |

**Pitfalls**
- **Ping-pong** (A to B to A forever): add a handoff counter and `recursion_limit`.
- **Context loss**: the receiving agent doesn't know what was already tried, so pass a clear `task_description`.
- **Handoff to the wrong agent**: vague agent descriptions, so write non-overlapping ones.
- **Dangling tool calls**: forgetting the `ToolMessage`.

---

## 3. Shared State

**State** is the memory all agents read and write during a run. In LangGraph it is the graph's state schema.

```python
import operator
from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class TeamState(TypedDict):
    messages: Annotated[list, add_messages]       # shared conversation
    facts: Annotated[list[str], operator.add]     # parallel agents append safely
    draft: str                                    # last-write-wins (single writer!)
    active_agent: str                             # for swarm routing
    iterations: int                               # loop guard
```

**What to share vs keep private**

| Share | Keep private |
|---|---|
| Task goal, final results, key facts | Agent's internal tool-call chains |
| Plan and status | Scratch work, intermediate reasoning |
| Constraints and decisions | Large raw tool outputs (store a reference or summary instead) |

**Patterns**
- **Blackboard**: agents read and write a common workspace and react to changes.
- **Private state per agent + shared summary**: avoids token bloat. Subgraphs can have their own schema, and wrapper nodes map between parent and child.
- **Input/output schemas** limit what each node can see and return.
- **Long-term shared memory**: LangGraph `Store` (cross-thread), using namespaces such as `("team", project_id)`.

**Rules**
- Every key written by multiple parallel nodes **needs a reducer**, or you get `INVALID_CONCURRENT_GRAPH_UPDATE`.
- Prefer the **single-writer principle**: one agent owns each key.
- Keep state small and serializable (it is checkpointed).

---

## 4. Communication Protocols

How do agents exchange information? Five mechanisms:

| Mechanism | How | Coupling | Use |
|---|---|---|---|
| **Shared state** | Read/write common keys | Indirect, loose | Single process, blackboard |
| **Message passing** | Append to a message list | Medium | Conversational collaboration |
| **Handoff** | `Command(goto, update)` | Control transfer | Swarm, escalation |
| **Agent-as-tool** | Call another agent like a function, get the result back | Request/response | Supervisor, keep context clean |
| **Network protocol (A2A / MCP)** | JSON-RPC over HTTP between separate services | Cross-process, cross-vendor | Agents owned by different teams or companies |

**Message content: free text vs structured**
```python
class TaskResult(BaseModel):
    status: Literal["done", "blocked", "needs_info"]
    summary: str
    artifacts: list[str]
    confidence: float
```
Structured messages are **validatable, loggable, and routable**, while free text silently drifts. Prefer structured for agent-to-agent traffic and free text for human-facing output.

**Synchronous vs asynchronous:** in-process graphs are synchronous (a super-step). Across services (A2A), long tasks use a **task ID + polling, streaming (SSE), or webhooks** (see the Advanced Agentic AI README).

---

## 5. Task Delegation

**Delegation = deciding who does what, and telling them clearly enough to succeed.**

**Patterns**

| Pattern | How |
|---|---|
| **Static routing** | Fixed mapping (classifier, then specialist) |
| **Supervisor delegation** | LLM picks the worker per step |
| **Planner, then executors** (plan-and-execute) | Planner writes a step list once, executors run steps, with a re-plan on failure |
| **Orchestrator-worker** | Orchestrator decomposes dynamically at runtime, `Send` spawns N workers, a synthesizer merges |
| **Capability-based** | Agents advertise skills (A2A Agent Cards) and the router matches the task to a skill |

**A good delegation message contains:**
1. **Objective** (the specific question or goal)
2. **Output format** (schema, length)
3. **Tools and sources to use**
4. **Boundaries** (what NOT to do, scope limits)
5. **Context** it cannot infer

> Vague delegation ("research X") leads to duplicated work, gaps, and mismatched outputs. This is the most common cause of multi-agent failure.

```python
class Plan(BaseModel):
    steps: list[Step]            # Step(id, agent, objective, depends_on, expected_output)

def planner(state): ...                          # LLM -> Plan (structured output)
def executor(state): ...                         # runs next step whose deps are satisfied
def replan_or_finish(state): ...                 # conditional edge
```

**Tips:** give workers a **budget** (max steps or tokens), define a "**done**" criterion, scale effort to task complexity (don't spawn 10 agents for a simple lookup), and **verify before trusting** a worker's output.

---

## 6. Parallel Execution

Run independent work concurrently for speed.

**LangGraph ways to parallelize**
```python
# 1. Static fan-out/fan-in: multiple edges from one node, join with a list
builder.add_edge("plan", "web_search")
builder.add_edge("plan", "db_search")
builder.add_edge(["web_search", "db_search"], "synthesize")   # waits for both

# 2. Dynamic fan-out with Send (number of tasks unknown at build time)
def fan_out(state):
    return [Send("worker", {"subtask": s}) for s in state["subtasks"]]
builder.add_conditional_edges("planner", fan_out, ["worker"])
# workers write to a key with a REDUCER; a downstream node runs after all finish

# 3. Parallel tool calls: the model returns several tool_calls and ToolNode runs them concurrently
```

**What to manage**

| Concern | Handling |
|---|---|
| **Write conflicts** | Reducers (`operator.add`, custom) on shared keys |
| **Rate limits** | `max_concurrency` in config, a semaphore, retries with backoff |
| **Partial failure** | `RetryPolicy` per node. Checkpointer keeps successful branches (pending writes) so only the failed one reruns |
| **Ordering** | Parallel results arrive in nondeterministic order, so don't rely on list order (sort or key by id) |
| **Cost** | Parallel is faster, not cheaper (same tokens, shorter wall-clock) |
| **Async** | Use `ainvoke`/`astream` with async nodes for real I/O concurrency |

**When NOT to parallelize:** dependent steps, tightly coupled edits to the same artifact (code, a single document), or when results would conflict without shared context.

---

## 7. Conflict Resolution

Conflicts show up in four forms:

| Type | Example | Resolution |
|---|---|---|
| **State write conflict** | Two parallel agents write the same key | Reducer, or single-writer ownership |
| **Output conflict** | Researcher A says "X", researcher B says "not X" | Vote, judge, evidence check |
| **Goal conflict** | Cost-optimizer vs quality-maximizer agents | Priority ordering, a mediator, human decision |
| **Resource conflict** | Two agents modify the same file or call the same limited API | Locks, queues, optimistic versioning |

**Strategies**

1. **Reducers (state-level):** deterministic merge rules.
```python
def keep_highest_confidence(old, new):
    if old is None: return new
    return new if new["confidence"] > old["confidence"] else old

class S(TypedDict):
    best_answer: Annotated[dict, keep_highest_confidence]
```
2. **Single-writer principle:** assign each state key one owner. The conflict disappears by design.
3. **Voting / majority (self-consistency):** N agents answer, take the majority. Works for discrete answers.
4. **Judge / arbiter agent:** a separate agent evaluates the competing outputs against criteria and evidence. Use a different (or stronger) model to avoid self-preference bias.
5. **Evidence-based resolution:** require citations or tool-verified facts, and prefer claims backed by sources.
6. **Authority / priority:** a fixed hierarchy (safety agent overrides others, domain expert beats generalist).
7. **Debate with a round cap:** agents critique each other for 2-3 rounds, then a judge decides.
8. **Human escalation:** `interrupt()` when confidence is low or stakes are high.
9. **Optimistic concurrency:** version each shared artifact, and reject or merge writes made against a stale version.

**Choosing:** deterministic rule if possible (reducer or priority), then evidence or vote, then LLM judge, then human for high stakes. Always log the conflict and the resolution for auditing.

---

## 8. Agent Evaluation

Agents are non-deterministic, multi-step, and tool-using, so **you evaluate the path as well as the answer**.

**Three levels**

| Level | Question | Examples |
|---|---|---|
| **Final response** | Is the end result correct and useful? | LLM-as-judge vs reference, exact match, rubric score |
| **Trajectory** | Did it take a sensible path? | Right tools, right order, no redundant steps, correct handoffs |
| **Single step** | Is each decision right? | Tool-selection accuracy, argument correctness, routing accuracy |

**Metrics**
- Task success rate and **pass^k** (succeeds on *all* k runs, which measures reliability, not luck)
- Tool-call accuracy (right tool, right args) and handoff/routing accuracy
- Steps and tool calls per task, and loop rate
- Tokens, cost, and latency (P50/P95)
- Safety: unauthorized-action rate, injection success rate
- Human intervention rate and user feedback

```python
# Trajectory check (idea): compare actual tool-call sequence to a reference
def trajectory_match(actual, expected, mode="subsequence"):
    it = iter(actual)
    return all(step in it for step in expected)      # expected steps appear in order
```
Libraries: **`agentevals`** (trajectory match, LLM-as-judge trajectory), **LangSmith** datasets and evaluators, **Langfuse**, **DeepEval**, **Ragas** (agent metrics), **Inspect AI**.

**Multi-agent specific**
- Evaluate **each agent in isolation**, then **pairwise handoffs**, then **end-to-end**.
- Compare against a **single-agent baseline**. If multi-agent isn't measurably better, don't ship it.
- Measure **coordination overhead** (handoffs, duplicated work, tokens spent on communication).

**Methodology**
1. Build a **golden dataset**: realistic tasks with expected outcomes, including edge cases and adversarial ones
2. Run **multiple trials** (non-determinism)
3. Use **LLM-as-judge** with rubrics, and calibrate against human labels (judge bias: length, position, self-preference)
4. Run in **CI** to catch regressions on prompt, model, or tool changes
5. **Online evaluation**: trace production runs, sample and score them, feed failures back into the dataset

**Public benchmarks (for context):** SWE-bench (coding), GAIA (general assistants), tau-bench (tool-agent-user, with policy), WebArena (browser). Know that benchmarks differ from your task, so build your own eval set.

---

## Interview Q&A

**Q: Supervisor vs swarm, how do you choose?**
Supervisor when I want central control, a single audit point, and a predictable plan. Swarm when the user should converse with whichever specialist fits and the system hands off dynamically. The core difference is where the routing decision lives: in one hub, or distributed across the agents. Swarm saves the routing hop but is harder to predict and test.

**Q: How does a handoff work in LangGraph and what can go wrong?**
A tool returns `Command(goto=agent, graph=Command.PARENT, update={...})`. It transfers control and passes context. Failure modes: a missing `ToolMessage` (dangling tool call), losing context, ping-pong loops, and misrouting from overlapping agent descriptions. I mitigate with a clear `task_description`, a handoff counter, and `recursion_limit`.

**Q: How should agents share information?**
Via shared state with reducers for concurrent keys, plus private per-agent state. I share goals, results, and decisions, and keep raw tool chatter private to control tokens. One owner per key where possible.

**Q: Why do parallel writes fail without reducers?**
With no reducer the default is overwrite, so two nodes writing the same key in one super-step is ambiguous and raises `INVALID_CONCURRENT_GRAPH_UPDATE`. A reducer defines a deterministic merge.

**Q: What makes delegation succeed?**
A clear objective, output format, tools, boundaries, and context. Most multi-agent failures come from vague instructions that cause duplicated or mismatched work. I also set budgets and a "done" criterion, and verify worker outputs.

**Q: Plan-and-execute vs orchestrator-worker?**
Plan-and-execute writes a fixed step list up front with re-planning on failure, which suits predictable tasks. Orchestrator-worker decomposes dynamically at runtime and spawns workers with `Send`, which suits open-ended tasks where the subtasks depend on what is discovered.

**Q: When is parallel execution a bad idea?**
Dependent steps, or tightly coupled edits to a shared artifact where agents would make conflicting decisions without shared context. It also doesn't reduce cost, only wall-clock time.

**Q: How do you resolve conflicts between agents?**
Prefer deterministic mechanisms first: single-writer ownership, reducers, priority rules. For contradictory outputs use voting, evidence-based checks, or a separate judge model. Escalate to a human for high-stakes or low-confidence cases. Log every conflict.

**Q: How do you evaluate an agent?**
Three levels: final response, trajectory (tool choice, order, efficiency), and single-step decisions. I track success rate, pass^k, tool accuracy, steps, cost, and latency, run multiple trials, use calibrated LLM-as-judge, run it in CI, and keep feeding production failures into the dataset.

**Q: What is pass^k and why use it?**
The probability the agent succeeds on all k independent attempts. It measures **consistency**. An agent with 80% single-run success may have only about 50% pass^3, which matters for production reliability.

**Q: How do you evaluate multi-agent specifically?**
Test each agent alone, then handoffs, then end-to-end, and always compare with a single-agent baseline. Also measure coordination overhead: extra tokens, redundant work, and handoff errors.

**Q: Design: parallel research agents that disagree on a fact. What do you do?**
Require each to return a structured claim with sources and confidence. Reduce with a custom reducer. If claims conflict, a judge agent (a different model) checks the cited evidence, and if still unresolved, flag it as uncertain in the output or escalate with `interrupt()`.

## Related topics

[Multi-Agent Architectures](../multi-agent) | [LangGraph](../langgraph) | [Advanced Agentic AI](../advanced-agentic-ai)
