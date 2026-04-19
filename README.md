# AI Agents in LangGraph

A hands-on course on building intelligent AI agents using **LangChain** and **LangGraph**. This course progresses from implementing a bare-bones ReAct agent from scratch all the way to a fully featured, multi-step essay-writing agent with human oversight and persistent memory.

---

## Table of Contents

- [Course Overview](#course-overview)
- [Prerequisites](#prerequisites)
- [Environment Setup](#environment-setup)
- [Lessons](#lessons)
  - [Lesson 1: Simple ReAct Agent from Scratch](#lesson-1-simple-react-agent-from-scratch)
  - [Lesson 2: LangGraph Components](#lesson-2-langgraph-components)
  - [Lesson 3: Agentic Search](#lesson-3-agentic-search)
  - [Lesson 4: Persistence and Streaming](#lesson-4-persistence-and-streaming)
  - [Lesson 5: Human in the Loop](#lesson-5-human-in-the-loop)
  - [Lesson 6: Essay Writer](#lesson-6-essay-writer)
- [Key Concepts](#key-concepts)
- [Project Structure](#project-structure)
- [Credits](#credits)

---

## Course Overview

This course teaches you how to design and build **agentic AI systems** — programs where an LLM can reason, take actions, observe results, and loop until a goal is reached. Starting with a manual Python implementation of the classic ReAct pattern, you'll progressively adopt **LangGraph**, a framework built on top of LangChain that models agent behavior as a directed state graph.

By the end of the course, you will understand:

- How the ReAct (Reason + Act) loop works under the hood
- How to model complex agent logic as a **StateGraph** with nodes and edges
- How to wire in external tools (web search, calculators, etc.)
- How to give agents **persistent memory** across conversation turns
- How to **stream** tokens and events in real time
- How to build **human-in-the-loop** workflows for oversight and correction
- How to compose **multi-node pipelines** for complex document generation tasks

---

## Prerequisites

| Requirement | Details |
|---|---|
| Python | 3.9 or later |
| OpenAI API key | Used for all LLM calls (`gpt-3.5-turbo` / `gpt-4o`) |
| Tavily API key | Used for web search in Lessons 2–6 |
| Jupyter Notebook / JupyterLab | All lessons are `.ipynb` notebooks |

Familiarity with basic Python, classes, and async/generator concepts is helpful but not required.

---

## Environment Setup

1. **Clone or download** this repository.

2. **Install dependencies:**

   ```bash
   pip install openai langchain langgraph langchain-openai langchain-community \
               tavily-python duckduckgo-search beautifulsoup4 requests \
               python-dotenv pygments
   ```

3. **Create a `.env` file** in the project root with your API keys:

   ```env
   OPENAI_API_KEY=sk-...
   TAVILY_API_KEY=tvly-...
   ```

4. **Launch Jupyter:**

   ```bash
   jupyter notebook
   ```

5. Open each `Lesson_N_Student.ipynb` file in order.

---

## Lessons

### Lesson 1: Simple ReAct Agent from Scratch

**File:** `Lesson_1_Student.ipynb`

This lesson implements the **ReAct (Reasoning + Acting)** pattern manually using only the OpenAI Python SDK — no LangChain or LangGraph yet. The goal is to deeply understand the loop that all agents follow before any framework abstracts it away.

**What you build:**

An `Agent` class that:
- Maintains a conversation history (`system`, `user`, `assistant` messages)
- Sends messages to `gpt-3.5-turbo` and parses its output for `Action:` commands
- Executes the requested tool and feeds the result back as an `Observation`
- Repeats until the model produces a final `Answer`

**Tools available to the agent:**
- `calculate` — evaluates a Python math expression via `eval()`
- `average_dog_weight` — a lookup function returning breed-specific weight info

**Example interaction:**
```
Q: "What is the combined weight of a Border Collie and a Toy Poodle?"

Thought: I need to find the weight of each breed, then add them.
Action: average_dog_weight: Border Collie
PAUSE
Observation: a Border Collies average weight is 37 lbs
Action: average_dog_weight: Toy Poodle
PAUSE
Observation: a toy poodles average weight is 7 lbs
Action: calculate: 37 + 7
PAUSE
Observation: 44
Answer: The combined weight is 44 lbs.
```

**Key concepts introduced:**
- The Thought / Action / PAUSE / Observation / Answer loop
- System prompt engineering for tool-calling behavior
- Parsing unstructured LLM output with regular expressions
- Manual agentic loop control

---

### Lesson 2: LangGraph Components

**File:** `Lesson_2_Student.ipynb`

This lesson introduces **LangGraph** and rebuilds the agent from Lesson 1 using a proper state graph. Rather than managing the loop manually, LangGraph tracks state transitions across nodes connected by edges.

**What you build:**

An `Agent` class backed by a `StateGraph` with two nodes:
- **`llm` node** — calls `ChatOpenAI`, optionally producing tool-call requests
- **`action` node** — executes the requested tool (`TavilySearchResults`) and returns observations

The graph uses a **conditional edge** from `llm`:
- If the model requested a tool → route to `action`
- Otherwise → route to `END`

After `action`, an unconditional edge returns to `llm`, closing the loop.

**Agent state:**
```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
```
The `operator.add` annotation means each pass appends new messages rather than replacing the list — a key LangGraph pattern.

**Tools used:**
- `TavilySearchResults` — real-time web search returning up to 4 results

**Graph visualization:**
```python
Image(abot.graph.get_graph().draw_png())
```
LangGraph can render the compiled graph as a PNG, making it easy to inspect the agent's control flow.

**Key concepts introduced:**
- `StateGraph`, `add_node`, `add_edge`, `add_conditional_edges`, `set_entry_point`
- `TypedDict` state schema with annotated reducers
- LangChain message types: `SystemMessage`, `HumanMessage`, `ToolMessage`
- Handling LLM hallucinated tool names gracefully

---

### Lesson 3: Agentic Search

**File:** `Lesson_3_Student.ipynb`

This lesson takes a deep dive into **search as a tool** — contrasting traditional scraping approaches with purpose-built agentic search APIs.

**Part 1 — Traditional web scraping:**
- Use **DuckDuckGo** (`duckduckgo-search`) to find relevant URLs
- Fetch page HTML with `requests`
- Parse and clean content with **BeautifulSoup**
- Extract text from heading and paragraph tags

This approach produces noisy, verbose output that requires further processing.

**Part 2 — Agentic search with Tavily:**
- `TavilyClient.search(query, include_answer=True)` returns a concise, LLM-ready answer and structured JSON results
- Structured results include `title`, `url`, `content`, and `score` fields
- Significantly cleaner signal compared to raw HTML scraping

**Key contrast demonstrated:**

| Approach | Output quality | Effort | Token usage |
|---|---|---|---|
| DuckDuckGo + BeautifulSoup | Noisy, raw HTML | High | High |
| Tavily agentic search | Clean, structured JSON | Low | Low |

**Key concepts introduced:**
- Web scraping pitfalls and workarounds (rate limits, HTML noise)
- Structured vs. unstructured search results
- Why agentic search APIs are preferred in LLM pipelines
- Pretty-printing JSON with `pygments` for debugging

---

### Lesson 4: Persistence and Streaming

**File:** `Lesson_4_Student.ipynb`

Real agents need to remember previous turns and respond incrementally. This lesson adds **checkpointing** (persistent memory) and **token-level streaming** to the LangGraph agent.

**Persistence with `SqliteSaver`:**
```python
from langgraph.checkpoint.sqlite import SqliteSaver
memory = SqliteSaver.from_conn_string(":memory:")

abot = Agent(model, [tool], system=prompt, checkpointer=memory)
```
The graph is compiled with a `checkpointer`, and every invocation is tagged with a `thread_id`:
```python
thread = {"configurable": {"thread_id": "1"}}
abot.graph.stream({"messages": messages}, thread)
```

**Multi-turn memory in action:**
```
Turn 1 (thread 1): "What is the weather in SF?"   → searches and answers
Turn 2 (thread 1): "What about in LA?"             → remembers SF context
Turn 3 (thread 1): "Which one is warmer?"          → compares both cities

Turn 3 (thread 2): "Which one is warmer?"          → no memory, can't answer
```
Different `thread_id` values give isolated, independent conversation histories.

**Streaming:**
Instead of `graph.invoke()`, use `graph.stream()` to receive events as they are produced — each node emitting its output incrementally. Token-level streaming is also demonstrated for real-time UI use cases.

**Key concepts introduced:**
- `SqliteSaver` checkpointer (in-memory and file-based)
- Thread-scoped conversation state
- `graph.stream()` vs `graph.invoke()`
- Streaming tokens from `ChatOpenAI`

---

### Lesson 5: Human in the Loop

**File:** `Lesson_5_Student.ipynb`

Not every agent action should execute automatically. This lesson adds **human approval checkpoints** — the agent pauses before taking an action, giving a human operator the chance to inspect, modify, or reject it.

**Interrupt before action:**
```python
self.graph = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["action"]  # pause here for human review
)
```

**Workflow:**
1. Stream the graph — execution pauses at the `action` node
2. Inspect pending state with `abot.graph.get_state(thread)`
3. Check `.next` to see which node is waiting
4. Optionally **modify state** before resuming:
   ```python
   abot.graph.update_state(thread, {"messages": [corrected_message]}, as_node="llm")
   ```
5. Resume execution by calling `graph.stream(None, thread)`

**Custom message reducer:**
A custom `reduce_messages` function is introduced that replaces messages with the same `id` (enabling edits) rather than always appending. This supports the state-editing workflow cleanly.

**Key concepts introduced:**
- `interrupt_before` and `interrupt_after` compile options
- `get_state()` and `get_state_history()` for state inspection
- `update_state()` for human-driven corrections
- Resuming a paused graph with `stream(None, thread)`
- Designing safe agent pipelines with oversight gates

---

### Lesson 6: Essay Writer

**File:** `Lesson_6_Student.ipynb`

The capstone lesson assembles everything into a sophisticated **multi-node, multi-step essay generation pipeline**. This is a real-world example of a complex agentic workflow that combines planning, research, writing, self-critique, and iterative revision.

**Agent state:**
```python
class AgentState(TypedDict):
    task: str             # the essay topic
    plan: str             # high-level outline
    draft: str            # current essay draft
    critique: str         # feedback on the draft
    content: List[str]    # research results
    revision_number: int  # tracks revision count
    max_revisions: int    # stops infinite loops
```

**Pipeline nodes:**

| Node | Responsibility | Prompt Role |
|---|---|---|
| `plan_node` | Generate a high-level essay outline | Expert writer / outliner |
| `research_plan_node` | Generate search queries from the plan; fetch content via Tavily | Research assistant |
| `generation_node` | Write the essay using the plan + research content | Essay assistant |
| `reflection_node` | Critique the draft with detailed recommendations | Teacher / grader |
| `research_critique_node` | Generate follow-up searches based on the critique | Research assistant |

**Graph flow:**
```
START
  └─► plan_node
        └─► research_plan_node
              └─► generation_node ◄──────────────────┐
                    └─► should_continue?              │
                          ├─ (max revisions hit) ──► END
                          └─ (continue) ──► reflection_node
                                                └─► research_critique_node
                                                      └─► generation_node (loop)
```

**Structured output with Pydantic:**
```python
class Queries(BaseModel):
    queries: List[str]

model.with_structured_output(Queries).invoke(messages)
```
Forces the LLM to return a valid list of search queries, enabling reliable tool execution.

**Key concepts introduced:**
- Multi-node pipelines with complex branching
- Cyclic graphs with termination conditions (`max_revisions`)
- Structured LLM output with Pydantic models
- Separating concerns across specialized nodes (planner, researcher, writer, critic)
- Combining all prior concepts: persistence, streaming, and human oversight

---

## Key Concepts

### ReAct Pattern
A prompting strategy where the model alternates between **Reasoning** (Thought) and **Acting** (Action), with observations fed back in until a final Answer is produced.

### StateGraph
The core LangGraph primitive. A directed graph where:
- **Nodes** are Python functions that receive and return state dictionaries
- **Edges** define control flow between nodes
- **Conditional edges** route based on the current state
- **State** is a typed dictionary that accumulates across node transitions

### Checkpointing
LangGraph persists graph state after every node using a **checkpointer** (e.g., `SqliteSaver`). This enables multi-turn conversations, time-travel debugging, and resumable workflows.

### Human-in-the-Loop
Graphs compiled with `interrupt_before` or `interrupt_after` pause at specified nodes, allowing external input before resuming. State can be inspected and modified at any pause point.

### Agentic Search
Using a purpose-built search API (Tavily) that returns structured, LLM-optimized results instead of raw HTML — dramatically reducing noise and token usage in agent pipelines.

---

## Project Structure

```
AI Agent in LangGraph/
├── README.md
├── .env                      # API keys (create this yourself, do not commit)
├── Lesson_1_Student.ipynb    # ReAct agent from scratch
├── Lesson_2_Student.ipynb    # LangGraph StateGraph + Tavily search
├── Lesson_3_Student.ipynb    # Agentic search deep dive
├── Lesson_4_Student.ipynb    # Persistence and streaming
├── Lesson_5_Student.ipynb    # Human in the loop
└── Lesson_6_Student.ipynb    # Multi-node essay writer
```

> **Note:** Never commit your `.env` file or any file containing API keys to version control.

---

## Credits

- Course inspired by [DeepLearning.AI](https://www.deeplearning.ai/) short courses on AI Agents
- ReAct pattern based on [Simon Willison's Python ReAct implementation](https://til.simonwillison.net/llms/python-react-pattern)
- Built with [LangChain](https://www.langchain.com/), [LangGraph](https://langchain-ai.github.io/langgraph/), [OpenAI](https://openai.com/), and [Tavily](https://tavily.com/)
