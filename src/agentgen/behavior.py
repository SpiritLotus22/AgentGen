"""Immutable, fixed-input session views for paired closed-loop experiments."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from pydantic import BaseModel, ConfigDict, Field

from . import prefix_runs
from .corpus import Corpus
from .errors import AgentGenError
from .schema import CorpusData, ExecutionProfile
from .validation import validate_data


class Behavior(BaseModel):
    """Absolute synthetic overrides. None retains the corresponding source field."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    tool_us: int | None = Field(default=None, ge=0)
    think_us: int | None = Field(default=None, ge=0)
    tool_lanes: int | None = Field(default=None, ge=1)
    prefix_limit_tokens: int | None = Field(default=None, ge=0)
    isolate_sessions: bool = False


@dataclass(frozen=True, slots=True)
class SessionEvent:
    id: str
    turn: int
    kind: str
    parents: tuple[tuple[int, int], ...]  # local event index, delay in us
    wait_us: int
    input_length: int = 0
    output_length: int = 0
    pages: tuple[int, ...] = ()
    turn_root: bool = False  # only dependencies introduced by the Turn join
    wait_source: str = "unknown"
    think_source: str | None = None


@dataclass(frozen=True, slots=True)
class SessionGraph:
    id: str
    events: tuple[SessionEvent, ...]


def _fork(event):
    # Only siblings with identical release conditions may be serialized.
    return event.turn, tuple(sorted(event.parents))


@dataclass(frozen=True, slots=True)
class SessionPlan:
    sessions: tuple[SessionGraph, ...]
    page_tokens: int | None
    revision: str | None
    behavior: Behavior = field(default_factory=Behavior)

    def vary(self, spec: Behavior) -> SessionPlan:
        """Always branch from the original plan. Keep the event and request order."""
        if not isinstance(spec, Behavior):
            raise AgentGenError("expected Behavior controls")
        if self.behavior != Behavior():
            raise AgentGenError("branch each behavior from the unmodified plan")
        if spec == self.behavior:
            return self
        limit = spec.prefix_limit_tokens
        if self.page_tokens is None and (limit is not None or spec.isolate_sessions):
            raise AgentGenError("prefix controls require known cumulative page identities")
        if limit is not None and limit % self.page_tokens:
            raise AgentGenError("prefix limit must be a multiple of page_tokens")
        private = 0
        sessions = []
        for graph in self.sessions:
            groups = defaultdict(list)
            scoped = {}
            events = []
            for i, event in enumerate(graph.events):
                parents = event.parents
                if event.turn_root and spec.think_us is not None:
                    parents = tuple((k, spec.think_us) for k, _ in parents)
                    event = replace(event, think_source="synthetic")
                if event.kind == "external_tool":
                    if spec.tool_lanes is not None:
                        siblings = groups[_fork(event)]
                        if len(siblings) >= spec.tool_lanes:
                            parents += ((siblings[-spec.tool_lanes], 0),)
                        siblings.append(i)
                    if spec.tool_us is not None:
                        event = replace(event, wait_us=spec.tool_us, wait_source="synthetic")
                if parents != event.parents:
                    event = replace(event, parents=parents)
                if event.pages and (limit is not None or spec.isolate_sessions):
                    # Keep the footprint. Negative IDs never collide with source IDs.
                    keep = len(event.pages) if limit is None else limit // self.page_tokens
                    head = event.pages[:keep]
                    if spec.isolate_sessions:
                        for key in head:
                            if key not in scoped:
                                private -= 1
                                scoped[key] = private
                        head = tuple(scoped[key] for key in head)
                    count = len(event.pages) - len(head)
                    tail = tuple(range(private - count, private))
                    private -= count
                    event = replace(event, pages=head + tail)
                events.append(event)
            sessions.append(SessionGraph(graph.id, tuple(events)))
        return replace(self, sessions=tuple(sessions), behavior=spec)

    def summary(self) -> dict:
        """Finite-plan counts. Repeated pages are a potential, independent of dispatch."""
        tools, turns, widths = [], [], []
        page_count = requests = inputs = outputs = zero = 0
        local_distinct = 0
        seen = set()
        sources = Counter()
        for graph in self.sessions:
            local = set()
            groups = Counter()
            waits = {}
            for event in graph.events:
                if event.turn_root:
                    waits[event.turn] = event.parents[0][1]
                if event.kind == "external_tool":
                    tools.append(event.wait_us)
                    sources[event.wait_source] += 1
                    groups[_fork(event)] += 1
                if event.kind == "llm_request":
                    requests += 1
                    inputs += event.input_length
                    outputs += event.output_length
                    zero += event.output_length == 0
                    page_count += len(event.pages)
                    local.update(event.pages)
            turns.extend(waits.values())
            widths.extend(groups.values())
            local_distinct += len(local)
            seen.update(local)
        return {
            "revision": self.revision,
            "controls": self.behavior.model_dump(exclude_defaults=True),
            "sessions": len(self.sessions),
            "events": sum(len(g.events) for g in self.sessions),
            "requests": requests,
            "zero_output": zero,
            "input_tokens": inputs,
            "output_tokens": outputs,
            "tool_sources": dict(sources),
            "tool_us": _distribution(tools),
            "think_us": _distribution(turns),
            "max_sibling_tools": max(widths, default=None),
            "page_tokens": self.page_tokens,
            "known_pages": page_count if self.page_tokens else None,
            "repeated_pages": page_count - len(seen) if self.page_tokens else None,
            "within_session_repeated_pages": page_count - local_distinct
            if self.page_tokens
            else None,
        }


def _distribution(values):
    # Empirical inverse CDF, with no interpolation across observations.
    ordered = sorted(values)
    return {
        "count": len(values),
        **{
            f"p{p}": ordered[(len(values) * p - 1) // 100] if values else None for p in (50, 90, 99)
        },
    }


def _pages(corpus, page_tokens):
    if corpus.manifest["format"] != prefix_runs.FORMAT:
        raise AgentGenError("page projection requires a prefix-runs corpus")
    if type(page_tokens) is not int or page_tokens <= 0 or page_tokens % prefix_runs.WIDTH:
        raise AgentGenError("page_tokens must be a positive multiple of the block width")
    step = page_tokens // prefix_runs.WIDTH
    paths, identities = {}, {}
    index = prefix_runs.RunIndex()
    for row, payload in zip(corpus.rows("sequences"), corpus.rows("payloads"), strict=True):
        if row["id"] != payload["id"]:
            raise AgentGenError("prefix payload order mismatch")
        content = payload["content"]
        index.add(row, content)
        namespace, runs, _ = prefix_runs.unpack_header(row, content)
        path = []
        offset = 0
        for start, count in runs:
            for pos in range((step - 1 - offset) % step, count, step):
                # At least one input token must still be evaluated.
                if (offset + pos + 1) * prefix_runs.WIDTH >= row["length"]:
                    break
                key = namespace, start + pos
                path.append(identities.setdefault(key, len(identities) + 1))
            offset += count
        paths[row["id"]] = tuple(path)
    index.finish()
    if index.blocks != corpus.manifest["metadata"]["prefix_blocks"]:
        raise AgentGenError("prefix block count mismatch")
    return paths


def compile_sessions(source: Corpus | CorpusData, *, page_tokens: int | None = None) -> SessionPlan:
    """Compile a bounded, complete Session cohort. No token payloads in the result.

    The default is an explicit lengths-only projection. For prefix-runs corpora
    supply page_tokens to retain known full pages of cumulative prefix identity.
    """
    corpus = source if isinstance(source, Corpus) else None
    if page_tokens is not None and corpus is None:
        raise AgentGenError("page projection requires a prefix-runs corpus")
    data = corpus.load(include_payload=False) if corpus else source
    check = validate_data(data, ExecutionProfile(profiles=["session_dag"]))
    if check.errors:
        raise AgentGenError("invalid session data", details={"errors": check.errors})
    if not data.sessions or not data.requests:
        raise AgentGenError("at least one session and request required")
    if data.contexts or any(e.type != "execution" for e in data.edges):
        raise AgentGenError("only fixed-input execution DAGs without context relations supported")
    if any(e.boundary_predecessors for e in data.events):
        raise AgentGenError("external boundary needs an initial state")
    paths = _pages(corpus, page_tokens) if page_tokens is not None else None
    requests = {r.id: r for r in data.requests}
    turns = {t.id: t for t in data.turns}
    events = {e.id: e for e in data.events}
    pred = defaultdict(list)
    for edge in data.edges:
        if events[edge.src].turn_id != events[edge.dst].turn_id:
            raise AgentGenError("explicit cross-turn dependency needs separate timing semantics")
        pred[edge.dst].append((edge.src, edge.delay_us))
    graphs = []
    for session in sorted(data.sessions, key=lambda s: s.id):
        if session.truncated or not session.turn_ids:
            raise AgentGenError("complete sessions required")
        nodes, indices = [], {}
        previous = None
        for position, tid in enumerate(session.turn_ids):
            turn = turns[tid]
            think = previous.provenance.get("think_time_us") if previous else None
            if turn.completion_rule != "all_sinks" or not turn.root_ids or not turn.sink_ids:
                raise AgentGenError("explicit roots, sinks and all_sinks completion required")
            indices.update((key, len(nodes) + i) for i, key in enumerate(turn.event_ids))
            roots = set(turn.root_ids)
            for key in turn.event_ids:
                event = events[key]
                join = previous is not None and key in roots
                parents = (
                    tuple((indices[k], previous.think_time_us) for k in previous.sink_ids)
                    if join
                    else tuple((indices[k], d) for k, d in pred[key])
                )
                n = m = 0
                pages = ()
                if event.type == "llm_request":
                    request = requests.pop(event.request_id)
                    n = request.planned_input_length
                    m = request.planned_output_length
                    if (n is None and request.input_length_exact is False) or (
                        m is None and request.output_length_exact is False
                    ):
                        raise AgentGenError("set planned lengths for inexact source measurements")
                    if n is None:
                        n = request.input_length
                    if m is None:
                        m = request.output_length
                    if not n or event.external_duration_us is not None:
                        raise AgentGenError(
                            "need positive full input and consumer-supplied service"
                        )
                    if paths is not None:
                        if request.input_sequence_id not in paths:
                            raise AgentGenError("missing prefix sequence")
                        pages = paths[request.input_sequence_id]
                provenance = event.provenance.get("external_duration_us")
                nodes.append(
                    SessionEvent(
                        key,
                        position,
                        event.type,
                        parents,
                        event.external_duration_us or 0,
                        n,
                        m,
                        pages,
                        join,
                        provenance.state if provenance else "unknown",
                        (think.state if think else "unknown") if join else None,
                    )
                )
            previous = turn
        graphs.append(SessionGraph(session.id, tuple(nodes)))
    if requests or sum(len(g.events) for g in graphs) != len(events):
        raise AgentGenError("incomplete session membership")
    return SessionPlan(tuple(graphs), page_tokens, corpus.revision if corpus else None)
