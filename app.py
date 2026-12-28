"""Experiment 8: Multi-Agent Autonomous Delivery Planner.

A deterministic, viva-ready AI Lab project demonstrating automated planning
and goal-based problem solving in a 10x10 2D warehouse grid using:

  - Phase 1: Single-agent A* search (Manhattan heuristic) from
    start -> pickup and pickup -> delivery.
  - Phase 2: Time-expanded A* with reservation-table scheduling across
    discrete timesteps t = 0, 1, 2, ... enforcing both:
      1. Vertex Collision avoidance: no two agents occupy (r, c, t).
      2. Edge/Swap Collision avoidance: no two agents swap (u -> v) and
         (v -> u) on the same timestep.
  - Independent post-plan safety verifier guaranteeing zero residual
    collisions, zero obstacle hits, and strict pickup-before-delivery order.
"""

from __future__ import annotations

import heapq
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

Coord = Tuple[int, int]
GRID_SIZE = 10

# Explicit movement deltas matching the formal action vocabulary.
MOVE_DELTAS: Dict[str, Coord] = {
    "MOVE_UP": (-1, 0),
    "MOVE_DOWN": (1, 0),
    "MOVE_LEFT": (0, -1),
    "MOVE_RIGHT": (0, 1),
}

# Complete formal action vocabulary for the warehouse planning domain.
ACTION_VOCABULARY: Tuple[str, ...] = (
    "MOVE_UP",
    "MOVE_DOWN",
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "WAIT",
    "PICK",
    "DELIVER",
    "DONE",
)

# Agent planning phases.
PHASE_TO_PICKUP = 0
PHASE_TO_DELIVERY = 1
PHASE_COMPLETED = 2


@dataclass(frozen=True)
class AgentSpec:
    """Static specification of an autonomous delivery agent."""

    name: str
    start: Coord
    pickup: Coord
    delivery: Coord
    color: str


@dataclass(frozen=True)
class StepRecord:
    """Agent state at discrete timestep t."""

    t: int
    agent: str
    pos: Coord
    carrying: bool
    phase: int
    action: Optional[str]  # None only for initial state t=0


@dataclass(frozen=True)
class ActionLogEntry:
    """One executed transition in the multi-agent action plan."""

    timestep: int
    agent: str
    from_pos: Coord
    to_pos: Coord
    action: str
    carrying_after: bool


@dataclass(frozen=True)
class ConflictEvent:
    """A vertex or edge/swap collision detected between two agent plans."""

    kind: str  # "VERTEX" or "EDGE_SWAP"
    timestep: int
    agent_a: str
    agent_b: str
    detail: str


@dataclass(frozen=True)
class VerificationResult:
    """Result of independent post-plan safety verification."""

    passed: bool
    vertex_collisions: int
    edge_swaps: int
    obstacle_hits: int
    out_of_bounds: int
    invalid_actions: int
    task_order_ok: bool
    errors: Tuple[str, ...]


@dataclass(frozen=True)
class PlanResult:
    """Complete output of the two-phase multi-agent planner."""

    feasible: bool
    reason: str
    priority_order: Tuple[str, ...]
    records: List[StepRecord]
    action_log: List[ActionLogEntry]
    phase1_paths: Dict[str, List[Coord]]
    phase1_conflicts: List[ConflictEvent]
    vertex_conflicts_avoided: int
    edge_swaps_avoided: int
    total_timesteps: int
    wait_actions: int
    verification: Optional[VerificationResult]


def manhattan(a: Coord, b: Coord) -> int:
    """Compute admissible Manhattan distance heuristic between two grid cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def in_bounds(pos: Coord) -> bool:
    """Return True if pos lies inside the 10x10 warehouse grid."""
    return 0 <= pos[0] < GRID_SIZE and 0 <= pos[1] < GRID_SIZE


def infer_move_action(prev_pos: Coord, curr_pos: Coord) -> str:
    """Map a single-cell displacement to its formal MOVE_* or WAIT action."""
    if prev_pos == curr_pos:
        return "WAIT"
    delta = (curr_pos[0] - prev_pos[0], curr_pos[1] - prev_pos[1])
    for action, move_delta in MOVE_DELTAS.items():
        if move_delta == delta:
            return action
    raise ValueError(f"Non-adjacent transition from {prev_pos} to {curr_pos}")


def validate_scenario(
    agents: List[AgentSpec],
    obstacles: Set[Coord],
) -> Tuple[bool, List[str]]:
    """Validate that grid bounds, obstacles, and agent key cells never overlap."""
    errors: List[str] = []

    for obs in sorted(obstacles):
        if not in_bounds(obs):
            errors.append(f"Obstacle {obs} is out of bounds.")

    occupied_roles: Dict[Coord, str] = {}
    for agent in agents:
        for role, cell in (
            ("start", agent.start),
            ("pickup", agent.pickup),
            ("delivery", agent.delivery),
        ):
            if not in_bounds(cell):
                errors.append(f"{agent.name} {role} {cell} is out of bounds.")
            if cell in obstacles:
                errors.append(
                    f"{agent.name} {role} {cell} overlaps a static obstacle."
                )
            if cell in occupied_roles:
                errors.append(
                    f"{agent.name} {role} {cell} overlaps with "
                    f"{occupied_roles[cell]}."
                )
            else:
                occupied_roles[cell] = f"{agent.name} {role}"

    return len(errors) == 0, errors


def astar_path(
    start: Coord,
    goal: Coord,
    obstacles: Set[Coord],
) -> Optional[List[Coord]]:
    """Phase 1: Single-agent 2D A* search with Manhattan heuristic."""
    if not in_bounds(start) or not in_bounds(goal):
        return None
    if start in obstacles or goal in obstacles:
        return None
    if start == goal:
        return [start]

    # Tie-break deterministically by (f, g, row, col).
    open_heap: List[Tuple[int, int, Coord]] = [
        (manhattan(start, goal), 0, start)
    ]
    came_from: Dict[Coord, Coord] = {}
    g_score: Dict[Coord, int] = {start: 0}
    closed: Set[Coord] = set()

    while open_heap:
        _, g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path

        closed.add(current)
        for dr, dc in MOVE_DELTAS.values():
            nxt = (current[0] + dr, current[1] + dc)
            if not in_bounds(nxt) or nxt in obstacles or nxt in closed:
                continue
            tentative_g = g + 1
            if tentative_g < g_score.get(nxt, 10**9):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f = tentative_g + manhattan(nxt, goal)
                heapq.heappush(open_heap, (f, tentative_g, nxt))

    return None


def build_phase1_trajectory(
    spec: AgentSpec,
    obstacles: Set[Coord],
) -> Optional[List[Coord]]:
    """Compute unconstrained Phase 1 trajectory including PICK and DELIVER dwells."""
    leg1 = astar_path(spec.start, spec.pickup, obstacles)
    leg2 = astar_path(spec.pickup, spec.delivery, obstacles)
    if leg1 is None or leg2 is None:
        return None
    # Explicit 1-step dwell at pickup for PICK and 1-step dwell at delivery for DELIVER.
    return leg1 + [spec.pickup] + leg2[1:] + [spec.delivery]


def detect_conflicts(
    trajectories: Dict[str, List[Coord]],
) -> List[ConflictEvent]:
    """Detect all vertex and edge/swap collisions across aligned trajectories."""
    names = sorted(trajectories.keys())
    if len(names) < 2:
        return []

    max_t = max(len(path) - 1 for path in trajectories.values())
    conflicts: List[ConflictEvent] = []

    def pos_at(name: str, t: int) -> Coord:
        path = trajectories[name]
        return path[t] if t < len(path) else path[-1]

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            for t in range(1, max_t + 1):
                pa_prev, pa_curr = pos_at(a, t - 1), pos_at(a, t)
                pb_prev, pb_curr = pos_at(b, t - 1), pos_at(b, t)

                if pa_curr == pb_curr:
                    conflicts.append(
                        ConflictEvent(
                            kind="VERTEX",
                            timestep=t,
                            agent_a=a,
                            agent_b=b,
                            detail=f"Both agents occupy {pa_curr} at t={t}",
                        )
                    )
                elif pa_prev == pb_curr and pa_curr == pb_prev:
                    conflicts.append(
                        ConflictEvent(
                            kind="EDGE_SWAP",
                            timestep=t,
                            agent_a=a,
                            agent_b=b,
                            detail=(
                                f"{a} moves {pa_prev}->{pa_curr} while "
                                f"{b} moves {pb_prev}->{pb_curr} at t={t}"
                            ),
                        )
                    )

    return conflicts


def schedule_agent_time_expanded(
    spec: AgentSpec,
    obstacles: Set[Coord],
    reserved_vertices: Dict[int, Set[Coord]],
    reserved_edges: Dict[int, Set[Tuple[Coord, Coord]]],
    max_horizon: int,
) -> Tuple[Optional[List[StepRecord]], int, int]:
    """Phase 2: Time-expanded A* over (pos, phase, t) with reservation tables.

    Transitions strictly follow ACTION_VOCABULARY:
      - In phase 0: MOVE_* or WAIT; if pos == pickup, may execute PICK (-> phase 1).
      - In phase 1: MOVE_* or WAIT; if pos == delivery, may execute DELIVER (-> phase 2).
      - In phase 2: goal reached; remaining timesteps padded with DONE.

    Returns:
        (step_records, unique_vertex_conflicts_blocked, unique_edge_swaps_blocked)
    """
    # Track unique (timestep, from_pos, to_pos) blocked transitions so counts
    # reflect distinct conflict events rather than duplicate heap expansions.
    blocked_vertex_events: Set[Tuple[int, Coord]] = set()
    blocked_edge_events: Set[Tuple[int, Coord, Coord]] = set()

    def heuristic(pos: Coord, phase: int) -> int:
        if phase == PHASE_TO_PICKUP:
            # +2 accounts for mandatory PICK and DELIVER timesteps.
            return manhattan(pos, spec.pickup) + manhattan(spec.pickup, spec.delivery) + 2
        if phase == PHASE_TO_DELIVERY:
            # +1 accounts for mandatory DELIVER timestep.
            return manhattan(pos, spec.delivery) + 1
        return 0

    State = Tuple[Coord, int, int]  # (pos, phase, t)
    start_state: State = (spec.start, PHASE_TO_PICKUP, 0)

    # Heap key: (f, g, t, pos, phase) for full determinism.
    open_heap: List[Tuple[float, float, int, Coord, int]] = [
        (float(heuristic(spec.start, PHASE_TO_PICKUP)), 0.0, 0, spec.start, PHASE_TO_PICKUP)
    ]
    parent: Dict[State, Optional[Tuple[State, str]]] = {start_state: None}
    g_score: Dict[State, float] = {start_state: 0.0}
    closed: Set[State] = set()

    goal_state: Optional[State] = None

    while open_heap:
        _, g, t, pos, phase = heapq.heappop(open_heap)
        state: State = (pos, phase, t)
        if state in closed:
            continue
        closed.add(state)

        if phase == PHASE_COMPLETED:
            goal_state = state
            break

        if t >= max_horizon:
            continue

        nxt_t = t + 1
        candidates: List[Tuple[Coord, int, str, float]] = []

        # Mandatory explicit PICK action when standing on pickup cell.
        if phase == PHASE_TO_PICKUP and pos == spec.pickup:
            candidates.append((pos, PHASE_TO_DELIVERY, "PICK", 1.0))

        # Mandatory explicit DELIVER action when standing on delivery cell.
        if phase == PHASE_TO_DELIVERY and pos == spec.delivery:
            candidates.append((pos, PHASE_COMPLETED, "DELIVER", 1.0))

        # Movement actions (prefer moving over waiting via slight WAIT penalty).
        for action, (dr, dc) in MOVE_DELTAS.items():
            nxt_pos = (pos[0] + dr, pos[1] + dc)
            if in_bounds(nxt_pos) and nxt_pos not in obstacles:
                candidates.append((nxt_pos, phase, action, 1.0))

        # WAIT action stays in place.
        candidates.append((pos, phase, "WAIT", 1.05))

        for nxt_pos, nxt_phase, action, step_cost in candidates:
            # Vertex collision check: cannot occupy same cell at nxt_t.
            if nxt_pos in reserved_vertices.get(nxt_t, set()):
                blocked_vertex_events.add((nxt_t, nxt_pos))
                continue

            # Edge/swap collision check: cannot traverse u -> v if v -> u is reserved.
            if nxt_pos != pos and (nxt_pos, pos) in reserved_edges.get(nxt_t, set()):
                blocked_edge_events.add((nxt_t, pos, nxt_pos))
                continue

            nxt_state: State = (nxt_pos, nxt_phase, nxt_t)
            if nxt_state in closed:
                continue

            new_g = g + step_cost
            if new_g < g_score.get(nxt_state, float("inf")):
                g_score[nxt_state] = new_g
                f = new_g + heuristic(nxt_pos, nxt_phase)
                parent[nxt_state] = (state, action)
                heapq.heappush(open_heap, (f, new_g, nxt_t, nxt_pos, nxt_phase))

    if goal_state is None:
        return None, len(blocked_vertex_events), len(blocked_edge_events)

    # Reconstruct state-action sequence.
    chain: List[Tuple[State, Optional[str]]] = []
    cur: Optional[State] = goal_state
    while cur is not None:
        link = parent[cur]
        if link is None:
            chain.append((cur, None))
            cur = None
        else:
            prev_state, action = link
            chain.append((cur, action))
            cur = prev_state
    chain.reverse()

    records: List[StepRecord] = []
    for (pos, phase, t), action in chain:
        carrying = phase == PHASE_TO_DELIVERY
        records.append(
            StepRecord(
                t=t,
                agent=spec.name,
                pos=pos,
                carrying=carrying,
                phase=phase,
                action=action,
            )
        )

    # Reserve vertices and edges for subsequent agents.
    for i, rec in enumerate(records):
        reserved_vertices.setdefault(rec.t, set()).add(rec.pos)
        if i > 0:
            prev_pos = records[i - 1].pos
            if prev_pos != rec.pos:
                reserved_edges.setdefault(rec.t, set()).add((prev_pos, rec.pos))

    # Reserve final delivery cell through the entire horizon so later agents
    # cannot run into a parked agent that has finished delivering.
    final_pos = records[-1].pos
    final_t = records[-1].t
    for t in range(final_t + 1, max_horizon + 2):
        reserved_vertices.setdefault(t, set()).add(final_pos)

    return records, len(blocked_vertex_events), len(blocked_edge_events)


def pad_records_with_done(
    records_by_agent: Dict[str, List[StepRecord]],
) -> List[StepRecord]:
    """Pad shorter agent schedules with explicit DONE actions up to makespan."""
    makespan = max(recs[-1].t for recs in records_by_agent.values())
    all_records: List[StepRecord] = []

    for agent_name in sorted(records_by_agent.keys()):
        recs = list(records_by_agent[agent_name])
        last = recs[-1]
        for t in range(last.t + 1, makespan + 1):
            recs.append(
                StepRecord(
                    t=t,
                    agent=agent_name,
                    pos=last.pos,
                    carrying=False,
                    phase=PHASE_COMPLETED,
                    action="DONE",
                )
            )
        all_records.extend(recs)

    return sorted(all_records, key=lambda r: (r.t, r.agent))


def build_action_log(records: List[StepRecord]) -> List[ActionLogEntry]:
    """Build transition-level action log containing strictly formal vocabulary actions."""
    by_agent: Dict[str, List[StepRecord]] = {}
    for rec in records:
        by_agent.setdefault(rec.agent, []).append(rec)

    entries: List[ActionLogEntry] = []
    for agent_name in sorted(by_agent.keys()):
        recs = sorted(by_agent[agent_name], key=lambda r: r.t)
        for i in range(1, len(recs)):
            prev_rec = recs[i - 1]
            curr_rec = recs[i]
            entries.append(
                ActionLogEntry(
                    timestep=curr_rec.t,
                    agent=agent_name,
                    from_pos=prev_rec.pos,
                    to_pos=curr_rec.pos,
                    action=curr_rec.action or "WAIT",
                    carrying_after=curr_rec.carrying,
                )
            )

    return sorted(entries, key=lambda e: (e.timestep, e.agent))


def verify_plan(
    agents: List[AgentSpec],
    obstacles: Set[Coord],
    records: List[StepRecord],
) -> VerificationResult:
    """Independently verify all safety and task-completion invariants."""
    errors: List[str] = []
    vertex_collisions = 0
    edge_swaps = 0
    obstacle_hits = 0
    out_of_bounds = 0
    invalid_actions = 0

    spec_by_name = {a.name: a for a in agents}
    by_agent: Dict[str, List[StepRecord]] = {}
    by_t: Dict[int, Dict[str, StepRecord]] = {}

    for rec in records:
        by_agent.setdefault(rec.agent, []).append(rec)
        by_t.setdefault(rec.t, {})[rec.agent] = rec
        if not in_bounds(rec.pos):
            out_of_bounds += 1
            errors.append(f"{rec.agent} out of bounds at {rec.pos}, t={rec.t}")
        if rec.pos in obstacles:
            obstacle_hits += 1
            errors.append(f"{rec.agent} hit obstacle at {rec.pos}, t={rec.t}")
        if rec.t > 0 and rec.action not in ACTION_VOCABULARY:
            invalid_actions += 1
            errors.append(f"Invalid action '{rec.action}' for {rec.agent} at t={rec.t}")

    # Check vertex and edge/swap collisions across all timesteps.
    names = sorted(by_agent.keys())
    max_t = max(by_t.keys(), default=0)
    for t in range(0, max_t + 1):
        step = by_t.get(t, {})
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if a not in step or b not in step:
                    continue
                if step[a].pos == step[b].pos:
                    vertex_collisions += 1
                    errors.append(
                        f"Vertex collision at {step[a].pos} (t={t}) between {a} and {b}"
                    )
                if t > 0:
                    prev_step = by_t.get(t - 1, {})
                    if a in prev_step and b in prev_step:
                        if (
                            prev_step[a].pos == step[b].pos
                            and step[a].pos == prev_step[b].pos
                        ):
                            edge_swaps += 1
                            errors.append(
                                f"Edge swap at t={t} between {a} and {b}: "
                                f"{prev_step[a].pos}<->{step[a].pos}"
                            )

    # Check PICK before DELIVER and valid final delivery state.
    task_order_ok = True
    for name, recs in by_agent.items():
        recs = sorted(recs, key=lambda r: r.t)
        spec = spec_by_name[name]
        pick_t: Optional[int] = None
        deliver_t: Optional[int] = None
        for i, rec in enumerate(recs):
            if rec.action == "PICK":
                if rec.pos != spec.pickup:
                    task_order_ok = False
                    errors.append(f"{name} executed PICK away from pickup {spec.pickup}")
                pick_t = rec.t
            elif rec.action == "DELIVER":
                if rec.pos != spec.delivery:
                    task_order_ok = False
                    errors.append(f"{name} executed DELIVER away from delivery {spec.delivery}")
                deliver_t = rec.t
            if i > 0:
                prev_pos = recs[i - 1].pos
                if rec.action in MOVE_DELTAS:
                    dr, dc = MOVE_DELTAS[rec.action]
                    if (prev_pos[0] + dr, prev_pos[1] + dc) != rec.pos:
                        invalid_actions += 1
                        errors.append(f"{name} move mismatch for {rec.action} at t={rec.t}")
                elif rec.action in ("WAIT", "PICK", "DELIVER", "DONE"):
                    if prev_pos != rec.pos:
                        invalid_actions += 1
                        errors.append(f"{name} moved during stationary action {rec.action} at t={rec.t}")

        if pick_t is None or deliver_t is None or pick_t >= deliver_t:
            task_order_ok = False
            errors.append(f"{name} failed PICK-before-DELIVER invariant.")

    passed = (
        vertex_collisions == 0
        and edge_swaps == 0
        and obstacle_hits == 0
        and out_of_bounds == 0
        and invalid_actions == 0
        and task_order_ok
    )
    return VerificationResult(
        passed=passed,
        vertex_collisions=vertex_collisions,
        edge_swaps=edge_swaps,
        obstacle_hits=obstacle_hits,
        out_of_bounds=out_of_bounds,
        invalid_actions=invalid_actions,
        task_order_ok=task_order_ok,
        errors=tuple(errors),
    )


def plan_warehouse(
    agents: List[AgentSpec],
    obstacles: Set[Coord],
    max_horizon: int,
) -> PlanResult:
    """Run full validation, Phase 1 A*, Phase 2 scheduling, and verification."""
    valid, validation_errors = validate_scenario(agents, obstacles)
    if not valid:
        return PlanResult(
            feasible=False,
            reason="Scenario validation failed: " + " | ".join(validation_errors),
            priority_order=tuple(a.name for a in agents),
            records=[],
            action_log=[],
            phase1_paths={},
            phase1_conflicts=[],
            vertex_conflicts_avoided=0,
            edge_swaps_avoided=0,
            total_timesteps=0,
            wait_actions=0,
            verification=None,
        )

    # Phase 1: Unconstrained single-agent A* plans.
    phase1_paths: Dict[str, List[Coord]] = {}
    blocked_agents: List[str] = []
    for agent in agents:
        path = build_phase1_trajectory(agent, obstacles)
        if path is None:
            blocked_agents.append(agent.name)
        else:
            phase1_paths[agent.name] = path

    if blocked_agents:
        return PlanResult(
            feasible=False,
            reason=(
                "No valid plan found — static obstacles block a path for: "
                + ", ".join(blocked_agents)
                + "."
            ),
            priority_order=tuple(a.name for a in agents),
            records=[],
            action_log=[],
            phase1_paths=phase1_paths,
            phase1_conflicts=[],
            vertex_conflicts_avoided=0,
            edge_swaps_avoided=0,
            total_timesteps=0,
            wait_actions=0,
            verification=None,
        )

    # Baseline conflict audit on unconstrained Phase 1 plans.
    phase1_conflicts = detect_conflicts(phase1_paths)

    # Phase 2: Try deterministic priority orders (A then B, fallback B then A).
    priority_orders: List[List[AgentSpec]] = [agents]
    if len(agents) == 2:
        priority_orders.append([agents[1], agents[0]])

    for ordered_agents in priority_orders:
        reserved_vertices: Dict[int, Set[Coord]] = {}
        reserved_edges: Dict[int, Set[Tuple[Coord, Coord]]] = {}
        records_by_agent: Dict[str, List[StepRecord]] = {}
        v_avoided = 0
        e_avoided = 0
        all_ok = True

        for spec in ordered_agents:
            recs, v_cnt, e_cnt = schedule_agent_time_expanded(
                spec=spec,
                obstacles=obstacles,
                reserved_vertices=reserved_vertices,
                reserved_edges=reserved_edges,
                max_horizon=max_horizon,
            )
            v_avoided += v_cnt
            e_avoided += e_cnt
            if recs is None:
                all_ok = False
                break
            records_by_agent[spec.name] = recs

        if all_ok:
            padded = pad_records_with_done(records_by_agent)
            action_log = build_action_log(padded)
            verification = verify_plan(agents, obstacles, padded)
            makespan = max(r.t for r in padded)
            wait_count = sum(1 for e in action_log if e.action == "WAIT")

            return PlanResult(
                feasible=verification.passed,
                reason=(
                    "Collision-free plan found and independently verified."
                    if verification.passed
                    else "Verification failed: " + " | ".join(verification.errors)
                ),
                priority_order=tuple(a.name for a in ordered_agents),
                records=padded,
                action_log=action_log,
                phase1_paths=phase1_paths,
                phase1_conflicts=phase1_conflicts,
                vertex_conflicts_avoided=v_avoided,
                edge_swaps_avoided=e_avoided,
                total_timesteps=makespan,
                wait_actions=wait_count,
                verification=verification,
            )

    return PlanResult(
        feasible=False,
        reason=(
            f"No valid plan found within horizon {max_horizon} timesteps. "
            "Try increasing Max Planning Horizon."
        ),
        priority_order=tuple(a.name for a in agents),
        records=[],
        action_log=[],
        phase1_paths=phase1_paths,
        phase1_conflicts=phase1_conflicts,
        vertex_conflicts_avoided=0,
        edge_swaps_avoided=0,
        total_timesteps=0,
        wait_actions=0,
        verification=None,
    )


def build_scenario(preset: str, seed: int) -> Tuple[List[AgentSpec], Set[Coord]]:
    """Create deterministic warehouse scenarios on a 10x10 grid."""
    agents = [
        AgentSpec("Agent A", start=(0, 0), pickup=(2, 7), delivery=(9, 8), color="#2563eb"),
        AgentSpec("Agent B", start=(9, 0), pickup=(7, 7), delivery=(0, 8), color="#dc2626"),
    ]
    protected_cells = (
        {a.start for a in agents}
        | {a.pickup for a in agents}
        | {a.delivery for a in agents}
    )

    if preset == "Normal":
        obstacles: Set[Coord] = {
            (3, 3), (3, 4), (4, 3),
            (6, 5), (6, 6), (5, 6),
        }
    elif preset == "Congested":
        # Narrow warehouse aisles force both agents through a tight central corridor
        # and opposite-direction column 7 traversal, triggering genuine swap/vertex conflicts.
        obstacles = {
            (0, 5), (1, 5), (2, 5), (3, 5), (6, 5), (7, 5), (8, 5), (9, 5),
            (3, 6), (5, 6), (6, 6),
            (3, 8), (4, 8), (5, 8), (6, 8),
        }
    elif preset == "Blocked Path":
        # Complete vertical wall along column 5 — intentionally unsolvable.
        obstacles = {(r, 5) for r in range(GRID_SIZE)}
    else:
        rng = random.Random(seed)
        obstacles = set()
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if (r, c) not in protected_cells and rng.random() < 0.18:
                    obstacles.add((r, c))

    # Ensure protected cells are never accidentally placed in obstacles.
    obstacles -= protected_cells
    return agents, obstacles


def inject_custom_css() -> None:
    """Apply clean custom CSS styling for KPI cards, conflict banner, and controls."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 1.6rem;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-size: 0.78rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #0f172a !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            line-height: 1.25;
        }
        .conflict-banner {
            background: #f1f5f9;
            color: #0f172a;
            border: 1px solid #94a3b8;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 9px 14px;
            margin: 8px 0 16px 0;
            font-size: 0.88rem;
            line-height: 1.5;
        }
        .conflict-banner code {
            background: #e2e8f0;
            color: #0f172a;
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 700;
            font-size: 0.82rem;
        }
        .conflict-banner strong {
            color: #0f172a;
        }
        .agent-card {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 8px 12px;
            margin-top: 8px;
            font-size: 0.86rem;
            color: #0f172a;
        }
        .agent-card code {
            background: #e2e8f0;
            color: #0f172a;
            padding: 1px 5px;
            border-radius: 4px;
            font-weight: 600;
        }
        div[data-testid="stButton"] button {
            border-radius: 8px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_grid(
    agents: List[AgentSpec],
    obstacles: Set[Coord],
    records_by_t: Dict[int, Dict[str, StepRecord]],
    t: int,
    show_trails: bool = True,
    phase1_paths: Optional[Dict[str, List[Coord]]] = None,
) -> plt.Figure:
    """Render the styled 10x10 warehouse grid, shelf shadows, trails, and agent states at timestep t."""
    fig, ax = plt.subplots(figsize=(6.4, 6.4), facecolor="#ffffff")
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(GRID_SIZE - 0.5, -0.5)
    ax.set_xticks(range(GRID_SIZE))
    ax.set_yticks(range(GRID_SIZE))
    ax.set_xlabel("Column (c)", fontsize=9.5, color="#334155", fontweight="bold", labelpad=6)
    ax.set_ylabel("Row (r)", fontsize=9.5, color="#334155", fontweight="bold", labelpad=6)
    ax.tick_params(colors="#334155", labelsize=8.5, length=3)

    # Soft alternating cell backgrounds for clear spatial readability.
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            cell_color = "#f8fafc" if (r + c) % 2 == 0 else "#f1f5f9"
            ax.add_patch(
                plt.Rectangle(
                    (c - 0.5, r - 0.5),
                    1,
                    1,
                    facecolor=cell_color,
                    edgecolor="#cbd5e1",
                    linewidth=0.7,
                    zorder=0,
                )
            )

    # Outer grid frame.
    for spine in ax.spines.values():
        spine.set_edgecolor("#64748b")
        spine.set_linewidth(1.2)

    # Static shelf obstacles with drop shadows.
    for r, c in obstacles:
        # Soft offset shadow beneath shelf.
        ax.add_patch(
            plt.Rectangle(
                (c - 0.42, r - 0.41),
                0.92,
                0.92,
                facecolor="#0f172a",
                alpha=0.18,
                edgecolor="none",
                zorder=2,
            )
        )
        # Main shelf tile.
        ax.add_patch(
            plt.Rectangle(
                (c - 0.48, r - 0.48),
                0.96,
                0.96,
                facecolor="#334155",
                edgecolor="#1e293b",
                hatch="//",
                linewidth=0.8,
                zorder=3,
            )
        )
        # Subtle top edge highlight for depth.
        ax.plot(
            [c - 0.46, c + 0.46],
            [r - 0.46, r - 0.46],
            color="#64748b",
            linewidth=1.0,
            alpha=0.7,
            zorder=3,
        )

    # Optional faint Phase 1 A* guide paths.
    if show_trails and phase1_paths:
        for agent in agents:
            path = phase1_paths.get(agent.name)
            if path:
                xs = [p[1] for p in path]
                ys = [p[0] for p in path]
                ax.plot(
                    xs,
                    ys,
                    linestyle=":",
                    linewidth=1.3,
                    color=agent.color,
                    alpha=0.25,
                    zorder=1,
                )

    # Dashed executed path trails up to the active timestep t.
    if t > 0 and records_by_t:
        for idx, agent in enumerate(agents):
            offset = -0.06 if idx == 0 else 0.06
            trail_xs: List[float] = []
            trail_ys: List[float] = []
            for step_t in range(0, t + 1):
                rec = records_by_t.get(step_t, {}).get(agent.name)
                if rec is not None:
                    trail_xs.append(rec.pos[1] + offset)
                    trail_ys.append(rec.pos[0] + offset)
            if len(trail_xs) >= 2:
                ax.plot(
                    trail_xs,
                    trail_ys,
                    linestyle="--",
                    linewidth=2.3,
                    color=agent.color,
                    alpha=0.82,
                    zorder=4,
                )
                ax.scatter(
                    trail_xs[:-1],
                    trail_ys[:-1],
                    s=20,
                    color=agent.color,
                    alpha=0.55,
                    zorder=4,
                )

    # Start, Pickup, and Delivery markers with distinct readable labels.
    for agent in agents:
        sr, sc = agent.start
        pr, pc = agent.pickup
        dr, dc = agent.delivery
        tag = agent.name[-1]

        ax.scatter(
            sc, sr, marker="o", s=160, facecolors="#ffffff",
            edgecolors=agent.color, linewidths=1.5, linestyles=":", zorder=4
        )
        ax.scatter(
            pc, pr, marker="s", s=340, facecolors="#fef9c3",
            edgecolors=agent.color, linewidths=2.2, zorder=4
        )
        ax.text(
            pc, pr, f"{tag}P",
            ha="center", va="center", fontsize=7.8, color="#0f172a",
            fontweight="bold", zorder=5
        )
        ax.scatter(
            dc, dr, marker="^", s=390, facecolors="#dcfce7",
            edgecolors=agent.color, linewidths=2.2, zorder=4
        )
        ax.text(
            dc, dr + 0.08, f"{tag}D",
            ha="center", va="center", fontsize=7.2, color="#0f172a",
            fontweight="bold", zorder=5
        )

    # Agent positions and carrying-state indicator at timestep t.
    step_map = records_by_t.get(t, {})
    for agent in agents:
        rec = step_map.get(agent.name)
        if rec is None:
            r, c = agent.start
            carrying = False
            label = agent.name[-1]
        else:
            r, c = rec.pos
            carrying = rec.carrying
            label = f"{agent.name[-1]}*" if carrying else agent.name[-1]

        # Subtle drop shadow under active agent badge.
        ax.scatter(
            c + 0.04, r + 0.05, s=470, color="#0f172a",
            alpha=0.2, edgecolors="none", zorder=5
        )
        ring_color = "#16a34a" if carrying else "#0f172a"
        ax.scatter(
            c, r, s=490, color=agent.color,
            edgecolors=ring_color, linewidths=3.2 if carrying else 2.0, zorder=6
        )
        if carrying:
            ax.add_patch(
                plt.Rectangle(
                    (c + 0.14, r - 0.37), 0.25, 0.25,
                    facecolor="#f59e0b", edgecolor="#0f172a",
                    linewidth=0.9, zorder=8
                )
            )
        ax.text(
            c, r, label,
            ha="center", va="center", color="white",
            fontsize=9.5, fontweight="bold", zorder=7
        )

    legend_handles = [
        mpatches.Patch(facecolor="#334155", edgecolor="#1e293b", hatch="//", label="Shelf Obstacle"),
        mpatches.Patch(facecolor="#fef9c3", edgecolor="#0f172a", label="Pickup (AP / BP)"),
        mpatches.Patch(facecolor="#dcfce7", edgecolor="#0f172a", label="Delivery (AD / BD)"),
        mpatches.Patch(facecolor="#f59e0b", edgecolor="#0f172a", label="Carrying Cargo (*)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=8.5,
    )
    ax.set_title(
        f"10x10 Warehouse Grid — Timestep t = {t}",
        fontweight="bold",
        fontsize=11.5,
        color="#0f172a",
        pad=10,
    )
    plt.tight_layout()
    return fig


def main() -> None:
    """Streamlit entry point."""
    st.set_page_config(
        page_title="Exp 8: Autonomous Delivery Planner",
        layout="wide",
    )
    inject_custom_css()
    st.title("Experiment 8: Multi-Agent Autonomous Delivery Planner")
    st.caption(
        "Automated Planning & Goal-Based Problem Solving — "
        "Two-phase A* + time-expanded reservation scheduling with vertex & edge/swap collision avoidance."
    )

    if "preset" not in st.session_state:
        st.session_state["preset"] = "Normal"
    if "seed" not in st.session_state:
        st.session_state["seed"] = 42
    if "timestep" not in st.session_state:
        st.session_state["timestep"] = 0

    with st.sidebar:
        st.header("Scenario Controls")
        preset_options = ["Normal", "Congested", "Blocked Path", "Random"]
        preset = st.selectbox(
            "Preset",
            options=preset_options,
            index=preset_options.index(st.session_state["preset"]),
        )
        if preset != st.session_state["preset"]:
            st.session_state["timestep"] = 0
        st.session_state["preset"] = preset

        seed = st.number_input(
            "Seed (deterministic)",
            min_value=0,
            max_value=99999,
            value=int(st.session_state["seed"]),
            step=1,
        )
        if int(seed) != st.session_state["seed"]:
            st.session_state["timestep"] = 0
        st.session_state["seed"] = int(seed)

        if st.button("Randomize Layout", use_container_width=True):
            rng = random.Random(st.session_state["seed"] + 1)
            st.session_state["seed"] = rng.randint(0, 99999)
            st.session_state["preset"] = "Random"
            st.session_state["timestep"] = 0
            st.rerun()

        max_horizon = st.slider(
            "Max Planning Horizon",
            min_value=20,
            max_value=120,
            value=60,
            step=5,
        )
        show_trails = st.checkbox("Show Phase 1 A* guide paths", value=True)

        st.divider()
        st.subheader("Action Vocabulary")
        st.code("\n".join(ACTION_VOCABULARY), language="text")

    agents, obstacles = build_scenario(st.session_state["preset"], st.session_state["seed"])
    result = plan_warehouse(agents, obstacles, max_horizon=max_horizon)

    total_conflicts_prevented = (
        result.vertex_conflicts_avoided + result.edge_swaps_avoided
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Timesteps", result.total_timesteps if result.feasible else "N/A")
    c2.metric("WAIT Actions", result.wait_actions if result.feasible else "N/A")
    c3.metric("Conflicts Prevented", total_conflicts_prevented)
    c4.metric("Plan Status", "FEASIBLE" if result.feasible else "INFEASIBLE")

    st.markdown(
        f'<div class="conflict-banner">'
        f"<strong>Conflict Breakdown</strong> &nbsp;|&nbsp; "
        f"<code>vertex_conflicts_avoided</code>: <strong>{result.vertex_conflicts_avoided}</strong> &nbsp;|&nbsp; "
        f"<code>edge_swaps_avoided</code>: <strong>{result.edge_swaps_avoided}</strong> &nbsp;|&nbsp; "
        f"Phase 1 raw conflicts detected: <strong>{len(result.phase1_conflicts)}</strong> &nbsp;|&nbsp; "
        f"Priority order: <strong>{' &rarr; '.join(result.priority_order)}</strong>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if not result.feasible:
        st.error(f"No valid plan found. {result.reason}")
        fig = render_grid(
            agents=agents,
            obstacles=obstacles,
            records_by_t={},
            t=0,
            show_trails=show_trails,
            phase1_paths=result.phase1_paths,
        )
        st.pyplot(fig, clear_figure=True)
        return

    max_t = result.total_timesteps
    if st.session_state["timestep"] > max_t:
        st.session_state["timestep"] = max_t

    def _step_prev() -> None:
        st.session_state["timestep"] = max(0, st.session_state["timestep"] - 1)

    def _step_next() -> None:
        st.session_state["timestep"] = min(max_t, st.session_state["timestep"] + 1)

    def _step_reset() -> None:
        st.session_state["timestep"] = 0

    records_by_t: Dict[int, Dict[str, StepRecord]] = {}
    for rec in result.records:
        records_by_t.setdefault(rec.t, {})[rec.agent] = rec

    left, right = st.columns([1.15, 1.0])
    with left:
        s_col, b1, b2, b3 = st.columns([2.2, 0.75, 0.75, 0.75])
        with s_col:
            t_selected = st.slider(
                "Timestep (t)",
                min_value=0,
                max_value=max_t,
                key="timestep",
            )
        with b1:
            st.write("")
            st.button(
                "◀ Prev",
                on_click=_step_prev,
                disabled=(t_selected <= 0),
                use_container_width=True,
            )
        with b2:
            st.write("")
            st.button(
                "Next ▶",
                on_click=_step_next,
                disabled=(t_selected >= max_t),
                use_container_width=True,
            )
        with b3:
            st.write("")
            st.button(
                "↺ Reset",
                on_click=_step_reset,
                disabled=(t_selected == 0),
                use_container_width=True,
            )

        fig = render_grid(
            agents=agents,
            obstacles=obstacles,
            records_by_t=records_by_t,
            t=t_selected,
            show_trails=show_trails,
            phase1_paths=result.phase1_paths,
        )
        st.pyplot(fig, clear_figure=True)

        step_status = records_by_t.get(t_selected, {})
        cols = st.columns(len(agents))
        for col, agent in zip(cols, agents):
            rec = step_status.get(agent.name)
            if rec is not None:
                state_label = "Carrying Cargo" if rec.carrying else (
                    "Delivered" if rec.phase == PHASE_COMPLETED else "Empty"
                )
                last_act = rec.action if rec.action is not None else "INITIAL"
                col.markdown(
                    f'<div class="agent-card" style="border-left: 4px solid {agent.color};">'
                    f"<strong>{agent.name}</strong> @ <code>{rec.pos}</code><br>"
                    f"State: <code>{state_label}</code> &nbsp;|&nbsp; Action: <code>{last_act}</code>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    with right:
        st.subheader("Action Plan Table")
        df = pd.DataFrame(
            [
                {
                    "t": e.timestep,
                    "agent": e.agent,
                    "from": str(e.from_pos),
                    "to": str(e.to_pos),
                    "action": e.action,
                    "carrying": e.carrying_after,
                }
                for e in result.action_log
            ]
        )

        def _highlight_active_timestep(row: pd.Series) -> List[str]:
            if row["t"] == t_selected:
                return [
                    "background-color: #dbeafe; color: #1e3a8a; font-weight: 700;"
                ] * len(row)
            return [""] * len(row)

        styled_df = df.style.apply(_highlight_active_timestep, axis=1)
        st.dataframe(styled_df, use_container_width=True, height=360, hide_index=True)
        st.download_button(
            "Export Action Plan CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=(
                f"warehouse_plan_{st.session_state['preset'].lower().replace(' ', '_')}"
                f"_seed{st.session_state['seed']}.csv"
            ),
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Viva Proof Audit — Phase 1 Conflicts & Independent Verification"):
        st.markdown("**Phase 1 Unconstrained A* Conflict Audit**")
        if result.phase1_conflicts:
            conflict_df = pd.DataFrame(
                [
                    {
                        "type": c.kind,
                        "timestep": c.timestep,
                        "agents": f"{c.agent_a} vs {c.agent_b}",
                        "detail": c.detail,
                    }
                    for c in result.phase1_conflicts
                ]
            )
            st.dataframe(conflict_df, use_container_width=True)
        else:
            st.success("Zero conflicts between unconstrained Phase 1 A* trajectories.")

        st.markdown("**Independent Post-Plan Safety Verification**")
        v = result.verification
        if v is not None and v.passed:
            st.success(
                f"PASS — Vertex Collisions: {v.vertex_collisions} | "
                f"Edge Swaps: {v.edge_swaps} | "
                f"Obstacle Hits: {v.obstacle_hits} | "
                f"Out of Bounds: {v.out_of_bounds} | "
                f"Invalid Actions: {v.invalid_actions} | "
                f"PICK-before-DELIVER: {v.task_order_ok}"
            )
        elif v is not None:
            st.error("FAIL — " + " | ".join(v.errors))


if __name__ == "__main__":
    main()
