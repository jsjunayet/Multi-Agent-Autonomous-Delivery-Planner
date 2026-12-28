# Experiment 8: Multi-Agent Autonomous Delivery Planner

A clean, deterministic, viva-ready AI Lab project in **Python + Streamlit** for **Experiment 8: Automated Planning and Goal-Based Problem Solving**.

## Overview

Two autonomous delivery agents (**Agent A** and **Agent B**) operate inside a deterministic **10×10 2D warehouse grid** containing static shelf obstacles. Each agent must navigate from its start cell to its distinct **Pickup** cell, pick up its parcel, navigate to its distinct **Delivery** cell, and complete delivery — **without vertex collisions or edge/swap collisions**.

## Features

- **Deterministic Reproducibility**: Fixed `Seed` control and preset layouts (`Normal`, `Congested`, `Blocked Path`, `Random`) plus a `Randomize Layout` button.
- **Honest Failure Handling**: Explicit validation checks that starts, pickups, deliveries, and obstacles never overlap. If obstacles or the bounded horizon prevent a solution (e.g., `Blocked Path`), the planner explicitly reports **"No valid plan found"** instead of faking a path.
- **Two-Phase Automated Planner**:
  - **Phase 1**: Single-agent A* search (admissible Manhattan heuristic) for `start → pickup` and `pickup → delivery`, plus a baseline conflict audit.
  - **Phase 2**: Time-expanded A* scheduling across discrete timesteps `t = 0, 1, 2, ...` with vertex and edge/swap reservation tables.
- **Independent Post-Plan Safety Verifier**: Audits the final multi-agent plan for zero vertex collisions, zero edge swaps, zero obstacle hits, valid action vocabulary, and strict `PICK`-before-`DELIVER` ordering.
- **Viva Proof Artifacts**: KPI cards (`Total Timesteps`, `WAIT Actions`, `Conflicts Prevented`, `Plan Status`), exact conflict breakdown (`vertex_conflicts_avoided`, `edge_swaps_avoided`), interactive step slider, Matplotlib 2D grid renderer showing carrying vs empty state, action table, and CSV export.

## Architecture

```text
Scenario (Preset + Seed)
        │
        ▼
validate_scenario()  ──► Rejects out-of-bounds / overlapping entities
        │
        ▼
Phase 1: astar_path() (Manhattan heuristic)
        │  ├─ Unconstrained trajectories (start → pickup → delivery)
        │  └─ Baseline conflict audit (detect_conflicts)
        ▼
Phase 2: schedule_agent_time_expanded()
        │  ├─ Vertex reservation table: (pos, t)
        │  ├─ Edge/swap reservation table: (u → v, t) blocks (v → u, t)
        │  └─ Priority fallback: (A, B) then (B, A)
        ▼
verify_plan()  ──► Independent safety & invariant check
        │
        ▼
Streamlit UI (KPIs, Grid Plot, Action Table, CSV Export, Audit Panel)
```

## Planning Formulation

- **State Space**: `(pos, phase, t)` where:
  - `pos = (r, c) ∈ {0, ..., 9}²`
  - `phase ∈ {0: TO_PICKUP, 1: TO_DELIVERY, 2: COMPLETED}`
  - `t ∈ {0, 1, ..., max_horizon}`
- **Action Vocabulary** (strictly enforced in logs and CSV export):
  - `MOVE_UP`, `MOVE_DOWN`, `MOVE_LEFT`, `MOVE_RIGHT`
  - `WAIT` (stationary yield to avoid a conflict)
  - `PICK` (valid at agent's pickup cell in phase 0; sets `carrying = True`)
  - `DELIVER` (valid at agent's delivery cell in phase 1; sets `carrying = False`)
  - `DONE` (holds parked at delivery cell after completion)
- **Heuristic**:
  - Phase 0: `h(pos) = manhattan(pos, pickup) + manhattan(pickup, delivery) + 2`
  - Phase 1: `h(pos) = manhattan(pos, delivery) + 1`
  - Phase 2: `h(pos) = 0`
- **Collision Constraints** (for all agents `a ≠ b` and all `t`):
  - **Vertex Collision**: `pos(a, t) ≠ pos(b, t)`
  - **Edge/Swap Collision**: not (`pos(a, t-1) == pos(b, t)` and `pos(a, t) == pos(b, t-1)`)

## Presets

| Preset | Purpose |
| --- | --- |
| `Normal` | Standard sparse shelf layout demonstrating clean multi-agent delivery. |
| `Congested` | Narrow corridor aisles forcing opposing paths and real conflict resolution. |
| `Blocked Path` | Complete wall along column 5 — intentionally unsolvable to prove honest failure handling. |
| `Random` | Seeded random obstacle layout (~18% density) with full reachability and overlap checks. |

## Known Limitations

- **Prioritized Planning Completeness**: Sequential reservation-table planning (trying `(A, B)` then `(B, A)`) is fast and deterministic, but unlike full Conflict-Based Search (CBS), it is not guaranteed to find a solution for every theoretically solvable multi-agent instance.
- **Discrete Synchronous Grid**: Agents move one cell per discrete timestep with uniform step cost (a slight `0.05` tie-break penalty on `WAIT` favors purposeful movement).
- **Static Environment**: Obstacles do not move or appear mid-execution; planning is offline before execution begins.
- **Bounded Horizon**: Schedules exceeding `max_horizon` report infeasible until the horizon slider is increased.

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```
