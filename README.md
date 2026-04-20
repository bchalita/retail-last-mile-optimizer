# Retail Last-Mile Optimizer

Two-level optimization pipeline for ship-from-store last-mile delivery. Built in Julia (JuMP + Gurobi) with a Python preprocessing layer. Backtested on 15,000+ real orders across 10 stores over 30 days, using real driving distances from Google Maps.

---

## Pipeline Architecture

```mermaid
flowchart TB
    subgraph L1["Level 1 -- Heuristic Layer (real-time)"]
        direction TB
        A[Incoming Orders] --> B["Store Assignment<br/><i>multi-criteria scoring</i>"]
        B --> C["Per-Store Queue<br/>accumulation"]
        C --> D{"Batch Trigger?<br/><i>size / wait / slack / schedule</i>"}
        D -- No --> C
        D -- Yes --> E["Batch Formation<br/><i>insertion + geographic clustering</i>"]
    end

    subgraph L2["Level 2 -- Exact Layer (per-batch)"]
        direction TB
        F["Open VRPTW<br/><i>JuMP + Gurobi MIP</i>"] --> G["Optimized Routes<br/><i>carrier, vehicle, sequence, timing</i>"]
    end

    subgraph TE["Tariff Engine"]
        direction TB
        H["Stepped Carrier Tariffs<br/><i>distance bands, weight tiers,<br/>per-km surcharges</i>"] --> I["Decomposition<br/><i>cost = f_fixed + rate_per_km * D</i>"]
    end

    E --> F
    I --> F

    style L1 fill:#1a1a2e,stroke:#e0e0e0,color:#e0e0e0
    style L2 fill:#16213e,stroke:#e0e0e0,color:#e0e0e0
    style TE fill:#0f3460,stroke:#e0e0e0,color:#e0e0e0
```

The pipeline separates fast, real-time decisions (which store? when to batch?) from computationally expensive exact optimization (which routes, in what order, on which carrier?). The tariff engine bridges the two by linearizing non-linear carrier pricing into MIP-compatible cost components.

---

## Store Assignment (Level 1)

Each incoming order is assigned to one of the K nearest eligible stores using a multi-criteria scoring function. For each candidate store `s` and order `o`, we compute:

```
score(o, s) = alpha * d_norm(o, s) + beta * q_norm(s) + gamma * w_norm(o, s)
```

where:

| Term | Meaning |
|------|---------|
| `d_norm(o, s)` | Normalized Haversine distance from store to delivery address |
| `q_norm(s)` | Normalized current queue load at the store (orders awaiting dispatch) |
| `w_norm(o, s)` | Normalized waiting pressure -- how soon orders at this store need to leave |

All components are min-max normalized across the K candidates before weighting. The order is assigned to the store with the lowest score, with ties broken by raw distance. This balances geographic proximity against queue congestion and deadline urgency, preventing any single store from becoming a bottleneck.

Parameters: `alpha = 1.0`, `beta = 0.5`, `gamma = 3.0`, `K = 3`, `D_max = 15 km`.

---

## Batching Policy (Level 1)

Orders accumulate in per-store queues and are dispatched as batches when any of the following triggers fire:

| Trigger | Condition |
|---------|-----------|
| Slack trigger | Minimum time slack across queued orders drops below threshold |
| Size trigger | Queue reaches `N_max` orders (6 rush hour, 10 off-peak) |
| Wait trigger | Oldest order has waited more than `DISPATCH_MAX_WAIT` minutes |
| Scheduled | Periodic check at `BATCH_WINDOW` intervals (5 min rush, 10 min off-peak) |

Batches are formed using insertion-based geographic clustering: orders are sorted by deadline, then greedily inserted into route seeds within a `BATCH_GEO_RADIUS_KM` radius, subject to capacity, time window feasibility (with congestion-adjusted travel times), and a maximum batch time span.

**Rolling carrier utilization constraints** operate across the pipeline:
- No single carrier exceeds `CARRIER_CAP_PCT` (45%) of the last N assignments
- MOTO vehicle share is maintained above `MOTO_FLOOR_PCT` (60%) when feasible, with a cost bonus applied in the MIP to incentivize MOTO selection when share is low

---

## MIP Formulation (Level 2)

Each batch is solved as an **Open Vehicle Routing Problem with Time Windows (OVRPTW)** -- vehicles depart from the store and end at the last customer (no return to depot). The formulation is a carrier- and vehicle-aware arc-flow model with MTZ subtour elimination.

### Sets and Indices

| Symbol | Definition |
|--------|------------|
| O | Set of orders in the batch |
| R | Set of candidate routes (indexed r) |
| V | Node set: {depot "0"} ∪ O ∪ {"sink"} |
| E | Arc set: feasible (u, v) pairs in V |
| C | Set of available carriers |
| VT | Vehicle types: {MOTO, CARRO} |

### Decision Variables

| Variable | Domain | Meaning |
|----------|--------|---------|
| x_r(u,v) | {0, 1} | 1 if route r traverses arc (u, v) |
| y_ri | {0, 1} | 1 if order i is assigned to route r |
| z_r | {0, 1} | 1 if route r is active |
| T_ri | R+ | Arrival time at order i on route r |
| D_r | R+ | Dispatch time of route r |
| L_ri | R+ | Lateness of order i on route r (soft) |
| U_ri | Z+ | MTZ position variable for subtour elimination |
| v_carrier(c,r) | {0, 1} | 1 if route r uses carrier c |
| v_moto_r, v_carro_r | {0, 1} | Vehicle type selection for route r |

### Objective Function

```
min   Σ_{r,c,vt} [ f_fixed(c,vt) * v_carrier_vt(c,vt,r) ]        -- route activation cost
    + Σ_{r,(u,v),c,vt} [ rate_per_km(c,vt) * d(u,v) * w(r,u,v,c,vt) ]  -- variable distance cost
    + Σ_r [ cost_c3(r) ]                                          -- carrier 3 weight-tier cost
    + pi * Σ_{r,i} [ L_ri / 60 ]                                  -- lateness penalty (per minute)
    - bonus * Σ_{r,i} [ y_moto(r,i) ]                             -- MOTO incentive (when below floor)
```

The first two terms encode the tariff decomposition (see below). The linearization variable `w(r,u,v,c,vt) = x_r(u,v) AND v_carrier_vt(c,vt,r)` is introduced via standard McCormick constraints to keep the model linear.

### Key Constraints

**(COV) Coverage.** Every order is served exactly once:

```
Σ_r  y_ri = 1      for all i in O
```

**(FLOW) Network flow.** Route structure -- depot to sink, flow conservation at customer nodes:

```
Σ_v  x_r("0", v)  = z_r       for all r
Σ_u  x_r(u, "sink") = z_r     for all r
Σ_u  x_r(u, i) = y_ri         for all r, i
Σ_v  x_r(i, v) = y_ri         for all r, i
```

**(CAP) Capacity and stops:**

```
Σ_i  w_i * y_ri  <=  Q(c, vt)     for all r    (weight capacity)
Σ_i  y_ri        <=  H * z_r      for all r    (max stops per route)
```

**(TW) Time windows with soft lateness:**

```
T_ri  >=  a_i * y_ri                           (earliest arrival)
L_ri  >=  T_ri - b_i                           (lateness = max(0, arrival - deadline))
```

**(TIME) Temporal precedence (Big-M):**

```
T_rv  >=  T_ru + s_u + t(u,v) - M(1 - x_r(u,v))     for all r, (u,v) in E
```

**(MTZ) Subtour elimination:**

```
U_ri - U_rj + H * x_r(i,j)  <=  H - 1       for all r, i, j in O
1 <= U_ri <= H                                 when y_ri = 1
```

**(CT) Carrier and vehicle selection:**

```
Σ_c  v_carrier(c, r) = z_r        (one carrier per active route)
v_moto_r + v_carro_r = z_r        (one vehicle type per active route)
```

**(OP) Operating hours:**

```
T_ri in [09:00, 22:00]    (hard constraint, per order delivery day)
D_r  in [09:00, 22:00]    (dispatch within operating window)
```

**(RMAX) Route limit:**

```
Σ_r  z_r  <=  MAX_ROUTES_PER_BATCH
```

**(ROLLING) Carrier cap enforcement: carriers at or above 45% utilization in the rolling window are excluded from the batch.*

Solver: Gurobi with configurable time limit, MIP gap tolerance, and thread count.

---

## Tariff Decomposition

Real-world carrier pricing is non-linear: stepped distance bands, weight tiers, per-km surcharges, and flat per-dispatch charges. This cannot enter a MIP directly.

The tariff engine decomposes each carrier-modal combination's pricing schedule into two components:

```
real_cost = stepped_tariff(distance, weight, n_orders)

              decomposed to

cost_approx = f_fixed + rate_per_km * D_route
```

| Component | Source |
|-----------|--------|
| `f_fixed` | Minimum dispatch charge -- lowest-band freight cost (the price of sending a vehicle at all) |
| `rate_per_km` | Marginal distance cost -- derived from explicit per-km surcharges in the tariff, or regressed across band midpoints when no explicit surcharge exists |

This decomposition gives the MIP a **consolidation incentive**: each active route incurs `f_fixed`, so fewer routes means fewer fixed charges. The `rate_per_km` term preserves sensitivity to actual driving distance, preventing the solver from creating absurdly long routes to avoid activation costs.

For Carrier 3 (weight-tier pricing), costs are modeled at the route level using binary weight-tier selection variables, keeping full fidelity to the tariff schedule.

---

## Results

30-day backtest over 15,000+ orders across 10 stores:

| Metric | Baseline | Optimized | Change |
|--------|----------|-----------|--------|
| Cost per order | -- | -- | -38.3% |
| Total routes | -- | -- | -49.1% |
| On-time delivery | 79.7% | 90.9% | +11.2 pp |
| Average delay | -- | -- | -34.4% |

Absolute values redacted for client confidentiality. All metrics computed over a 30-day operational period with real distance matrices (Google Maps Distance Matrix API). Baseline: each order shipped as a single direct dispatch from its nearest store (1 order = 1 route, no consolidation).

See the [interactive results presentation](presentation_en.html) for detailed charts and methodology.

---

## Computational Performance

### Solver Configuration

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Time limit | 15 s/batch | Sufficient for small instances; hard-caps worst-case runtime |
| MIP gap tolerance | 5% | Batches are small enough that 5% gap translates to pennies per route |
| Threads | auto | Let Gurobi decide based on available cores |

### Instance Decomposition

A monolithic MIP over 15,000 orders would be intractable. The two-level architecture reduces each exact optimization to a small, bounded instance:

| Dimension | Bound | Effect |
|-----------|-------|--------|
| Max stops per route | 3 | Limits arc variables to O(H² × R) per batch |
| Max routes per batch | 3 | Caps total binary variables |
| Batch geo-radius | 5 km | Pre-filters arcs — only geographically proximate orders share a batch |

Typical batch size: 3-7 orders, 2-3 routes. At this scale, Gurobi finds optimal or near-optimal solutions well within the 15s time limit. The practical gap is 0-2% on most batches — the 5% tolerance is a safety bound, not typical.

### 30-Day Scalability

| Metric | Value |
|--------|-------|
| Total batches formed | 7,408 |
| Batches solved to feasibility | 4,640 (62.6%) |
| Infeasible batches | 2,768 (37.4%) |
| Infeasibility cause (91%) | Multi-day time windows — orders deferred to next rolling window (expected behavior) |
| Average solve time | < 15s (most batches solve in < 5s) |

Infeasibility is not a solver failure — it's a feature of rolling-basis scheduling. Orders with time windows spanning 2+ days (mean: 41.6h) are intentionally deferred until their delivery day approaches, at which point the batch becomes feasible. Only 2.5% of infeasibilities stem from true constraint conflicts (route duration exceeding caps).

### Why Two-Level Decomposition

The alternative — a single daily VRP over all orders — faces two problems:

1. **Scale.** A full-day instance with 500+ orders, 4 carriers, 2 vehicle types, and stepped tariffs produces ~250K binary variables. Gurobi can solve this, but not within the real-time constraint (orders arrive continuously and need assignment within minutes).

2. **Tariff nonlinearity.** Carrier pricing uses distance bands and weight tiers that don't linearize cleanly at full scale. Per-batch decomposition keeps instances small enough that the McCormick linearization of `x_r(u,v) AND v_carrier(c,r)` adds only O(|E| × |C|) auxiliary variables — manageable at batch size but explosive at daily scale.

The heuristic layer handles the combinatorial explosion (which store, when to dispatch) with fast scoring and queueing. The exact layer handles the hard optimization (which carrier, which sequence, what timing) on bounded instances where optimality guarantees are meaningful.

---

## Tech Stack

- **Julia** -- JuMP + Gurobi for MIP formulation and solving
- **Python** -- Data preprocessing, geocoding, order enrichment
- **Google Maps Distance Matrix API** -- Real driving distances and travel times
- **Gurobi** -- Commercial MIP solver (academic license)

---

## Files

| File | Description |
|------|-------------|
| `pipeline.jl` | Main pipeline: heuristic layer (store assignment, batching, dispatch) + MIP layer (Open VRPTW per batch) |
| `tariff_engine.jl` | Tariff rule loader and cost engine; decomposes stepped carrier tariffs into MIP-compatible fixed + variable components |
| `parameters.md` | Full [parameter reference](parameters.md) with tuning guidelines |
| `presentation_en.html` | [Interactive results presentation](presentation_en.html) with charts and methodology (English) |
| `presentation_pt.html` | Interactive results presentation (Portuguese) |

---

## Related

Part of the [Op-Era](https://github.com/bchalita/op-era) optimization deployment platform.

## License

[MIT](LICENSE)
