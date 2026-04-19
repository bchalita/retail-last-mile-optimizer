# Retail Last-Mile Optimizer

Two-level optimization pipeline for ship-from-store last-mile delivery.

---

## Problem

Multi-store retailers offering same-day and next-day delivery face structural route inefficiency. When each order is dispatched individually, delivery costs are high, vehicle utilization is low, and time-window violations are frequent. The challenge is to batch and route orders across multiple stores and carrier contracts while respecting real-world constraints: heterogeneous vehicles, stepped carrier tariffs, time windows, capacity limits, and operating hours.

## Solution

A two-level pipeline that separates fast operational decisions from exact route optimization:

**Level 1 -- Heuristic Layer (real-time)**
- Smart store assignment via multi-criteria scoring (distance, queue load, deadline pressure)
- Time-based batching with rolling carrier utilization constraints to balance load across carriers and vehicle types (MOTO/CARRO)
- Congestion-aware feasibility checks with hour-specific travel-time multipliers

**Level 2 -- MIP / Exact Layer (per-batch)**
- Each batch is solved as an Open VRPTW (Vehicle Routing Problem with Time Windows) via JuMP + Gurobi
- Objective: minimize arc travel cost + lateness penalties
- Constraints: vehicle capacity, time windows with soft buffers, max stops per route, operating hours, route duration caps

**Tariff Engine**
- Parses real-world stepped carrier tariff schedules (distance bands, weight tiers, per-km surcharges)
- Decomposes non-linear tariffs into MIP-compatible fixed + variable cost components: `cost = f_fixed + rate_per_km * D_route`
- This decomposition gives the MIP a consolidation incentive (fewer routes = fewer fixed charges) while preserving marginal distance sensitivity

## Results

30-day backtest, 15K+ orders, 10 stores:

| Metric | Baseline | Optimized | Change |
|--------|----------|-----------|--------|
| Cost per order | -- | -- | **-38.3%** |
| Total routes | -- | -- | **-49.1%** |
| On-time delivery | 79.7% | 90.9% | **+11.2 pp** |
| Average delay | -- | -- | **-34.4%** |

## Tech Stack

- **Julia** -- JuMP + Gurobi for MIP formulation and solving
- **Python** -- Data preprocessing, geocoding, order enrichment
- **Google Maps Distance Matrix API** -- Real driving distances and travel times

## Files

| File | Description |
|------|-------------|
| `pipeline.jl` | Main optimization pipeline: heuristic layer (store assignment, batching, dispatch) + MIP layer (Open VRPTW per batch) |
| `tariff_engine.jl` | Tariff rule loader and cost engine; decomposes stepped carrier tariffs into MIP-compatible fixed + variable components |
| `parameters.md` | Full parameter reference with tuning guidelines |
| `presentation_pt.html` | Interactive results presentation (Portuguese) |

## Related

Part of the [Op-Era](https://github.com/bchalita/op-era) optimization deployment platform.

## License

[MIT](LICENSE)
