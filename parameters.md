# Pipeline Parameters Reference

All tunable parameters live in **`pipeline.jl`**. This document lists their roles and descriptions.

---

## Vehicle Constraints

| Parameter | Description |
|-----------|-------------|
| `Q_MOTO` | MOTO capacity (kg) |
| `Q_CARRO_STD` | CARRO capacity, standard (kg) |
| `Q_CARRO_*` | CARRO capacity, carrier-specific overrides (kg) |
| `H_GLOBAL` | Maximum stops per route (off-peak) |
| `H_HOUR5` | Maximum stops per route (rush hour) |

---

## Rolling Utilization (Carrier / MOTO)

| Parameter | Description |
|-----------|-------------|
| `ROLLING_WINDOW_SIZE` | Last N orders used to compute carrier/MOTO share |
| `CARRIER_CAP_PCT` | No single carrier exceeds this share of assignments in window (hard cap) |
| `MOTO_FLOOR_PCT` | MOTO share floor when feasible (soft objective) |
| `MOTO_BONUS_WHEN_BELOW_FLOOR` | Cost discount per route to prefer MOTO when below floor |
| `HOUR5` | Rush-hour definition (hour indices) for stricter batching and limits |

---

## Travel and Cost Parameters

| Parameter | Description |
|-----------|-------------|
| `SPEED_KMH` | Average vehicle speed (km/h) |
| `COST_PER_KM` | Cost per km if tariff engine disabled |
| `pi` | Lateness penalty per minute |

---

## Service Times (seconds)

| Parameter | Description |
|-----------|-------------|
| `SERVICE_TIME_SEC` | Default service time |
| `SERVICE_TIME_MOTO_SEC` | MOTO service time |
| `SERVICE_TIME_CARRO_SEC` | CARRO service time |
| `SERVICE_TIME_HEAVY_BONUS_SEC` | Extra time for heavy orders |

---

## Batching Parameters

| Parameter | Description |
|-----------|-------------|
| `BATCH_WINDOW_MIN_HOUR5` | Batch window (minutes) -- rush hour |
| `BATCH_WINDOW_MIN_OTHER` | Batch window (minutes) -- off-peak |
| `DISPATCH_MAX_WAIT_MIN` | Max wait before dispatch (minutes) |
| `N_MAX_S_OFFPEAK` | Max queue size before dispatch (off-peak) |
| `N_MAX_S_HOUR5` | Max queue size before dispatch (rush hour) |
| `DISPATCH_MIN_SLACK_MIN_OFFPEAK` | Min slack for dispatch (off-peak, minutes) |
| `DISPATCH_MIN_SLACK_MIN_HOUR5` | Min slack for dispatch (rush hour, minutes) |
| `MAX_ROUTES_PER_BATCH` | Max routes per batch |

---

## Route Time Caps (minutes)

| Parameter | Description |
|-----------|-------------|
| `ROUTE_TIME_CAP_MIN_HOUR5` | Max route time -- rush hour |
| `ROUTE_TIME_CAP_MIN_OTHER` | Max route time -- off-peak |
| `ROUTE_TIME_CAP_MIN_2PLUS` | Max route time -- 2+ day orders |

---

## Buffer Allowances (minutes)

Soft time windows: orders may be delivered after promised end within these buffers.

| Parameter | Description |
|-----------|-------------|
| `BUFFER_ALLOW_MIN_SAMEDAY` | Same-day orders |
| `BUFFER_ALLOW_MIN_NEXTDAY` | Next-day orders |
| `BUFFER_ALLOW_MIN_2PLUS` | 2+ day orders |

---

## Store Assignment Parameters

| Parameter | Description |
|-----------|-------------|
| `D_MAX_KM` | Max distance store-to-order (km) |
| `GUARDRAIL_PCT` | Guardrail for feasibility |
| `K_NEAREST` | Nearest stores to consider |
| `alpha` | Weight: distance in scoring function |
| `beta` | Weight: queue load in scoring function |
| `gamma` | Weight: waiting pressure in scoring function |

---

## Operating Hours

| Parameter | Description |
|-----------|-------------|
| `OPERATING_HOUR_START` | Start hour (e.g., 9) |
| `OPERATING_HOUR_END` | End hour (e.g., 22) |

---

## Peak Hours and Congestion

- **PEAK_HOURS**: Hour indices treated as peak
- **CONGESTION_FACTORS** (route planning): hour-specific travel-time multipliers
- **CONGESTION_FACTORS_FEASIBILITY**: more conservative multipliers for feasibility checks

---

## Insertion and Merging

| Parameter | Description |
|-----------|-------------|
| `INSERTION_SLACK_FLOOR_MIN` | Min slack after insertion (minutes) |
| `MERGE_SLACK_FLOOR_MIN` | Min slack for merge (minutes) |
| `MERGE_DOMINANCE_KM_THRESHOLD` | Skip merge if adds more than this km and reduces slack |
| `MAX_BATCH_TIME_WINDOW_SPAN_MIN` | Max time span for a batch |

---

## Solver Settings

| Parameter | Description |
|-----------|-------------|
| `SOLVER_TIME_LIMIT` | Max solver time per batch (seconds) |
| `SOLVER_MIPGAP` | MIP relative gap tolerance |
| `SOLVER_THREADS` | Solver threads (0 = auto) |
| `M_BIG` | Big-M constant for MIP (seconds) |

---

## API and Mode Flags

| Parameter | Description |
|-----------|-------------|
| `USE_GOOGLE_MAPS_API` | Use Google Maps for heuristic-layer distances |
| `HEURISTIC_ONLY_MODE` | If true: skip MIP, use direct routes (evaluation only) |
| `USE_API` | OpenRouteService for optimization layer (legacy) |
| `API_RATE_LIMIT_DELAY` | Delay between API calls (seconds) |
| `API_MATRIX_RATE_LIMIT_DELAY` | Delay between matrix calls (seconds) |
| `API_MAX_RETRIES` | Retries before Haversine fallback |
| `API_RETRY_DELAY` | Delay between retries (seconds) |

---

## Data Paths

| Parameter | Description |
|-----------|-------------|
| `DATA_INPUT_DIR` | Preprocessed orders and stores |
| `DATA_RESULTS_DIR` | Pipeline outputs (routes, orders_solution, KPIs) |

---

## Parameter Tuning Guidelines

- **Higher cost reduction:** Increase max stops (`H_GLOBAL` / `H_HOUR5`), queue thresholds (`N_MAX_S_*`), `DISPATCH_MAX_WAIT_MIN`, route time caps.
- **Better service quality:** Decrease buffer allowances and route time caps; increase lateness penalty `pi`.
- **Carrier/MOTO balance:** Adjust `ROLLING_WINDOW_SIZE`, `CARRIER_CAP_PCT`, `MOTO_FLOOR_PCT`, `MOTO_BONUS_WHEN_BELOW_FLOOR`.
- **Store assignment:** Tune scoring weights `alpha`, `beta`, `gamma`, `K_NEAREST`, `D_MAX_KM`.
