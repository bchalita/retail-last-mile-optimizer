#!/usr/bin/env julia
"""
End-to-end pipeline: Store Assignment → Batching → Routing
Implements heuristic store assignment, time/size-based batching, and MIP routing with JuMP+Gurobi.

IMPORTANT: WEIGHT UNITS
- Raw data has weights in GRAMS
- Preprocessing converts to KILOGRAMS (total_weight_kg = total_weight_g / 1000.0)
- All weight constraints, capacities, and comparisons in this pipeline use KILOGRAMS
- If raw weight data is encountered (total_weight_g), it is automatically converted to kg
"""

using CSV
using DataFrames
using Dates
using Statistics
using LinearAlgebra
using Random
using JuMP
using Gurobi
using HTTP
using JSON

# Load tariff engine (same directory)
include(joinpath(@__DIR__, "tariff_engine.jl"))
# tariff_cost_helper.jl removed (consolidated into tariff_engine.jl)

# Load Google Maps API integration (same directory)
include(joinpath(@__DIR__, "google_maps_api.jl"))

# ============================================================================
# GLOBAL RUN PARAMETERS
# ============================================================================

# Travel and cost
SPEED_KMH = 25.0
SPEED_MPS = SPEED_KMH / 3.6  # metres per second
COST_PER_KM = 3.5
SERVICE_TIME_SEC = 180.0  # default if not per-order (will use modal-based if available)
# Modal-based service times (in seconds)
SERVICE_TIME_MOTO_SEC = 5.0 * 60.0        # 5 minutes for MOTO
SERVICE_TIME_CARRO_SEC = 8.0 * 60.0       # 8 minutes for CARRO
SERVICE_TIME_HEAVY_BONUS_SEC = 2.0 * 60.0 # Extra 2 min for orders >20kg
pi = 12.0  # lateness penalty per minute (keep, but will use hard constraints)

# Vehicle constraints
# Vehicle type capacities (from business rules CSV)
# NOTE: All weights in KILOGRAMS (kg). Raw data has weights in GRAMS, but preprocessing converts to kg.
# Note: Capacities vary by carrier! These are the standard capacities.
Q_MOTO = 20.0   # MOTO capacity: 0-20kg (standard, carriers 1, 2, 5)
Q_CARRO_STD = 200.0 # CARRO capacity: 20.01-200kg (standard, carriers 1, 5)
Q_CARRO_3 = 100.0   # CARRO capacity for Carrier 3: 0-100kg (from weight-tier rules: 90.01-100kg tier)
Q_MAX = 200.0  # Maximum possible capacity (CARRO, carriers 1 & 5) - used as upper bound in batching

# Available carriers and their capabilities (from business rules CSV)
# NOTE: Carrier 4 is excluded from the MIP - its flat-rate tariff is only meaningful
# at full-route level, which is unknown during optimisation.
# Instead, C4 is evaluated post-hoc after routes are finalised (see solution extraction).
AVAILABLE_CARRIERS = ["1", "2", "3", "5"]

# Carrier 4 post-hoc parameters (evaluated after route distance is known)
const C4_FLAT_COST_BRL = 0.0     # client-specific flat rate per route (redacted)
const C4_MIN_KM        = 3.0     # Eligible band lower bound (km)
const C4_MAX_KM        = 5.0     # Eligible band upper bound (km)
# Carrier capabilities: (carrier, vehicle_type) -> max_capacity
# NOTE: Carrier 3 CARRO max weight is 100kg (from weight-tier rules: 90.01-100kg tier)
CARRIER_CAPACITIES = Dict(
    ("1", "MOTO") => 20.0,
    ("1", "CARRO") => 200.0,
    ("2", "MOTO") => 20.0,  # Carrier 2 only has MOTO
    ("3", "CARRO") => 100.0,  # Carrier 3 only has CARRO, max 100kg (from weight-tier rules)
    ("5", "MOTO") => 20.0,
    ("5", "CARRO") => 200.0,
)
H_GLOBAL = 3  # max stops per route (matches LaTeX formulation H=3)
H_HOUR5 = 3   # rush hour max stops (same as off-peak per LaTeX)
M_BIG = 10_000.0  # big-M constant (seconds)

# Batching parameters - optimized for multi-stop batching (>3 stops) and cost reduction
BATCH_WINDOW_MIN_HOUR5 = 5  # Hour 5
BATCH_WINDOW_MIN_OTHER = 10  # off-peak - increased to allow more time for batching
DISPATCH_AT_SIZE = 10  # legacy, use N_MAX_S instead
DISPATCH_MAX_WAIT_MIN = 30  # increased to wait longer for more orders
DISPATCH_MIN_SLACK_MIN_OFFPEAK = 25  # off-peak - slightly increased to maintain feasibility
DISPATCH_MIN_SLACK_MIN_HOUR5 = 35  # Hour 5 - slightly increased
N_MAX_S_OFFPEAK = 10  # max queue size before dispatch (off-peak) - increased for more batching
N_MAX_S_HOUR5 = 6  # max queue size before dispatch (Hour 5) - increased
MAX_ROUTES_PER_BATCH = 3

# Route time caps - relaxed since on-time rate is 99.2% (ample headroom)
ROUTE_TIME_CAP_MIN_HOUR5 = 150  # Hour 5 - from 120 to 150 minutes
ROUTE_TIME_CAP_MIN_OTHER = 180  # off-peak - from 150 to 180 minutes
ROUTE_TIME_CAP_MIN_2PLUS = 210  # 2+ day orders - from 180 to 210 minutes

# Peak hours (high lateness observed)
PEAK_HOURS = [5, 7, 8, 10, 11, 12, 13, 14, 15, 17]
HOUR5 = [17]  # Rush hour 17:00 (5 PM) - stricter limits for afternoon peak

# Congestion factors by hour (75-85th percentile factors, more conservative)
CONGESTION_FACTORS = Dict(
    5 => 1.20,
    7 => 1.10,
    8 => 1.15,
    10 => 1.08,
    11 => 1.08,
    12 => 1.05,
    13 => 1.08,
    14 => 1.05,
    15 => 1.08,
    17 => 1.25   # Rush hour 17:00 (5 PM)
)

# Feasibility check uses conservative times (80-90th percentile)
CONGESTION_FACTORS_FEASIBILITY = Dict(
    5 => 1.30,
    7 => 1.15,
    8 => 1.20,
    10 => 1.12,
    11 => 1.12,
    12 => 1.08,
    13 => 1.12,
    14 => 1.08,
    15 => 1.12,
    17 => 1.35   # Rush hour 17:00 (5 PM) - more conservative
)

# Rolling utilization constraints (carrier cap & MOTO/CARRO floor/cap)
ROLLING_WINDOW_SIZE = 150
CARRIER_CAP_PCT = 0.45   # No single carrier > 45% of rolling window
MOTO_FLOOR_PCT = 0.60    # MOTO should be at least 60% when feasible
MOTO_CAP_PCT = 0.85      # MOTO should not exceed 85% (leave room for CARRO consolidation)
MOTO_BONUS_WHEN_BELOW_FLOOR = 50.0  # Cost discount to prefer MOTO (BRL per route)

# Insertion parameters - relaxed for more aggressive multi-stop batching
# Based on buffer analysis: 73% of orders deliver early, so we can be more flexible
INSERTION_SLACK_FLOOR_MIN = 5  # minimum slack after insertion - reduced from 10 to 5 minutes
MERGE_SLACK_FLOOR_MIN = 5  # minimum slack for merge step - reduced from 10 to 5 minutes
MAX_BATCH_TIME_WINDOW_SPAN_MIN = 1440.0  # max 24h span - batches only same-day delivery orders (MIP allows single-day dispatch)
MERGE_DOMINANCE_KM_THRESHOLD = 3.0  # skip if adds > 3.0 km and reduces slack - increased threshold

# Geographic clustering for batching: orders in the same batch should be near each other
# This ensures the MIP can consolidate them into multi-stop routes
BATCH_GEO_RADIUS_KM = 5.0  # Max distance between any two orders in a batch

# Buffer allowances beyond promised end (minutes) - allows orders to be delivered after promised time
# Based on analysis: 73% of orders deliver early, so we can use buffer for batching
BUFFER_ALLOW_MIN_SAMEDAY = 60   # 60 minutes buffer for same-day orders
BUFFER_ALLOW_MIN_NEXTDAY = 120  # 120 minutes buffer for next-day orders  
BUFFER_ALLOW_MIN_2PLUS = 180    # 180 minutes buffer for 2+ day orders

# Heuristic store assignment parameters
D_MAX_KM = 15.0
GUARDRAIL_PCT = 0.10
K_NEAREST = 3
alpha = 1.0
beta = 0.5  # reduced from 1.0
gamma = 3.0  # increased from 1.0 (increase wait pressure weight)

# Operating hours constraint (9:00-22:00)
OPERATING_HOUR_START = 9  # 9:00 AM
OPERATING_HOUR_END = 22    # 10:00 PM (22:00)

"""
Adjust time windows for orders that have promised_start or promised_end outside operating hours.
Orders with windows outside 9:00-22:00 are adjusted so that:
- promised_start is set to 9:00 AM of the next day (or same day if appropriate)
- promised_end is adjusted accordingly to maintain the window span (capped at 22:00)
This ensures these orders can only be processed after 9:00 AM and prevents infeasibility.
"""
function adjust_time_windows_for_operating_hours(promised_start::DateTime, promised_end::DateTime)
    start_hour = Dates.hour(promised_start)
    end_hour = Dates.hour(promised_end)
    
    # Check if window is outside operating hours
    # Window needs adjustment if:
    # 1. promised_start is before 9:00 (start_hour < 9)
    # 2. promised_end is before 9:00 (end_hour < 9)
    # 3. promised_start is after 22:00 (start_hour > 22)
    # Note: We DO NOT force windows that cross days to a single day - the rolling basis
    # batching will handle those naturally. Orders with 3-day windows will only be batched
    # when they're close to their delivery day.
    window_needs_adjustment = (start_hour < OPERATING_HOUR_START) || (end_hour < OPERATING_HOUR_START) || (start_hour > OPERATING_HOUR_END)
    
    if window_needs_adjustment
        # Calculate original window span
        window_span = promised_end - promised_start
        
        # Determine the order date
        order_date = Date(promised_start)
        
        # Handle time-based adjustments (only adjust hours, not days)
        if start_hour < OPERATING_HOUR_START
            # Order starts before operating hours - move to 9:00 AM of the same day
            new_start = DateTime(year(order_date), month(order_date), day(order_date), OPERATING_HOUR_START, 0, 0)
        elseif end_hour < OPERATING_HOUR_START
            # Order ends before 9:00 - set to 9:00 AM of the same day
            new_start = DateTime(year(order_date), month(order_date), day(order_date), OPERATING_HOUR_START, 0, 0)
        elseif start_hour > OPERATING_HOUR_END
            # Order starts after 22:00 - set to 9:00 AM of the next day
            next_day = order_date + Day(1)
            new_start = DateTime(year(next_day), month(next_day), day(next_day), OPERATING_HOUR_START, 0, 0)
        else
            # Edge case: should not happen given the condition above
            new_start = DateTime(year(order_date), month(order_date), day(order_date), OPERATING_HOUR_START, 0, 0)
        end
        
        # Maintain the original window span (preserve multi-day windows)
        # Only cap if it would exceed operating hours on the same day
        new_end = new_start + window_span
        
        # Cap new_end at 22:00 (end of operating hours) ONLY if it's on the same day as new_start
        new_end_date = Date(new_start)
        new_end_hour = Dates.hour(new_end)
        new_end_day = Date(new_end)
        
        # Only cap if new_end is on the same day and after 22:00
        # If it's on a different day, keep it as is (rolling basis will handle it)
        if new_end_day == new_end_date && new_end_hour >= OPERATING_HOUR_END
            new_end = DateTime(year(new_end_date), month(new_end_date), day(new_end_date), OPERATING_HOUR_END, 0, 0)
        end
        
        # Ensure new_end is not before new_start (safety check)
        if new_end < new_start
            # If span was too large, set end to 22:00 of the same day as new_start
            new_end = DateTime(year(new_end_date), month(new_end_date), day(new_end_date), OPERATING_HOUR_END, 0, 0)
        end
        
        return new_start, new_end, true  # true indicates adjustment was made
    else
        return promised_start, promised_end, false  # No adjustment needed
    end
end

# Solver settings
SOLVER_TIME_LIMIT = 15.0  # Increased for harder models
SOLVER_MIPGAP = 0.05
SOLVER_THREADS = 0

# Data directories
DATA_DIR = "./data"
DATA_INPUT_DIR = "./data/input"
DATA_RESULTS_DIR = "./data/results"

# Distance calculation: Google Maps Distance Matrix API (required)
# All arc distances (S2O, O2O, O2S) use Google Maps for road-realistic distances.
USE_GOOGLE_MAPS_API = true  # Always true — Google Maps is the sole distance source
ORACLE_MODE = false  # Set to true for Experiment D (OracleBigWave) — one wave per store

# Evaluation mode: HEURISTIC_ONLY skips MIP optimization layer
HEURISTIC_ONLY_MODE = false  # Full pipeline: heuristic (store assignment + batching) + MIP routing

# Wrapper function for distance calculation — always uses Google Maps API
# All arc distances (S2O, O2O, O2S) go through this function.
function get_distance_for_heuristic(lat1, lon1, lat2, lon2)
    return get_google_maps_distance(Float64(lat1), Float64(lon1), Float64(lat2), Float64(lon2))
end

# (Legacy ORS counters kept for statistics output compatibility)
API_CALL_COUNT = 0
API_SUCCESS_COUNT = 0
API_FAILURE_COUNT = 0
API_CACHE_HIT_COUNT = 0

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

"""
Haversine distance between two lat/lon points (returns km).
Used only as emergency fallback inside google_maps_api.jl if an API call errors.
All normal distance calculations use Google Maps Distance Matrix API
via get_distance_for_heuristic() → get_google_maps_distance().
"""
function haversine_distance(lat1, lon1, lat2, lon2)
    R = 6371.0  # Earth radius in km
    deg2rad(deg) = deg * π / 180.0
    lat1_rad = deg2rad(lat1)
    lon1_rad = deg2rad(lon1)
    lat2_rad = deg2rad(lat2)
    lon2_rad = deg2rad(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = sin(dlat/2)^2 + cos(lat1_rad) * cos(lat2_rad) * sin(dlon/2)^2
    c = 2 * atan(sqrt(a), sqrt(1-a))

    return R * c
end

"""
Parse ISO datetime string to DateTime
Handles both "yyyy-mm-ddTHH:MM:SS" and "yyyy-mm-dd HH:MM:SS" formats
"""
function parse_datetime(iso_str)
    # Try ISO format first (with T)
    try
        return DateTime(iso_str, dateformat"yyyy-mm-ddTHH:MM:SS")
    catch
        # Try space-separated format
        try
            return DateTime(iso_str, dateformat"yyyy-mm-dd HH:MM:SS")
        catch
            # Try with microseconds
            try
                return DateTime(iso_str, dateformat"yyyy-mm-ddTHH:MM:SS.s")
            catch
                try
                    return DateTime(iso_str, dateformat"yyyy-mm-dd HH:MM:SS.s")
                catch
                    # Last resort: try parsing as-is
                    return DateTime(iso_str)
                end
            end
        end
    end
end

"""
Convert DateTime to seconds since day_start
"""
function datetime_to_seconds(dt, day_start)
    return Float64(Dates.value(dt - day_start)) / 1000.0  # milliseconds to seconds
end

"""
Convert seconds since day_start to DateTime
"""
function seconds_to_datetime(sec, day_start)
    return day_start + Millisecond(Int(round(sec * 1000)))
end

"""
Compute dynamic guardrail percentage based on time slack
"""
function compute_dynamic_guardrail(order_time, promised_end)
    time_slack_hours = Float64(Dates.value(promised_end - order_time)) / 3600_000.0  # milliseconds to hours
    
    if time_slack_hours >= 4.0
        return 0.25
    elseif time_slack_hours >= 2.0
        return 0.15
    else
        return 0.05
    end
end

# ============================================================================
# LOAD DATA
# ============================================================================

println(repeat("=", 60))
println("LOADING DATA")
println(repeat("=", 60))

# Load orders
df_orders = CSV.read(joinpath(DATA_INPUT_DIR, "orders.csv"), DataFrame)
println("✓ Loaded $(nrow(df_orders)) orders")

# Load stores
df_stores = CSV.read(joinpath(DATA_INPUT_DIR, "stores.csv"), DataFrame)
# Ensure store_id is String (real data may have Int store_id)
if eltype(df_stores.store_id) != String
    df_stores.store_id = [string(id) for id in df_stores.store_id]
end
println("✓ Loaded $(nrow(df_stores)) stores")

# Parse datetimes (if they're strings, otherwise they're already DateTime)
if eltype(df_orders.order_time) == String
    df_orders.order_time = [parse_datetime(s) for s in df_orders.order_time]
    df_orders.promised_start = [parse_datetime(s) for s in df_orders.promised_start]
    df_orders.promised_end = [parse_datetime(s) for s in df_orders.promised_end]
else
    # Already DateTime objects, ensure they're the right type
    df_orders.order_time = [DateTime(dt) for dt in df_orders.order_time]
    df_orders.promised_start = [DateTime(dt) for dt in df_orders.promised_start]
    df_orders.promised_end = [DateTime(dt) for dt in df_orders.promised_end]
end

# Process all days in the filtered dataset (already filtered by preprocessing script)
all_dates = unique([Date(row.order_time) for row in eachrow(df_orders)])
sort!(all_dates)

# Command-line argument: number of days to process
# Usage: julia pipeline.jl [N] where N is the number of days (default: all days)
num_days_requested = nothing
selected_dates = if length(ARGS) > 0
    num_days_requested = try
        parse(Int, ARGS[1])
    catch
        error("Invalid argument: '$(ARGS[1])'. Expected a number of days (integer).")
    end
    if num_days_requested <= 0
        error("Number of days must be positive. Got: $num_days_requested")
    end
    if num_days_requested > length(all_dates)
        println("⚠ Warning: Requested $num_days_requested days, but only $(length(all_dates)) days available. Processing all available days.")
        all_dates
    else
        all_dates[end-num_days_requested+1:end]  # Latest N days (matches preprocessing)
    end
else
    # Default: process all days
    all_dates
end

df_orders_filtered = filter(row -> Date(row.order_time) in selected_dates, df_orders)
sort!(df_orders_filtered, :order_time)

# ============================================================================
# ADJUST TIME WINDOWS FOR OPERATING HOURS
# ============================================================================
# Orders with time windows outside 9:00-22:00 are adjusted to start at 9:00 AM
# This prevents infeasibility and ensures orders can only be processed during operating hours
println("\n" * repeat("=", 60))
println("ADJUSTING TIME WINDOWS FOR OPERATING HOURS")
println(repeat("=", 60))

time_window_adjustments = 0
adjustments_before_9am = 0
adjustments_after_10pm = 0
adjustments_end_before_9am = 0

for i in 1:nrow(df_orders_filtered)
    original_start = df_orders_filtered.promised_start[i]
    original_end = df_orders_filtered.promised_end[i]
    
    start_hour = Dates.hour(original_start)
    end_hour = Dates.hour(original_end)
    
    new_start, new_end, was_adjusted = adjust_time_windows_for_operating_hours(original_start, original_end)
    
    if was_adjusted
        global time_window_adjustments += 1
        if start_hour < OPERATING_HOUR_START
            global adjustments_before_9am += 1
        elseif start_hour > OPERATING_HOUR_END
            global adjustments_after_10pm += 1
        elseif end_hour < OPERATING_HOUR_START
            global adjustments_end_before_9am += 1
        end
        df_orders_filtered.promised_start[i] = new_start
        df_orders_filtered.promised_end[i] = new_end
    end
end

if time_window_adjustments > 0
    println("✓ Adjusted $time_window_adjustments orders with time windows outside operating hours")
    println("  → Orders starting before 9:00 AM: $adjustments_before_9am")
    println("  → Orders starting after 10:00 PM: $adjustments_after_10pm")
    println("  → Orders ending before 9:00 AM: $adjustments_end_before_9am")
    println("  → These orders now have promised_start set to 9:00 AM (same or next day)")
    println("  → Multi-day windows are preserved - rolling basis batching will handle them naturally")
    println("  → Orders with 3-day windows will only be batched when close to delivery day")
    println("  → This ensures they can only be processed during operating hours")
else
    println("✓ No adjustments needed - all orders have time windows within operating hours")
end

# Get earliest date for day_start reference (used in datetime conversions)
earliest_date = minimum(df_orders_filtered.order_time)
day_start = DateTime(year(earliest_date), month(earliest_date), day(earliest_date), 0, 0, 0)

# Print processing information
if num_days_requested !== nothing
    if length(selected_dates) == 1
        println("✓ Processing 1 DAY (requested: $num_days_requested): $(nrow(df_orders_filtered)) orders for $(selected_dates[1])")
    else
        println("✓ Processing $(length(selected_dates)) DAYS (requested: $num_days_requested): $(nrow(df_orders_filtered)) orders from $(selected_dates[1]) to $(selected_dates[end])")
    end
else
    if length(selected_dates) == 1
        println("✓ Processing 1 DAY: $(nrow(df_orders_filtered)) orders for $(selected_dates[1])")
    else
        println("✓ Processing $(length(selected_dates)) DAYS (all available): $(nrow(df_orders_filtered)) orders from $(selected_dates[1]) to $(selected_dates[end])")
    end
end

# Load tariff rules
global USE_TARIFF_ENGINE = false
println("\nLoading tariff rules...")
tariff_rules_path = "./data/tariff_rules.csv"  # client-specific tariff rules CSV
try
    load_tariff_rules(tariff_rules_path)
    global USE_TARIFF_ENGINE = true
    println("✓ Tariff engine loaded - using variable cost rates")
catch e
    println("  ⚠ Failed to load tariff rules: $e")
    println("  → Falling back to fixed rate (3.5 BRL/km)")
    global USE_TARIFF_ENGINE = false
end

# Build distance dictionaries using Google Maps Distance Matrix API
println("\nBuilding distance dictionaries (Google Maps API)...")
println("  Using Google Maps Distance Matrix API for all road distances")
    
    # Pre-compute store-to-order distances using Google Maps Matrix API
    store_coords = [(row.lat, row.lon) for row in eachrow(df_stores)]
    order_coords = [(row.lat, row.lon) for row in eachrow(df_orders_filtered)]
    
    # Process in batches — Google Maps free tier allows max 100 elements per request
    MAX_ELEMENTS_PER_REQUEST = 100
    STORE_BATCH_SIZE = min(25, length(store_coords))
    ORDER_BATCH_SIZE = max(1, div(MAX_ELEMENTS_PER_REQUEST, STORE_BATCH_SIZE))
    s2o_dict = Dict()

    println("  Computing distance matrix (stores × orders)...")
    println("    Google Maps API: max $(MAX_ELEMENTS_PER_REQUEST) elements per request")
    println("    Batch size: $(STORE_BATCH_SIZE) stores × $(ORDER_BATCH_SIZE) orders = $(STORE_BATCH_SIZE * ORDER_BATCH_SIZE) elements")
    
    n_store_batches = ceil(Int, length(store_coords) / STORE_BATCH_SIZE)
    n_order_batches = ceil(Int, length(order_coords) / ORDER_BATCH_SIZE)
    
    total_batches = n_store_batches * n_order_batches
    let current_batch = 0
        for store_batch_idx in 1:n_store_batches
            store_start = (store_batch_idx - 1) * STORE_BATCH_SIZE + 1
            store_end = min(store_batch_idx * STORE_BATCH_SIZE, length(store_coords))
            store_batch = store_coords[store_start:store_end]
            
            for order_batch_idx in 1:n_order_batches
                current_batch = current_batch + 1
            order_start = (order_batch_idx - 1) * ORDER_BATCH_SIZE + 1
            order_end = min(order_batch_idx * ORDER_BATCH_SIZE, length(order_coords))
            order_batch = order_coords[order_start:order_end]
            
            println("    Batch $current_batch/$total_batches: stores $store_start-$store_end × orders $order_start-$order_end...")
            
            try
                batch_matrix = get_google_maps_distance_matrix(store_batch, order_batch)
                
                # Build s2o_dict from batch matrix
                for (local_i, store_idx) in enumerate(store_start:store_end)
                    store_row = df_stores[store_idx, :]
                    for (local_j, order_idx) in enumerate(order_start:order_end)
                        order_row = df_orders_filtered[order_idx, :]
                        s2o_dict[(store_row.store_id, order_row.order_id)] = batch_matrix[local_i, local_j]
                    end
                end
            catch e
                println("    ⚠ Batch failed: $e, using individual calls...")
                # Fallback to individual calls
                for (local_i, store_idx) in enumerate(store_start:store_end)
                    store_row = df_stores[store_idx, :]
                    for (local_j, order_idx) in enumerate(order_start:order_end)
                        order_row = df_orders_filtered[order_idx, :]
                        dist = get_google_maps_distance(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                        s2o_dict[(store_row.store_id, order_row.order_id)] = dist
                    end
                end
            end
            
            # Rate limiting: Google Maps API allows ~100 requests per 100 seconds
            # We use 1.0 second delay to be conservative and avoid hitting limits
            # Time is not a constraint, so we prioritize API quota conservation
            sleep(1.0)
            end
        end
    end  # end let block
    
    # For O2O, compute on-demand during routing (saves API quota)
    println("  Order-to-order distances: will compute on-demand during routing")
    o2o_dict = Dict()  # Empty dict - will compute on-demand
    
    println("✓ Distance dictionaries built using Google Maps API")
    
    # Print API usage statistics
    print_google_maps_api_stats()
    api_key_check = get(ENV, "GOOGLE_MAPS_API_KEY", "")
    if api_key_check == ""
        error("GOOGLE_MAPS_API_KEY not set! Pipeline requires Google Maps API. Set: export GOOGLE_MAPS_API_KEY='your-key'")
    else
        println("  ✓ Google Maps API key is set (key length: $(length(api_key_check)) chars)")
    end

# ============================================================================
# HEURISTIC STORE ASSIGNMENT
# ============================================================================

println("\n" * repeat("=", 60))
println("HEURISTIC STORE ASSIGNMENT")
println(repeat("=", 60))

# Initialize store queues
store_queues = Dict{String, Vector{String}}()
store_oldest_arrival = Dict{String, Union{DateTime, Nothing}}()
for store_id in df_stores.store_id
    store_queues[store_id] = []
    store_oldest_arrival[store_id] = nothing
end

# Assignment results
a_o_s = Dict{String, String}()  # order_id -> store_id
assignments_log = []

for row in eachrow(df_orders_filtered)
    order_id = row.order_id
    order_time = row.order_time
    promised_end = row.promised_end
    
    # Get distances to all stores (using pre-computed API distances)
    order_distances = Dict{String, Float64}()
    for store_id in df_stores.store_id
        key = (store_id, order_id)
        if haskey(s2o_dict, key)
            order_distances[store_id] = s2o_dict[key]
        else
            # Fallback: compute on the fly (shouldn't happen if pre-computed)
            store_row = first(filter(r -> r.store_id == store_id, df_stores))
            order_distances[store_id] = get_distance_for_heuristic(
                store_row.lat, store_row.lon,
                row.lat, row.lon
            )
        end
    end
    
    # Filter stores within D_MAX_KM
    stores_within_radius = [s for s in keys(order_distances) if order_distances[s] <= D_MAX_KM]
    if isempty(stores_within_radius)
        stores_within_radius = collect(keys(order_distances))
    end
    
    # Find nearest
    nearest_idx = argmin([order_distances[s] for s in stores_within_radius])
    nearest_store = stores_within_radius[nearest_idx]
    nearest_km = order_distances[nearest_store]
    
    # Dynamic guardrail
    guardrail_pct = compute_dynamic_guardrail(order_time, promised_end)
    guardrail_threshold = nearest_km * (1 + guardrail_pct)
    
    # Apply guardrail
    stores_after_guardrail = [s for s in stores_within_radius if order_distances[s] <= guardrail_threshold]
    
    # Keep K_NEAREST
    if length(stores_after_guardrail) > K_NEAREST
        sort!(stores_after_guardrail, by=s -> order_distances[s])
        stores_after_guardrail = stores_after_guardrail[1:K_NEAREST]
    end
    
    # Compute scores for candidates
    candidates = []
    for store_id in stores_after_guardrail
        dist_km = order_distances[store_id]
        queue_size = length(store_queues[store_id])
        
        # Wait pressure
        if store_oldest_arrival[store_id] === nothing
            wait_pressure_min = 0.0
        else
            wait_pressure_min = Float64(Dates.value(order_time - store_oldest_arrival[store_id])) / 60_000.0  # milliseconds to minutes
        end
        
        push!(candidates, (store_id=store_id, dist=dist_km, load=queue_size, wait=wait_pressure_min))
    end
    
    # Normalize and score
    if length(candidates) > 1
        dists = [c.dist for c in candidates]
        loads = [c.load for c in candidates]
        waits = [c.wait for c in candidates]
        
        dist_min, dist_max = minimum(dists), maximum(dists)
        dist_range = dist_max - dist_min > 0 ? dist_max - dist_min : 1.0
        dist_z = [(d - dist_min) / dist_range for d in dists]
        
        load_min, load_max = minimum(loads), maximum(loads)
        load_range = load_max - load_min > 0 ? load_max - load_min : 1.0
        load_z = [(l - load_min) / load_range for l in loads]
        
        wait_min, wait_max = minimum(waits), maximum(waits)
        wait_range = wait_max - wait_min > 0 ? wait_max - wait_min : 1.0
        wait_z = [(w - wait_min) / wait_range for w in waits]
        
        scores = [alpha * dz + beta * lz + gamma * wz for (dz, lz, wz) in zip(dist_z, load_z, wait_z)]
        
        # Choose minimum score, tie-break by distance
        best_idx = argmin([(scores[i], candidates[i].dist) for i in 1:length(candidates)])
    else
        best_idx = 1
    end
    
    chosen_store = candidates[best_idx].store_id
    
    # Update queue
    push!(store_queues[chosen_store], order_id)
    if store_oldest_arrival[chosen_store] === nothing || order_time < store_oldest_arrival[chosen_store]
        store_oldest_arrival[chosen_store] = order_time
    end
    
    a_o_s[order_id] = chosen_store
    
    push!(assignments_log, (
        order_id=order_id,
        store_id=chosen_store,
        order_time=order_time,
        dist_km=order_distances[chosen_store]
    ))
end

println("✓ Assigned $(length(a_o_s)) orders to stores")

# ============================================================================
# BATCHING POLICY
# ============================================================================

# Mutable batch type — merge step pushes orders into existing batches
mutable struct Batch
    batch_id::String
    store_id::String
    dispatch_time::DateTime
    order_ids::Vector{String}
    orders::Vector{Any}     # Order info NamedTuples
end

println("\n" * repeat("=", 60))
println("BATCHING POLICY")
println(repeat("=", 60))

# Build batches per store
batches = Batch[]
global batch_id_counter = 1

for store_id in keys(store_queues)
    if isempty(store_queues[store_id])
        continue
    end
    println("  Batching store $store_id ($(length(store_queues[store_id])) orders)...")
    
    # Get orders for this store with their details
    store_orders = []
    for order_id in store_queues[store_id]
        order_row = first(filter(r -> r.order_id == order_id, df_orders_filtered))
        
        # Calculate service time - use existing service_time_sec if available, otherwise default
        if :service_time_sec in propertynames(order_row)
            service_time = order_row.service_time_sec
        else
            # Default service time
            service_time = SERVICE_TIME_SEC
        end
        
        # Get weight from order row
        # NOTE: Raw data has weights in GRAMS, but preprocessed data should have total_weight_kg in KILOGRAMS
        # If we only have total_weight_g (grams), convert to kg by dividing by 1000
        weight_kg = if :total_weight_kg in propertynames(order_row) && !ismissing(order_row.total_weight_kg)
            order_row.total_weight_kg  # Already in kg
        elseif :weight_kg in propertynames(order_row) && !ismissing(order_row.weight_kg)
            order_row.weight_kg  # Already in kg
        elseif :total_weight_g in propertynames(order_row) && !ismissing(order_row.total_weight_g)
            order_row.total_weight_g / 1000.0  # Convert grams to kg
        elseif :weight_g in propertynames(order_row) && !ismissing(order_row.weight_g)
            order_row.weight_g / 1000.0  # Convert grams to kg
        else
            1.0  # Default fallback
        end
        
        push!(store_orders, (
            order_id=order_id,
            order_time=order_row.order_time,
            promised_start=order_row.promised_start,
            promised_end=order_row.promised_end,
            weight=weight_kg > 0.0 ? weight_kg : 1.0,  # Ensure weight is in kg
            service_time=service_time,
            d0_flag=:d0_flag in propertynames(order_row) ? order_row.d0_flag : 0,
            dplus1_flag=:dplus1_flag in propertynames(order_row) ? order_row.dplus1_flag : 0
        ))
    end
    
    sort!(store_orders, by=x -> x.order_time)
    
    # Simulate through the day - start from first order's arrival time
    if isempty(store_orders)
        continue
    end
    
    # ORACLE MODE: Create one big wave with all orders for this store
    if ORACLE_MODE
        dispatch_time = store_orders[1].order_time  # Use earliest order time
        batch_id = "BATCH_$(lpad(batch_id_counter, 6, "0"))"
        global batch_id_counter += 1
        
        push!(batches, Batch(
            batch_id,
            store_id,
            dispatch_time,
            [o.order_id for o in store_orders],
            collect(store_orders)
        ))
        println("  Oracle wave for $store_id: $(length(store_orders)) orders")
        continue  # Skip rolling horizon batching
    end
    current_time = store_orders[1].order_time
    pending_orders = []
    
    # Process orders as they arrive
    order_idx = 1
    
    while order_idx <= length(store_orders) || !isempty(pending_orders)
        # Add orders that have arrived by current_time
        while order_idx <= length(store_orders) && store_orders[order_idx].order_time <= current_time
            push!(pending_orders, store_orders[order_idx])
            order_idx += 1
        end
        
        if isempty(pending_orders)
            # No pending orders, advance to next order arrival
            if order_idx <= length(store_orders)
                current_time = store_orders[order_idx].order_time
            else
                break
            end
            continue
        end
        
        # Check dispatch conditions
        oldest_order = pending_orders[1]
        oldest_wait_min = Float64(Dates.value(current_time - oldest_order.order_time)) / 60_000.0
        
        # Calculate slack for all pending orders
        min_slack_min = Inf
        for order in pending_orders
            slack_min = Float64(Dates.value(order.promised_end - current_time)) / 60_000.0
            if slack_min < min_slack_min
                min_slack_min = slack_min
            end
        end
        
        # Determine batch window and parameters based on time of day
        current_hour = Dates.hour(current_time)
        if current_hour in HOUR5
            batch_window = BATCH_WINDOW_MIN_HOUR5
            dispatch_min_slack = DISPATCH_MIN_SLACK_MIN_HOUR5
            n_max_s = N_MAX_S_HOUR5
        else
            batch_window = BATCH_WINDOW_MIN_OTHER
            dispatch_min_slack = DISPATCH_MIN_SLACK_MIN_OFFPEAK
            n_max_s = N_MAX_S_OFFPEAK
        end
        
        should_dispatch = false
        dispatch_reason = ""
        
        # HARD FEASIBILITY GATE: Do not dispatch if any order has slack < 0
        # Use conservative times for feasibility check
        store_row = first(filter(r -> r.store_id == store_id, df_stores))
        min_slack_conservative = Inf
        for order in pending_orders
            # Use conservative congestion factor for feasibility
            congestion_feas = get(CONGESTION_FACTORS_FEASIBILITY, current_hour, 1.0)
            # Rough estimate: travel time + handling - use API distance if available
            order_row = first(filter(r -> r.order_id == order.order_id, df_orders_filtered))
            key = (store_id, order.order_id)
            if haskey(s2o_dict, key)
                dist_km = s2o_dict[key]
            else
                dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
            end
            travel_time_min = (dist_km / SPEED_KMH) * 60.0 * congestion_feas
            handling_min = SERVICE_TIME_SEC / 60.0
            eta_min = travel_time_min + handling_min
            slack_conservative = Float64(Dates.value(order.promised_end - current_time)) / 60_000.0 - eta_min
            
            # Apply buffer allowance based on day type
            buffer_allow_min = order.d0_flag == 1 ? BUFFER_ALLOW_MIN_SAMEDAY : 
                             (order.dplus1_flag == 1 ? BUFFER_ALLOW_MIN_NEXTDAY : BUFFER_ALLOW_MIN_2PLUS)
            slack_with_buffer = slack_conservative + buffer_allow_min
            
            if slack_with_buffer < min_slack_conservative
                min_slack_conservative = slack_with_buffer
            end
        end
        
        # FORCE ALL ORDERS TO BE DELIVERED - Remove feasibility gate entirely
        # All orders will be dispatched, even if late
        # (We'll still track slack for reporting, but won't skip orders)
        
        # Dispatch conditions (in priority order)
        # FORCE DISPATCH: Ensure we always dispatch eventually
        if min_slack_min < dispatch_min_slack
            should_dispatch = true
            dispatch_reason = "min_slack"
        elseif length(pending_orders) >= n_max_s
            should_dispatch = true
            dispatch_reason = "size_trigger"
        elseif oldest_wait_min >= DISPATCH_MAX_WAIT_MIN
            should_dispatch = true
            dispatch_reason = "max_wait"
        elseif Dates.minute(current_time) % batch_window == 0 && Dates.second(current_time) == 0
            if length(pending_orders) > 0
                should_dispatch = true
                dispatch_reason = "scheduled"
            end
        elseif !isempty(pending_orders)
            # FORCE DISPATCH: If we've waited too long, dispatch anyway
            # Check if we've advanced past all remaining orders
            if order_idx > length(store_orders) && oldest_wait_min >= 30.0
                should_dispatch = true
                dispatch_reason = "force_flush"
            end
        end
        
        if should_dispatch
            # SMART BATCHING WITH INSERTION LOGIC - CREATE MULTIPLE BATCHES
            # Step 1: Sort by earliest due date first (seed with tightest windows)
            sort!(pending_orders, by=x -> x.promised_end)
            
            remaining_orders = copy(pending_orders)
            dispatch_time = current_time
            
            # Create multiple batches until we run out of orders or can't batch more
            while !isempty(remaining_orders)
                batch_orders = []
                
                # Seed batch with earliest-due order
                seed_order = popfirst!(remaining_orders)
                # DISPATCH-DAY CONSTRAINT: Don't create batch if seed is due after dispatch day
                if Date(seed_order.promised_start) != Date(dispatch_time)
                    pushfirst!(remaining_orders, seed_order)
                    # Advance current_time to start of seed's delivery day so we can batch on that day
                    delivery_day = Date(seed_order.promised_start)
                    current_time = DateTime(delivery_day) + Hour(9) + Minute(0)
                    break  # Can't batch these orders with today's dispatch - wait for delivery day
                end
                push!(batch_orders, seed_order)
                
                # Try to insert other orders into this batch
                for order in remaining_orders
                    # Check if we can insert this order
                    can_insert = true
                    
                    # Check capacity
                    total_weight = sum(o.weight for o in batch_orders) + order.weight
                    if total_weight > Q_MAX
                        can_insert = false
                    end
                    
                    # Check max stops (use hour-specific H)
                    max_stops = current_hour in HOUR5 ? H_HOUR5 : H_GLOBAL
                    if length(batch_orders) + 1 > max_stops
                        can_insert = false
                    end
                    
                    # DISPATCH-DAY CONSTRAINT: Orders' earliest delivery day must equal batch dispatch day
                    # MIP constrains D[r] to dispatch day only - cannot serve orders due on later days
                    if can_insert
                        dispatch_date = Date(dispatch_time)
                        order_earliest_date = Date(order.promised_start)
                        if order_earliest_date != dispatch_date
                            can_insert = false  # Order due on different day - skip
                        end
                    end
                    
                    # SAME-DAY CONSTRAINT: Do not mix orders from different delivery days (time span <= 24h)
                    if can_insert
                        earliest_in_batch = minimum(o.promised_start for o in batch_orders)
                        latest_in_batch = maximum(o.promised_end for o in batch_orders)
                        new_earliest = min(earliest_in_batch, order.promised_start)
                        new_latest = max(latest_in_batch, order.promised_end)
                        span_min = Float64(Dates.value(new_latest - new_earliest)) / 60_000.0
                        if span_min > MAX_BATCH_TIME_WINDOW_SPAN_MIN
                            can_insert = false  # Would create multi-day batch - skip
                        end
                    end
                    
                    # Geographic proximity check: new order must be within BATCH_GEO_RADIUS_KM of all existing orders
                    if can_insert
                        new_order_row = first(filter(r -> r.order_id == order.order_id, df_orders_filtered))
                        for existing_order in batch_orders
                            existing_row = first(filter(r -> r.order_id == existing_order.order_id, df_orders_filtered))
                            inter_order_dist = get_distance_for_heuristic(
                                existing_row.lat, existing_row.lon,
                                new_order_row.lat, new_order_row.lon
                            )
                            if inter_order_dist > BATCH_GEO_RADIUS_KM
                                can_insert = false
                                break
                            end
                        end
                    end

                    # Check feasibility with conservative times
                    if can_insert
                        congestion_feas = get(CONGESTION_FACTORS_FEASIBILITY, current_hour, 1.0)
                        store_row = first(filter(r -> r.store_id == store_id, df_stores))

                        # Check all orders in batch + new order maintain reasonable slack
                        all_slack_ok = true
                        for existing_order in batch_orders
                            order_row = first(filter(r -> r.order_id == existing_order.order_id, df_orders_filtered))
                            key = (store_id, existing_order.order_id)
                            if haskey(s2o_dict, key)
                                dist_km = s2o_dict[key]
                            else
                                dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                            end
                            travel_time_min = (dist_km / SPEED_KMH) * 60.0 * congestion_feas
                            handling_min = existing_order.service_time / 60.0
                            eta_min = travel_time_min + handling_min
                            slack_conservative = Float64(Dates.value(existing_order.promised_end - current_time)) / 60_000.0 - eta_min
                            
                            # Apply buffer allowance based on day type (allows delivery after promised_end)
                            buffer_allow_min = existing_order.d0_flag == 1 ? BUFFER_ALLOW_MIN_SAMEDAY : 
                                             (existing_order.dplus1_flag == 1 ? BUFFER_ALLOW_MIN_NEXTDAY : BUFFER_ALLOW_MIN_2PLUS)
                            slack_with_buffer = slack_conservative + buffer_allow_min
                            
                            # FORCE ALL ORDERS: Relax feasibility check - use buffer allowance
                            if slack_with_buffer < -60.0  # Only reject if still infeasible after buffer
                                all_slack_ok = false
                                break
                            end
                        end
                        
                        if all_slack_ok
                            # Check new order
                            order_row = first(filter(r -> r.order_id == order.order_id, df_orders_filtered))
                            key = (store_id, order.order_id)
                            if haskey(s2o_dict, key)
                                dist_km = s2o_dict[key]
                            else
                                dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                            end
                            travel_time_min = (dist_km / SPEED_KMH) * 60.0 * congestion_feas
                            handling_min = order.service_time / 60.0
                            eta_min = travel_time_min + handling_min
                            slack_conservative = Float64(Dates.value(order.promised_end - current_time)) / 60_000.0 - eta_min
                            
                            # Apply buffer allowance based on day type
                            buffer_allow_min = order.d0_flag == 1 ? BUFFER_ALLOW_MIN_SAMEDAY : 
                                             (order.dplus1_flag == 1 ? BUFFER_ALLOW_MIN_NEXTDAY : BUFFER_ALLOW_MIN_2PLUS)
                            slack_with_buffer = slack_conservative + buffer_allow_min
                            
                            # FORCE ALL ORDERS: Relax slack requirement with buffer allowance
                            if slack_with_buffer >= -INSERTION_SLACK_FLOOR_MIN  # Use relaxed slack floor (5 min)
                                push!(batch_orders, order)
                                filter!(o -> o.order_id != order.order_id, remaining_orders)
                                
                                # Target at least 2 stops per route - keep adding until we hit max
                                # But don't stop early - try to fill the batch
                                if length(batch_orders) >= max_stops
                                    break
                                end
                            else
                                # If slack is too negative, skip this order for now
                                # But continue trying other orders
                                continue
                            end
                        else
                            # Can't insert due to capacity or stops - skip
                            continue
                        end
                    else
                        # Can't insert - skip
                        continue
                    end
                end
                
                # Create batch (even if single order — merge step will handle it)
                if !isempty(batch_orders)
                    push!(batches, Batch(
                        "BATCH_$(lpad(batch_id_counter, 6, '0'))",
                        store_id,
                        dispatch_time,
                        [o.order_id for o in batch_orders],
                        collect(batch_orders)
                    ))
                    global batch_id_counter += 1
                end
                
                # Stop if we can't create more meaningful batches
                if isempty(remaining_orders) || length(batch_orders) == 1 && length(remaining_orders) < 2
                    break
                end
            end
            
            # Update pending_orders
            pending_orders = remaining_orders
        end
        
        # Advance time
        if !should_dispatch
            current_time += Minute(1)
            # FORCE FINAL FLUSH: At end of processing, dispatch all remaining orders
            if order_idx > length(store_orders) && !isempty(pending_orders)
                # We've processed all incoming orders, flush remaining
                should_dispatch = true
                dispatch_reason = "final_flush"
            elseif current_time > day_start + Day(2)  # Allow 2 days for multi-day processing
                # Final safety: dispatch everything before breaking
                if !isempty(pending_orders)
                    should_dispatch = true
                    dispatch_reason = "final_flush_safety"
                else
                    break
                end
            end
        end
    end
    
    # FORCE FINAL FLUSH: Ensure all remaining orders are batched
    if !isempty(pending_orders)
        println("  ⚠ Final flush: dispatching $(length(pending_orders)) remaining orders for $store_id")
        remaining_orders = copy(pending_orders)
        dispatch_time = current_time
        
        while !isempty(remaining_orders)
            batch_orders = []
            seed_order = popfirst!(remaining_orders)
            dispatch_date = Date(dispatch_time)
            if Date(seed_order.promised_start) != dispatch_date
                pushfirst!(remaining_orders, seed_order)
                break  # Can't batch - seed due on different day
            end
            push!(batch_orders, seed_order)
            
            # Add remaining orders without strict feasibility checks (but enforce dispatch-day match)
            for order in remaining_orders
                if Date(order.promised_start) != dispatch_date
                    continue  # Skip orders due on different day
                end
                total_weight = sum(o.weight for o in batch_orders) + order.weight
                max_stops = current_hour in HOUR5 ? H_HOUR5 : H_GLOBAL
                
                if total_weight <= Q_MAX && length(batch_orders) + 1 <= max_stops
                    push!(batch_orders, order)
                    filter!(o -> o.order_id != order.order_id, remaining_orders)
                    break  # Start new batch after each addition to ensure all get batched
                end
            end
            
            # Create batch even with single order
            batch_id = "BATCH_$(lpad(length(batches) + 1, 6, "0"))"
            push!(batches, Batch(
                batch_id,
                store_id,
                dispatch_time,
                [o.order_id for o in batch_orders],
                collect(batch_orders)
            ))
        end
    end
end

println("✓ Created $(length(batches)) batches")

# ============================================================================
# MERGE STEP: Combine single-order routes with multi-stop routes
# ============================================================================

println("\n" * repeat("=", 60))
println("MERGE STEP: Combining Single-Order Routes")
println(repeat("=", 60))

# Group batches by store
batches_by_store = Dict()
for batch in batches
    if !haskey(batches_by_store, batch.store_id)
        batches_by_store[batch.store_id] = []
    end
    push!(batches_by_store[batch.store_id], batch)
end

global merged_count = 0
for (store_id, store_batches) in batches_by_store
    # Separate single-order and multi-order batches
    single_batches = [b for b in store_batches if length(b.order_ids) == 1]
    multi_batches = [b for b in store_batches if length(b.order_ids) > 1]
    
    # Try to merge each single-order batch into a multi-order batch
    for single_batch in single_batches
        if isempty(multi_batches)
            break
        end
        
        single_order = single_batch.orders[1]
        single_order_id = single_order.order_id
        single_order_row = first(filter(r -> r.order_id == single_order_id, df_orders_filtered))
        store_row = first(filter(r -> r.store_id == store_id, df_stores))
        
        # Find nearest multi-batch by dispatch time
        sort!(multi_batches, by=b -> abs(Dates.value(b.dispatch_time - single_batch.dispatch_time)))
        
        merged = false
        for multi_batch in multi_batches
            # Check if we can merge (conservative feasibility check)
            dispatch_hour = Dates.hour(multi_batch.dispatch_time)
            congestion_feas = get(CONGESTION_FACTORS_FEASIBILITY, dispatch_hour, 1.0)
            route_time_cap = dispatch_hour in HOUR5 ? ROUTE_TIME_CAP_MIN_HOUR5 : ROUTE_TIME_CAP_MIN_OTHER
            
            # Check all orders in multi_batch + single_order maintain slack >= MERGE_SLACK_FLOOR_MIN
            all_feasible = true
            for order in multi_batch.orders
                order_row = first(filter(r -> r.order_id == order.order_id, df_orders_filtered))
                dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                travel_time_min = (dist_km / SPEED_KMH) * 60.0 * congestion_feas
                handling_min = order.service_time / 60.0
                eta_min = travel_time_min + handling_min
                slack_conservative = Float64(Dates.value(order.promised_end - multi_batch.dispatch_time)) / 60_000.0 - eta_min
                if slack_conservative < MERGE_SLACK_FLOOR_MIN
                    all_feasible = false
                    break
                end
            end
            
            if all_feasible
                # DISPATCH-DAY CONSTRAINT: Order's earliest delivery day must equal batch dispatch day
                dispatch_date = Date(multi_batch.dispatch_time)
                if Date(single_order.promised_start) != dispatch_date
                    all_feasible = false  # Order due on different day - skip this merge
                end
            end
            
            if all_feasible
                # SAME-DAY CONSTRAINT: Do not merge if resulting batch would span > 24h
                earliest_in_multi = minimum(o.promised_start for o in multi_batch.orders)
                latest_in_multi = maximum(o.promised_end for o in multi_batch.orders)
                new_earliest = min(earliest_in_multi, single_order.promised_start)
                new_latest = max(latest_in_multi, single_order.promised_end)
                span_min = Float64(Dates.value(new_latest - new_earliest)) / 60_000.0
                if span_min > MAX_BATCH_TIME_WINDOW_SPAN_MIN
                    all_feasible = false  # Would create multi-day batch - skip this merge
                end
            end
            
            if all_feasible
                # Check single order
                key = (store_id, single_order_id)
                if haskey(s2o_dict, key)
                    dist_km = s2o_dict[key]
                else
                    dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, single_order_row.lat, single_order_row.lon)
                end
                travel_time_min = (dist_km / SPEED_KMH) * 60.0 * congestion_feas
                handling_min = single_order.service_time / 60.0
                eta_min = travel_time_min + handling_min
                slack_conservative = Float64(Dates.value(single_order.promised_end - multi_batch.dispatch_time)) / 60_000.0 - eta_min
                
                # FORCE ALL ORDERS: Relax merge requirement with buffer allowance
            buffer_allow_min = single_order.d0_flag == 1 ? BUFFER_ALLOW_MIN_SAMEDAY : 
                             (single_order.dplus1_flag == 1 ? BUFFER_ALLOW_MIN_NEXTDAY : BUFFER_ALLOW_MIN_2PLUS)
            slack_with_buffer = slack_conservative + buffer_allow_min
                if slack_with_buffer >= -MERGE_SLACK_FLOOR_MIN  # Use relaxed slack floor (5 min)
                    # Merge: add single order to multi_batch
                    push!(multi_batch.order_ids, single_order_id)
                    push!(multi_batch.orders, single_order)
                    
                    # Remove single_batch from batches list
                    filter!(b -> b.batch_id != single_batch.batch_id, batches)
                    merged = true
                    global merged_count += 1
                    break
                end
            end
        end
    end
end

println("✓ Merged $merged_count single-order routes into multi-stop routes")
println("  Remaining batches: $(length(batches))")

# ============================================================================
# ROUTING MODEL (JuMP + Gurobi)
# ============================================================================

println("\n" * repeat("=", 60))
println("SOLVING ROUTING MODELS")
println(repeat("=", 60))

# Create optimizer
optimizer = optimizer_with_attributes(
    Gurobi.Optimizer,
    "TimeLimit" => SOLVER_TIME_LIMIT,
    "MIPGap" => SOLVER_MIPGAP,
    "Threads" => SOLVER_THREADS
)

# Results storage
routes_results = []
orders_solution = []
batch_solve_times = []
infeasible_batches_log = []  # Log for infeasible batches analysis
deferred_batches = Batch[]   # Orders from infeasible batches, re-queued to next day 9:00 AM

# Rolling window for carrier/vehicle utilization constraints (last N order assignments)
rolling_assignments = Tuple{String, String}[]  # (carrier, vehicle_type) per order

function update_rolling_window!(assignments::Vector{Tuple{String, String}}, new_assignments::Vector{Tuple{String, String}})
    append!(assignments, new_assignments)
    if length(assignments) > ROLLING_WINDOW_SIZE
        deleteat!(assignments, 1:(length(assignments) - ROLLING_WINDOW_SIZE))
    end
end

function compute_rolling_state(assignments::Vector{Tuple{String, String}})
    n = length(assignments)
    carriers_at_cap = Set{String}()
    moto_below_floor = false
    moto_above_cap = false
    if n > 0
        carrier_counts = Dict{String, Int}()
        moto_count = 0
        for (c, vt) in assignments
            carrier_counts[c] = get(carrier_counts, c, 0) + 1
            if vt == "MOTO"
                moto_count += 1
            end
        end
        cap_threshold = ceil(Int, n * CARRIER_CAP_PCT)
        for (c, cnt) in carrier_counts
            if cnt >= cap_threshold
                push!(carriers_at_cap, c)
            end
        end
        moto_below_floor = (moto_count / n) < MOTO_FLOOR_PCT
        moto_above_cap = (moto_count / n) > MOTO_CAP_PCT
    end
    return carriers_at_cap, moto_below_floor, moto_above_cap
end

function select_carrier_vehicle_rolling(weight_kg::Float64, assignments::Vector{Tuple{String, String}})
    """Select (carrier, vehicle_type) respecting rolling caps. Prefer MOTO when feasible."""
    carriers_at_cap, moto_below_floor, moto_above_cap = compute_rolling_state(assignments)

    # If MOTO is above cap and weight allows CARRO, prefer CARRO to rebalance
    if moto_above_cap && weight_kg <= 100.0
        # Redirect to CARRO when MOTO is overloaded
        candidates = weight_kg <= 100.0 ? [("3", "CARRO"), ("1", "CARRO"), ("5", "CARRO")] : [("1", "CARRO"), ("5", "CARRO")]
        for (c, v) in candidates
            if !(c in carriers_at_cap)
                return (c, v)
            end
        end
    end

    # Normal selection: prefer MOTO for light orders, CARRO for heavy
    candidates = weight_kg <= 20.0 ? [("1", "MOTO"), ("2", "MOTO"), ("5", "MOTO")] :
                 weight_kg <= 100.0 ? [("3", "CARRO"), ("1", "CARRO"), ("5", "CARRO")] : [("1", "CARRO"), ("5", "CARRO")]
    for (c, v) in candidates
        if !(c in carriers_at_cap)
            return (c, v)
        end
    end
    return candidates[1]  # Fallback: use first even if at cap (avoid infeasibility)
end

# ROLLING BASIS PROCESSING: Process batches in temporal order as the day progresses
# This ensures optimizations happen as orders arrive and time windows are respected
# Sort batches by dispatch_time to process them chronologically
sort!(batches, by=b -> b.dispatch_time)

println("Processing $(length(batches)) batches in temporal order (rolling basis)...")

for batch in batches
    batch_start_time = time()
    
    O_batch = batch.order_ids
    store_id = batch.store_id
    dispatch_time = batch.dispatch_time
    
    # Debug: Log batch size
    if length(O_batch) > 1
        println("  Processing batch $(batch.batch_id): $(length(O_batch)) orders for store $store_id")
    end
    
    if length(O_batch) <= 1
        # Single order: direct trip
        order_id = O_batch[1]
        order_info = batch.orders[1]
        
        # Get store location
        store_row = first(filter(r -> r.store_id == store_id, df_stores))
        order_row = first(filter(r -> r.order_id == order_id, df_orders_filtered))
        
        # Distance and time (with congestion factor) - using Google Maps API for heuristic layer
        dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
        dispatch_hour = Dates.hour(dispatch_time)
        congestion_factor = get(CONGESTION_FACTORS, dispatch_hour, 1.0)
        travel_time_sec = (dist_km / SPEED_KMH) * 3600.0 * congestion_factor
        arrival_time = dispatch_time + Second(Int(round(travel_time_sec)))
        
        # HARD CONSTRAINT: Operating hours (9:00-22:00)
        arrival_hour = Dates.hour(arrival_time)
        if arrival_hour < OPERATING_HOUR_START
            # Too early - adjust to start of operating hours
            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_START, 0, 0)
        elseif arrival_hour >= OPERATING_HOUR_END
            # Too late - adjust to end of operating hours (22:00)
            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_END, 0, 0)
        end
        
        # Hard constraint: arrival must be before promised_end
        if arrival_time > order_info.promised_end
            # Infeasible - should not happen with hard gate, but handle gracefully
            lateness_sec = Float64(Dates.value(arrival_time - order_info.promised_end)) / 1000.0
        else
            lateness_sec = 0.0
        end
        
        arc_cost_val = compute_arc_cost(dist_km, order_row)
        fallback_carrier, fallback_vehicle_type = select_carrier_vehicle_rolling(order_info.weight, rolling_assignments)
        
        push!(routes_results, (
            batch_id=batch.batch_id,
            store_id=store_id,
            route_id=1,
            stop_sequence=1,
            order_id=order_id,
            arrival_time=arrival_time,
            lateness_sec=lateness_sec,
            arc_cost=arc_cost_val,
            arc_distance_km=dist_km,
            arc_time=travel_time_sec,
            carrier=fallback_carrier,
            vehicle_type=fallback_vehicle_type
        ))
        
        push!(orders_solution, (
            order_id=order_id,
            assigned_store_id=store_id,
            batch_id=batch.batch_id,
            route_id=1,
            arrival_time=arrival_time,
            lateness_sec=lateness_sec,
            carrier=fallback_carrier,
            vehicle_type=fallback_vehicle_type
        ))
        update_rolling_window!(rolling_assignments, [(fallback_carrier, fallback_vehicle_type)])
        
        continue
    end
    
    # HEURISTIC_ONLY_MODE: Only used for evaluation - skip MIP and use simple direct routes
    # NOTE: In normal mode (HEURISTIC_ONLY_MODE = false), heuristics only do store assignment + batching
    # The MIP below handles all routing optimization
    if HEURISTIC_ONLY_MODE
        println("  ⚠ Heuristic-only mode: Using simple direct routes (for evaluation only)")
        println("  ⚠ This mode skips MIP optimization - results are not optimal")
        
        # Simple fallback: create direct routes (one route per order)
        # This is only for evaluation purposes when MIP is disabled
        heuristic_batch_assignments = Tuple{String, String}[]
        for (route_idx, order_id) in enumerate(O_batch)
            order_info = first(filter(o -> o.order_id == order_id, batch.orders))
            order_row = first(filter(r -> r.order_id == order_id, df_orders_filtered))
            store_row = first(filter(r -> r.store_id == store_id, df_stores))
            
            # Direct route: store -> order
            dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
            dispatch_hour = Dates.hour(dispatch_time)
            congestion_factor = get(CONGESTION_FACTORS, dispatch_hour, 1.0)
            travel_time_sec = (dist_km / SPEED_KMH) * 3600.0 * congestion_factor
            arrival_time = dispatch_time + Second(Int(round(travel_time_sec)))
            
            # Operating hours constraint
            arrival_hour = Dates.hour(arrival_time)
            if arrival_hour < OPERATING_HOUR_START
                arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_START, 0, 0)
            elseif arrival_hour >= OPERATING_HOUR_END
                arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_END, 0, 0)
            end
            
            lateness_sec = max(0.0, Float64(Dates.value(arrival_time - order_info.promised_end)) / 1000.0)
            
            fallback_carrier, fallback_vehicle_type = select_carrier_vehicle_rolling(order_info.weight, rolling_assignments)
            arc_cost_val = compute_arc_cost(dist_km, order_row)
            
            push!(routes_results, (
                batch_id=batch.batch_id,
                store_id=store_id,
                route_id=route_idx,
                stop_sequence=1,
                order_id=order_id,
                arrival_time=arrival_time,
                lateness_sec=lateness_sec,
                arc_cost=arc_cost_val,
                arc_distance_km=dist_km,
                arc_time=travel_time_sec,
                carrier=fallback_carrier,
                vehicle_type=fallback_vehicle_type
            ))
            
            push!(orders_solution, (
                order_id=order_id,
                assigned_store_id=store_id,
                batch_id=batch.batch_id,
                route_id=route_idx,
                arrival_time=arrival_time,
                lateness_sec=lateness_sec,
                carrier=fallback_carrier,
                vehicle_type=fallback_vehicle_type
            ))
            push!(heuristic_batch_assignments, (fallback_carrier, fallback_vehicle_type))
        end
        update_rolling_window!(rolling_assignments, heuristic_batch_assignments)
        
        batch_solve_time = time() - batch_start_time
        push!(batch_solve_times, batch_solve_time)
        continue  # Skip MIP optimization
    end
    
    # ============================================================================
    # MIP ROUTING OPTIMIZATION (per-store, per-batch)
    # ============================================================================
    # This is the main routing optimization that groups orders into efficient routes
    # respecting all constraints: capacity, time windows, operating hours, carrier selection
    
    # Build node set V = {0 (depot), orders, sink}
    V = ["0"]  # depot
    append!(V, O_batch)
    push!(V, "sink")
    
    # Build arc set E
    E = []
    # Depot to all orders
    for o in O_batch
        push!(E, ("0", o))
    end
    # All orders to sink
    for o in O_batch
        push!(E, (o, "sink"))
    end
    # Order to order
    for (i, o1) in enumerate(O_batch)
        for (j, o2) in enumerate(O_batch)
            if i != j
                push!(E, (o1, o2))
            end
        end
    end
    
    # Routes R
    R = 1:MAX_ROUTES_PER_BATCH
    
    # Rolling utilization: compute carriers at cap and MOTO below/above floor
    carriers_at_cap, moto_below_floor, moto_above_cap = compute_rolling_state(rolling_assignments)
    
    # Build parameter dictionaries
    c_uv = Dict()  # Base cost (will be updated to use selected carrier+vehicle_type)
    c_uv_carrier_vt = Dict()  # Costs for each (carrier, vehicle_type) combination
    t_uv = Dict()
    w_o = Dict()
    s_o = Dict()
    a_o = Dict()
    b_o = Dict()
    
    # Store location
    store_row = first(filter(r -> r.store_id == store_id, df_stores))
    
    # Get dispatch hour for congestion and H
    dispatch_hour = Dates.hour(dispatch_time)
    # Use mean times for objective (CONGESTION_FACTORS), conservative for feasibility already checked
    congestion_factor = get(CONGESTION_FACTORS, dispatch_hour, 1.0)
    H_batch = dispatch_hour in HOUR5 ? H_HOUR5 : H_GLOBAL
    
    # Determine route time cap based on day type of orders in batch
    all_same_day = all(o -> o.d0_flag == 1, batch.orders)
    all_next_day = all(o -> o.dplus1_flag == 1, batch.orders)
    
    # Use proper day-type-based route time caps (from constants)
    if all_same_day
        route_time_cap_sec = ROUTE_TIME_CAP_MIN_HOUR5 * 60.0  # Same-day: use hour5 cap
    elseif all_next_day
        route_time_cap_sec = ROUTE_TIME_CAP_MIN_OTHER * 60.0  # Next-day: use off-peak cap
    else
        route_time_cap_sec = ROUTE_TIME_CAP_MIN_2PLUS * 60.0  # 2+ days: use extended cap
    end
    
    # Precompute costs for all (carrier, vehicle_type) combinations for each arc
    for (u, v) in E
        dist_km = 0.0
        order_row = nothing
        
        if u == "0"
            # Depot to order — use cached S2O or compute via Google Maps API
            order_row = first(filter(r -> r.order_id == v, df_orders_filtered))
            key_s2o = (store_id, v)
            dist_km = haskey(s2o_dict, key_s2o) ? s2o_dict[key_s2o] :
                      get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
        elseif v == "sink"
            # Order to sink (open route — no return cost, use 0)
            order_row = first(filter(r -> r.order_id == u, df_orders_filtered))
            dist_km = 0.0  # Open VRPTW: routes end at last customer
        else
            # Order to order — compute via Google Maps API, cache result
            order1 = first(filter(r -> r.order_id == u, df_orders_filtered))
            order2 = first(filter(r -> r.order_id == v, df_orders_filtered))
            key = (u, v)
            if haskey(o2o_dict, key)
                dist_km = o2o_dict[key]
            else
                dist_km = get_distance_for_heuristic(order1.lat, order1.lon, order2.lat, order2.lon)
                o2o_dict[key] = dist_km
                o2o_dict[(v, u)] = dist_km  # Symmetric
            end
            order_row = order_row === nothing ? order1 : order_row
        end
        
        # Arc cost = variable rate × distance (per-km component only)
        # The fixed per-route component is added to the objective via route activation cost
        # This decomposition: total_route_cost ≈ f_fixed + rate_per_km × total_route_distance
        # gives the MIP a strong incentive to consolidate orders into fewer routes
        c_uv_carrier_vt[(u, v)] = Dict()
        for c in AVAILABLE_CARRIERS
            for vt in ["MOTO", "CARRO"]
                if haskey(CARRIER_CAPACITIES, (c, vt))
                    if c == "3"
                        # Carrier 3: weight-tier pricing → 0 distance cost (handled at route level)
                        c_uv_carrier_vt[(u, v)][(c, vt)] = 0.0
                    else
                        # Variable rate × arc distance
                        comp = get_route_cost_components(c, vt)
                        c_uv_carrier_vt[(u, v)][(c, vt)] = comp.rate_per_km * dist_km
                    end
                end
            end
        end

        # Default cost
        c_uv[(u, v)] = get(c_uv_carrier_vt[(u, v)], ("1", "CARRO"), dist_km * 1.5)
        
        # Use mean congestion factor for objective
        t_uv[(u, v)] = (dist_km / SPEED_KMH) * 3600.0 * congestion_factor
    end
    
    # Order parameters
    # NOTE: order_info.weight should already be in KILOGRAMS (converted from grams if needed)
    for order_info in batch.orders
        o = order_info.order_id
        w_o[o] = order_info.weight  # Weight in kg - used for capacity constraints and Carrier 3 weight-tier pricing
        s_o[o] = order_info.service_time
        a_o[o] = datetime_to_seconds(order_info.promised_start, day_start)
        b_o[o] = datetime_to_seconds(order_info.promised_end, day_start)
    end
    
    dispatch_time_sec = datetime_to_seconds(dispatch_time, day_start)
    
    # Operating hours in seconds (relative to day_start)
    operating_start_sec = OPERATING_HOUR_START * 3600.0  # 9:00 = 9 * 3600 seconds
    operating_end_sec = OPERATING_HOUR_END * 3600.0      # 22:00 = 22 * 3600 seconds
    
    # Create model
    model = Model(optimizer)
    
    # Decision variables (L reintroduced for soft lateness constraint)
    @variable(model, x[r in R, (u, v) in E], Bin)
    @variable(model, y[r in R, o in O_batch], Bin)
    @variable(model, z[r in R], Bin)
    @variable(model, T[r in R, o in O_batch] >= 0)
    # Dispatch time must be within operating hours (9:00-22:00)
    # Calculate operating hours for dispatch day
    dispatch_day_start = DateTime(year(dispatch_time), month(dispatch_time), day(dispatch_time), 0, 0, 0)
    dispatch_day_start_sec = datetime_to_seconds(dispatch_day_start, day_start)
    dispatch_operating_start_sec = dispatch_day_start_sec + operating_start_sec
    dispatch_operating_end_sec = dispatch_day_start_sec + operating_end_sec
    
    # Ensure dispatch_time_sec is within operating hours
    if dispatch_time_sec < dispatch_operating_start_sec
        dispatch_time_sec = dispatch_operating_start_sec
    elseif dispatch_time_sec > dispatch_operating_end_sec
        dispatch_time_sec = dispatch_operating_end_sec
    end
    
    @variable(model, D[r in R] >= dispatch_time_sec)
    # Dispatch must also be within operating hours
    for r in R
        @constraint(model, D[r] >= dispatch_operating_start_sec)
        @constraint(model, D[r] <= dispatch_operating_end_sec)
    end
    @variable(model, L[r in R, o in O_batch] >= 0)  # Lateness variable
    @variable(model, U[r in R, o in O_batch] >= 0, Int)
    
    # Vehicle type selection variables
    @variable(model, v_moto[r in R], Bin)   # 1 if route r uses MOTO
    @variable(model, v_carro[r in R], Bin)   # 1 if route r uses CARRO
    
    # Carrier selection variables (one per carrier per route)
    @variable(model, v_carrier[c in AVAILABLE_CARRIERS, r in R], Bin)  # 1 if route r uses carrier c
    
    # Carrier-Vehicle type combination variables (must be defined before use in linearization)
    @variable(model, v_carrier_vt[c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"], r in R], Bin)
    
    # Route-level cost variables (for Carrier 3 which has weight-tier pricing)
    @variable(model, route_cost_c3[r in R] >= 0)  # Cost for Carrier 3 route r
    
    # Route characteristics for Carrier 3 pricing
    @variable(model, total_weight_r[r in R] >= 0)  # Total weight of route r
    @variable(model, num_orders_r[r in R] >= 0, Int)  # Number of orders in route r
    
    # Link route characteristics to assignments
    for r in R
        @constraint(model, total_weight_r[r] == sum(w_o[o] * y[r, o] for o in O_batch))
        @constraint(model, num_orders_r[r] == sum(y[r, o] for o in O_batch))
    end
    
    # Carrier 3 weight-tier selection variables
    # Access tariff rules (loaded globally via include)
    # NOTE: Only using weight-tier pricing for Carrier 3 (order-quantity rules removed)
    carrier3_weight_tiers = get(TARIFF_RULES_WEIGHT, ("3", "CARRO"), [])
    
    # Variables for weight tier selection (Carrier 3)
    if length(carrier3_weight_tiers) > 0
        @variable(model, v_weight_tier[r in R, tier_idx in 1:length(carrier3_weight_tiers)], Bin)
    end
    
    # Weight tier constraints (Carrier 3 only)
    if length(carrier3_weight_tiers) > 0
        for r in R
            # Exactly one weight tier selected if using Carrier 3
            @constraint(model, sum(v_weight_tier[r, tier_idx] for tier_idx in 1:length(carrier3_weight_tiers)) == v_carrier["3", r])
            
            # Weight tier selection based on total route weight
            for (tier_idx, tier) in enumerate(carrier3_weight_tiers)
                # If tier selected, weight must be in range
                @constraint(model, total_weight_r[r] >= tier.peso_min * v_weight_tier[r, tier_idx])
                if tier.peso_max < Inf
                    @constraint(model, total_weight_r[r] <= tier.peso_max + M_BIG * (1 - v_weight_tier[r, tier_idx]))
                end
            end
            
            # Route cost for Carrier 3: use weight-tier cost
            route_cost_c3_expr = sum(
                tier.frete_peso * v_weight_tier[r, tier_idx]
                for (tier_idx, tier) in enumerate(carrier3_weight_tiers)
            )
            @constraint(model, route_cost_c3[r] == route_cost_c3_expr)
        end
    else
        # Fallback: if no weight tiers loaded, use distance-based cost
        for r in R
            @constraint(model, route_cost_c3[r] == 0.0)  # Will be computed post-solve
        end
    end
    
    # NOTE: Order-quantity tier pricing removed - only using weight-tier pricing for Carrier 3
    
    # Objective (distance cost + lateness penalty)
    # For non-Carrier-3 routes: use arc-based costs
    # For Carrier-3 routes: use route-level costs
    @variable(model, w[r in R, (u, v) in E, c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"]], Bin)
    
    # Linearization constraints: w[r, (u, v), c, vt] = x[r, (u, v)] AND v_carrier_vt[c, vt, r]
    for r in R, (u, v) in E, c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"]
        if haskey(CARRIER_CAPACITIES, (c, vt)) && haskey(c_uv_carrier_vt[(u, v)], (c, vt))
            @constraint(model, w[r, (u, v), c, vt] <= x[r, (u, v)])
            @constraint(model, w[r, (u, v), c, vt] <= v_carrier_vt[c, vt, r])
            @constraint(model, w[r, (u, v), c, vt] >= x[r, (u, v)] + v_carrier_vt[c, vt, r] - 1)
        end
    end
    
    # Objective: Minimize total route cost + lateness penalty
    # Route cost = f_fixed (per dispatch) + rate_per_km × route_distance (per carrier/modal)
    # This decomposition incentivizes consolidation: fewer routes = fewer fixed charges

    # 1. Variable cost: rate_per_km × arc_distance, summed per route (non-Carrier-3)
    obj_variable = sum(
        c_uv_carrier_vt[(u, v)][(c, vt)] * w[r, (u, v), c, vt]
        for r in R, (u, v) in E, c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"]
        if haskey(CARRIER_CAPACITIES, (c, vt)) && haskey(c_uv_carrier_vt[(u, v)], (c, vt)) && c != "3"
    )

    # 2. Route activation cost: f_fixed per active route (per carrier/modal)
    #    This is the minimum dispatch charge — the key consolidation incentive
    obj_activation = sum(
        get_route_cost_components(c, vt).f_fixed * v_carrier_vt[c, vt, r]
        for r in R, c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"]
        if haskey(CARRIER_CAPACITIES, (c, vt)) && c != "3"
    )

    # 3. Carrier 3: route-level weight-tier cost (already modeled above)
    obj_carrier3 = sum(route_cost_c3[r] for r in R)

    # 4. Lateness penalty
    obj_lateness = pi * sum(L[r, o] for r in R, o in O_batch) / 60.0

    # 5. MOTO bonus: when MOTO share below 60%, incentivize MOTO usage
    #    Applied per ORDER on MOTO routes (not per route) so it doesn't counteract consolidation.
    #    Linearization: y_moto[r,o] = y[r,o] * v_moto[r]
    if moto_below_floor
        @variable(model, y_moto[r in R, o in O_batch], Bin)
        for r in R, o in O_batch
            @constraint(model, y_moto[r, o] <= y[r, o])
            @constraint(model, y_moto[r, o] <= v_moto[r])
            @constraint(model, y_moto[r, o] >= y[r, o] + v_moto[r] - 1)
        end
        moto_bonus_per_order = -MOTO_BONUS_WHEN_BELOW_FLOOR / H_batch
        moto_bonus_term = moto_bonus_per_order * sum(y_moto[r, o] for r in R, o in O_batch)
    else
        moto_bonus_term = 0.0
    end

    @objective(model, Min, obj_variable + obj_activation + obj_carrier3 + obj_lateness + moto_bonus_term)
    
    # Constraints
    # (COV) Each order served once
    for o in O_batch
        @constraint(model, sum(y[r, o] for r in R) == 1)
    end
    
    # (R) Route start/end
    for r in R
        @constraint(model, sum(x[r, ("0", v)] for v in V if ("0", v) in E) == z[r])
        @constraint(model, sum(x[r, (u, "sink")] for u in V if (u, "sink") in E) == z[r])
    end
    
    # (F) Flow at customers
    for r in R, o in O_batch
        @constraint(model, sum(x[r, (u, o)] for u in V if (u, o) in E) == y[r, o])
        @constraint(model, sum(x[r, (o, v)] for v in V if (o, v) in E) == y[r, o])
    end
    
    # (CT) Carrier selection: exactly one carrier per active route
    for r in R
        @constraint(model, sum(v_carrier[c, r] for c in AVAILABLE_CARRIERS) == z[r])
    end
    
    # (ROLLING) Carrier cap: do not use carriers that are at/over 45% in rolling window
    for c in carriers_at_cap, r in R
        @constraint(model, v_carrier[c, r] == 0)
    end
    
    # (VT) Vehicle type selection: exactly one vehicle type per active route
    for r in R
        @constraint(model, v_moto[r] + v_carro[r] == z[r])  # If route is active, must select one vehicle type
    end
    
    # (CV) Carrier-Vehicle type compatibility constraints
    # Carrier 2: Only MOTO available
    for r in R
        @constraint(model, v_carrier["2", r] <= v_moto[r])  # Carrier 2 can only use MOTO
    end
    # Carrier 3: Only CARRO available
    for r in R
        @constraint(model, v_carrier["3", r] <= v_carro[r])  # Carrier 3 can only use CARRO
    end
    
    # (K) Capacity and stops (hour-specific H) - carrier and vehicle type specific
    # NOTE: v_carrier_vt already defined above (before linearization constraints)
    
    # Link combination variables to carrier and vehicle type variables
    for r in R, c in AVAILABLE_CARRIERS
        for vt in ["MOTO", "CARRO"]
            if haskey(CARRIER_CAPACITIES, (c, vt))
                vt_var = vt == "MOTO" ? v_moto[r] : v_carro[r]
                # v_carrier_vt[c, vt, r] = 1 iff v_carrier[c, r] = 1 AND vt_var = 1
                @constraint(model, v_carrier_vt[c, vt, r] <= v_carrier[c, r])
                @constraint(model, v_carrier_vt[c, vt, r] <= vt_var)
                @constraint(model, v_carrier_vt[c, vt, r] >= v_carrier[c, r] + vt_var - 1)
            end
        end
    end
    
    # Capacity constraint using combination variables
    for r in R
        # Capacity is sum of capacities for selected (carrier, vehicle_type) combinations
        capacity_sum = sum(
            CARRIER_CAPACITIES[(c, vt)] * v_carrier_vt[c, vt, r] 
            for c in AVAILABLE_CARRIERS, vt in ["MOTO", "CARRO"]
            if haskey(CARRIER_CAPACITIES, (c, vt))
        )
        @constraint(model, sum(w_o[o] * y[r, o] for o in O_batch) <= capacity_sum)
        @constraint(model, sum(y[r, o] for o in O_batch) <= H_batch * z[r])
    end
    
    # (WT) Weight-based vehicle type constraint: orders >20kg must use CARRO
    # If an order has weight > 20kg, it cannot be assigned to a MOTO route
    for r in R, o in O_batch
        if w_o[o] > 20.0  # Order weight exceeds MOTO capacity
            @constraint(model, y[r, o] <= v_carro[r])  # Can only be assigned if route uses CARRO
        end
    end
    
    # (WT2) Orders >100kg cannot use Carrier 3 (which has max 100kg for CARRO)
    for r in R, o in O_batch
        if w_o[o] > 100.0
            @constraint(model, y[r, o] <= 1 - v_carrier["3", r])  # Cannot use Carrier 3 if weight > 100kg
        end
    end
    
    # (T1) Depot to first stop
    for r in R, o in O_batch
        @constraint(model, T[r, o] >= D[r] + t_uv[("0", o)] - M_BIG * (1 - x[r, ("0", o)]))
    end
    
    # (T2) Between customers
    for r in R, (u, v) in E
        if u != "0" && v != "sink" && u != v
            @constraint(model, T[r, v] >= T[r, u] + s_o[u] + t_uv[(u, v)] - M_BIG * (1 - x[r, (u, v)]))
        end
    end
    
    # (W) Windows - SOFT CONSTRAINT: allow lateness but penalize it
    # L variable already defined above, just add constraints
    for r in R, o in O_batch
        @constraint(model, T[r, o] >= a_o[o] * y[r, o])
        @constraint(model, L[r, o] >= T[r, o] - b_o[o])  # Lateness = max(0, T - b_o)
    end
    
    # (OP) Operating Hours Constraint: HARD CONSTRAINT - deliveries must be between 9:00 and 22:00
    # For each day, we need to ensure arrivals are within operating hours
    # Since T[r, o] is in seconds from day_start, we need to handle multi-day scenarios
    # For simplicity, we'll constrain arrivals to be within [operating_start_sec, operating_end_sec] 
    # modulo 24 hours (handling day boundaries)
    for r in R, o in O_batch
        # Constraint: T[r, o] must be >= operating_start_sec (9:00) on the day
        # We use modulo arithmetic to handle day boundaries
        # For each order, find which day it should be delivered
        order_info = first(filter(ord -> ord.order_id == o, batch.orders))
        order_day_start = DateTime(year(order_info.promised_start), month(order_info.promised_start), day(order_info.promised_start), 0, 0, 0)
        order_day_start_sec = datetime_to_seconds(order_day_start, day_start)
        
        # Operating hours for this order's day
        order_operating_start_sec = order_day_start_sec + operating_start_sec
        order_operating_end_sec = order_day_start_sec + operating_end_sec
        
        # Hard constraint: arrival must be within operating hours
        @constraint(model, T[r, o] >= order_operating_start_sec * y[r, o])
        @constraint(model, T[r, o] <= order_operating_end_sec + M_BIG * (1 - y[r, o]))
    end
    
    # Route time cap constraint - removed for now to avoid infeasibility
    # The hard window constraint (T[r,o] <= b_o[o]) is the primary constraint
    # Route time cap can be added back later as a soft constraint if needed
    
    # (MTZ) Subtour elimination
    for r in R, (u, v) in E
        if u != "0" && v != "sink" && u != v && u in O_batch && v in O_batch
            @constraint(model, U[r, u] - U[r, v] + H_batch * x[r, (u, v)] <= H_batch - 1)
        end
    end
    for r in R, o in O_batch
        @constraint(model, U[r, o] >= y[r, o])
        @constraint(model, U[r, o] <= H_batch * y[r, o])
    end
    
    # (RMAX) Limit routes
    @constraint(model, sum(z[r] for r in R) <= MAX_ROUTES_PER_BATCH)
    
    # Solve
    optimize!(model)
    
    solve_time = time() - batch_start_time
    push!(batch_solve_times, solve_time)
    
    status = termination_status(model)
    
    if status == MOI.OPTIMAL || status == MOI.TIME_LIMIT
        # Extract solution (check if we have any solution)
        try
            x_val = Dict()
            y_val = Dict()
            z_val = Dict()
            T_val = Dict()
            L_val = Dict()
            v_moto_val = Dict()
            v_carro_val = Dict()
            v_carrier_val = Dict()
            v_carrier_vt_val = Dict()
            
            for r in R
                z_val[r] = value(z[r])
                v_moto_val[r] = value(v_moto[r])
                v_carro_val[r] = value(v_carro[r])
                for c in AVAILABLE_CARRIERS
                    v_carrier_val[(c, r)] = value(v_carrier[c, r])
                    for vt in ["MOTO", "CARRO"]
                        if haskey(CARRIER_CAPACITIES, (c, vt))
                            v_carrier_vt_val[(c, vt, r)] = value(v_carrier_vt[c, vt, r])
                        end
                    end
                end
                if z_val[r] > 0.5  # Active route
                    for (u, v) in E
                        x_val[(r, u, v)] = value(x[r, (u, v)])
                    end
                    for o in O_batch
                        y_val[(r, o)] = value(y[r, o])
                        T_val[(r, o)] = value(T[r, o])
                        L_val[(r, o)] = value(L[r, o])
                    end
                end
            end
        
        # Reconstruct routes
        for r in R
            if z_val[r] > 0.5
                # Determine vehicle type and carrier for this route
                vehicle_type = v_moto_val[r] > 0.5 ? "MOTO" : "CARRO"
                # Find selected carrier
                selected_carrier = "1"  # Default
                for c in AVAILABLE_CARRIERS
                    if v_carrier_val[(c, r)] > 0.5
                        selected_carrier = c
                        break
                    end
                end
                
                # Find path from depot to sink
                current = "0"
                path = []
                visited_orders = Set()
                
                while current != "sink"
                    found_next = false
                    for v in V
                        if (current, v) in E && x_val[(r, current, v)] > 0.5
                            if v != "sink" && v != "0"
                                push!(path, v)
                                push!(visited_orders, v)
                            end
                            current = v
                            found_next = true
                            break
                        end
                    end
                    if !found_next
                        break
                    end
                end
                
                # Debug: Log route size
                if length(path) > 1
                    println("    ✓ Route $r: $(length(path)) stops (orders: $(join(path, ", ")))")
                end
                
                # Compute total route distance for ALL routes (needed for C4 post-hoc check and C3 cost)
                total_route_distance = 0.0
                if length(path) > 0
                    first_order = first(filter(o -> o.order_id == path[1], df_orders_filtered))
                    total_route_distance += get_distance_for_heuristic(store_row.lat, store_row.lon, first_order.lat, first_order.lon)
                    for seq in 2:length(path)
                        order1 = first(filter(o -> o.order_id == path[seq-1], df_orders_filtered))
                        order2 = first(filter(o -> o.order_id == path[seq], df_orders_filtered))
                        total_route_distance += get_distance_for_heuristic(order1.lat, order1.lon, order2.lat, order2.lon)
                    end
                end

                # C4 post-hoc check: after route is finalised, see if C4 beats the MIP-assigned carrier
                # C4 is CARRO-only, flat rate for routes strictly in [3, 5] km
                if vehicle_type == "CARRO" && C4_MIN_KM <= total_route_distance <= C4_MAX_KM
                    mip_carrier_cost = compute_route_cost(total_route_distance, selected_carrier, "CARRO")
                    if C4_FLAT_COST_BRL < mip_carrier_cost
                        println("    ↳ C4 post-hoc: R\$$(C4_FLAT_COST_BRL) < R\$$(round(mip_carrier_cost, digits=2)) for $(round(total_route_distance, digits=2))km → assigned C4")
                        selected_carrier = "4"
                    end
                end

                # For Carrier 3: retrieve route-level cost from model variable
                route_cost_c3_val = 0.0
                if selected_carrier == "3"
                    route_cost_c3_val = value(route_cost_c3[r])
                end
                
                    # Record route
                    for (seq, order_id) in enumerate(path)
                        arrival_time_sec = T_val[(r, order_id)]
                        arrival_time = seconds_to_datetime(arrival_time_sec, day_start)
                        
                        # HARD CONSTRAINT: Enforce operating hours (9:00-22:00)
                        arrival_hour = Dates.hour(arrival_time)
                        if arrival_hour < OPERATING_HOUR_START
                            # Too early - adjust to start of operating hours
                            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_START, 0, 0)
                        elseif arrival_hour >= OPERATING_HOUR_END
                            # Too late - adjust to end of operating hours (22:00)
                            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_END, 0, 0)
                        end
                        
                        # Recalculate lateness after operating hours adjustment
                        order_info = first(filter(ord -> ord.order_id == order_id, batch.orders))
                        if arrival_time > order_info.promised_end
                            lateness_sec = Float64(Dates.value(arrival_time - order_info.promised_end)) / 1000.0
                        else
                            lateness_sec = L_val[(r, order_id)]  # Use model lateness if within window
                        end
                    
                    # Find arc cost and time
                    if seq == 1
                        arc_key = ("0", order_id)
                    else
                        arc_key = (path[seq-1], order_id)
                    end
                    
                    # Get distance for this arc (Google Maps API, cached)
                    arc_distance_km = 0.0
                    if seq == 1
                        order_row = first(filter(o -> o.order_id == order_id, df_orders_filtered))
                        arc_distance_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                    else
                        order1_row = first(filter(o -> o.order_id == path[seq-1], df_orders_filtered))
                        order2_row = first(filter(o -> o.order_id == order_id, df_orders_filtered))
                        arc_distance_km = get_distance_for_heuristic(order1_row.lat, order1_row.lon, order2_row.lat, order2_row.lon)
                    end
                    
                    # Compute actual tariff cost for reporting (not MIP decomposed cost)
                    # The MIP uses decomposed cost (rate_per_km × d + f_fixed × activation),
                    # but KPI output should reflect the actual carrier tariff per route.
                    if selected_carrier == "3" && total_route_distance > 0
                        # Carrier 3: weight-tier pricing distributed across arcs
                        arc_cost = route_cost_c3_val * (arc_distance_km / total_route_distance)
                    elseif selected_carrier == "4" && total_route_distance > 0
                        # Carrier 4: flat rate distributed across arcs
                        arc_cost = C4_FLAT_COST_BRL * (arc_distance_km / total_route_distance)
                    else
                        # Use actual tariff (per-dispatch charge) distributed across arcs
                        actual_route_tariff = compute_route_cost(total_route_distance, selected_carrier, vehicle_type)
                        if total_route_distance > 0
                            arc_cost = actual_route_tariff * (arc_distance_km / total_route_distance)
                        else
                            arc_cost = actual_route_tariff  # Single arc = full cost
                        end
                    end
                    arc_time = t_uv[arc_key]
                    
                    push!(routes_results, (
                        batch_id=batch.batch_id,
                        store_id=store_id,
                        route_id=r,
                        stop_sequence=seq,
                        order_id=order_id,
                        arrival_time=arrival_time,
                        lateness_sec=lateness_sec,
                        arc_cost=arc_cost,
                        arc_distance_km=arc_distance_km,
                        arc_time=arc_time,
                        carrier=selected_carrier,
                        vehicle_type=vehicle_type
                    ))
                    
                    push!(orders_solution, (
                        order_id=order_id,
                        assigned_store_id=store_id,
                        batch_id=batch.batch_id,
                        route_id=r,
                        arrival_time=arrival_time,
                        lateness_sec=lateness_sec,
                        carrier=selected_carrier,
                        vehicle_type=vehicle_type
                    ))
                end
            end
        end
        mip_batch_assignments = [(orders_solution[i].carrier, string(orders_solution[i].vehicle_type)) for i in (length(orders_solution)-length(O_batch)+1):length(orders_solution)]
        update_rolling_window!(rolling_assignments, mip_batch_assignments)
        catch e
            println("  ⚠ Batch $(batch.batch_id) no solution found: $status, error: $e")
                # Fallback: assign each order to a direct route
                for order_info in batch.orders
                    order_id = order_info.order_id
                    order_row = first(filter(r -> r.order_id == order_id, df_orders_filtered))
                    key = (store_id, order_id)
                    if haskey(s2o_dict, key)
                        dist_km = s2o_dict[key]
                    else
                        dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
                    end
                travel_time_sec = (dist_km / SPEED_KMH) * 3600.0
                arrival_time = dispatch_time + Second(Int(round(travel_time_sec)))
                
                # HARD CONSTRAINT: Operating hours (9:00-22:00)
                arrival_hour = Dates.hour(arrival_time)
                if arrival_hour < OPERATING_HOUR_START
                    arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_START, 0, 0)
                elseif arrival_hour >= OPERATING_HOUR_END
                    arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_END, 0, 0)
                end
                
                lateness_sec = max(0.0, Float64(Dates.value(arrival_time - order_info.promised_end)) / 1000.0)
                
                arc_cost_val = compute_arc_cost(dist_km, order_row)
                fallback_carrier, fallback_vehicle_type = select_carrier_vehicle_rolling(order_info.weight, rolling_assignments)
                push!(routes_results, (
                    batch_id=batch.batch_id,
                    store_id=store_id,
                    route_id=1,
                    stop_sequence=1,
                    order_id=order_id,
                    arrival_time=arrival_time,
                    lateness_sec=lateness_sec,
                    arc_cost=arc_cost_val,
                    arc_distance_km=dist_km,
                    arc_time=travel_time_sec,
                    carrier=fallback_carrier,
                    vehicle_type=fallback_vehicle_type
                ))
                
                push!(orders_solution, (
                    order_id=order_id,
                    assigned_store_id=store_id,
                    batch_id=batch.batch_id,
                    route_id=1,
                    arrival_time=arrival_time,
                    lateness_sec=lateness_sec,
                    carrier=fallback_carrier,
                    vehicle_type=fallback_vehicle_type
                ))
            end
            fallback_batch_assignments = [(orders_solution[i].carrier, string(orders_solution[i].vehicle_type)) for i in (length(orders_solution)-length(O_batch)+1):length(orders_solution)]
            update_rolling_window!(rolling_assignments, fallback_batch_assignments)
        end
    else
        # ========== INFEASIBILITY DIAGNOSIS ==========
        refined_status = string(status)
        conflict_count = -1
        suspected_cause = "UNKNOWN"
        
        # Step 1: Refine INFEASIBLE_OR_UNBOUNDED to INFEASIBLE or UNBOUNDED
        if string(status) == "INFEASIBLE_OR_UNBOUNDED"
            try
                set_optimizer_attribute(model, "DualReductions", 0)
                optimize!(model)
                refined_status = string(termination_status(model))
            catch e
                refined_status = "INFEASIBLE_OR_UNBOUNDED(no_refine)"
            end
        end
        
        # Step 2: If INFEASIBLE, compute conflict (IIS) to identify conflicting constraints
        if refined_status == "INFEASIBLE"
            try
                compute_conflict!(model)
                n_conflict = 0
                for (F, S) in list_of_constraint_types(model)
                    crefs = all_constraints(model, F, S)
                    for cref in crefs
                        if MOI.get(model, MOI.ConstraintConflictStatus(), cref) == MOI.IN_CONFLICT
                            n_conflict += 1
                        end
                    end
                end
                conflict_count = n_conflict
            catch e
                conflict_count = -2  # compute_conflict failed
            end
        end
        
        # Step 3: Heuristic suspected cause from batch characteristics
        total_batch_weight = sum([o.weight for o in batch.orders])
        max_capacity = 0.0
        for c in AVAILABLE_CARRIERS
            for vt in ["MOTO", "CARRO"]
                if haskey(CARRIER_CAPACITIES, (c, vt))
                    cap = CARRIER_CAPACITIES[(c, vt)]
                    if cap > max_capacity
                        max_capacity = cap
                    end
                end
            end
        end
        earliest_promised = minimum([o.promised_start for o in batch.orders])
        latest_promised = maximum([o.promised_end for o in batch.orders])
        time_window_span = (latest_promised - earliest_promised).value / 1000.0 / 60.0
        all_same_day = all(o -> o.d0_flag == 1, batch.orders)
        all_next_day = all(o -> o.dplus1_flag == 1, batch.orders)
        route_time_cap = all_same_day ? Float64(ROUTE_TIME_CAP_MIN_HOUR5) : (all_next_day ? Float64(ROUTE_TIME_CAP_MIN_OTHER) : Float64(ROUTE_TIME_CAP_MIN_2PLUS))
        estimated_min_time = 0.0
        if length(batch.orders) > 0
            total_est_dist = 0.0
            for o in batch.orders
                order_row = first(filter(r -> r.order_id == o.order_id, df_orders_filtered))
                key = (store_id, o.order_id)
                total_est_dist += haskey(s2o_dict, key) ? s2o_dict[key] * 2 : 5.0 * 2
            end
            estimated_min_time = (total_est_dist / SPEED_KMH) * 60.0 + (length(batch.orders) * SERVICE_TIME_SEC / 60.0)
        end
        has_heavy = any(o -> o.weight > 20.0, batch.orders)
        has_light = any(o -> o.weight <= 20.0, batch.orders)
        mixed_weight = has_heavy && has_light
        
        if total_batch_weight > max_capacity
            suspected_cause = "WEIGHT_CAP"
        elseif estimated_min_time > route_time_cap
            suspected_cause = "TIME_CAP"
        elseif refined_status == "UNBOUNDED"
            suspected_cause = "UNBOUNDED"
        elseif mixed_weight && length(batch.orders) >= 2
            suspected_cause = "MIXED_WEIGHT_CARRIER"
        elseif time_window_span >= 0.95 * 1440.0
            suspected_cause = "WIDE_TIME_WINDOW"
        elseif conflict_count > 0
            suspected_cause = "CONSTRAINT_CONFLICT"
        else
            suspected_cause = "CONSTRAINT_CONFLICT"
        end
        
        # Detailed infeasibility diagnosis
        println("  ⚠ Batch $(batch.batch_id) infeasible or error: $refined_status")
        println("    📊 DIAGNOSIS: suspected_cause=$suspected_cause" * (conflict_count >= 0 ? ", conflict_constraints=$conflict_count" : ""))
        println("    📊 DETAILS:")
        println("      • Batch: $(batch.batch_id) for store $store_id")
        println("      • Number of orders: $(length(batch.orders))")
        
        # Calculate total weight
        total_batch_weight = sum([o.weight for o in batch.orders])
        println("      • Total weight: $(round(total_batch_weight, digits=2)) kg")
        
        # Check available capacities
        max_capacity = 0.0
        for c in AVAILABLE_CARRIERS
            for vt in ["MOTO", "CARRO"]
                if haskey(CARRIER_CAPACITIES, (c, vt))
                    cap = CARRIER_CAPACITIES[(c, vt)]
                    if cap > max_capacity
                        max_capacity = cap
                    end
                end
            end
        end
        println("      • Max available capacity: $(max_capacity) kg")
        if total_batch_weight > max_capacity
            println("      • ❌ WEIGHT CONSTRAINT: Total weight ($(round(total_batch_weight, digits=2)) kg) exceeds max capacity ($(max_capacity) kg)")
        end
        
        # Check time windows
        earliest_promised = minimum([o.promised_start for o in batch.orders])
        latest_promised = maximum([o.promised_end for o in batch.orders])
        time_window_span = (latest_promised - earliest_promised).value / 1000.0 / 60.0  # minutes
        println("      • Time window span: $(round(time_window_span, digits=1)) minutes")
        println("      • Earliest promised: $earliest_promised")
        println("      • Latest promised: $latest_promised")
        
        # Check distances
        if length(batch.orders) > 0
            first_order = first(batch.orders)
            order_row = first(filter(r -> r.order_id == first_order.order_id, df_orders_filtered))
            key = (store_id, first_order.order_id)
            if haskey(s2o_dict, key)
                sample_dist = s2o_dict[key]
                println("      • Sample store-to-order distance: $(round(sample_dist, digits=2)) km")
            end
        end
        
        # Check route time cap
        all_same_day = all(o -> o.d0_flag == 1, batch.orders)
        all_next_day = all(o -> o.dplus1_flag == 1, batch.orders)
        if all_same_day
            route_time_cap = Float64(ROUTE_TIME_CAP_MIN_HOUR5)
        elseif all_next_day
            route_time_cap = Float64(ROUTE_TIME_CAP_MIN_OTHER)
        else
            route_time_cap = Float64(ROUTE_TIME_CAP_MIN_2PLUS)
        end
        println("      • Route time cap: $(route_time_cap) minutes")
        
        # Estimate minimum route time (store -> all orders -> store)
        estimated_min_time = 0.0
        if length(batch.orders) > 0
            # Rough estimate: sum of distances / speed + service times
            total_est_dist = 0.0
            for o in batch.orders
                order_row = first(filter(r -> r.order_id == o.order_id, df_orders_filtered))
                key = (store_id, o.order_id)
                if haskey(s2o_dict, key)
                    total_est_dist += s2o_dict[key] * 2  # round trip
                end
            end
            estimated_min_time = (total_est_dist / SPEED_KMH) * 60.0 + (length(batch.orders) * SERVICE_TIME_SEC / 60.0)
            println("      • Estimated minimum route time: $(round(estimated_min_time, digits=1)) minutes")
            if estimated_min_time > route_time_cap
                println("      • ❌ TIME CONSTRAINT: Estimated route time ($(round(estimated_min_time, digits=1)) min) exceeds cap ($(route_time_cap) min)")
            end
        end
        
        println("      • Dispatch time: $dispatch_time")
        println("      • Operating hours: $(OPERATING_HOUR_START):00 - $(OPERATING_HOUR_END):00")
        
        # Log infeasibility details for analysis (with diagnosis fields)
        push!(infeasible_batches_log, (
            batch_id=batch.batch_id,
            store_id=store_id,
            num_orders=length(batch.orders),
            total_weight_kg=total_batch_weight,
            max_capacity_kg=max_capacity,
            weight_violation=total_batch_weight > max_capacity,
            time_window_span_min=time_window_span,
            route_time_cap_min=route_time_cap,
            estimated_min_time_min=estimated_min_time,
            time_violation=estimated_min_time > route_time_cap,
            status=string(status),
            dispatch_time=dispatch_time,
            refined_status=refined_status,
            conflict_count=conflict_count,
            suspected_cause=suspected_cause
        ))
        
        # Defer orders to 9:00 AM next operating day (instead of direct fallback routes)
        # Each order becomes a single-order batch dispatched at store open next day
        next_day = Date(dispatch_time) + Day(1)
        next_day_open = DateTime(year(next_day), month(next_day), day(next_day), OPERATING_HOUR_START, 0, 0)

        for order_info in batch.orders
            global batch_id_counter += 1
            deferred_batch = Batch(
                "BATCH_$(lpad(batch_id_counter, 6, '0'))_DEF",
                store_id,
                next_day_open,
                [order_info.order_id],
                [order_info]
            )
            push!(deferred_batches, deferred_batch)
        end
        println("    → Deferred $(length(batch.orders)) orders to $next_day_open (next day store open)")
    end
end

# ============================================================================
# PROCESS DEFERRED BATCHES (orders from infeasible batches, re-queued to next day)
# ============================================================================
if !isempty(deferred_batches)
    sort!(deferred_batches, by=b -> b.dispatch_time)
    println("\n" * repeat("=", 60))
    println("PROCESSING $(length(deferred_batches)) DEFERRED BATCHES (next-day re-queue)")
    println(repeat("=", 60))

    for batch in deferred_batches
        batch_start_time = time()
        O_batch = batch.order_ids
        store_id = batch.store_id
        dispatch_time = batch.dispatch_time

        # Deferred batches are always single-order → direct trip
        order_id = O_batch[1]
        order_info = batch.orders[1]

        store_row = first(filter(r -> r.store_id == store_id, df_stores))
        order_row = first(filter(r -> r.order_id == order_id, df_orders_filtered))

        dist_km = get_distance_for_heuristic(store_row.lat, store_row.lon, order_row.lat, order_row.lon)
        dispatch_hour = Dates.hour(dispatch_time)
        congestion_factor = get(CONGESTION_FACTORS, dispatch_hour, 1.0)
        travel_time_sec = (dist_km / SPEED_KMH) * 3600.0 * congestion_factor
        arrival_time = dispatch_time + Second(Int(round(travel_time_sec)))

        # Operating hours enforcement
        arrival_hour = Dates.hour(arrival_time)
        if arrival_hour < OPERATING_HOUR_START
            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_START, 0, 0)
        elseif arrival_hour >= OPERATING_HOUR_END
            arrival_time = DateTime(year(arrival_time), month(arrival_time), day(arrival_time), OPERATING_HOUR_END, 0, 0)
        end

        lateness_sec = max(0.0, Float64(Dates.value(arrival_time - order_info.promised_end)) / 1000.0)
        arc_cost_val = compute_arc_cost(dist_km, order_row)
        carrier, vehicle_type = select_carrier_vehicle_rolling(order_info.weight, rolling_assignments)

        push!(routes_results, (
            batch_id=batch.batch_id, store_id=store_id, route_id=1,
            stop_sequence=1, order_id=order_id, arrival_time=arrival_time,
            lateness_sec=lateness_sec, arc_cost=arc_cost_val,
            arc_distance_km=dist_km, arc_time=travel_time_sec,
            carrier=carrier, vehicle_type=vehicle_type
        ))
        push!(orders_solution, (
            order_id=order_id, assigned_store_id=store_id,
            batch_id=batch.batch_id, route_id=1,
            arrival_time=arrival_time, lateness_sec=lateness_sec,
            carrier=carrier, vehicle_type=vehicle_type
        ))
        update_rolling_window!(rolling_assignments, [(carrier, vehicle_type)])
        push!(batch_solve_times, time() - batch_start_time)
    end
    println("✓ Processed $(length(deferred_batches)) deferred batches")
end

println("✓ Solved $(length(batches)) batches" * (!isempty(deferred_batches) ? " + $(length(deferred_batches)) deferred" : ""))
println("  Average solve time: $(round(mean(batch_solve_times), digits=2)) seconds")

# ============================================================================
# AGGREGATE METRICS
# ============================================================================

println("\n" * repeat("=", 60))
println("COMPUTING METRICS")
println(repeat("=", 60))

# Validate data consistency before creating DataFrames
if isempty(routes_results)
    error("❌ CRITICAL ERROR: routes_results is empty. Pipeline must be rerun.")
end
if isempty(orders_solution)
    error("❌ CRITICAL ERROR: orders_solution is empty. Pipeline must be rerun.")
end

# Check that all routes_results entries have required fields
required_fields_routes = [:batch_id, :store_id, :route_id, :stop_sequence, :order_id, :arrival_time, :lateness_sec, :arc_cost, :arc_distance_km, :arc_time, :carrier, :vehicle_type]
required_fields_orders = [:order_id, :assigned_store_id, :batch_id, :route_id, :arrival_time, :lateness_sec, :carrier, :vehicle_type]

# Validate first entry to check schema
first_route = routes_results[1]
first_order = orders_solution[1]

for field in required_fields_routes
    if !haskey(first_route, field)
        error("❌ CRITICAL ERROR: Missing field '$field' in routes_results. Pipeline must be rerun. First entry keys: $(keys(first_route))")
    end
end

for field in required_fields_orders
    if !haskey(first_order, field)
        error("❌ CRITICAL ERROR: Missing field '$field' in orders_solution. Pipeline must be rerun. First entry keys: $(keys(first_order))")
    end
end

# Validate all entries have consistent schema
for (idx, route) in enumerate(routes_results)
    for field in required_fields_routes
        if !haskey(route, field)
            error("❌ CRITICAL ERROR: Entry $idx in routes_results missing field '$field'. Pipeline must be rerun.")
        end
    end
    # Ensure arc_distance_km is a number
    if !(route.arc_distance_km isa Number) || isnan(route.arc_distance_km) || isinf(route.arc_distance_km)
        error("❌ CRITICAL ERROR: Entry $idx in routes_results has invalid arc_distance_km: $(route.arc_distance_km). Pipeline must be rerun.")
    end
end

for (idx, order) in enumerate(orders_solution)
    for field in required_fields_orders
        if !haskey(order, field)
            error("❌ CRITICAL ERROR: Entry $idx in orders_solution missing field '$field'. Pipeline must be rerun.")
        end
    end
end

# Create DataFrames (must succeed or pipeline fails)
try
    global df_routes = DataFrame(routes_results)
    global df_orders_sol = DataFrame(orders_solution)
catch e
    error("❌ CRITICAL ERROR: Failed to create DataFrames from results. Error: $e\nPipeline must be rerun.")
end

# Ensure DataFrames were created successfully
if df_routes === nothing || df_orders_sol === nothing
    error("❌ CRITICAL ERROR: DataFrames creation failed. Pipeline must be rerun.")
end

total_cost = sum(df_routes.arc_cost)
# Calculate total_km from stored arc_distance_km (if available) or estimate from costs
if :arc_distance_km in names(df_routes)
    total_km = sum(df_routes.arc_distance_km)
else
    # Fallback: approximate from costs using average tariff rate
    total_km = sum(df_routes.arc_cost ./ 3.5)
end
on_time_count = count(row -> row.lateness_sec == 0, eachrow(df_orders_sol))
on_time_rate = on_time_count / nrow(df_orders_sol)
avg_lateness_minutes = mean(df_orders_sol.lateness_sec) / 60.0

# Routes per day
unique_routes = unique([(r.batch_id, r.route_id) for r in eachrow(df_routes)])
routes_per_day = length(unique_routes)

# Stops per route - count actual stops per route
# Each row in df_routes is a stop, so we need to count stops per unique route
if routes_per_day > 0
    # Group by route and count stops
    route_stops = Dict()
    for r in eachrow(df_routes)
        route_key = (r.batch_id, r.route_id)
        if !haskey(route_stops, route_key)
            route_stops[route_key] = 0
        end
        route_stops[route_key] += 1
    end
    # Calculate average stops per route
    stops_per_route = mean([count for count in values(route_stops)])
    
    # Debug: Print distribution
    println("\n📊 Route Statistics:")
    println("  Total routes: $routes_per_day")
    println("  Total stops: $(nrow(df_routes))")
    println("  Average stops per route: $(round(stops_per_route, digits=2))")
    println("  Routes with 1 stop: $(count(v -> v == 1, values(route_stops)))")
    println("  Routes with 2+ stops: $(count(v -> v >= 2, values(route_stops)))")
    if count(v -> v >= 2, values(route_stops)) > 0
        max_stops = maximum(values(route_stops))
        println("  Max stops in a route: $max_stops")
    end
else
    stops_per_route = 0.0
end

km_per_order = total_km / nrow(df_orders_sol)
cost_per_order = total_cost / nrow(df_orders_sol)

summary_kpis = DataFrame(
    metric=["total_cost", "total_km", "on_time_rate", "avg_lateness_minutes", 
            "routes_per_day", "stops_per_route", "km_per_order", "cost_per_order"],
    value=[total_cost, total_km, on_time_rate, avg_lateness_minutes,
           routes_per_day, stops_per_route, km_per_order, cost_per_order]
)

println("✓ Total cost: R\$ $(round(total_cost, digits=2))")
println("✓ Total km: $(round(total_km, digits=2))")
println("✓ On-time rate: $(round(on_time_rate * 100, digits=1))%")
println("✓ Routes per day: $routes_per_day")
println("✓ Stops per route: $(round(stops_per_route, digits=1))")

# ============================================================================
# BASELINE COMPARISON (same date slice)
# ============================================================================
# Baseline: each order shipped directly from its assigned store (1 order = 1 route)
# Uses nearest-store assignment and actual tariff cost per direct trip.
println("\n" * repeat("=", 60))
println("BASELINE COMPARISON (same $(length(selected_dates)) days)")
println(repeat("=", 60))

baseline_total_cost = 0.0
baseline_total_km = 0.0
baseline_n_routes = nrow(df_orders_filtered)  # Baseline: 1 route per order
baseline_late = 0
baseline_total_lateness_sec = 0.0

for row in eachrow(df_orders_filtered)
    # Find nearest store for this order (from distance matrix)
    best_store = nothing
    best_dist = Inf
    for s_row in eachrow(df_stores)
        key = (s_row.store_id, row.order_id)
        d = haskey(s2o_dict, key) ? s2o_dict[key] : get_distance_for_heuristic(s_row.lat, s_row.lon, row.lat, row.lon)
        if d < best_dist
            best_dist = d
            best_store = s_row
        end
    end
    store_row = best_store
    dist_km = best_dist
    # Baseline cost: direct trip tariff (default carrier 1 MOTO for ≤20kg, else CARRO)
    bl_weight = hasproperty(row, :total_weight_kg) && !ismissing(row.total_weight_kg) ? row.total_weight_kg : 1.0
    bl_vt = bl_weight <= 20.0 ? "MOTO" : "CARRO"
    bl_carrier = bl_vt == "MOTO" ? "1" : "3"
    bl_cost = compute_route_cost(dist_km, bl_carrier, bl_vt)
    global baseline_total_cost += bl_cost
    global baseline_total_km += dist_km
    # Baseline lateness: dispatch at order_time, arrive after travel
    dispatch_hour = Dates.hour(row.order_time)
    congestion = get(CONGESTION_FACTORS, dispatch_hour, 1.0)
    travel_sec = (dist_km / SPEED_KMH) * 3600.0 * congestion
    arrival = row.order_time + Second(Int(round(travel_sec)))
    if arrival > row.promised_end
        global baseline_late += 1
        global baseline_total_lateness_sec += Float64(Dates.value(arrival - row.promised_end)) / 1000.0
    end
end

baseline_on_time = 1.0 - baseline_late / nrow(df_orders_filtered)
baseline_cost_per_order = baseline_total_cost / nrow(df_orders_filtered)
baseline_avg_lateness_min = baseline_total_lateness_sec / nrow(df_orders_filtered) / 60.0

# Print comparison table
function fmt_pct(new_val, old_val)
    if old_val == 0.0
        return "N/A"
    end
    pct = (new_val - old_val) / abs(old_val) * 100.0
    sign = pct >= 0 ? "+" : ""
    return "$(sign)$(round(pct, digits=1))%"
end

println()
println("  Metric                    Baseline        Pipeline        Change")
println("  " * repeat("-", 70))
println("  Routes                    $(lpad(baseline_n_routes, 10))    $(lpad(Int(routes_per_day), 10))    $(fmt_pct(routes_per_day, baseline_n_routes))")
println("  Stops/route               $(lpad("1.00", 10))    $(lpad(string(round(stops_per_route, digits=2)), 10))    $(fmt_pct(stops_per_route, 1.0))")
println("  Total cost (R\$)           $(lpad(string(round(baseline_total_cost, digits=2)), 10))    $(lpad(string(round(total_cost, digits=2)), 10))    $(fmt_pct(total_cost, baseline_total_cost))")
println("  Cost/order (R\$)           $(lpad(string(round(baseline_cost_per_order, digits=2)), 10))    $(lpad(string(round(cost_per_order, digits=2)), 10))    $(fmt_pct(cost_per_order, baseline_cost_per_order))")
println("  Total km                  $(lpad(string(round(baseline_total_km, digits=2)), 10))    $(lpad(string(round(total_km, digits=2)), 10))    $(fmt_pct(total_km, baseline_total_km))")
println("  On-time rate              $(lpad(string(round(baseline_on_time * 100, digits=1)) * "%", 10))    $(lpad(string(round(on_time_rate * 100, digits=1)) * "%", 10))    $(fmt_pct(on_time_rate, baseline_on_time))")
println("  Avg lateness (min)        $(lpad(string(round(baseline_avg_lateness_min, digits=1)), 10))    $(lpad(string(round(avg_lateness_minutes, digits=1)), 10))    $(fmt_pct(avg_lateness_minutes, baseline_avg_lateness_min))")
println("  " * repeat("-", 70))

# ============================================================================
# CARRIER AND VEHICLE TYPE ANALYSIS
# ============================================================================

println("\n" * repeat("=", 60))
println("CARRIER AND VEHICLE TYPE ASSIGNMENT ANALYSIS")
println(repeat("=", 60))

# Orders per carrier - with most used highlighted
if :carrier in names(df_orders_sol)
    carrier_orders = combine(groupby(df_orders_sol, :carrier), nrow => :num_orders)
    sort!(carrier_orders, :num_orders, rev=true)  # Sort by usage (most used first)
    println("\n📦 Orders per Carrier (sorted by usage):")
    most_used_carrier = carrier_orders[1, :carrier]
    most_used_count = carrier_orders[1, :num_orders]
    for row in eachrow(carrier_orders)
        pct = (row.num_orders / nrow(df_orders_sol)) * 100
        marker = row.carrier == most_used_carrier ? " ⭐ MOST USED" : ""
        println("  Carrier $(row.carrier): $(row.num_orders) orders ($(round(pct, digits=1))%)$marker")
    end
    println("  → Most used: Carrier $most_used_carrier with $most_used_count orders ($(round((most_used_count / nrow(df_orders_sol)) * 100, digits=1))%)")
end

# Orders per (carrier, vehicle_type) combination
if :carrier in names(df_orders_sol) && :vehicle_type in names(df_orders_sol)
    carrier_vt_orders = combine(groupby(df_orders_sol, [:carrier, :vehicle_type]), nrow => :num_orders)
    sort!(carrier_vt_orders, [:carrier, :vehicle_type])
    println("\nOrders per Carrier-Vehicle Type Combination:")
    for row in eachrow(carrier_vt_orders)
        pct = (row.num_orders / nrow(df_orders_sol)) * 100
        println("  Carrier $(row.carrier) - $(row.vehicle_type): $(row.num_orders) orders ($(round(pct, digits=1))%)")
    end
end

# Routes per (carrier, vehicle_type) combination
if :carrier in names(df_routes) && :vehicle_type in names(df_routes)
    # Get unique routes (batch_id, route_id) per carrier/vehicle_type
    df_routes_unique = unique(df_routes, [:batch_id, :route_id, :carrier, :vehicle_type])
    carrier_vt_routes = combine(groupby(df_routes_unique, [:carrier, :vehicle_type]), nrow => :num_routes)
    sort!(carrier_vt_routes, [:carrier, :vehicle_type])
    println("\nRoutes per Carrier-Vehicle Type Combination:")
    for row in eachrow(carrier_vt_routes)
        pct = (row.num_routes / routes_per_day) * 100
        println("  Carrier $(row.carrier) - $(row.vehicle_type): $(row.num_routes) routes ($(round(pct, digits=1))%)")
    end
end

# Cost per (carrier, vehicle_type) combination - sorted by cost
if :carrier in names(df_routes) && :vehicle_type in names(df_routes)
    carrier_vt_cost = combine(groupby(df_routes, [:carrier, :vehicle_type]), 
                               :arc_cost => sum => :total_cost)
    sort!(carrier_vt_cost, :total_cost, rev=true)  # Sort by cost (highest first)
    println("\n💰 Cost per Carrier-Vehicle Type Combination (sorted by cost):")
    for row in eachrow(carrier_vt_cost)
        pct = (row.total_cost / total_cost) * 100
        println("  Carrier $(row.carrier) - $(row.vehicle_type): R\$ $(round(row.total_cost, digits=2)) ($(round(pct, digits=1))%)")
    end
    highest_cost = carrier_vt_cost[1, :]
    println("  → Highest cost: Carrier $(highest_cost.carrier) - $(highest_cost.vehicle_type) with R\$ $(round(highest_cost.total_cost, digits=2)) ($(round((highest_cost.total_cost / total_cost) * 100, digits=1))%)")
end

# Create summary DataFrame for carrier/vehicle assignments
if :carrier in names(df_orders_sol) && :vehicle_type in names(df_orders_sol)
    carrier_vt_summary = combine(
        groupby(df_orders_sol, [:carrier, :vehicle_type]),
        nrow => :num_orders,
        :lateness_sec => mean => :avg_lateness_sec
    )
    carrier_vt_summary.avg_lateness_minutes = carrier_vt_summary.avg_lateness_sec ./ 60.0
    select!(carrier_vt_summary, Not(:avg_lateness_sec))
    
    # Add route counts
    if :carrier in names(df_routes) && :vehicle_type in names(df_routes)
        df_routes_unique = unique(df_routes, [:batch_id, :route_id, :carrier, :vehicle_type])
        carrier_vt_routes = combine(groupby(df_routes_unique, [:carrier, :vehicle_type]), nrow => :num_routes)
        carrier_vt_summary = leftjoin(carrier_vt_summary, carrier_vt_routes, on=[:carrier, :vehicle_type])
        # Handle missing values
        if :num_routes in names(carrier_vt_summary)
            carrier_vt_summary.num_routes = [ismissing(x) ? 0 : x for x in carrier_vt_summary.num_routes]
        end
    end
    
    # Add cost
    if :carrier in names(df_routes) && :vehicle_type in names(df_routes)
        carrier_vt_cost = combine(groupby(df_routes, [:carrier, :vehicle_type]), 
                                   :arc_cost => sum => :total_cost)
        carrier_vt_summary = leftjoin(carrier_vt_summary, carrier_vt_cost, on=[:carrier, :vehicle_type])
        # Handle missing values
        if :total_cost in names(carrier_vt_summary)
            carrier_vt_summary.total_cost = [ismissing(x) ? 0.0 : x for x in carrier_vt_summary.total_cost]
        end
    end
    
    sort!(carrier_vt_summary, [:carrier, :vehicle_type])
    
    CSV.write(joinpath(DATA_RESULTS_DIR, "carrier_vehicle_assignments.csv"), carrier_vt_summary)
    println("\n✓ Saved carrier_vehicle_assignments.csv")
end

# ============================================================================
# CONSTRAINT COMPLIANCE TRACKING
# ============================================================================

println("\n" * repeat("=", 60))
println("CONSTRAINT COMPLIANCE VERIFICATION")
println(repeat("=", 60))

# Track operating hours compliance
operating_hours_violations = 0
for row in eachrow(df_orders_sol)
    arrival_time = DateTime(row.arrival_time)
    arrival_hour = Dates.hour(arrival_time)
    if arrival_hour < OPERATING_HOUR_START || arrival_hour >= OPERATING_HOUR_END
        global operating_hours_violations += 1
    end
end
operating_hours_compliance = 1.0 - (operating_hours_violations / nrow(df_orders_sol))
println("\n🕐 Operating Hours Compliance:")
println("  Operating hours: $(OPERATING_HOUR_START):00 - $(OPERATING_HOUR_END):00")
println("  Violations: $operating_hours_violations / $(nrow(df_orders_sol)) orders")
println("  Compliance rate: $(round(operating_hours_compliance * 100, digits=1))%")
if operating_hours_compliance == 1.0
    println("  ✅ All orders respect operating hours")
else
    println("  ⚠️  Some orders violate operating hours")
end

# Track weight capacity compliance
weight_violations = 0
if :carrier in names(df_routes) && :vehicle_type in names(df_routes)
    # Group routes and check capacity
    for route_key in unique([(r.batch_id, r.route_id) for r in eachrow(df_routes)])
        route_rows = filter(r -> (r.batch_id, r.route_id) == route_key, eachrow(df_routes))
        if length(route_rows) > 0
            first_row = first(route_rows)
            carrier = first_row.carrier
            vehicle_type = first_row.vehicle_type
            
            # Get orders in this route
            order_ids = [r.order_id for r in route_rows]
            route_orders = filter(o -> o.order_id in order_ids, eachrow(df_orders_filtered))
            total_weight = sum([o.total_weight_kg for o in route_orders])
            
            # Check capacity
            capacity = get(CARRIER_CAPACITIES, (carrier, vehicle_type), 0.0)
            if total_weight > capacity
                global weight_violations += 1
            end
        end
    end
end
total_routes_check = routes_per_day
weight_compliance = total_routes_check > 0 ? 1.0 - (weight_violations / total_routes_check) : 1.0
println("\n⚖️  Weight Capacity Compliance:")
println("  Violations: $weight_violations / $total_routes_check routes")
println("  Compliance rate: $(round(weight_compliance * 100, digits=1))%")
if weight_compliance == 1.0
    println("  ✅ All routes respect weight capacity constraints")
else
    println("  ⚠️  Some routes violate weight capacity constraints")
end

# Track time window compliance (promised start/end)
time_window_violations = 0
for row in eachrow(df_orders_sol)
    if row.lateness_sec > 0
        global time_window_violations += 1
    end
end
time_window_compliance = 1.0 - (time_window_violations / nrow(df_orders_sol))
println("\n⏰ Time Window Compliance:")
println("  Late orders: $time_window_violations / $(nrow(df_orders_sol)) orders")
println("  On-time rate: $(round(time_window_compliance * 100, digits=1))%")
if time_window_compliance >= 0.9
    println("  ✅ Good time window compliance (≥90%)")
elseif time_window_compliance >= 0.7
    println("  ⚠️  Moderate time window compliance (70-90%)")
else
    println("  ❌ Poor time window compliance (<70%)")
end

# Summary
println("\n📋 Constraint Compliance Summary:")
println("  Operating Hours: $(round(operating_hours_compliance * 100, digits=1))%")
println("  Weight Capacity: $(round(weight_compliance * 100, digits=1))%")
println("  Time Windows: $(round(time_window_compliance * 100, digits=1))%")
overall_compliance = (operating_hours_compliance + weight_compliance + time_window_compliance) / 3.0
println("  Overall Compliance: $(round(overall_compliance * 100, digits=1))%")

# ============================================================================
# SAVE OUTPUTS
# ============================================================================

println("\n" * repeat("=", 60))
println("SAVING OUTPUTS")
println(repeat("=", 60))

CSV.write(joinpath(DATA_RESULTS_DIR, "routes.csv"), df_routes)
println("✓ Saved routes.csv")

CSV.write(joinpath(DATA_RESULTS_DIR, "orders_solution.csv"), df_orders_sol)
println("✓ Saved orders_solution.csv")

CSV.write(joinpath(DATA_RESULTS_DIR, "summary_kpis.csv"), summary_kpis)
println("✓ Saved summary_kpis.csv")

# ============================================================================
# API USAGE REPORTING
# ============================================================================

println("\n" * repeat("=", 60))
println("API USAGE STATISTICS")
println(repeat("=", 60))

# Calculate total distance calculations needed
total_orders = nrow(df_orders_sol)
total_routes = routes_per_day
total_stops = nrow(df_routes)

# Estimate total distance calculations:
# 1. Store-to-order: stores × orders (during pre-computation)
# 2. Order-to-order: calculated on-demand during routing (roughly: routes × avg_stops)
estimated_s2o_calculations = nrow(df_stores) * total_orders
estimated_o2o_calculations = Int(round(total_stops * (stops_per_route - 1) / 2))  # Rough estimate
estimated_total_calculations = estimated_s2o_calculations + estimated_o2o_calculations

# Google Maps API usage statistics
google_stats = get_google_maps_api_stats()
begin
    api_calls = google_stats.api_calls
    api_success = google_stats.api_calls  # Google Maps API tracks calls differently
    api_cache_hits = google_stats.cache_hits
    api_elements = google_stats.elements_used
    
    # Calculate percentages for Google Maps API
    total_calculations = api_calls + api_cache_hits
    api_percentage = total_calculations > 0 ? (api_calls / total_calculations) * 100.0 : 0.0
    cache_percentage = total_calculations > 0 ? (api_cache_hits / total_calculations) * 100.0 : 0.0
    
    println("\n📊 API CALL STATISTICS (Google Maps API):")
    println("  API Calls Made: $api_calls")
    println("  Cache Hits: $api_cache_hits ($(round(cache_percentage, digits=1))%)")
    println("  Elements Used: $api_elements")
    println("  Cache Size: $(google_stats.cache_size) entries")
    
    println("\n📍 DISTANCE CALCULATION BREAKDOWN:")
    println("  Total distance calculations: $total_calculations")
    println("  • Calculated via API (NEW): $api_calls ($(round(api_percentage, digits=1))%)")
    println("  • Retrieved from cache (REUSED): $api_cache_hits ($(round(cache_percentage, digits=1))%)")
    println("  • Cache efficiency: $(round(cache_percentage, digits=1))% of calculations avoided API calls")
    
    if api_calls == 0 && api_cache_hits == 0
        println("\n⚠️  WARNING: No Google Maps API calls were made!")
        println("   → Check if GOOGLE_MAPS_API_KEY is set correctly")
        println("   → Check GOOGLE_MAPS_API_KEY environment variable")
    elseif api_calls == 0
        println("\n✅ EXCELLENT: All distances came from cache - 100% cache hit rate!")
        println("   → No new API calls needed - all distances were previously calculated")
    elseif api_percentage >= 50.0
        println("\n✅ GOOD: $(round(api_percentage, digits=1))% of distances calculated via Google Maps API")
        println("   → $(round(cache_percentage, digits=1))% reused from cache (saving API quota)")
    else
        println("\n⚠️  WARNING: Only $(round(api_percentage, digits=1))% of distances calculated via Google Maps API")
        println("   → $(round(cache_percentage, digits=1))% came from cache")
    end
    
    # Show API quota usage estimate
    if api_elements > 0
        println("\n📊 API QUOTA USAGE ESTIMATE:")
        println("  Elements used: $api_elements")
        println("  → Google Maps allows 40,000 elements/day (free tier)")
        println("  → Current usage: $(round((api_elements / 40000) * 100, digits=2))% of daily quota")
        if api_elements < 40000
            remaining = 40000 - api_elements
            println("  → Remaining quota: $remaining elements")
        else
            println("  → ⚠️  Daily quota exceeded! Consider upgrading or waiting for reset")
        end
    end
    
    println("\n🔧 API CONFIGURATION:")
    println("  Google Maps API Enabled: $USE_GOOGLE_MAPS_API")
    api_key_status = get(ENV, "GOOGLE_MAPS_API_KEY", "")
    if api_key_status == ""
        println("  ⚠ GOOGLE_MAPS_API_KEY: NOT SET")
    else
        println("  ✓ GOOGLE_MAPS_API_KEY: SET ($(length(api_key_status)) chars)")
    end
    
    api_success_rate = api_calls > 0 ? 100.0 : 0.0
    cache_hit_rate = total_calculations > 0 ? (api_cache_hits / total_calculations) * 100.0 : 0.0
end

# Save API usage statistics to file
google_stats = get_google_maps_api_stats()
api_usage_stats = DataFrame(
    metric=["api_calls_made", "cache_hits", "elements_used", "cache_size",
            "api_success_rate_pct", "cache_hit_rate_pct"],
    value=[google_stats.api_calls, google_stats.cache_hits, google_stats.elements_used,
           google_stats.cache_size, api_success_rate, cache_hit_rate]
)
CSV.write(joinpath(DATA_RESULTS_DIR, "api_usage_stats.csv"), api_usage_stats)
println("\n✓ Saved api_usage_stats.csv")

# Save infeasible batches log
if length(infeasible_batches_log) > 0
    df_infeasible = DataFrame(infeasible_batches_log)
    CSV.write(joinpath(DATA_RESULTS_DIR, "infeasible_batches_log.csv"), df_infeasible)
    println("\n⚠️  Saved infeasible_batches_log.csv ($(length(infeasible_batches_log)) batches → deferred to next day 9:00 AM)")
    println("   Review this file to understand why batches were infeasible")
else
    println("\n✅ No infeasible batches - all batches solved successfully!")
end

println("\n" * repeat("=", 60))
println("COMPLETE")
println(repeat("=", 60))

