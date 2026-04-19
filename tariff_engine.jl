"""
Tariff/cost engine for computing route costs based on business rules.

Loads tariff rules from CSV and computes costs based on:
- Distance ranges
- Carrier and modal (MOTO/CARRO)
- Weight tiers (for carriers with weight-based pricing)

Key design: decomposes stepped carrier tariffs into MIP-compatible
fixed + variable cost components for the optimization layer.
"""

using CSV
using DataFrames

# --------------------------------------------------------------------------- #
#  Tariff rule structures
# --------------------------------------------------------------------------- #

struct TariffRuleDistance
    carrier::String
    modal::String           # "MOTO" or "CARRO"
    km_min::Float64
    km_max::Float64
    frete_dist::Float64     # Base freight cost for this distance range
    frete_retorno::Float64  # Return freight (if applicable)
    adicional_km::Float64   # Additional cost per km beyond base
end

struct TariffRuleWeight
    carrier::String
    modal::String
    peso_min::Float64
    peso_max::Float64
    frete_peso::Float64     # Cost for this weight tier
end

struct TariffRuleOrders
    carrier::String
    modal::String
    pedidos_min::Int
    pedidos_max::Int        # Use -1 for infinity
    frete_pedidos::Float64  # Cost for this order quantity tier
end

# Global tariff rules cache
global TARIFF_RULES_DISTANCE = Dict{Tuple{String, String}, Vector{TariffRuleDistance}}()
global TARIFF_RULES_WEIGHT   = Dict{Tuple{String, String}, Vector{TariffRuleWeight}}()
global TARIFF_RULES_ORDERS   = Dict{Tuple{String, String}, Vector{TariffRuleOrders}}()

# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #

"""
Parse currency value from string (e.g., "R\$ 8.61" -> 8.61).
Handles common formats: "R\$ X,XX", "R\$ X.XX", "-", "", etc.
"""
function parse_brl_value(value_str)
    if value_str == "-" || value_str == "" || value_str == "missing" || value_str == "nan"
        return 0.0
    end

    cleaned = replace(value_str, "R\$" => "", " " => "", "," => ".")
    cleaned = replace(cleaned, r"[^\d.]" => "")

    if cleaned == ""
        return 0.0
    end

    try
        return parse(Float64, cleaned)
    catch
        return 0.0
    end
end

"""
Normalize modal string to "MOTO" or "CARRO".
"""
function normalize_modal(modal_str)
    modal_upper = uppercase(strip(string(modal_str)))
    if occursin("MOTO", modal_upper)
        return "MOTO"
    elseif occursin("CARRO", modal_upper) || occursin("CAR", modal_upper)
        return "CARRO"
    else
        return "CARRO"  # Default
    end
end

# --------------------------------------------------------------------------- #
#  Load tariff rules from CSV
# --------------------------------------------------------------------------- #

"""
Load tariff rules from CSV file -- all rule types (distance, weight, order quantity).
CSV columns are auto-detected by header keywords (Inicial, Final, Frete, etc.).
"""
function load_tariff_rules(csv_path::String)
    global TARIFF_RULES_DISTANCE, TARIFF_RULES_WEIGHT, TARIFF_RULES_ORDERS
    empty!(TARIFF_RULES_DISTANCE)
    empty!(TARIFF_RULES_WEIGHT)
    empty!(TARIFF_RULES_ORDERS)

    println("Loading tariff rules from: $csv_path")
    df_raw = CSV.read(csv_path, DataFrame; normalizenames=false)
    println("  Loaded $(nrow(df_raw)) rule rows")

    # ===== DISTANCE RULES =====
    df_dist = filter(row -> !ismissing(row.Status) && occursin("Distância", string(row.Status)), df_raw)
    println("  Distance rules: $(nrow(df_dist))")

    for (idx, row) in enumerate(eachrow(df_dist))
        transportadora = string(row.Transportador)
        modal = normalize_modal(row.Modal)

        # Parse km ranges
        km_inicial_col = names(df_dist)[findfirst(x -> occursin("Inicial", x), names(df_dist))]
        km_final_col   = names(df_dist)[findfirst(x -> occursin("Final", x) && occursin("KM", x), names(df_dist))]

        km_inicial_val = df_dist[idx, km_inicial_col]
        km_final_val   = df_dist[idx, km_final_col]

        km_min = 0.0
        km_max = Inf

        if !ismissing(km_inicial_val) && string(km_inicial_val) != "-" && string(km_inicial_val) != ""
            try
                km_min_str = replace(string(km_inicial_val), r"[^\d.]" => "")
                if km_min_str != ""
                    km_min = parse(Float64, km_min_str)
                end
            catch
                km_min = 0.0
            end
        end

        if !ismissing(km_final_val) && string(km_final_val) != "-" && string(km_final_val) != ""
            try
                km_max_str = replace(string(km_final_val), r"[^\d.]" => "")
                if km_max_str != ""
                    km_max = parse(Float64, km_max_str)
                end
            catch
                km_max = Inf
            end
        end

        # Parse freight values
        frete_km_col      = names(df_dist)[findfirst(x -> occursin("Frete", x) && occursin("KM", x) && !occursin("Retorno", x), names(df_dist))]
        frete_retorno_col = names(df_dist)[findfirst(x -> occursin("Frete", x) && occursin("Retorno", x), names(df_dist))]
        adicional_km_col_idx = findfirst(x -> occursin("Adicional", x) && occursin("KM", x) && !occursin("Retorno", x), names(df_dist))
        adicional_km_col  = adicional_km_col_idx !== nothing ? names(df_dist)[adicional_km_col_idx] : nothing

        frete_km_val = df_dist[idx, frete_km_col]
        frete_dist   = parse_brl_value(string(frete_km_val))

        frete_retorno_val = frete_retorno_col !== nothing ? df_dist[idx, frete_retorno_col] : missing
        frete_retorno     = parse_brl_value(string(frete_retorno_val))

        adicional_km_val = adicional_km_col !== nothing ? df_dist[idx, adicional_km_col] : missing
        adicional_km     = parse_brl_value(string(adicional_km_val))

        if frete_dist > 0.0
            rule = TariffRuleDistance(transportadora, modal, km_min, km_max, frete_dist, frete_retorno, adicional_km)
            key  = (transportadora, modal)
            if !haskey(TARIFF_RULES_DISTANCE, key)
                TARIFF_RULES_DISTANCE[key] = TariffRuleDistance[]
            end
            push!(TARIFF_RULES_DISTANCE[key], rule)
        end
    end

    # ===== WEIGHT RULES =====
    df_peso = filter(row -> !ismissing(row.Status) && occursin("Peso", string(row.Status)), df_raw)
    println("  Weight tier rules: $(nrow(df_peso))")

    for (idx, row) in enumerate(eachrow(df_peso))
        transportadora = string(row.Transportador)
        modal = normalize_modal(row.Modal)

        peso_inicial_col = names(df_peso)[findfirst(x -> occursin("Peso Inicial", x), names(df_peso))]
        peso_final_col   = names(df_peso)[findfirst(x -> occursin("Peso Final", x), names(df_peso))]
        frete_peso_col   = names(df_peso)[findfirst(x -> occursin("Frete Peso", x), names(df_peso))]

        peso_inicial_val = df_peso[idx, peso_inicial_col]
        peso_final_val   = df_peso[idx, peso_final_col]
        frete_peso_val   = df_peso[idx, frete_peso_col]

        peso_min = 0.0
        peso_max = Inf

        if !ismissing(peso_inicial_val) && string(peso_inicial_val) != "-"
            try
                peso_min = parse(Float64, string(peso_inicial_val))
            catch
                peso_min = 0.0
            end
        end

        if !ismissing(peso_final_val) && string(peso_final_val) != "-"
            try
                peso_max = parse(Float64, string(peso_final_val))
            catch
                peso_max = Inf
            end
        end

        frete_peso = parse_brl_value(string(frete_peso_val))

        if frete_peso > 0.0
            rule = TariffRuleWeight(transportadora, modal, peso_min, peso_max, frete_peso)
            key  = (transportadora, modal)
            if !haskey(TARIFF_RULES_WEIGHT, key)
                TARIFF_RULES_WEIGHT[key] = TariffRuleWeight[]
            end
            push!(TARIFF_RULES_WEIGHT[key], rule)
        end
    end

    # Sort rules by range start
    for key in keys(TARIFF_RULES_DISTANCE)
        sort!(TARIFF_RULES_DISTANCE[key], by=r -> r.km_min)
    end
    for key in keys(TARIFF_RULES_WEIGHT)
        sort!(TARIFF_RULES_WEIGHT[key], by=r -> r.peso_min)
    end
    for key in keys(TARIFF_RULES_ORDERS)
        sort!(TARIFF_RULES_ORDERS[key], by=r -> r.pedidos_min)
    end

    println("Loaded tariff rules:")
    println("    Distance: $(length(TARIFF_RULES_DISTANCE)) carrier/modal combinations")
    println("    Weight:   $(length(TARIFF_RULES_WEIGHT)) carrier/modal combinations")
end

# --------------------------------------------------------------------------- #
#  Rule lookup
# --------------------------------------------------------------------------- #

"""
Find matching distance-based tariff rule for a given km value.
"""
function find_tariff_rule_distance(distance_km::Float64, carrier::String, modal::String)
    key = (carrier, modal)

    if !haskey(TARIFF_RULES_DISTANCE, key)
        return nothing
    end

    rules = TARIFF_RULES_DISTANCE[key]

    # Exact range match
    for rule in rules
        if distance_km >= rule.km_min && distance_km <= rule.km_max
            return rule
        end
    end

    # Closest rule whose range the distance exceeds
    best_rule = nothing
    for rule in rules
        if distance_km >= rule.km_min && (best_rule === nothing || rule.km_max > best_rule.km_max)
            best_rule = rule
        end
    end

    return best_rule
end

"""
Find matching weight-tier tariff rule.
"""
function find_tariff_rule_weight(total_weight_kg::Float64, carrier::String, modal::String)
    key = (carrier, modal)

    if !haskey(TARIFF_RULES_WEIGHT, key)
        return nothing
    end

    rules = TARIFF_RULES_WEIGHT[key]

    for rule in rules
        if total_weight_kg >= rule.peso_min && total_weight_kg <= rule.peso_max
            return rule
        end
    end

    return nothing
end

"""
Find matching order-quantity tariff rule.
"""
function find_tariff_rule_orders(num_orders::Int, carrier::String, modal::String)
    key = (carrier, modal)

    if !haskey(TARIFF_RULES_ORDERS, key)
        return nothing
    end

    rules = TARIFF_RULES_ORDERS[key]

    for rule in rules
        if num_orders >= rule.pedidos_min && (rule.pedidos_max == -1 || num_orders <= rule.pedidos_max)
            return rule
        end
    end

    return nothing
end

# --------------------------------------------------------------------------- #
#  Cost computation
# --------------------------------------------------------------------------- #

"""
Compute route cost using tariff rules.
For most carriers: distance-based pricing.
For weight-tier carriers: route-level cost based on total weight.
"""
function compute_route_cost(
    distance_km::Float64,
    carrier::String,
    modal::String;
    is_return::Bool=false,
    total_weight_kg::Float64=0.0
)
    # Weight-tier pricing (route-level, based on total route weight)
    if total_weight_kg > 0.0
        weight_rule = find_tariff_rule_weight(total_weight_kg, carrier, modal)
        if weight_rule !== nothing
            return weight_rule.frete_peso
        end
        # Fallback to distance-based if no weight rule found
    end

    # Distance-based pricing
    rule = find_tariff_rule_distance(distance_km, carrier, modal)

    if rule === nothing
        # Fallback: configure per deployment
        return distance_km * 3.5  # default rate per km
    end

    # Base cost
    base_cost = is_return ? rule.frete_retorno : rule.frete_dist

    # If return freight is zero, use outbound
    if base_cost == 0.0
        base_cost = rule.frete_dist
    end

    # Additional per-km cost (if distance exceeds base range)
    if rule.adicional_km > 0.0 && distance_km > rule.km_max && rule.km_max < Inf
        excess_km  = distance_km - rule.km_max
        base_cost += excess_km * rule.adicional_km
    end

    return base_cost
end

"""
Get route-level cost decomposition for MIP: (fixed_cost, variable_rate_per_km).

The tariff is a per-dispatch charge based on total route distance.
We decompose it into:

    cost = f_fixed + rate_per_km * D_route

- f_fixed:      minimum dispatch charge (cost at km=0, i.e. first band)
- rate_per_km:  marginal cost per km (from explicit surcharge or band regression)

This gives the MIP an incentive to consolidate orders into fewer routes
while still accounting for marginal distance cost on each route.
"""
function get_route_cost_components(carrier::String, modal::String)
    key = (carrier, modal)

    # Weight-tier pricing: no distance component
    if haskey(TARIFF_RULES_WEIGHT, key) && !isempty(TARIFF_RULES_WEIGHT[key])
        min_cost = minimum(r.frete_peso for r in TARIFF_RULES_WEIGHT[key])
        return (f_fixed=min_cost, rate_per_km=0.0)
    end

    if !haskey(TARIFF_RULES_DISTANCE, key) || isempty(TARIFF_RULES_DISTANCE[key])
        # configure per deployment
        return (f_fixed=0.0, rate_per_km=0.0)
    end

    rules = sort(TARIFF_RULES_DISTANCE[key], by=r -> r.km_min)

    # Fixed cost = lowest-band freight (minimum dispatch charge)
    f_fixed = rules[1].frete_dist

    # Variable rate per km -- derive from tariff schedule
    # Strategy: use explicit surcharge if present, else regress cost vs km across bands
    rate_per_km = 0.0

    # Check for explicit surcharge in any band
    for r in rules
        if r.adicional_km > 0.0
            rate_per_km = r.adicional_km
            break
        end
    end

    # If no explicit surcharge, compute average rate from band midpoints
    if rate_per_km == 0.0 && length(rules) >= 2
        first_r = rules[1]
        last_r  = rules[end]
        km_first = (first_r.km_min + min(first_r.km_max, 50.0)) / 2.0
        km_last  = (last_r.km_min + min(last_r.km_max, 50.0)) / 2.0
        if km_last > km_first
            rate_per_km = (last_r.frete_dist - first_r.frete_dist) / (km_last - km_first)
        end
    end

    if rate_per_km <= 0.0
        rate_per_km = 0.0  # no variable component derivable
    end

    return (f_fixed=f_fixed, rate_per_km=rate_per_km)
end

"""
Compute arc cost (convenience wrapper for compute_route_cost).
"""
function compute_arc_cost(distance_km::Float64, order_row)
    carrier = "1"       # Default carrier
    modal   = "CARRO"   # Default modal

    if hasproperty(order_row, :modal) && !ismissing(order_row.modal)
        modal = normalize_modal(order_row.modal)
    elseif hasproperty(order_row, :carrier) && !ismissing(order_row.carrier)
        carrier = string(order_row.carrier)
    end

    return compute_route_cost(distance_km, carrier, modal)
end
