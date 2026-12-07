"""
    module ChoquetCapacity

Choquet capacity-based statistical inference for random fields.
Extracts statistical information from input fields using Choquet integrals,
supporting multiple phases and arbitrary field structures.
"""
module ChoquetCapacity

export FieldData, MomentStatistics, compute_moments, compute_first_moment,
       compute_indicator_moments, compute_volume_fractions

"""
    FieldData{T<:Real, N}

Represents a discretized field with values and associated metadata.

# Fields
- `values::Array{T,N}`: Field values on the discretization grid
- `coords::Vector{Vector{T}}`: Coordinates of grid points (one vector per dimension)
- `phases::Vector{Int}`: Phase indices for each point (default: 1 for all points)
- `phase_names::Dict{Int, String}`: Mapping from phase index to phase name
"""
struct FieldData{T<:Real, N}
    values::Array{T,N}
    coords::Vector{Vector{T}}
    phases::Vector{Int}
    phase_names::Dict{Int, String}
end

function FieldData(values::Array{T,N}, coords::Vector{Vector{T}};
                   phases::Vector{Int}=ones(Int, length(values)),
                   phase_names::Dict{Int, String}=Dict{Int, String}()) where {T<:Real, N}
    @assert length(coords) == N "Coordinate dimensions must match field dimensions"
    @assert length(phases) == length(values) "Phases vector must match field size"
    FieldData{T,N}(values, coords, phases, phase_names)
end

"""
    MomentStatistics{T<:Real}

Storage for computed statistical moments of a field.

# Fields
- `order::Int`: Order of moment (1 for first moment/mean, 2 for second moment, etc.)
- `first_moment::Dict{Int, T}`: First moment (mean) per phase
- `second_moment::Dict{Int, T}`: Second moment per phase (optional)
- `volume_fractions::Dict{Int, T}`: Volume fraction of each phase
"""
struct MomentStatistics{T<:Real}
    order::Int
    first_moment::Dict{Int, T}
    second_moment::Dict{Int, T}
    volume_fractions::Dict{Int, T}
end

function MomentStatistics(::Type{T}) where T<:Real
    MomentStatistics{T}(1, Dict{Int, T}(), Dict{Int, T}(), Dict{Int, T}())
end

"""
    compute_first_moment(field::FieldData{T}) where T<:Real

Compute the first moment (mean) of a field, optionally per phase.

Returns a dictionary mapping phase index to mean value.
"""
function compute_first_moment(field::FieldData{T}) where T<:Real
    moments = Dict{Int, T}()
    phase_counts = Dict{Int, Int}()

    flat_values = vec(field.values)
    flat_phases = vec(reshape(field.phases, size(field.values)))

    for (val, phase) in zip(flat_values, flat_phases)
        if !haskey(moments, phase)
            moments[phase] = zero(T)
            phase_counts[phase] = 0
        end
        moments[phase] += val
        phase_counts[phase] += 1
    end

    for phase in keys(moments)
        moments[phase] /= phase_counts[phase]
    end

    return moments
end

"""
    compute_volume_fractions(field::FieldData{T}) where T<:Real

Compute the volume fraction (proportion) of each phase in the field.

Returns a dictionary mapping phase index to volume fraction.
"""
function compute_volume_fractions(field::FieldData{T}) where T<:Real
    fractions = Dict{Int, T}()
    phase_counts = Dict{Int, Int}()
    total_points = length(field.phases)

    flat_phases = vec(reshape(field.phases, size(field.values)))

    for phase in flat_phases
        phase_counts[phase] = get(phase_counts, phase, 0) + 1
    end

    for phase in keys(phase_counts)
        fractions[phase] = phase_counts[phase] / total_points
    end

    return fractions
end

"""
    compute_indicator_moments(field::FieldData{T}, target_phase::Int, order::Int=1) where T<:Real

Compute moments of indicator functions for a specific phase.

The indicator function is 1 if the point belongs to target_phase, 0 otherwise.

# Arguments
- `field::FieldData`: Input field
- `target_phase::Int`: Phase index for which to compute indicator moments
- `order::Int`: Order of the moment to compute (default: 1)

Returns the computed moment value.
"""
function compute_indicator_moments(field::FieldData{T}, target_phase::Int, order::Int=1) where T<:Real
    flat_values = vec(field.values)
    flat_phases = vec(reshape(field.phases, size(field.values)))

    indicator_sum = zero(T)
    count = 0

    for (val, phase) in zip(flat_values, flat_phases)
        if phase == target_phase
            indicator_sum += val^order
            count += 1
        end
    end

    if count == 0
        return zero(T)
    end

    return indicator_sum / count
end

"""
    compute_moments(field::FieldData{T}; moment_order::Int=1) where T<:Real

Compute statistical moments for a field across all phases.

# Arguments
- `field::FieldData`: Input field data
- `moment_order::Int`: Maximum order of moments to compute (default: 1 for first moment only)

Returns a MomentStatistics object containing computed moments and volume fractions.
"""
function compute_moments(field::FieldData{T}; moment_order::Int=1) where T<:Real
    # Compute volume fractions for all phases
    volume_fracs = compute_volume_fractions(field)

    # Compute first moment (mean) per phase
    first_moments = compute_first_moment(field)

    # Compute second moment if requested
    second_moments = Dict{Int, T}()
    if moment_order >= 2
        flat_values = vec(field.values)
        flat_phases = vec(reshape(field.phases, size(field.values)))
        phase_counts = Dict{Int, Int}()

        for (val, phase) in zip(flat_values, flat_phases)
            if !haskey(second_moments, phase)
                second_moments[phase] = zero(T)
                phase_counts[phase] = 0
            end
            second_moments[phase] += val^2
            phase_counts[phase] += 1
        end

        for phase in keys(second_moments)
            second_moments[phase] /= phase_counts[phase]
        end
    end

    return MomentStatistics{T}(moment_order, first_moments, second_moments, volume_fracs)
end

end # module ChoquetCapacity
