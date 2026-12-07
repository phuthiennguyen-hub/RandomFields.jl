"""
Example: Using the ChoquetCapacity module to extract statistical information from fields.

This example demonstrates:
1. Creating a field with multiple phases
2. Computing volume fractions
3. Extracting first moment (mean) information
4. Working with indicator moments
"""

using RandomFields
using RandomFields.ChoquetCapacity

# Example 1: Simple uniform field with single phase
println("\n" * repeat("=", 60))
println("Example 1: Single-phase field")
println(repeat("=", 60))

values_1 = Float64[1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0]
coords_1 = [Float64.(0:2), Float64.(0:2)]
field_1 = FieldData(values_1, coords_1)

println("\nField values:")
println(values_1)

stats_1 = compute_moments(field_1, moment_order=1)
println("\nStatistics:")
println("  Volume fractions: ", stats_1.volume_fractions)
println("  First moment (mean): ", stats_1.first_moment)

# Example 2: Multi-phase field with microstructure
println("\n" * repeat("=", 60))
println("Example 2: Multi-phase field (2D microstructure)")
println(repeat("=", 60))

# Create a 4x4 field representing a two-phase microstructure
# Phase 1: stiffer material with higher property values
# Phase 2: softer material with lower property values
values_2 = Float64[
    10.0  10.5  2.0  2.5
     9.5  10.0  2.5  2.0
     1.5   2.0 11.0 10.5
     2.5   2.0 10.5 11.0
]

# Column-major indexing: define which phase each point belongs to
phases_2 = [1, 1, 2, 2,  1, 1, 2, 2,  2, 2, 1, 1,  2, 2, 1, 1]

coords_2 = [Float64.(0:3), Float64.(0:3)]
phase_names_2 = Dict(1 => "Stiff Phase", 2 => "Soft Phase")

field_2 = FieldData(values_2, coords_2, phases=phases_2, phase_names=phase_names_2)

println("\nField values:")
println(values_2)
println("\nPhase assignment (column-major):")
println(reshape(phases_2, size(values_2)))

stats_2 = compute_moments(field_2, moment_order=2)

println("\nStatistics:")
println("  Order of moments computed: ", stats_2.order)
println("\n  Volume fractions:")
for (phase, frac) in stats_2.volume_fractions
    phase_name = get(phase_names_2, phase, "Phase $phase")
    println("    ", phase_name, " (", phase, "): ", round(frac, digits=4))
end

println("\n  First moments (mean property values):")
for (phase, moment) in stats_2.first_moment
    phase_name = get(phase_names_2, phase, "Phase $phase")
    println("    ", phase_name, " (", phase, "): ", round(moment, digits=4))
end

println("\n  Second moments:")
for (phase, moment) in stats_2.second_moment
    phase_name = get(phase_names_2, phase, "Phase $phase")
    println("    ", phase_name, " (", phase, "): ", round(moment, digits=4))
end

# Example 3: Computing statistics for specific phases using indicators
println("\n" * repeat("=", 60))
println("Example 3: Indicator moments for phase-specific analysis")
println(repeat("=", 60))

println("\nIndicator first moments (mean within each phase):")
for phase in 1:2
    indicator_1st = compute_indicator_moments(field_2, phase, 1)
    phase_name = get(phase_names_2, phase, "Phase $phase")
    println("  ", phase_name, ": ", round(indicator_1st, digits=4))
end

println("\nIndicator second moments (variance base within each phase):")
for phase in 1:2
    indicator_2nd = compute_indicator_moments(field_2, phase, 2)
    phase_name = get(phase_names_2, phase, "Phase $phase")
    println("  ", phase_name, ": ", round(indicator_2nd, digits=4))
end

# Example 4: 3D field
println("\n" * repeat("=", 60))
println("Example 4: 3D field example")
println(repeat("=", 60))

# Create a small 3D field (2x2x2)
values_3d = Float64[1.0 2.0; 3.0 4.0;;;
                     5.0 6.0; 7.0 8.0]
coords_3d = [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]
field_3d = FieldData(values_3d, coords_3d)

stats_3d = compute_moments(field_3d, moment_order=1)
println("\n3D Field - First moment (mean):", round(stats_3d.first_moment[1], digits=4))

println("\nExample completed!")
