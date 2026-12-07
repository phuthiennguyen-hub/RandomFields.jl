using RandomFields
using RandomFields.ChoquetCapacity
using Test

@testset "ChoquetCapacity.jl" begin
    @testset "FieldData construction" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        field = FieldData(values, coords)

        @test size(field.values) == (2, 2)
        @test length(field.phases) == 4
        @test all(field.phases .== 1)
    end

    @testset "Multi-phase field" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        phases = [1, 1, 2, 2]
        field = FieldData(values, coords, phases=phases)

        @test field.phases == phases
        volume_fracs = compute_volume_fractions(field)
        @test volume_fracs[1] ≈ 0.5
        @test volume_fracs[2] ≈ 0.5
    end

    @testset "First moment computation" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        field = FieldData(values, coords)

        first_moment = compute_first_moment(field)
        @test first_moment[1] ≈ 2.5
    end

    @testset "First moment per phase" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        phases = [1, 1, 2, 2]
        field = FieldData(values, coords, phases=phases)

        first_moment = compute_first_moment(field)
        # In Julia, matrices are column-major: values flatten as [1.0, 3.0, 2.0, 4.0]
        # With phases [1, 1, 2, 2]: phase 1 gets [1.0, 3.0], phase 2 gets [2.0, 4.0]
        @test first_moment[1] ≈ 2.0
        @test first_moment[2] ≈ 3.0
    end

    @testset "compute_moments function" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        field = FieldData(values, coords)

        stats = compute_moments(field, moment_order=1)
        @test stats.order == 1
        @test stats.first_moment[1] ≈ 2.5
        @test stats.volume_fractions[1] ≈ 1.0
    end

    @testset "Indicator moments" begin
        values = [1.0 2.0; 3.0 4.0]
        coords = [[0.0, 1.0], [0.0, 1.0]]
        phases = [1, 1, 2, 2]
        field = FieldData(values, coords, phases=phases)

        # In Julia, matrices are column-major: values flatten as [1.0, 3.0, 2.0, 4.0]
        # With phases [1, 1, 2, 2]: phase 1 gets [1.0, 3.0], phase 2 gets [2.0, 4.0]
        indicator_1st = compute_indicator_moments(field, 1, 1)
        @test indicator_1st ≈ 2.0

        indicator_2nd = compute_indicator_moments(field, 2, 1)
        @test indicator_2nd ≈ 3.0
    end
end
