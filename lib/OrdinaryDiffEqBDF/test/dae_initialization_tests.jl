using OrdinaryDiffEqBDF, StaticArrays, LinearAlgebra, Test, ADTypes, SciMLBase
using OrdinaryDiffEqNonlinearSolve

f = function (du, u, p, t)
    out1 = -0.04u[1] + 1.0e4 * u[2] * u[3] - du[1]
    out2 = +0.04u[1] - 3.0e7 * u[2]^2 - 1.0e4 * u[2] * u[3] - du[2]
    out3 = u[1] + u[2] + u[3] - 1.0
    return [out1, out2, out3]
end

u₀ = [1.0, 0, 0]
du₀ = [0.0, 0.0, 0.0]
tspan = (0.0, 100000.0)
differential_vars = [true, true, false]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

integrator = init(prob, DImplicitEuler(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

integrator = init(prob, DFBDF(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

u₀ = [1.0, 0, 0.2]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())
@test integrator.u ≈ [1.0, 0, 0.0] atol = 1.0e-9
integrator = init(
    prob, DABDF2(), initializealg = OrdinaryDiffEqNonlinearSolve.ShampineCollocationInit()
)
@test !(integrator.u ≈ [1.0, 0, 0.0])

u₀ = [1.0, 0, 0.2]
prob = DAEProblem(f, du₀, u₀, tspan)
integrator = init(prob, DABDF2(), initializealg = ShampineCollocationInit())
@test !(integrator.u ≈ [1.0, 0, 0.0])

f = function (out, du, u, p, t)
    out[1] = -0.04u[1] + 1.0e4 * u[2] * u[3] - du[1]
    out[2] = +0.04u[1] - 3.0e7 * u[2]^2 - 1.0e4 * u[2] * u[3] - du[2]
    out[3] = u[1] + u[2] + u[3] - 1.0
    return
end

u₀ = [1.0, 0, 0]
du₀ = [0.0, 0.0, 0.0]
tspan = (0.0, 100000.0)
differential_vars = [true, true, false]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())
integrator2 = init(prob, DABDF2(autodiff = AutoFiniteDiff()), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

@test integrator2.du[1] ≈ -0.04 atol = 1.0e-99
@test integrator2.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator2.u ≈ u₀ atol = 1.0e-9

integrator = init(prob, DImplicitEuler(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

integrator = init(prob, DFBDF(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ -0.04 atol = 1.0e-9
@test integrator.du[2] ≈ 0.04 atol = 1.0e-9
@test integrator.u ≈ u₀ atol = 1.0e-9

u₀ = [1.0, 0, 0.2]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())
@test integrator.u ≈ [1.0, 0, 0.0] atol = 1.0e-9
integrator = init(
    prob, DABDF2(), initializealg = OrdinaryDiffEqNonlinearSolve.ShampineCollocationInit()
)
@test !(integrator.u ≈ [1.0, 0, 0.0])

u₀ = [1.0, 0, 0.2]
prob = DAEProblem(f, du₀, u₀, tspan)
integrator = init(prob, DABDF2(), initializealg = ShampineCollocationInit())
@test !(integrator.u ≈ [1.0, 0, 0.0])

# Need to be able to find the consistent solution of this problem, broken right now
# analytical solution:
#   u[1](t) ->  cos(t)
#   u[2](t) -> -sin(t)
#   u[3](t) -> 2cos(t)
f = function (out, du, u, p, t)
    out[1] = du[1] - u[2]
    out[2] = du[2] + u[3] - cos(t)
    out[3] = u[1] - cos(t)
    return
end

u₀ = [1.0, 0.0, 0.0]
du₀ = [0.0, 0.0, 0.0]
tspan = (0.0, 1.0)
differential_vars = [true, true, false]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(
    prob, DABDF2(); initializealg = OrdinaryDiffEqNonlinearSolve.ShampineCollocationInit()
)

@test integrator.du[1] ≈ 0.0 atol = 1.0e-9
@test_broken integrator.du[2] ≈ -1.0 atol = 1.0e-9
@test_broken integrator.u[3] ≈ 2.0 atol = 1.0e-9

struct UnusedParam
end

# test iip dae initialization with parameters without eltype/length
probp = DAEProblem(f, du₀, u₀, tspan, UnusedParam(); differential_vars)
for initializealg in (
        OrdinaryDiffEqNonlinearSolve.ShampineCollocationInit(),
        OrdinaryDiffEqNonlinearSolve.BrownFullBasicInit(),
    )
    @test isapprox(
        init(probp, DABDF2(); initializealg).u, init(prob, DABDF2(); initializealg).u
    )
end

f = function (du, u, p, t)
    return du - u
end

u₀ = SVector(1.0)
du₀ = SVector(0.0)
tspan = (0.0, 1.0)
differential_vars = SVector(true)
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())

@test integrator.du ≈ [1.0] atol = 1.0e-9

f = function (du, u, p, t)
    return du .- u
end

u₀ = SA[1.0, 1.0]
du₀ = SA[0.0, 0.0]
tspan = (0.0, 1.0)
differential_vars = [true, true]
prob = DAEProblem(f, du₀, u₀, tspan; differential_vars)
integrator = init(prob, DABDF2(), initializealg = BrownFullBasicInit())

@test integrator.du[1] ≈ 1.0 atol = 1.0e-9
@test integrator.du[2] ≈ 1.0 atol = 1.0e-9
# test oop DAE initialization with parameters without eltype/length
probp = DAEProblem(f, du₀, u₀, tspan, UnusedParam(); differential_vars)
for initializealg in (
        OrdinaryDiffEqNonlinearSolve.ShampineCollocationInit(),
        OrdinaryDiffEqNonlinearSolve.BrownFullBasicInit(),
    )
    @test isapprox(
        init(probp, DABDF2(); initializealg).u, init(prob, DABDF2(); initializealg).u
    )
end

# Vector abstol with default CheckInit must not MethodError (OrdinaryDiffEq #1214).
# Residual is already consistent, so initialization should succeed.
@testset "Vector abstol CheckInit (#1214)" begin
    function dae1214!(resid, du, u, p, t)
        resid[1] = du[1] + u[1]
        resid[2] = u[2] - u[1]
        return nothing
    end
    u0 = [1.0, 1.0]
    du0 = [-1.0, -1.0]
    prob = DAEProblem(
        dae1214!, du0, u0, (0.0, 1.0); differential_vars = [true, false]
    )
    abstol = [1.0e-6, 1.0e-6]
    for alg in (DABDF2(), DFBDF(), DImplicitEuler())
        sol = solve(prob, alg; abstol, reltol = 1.0e-6)
        @test SciMLBase.successful_retcode(sol)
    end
end

@testset "OverrideInit for DAEs" begin
    function residual(du, u, p, t)
        return [du[1] - p * u[1], u[2] - u[1]]
    end
    function residual!(out, du, u, p, t)
        out[1] = du[1] - p * u[1]
        out[2] = u[2] - u[1]
        return nothing
    end

    initprob = NonlinearProblem([1.0, 0.0, 0.0, 0.0], 2.0) do x, u1
        u2, p, du1, du2 = x
        return [u2 - u1, p - 2, du1 - p * u1, du2 - du1]
    end
    state_map(sol) = [sol.prob.p, sol.u[1]]
    parameter_map(_, sol) = sol.u[2]
    derivative_map(sol) = sol.u[3:4]
    legacy_data = SciMLBase.OverrideInitData(initprob, nothing, state_map, parameter_map)
    h = 0.0625

    for mapped in (false, true)
        if mapped && !hasproperty(legacy_data, :initializeprob_du0map)
            @test_skip hasproperty(legacy_data, :initializeprob_du0map)
            continue
        end
        initialization_data = if mapped
            SciMLBase.OverrideInitData(
                initprob, nothing, state_map, parameter_map; initializeprob_du0map = derivative_map
            )
        else
            legacy_data
        end

        for rhs in (residual, residual!)
            du0 = mapped ? zeros(2) : fill(4.0, 2)
            f = DAEFunction(rhs; initialization_data)
            prob = DAEProblem(
                f, du0, [2.0, 0.0], (0.0, h), 0.0; differential_vars = [true, false]
            )
            integ = init(prob, DImplicitEuler(); dt = h, adaptive = false)
            @test integ.sol.retcode != ReturnCode.InitialFailure
            @test integ.u ≈ [2.0, 2.0]
            @test integ.p ≈ 2.0
            @test integ.du ≈ [4.0, 4.0]
            @test integ.duprev ≈ [4.0, 4.0]
            @test integ.k[1] ≈ [4.0, 4.0]
            @test residual(integ.du, integ.u, integ.p, integ.t) ≈ [0.0, 0.0] atol = 1.0e-9
            @test du0 == (mapped ? zeros(2) : fill(4.0, 2))

            step!(integ)
            @test integ.t ≈ h
            @test integ.u ≈ fill(2 / (1 - 2h), 2)
        end
    end
end
