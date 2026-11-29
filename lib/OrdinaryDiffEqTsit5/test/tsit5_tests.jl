using OrdinaryDiffEqTsit5, ODEProblemLibrary, DiffEqDevTools, Test
using OrdinaryDiffEqRosenbrock, ADTypes
using OrdinaryDiffEqCore: PIController, get_EEst, get_qmin
using SciMLBase: successful_retcode

testTol = 0.2
dts = (1 // 2) .^ (7:-1:3)

@testset "Tsit5 Convergence ($(["out-of-place", "in-place"][i]))" for i in 1:2
    prob = (ODEProblemLibrary.prob_ode_linear, ODEProblemLibrary.prob_ode_2Dlinear)[i]
    sim = test_convergence(dts, prob, Tsit5())
    @test abs(sim.𝒪est[:l2] - 5) < testTol + 0.2
end

@testset "Adaptive Tsit5 with rational qmin" begin
    for T in (Float32, Float64)
        prob = ODEProblem((u, p, t) -> T(1.0e-20) * t^4, zero(T), (zero(T), one(T)))
        controller = PIController(T(0.2), T(0.08); qmin = 1 // 5)
        mixed_controller = PIController(T(0.2), T(0.08); qmin = 1 // 5, qmax = 10.0f0)
        for options in ((;), (; controller), (; controller = mixed_controller))
            integrator = init(prob, Tsit5(); dt = T(0.1), options...)
            @test get_qmin(integrator) === T(1 // 5)
            @test get_EEst(integrator) isa T
            @test integrator.controller_cache.q11 isa T
            @test integrator.controller_cache.errold isa T
            solve!(integrator)
            sol = integrator.sol
            @test successful_retcode(sol)
            @test sol.t[end] === one(T)
            @test sol.u[end] ≈ T(2.0e-21) rtol = 100eps(T) atol = 0
        end
    end
end

@testset "AutoTsit5 stiffness switch" begin
    # Robertson (chemical kinetics): stiff, non-oscillatory — endpoint comparison is well-posed
    # (van der Pol limit-cycle phase makes endpoint checks brittle).
    function rober(u, p, t)
        y₁, y₂, y₃ = u
        k₁, k₂, k₃ = p
        return [
            -k₁ * y₁ + k₃ * y₂ * y₃,
            k₁ * y₁ - k₂ * y₂^2 - k₃ * y₂ * y₃,
            k₂ * y₂^2,
        ]
    end
    prob = ODEProblem(rober, [1.0, 0.0, 0.0], (0.0, 1.0e5), [0.04, 3.0e7, 1.0e4])

    stiffalg = Rosenbrock23(autodiff = AutoFiniteDiff())
    sol = solve(prob, AutoTsit5(stiffalg); maxiters = 10000)
    @test successful_retcode(sol)
    @test length(unique(sol.alg_choice)) > 1  # switched between nonstiff and stiff

    ref = solve(
        prob, Rodas5P(autodiff = AutoFiniteDiff());
        abstol = 1.0e-8, reltol = 1.0e-8,
    )
    @test successful_retcode(ref)
    @test sol.u[end] ≈ ref.u[end] rtol = 1.0e-3 atol = 1.0e-3
end
