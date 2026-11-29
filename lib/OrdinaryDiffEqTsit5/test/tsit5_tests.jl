using OrdinaryDiffEqTsit5, ODEProblemLibrary, DiffEqDevTools, Test
using OrdinaryDiffEqRosenbrock, ADTypes
using OrdinaryDiffEqCore: CompositeController, PIController, get_EEst, get_qmin,
    get_qmax_first_step, post_newton_controller!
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
        controllers = (
            nothing,
            PIController(T(0.2), T(0.08); qmin = 1 // 5),
            PIController(T(0.2), T(0.08); qmin = 1 // 5, qmax = 10.0f0),
            PIController(T(0.2), T(0.08); qmax = 10.0f0),
        )
        for controller in controllers
            integrator = init(prob, Tsit5(); dt = T(0.1), controller)
            @test get_qmin(integrator) === T(1 // 5)
            @test integrator.controller_cache.q11 isa T
            @test integrator.controller_cache.errold isa T
            step!(integrator)
            @test get_EEst(integrator) isa T
            @test T(1.0e-24) < get_EEst(integrator) < T(1.0e-21)
            solve!(integrator)
            sol = integrator.sol
            @test successful_retcode(sol)
            @test sol.t[end] === one(T)
            @test sol.u[end] ≈ T(2.0e-21) rtol = 100eps(T) atol = 0
        end
    end

    @testset "Small positive lower bounds" begin
        for (T, qmin, cache_type) in (
                (Float16, 1 // (1 << 30), Float32),
                (Float32, UInt128(1) // typemax(UInt128), Float64),
                (Float32, big(1) // (big(1) << 150), BigFloat),
            )
            prob = ODEProblem((u, p, t) -> -u, one(T), (zero(T), one(T)))
            controller = PIController(T(0.2), T(0.08); qmin)
            integrator = init(prob, Tsit5(); dt = T(0.1), controller)
            @test get_qmin(integrator) isa cache_type
            @test get_qmin(integrator) == cache_type(qmin)
            @test isfinite(inv(get_qmin(integrator)))
            solve!(integrator)
            @test successful_retcode(integrator.sol)
        end
    end

    @testset "First-step growth limit" begin
        prob = ODEProblem((u, p, t) -> zero(u), Float16(1), (Float16(0), Float16(10)))
        controller = PIController(Float16(0.2), Float16(0.08); qmax_first_step = 100_000)
        dt = Float16(2.0^-15)
        integrator = init(prob, Tsit5(); dt, dtmax = Float16(10), controller)
        @test get_qmax_first_step(integrator) == 100_000
        step!(integrator)
        @test get_proposed_dt(integrator) ≈ Float16(100_000 * Float64(dt))
    end

    @testset "Finite retry timestep" begin
        prob = ODEProblem((u, p, t) -> -u, Float16(1), (Float16(0), Float16(10)))
        controller = PIController(Float16(0.2), Float16(0.08); failfactor = 100_000)
        integrator = init(prob, Tsit5(); dt = Float16(1), controller)
        post_newton_controller!(integrator, Tsit5())
        @test integrator.dt === Float16(1 // 100_000)
    end

    @testset "Positive PI history initializer" begin
        prob = ODEProblem((u, p, t) -> -8u, Float16(1), (Float16(0), Float16(1)))
        qoldinit = 1 // (1 << 30)
        controller = PIController(1 // 5, 1 // 10; qoldinit)
        dt = Float16(0.1)
        integrator = init(prob, Tsit5(); dt, controller, abstol = Float16(0.01), reltol = Float16(0.01))
        @test integrator.controller_cache.errold == qoldinit
        step!(integrator)
        error = Float64(get_EEst(integrator))
        @test integrator.t === dt
        @test 0 < error < 1
        ratio = clamp(error^0.2 / Float64(qoldinit)^0.1 / 0.9, 1 / 10_000, 5)
        @test get_proposed_dt(integrator) ≈ Float16(Float64(dt) / ratio) rtol = 0.01
    end

    @testset "Different state and time types" begin
        prob = ODEProblem((du, u, p, t) -> (du[1] = -u[1]), Float32[1], (0.0, 1.0))
        controller = PIController(0.2f0, 0.08f0)
        integrator = init(prob, Tsit5(); dt = 0.1, controller)
        @test get_EEst(integrator) isa Float32
        @test integrator.controller_cache.q11 isa Float64
        @test integrator.controller_cache.errold isa Float64

        alg = AutoTsit5(Rosenbrock23(autodiff = AutoFiniteDiff()))
        composite = CompositeController((controller, controller))
        integrator = init(prob, alg; dt = 0.1, controller = composite)
        @test get_EEst(integrator) isa Float32
        @test all(cache -> cache.q11 isa Float64, integrator.controller_cache.caches)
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
