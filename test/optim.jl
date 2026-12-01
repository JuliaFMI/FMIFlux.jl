#
# Copyright (c) 2021 Tobias Thummerer, Lars Mikelsons
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

# Training with optimisers from Optim.jl (see `OptimExt`), same structure as hybrid_ME.jl.
# The NeuralFMU setups only differ in the gradient, which is checked in hybrid_ME.jl, so a
# subset of its setups is enough to test the optimiser interface (and keeps the test time low).

using Flux
using DifferentialEquations
using FMIFlux.Optim

import Random
Random.seed!(1234);

t_start = 0.0
t_step = 0.01
t_stop = 5.0
tData = t_start:t_step:t_stop

# generate training data
posData, velData, accData = syntTrainingData(tData)

# load FMU for NeuralFMU
fmu = loadFMU("SpringPendulum1D", EXPORTINGTOOL, EXPORTINGVERSION; type = :ME)

# loss function for training
losssum = function (p)
    global problem, X0, posData
    solution = problem(X0; p = p, saveat = tData)

    if !solution.success
        return Inf
    end

    posNet = getState(solution, 1; isIndex = true)
    velNet = getState(solution, 2; isIndex = true)

    return Flux.Losses.mse(posNet, posData) + Flux.Losses.mse(velNet, velData)
end

numStates = length(fmu.modelDescription.stateValueReferences)

# some NeuralFMU setups (from hybrid_ME.jl)
nets = []

c1 = CacheLayer()
c2 = CacheRetrieveLayer(c1)
c3 = CacheLayer()
c4 = CacheRetrieveLayer(c3)

init = Flux.glorot_uniform

# 1. default ME-NeuralFMU (learn dynamics and states, almost-neutral setup, parameter count << 100)
net = Chain(
    x -> c1(x),
    Dense(numStates, 1, tanh; init = init),
    x -> c2(x[1], 2), # [ANN(x), x[2]]: replace the position, keep the velocity
    x -> fmu(; x = x, dx_refs = :all),
    x -> c3(x),
    Dense(numStates, 1, tanh; init = init),
    x -> c4(1, x[1]),
)
push!(nets, net)

# 2. default ME-NeuralFMU (learn dynamics)
net = Chain(
    x -> fmu(; x = x, dx_refs = :all),
    x -> c3(x),
    Dense(numStates, 8, tanh; init = init),
    Dense(8, 16, tanh; init = init),
    Dense(16, 1, tanh; init = init),
    x -> c4(1, x[1]),
)
push!(nets, net)

# 3. an empty NeuralFMU (this does only make sense for debugging)
net = Chain(x -> fmu(x = x, dx_refs = :all))
push!(nets, net)

solvers = [Tsit5()]#, Rosenbrock23(autodiff=false)]

for solver in solvers
    @testset "Solver: $(solver)" begin
        for i = 1:length(nets)
            @testset "Net setup $(i)/$(length(nets)) (Continuous NeuralFMU)" begin
                global nets, problem, iterCB
                global LAST_LOSS, FAILED_GRADIENTS

                # gradient descent with fixed step size, like `OPTIMISER(ETA)` in hybrid_ME.jl
                optim = GradientDescent(;
                    alphaguess = ETA,
                    linesearch = Optim.LineSearches.Static(),
                )

                net = nets[i]
                problem = ME_NeuralFMU(fmu, net, (t_start, t_stop), solver)
                @test problem != nothing

                # [Note] this is not needed from a mathematical perspective, because the system is continuously differentiable
                if i == 1
                    problem.modifiedState = true
                end

                # train it ...
                p_net = FMIFlux.params(problem)

                solutionBefore = problem(X0; p = p_net, saveat = tData)
                if solutionBefore.success
                    @test length(solutionBefore.states.t) == length(tData)
                    @test solutionBefore.states.t[1] == t_start
                    @test solutionBefore.states.t[end] == t_stop
                end

                LAST_LOSS = losssum(p_net)
                @info "Start-Loss for net #$i: $(LAST_LOSS)"

                if length(p_net) == 0
                    @info "The following warning is not an issue, because training on zero parameters must throw a warning:"
                end

                FAILED_GRADIENTS = 0
                FMIFlux.train!(
                    losssum,
                    problem,
                    Iterators.repeated((), NUMSTEPS),
                    optim;
                    gradient = GRADIENT,
                    cb = () -> callback(p_net),
                )
                @info "Failed Gradients: $(FAILED_GRADIENTS) / $(NUMSTEPS)"
                @test FAILED_GRADIENTS <= FAILED_GRADIENTS_QUOTA * NUMSTEPS

                # check results
                solutionAfter = problem(X0; p = p_net, saveat = tData)
                if solutionAfter.success
                    @test length(solutionAfter.states.t) == length(tData)
                    @test solutionAfter.states.t[1] == t_start
                    @test solutionAfter.states.t[end] == t_stop
                end

            end
        end
    end
end

# Other kinds of Optim.jl optimisers: with line search (several loss and gradient evaluations per
# step), with own optimiser state and zeroth order (without gradient). One step of these does not
# necessarily decrease the loss (e.g. NelderMead only changes its simplex), so the loss is checked
# after all steps.
# The line search only shortens the initial step (of length `alpha`): an unbounded line search (the
# default `HagerZhang`) may evaluate far away parameters, which can take very long to simulate.
@testset "Optimiser: $(name)" for (name, optim) in (
    (
        "BFGS",
        BFGS(;
            alphaguess = Optim.LineSearches.InitialStatic(; alpha = 1e-2, scaled = true),
            linesearch = Optim.LineSearches.BackTracking(),
        ),
    ),
    ("Adam", Optim.Adam(; alpha = 1e-3)),
    ("NelderMead", NelderMead()),
)
    global problem

    problem = ME_NeuralFMU(fmu, nets[2], (t_start, t_stop), Tsit5())
    p_net = FMIFlux.params(problem)

    lossBefore = losssum(p_net)
    FMIFlux.train!(
        losssum,
        problem,
        Iterators.repeated((), NUMSTEPS),
        optim;
        gradient = GRADIENT,
    )
    lossAfter = losssum(p_net)
    @info "Loss with $(name): $(lossBefore) -> $(lossAfter)"
    @test lossAfter < lossBefore
end

@test length(fmu.components) <= 1

unloadFMU(fmu)
