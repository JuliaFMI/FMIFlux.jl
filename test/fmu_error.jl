#
# Copyright (c) 2021 Tobias Thummerer, Lars Mikelsons
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

# An FMU that returns `fmi2StatusError` during solving must not throw (with `assertOnError=false`),
# the solve is terminated and the solution is marked with `success=false` (issue #156).

using Flux
using DifferentialEquations

fmu = loadFMU("SpringPendulum1D", EXPORTINGTOOL, EXPORTINGVERSION; type = :ME)

# the tests assert on errors by default, here the error must be handled by the solve
fmu.executionConfig = deepcopy(fmu.executionConfig)
fmu.executionConfig.assertOnError = false

numStates = length(fmu.modelDescription.stateValueReferences)
net =
    Chain(x -> fmu(; x = x, dx_refs = :all), Dense(numStates, 8, tanh), Dense(8, numStates))
problem = ME_NeuralFMU(fmu, net, (0.0, 1.0), Tsit5(); saveat = 0.0:0.1:1.0)
recordValues = ["mass.s"]

solution = problem(X0; recordValues = recordValues)
@test solution.success

# replacement for `fmi2CompletedIntegratorStep`, that fails beginning with the third call
global FAILING_STEP_CALLS = 0
function failingCompletedIntegratorStep(
    _c::Ptr{Cvoid},
    noSetFMUStatePriorToCurrentPoint::fmi2Boolean,
    enterEventMode::Ptr{fmi2Boolean},
    terminateSimulation::Ptr{fmi2Boolean},
)::fmi2Status
    global FAILING_STEP_CALLS += 1
    unsafe_store!(enterEventMode, fmi2False)
    unsafe_store!(terminateSimulation, fmi2False)
    return FAILING_STEP_CALLS >= 3 ? fmi2StatusError : fmi2StatusOK
end

cCompletedIntegratorStep = fmu.cCompletedIntegratorStep
fmu.cCompletedIntegratorStep = @cfunction(
    failingCompletedIntegratorStep,
    fmi2Status,
    (Ptr{Cvoid}, fmi2Boolean, Ptr{fmi2Boolean}, Ptr{fmi2Boolean})
)

solution = problem(X0; recordValues = recordValues)
@test !solution.success
@test solution.states.t[end] < 1.0

# the FMU is usable again after the failed solve
fmu.cCompletedIntegratorStep = cCompletedIntegratorStep
solution = problem(X0; recordValues = recordValues)
@test solution.success
@test solution.states.t[end] == 1.0

unloadFMU(fmu)
