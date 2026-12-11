# Neural FMUs in model exchange (ME) mode
Tutorial by Tobias Thummerer

*Last edit: December 3, 2025*

## License


```julia
# Copyright (c) 2021 Tobias Thummerer, Lars Mikelsons
# Licensed under the MIT license. 
# See LICENSE (https://github.com/JuliaFMI/FMIFlux.jl/blob/main/LICENSE) file in the project root for details.
```

## Introduction
Functional mock-up units (FMUs) can easily be seen as containers for simulation models. 

This example shows how to build a very easy neural FMU by combining a model exchange (ME) FMU and an artificial neural network (ANN).
The goal is, to train the hybrid model based on a very simple simulation model.

## Packages
First, import the packages needed:


```julia
# imports
using FMI                       # for importing and simulating FMUs
using FMIFlux                   # for building neural FMUs
using Flux                      # the default machine learning library in Julia
using FMIZoo                    # a collection of demo FMUs
using DifferentialEquations     # the (O)DE solver suite in Julia
using Plots                     # for plotting some results

import Random                   # for random variables (and random initialization)
Random.seed!(1234)              # makes our program deterministic
```




    Random.TaskLocalRNG()



## Code
Next, start and stop time are set for the simulation, as well as some intermediate time points `tSave` to record simulation results.


```julia
tStart = 0.0
tStep = 0.01
tStop = 5.0
tSave = collect(tStart:tStep:tStop);
```

### Complex FMU (ground truth training data)
First, let's load a model from the *FMIZoo.jl*, an easy pendulum including some friction. We will use that to generate training data.


```julia
# let's load the FMU in ME-mode (some FMUs support multiple simulation modes)
fmu_gt = loadFMU("SpringFrictionPendulum1D", "Dymola", "2022x"; type=:ME)  

# and print some info
info(fmu_gt)   
```

    #################### Begin information for FMU ####################
    	Model name:			SpringFrictionPendulum1D
    	FMI-Version:			2.0
    	GUID:				{2e178ad3-5e9b-48ec-a7b2-baa5669efc0c}
    	Generation tool:		Dymola Version 2022x (64-bit), 2021-10-08
    	Generation time:		2022-05-19T06:54:12Z
    	Var. naming conv.:		structured
    	Event indicators:		24
    	Inputs:				0
    	Outputs:			0
    	States:				2
    		33554432 ["mass.s"]
    		33554433 ["mass.v_relfric", "mass.v"]
    	Parameters:			12
    		16777216 ["fricScale"]
    		16777217 ["s0"]
    		16777218 ["v0"]
    		16777219 ["fixed.s0"]
    		...
    		16777223 ["mass.smin"]
    		16777224 ["mass.v_small"]
    		16777225 ["mass.L"]
    		16777226 ["mass.m"]
    		16777227 ["mass.fexp"]
    	Supports Co-Simulation:		true
    		Model identifier:	SpringFrictionPendulum1D
    		Get/Set State:		true
    		Serialize State:	true
    		Dir. Derivatives:	true
    		Var. com. steps:	true
    		Input interpol.:	true
    		Max order out. der.:	1
    	Supports Model-Exchange:	true
    		Model identifier:	SpringFrictionPendulum1D
    		Get/Set State:		true
    		Serialize State:	true
    		Dir. Derivatives:	true
    ##################### End information for FMU #####################
    

Next, the start state `x0` is defined, together with some variables to be recorded `vrs` (they are identified by the names that where used during export of the FMU). The FMU is simulated and the results are plotted.


```julia
# the initial state we start our simulation with, position (0.5 m) and velocity (0.0 m/s) of the pendulum
x0 = [0.5, 0.0] 

# some variables we are interested in, so let's record them: position, velocity and acceleration
vrs = ["mass.s", "mass.v", "mass.a"]  

# simulate the FMU ...
sol_gt = simulate(fmu_gt, (tStart, tStop); recordValues=vrs, saveat=tSave, x0=x0)    

# ... and plot it! (but only the recorded values, not the states)
plot(sol_gt; states=false)                                                                    
```

    Simulating ME-FMU ...   0%|█                            |  ETA: N/A

    Simulating ME-FMU ... 100%|█████████████████████████████| Time: 0:00:15
    




    
![svg](simple_hybrid_ME_files/simple_hybrid_ME_10_2.svg)
    



After the simulation, specific variables can be extracted. We will use them for the later training - as training data!


```julia
pos_gt = getValue(sol_gt, "mass.s")
```




    501-element Vector{Float64}:
     0.5
     0.5002131418271644
     0.500854887495059
     0.5019281657516875
     0.5034351795370763
     0.5053774247453302
     0.5077556992635474
     0.510570115246666
     0.5138201143130435
     0.5175045122463331
     0.5216215011753041
     0.5261686495738437
     0.5311429032388398
     ⋮
     1.061597663640778
     1.0627088952886812
     1.0636913543792783
     1.064543065894211
     1.0652621409929015
     1.0658467645458356
     1.066295200389158
     1.0666058151214095
     1.066777065009033
     1.0668132528621859
     1.066813252861186
     1.066813252860186



Now, we can release the FMU again - we don't need it anymore.


```julia
unloadFMU(fmu_gt)
```

### Simple FMU
Now, we load an even more simple system, that we use as *core* for our neural FMU: A pendulum *without* friction. Again, we load, simulate and plot the FMU and its results.


```julia
fmu = loadFMU("SpringPendulum1D", "Dymola", "2022x"; type=:ME)
info(fmu)

sol_fmu = simulate(fmu, (tStart, tStop); recordValues=vrs, saveat=tSave)
plot(sol_fmu)
```

    #################### Begin information for FMU ####################
    	Model name:			SpringPendulum1D
    	FMI-Version:			2.0
    	GUID:				{fc15d8c4-758b-48e6-b00e-5bf47b8b14e5}
    	Generation tool:		Dymola Version 2022x (64-bit), 2021-10-08
    	Generation time:		2022-05-19T06:54:23Z
    	Var. naming conv.:		structured
    	Event indicators:		0
    	Inputs:				0
    	Outputs:			0
    	States:				2
    		33554432 ["mass.s"]
    		33554433 ["mass.v"]
    	Parameters:			7
    		16777216 ["mass_s0"]
    		16777217 ["mass_v0"]
    		16777218 ["fixed.s0"]
    		16777219 ["spring.c"]
    		16777220 ["spring.s_rel0"]
    		16777221 ["mass.m"]
    		16777222 ["mass.L"]
    	Supports Co-Simulation:		true
    		Model identifier:	SpringPendulum1D
    		Get/Set State:		true
    		Serialize State:	true
    		Dir. Derivatives:	true
    		Var. com. steps:	true
    		Input interpol.:	true
    		Max order out. der.:	1
    	Supports Model-Exchange:	true
    		Model identifier:	SpringPendulum1D
    		Get/Set State:		true
    		Serialize State:	true
    		Dir. Derivatives:	true
    ##################### End information for FMU #####################

    
    




    
![svg](simple_hybrid_ME_files/simple_hybrid_ME_16_2.svg)
    



### Neural FMU
Now the fun begins, let's combine the loaded FMU and the ANN! 


```julia
# get number of states
numStates = getNumberOfStates(fmu)

net = Chain(x -> fmu(x=x, dx_refs=:all),    # we can use the FMU just like any other neural network layer!
            Dense(numStates, 16, tanh),     # some additional dense layers ...
            Dense(16, 16, tanh),
            Dense(16, numStates))

# the neural FMU is constructed by providing the FMU, the net topology, start and stop time and a solver (here: Tsit5)
neuralFMU = ME_NeuralFMU(fmu, net, (tStart, tStop), Tsit5(); saveat=tSave);
```

Now, we can check how the neural FMU performs before the actual training!


```julia
solutionBefore = neuralFMU(x0)
plot(solutionBefore)
```




    
![svg](simple_hybrid_ME_files/simple_hybrid_ME_20_0.svg)
    



Not that ideal... let's add our ground truth data to compare!


```julia
plot!(sol_gt; values=false)
```




    
![svg](simple_hybrid_ME_files/simple_hybrid_ME_22_0.svg)
    



Ufff... only the starting state for position and velocity is correct. Training seems a good idea here!

### Loss function
Before we can train the neural FMU, we need to define a loss function. We use the common mean-squared-error (MSE) here.


```julia
function loss(p)
    # simulate the neural FMU by calling it
    sol_nfmu = neuralFMU(x0; p=p)

    # we use the first state, because we know that's the position
    pos_nfmu = getState(sol_nfmu, 1; isIndex=true)

    # we could also identify the position state by its name
    #pos_nfmu = getState(solution, "mass.s")
    
    FMIFlux.Losses.mse(pos_gt, pos_nfmu) 
end
```




    loss (generic function with 1 method)



### Callback
Further, we define a simple logging function for our training.


```julia
global counter = 0
function callback(p)
    global counter += 1
    if counter % 20 == 1
        lossVal = loss(p)
        @info "Loss [$(counter)]: $(round(lossVal, digits=6))"
    end
end
```




    callback (generic function with 1 method)



### Training
For training, we only need to extract the parameters to optimize and pass it to a pre-build train command `FMIFlux.train!`.


```julia
optim = Adam()

p = FMIFlux.params(neuralFMU)

FMIFlux.train!(
    loss, 
    neuralFMU,
    Iterators.repeated((), 500), 
    optim; 
    cb=()->callback(p)
) 
```

    [ Info: Loss [1]: 0.061169
    

    [ Info: Loss [21]: 0.040777
    

    [ Info: Loss [41]: 0.04044
    

    [ Info: Loss [61]: 0.039736
    

    [ Info: Loss [81]: 0.039079
    

    [ Info: Loss [101]: 0.038138
    

    [ Info: Loss [121]: 0.035549
    

    [ Info: Loss [141]: 0.021025
    

    [ Info: Loss [161]: 0.006504
    

    [ Info: Loss [181]: 0.004409
    

    [ Info: Loss [201]: 0.003924
    

    [ Info: Loss [221]: 0.00363
    

    [ Info: Loss [241]: 0.003368
    

    [ Info: Loss [261]: 0.00312
    

    [ Info: Loss [281]: 0.002881
    

    [ Info: Loss [301]: 0.002648
    

    [ Info: Loss [321]: 0.002422
    

    [ Info: Loss [341]: 0.002205
    

    [ Info: Loss [361]: 0.001996
    

    [ Info: Loss [381]: 0.001797
    

    [ Info: Loss [401]: 0.001611
    

    [ Info: Loss [421]: 0.001437
    

    [ Info: Loss [441]: 0.001275
    

    [ Info: Loss [461]: 0.001126
    

    [ Info: Loss [481]: 0.000989
    

## Results
Finally, we can compare the results before and after training, as well as the ground truth data:


```julia
solutionAfter = neuralFMU(x0)

fig = plot(solutionBefore; stateIndices=1:1, label="Neural FMU (before)", ylabel="position [m]")
plot!(fig, solutionAfter; stateIndices=1:1, label="Neural FMU (after)")
plot!(fig, tSave, pos_gt; label="ground truth")
fig
```




    
![svg](simple_hybrid_ME_files/simple_hybrid_ME_31_0.svg)
    



Finally, the FMU is unloaded and memory released.


```julia
unloadFMU(fmu)
```

### Source

[1] Tobias Thummerer, Lars Mikelsons and Josef Kircher. 2021. **NeuralFMU: towards structural integration of FMUs into neural networks.** Martin Sjölund, Lena Buffoni, Adrian Pop and Lennart Ochel (Ed.). Proceedings of 14th Modelica Conference 2021, Linköping, Sweden, September 20-24, 2021. Linköping University Electronic Press, Linköping (Linköping Electronic Conference Proceedings ; 181), 297-306. [DOI: 10.3384/ecp21181297](https://doi.org/10.3384/ecp21181297)


## Build information
This example was automatically built at:


```julia
# check package build information for reproducibility
import Pkg; Pkg.status()
```

    Status `D:\a\FMIFlux.jl\FMIFlux.jl\examples\Project.toml`
      [0c46a032] DifferentialEquations v8.1.1
      [14a09403] FMI v1.0.1
      [fabad875] FMIFlux v1.0.0 `D:\a\FMIFlux.jl\FMIFlux.jl`
      [9fcbc62e] FMIImport v1.4.2
      [724179cf] FMIZoo v1.4.1
    ⌃ [587475ba] Flux v0.16.15
      [7073ff75] IJulia v1.34.5
      [033835bb] JLD2 v0.6.7
      [b964fa9f] LaTeXStrings v1.4.1
      [f0f68f2c] PlotlyJS v0.18.18
      [91a5bcdd] Plots v1.41.10
      [9a3f8284] Random
    Info Packages marked with ⌃ have new versions available and may be upgradable.
    
