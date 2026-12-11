# ME-NeuralFMU from the Modelica Conference 2021
Tutorial by Johannes Stoljar, Tobias Thummerer

----------

📚📚📚 This tutorial is achieved (so keeping it runnable is low priority). This tutorial further needs heavy refactoring. 📚📚📚

----------

*Last edit: March 29, 2023*

## License


```julia
# Copyright (c) 2021 Tobias Thummerer, Lars Mikelsons, Johannes Stoljar
# Licensed under the MIT license. 
# See LICENSE (https://github.com/JuliaFMI/FMIFlux.jl/blob/main/LICENSE) file in the project root for details.
```

## Motivation
The Julia Package *FMIFlux.jl* is motivated by the application of hybrid modeling. This package enables the user to integrate his simulation model between neural networks (Neural FMU). For this, the simulation model must be exported as FMU (functional mock-up unit), which corresponds to a widely used standard. The big advantage of hybrid modeling with artificial neural networks is, that the effects that are difficult to model (because they might be unknown) can be easily learned by the neural networks. For this purpose, the Neural FMU is trained with measurement data containing the not modeled physical effect. The final product is a simulation model including the originally not modeled effects. Another big advantage of the Neural FMU is that it works with little data, because the FMU already contains the characteristic functionality of the simulation and only the missing effects are added.

Neural FMUs do not need to be as easy as in this example. Basically a Neural FMU can combine different ANN topologies that manipulate any FMU input (system state, system inputs, time) and any FMU output (system state derivative, system outputs, other system variables). However, for this example a Neural FMU topology as shown in the following picture is used.

![NeuralFMU.svg](https://github.com/JuliaFMI/FMIFlux.jl/blob/main/docs/src/examples/img/NeuralFMU.svg?raw=true)

*Neural FMU (ME) from* [[1]](#Source).

## Introduction to the example
In this example, simplified modeling of a one-dimensional spring pendulum (without friction) is compared to a model of the same system that includes a nonlinear friction model. The FMU with the simplified model will be named *simpleFMU* in the following and the model with the friction will be named *realFMU*. At the beginning, the actual state of both simulations is shown, whereby clear deviations can be seen in the graphs. In addition, the initial states are changed for both models and these graphs are also contrasted, and the differences can again be clearly seen. The *realFMU* serves as a reference graph. The *simpleFMU* is then integrated into a Neural FMU architecture and a training of the entire network is performed. After the training the final state is compared again to the *realFMU*. It can be clearly seen that by using the Neural FMU, learning of the friction process has taken place.  


## Target group
The example is primarily intended for users who work in the field of first principle and/or hybrid modeling and are further interested in hybrid model building. The example wants to show how simple it is to combine FMUs with machine learning and to illustrate the advantages of this approach.


## Other formats
Besides, this [Jupyter Notebook](https://github.com/JuliaFMI/FMIFlux.jl/blob/examples/examples/src/modelica_conference_2021.ipynb) there is also a [Julia file](https://github.com/JuliaFMI/FMIFlux.jl/blob/examples/examples/src/modelica_conference_2021.jl) with the same name, which contains only the code cells. For the documentation there is a [Markdown file](https://github.com/JuliaFMI/FMIFlux.jl/blob/examples/examples/src/modelica_conference_2021.md) corresponding to the notebook.  


## Getting started

### Installation prerequisites
|     | Description                       | Command                   |   
|:----|:----------------------------------|:--------------------------|
| 1.  | Enter Package Manager via         | ]                         |
| 2.  | Install FMI via                   | add FMI                   | 
| 3.  | Install FMIFlux via               | add FMIFlux               | 
| 4.  | Install FMIZoo via                | add FMIZoo                | 
| 5.  | Install DifferentialEquations via | add DifferentialEquations |  
| 6.  | Install Plots via                 | add Plots                 | 
| 7.  | Install Random via                | add Random                | 

## Code section

To run the example, the previously installed packages must be included. 


```julia
# imports
using FMI
using FMIFlux
using Flux
using FMIZoo
using DifferentialEquations: Tsit5
using Plots

# set seed
import Random
Random.seed!(1234);
```

After importing the packages, the path to the *Functional Mock-up Units* (FMUs) is set. The exported FMU is a model meeting the *Functional Mock-up Interface* (FMI) Standard. The FMI is a free standard ([fmi-standard.org](http://fmi-standard.org/)) that defines a container and an interface to exchange dynamic models using a combination of XML files, binaries and C code zipped into a single file. 

The object-orientated structure of the *SpringPendulum1D* (*simpleFMU*) can be seen in the following graphic and corresponds to a simple modeling.

![svg](https://github.com/JuliaFMI/FMIFlux.jl/blob/main/docs/src/examples/img/SpringPendulum1D.svg?raw=true)

In contrast, the model *SpringFrictionPendulum1D* (*realFMU*) is somewhat more accurate, because it includes a friction component. 

![svg](https://github.com/JuliaFMI/FMIFlux.jl/blob/main/docs/src/examples/img/SpringFrictionPendulum1D.svg?raw=true)

Next, the start time and end time of the simulation are set. Finally, a step size is specified to store the results of the simulation at these time steps.


```julia
tStart = 0.0
tStep = 0.01
tStop = 4.0
tSave = collect(tStart:tStep:tStop)
```




    401-element Vector{Float64}:
     0.0
     0.01
     0.02
     0.03
     0.04
     0.05
     0.06
     0.07
     0.08
     0.09
     0.1
     0.11
     0.12
     ⋮
     3.89
     3.9
     3.91
     3.92
     3.93
     3.94
     3.95
     3.96
     3.97
     3.98
     3.99
     4.0



### RealFMU

In the next lines of code the FMU of the *realFMU* model from *FMIZoo.jl* is loaded and the information about the FMU is shown.  


```julia
realFMU = loadFMU("SpringFrictionPendulum1D", "Dymola", "2022x"; type=:ME)
info(realFMU)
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
    

In the following two subsections, the *realFMU* is simulated twice with different initial states to show what effect the choice of initial states has.

#### Default initial states

In the next steps the parameters are defined. The first parameter is the initial position of the mass, which is initialized with $0.5m$, the second parameter is the initial velocity, which is initialized with $0\frac{m}{s}$. In the function `fmiSimulate()` the *realFMU* is simulated, still specifying the start and end time, the parameters and which variables are recorded. After the simulation is finished the result of the *realFMU* can be plotted. This plot also serves as a reference for the other model (*simpleFMU*). The extracted data will still be needed later on.


```julia
initStates = ["s0", "v0"]
x₀ = [0.5, 0.0]
params = Dict(zip(initStates, x₀))
vrs = ["mass.s", "mass.v", "mass.a", "mass.f"]

realSimData = simulate(realFMU, (tStart, tStop); parameters=params, recordValues=vrs, saveat=tSave)
posReal = getValue(realSimData, "mass.s")
velReal = getValue(realSimData, "mass.v")
plot(realSimData)
```

    Simulating ME-FMU ...   0%|█                            |  ETA: N/A

    Simulating ME-FMU ... 100%|█████████████████████████████| Time: 0:00:15
    




    
![svg](modelica_conference_2021_files/modelica_conference_2021_12_2.svg)
    



#### Define functions

Also, a function to extract the position and velocity from the simulation data is created.


```julia
function extractPosVel(simData)
    if simData.states === nothing
        posData = getValue(simData, "mass.s")
        velData = getValue(simData, "mass.v")
    else
        posData = getState(simData, 1; isIndex=true)
        velData = getState(simData, 2; isIndex=true)
    end

    return posData, velData
end
```




    extractPosVel (generic function with 1 method)



#### Modified initial states

In contrast to the previous section, other initial states are selected. The position of the mass is initialized with $1.0m$ and the velocity is initialized with $-1.5\frac{m}{s}$. With the modified initial states the *realFMU* is simulated and a graph is generated.


```julia
xMod₀ = [1.0, -1.5]
realSimDataMod = simulate(realFMU, (tStart, tStop); parameters=Dict(zip(initStates, xMod₀)), recordValues=vrs, saveat=tSave)
plot(realSimDataMod)
```




    
![svg](modelica_conference_2021_files/modelica_conference_2021_17_0.svg)
    



### SimpleFMU

The following lines load the *simpleFMU* from *FMIZoo.jl*. 


```julia
simpleFMU = loadFMU("SpringPendulum1D", "Dymola", "2022x"; type=:ME)
info(simpleFMU)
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
    

The differences between both systems can be clearly seen from the plots in the subchapters. In the plot for the *realFMU* it can be seen that the oscillation continues to decrease due to the effect of the friction. If you simulate long enough, the oscillation would come to a standstill in a certain time. The oscillation in the *simpleFMU* behaves differently, since the friction was not taken into account here. The oscillation in this model would continue to infinity with the same oscillation amplitude. From this observation the desire of an improvement of this model arises.     


In the following two subsections, the *simpleFMU* is simulated twice with different initial states to show what effect the choice of initial states has.

#### Default initial states

Similar to the simulation of the *realFMU*, the *simpleFMU* is also simulated with the default values for the position and velocity of the mass and then plotted. There is one difference, however, as another state representing a fixed displacement is set. In addition, the last variable is also removed from the variables to be plotted.


```julia
initStates = ["mass_s0", "mass_v0", "fixed.s0"]
displacement = 0.1
xSimple₀ = vcat(x₀, displacement)
vrs = vrs[1:end-1]

simpleSimData = simulate(simpleFMU, (tStart, tStop); parameters=Dict(zip(initStates, xSimple₀)), recordValues=vrs, saveat=tSave)
plot(simpleSimData)
```




    
![svg](modelica_conference_2021_files/modelica_conference_2021_22_0.svg)
    



#### Modified initial states

The same values for the initial states are used for this simulation as for the simulation from the *realFMU* with the modified initial states.


```julia
xSimpleMod₀ = vcat(xMod₀, displacement)

simpleSimDataMod = simulate(simpleFMU, (tStart, tStop); parameters=Dict(zip(initStates, xSimpleMod₀)), recordValues=vrs, saveat=tSave)
plot(simpleSimDataMod)
```




    
![svg](modelica_conference_2021_files/modelica_conference_2021_24_0.svg)
    



## Neural FMU

#### Loss function

In order to train our model, a loss function must be implemented. The solver of the Neural FMU can calculate the gradient of the loss function. The gradient descent is needed to adjust the weights in the neural network so that the sum of the error is reduced and the model becomes more accurate.

The error function in this implementation consists of the mean of the mean squared errors. The first part of the addition is the deviation of the position and the second part is the deviation of the velocity. The mean squared error (mse) for the position consists from the real position of the *realFMU* simulation (posReal) and the position data of the network (posNet). The mean squared error for the velocity consists of the real velocity of the *realFMU* simulation (velReal) and the velocity data of the network (velNet).
$$ e_{loss} = \frac{1}{2} \Bigl[ \frac{1}{n} \sum\limits_{i=0}^n (posReal[i] - posNet[i])^2 + \frac{1}{n} \sum\limits_{i=0}^n (velReal[i] - velNet[i])^2 \Bigr]$$


```julia
# loss function for training
function lossSum(p)
    global x₀
    solution = neuralFMU(x₀; p=p)

    posNet, velNet = extractPosVel(solution)

    (FMIFlux.Losses.mse(posReal, posNet) + FMIFlux.Losses.mse(velReal, velNet)) / 2.0
end
```




    lossSum (generic function with 1 method)



#### Callback

To output the loss in certain time intervals, a callback is implemented as a function in the following. Here a counter is incremented, every fiftieth pass the loss function is called and the average error is printed out. Also, the parameters for the velocity in the first layer are kept to a fixed value.


```julia
# callback function for training
global counter = 0
function callb(p)
    global counter
    counter += 1

    # freeze first layer parameters (2,4,6) for velocity -> (static) direct feed trough for velocity
    # parameters for position (1,3,5) are learned
    p[2] = 0.0
    p[4] = 1.0
    p[6] = 0.0

    if counter % 50 == 1
        avgLoss = lossSum(p)
        @info "  Loss [$counter]: $(round(avgLoss, digits=5))
        Avg displacement in data: $(round(sqrt(avgLoss), digits=5))
        Weight/Scale: $(p[1])   Bias/Offset: $(p[5])"
    end
end
```




    callb (generic function with 1 method)



#### Functions for plotting

In this section some important functions for plotting are defined. The function `generate_figure()` creates a new figure object and sets some attributes.


```julia
function generate_figure(title, xLabel, yLabel, xlim=:auto)
    plot(
        title=title, xlabel=xLabel, ylabel=yLabel, linewidth=2,
        xtickfontsize=12, ytickfontsize=12, xguidefontsize=12, yguidefontsize=12,
        legendfontsize=12, legend=:topright, xlim=xlim)
end
```




    generate_figure (generic function with 2 methods)



In the following function, the data of the *realFMU*, *simpleFMU* and *neuralFMU* are summarized and displayed in a graph.


```julia
function plot_results(title, xLabel, yLabel, interval, realData, simpleData, neuralData)
    linestyles = [:dot, :solid]
    
    fig = generate_figure(title, xLabel, yLabel)
    plot!(fig, interval, simpleData, label="SimpleFMU", linewidth=2)
    plot!(fig, interval, realData, label="Reference", linewidth=2)
    for i in 1:length(neuralData)
        plot!(fig, neuralData[i][1], neuralData[i][2], label="Neural FMU ($(i*2500))", 
                    linewidth=2, linestyle=linestyles[i], linecolor=:green)
    end
    display(fig)
end
```




    plot_results (generic function with 1 method)



This is the superordinate function, which at the beginning extracts the position and velocity from the simulation data (`realSimData`, `realSimDataMod`, `simpleSimData`,..., `solutionAfterMod`). Four graphs are then generated, each comparing the corresponding data from the *realFMU*, *simpleFMU*, and *neuralFMU*. The comparison is made with the simulation data from the simulation with the default and modified initial states. According to the data, the designation of the title and the naming of the axes is adapted.


```julia
function plot_all_results(realSimData, realSimDataMod, simpleSimData, 
        simpleSimDataMod, solutionAfter, solutionAfterMod)    
    # collect all data
    posReal, velReal = extractPosVel(realSimData)
    posRealMod, velRealMod = extractPosVel(realSimDataMod)
    posSimple, velSimple = extractPosVel(simpleSimData)
    posSimpleMod, velSimpleMod = extractPosVel(simpleSimDataMod)
    
    run = length(solutionAfter)
    
    posNeural, velNeural = [], []
    posNeuralMod, velNeuralMod = [], []
    for i in 1:run
        dataNeural = extractPosVel(solutionAfter[i])
        time = getTime(solutionAfter[i])

        push!(posNeural, (time, dataNeural[1]))
        push!(velNeural, (time, dataNeural[2]))
        
        dataNeuralMod = extractPosVel(solutionAfterMod[i])
        time = getTime(solutionAfterMod[i])
        push!(posNeuralMod, (time, dataNeuralMod[1]))
        push!(velNeuralMod, (time, dataNeuralMod[2]))
    end
         
    # plot results s (default initial states)
    xLabel="t [s]"
    yLabel="mass position [m]"
    title = "Default: Mass position after Run: $(run)"
    plot_results(title, xLabel, yLabel, tSave, posReal, posSimple, posNeural)

    # plot results s (modified initial states)
    title = "Modified: Mass position after Run: $(run)"
    plot_results(title, xLabel, yLabel, tSave, posRealMod, posSimpleMod, posNeuralMod)

    # plot results v (default initial states)
    yLabel="mass velocity [m/s]"
    title = "Default: Mass velocity after Run: $(run)"
    plot_results(title, xLabel, yLabel, tSave, velReal, velSimple, velNeural)

    # plot results v (modified initial states)    
    title = "Modified: Mass velocity after Run: $(run)"
    plot_results(title, xLabel, yLabel, tSave, velRealMod, velSimpleMod, velNeuralMod)
end
```




    plot_all_results (generic function with 1 method)



The function `plot_friction_model()` compares the friction model of the *realFMU*, *simpleFMU* and *neuralFMU*. For this, the velocity and force from the simulation data of the *realFMU* is needed. The force data is calculated with the extracted last layer of the *neuralFMU* to the real velocity in line 9 by iterating over the vector `velReal`. In the next rows, the velocity and force data (if available) for each of the three FMUs are combined into a matrix. The first row of the matrix corresponds to the later x-axis and here the velocity is plotted. The second row corresponds to the y-axis and here the force is plotted. This matrix is sorted and plotted by the first entries (velocity) with the function `sortperm()`. The graph with at least three graphs is plotted in line 33. As output this function has the forces of the *neuralFMU*.


```julia
function plot_friction_model!(realSimData, netBottom, forces)    
    linestyles = [:dot, :solid]
    
    velReal = getValue(realSimData, "mass.v")
    forceReal = getValue(realSimData, "mass.f")

    push!(forces, zeros(length(velReal)))
    for i in 1:length(velReal)
        forces[end][i] = -netBottom([velReal[i], 0.0])[2]
    end

    run = length(forces) 
    
    fig = generate_figure("Friction model $(run)", "v [m/s]", "friction force [N]", (-1.25, 1.25))

    fricSimple = hcat(velReal, zeros(length(velReal)))
    fricSimple[sortperm(fricSimple[:, 1]), :]
    Plots.plot!(fig, fricSimple[:,1], fricSimple[:,2], label="SimpleFMU", linewidth=2)

    fricReal = hcat(velReal, forceReal)
    fricReal[sortperm(fricReal[:, 1]), :]
    plot!(fig, fricReal[:,1], fricReal[:,2], label="reference", linewidth=2)

    for i in 1:run
        fricNeural = hcat(velReal, forces[i])
        fricNeural[sortperm(fricNeural[:, 1]), :]
        plot!(fig, fricNeural[:,1], fricNeural[:,2], label="Neural FMU ($(i*2500))", 
                    linewidth=2, linestyle=linestyles[i], linecolor=:green)
        @info "Friction model $i mse: $(FMIFlux.Losses.mse(fricNeural[:,2], fricReal[:,2]))"
    end
    flush(stderr)

    display(fig)
    
    return nothing
end
```




    plot_friction_model! (generic function with 1 method)



The following function is used to display the different displacement modells of the *realFMU*, *simpleFMU* and *neuralFMU*. The displacement of the *realFMU* and *simpleFMU* is very trivial and is only a constant. The position data of the *realFMU* is needed to calculate the displacement. The displacement for the *neuralFMU* is calculated using the first extracted layer of the neural network, subtracting the real position and the displacement of the *simpleFMU*. Also in this function, the graphs of the three FMUs are compared in a plot.


```julia
function plot_displacement_model!(realSimData, netTop, displacements, tSave, displacement)
    linestyles = [:dot, :solid]
    
    posReal = getValue(realSimData, "mass.s")
    
    push!(displacements, zeros(length(posReal)))
    for i in 1:length(posReal)
        displacements[end][i] = netTop([posReal[i], 0.0])[1] - posReal[i] - displacement
    end

    run = length(displacements)
    fig = generate_figure("Displacement model $(run)", "t [s]", "displacement [m]")
    plot!(fig, [tSave[1], tSave[end]], [displacement, displacement], label="simpleFMU", linewidth=2)
    plot!(fig, [tSave[1], tSave[end]], [0.0, 0.0], label="reference", linewidth=2)
    for i in 1:run
        plot!(fig, tSave, displacements[i], label="Neural FMU ($(i*2500))", 
                    linewidth=2, linestyle=linestyles[i], linecolor=:green)
    end

    display(fig)
    
    return nothing
end
```




    plot_displacement_model! (generic function with 1 method)



#### Structure of the Neural FMU

In the following, the topology of the Neural FMU is constructed. It consists of a dense layer that has exactly as many inputs and outputs as the model has states `numStates` (and therefore state derivatives). It also sets the initial weights and offsets for the first dense layer, as well as the activation function, which consists of the identity. An input layer follows, which then leads into the *simpleFMU* model. The ME-FMU computes the state derivatives for a given system state. Following the *simpleFMU* is a dense layer that has `numStates` states. The output of this layer consists of 8 output nodes and a *identity* activation function. The next layer has 8 input and output nodes with a *tanh* activation function. The last layer is again a dense layer with 8 input nodes and the number of states as outputs. Here, it is important that no *tanh*-activation function follows, because otherwise the pendulums state values would be limited to the interval $[-1;1]$.


```julia
# Neural FMU setup
numStates = getNumberOfStates(simpleFMU)

# diagonal matrix 
initW = zeros(numStates, numStates)
for i in 1:numStates
    initW[i,i] = 1
end

net = Chain(Dense(numStates, numStates,  identity),
            x -> simpleFMU(x=x, dx_refs=:all),
            Dense(numStates, 8, identity),
            Dense(8, 8, tanh),
            Dense(8, numStates))
```




    Chain(
      Dense(2 => 2),                        # 6 parameters
      var"#1#2"(),
      Dense(2 => 8),                        # 24 parameters
      Dense(8 => 8, tanh),                  # 72 parameters
      Dense(8 => 2),                        # 18 parameters
    )                   # Total: 8 arrays, 120 parameters, 992 bytes.



#### Definition of the Neural FMU

The instantiation of the ME Neural FMU is done as a one-liner. The FMU (*simpleFMU*), the structure of the network `net`, start `tStart` and end time `tStop`, the numerical solver `Tsit5()` and the time steps `tSave` for saving are specified.


```julia
neuralFMU = ME_NeuralFMU(simpleFMU, net, (tStart, tStop), Tsit5(); saveat=tSave);
```

#### Plot before training

Here the state trajectory of the *simpleFMU* is recorded. Doesn't really look like a pendulum yet, but the system is random initialized by default. In the plots later on, the effect of learning can be seen.


```julia
solutionBefore = neuralFMU(x₀)
plot(solutionBefore)
```




    
![svg](modelica_conference_2021_files/modelica_conference_2021_44_0.svg)
    



#### Training of the Neural FMU

For the training of the Neural FMU the parameters are extracted. All parameters of the first layer are set to the absolute value.


```julia
# train
paramsNet = FMIFlux.params(neuralFMU)

for i in 1:6
    if paramsNet[i] < 0.0 
        paramsNet[i] = -paramsNet[i]
    end
end
```

The well-known Adam optimizer for minimizing the gradient descent is used as further passing parameters. Additionally, the previously defined loss and callback function as well as a one for the number of epochs are passed. Only one epoch is trained so that the Neural FMU is precompiled.


```julia
optim = Adam()
FMIFlux.train!(lossSum, neuralFMU, Iterators.repeated((), 1), optim; cb=()->callb(paramsNet)) 
```

    ┌ Info:   Loss [1]: 12.05153
    │         Avg displacement in data: 3.47153
    └         Weight/Scale: 0.5550727972824149   Bias/Offset: 0.0009999999888516316
    

Some vectors for collecting data are initialized and the number of runs, epochs and iterations are set.


```julia
solutionAfter = []
solutionAfterMod = []
forces = []
displacements = []

numRuns = 2
numEpochs= 5
numIterations = 500;
```

#### Training loop

The code section shown here represents the training loop. The loop is structured so that it has `numRuns` runs, where each run has `numEpochs` epochs, and the training is performed at each epoch with `numIterations` iterations. In lines 9 and 10, the data for the *neuralFMU* for the default and modified initial states are appended to the corresponding vectors. The plots for the opposition of position and velocity is done in line 13 by calling the function `plot_all_results`. In the following lines the last layers are extracted from the *neuralFMU* and formed into an independent network `netBottom`. The parameters for the `netBottom` network come from the original architecture and are shared. In line 20, the new network is used to represent the friction model in a graph. An analogous construction of the next part of the training loop, where here the first layer is taken from the *neuralFMU* and converted to its own network `netTop`. This network is used to record the displacement model. The different graphs are generated for each run and can thus be compared. 


```julia
for run in 1:numRuns

    global forces, displacements
    
    optim = Adam(10.0^(-3+1-run)) # going from 1e-3 to 1e-4

    @time for epoch in 1:numEpochs
        @info "Run: $(run)/$(numRuns)  Epoch: $(epoch)/$(numEpochs)"
        FMIFlux.train!(lossSum, neuralFMU, Iterators.repeated((), numIterations), optim; cb=()->callb(paramsNet))
    end
    flush(stderr)
    flush(stdout)
    
    push!(solutionAfter, neuralFMU(x₀))
    push!(solutionAfterMod, neuralFMU(xMod₀))

    # generate all plots for the position and velocity
    plot_all_results(realSimData, realSimDataMod, simpleSimData, simpleSimDataMod, solutionAfter, solutionAfterMod)
    
    # friction model extraction
    layersBottom = neuralFMU.model.layers[3:5]
    netBottom = Chain(layersBottom...)
    # ToDo: transferFlatParams!(netBottom, paramsNet, 7)
    
    plot_friction_model!(realSimData, netBottom, forces) 
    
    # displacement model extraction
    layersTop = neuralFMU.model.layers[1:1]
    netTop = Chain(layersTop...)
    # ToDo: transferFlatParams!(netTop, paramsNet, 1)

    plot_displacement_model!(realSimData, netTop, displacements, tSave, displacement)
end
```

    [ Info: Run: 1/2  Epoch: 1/5
    

    ┌ Info:   Loss [51]: 0.67863
    │         Avg displacement in data: 0.82379
    └         Weight/Scale: 0.5614515047964673   Bias/Offset: 0.030481692956189115
    

    ┌ Info:   Loss [101]: 0.37557
    │         Avg displacement in data: 0.61284
    └         Weight/Scale: 0.5482430585297084   Bias/Offset: 0.022956836238382884
    

    ┌ Info:   Loss [151]: 0.36716
    │         Avg displacement in data: 0.60594
    └         Weight/Scale: 0.5463867867438646   Bias/Offset: 0.022908809571640116
    

    ┌ Info:   Loss [201]: 0.3614
    │         Avg displacement in data: 0.60117
    └         Weight/Scale: 0.5488791230133737   Bias/Offset: 0.0237406861196864
    

    ┌ Info:   Loss [251]: 0.35897
    │         Avg displacement in data: 0.59914
    └         Weight/Scale: 0.5544149912925742   Bias/Offset: 0.0248867798204698
    

    ┌ Info:   Loss [301]: 0.35744
    │         Avg displacement in data: 0.59786
    └         Weight/Scale: 0.5626022697621506   Bias/Offset: 0.02661003741344824
    

    ┌ Info:   Loss [351]: 0.35622
    │         Avg displacement in data: 0.59684
    └         Weight/Scale: 0.5727590100415797   Bias/Offset: 0.028817057648709458
    

    ┌ Info:   Loss [401]: 0.35515
    │         Avg displacement in data: 0.59594
    └         Weight/Scale: 0.5843438980615001   Bias/Offset: 0.03139225349131368
    

    ┌ Info:   Loss [451]: 0.35414
    │         Avg displacement in data: 0.5951
    └         Weight/Scale: 0.5969457772565596   Bias/Offset: 0.0342384656303579
    

    ┌ Info:   Loss [501]: 0.35318
    │         Avg displacement in data: 0.59429
    └         Weight/Scale: 0.6102244675123233   Bias/Offset: 0.03726603213130649
    [ Info: Run: 1/2  Epoch: 2/5
    

    ┌ Info:   Loss [551]: 0.34433
    │         Avg displacement in data: 0.5868
    └         Weight/Scale: 0.6423168466579902   Bias/Offset: 0.057634672620003685
    

    ┌ Info:   Loss [601]: 0.33564
    │         Avg displacement in data: 0.57934
    └         Weight/Scale: 0.6847613070777336   Bias/Offset: 0.08430708521574486
    

    ┌ Info:   Loss [651]: 0.32927
    │         Avg displacement in data: 0.57382
    └         Weight/Scale: 0.7239650458307564   Bias/Offset: 0.10350751190390758
    

    ┌ Info:   Loss [701]: 0.32511
    │         Avg displacement in data: 0.57018
    └         Weight/Scale: 0.7492258316966284   Bias/Offset: 0.10507863689585115
    

    ┌ Info:   Loss [751]: 0.32254
    │         Avg displacement in data: 0.56793
    └         Weight/Scale: 0.7653034871236957   Bias/Offset: 0.1019415448228061
    

    ┌ Info:   Loss [801]: 0.32099
    │         Avg displacement in data: 0.56656
    └         Weight/Scale: 0.7777857895235785   Bias/Offset: 0.09927740102516584
    

    ┌ Info:   Loss [851]: 0.31899
    │         Avg displacement in data: 0.56479
    └         Weight/Scale: 0.7865489383684783   Bias/Offset: 0.09721259517759583
    

    ┌ Info:   Loss [901]: 0.31825
    │         Avg displacement in data: 0.56414
    └         Weight/Scale: 0.7957850693779478   Bias/Offset: 0.0961672652263753
    

    ┌ Info:   Loss [951]: 0.31674
    │         Avg displacement in data: 0.5628
    └         Weight/Scale: 0.8023143249129856   Bias/Offset: 0.09510449176969761
    

    ┌ Info:   Loss [1001]: 0.31577
    │         Avg displacement in data: 0.56193
    └         Weight/Scale: 0.8098850080471898   Bias/Offset: 0.0946592006072809
    

    [ Info: Run: 1/2  Epoch: 3/5
    ┌ Info:   Loss [1051]: 0.31554
    │         Avg displacement in data: 0.56173
    └         Weight/Scale: 0.8124814133802543   Bias/Offset: 0.09434937786645224
    

    ┌ Info:   Loss [1101]: 0.31514
    │         Avg displacement in data: 0.56137
    └         Weight/Scale: 0.8137899827684882   Bias/Offset: 0.09422503312236674
    

    ┌ Info:   Loss [1151]: 0.31484
    │         Avg displacement in data: 0.5611
    └         Weight/Scale: 0.8157568828670253   Bias/Offset: 0.0942891598205908
    

    ┌ Info:   Loss [1201]: 0.31449
    │         Avg displacement in data: 0.5608
    └         Weight/Scale: 0.8182471758639045   Bias/Offset: 0.09449370106009138
    

    ┌ Info:   Loss [1251]: 0.31412
    │         Avg displacement in data: 0.56046
    └         Weight/Scale: 0.8211217288597231   Bias/Offset: 0.09477118571713794
    

    ┌ Info:   Loss [1301]: 0.31371
    │         Avg displacement in data: 0.5601
    └         Weight/Scale: 0.8242781374623973   Bias/Offset: 0.09507136510832737
    

    ┌ Info:   Loss [1351]: 0.31329
    │         Avg displacement in data: 0.55973
    └         Weight/Scale: 0.8276546292703874   Bias/Offset: 0.09537043513908146
    

    ┌ Info:   Loss [1401]: 0.31286
    │         Avg displacement in data: 0.55934
    └         Weight/Scale: 0.8312127610708825   Bias/Offset: 0.09566016188461152
    

    ┌ Info:   Loss [1451]: 0.31242
    │         Avg displacement in data: 0.55895
    └         Weight/Scale: 0.8349240528807901   Bias/Offset: 0.09593877406276884
    

    ┌ Info:   Loss [1501]: 0.31198
    │         Avg displacement in data: 0.55855
    └         Weight/Scale: 0.8387637943171787   Bias/Offset: 0.09620675061252222
    [ Info: Run: 1/2  Epoch: 4/5
    

    ┌ Info:   Loss [1551]: 0.3118
    │         Avg displacement in data: 0.55839
    └         Weight/Scale: 0.8408591700798566   Bias/Offset: 0.09775402431042034
    

    ┌ Info:   Loss [1601]: 0.31151
    │         Avg displacement in data: 0.55813
    └         Weight/Scale: 0.8415436987280335   Bias/Offset: 0.09757891442915022
    

    ┌ Info:   Loss [1651]: 0.31129
    │         Avg displacement in data: 0.55793
    └         Weight/Scale: 0.842744245376268   Bias/Offset: 0.09761275839682537
    

    ┌ Info:   Loss [1701]: 0.31103
    │         Avg displacement in data: 0.5577
    └         Weight/Scale: 0.8444159877795886   Bias/Offset: 0.09785807168887585
    

    ┌ Info:   Loss [1751]: 0.31075
    │         Avg displacement in data: 0.55745
    └         Weight/Scale: 0.8464563314311117   Bias/Offset: 0.09826181649980312
    

    ┌ Info:   Loss [1801]: 0.31043
    │         Avg displacement in data: 0.55717
    └         Weight/Scale: 0.8487661560739352   Bias/Offset: 0.09876656567251395
    

    ┌ Info:   Loss [1851]: 0.31009
    │         Avg displacement in data: 0.55685
    └         Weight/Scale: 0.8512759077805357   Bias/Offset: 0.09933399509598581
    

    ┌ Info:   Loss [1901]: 0.30969
    │         Avg displacement in data: 0.5565
    └         Weight/Scale: 0.853945733742411   Bias/Offset: 0.0999453768761349
    

    ┌ Info:   Loss [1951]: 0.30921
    │         Avg displacement in data: 0.55607
    └         Weight/Scale: 0.8567623740582869   Bias/Offset: 0.10059746005769535
    

    ┌ Info:   Loss [2001]: 0.31234
    │         Avg displacement in data: 0.55887
    └         Weight/Scale: 0.8641670313312609   Bias/Offset: 0.10710276366842114
    [ Info: Run: 1/2  Epoch: 5/5
    

    ┌ Info:   Loss [2051]: 0.30958
    │         Avg displacement in data: 0.5564
    └         Weight/Scale: 0.8562531620289459   Bias/Offset: 0.098265028145776
    

    ┌ Info:   Loss [2101]: 0.30835
    │         Avg displacement in data: 0.55529
    └         Weight/Scale: 0.8577459310527641   Bias/Offset: 0.09599427715746307
    

    ┌ Info:   Loss [2151]: 0.30641
    │         Avg displacement in data: 0.55354
    └         Weight/Scale: 0.8653459343989894   Bias/Offset: 0.0978024680762504
    

    ┌ Info:   Loss [2201]: 0.28867
    │         Avg displacement in data: 0.53728
    └         Weight/Scale: 0.878136649452236   Bias/Offset: 0.10109435477444897
    

    ┌ Info:   Loss [2251]: 0.12233
    │         Avg displacement in data: 0.34976
    └         Weight/Scale: 0.9090361472764926   Bias/Offset: 0.1194681079511265
    

    ┌ Info:   Loss [2301]: 0.04712
    │         Avg displacement in data: 0.21706
    └         Weight/Scale: 0.9320391502096674   Bias/Offset: 0.13728083346480818
    

    ┌ Info:   Loss [2351]: 0.03373
    │         Avg displacement in data: 0.18367
    └         Weight/Scale: 0.9308129690422273   Bias/Offset: 0.12902138371697378
    

    ┌ Info:   Loss [2401]: 0.02841
    │         Avg displacement in data: 0.16855
    └         Weight/Scale: 0.93377048301538   Bias/Offset: 0.1264803888275916
    

    ┌ Info:   Loss [2451]: 0.02583
    │         Avg displacement in data: 0.16073
    └         Weight/Scale: 0.9388520414079942   Bias/Offset: 0.12791395626912494
    

    ┌ Info:   Loss [2501]: 0.02436
    │         Avg displacement in data: 0.15606
    └         Weight/Scale: 0.9435084439202593   Bias/Offset: 0.13054152045910392
    

    1249.549265 seconds (9.50 G allocations: 399.172 GiB, 35.60% gc time, 0.08% compilation time)
    


    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_52.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_53.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_54.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_55.svg)
    


    [ Info: Friction model 1 mse: 0.2565107365142229
    


    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_57.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_58.svg)
    


    [ Info: Run: 2/2  Epoch: 1/5
    

    ┌ Info:   Loss [2551]: 0.02389
    │         Avg displacement in data: 0.15455
    └         Weight/Scale: 0.9443836770512546   Bias/Offset: 0.13120218301871983
    

    ┌ Info:   Loss [2601]: 0.02342
    │         Avg displacement in data: 0.15302
    └         Weight/Scale: 0.9453622009056729   Bias/Offset: 0.13204175017282996
    

    ┌ Info:   Loss [2651]: 0.02294
    │         Avg displacement in data: 0.15147
    └         Weight/Scale: 0.9465255337464985   Bias/Offset: 0.1333018540989368
    

    ┌ Info:   Loss [2701]: 0.02247
    │         Avg displacement in data: 0.14989
    └         Weight/Scale: 0.9476085335554452   Bias/Offset: 0.13475333077629284
    

    ┌ Info:   Loss [2751]: 0.02201
    │         Avg displacement in data: 0.14836
    └         Weight/Scale: 0.9484546425965931   Bias/Offset: 0.1362556816135642
    

    ┌ Info:   Loss [2801]: 0.02154
    │         Avg displacement in data: 0.14676
    └         Weight/Scale: 0.9489807633421906   Bias/Offset: 0.13773459491578594
    

    ┌ Info:   Loss [2851]: 0.02109
    │         Avg displacement in data: 0.14524
    └         Weight/Scale: 0.9491377435120033   Bias/Offset: 0.13913613669320635
    

    ┌ Info:   Loss [2901]: 0.02065
    │         Avg displacement in data: 0.1437
    └         Weight/Scale: 0.9488889255694373   Bias/Offset: 0.1403998391224896
    

    ┌ Info:   Loss [2951]: 0.02025
    │         Avg displacement in data: 0.1423
    └         Weight/Scale: 0.948305036817145   Bias/Offset: 0.1413679458548269
    

    ┌ Info:   Loss [3001]: 0.0198
    │         Avg displacement in data: 0.14073
    └         Weight/Scale: 0.9476414329576246   Bias/Offset: 0.14202922985067376
    [ Info: Run: 2/2  Epoch: 2/5
    

    ┌ Info:   Loss [3051]: 0.01967
    │         Avg displacement in data: 0.14027
    └         Weight/Scale: 0.9475026635324231   Bias/Offset: 0.14203996190210344
    

    ┌ Info:   Loss [3101]: 0.01951
    │         Avg displacement in data: 0.13968
    └         Weight/Scale: 0.9473106657234419   Bias/Offset: 0.14212968253557576
    

    ┌ Info:   Loss [3151]: 0.01934
    │         Avg displacement in data: 0.13907
    └         Weight/Scale: 0.9471070019315004   Bias/Offset: 0.1423279358232696
    

    ┌ Info:   Loss [3201]: 0.01914
    │         Avg displacement in data: 0.13834
    └         Weight/Scale: 0.9468683298765508   Bias/Offset: 0.142600706098151
    

    ┌ Info:   Loss [3251]: 0.0189
    │         Avg displacement in data: 0.13747
    └         Weight/Scale: 0.9465530923022898   Bias/Offset: 0.14289374222243564
    

    ┌ Info:   Loss [3301]: 0.01877
    │         Avg displacement in data: 0.13701
    └         Weight/Scale: 0.9461226835532487   Bias/Offset: 0.14315610718672334
    

    ┌ Info:   Loss [3351]: 0.01842
    │         Avg displacement in data: 0.13572
    └         Weight/Scale: 0.9455482073556348   Bias/Offset: 0.14334735998326212
    

    ┌ Info:   Loss [3401]: 0.01821
    │         Avg displacement in data: 0.13496
    └         Weight/Scale: 0.9448097808074023   Bias/Offset: 0.14343626200191867
    

    ┌ Info:   Loss [3451]: 0.01792
    │         Avg displacement in data: 0.13385
    └         Weight/Scale: 0.9438945578000661   Bias/Offset: 0.14339816658601043
    

    ┌ Info:   Loss [3501]: 0.01764
    │         Avg displacement in data: 0.13283
    └         Weight/Scale: 0.9427952659703767   Bias/Offset: 0.14321324274162572
    [ Info: Run: 2/2  Epoch: 3/5
    

    ┌ Info:   Loss [3551]: 0.01752
    │         Avg displacement in data: 0.13238
    └         Weight/Scale: 0.9425093455320404   Bias/Offset: 0.14308604589816132
    

    ┌ Info:   Loss [3601]: 0.01747
    │         Avg displacement in data: 0.13219
    └         Weight/Scale: 0.9421161317134575   Bias/Offset: 0.14296645466128585
    

    ┌ Info:   Loss [3651]: 0.01736
    │         Avg displacement in data: 0.13177
    └         Weight/Scale: 0.9416209262944967   Bias/Offset: 0.14283309003334738
    

    ┌ Info:   Loss [3701]: 0.01721
    │         Avg displacement in data: 0.13119
    └         Weight/Scale: 0.9410344393167364   Bias/Offset: 0.14268293383924002
    

    ┌ Info:   Loss [3751]: 0.01707
    │         Avg displacement in data: 0.13064
    └         Weight/Scale: 0.9403514325129568   Bias/Offset: 0.14250090739761845
    

    ┌ Info:   Loss [3801]: 0.01687
    │         Avg displacement in data: 0.12988
    └         Weight/Scale: 0.9395644355415246   Bias/Offset: 0.1422715918713994
    

    ┌ Info:   Loss [3851]: 0.0167
    │         Avg displacement in data: 0.12922
    └         Weight/Scale: 0.9386673605599206   Bias/Offset: 0.1419820824633829
    

    ┌ Info:   Loss [3901]: 0.01648
    │         Avg displacement in data: 0.12836
    └         Weight/Scale: 0.9376561792230615   Bias/Offset: 0.1416221574590851
    

    ┌ Info:   Loss [3951]: 0.01629
    │         Avg displacement in data: 0.12762
    └         Weight/Scale: 0.9365287071495296   Bias/Offset: 0.14118370644192874
    

    ┌ Info:   Loss [4001]: 0.01603
    │         Avg displacement in data: 0.12662
    └         Weight/Scale: 0.9352844674369512   Bias/Offset: 0.14066037491146427
    

    [ Info: Run: 2/2  Epoch: 4/5
    ┌ Info:   Loss [4051]: 0.01595
    │         Avg displacement in data: 0.12629
    └         Weight/Scale: 0.9349236991962923   Bias/Offset: 0.14044310702149562
    

    ┌ Info:   Loss [4101]: 0.01585
    │         Avg displacement in data: 0.12591
    └         Weight/Scale: 0.9344920995521223   Bias/Offset: 0.14025872179849427
    

    ┌ Info:   Loss [4151]: 0.01574
    │         Avg displacement in data: 0.12547
    └         Weight/Scale: 0.9339308205398815   Bias/Offset: 0.14001959484400914
    

    ┌ Info:   Loss [4201]: 0.01562
    │         Avg displacement in data: 0.12499
    └         Weight/Scale: 0.9332600069257548   Bias/Offset: 0.13973282833140713
    

    ┌ Info:   Loss [4251]: 0.01547
    │         Avg displacement in data: 0.1244
    └         Weight/Scale: 0.9324867681015334   Bias/Offset: 0.13939712699854712
    

    ┌ Info:   Loss [4301]: 0.0153
    │         Avg displacement in data: 0.1237
    └         Weight/Scale: 0.9316147538460194   Bias/Offset: 0.1390096351016226
    

    ┌ Info:   Loss [4351]: 0.01513
    │         Avg displacement in data: 0.123
    └         Weight/Scale: 0.9306465308496872   Bias/Offset: 0.13856735084100535
    

    ┌ Info:   Loss [4401]: 0.01497
    │         Avg displacement in data: 0.12234
    └         Weight/Scale: 0.9295846609046141   Bias/Offset: 0.13806775562624218
    

    ┌ Info:   Loss [4451]: 0.01475
    │         Avg displacement in data: 0.12143
    └         Weight/Scale: 0.9284322598302976   Bias/Offset: 0.13750909469044048
    

    ┌ Info:   Loss [4501]: 0.01454
    │         Avg displacement in data: 0.12059
    └         Weight/Scale: 0.9271932353578742   Bias/Offset: 0.13689045307553355
    

    [ Info: Run: 2/2  Epoch: 5/5
    ┌ Info:   Loss [4551]: 0.01444
    │         Avg displacement in data: 0.12018
    └         Weight/Scale: 0.9268383095651372   Bias/Offset: 0.13666041102195892
    

    ┌ Info:   Loss [4601]: 0.01439
    │         Avg displacement in data: 0.11997
    └         Weight/Scale: 0.9264318366933767   Bias/Offset: 0.13646736602360354
    

    ┌ Info:   Loss [4651]: 0.01428
    │         Avg displacement in data: 0.11951
    └         Weight/Scale: 0.9258972470670684   Bias/Offset: 0.13620979304824643
    

    ┌ Info:   Loss [4701]: 0.01416
    │         Avg displacement in data: 0.11899
    └         Weight/Scale: 0.9252578411536909   Bias/Offset: 0.13589935132857142
    

    ┌ Info:   Loss [4751]: 0.01405
    │         Avg displacement in data: 0.11852
    └         Weight/Scale: 0.9245237522597297   Bias/Offset: 0.13553867434253722
    

    ┌ Info:   Loss [4801]: 0.01392
    │         Avg displacement in data: 0.11797
    └         Weight/Scale: 0.9237022942562678   Bias/Offset: 0.13512928253451162
    

    ┌ Info:   Loss [4851]: 0.01378
    │         Avg displacement in data: 0.11738
    └         Weight/Scale: 0.9227996210423757   Bias/Offset: 0.13467236319314868
    

    ┌ Info:   Loss [4901]: 0.01361
    │         Avg displacement in data: 0.11668
    └         Weight/Scale: 0.921821600224855   Bias/Offset: 0.13416925489927584
    

    ┌ Info:   Loss [4951]: 0.01344
    │         Avg displacement in data: 0.11595
    └         Weight/Scale: 0.9207742394690919   Bias/Offset: 0.13362167904520408
    

    ┌ Info:   Loss [5001]: 0.01328
    │         Avg displacement in data: 0.11525
    └         Weight/Scale: 0.9196638753340887   Bias/Offset: 0.13303183712412048
    

    1231.162556 seconds (9.46 G allocations: 397.213 GiB, 35.40% gc time, 0.07% compilation time)
    


    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_111.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_112.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_113.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_114.svg)
    


    [ Info: Friction model 1 mse: 0.2565107365142229
    [ Info: Friction model 2 mse: 0.2565107365142229
    


    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_116.svg)
    



    
![svg](modelica_conference_2021_files/modelica_conference_2021_52_117.svg)
    


Finally, the FMUs are cleaned-up.


```julia
unloadFMU(simpleFMU)
unloadFMU(realFMU)
```

### Summary

Based on the plots, it can be seen that the curves of the *realFMU* and the *neuralFMU* are very close. The *neuralFMU* is able to learn the friction and displacement model.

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
    
