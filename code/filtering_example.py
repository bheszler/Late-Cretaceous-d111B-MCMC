from matplotlib import pyplot
from geochemistry_helpers import Sampling
import numpy
import preprocessing


markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)

# I'm going to assume these are at the same ages as the DIC constraints
saturation_state_constraints =  [
                                # Sampling.Sampler(carbon_x,"Flat",(1461,3237),"Monte_Carlo",location=102.5).normalise(),
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(6.0,8.0),"Monte_Carlo",location=97.5).normalise(),
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.0,8.0),"Monte_Carlo",location=92.5).normalise(),
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.0,8.5),"Monte_Carlo",location=87.5).normalise(),
                                # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.0,9.2),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.2,8.7),"Monte_Carlo",location=77.5).normalise(),
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.1,7.9),"Monte_Carlo",location=72.5).normalise(),
                                Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.1,7.8),"Monte_Carlo",location=67.5).normalise(),
                                # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(2.1,9.9),"Monte_Carlo",location=62.5).normalise()
                            ]

samples_with_valid_saturation_states = []
for sample in markov_chain.samples: # Iterate through each sample in the Markov chain
    saturation_states = sample.omega # Extract saturation states from the sample
    saturation_states_at_cgenie_ages = saturation_states[1] # Extract saturation states at cGENIE ages assuming the second element is the relevant data
    
    saturation_state_probabilities = []
    for saturation_state, constraint in zip(saturation_states_at_cgenie_ages, saturation_state_constraints,strict=True): # Iterate through saturation states and their limits
        saturation_state_probability = constraint.getProbability([saturation_state]) # As these are 'Flat' distributions, the probability will either be 0 (outside the limits) or >0 (inside the limits)
        saturation_state_probabilities.append(saturation_state_probability)

    if all(numpy.array(saturation_state_probabilities)>0):
        samples_with_valid_saturation_states.append(sample)

# Create a new Markov chain with only samples that have valid saturation states
markov_chain_with_valid_saturation_states = Sampling.MarkovChain()
for sample in samples_with_valid_saturation_states:
    markov_chain_with_valid_saturation_states = markov_chain_with_valid_saturation_states.addSample(sample)

pause_here = 1



## Note you can achieve this more succinctly with list comprehensions and direct Markov chain methods
markov_chain_with_valid_saturation_states = Sampling.MarkovChain()
for sample in markov_chain.samples:
    saturation_states_at_cgenie_ages = sample.omega[1]
    saturation_state_probabilities = [constraint.getProbability([saturation_state]) for saturation_state, constraint in zip(saturation_states_at_cgenie_ages, saturation_state_constraints, strict=True)]

    if all(numpy.array(saturation_state_probabilities) > 0):
        markov_chain_with_valid_saturation_states = markov_chain_with_valid_saturation_states.addSample(sample)

a = 5