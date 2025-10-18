import numpy,pandas
from matplotlib import pyplot

from geochemistry_helpers import Sampling,GaussianProcess

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

from processStrontium import makeStrontiumGP,generateNormalisedStrontium
import preprocessing,processCalciumMagnesium

numpy.seterr(all="ignore")

equally_spaced_ages = numpy.arange(101.0,66.0,-0.1)

# Load data from Excel file
data = pandas.read_excel('./data/463_511_d11B.xlsx')

# Load temperature data from Excel file #####Comment out######
#temperature_data = pandas.read_excel('./data/463_511_planktics_calculations.xlsx', usecols=["Age", "TEX86 Linear Temp"])
# Merge temperature data with the main data based on the Age column
#data = pandas.merge(data, temperature_data, left_on="age", right_on="Age", how="left")# Extract the temperature column
#temperature = data["TEX86 Linear Temp"].values

# Print the first few rows to verify
print(data.head())


strontium_gp = makeStrontiumGP()
normalised_strontium_gp = generateNormalisedStrontium()

strontium_shapes = normalised_strontium_gp.means

temperature_constraints = [Sampling.Distribution(preprocessing.temperature_x,"Gaussian",(temperature,uncertainty),location=location).normalise() for temperature,uncertainty,location in zip(preprocessing.temperature_data["temperature"].values,preprocessing.temperature_data["uncertainty"].values,preprocessing.temperature_data["age"].values,strict=True)]
temperature_gp,temperature_mean_gp = GaussianProcess().constrain(constraints=temperature_constraints).removeLocalMean(fraction=(1,1))
temperature_gp = temperature_gp.setKernel("rbf",(5,10),specified_mean=0).query(preprocessing.interpolation_ages).addLocalMean(temperature_mean_gp)


# 35 at 65, 45 at 100 ####comment back if other doesn't work####
#temperature_gradient = (45-35)/(100-65)
#temperature_intercept = 35-temperature_gradient*65
#temperature_function = lambda age: temperature_gradient*age+temperature_intercept
#temperature = [temperature_function(age) for age in preprocessing.interpolation_ages]

# temperature_uncertainty = temperature+1.0
# temperature_constraints = [Sampling.Distribution(preprocessing.temperature_x,"Gaussian",(temperature,uncertainty),location=location).normalise() for temperature,uncertainty,location in zip(temperature,temperature_uncertainty,preprocessing.data["age"].values,strict=True)]
# temperature_gp,temperature_mean_gp = GaussianProcess().constrain(constraints=temperature_constraints).removeLocalMean(fraction=(1,1))
# temperature_gp = temperature_gp.setKernel("rbf",(5,10),specified_mean=0).query(preprocessing.interpolation_ages).addLocalMean(temperature_mean_gp)

calcium_gp,magnesium_gp = processCalciumMagnesium.calculateCalciumMagnesium()

# Hoist out of preprocessing
# strontium_scaling_prior = preprocessing.strontium_scaling_prior
d11Bsw_priors = None
d11Bsw_tiepoint_prior = None
d11Bsw_scaling_prior = preprocessing.d11Bsw_scaling_prior

pH_priors = preprocessing.pH_priors
dic_priors = preprocessing.dic_priors
omega_constraints = preprocessing.omega_constraints

d11Bsw_tiepoint_jitter_sampler = preprocessing.d11Bsw_tiepoint_jitter_sampler
d11Bsw_scaling_jitter_sampler = preprocessing.d11Bsw_scaling_jitter_sampler

scaling_edges = numpy.arange(-1,1e3,0.1)

tiepoint_saturation_state_sampler = [Sampling.Sampler(numpy.arange(-10,30,0.01),"Flat",(2,10),"Monte_Carlo").normalise()]
tiepoint_saturation_state_jitter_sampler = [Sampling.Sampler(numpy.arange(-1,1,1e-4),"Gaussian",(0,0.5),"Monte_Carlo").normalise()]

pH_uncertainties = numpy.loadtxt("./data/pH_uncertainties.csv")

# Hoist out of start loop
def iterated11B4():
    d11B4_accept = False
    while not d11B4_accept:
        d11B4_jitter = numpy.array([d11B4_jitter_sampler.getSamples(1).samples[0] for d11B4_jitter_sampler in preprocessing.d11B4_jitter_samplers])
        d11B4 = markov_chain.final("d11B4_original")+d11B4_jitter
        d11B4_likelihood = numpy.sum([d11B4_prior.getLogProbability(d11B4_sample) for d11B4_prior,d11B4_sample in zip(preprocessing.d11B4_priors,d11B4,strict=True)])

        if d11B4_likelihood<markov_chain.final("probability"):
            probability_difference = 10**(d11B4_likelihood-markov_chain.final("probability"))
            r = numpy.random.random(1)[0]
            if r>probability_difference:
                continue
        
        d11B4_accept = True
    return d11B4, d11B4_likelihood

def getInitialSample():
    print("Getting initial sample")
    
    markov_chain = Sampling.MarkovChain()
    initial_sample = Sampling.MarkovChainSample()
    while True:        
        # Put the constraints into a two stage Gaussian process (removing very long term fluctuations and prescribed smoothness for remainder)
        pH_gp = (GaussianProcess()
                            .setKernel("rbf",(0.2,2),specified_mean=7.5)
                            .setQueryLocations(preprocessing.interpolation_ages,bin_edges=preprocessing.pH_x)
                            .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        pH_seed = pH_gp.generateSeed()
        pH_gp.getSamples(1,seed=pH_seed)

        log_dic_gp = (GaussianProcess()
                            .setKernel("rbf",(0.2,2),specified_mean=7.6)
                            .setQueryLocations(preprocessing.interpolation_ages,bin_edges=preprocessing.carbon_x)
                            .query())
        dic_seed = log_dic_gp.generateSeed()
        log_dic_gp.getSamples(1,seed=dic_seed)
        
        dic_sample = [numpy.exp(sample)/1e6 for sample in log_dic_gp.samples]

        temperature_seed = temperature_gp.generateSeed()
        temperatures = temperature_gp.getSamples(1,seed=temperature_seed).samples
        calcium_seed = calcium_gp.generateSeed()
        calciums = calcium_gp.getSamples(1,seed=calcium_seed).samples
        magnesium_seed = magnesium_gp.generateSeed()
        magnesiums = magnesium_gp.getSamples(1,seed=magnesium_seed).samples
        
        # Now we have valid pH and omega evolutions, quantify the carbonate system
        csyss = [Csys(pHtot=numpy.squeeze(pH),DIC=numpy.squeeze(dic),T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=numpy.squeeze(calcium),Mg=numpy.squeeze(magnesium),unit="mol") for pH,dic,temperature,calcium,magnesium in zip(pH_gp.samples,dic_sample,temperatures,calciums,magnesiums,strict=True)]
                
        # Extract the parameters - in convenient units
        pHs = [numpy.squeeze(pH) for pH in pH_gp.samples]
        dics = [numpy.squeeze(dic)*1e6 for dic in dic_sample]
        co2s = [csys["pCO2"]*1e6 for csys in csyss]
        omegas = [csys["OmegaC"] for csys in csyss]
        alkalinities = [csys["TA"]*1e6 for csys in csyss]
        
        # Now that we have a valid d11Bsw - calculate pH (which needs Kb)
        Ks = [csys.Ks for csys in csyss]
        epsilon = preprocessing.epsilon_sampler.getSamples(1).samples[0]

        # Draw samples of d11B4 and epsilon
        # d11B4 = numpy.array([d11B4_prior.getSamples(1).samples[0] for d11B4_prior in preprocessing.d11B4_priors])
        d11B4_means = numpy.array([d11B4_prior.mean for d11B4_prior in preprocessing.d11B4_priors])

        # Calculate d11Bsw at the datapoints
        d11Bsw = boron_isotopes.calculate_d11BT(pHs[0],csyss[0].Ks,d11B4_means,epsilon)

        # Create constraints
        d11Bsw_constraints = [Sampling.Distribution(preprocessing.d11B_x,"Gaussian",(d11Bsw_value,0.1),location=location).normalise() for d11Bsw_value,location in zip(d11Bsw,preprocessing.data["age"].values,strict=True)]

        # Create a gp
        d11Bsw_gp = (GaussianProcess().constrain(d11Bsw_constraints)
                                        .setKernel("rbf",(0.5,10),specified_mean=numpy.mean(d11Bsw))
                                        .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        d11Bsw_seed = d11Bsw_gp.generateSeed()
        d11Bsw_gp.getSamples(1,seed=d11Bsw_seed)
        d11Bsws = [samples[0] for samples in d11Bsw_gp.samples]

        # Now use those values as the canonical values
        d11B4s = [boron_isotopes.calculate_d11B4(pH,Ks,d11Bsw_value,epsilon) for pH,Ks,d11Bsw_value in zip(pHs,Ks,d11Bsws,strict=True)] 

        
        # Get the probability of each of the parameters
        epsilon_probability = preprocessing.epsilon_sampler.getProbability([epsilon])
        pH_probability = numpy.array([pH_prior.getProbability([pH_value]) for pH_value,pH_prior in zip(pHs[2],pH_priors,strict=True)])
        dic_probability = numpy.array([dic_prior.getProbability([dic_value]) for dic_value,dic_prior in zip(dics[1],dic_priors,strict=True)])
        
        # Calculate sample probability
        # Don't need DIC or CO2 cumulative because they're flat distributions, either 0 or equal everywhere
        # d11Bsw_log_probability = sum(numpy.log(d11Bsw_probability))
        d11B4_log_probability = [d11B4_prior.getLogProbability(d11B4_sample) for d11B4_prior,d11B4_sample in zip(preprocessing.d11B4_priors,d11B4s[0],strict=True)]
        pH_log_probability = sum(numpy.log(pH_probability))
        dic_log_probability = sum(numpy.log(dic_probability))
        epsilon_log_probability = numpy.log(epsilon_probability)
        cumulative_probability = pH_log_probability+epsilon_log_probability+dic_log_probability+sum(d11B4_log_probability)

        if numpy.isinf(cumulative_probability):
            continue

        # Pull out variables in typical units
        pH_to_store = pH_gp.samples
        dic_to_store = [csys["DIC"]*1e6 for csys in csyss]
        co2_to_store = [csys["pCO2"]*1e6 for csys in csyss]
        omega_to_store = [(csys.Ca*csys.CO3)/csys.Ks.KspC for csys in csyss]
        calcium_to_store = [calcium*1e3 for calcium in calciums]
        magnesium_to_store = [magnesium*1e3 for magnesium in magnesiums]
        co3_to_store = [csys.CO3*1e6 for csys in csyss]
        alkalinity_to_store = [csys.TA*1e6 for csys in csyss]

        # Create the sample
        initial_sample = (initial_sample.addField("probability",cumulative_probability,precision=5)
                                        .addField("d11Bsw",d11Bsws,precision=2)
                                        .addField("d11B4", d11B4s, precision=2)
                                        .addField("epsilon",epsilon,precision=5)
                                        .addField("pH",pH_to_store,precision=3)
                                        .addField("co2",co2_to_store,precision=0)
                                        .addField("dic",dic_to_store,precision=0)
                                        .addField("omega",omega_to_store,precision=2)
                                        .addField("calcium",calcium_to_store,precision=2)
                                        .addField("calcium_seed",calcium_seed,precision=5)
                                        .addField("magnesium",magnesium_to_store,precision=2)
                                        .addField("magnesium_seed",magnesium_seed,precision=5)
                                        .addField("co3",co3_to_store,precision=0)
                                        .addField("alkalinity",alkalinity_to_store,precision=0)
                                        .addField("temperature",temperatures,precision=2)
                                        .addField("temperature_seed",temperature_seed,precision=5)
                                        .addField("pH_seed",pH_seed,precision=5)
                                        .addField("dic_seed",dic_seed,precision=5)
                                        .addField("d11Bsw_seed",d11Bsw_seed,precision=5))
        # Return a chain with this sample in it
        return markov_chain.addSample(initial_sample)

def iterate(markov_chain,number_of_samples):
    while len(markov_chain)<number_of_samples:

        # Create an empty Markov Chain sample
        current_sample = Sampling.MarkovChainSample()

        # Iterate d11B4 on its own Markov Chain to draw reasonable samples
        # d11B4,d11B4_probability = iterated11B4()
        d11B4_means = numpy.array([d11B4_prior.mean for d11B4_prior in preprocessing.d11B4_priors])

        # Update epsilon
        epsilon_jitter = preprocessing.epsilon_jitter_sampler.getSamples(1).samples[0]
        epsilon = markov_chain.final("epsilon")+epsilon_jitter

        # Update pH and dic        
        pH_gp = (GaussianProcess()
                            .setKernel("rbf",(0.2,2),specified_mean=7.5)
                            .setQueryLocations(preprocessing.interpolation_ages,bin_edges=preprocessing.pH_x)
                            .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        pH_seed = pH_gp.perturbSeed(markov_chain.final("pH_seed"),preprocessing.pH_seed_jitter)
        pH_gp.getSamples(1,seed=pH_seed)

        log_dic_gp = (GaussianProcess()
                            .setKernel("rbf",(0.2,2),specified_mean=7.6)
                            .setQueryLocations(preprocessing.interpolation_ages,bin_edges=preprocessing.carbon_x)
                            .query())
        dic_seed = log_dic_gp.perturbSeed(markov_chain.final("dic_seed"),preprocessing.dic_seed_jitter)
        log_dic_gp.getSamples(1,seed=dic_seed)
        
        dic_sample = [numpy.exp(sample)/1e6 for sample in log_dic_gp.samples]

        temperature_seed = temperature_gp.perturbSeed(markov_chain.final("temperature_seed"),preprocessing.temperature_seed_jitter)
        temperatures = temperature_gp.getSamples(1,seed=temperature_seed).samples

        calcium_seed = calcium_gp.perturbSeed(markov_chain.final("calcium_seed"),preprocessing.calcium_seed_jitter)
        calciums = calcium_gp.getSamples(1,seed=calcium_seed).samples

        magnesium_seed = magnesium_gp.perturbSeed(markov_chain.final("magnesium_seed"),preprocessing.magnesium_seed_jitter)
        magnesiums = magnesium_gp.getSamples(1,seed=magnesium_seed).samples

        # Now we have valid pH and omega evolutions, quantify the carbonate system
        csyss = [Csys(pHtot=numpy.squeeze(pH),DIC=numpy.squeeze(dic),T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=numpy.squeeze(calcium),Mg=numpy.squeeze(magnesium),unit="mol") for pH,dic,temperature,calcium,magnesium in zip(pH_gp.samples,dic_sample,temperatures,calciums,magnesiums,strict=True)]

        # Extract the parameters - in convenient units
        pHs = [numpy.squeeze(pH) for pH in pH_gp.samples]
        dics = [numpy.squeeze(dic)*1e6 for dic in dic_sample]
        co2s = [csys["pCO2"]*1e6 for csys in csyss]
        omegas = [csys["OmegaC"] for csys in csyss]
        alkalinities = [csys["TA"]*1e6 for csys in csyss]
        
        # Now that we have a valid d11Bsw - calculate pH (which needs Kb)
        Ks = [csys.Ks for csys in csyss]
        epsilon = preprocessing.epsilon_sampler.getSamples(1).samples[0]

        # Calculate d11Bsw at the datapoints
        d11Bsw = boron_isotopes.calculate_d11BT(pHs[0],csyss[0].Ks,d11B4_means,epsilon)

        # Create constraints
        d11Bsw_constraints = [Sampling.Distribution(preprocessing.d11B_x,"Gaussian",(d11Bsw_value,0.1),location=location).normalise() for d11Bsw_value,location in zip(d11Bsw,preprocessing.data["age"].values,strict=True)]

        # Create a gp
        d11Bsw_gp = (GaussianProcess().constrain(d11Bsw_constraints)
                                        .setKernel("rbf",(0.5,10),specified_mean=numpy.mean(d11Bsw))
                                        .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        d11Bsw_seed = d11Bsw_gp.perturbSeed(markov_chain.final("d11Bsw_seed"),preprocessing.d11Bsw_seed_jitter)
        d11Bsw_gp.getSamples(1,seed=d11Bsw_seed)
        d11Bsws = [samples[0] for samples in d11Bsw_gp.samples]

        # Now use those values as the canonical values
        d11B4s = [boron_isotopes.calculate_d11B4(pH,Ks,d11Bsw_value,epsilon) for pH,Ks,d11Bsw_value in zip(pHs,Ks,d11Bsws,strict=True)] 

        # Get the probability of each of the parameters
        epsilon_probability = preprocessing.epsilon_sampler.getProbability([epsilon])
        pH_probability = numpy.array([pH_prior.getProbability([pH_value]) for pH_value,pH_prior in zip(pHs[2],pH_priors,strict=True)])
        dic_probability = numpy.array([dic_prior.getProbability([dic_value]) for dic_value,dic_prior in zip(dics[1],dic_priors,strict=True)])
        
        # Calculate sample probability
        # Don't need DIC or CO2 cumulative because they're flat distributions, either 0 or equal everywhere
        # d11Bsw_log_probability = sum(numpy.log(d11Bsw_probability))
        d11B4_log_probability = [d11B4_prior.getLogProbability(d11B4_sample) for d11B4_prior,d11B4_sample in zip(preprocessing.d11B4_priors,d11B4s[0],strict=True)]
        pH_log_probability = sum(numpy.log(pH_probability))
        dic_log_probability = sum(numpy.log(dic_probability))
        epsilon_log_probability = numpy.log(epsilon_probability)
        cumulative_probability = pH_log_probability+epsilon_log_probability+dic_log_probability+sum(d11B4_log_probability)
        
                
        # Calculate sample probability
        # Don't need DIC or CO2 cumulative because they're flat distributions, either 0 or equal everywhere
        # d11Bsw_log_probability = sum(numpy.log(d11Bsw_probability))
        pH_log_probability = sum(numpy.log(pH_probability))
        dic_log_probability = sum(numpy.log(dic_probability))
        # pH_quantile_probability = numpy.log(pH_prior[0].getProbability(pH_distribution.quantile([0.75])[0]))
        epsilon_log_probability = numpy.log(epsilon_probability) 
        cumulative_probability = pH_log_probability+epsilon_log_probability+dic_log_probability+sum(d11B4_log_probability)

        if cumulative_probability<markov_chain.final("probability"):
            probability_difference = 10**(cumulative_probability-markov_chain.final("probability"))
            r = numpy.random.random(1)[0]
            if r>probability_difference:
                continue

        calcium_to_store = [calcium*1e3 for calcium in calciums]
        magnesium_to_store = [magnesium*1e3 for magnesium in magnesiums]

        current_sample = (current_sample.addField("probability",cumulative_probability,precision=5)
                                        .addField("d11Bsw",d11Bsws,precision=2)
                                        .addField("d11B4", d11B4s, precision=2)
                                        .addField("epsilon",epsilon,precision=5)
                                        .addField("pH",pHs,precision=3)
                                        .addField("co2",co2s,precision=0)
                                        .addField("dic",dics,precision=0)
                                        .addField("omega",omegas,precision=2)
                                        .addField("calcium",calcium_to_store,precision=2)
                                        .addField("calcium_seed",calcium_seed,precision=5)
                                        .addField("magnesium",magnesium_to_store,precision=2)
                                        .addField("magnesium_seed",magnesium_seed,precision=5)
                                        .addField("alkalinity",alkalinities,precision=0)
                                        .addField("temperature",temperatures,precision=2)
                                        .addField("temperature_seed",temperature_seed,precision=5)
                                        .addField("pH_seed",pH_seed,precision=5)
                                        .addField("dic_seed",dic_seed,precision=5)
                                        .addField("d11Bsw_seed",d11Bsw_seed,precision=5))
        
        markov_chain = markov_chain.addSample(current_sample)
        print(len(markov_chain))
    return markov_chain

markov_chain = getInitialSample()
markov_chain = iterate(markov_chain,preprocessing.number_of_samples)
markov_chain.toJSON("./data/markov_chain_saturationstate.json")

print("End")