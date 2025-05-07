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
d11Bsw_initial_prior = None
d11Bsw_scaling_prior = preprocessing.d11Bsw_scaling_prior
pH_prior = preprocessing.pH_prior
co2_prior = preprocessing.co2_prior
dic_prior = preprocessing.dic_prior
omega_prior = preprocessing.omega_prior
omega_limit_prior = preprocessing.omega_limit_prior
omega_constraints = preprocessing.omega_constraints
alkalinity_prior = preprocessing.alkalinity_prior

d11Bsw_initial_jitter_sampler = preprocessing.d11Bsw_initial_jitter_sampler
d11Bsw_scaling_jitter_sampler = preprocessing.d11Bsw_scaling_jitter_sampler

scaling_edges = numpy.arange(-1,1e3,0.1)
calcium_upscaling_prior = Sampling.Distribution(scaling_edges,"Flat",(0,1.25))
calcium_downscaling_prior = Sampling.Distribution(scaling_edges,"Flat",(0,1.25))

initial_saturation_state_sampler = [Sampling.Sampler(numpy.arange(-10,30,0.01),"Flat",(2,10),"Monte_Carlo").normalise()]
initial_saturation_state_jitter_sampler = [Sampling.Sampler(numpy.arange(-1,1,1e-4),"Gaussian",(0,0.5),"Monte_Carlo").normalise()]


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
        temperature_seed = temperature_gp.generateSeed()
        temperature = temperature_gp.getSamples(1,seed=temperature_seed).samples
        calcium_seed = calcium_gp.generateSeed()
        calcium_sample = calcium_gp.getSamples(1,seed=calcium_seed).samples
        magnesium_seed = magnesium_gp.generateSeed()
        magnesium_sample = magnesium_gp.getSamples(1,seed=magnesium_seed).samples

        # Draw samples of d11B4 and epsilon
        d11B4 = numpy.array([d11B4_prior.getSamples(1).samples[0] for d11B4_prior in preprocessing.d11B4_priors])
        d11B4_probability = [d11B4_prior.getLogProbability(d11B4_sample) for d11B4_prior,d11B4_sample in zip(preprocessing.d11B4_priors,d11B4,strict=True)]
        epsilon = preprocessing.epsilon_sampler.getSamples(1).samples[0]
        # d11B4_likelihood = numpy.sum([d11B4_prior.getLogProbability(d11B4_sample) for d11B4_prior,d11B4_sample in zip(preprocessing.d11B4_priors,d11B4,strict=True)])

        # Given d11B4 we can say which d11Bsw's are valid
        d11Bsw_range = preprocessing.getd11BswRange(d11B4,epsilon)
        d11Bsw_priors = [Sampling.Sampler(preprocessing.d11B_x,"Flat",(range[0],range[1]),"Monte_Carlo",location=age).normalise() for age,range in zip(preprocessing.data["age"].to_numpy(),d11Bsw_range,strict=True)]
        
        # The first one of those is our tiepoint
        d11Bsw_initial_prior = d11Bsw_priors[0]

        # Get samples of the initial value and the scaling for Sr->d11Bsw
        d11Bsw_initial = preprocessing.d11Bsw_initial_initial.getSamples(1).samples[0]
        d11Bsw_scaling = preprocessing.d11Bsw_scaling_initial.getSamples(1).samples[0]

        # Get the probabilities of d11Bsw parameters
        d11Bsw_initial_probability = d11Bsw_initial_prior.getProbability([d11Bsw_initial])
        d11Bsw_scaling_probability = d11Bsw_scaling_prior.getProbability([d11Bsw_scaling])

        # Can already reject the samples if they're 0 - I think this only applies in the iterate step
        # Also the priors are both flat, so don't need to be accounted for in the MCMC
        # if d11Bsw_scaling_probability==0 or d11Bsw_initial_probability==0:
        #     continue
        
        # Calculate d11Bsw - interpolated
        d11Bsws = [d11Bsw_initial+(d11Bsw_scaling/2)*numpy.squeeze(shape) for shape in strontium_shapes]

        # Calculate probability where we have datapoints
        d11Bsw_probability = numpy.squeeze(numpy.array([d11Bsw_prior.getProbability([d11Bsw]) for d11Bsw_prior,d11Bsw in zip(d11Bsw_priors,d11Bsws[0],strict=True)]))
        
        # As we've translated and scaled Sr, it's possible that some d11Bsw's will be impossible
        # If any are impossible reject sample
        if any(d11Bsw_probability==0):
            continue
    
        # Now that we have a valid d11Bsw - calculate pH (which needs Kb)
        Kb = [Bunch({"KB":kgen.calc_K("KB",temp_c=temperature[0],calcium=calcium,magnesium=magnesium)}) for temperature,calcium,magnesium in zip(temperature,calcium_sample,magnesium_sample,strict=True)]
        pH_values = boron_isotopes.calculate_pH(Kb[0],d11Bsws[0],d11B4,epsilon)

        # Ensure none of the predictions for pH are NaN
        if any(numpy.isnan(pH_values)):
            continue

        # Create constraints from the pH values using precalculated pH uncertainty
        pH_constraints = [Sampling.Distribution(preprocessing.pH_x,"Gaussian",(pH_value,pH_uncertainty),location=location).normalise() for pH_value,location,pH_uncertainty in zip(pH_values,preprocessing.data["age"].values,pH_uncertainties,strict=True)]

        # Put the constraints into a two stage Gaussian process (removing very long term fluctuations and prescribed smoothness for remainder)
        pH_gp = (GaussianProcess().constrain(pH_constraints)
                                       .setKernel("rbf",(0.1,4),specified_mean=numpy.mean(pH_values))
                                       .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        pH_seed = pH_gp.generateSeed()
        pH_gp.getSamples(1,seed=pH_seed)

        # Ensure none of the predictions for pH are NaN
        pH_skip = False
        for pH_sample in pH_gp.samples:
            if numpy.any(numpy.isnan(pH_sample)):
                pH_skip = True
        if pH_skip:
            continue
        
        # Given we now have a valid pH evolution, draw samples for starting point and scaling of DIC
        # initial_dic = preprocessing.initial_dic_sampler[0].getSamples(1).samples
        # initial_dic = preprocessing.initial_dic_sampler[0].getSamples(1).samples
        # dic_gp = GaussianProcess().setKernel("rbf",(3000,20),specified_mean=0).setQueryLocations(preprocessing.interpolation_ages,bin_edges=preprocessing.carbon_x).query()
        # dic_seed = dic_gp.generateSeed()

        # dic_sample = [sample + initial_dic for sample in dic_gp.getSamples(1,seed=dic_seed).samples]

        omega_gp = (GaussianProcess().constrain(omega_constraints)
                                          .setKernel("rbf",(1,20))
                                          .query(preprocessing.interpolation_ages))
        omega_seed = omega_gp.generateSeed()
        omega_gp.getSamples(1,seed=omega_seed)
        omega_sample = omega_gp.samples

        # omega_reference = (csys_reference["Ca"]*csys_reference["CO3"])/csys_reference["Ks"]["KspC"]
        # kspc_reference = [kgen.calc_K("KspC",temp_c=temperature,calcium=calcium,magnesium=magnesium) for temperature,calcium,magnesium in zip(temperature_gp.means,calcium_sample,magnesium_sample,strict=True)]
        # co3_reference = [(omega_reference/calcium)*kspc for calcium,kspc in zip(calcium_sample,kspc_reference,strict=True)]

        # csys_constant_saturation_state = [Csys(pHtot=numpy.squeeze(pH),CO3=co3,T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=numpy.squeeze(calcium),Mg=numpy.squeeze(magnesium),unit="mol") for pH,co3,temperature,calcium,magnesium in zip(pH_gp.samples,co3_reference,temperature_gp.means,calcium_sample,magnesium_sample,strict=True)]
        # dic_required = [csys["DIC"]*1e6 for csys in csys_constant_saturation_state]
        # dic_delta = [(dic-initial_dic)*dic_fraction for dic in dic_required]
        # dic_series = [delta+initial_dic for delta in dic_delta]

        
        # Convert the relative CO2 to absolute DIC
        # dic_series = [initial_dic+relative*dic_fraction*initial_dic for relative in relative_co2]
        # Print out for diagnostics
        # print("DIC: "+str(numpy.min(dic_sample[-1])) +","+ str(initial_dic[0]) +","+ str(numpy.max(dic_sample[-1])))

        # Check all the predicted DIC's are resonable (positive and less than 1 million micromol/kg)
        # skip = False
        # for dic_evolution in dic_sample:
        #     dic_sensible = numpy.all(dic_evolution>0) and numpy.all(dic_evolution<1e6)
        #     if not dic_sensible:
        #         skip = True
        # if skip:
        #     continue

        # Calculate CO3s
        # co3_sample = [omega*kspc/calcium]

        # Now we have valid pH and DIC evolutions, quantify the carbonate system
        csys_variable_dic = [Csys(pHtot=numpy.squeeze(pH),OmegaC=numpy.squeeze(omega),T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=numpy.squeeze(calcium),Mg=numpy.squeeze(magnesium),unit="mol") for pH,omega,temperature,calcium,magnesium in zip(pH_gp.samples,omega_sample,temperature,calcium_sample,magnesium_sample,strict=True)]
                
        # Extract the parameters - in convenient units
        pH = [csys["pHtot"] for csys in csys_variable_dic]
        dic = [csys["DIC"]*1e6 for csys in csys_variable_dic]
        co2 = [csys["pCO2"]*1e6 for csys in csys_variable_dic]
        omega_out = [csys["OmegaC"] for csys in csys_variable_dic]
        alkalinity = [csys["TA"] for csys in csys_variable_dic]

        print("Saturation state: "+str(numpy.min(omega_sample[-1])) +","+ str(omega_sample[0][0][0]) +","+ str(numpy.max(omega_sample[-1])))
        print("CO2: "+str(numpy.min(co2[-1][0])) +","+ str(co2[0][0]) +","+ str(numpy.max(co2[-1][0])))
        

        pH_distribution = Sampling.Distribution.fromSamples(pH[0],bin_edges=preprocessing.pH_x).normalise()
        
        # Get the probability of each of the parameters
        epsilon_probability = preprocessing.epsilon_sampler.getProbability([epsilon])
        pH_probability = pH_prior[0].getProbability(pH[0])
        dic_probability = dic_prior[0].getProbability(dic[-1]) 
        co2_probability = co2_prior[0].getProbability(co2[-1])
        alkalinity_probability = alkalinity_prior[0].getProbability(alkalinity[-1])

        # Reject the sample if any are 0
        if any(dic_probability==0) or any(pH_probability==0) or any(co2_probability==0) or any(alkalinity_probability==0):
            continue

        # Also processing at temperature=25 degrees to eliminate site specific temperature effect
        Kb_25 = [Bunch({"KB":kgen.calc_K("KB",temp_c=25,calcium=calcium,magnesium=magnesium)}) for calcium,magnesium in zip(calcium_sample,magnesium_sample,strict=True)]
        # Then convert the interpolated pH to interpolated d11B4
        d11B4_interpolated = [boron_isotopes.calculate_d11B4(pH,Kb,d11Bsw,epsilon) for pH,d11Bsw,Kb in zip(pH_gp.samples,d11Bsws,Kb_25,strict=True)]
        # And d11B4 into what would hypothetically have been measured
        d11B_measured_interpolated = [preprocessing.species_inverse_function(d11B4) for d11B4 in d11B4_interpolated]
        
        # # Recalculate pH constraints with new calcium
        # Kb = [Bunch({"KB":kgen.calc_K("KB",temp_c=temperature[0],calcium=calcium,magnesium=magnesium)}) for temperature,calcium,magnesium in zip(temperature_gp.means,calcium_sample,magnesium_sample,strict=True)]
        # pH_values = boron_isotopes.calculate_pH(Kb[0],d11Bsws[0],d11B4,epsilon)
        # pH_constraints = [Sampling.Distribution(preprocessing.pH_x,"Gaussian",(pH_value,pH_uncertainty),location=location).normalise() for pH_value,location,pH_uncertainty in zip(pH_values,preprocessing.data["age"].values,pH_uncertainties,strict=True)]

        # # Redo the full GP for interpolated ages
        # pH_gp,pH_mean_gp = GaussianProcess().constrain(pH_constraints).removeLocalMean(fraction=(2,2))
        # pH_gp = pH_gp.setKernel("rbf",(0.1,3),specified_mean=0).query(preprocessing.interpolation_ages).addLocalMean(pH_mean_gp)
        
        # # Use the same seed to draw samples
        # pH_gp.getSamples(1,seed=pH_seed)

        # # Redo carbonate chemistry calculations
        # csys_variable_dic = [Csys(pHtot=pH,DIC=dic/1e6,T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=calcium,Mg=magnesium,unit="mol") for pH,dic,temperature,calcium,magnesium in zip(pH_gp.samples,dic_series,temperature_gp.means,calcium_adjusted,magnesium_sample,strict=True)]
    
        # Pull out variables in typical units
        pH_to_store = pH_gp.samples
        dic_to_store = [csys["DIC"]*1e6 for csys in csys_variable_dic]
        co2_to_store = [csys["pCO2"]*1e6 for csys in csys_variable_dic]
        omega_to_store = [(csys.Ca*csys.CO3)/csys.Ks.KspC for csys in csys_variable_dic]
        calcium_to_store = [calcium*1e3 for calcium in calcium_sample]
        magnesium_to_store = [magnesium*1e3 for magnesium in magnesium_sample]
        co3_to_store = [csys.CO3*1e6 for csys in csys_variable_dic]
        alkalinity_to_store = [csys.TA*1e6 for csys in csys_variable_dic]

        # Calculate sample probability
        # Don't need DIC or CO2 cumulative because they're flat distributions, either 0 or equal everywhere
        d11Bsw_log_probability = sum(numpy.log(d11Bsw_probability))
        pH_log_probability = sum(numpy.log(pH_probability))
        # pH_quantile_probability = numpy.log(pH_prior[0].getProbability(pH_distribution.quantile([0.75])[0]))
        epsilon_log_probability = numpy.log(epsilon_probability)
        cumulative_probability = d11Bsw_log_probability+pH_log_probability+epsilon_log_probability

        # Create the sample
        initial_sample = (initial_sample.addField("probability",cumulative_probability,precision=5)
                                        .addField("d11Bsw",d11Bsws,precision=2)
                                        .addField("d11B4_original",d11B4,precision=2)
                                        .addField("d11B4_original_probability",d11B4_probability,precision=5)
                                        .addField("d11B4",d11B4_interpolated,precision=2)
                                        .addField("d11Bm",d11B_measured_interpolated,precision=2)
                                        .addField("epsilon",epsilon,precision=5)
                                        .addField("pH",pH_to_store,precision=3)
                                        .addField("pH_seed",pH_seed,precision=5)
                                        .addField("pH_paired",pH_values,precision=3)
                                        .addField("co2",co2_to_store,precision=0)
                                        .addField("dic",dic_to_store,precision=0)
                                        .addField("d11Bsw_initial",d11Bsw_initial,precision=2)
                                        .addField("d11Bsw_scaling",d11Bsw_scaling,precision=3)
                                        .addField("omega",omega_to_store,precision=2)
                                        .addField("omega_seed",omega_seed,precision=5)
                                        .addField("calcium",calcium_to_store,precision=2)
                                        .addField("calcium_seed",calcium_seed,precision=5)
                                        .addField("magnesium",magnesium_to_store,precision=2)
                                        .addField("magnesium_seed",magnesium_seed,precision=5)
                                        .addField("co3",co3_to_store,precision=0)
                                        .addField("alkalinity",alkalinity_to_store,precision=0)
                                        .addField("temperature",temperature,precision=2)
                                        .addField("temperature_seed",temperature_seed,precision=5))
        # Return a chain with this sample in it
        return markov_chain.addSample(initial_sample)

def iterate(markov_chain,number_of_samples):
    while len(markov_chain)<number_of_samples:
        # Create an empty Markov Chain sample
        current_sample = Sampling.MarkovChainSample()

        # Iterate d11B4 on its own Markov Chain to draw reasonable samples
        d11B4,d11B4_probability = iterated11B4()

        # Update epsilon
        epsilon_jitter = preprocessing.epsilon_jitter_sampler.getSamples(1).samples[0]
        epsilon = markov_chain.final("epsilon")+epsilon_jitter

        # Given d11B4 we can say which d11Bsw's are valid
        d11Bsw_range = preprocessing.getd11BswRange(d11B4,epsilon)
        d11Bsw_priors = [Sampling.Sampler(preprocessing.d11B_x,"Flat",(range[0],range[1]),"Monte_Carlo",location=age).normalise() for age,range in zip(preprocessing.data["age"].to_numpy(),d11Bsw_range,strict=True)]
        
        # The first one of those is our tiepoint
        d11Bsw_initial_prior = d11Bsw_priors[0]

        # Update values of the initial value and the scaling for Sr->d11Bsw        
        d11Bsw_initial_jittered = markov_chain.final("d11Bsw_initial") + d11Bsw_initial_jitter_sampler.getSamples(1).samples[0]
        d11Bsw_scaling_jittered = markov_chain.final("d11Bsw_scaling") + d11Bsw_scaling_jitter_sampler.getSamples(1).samples[0]
        
        # Get the probabilities of d11Bsw parameters
        d11Bsw_scaling_probability = d11Bsw_scaling_prior.getProbability([d11Bsw_scaling_jittered])
        d11Bsw_initial_probability = d11Bsw_initial_prior.getProbability([d11Bsw_initial_jittered])

        # Can already reject the samples if they're 0 - this is possible if they've been jittered out of their range
        # Also the priors are both flat, so don't need to be accounted for in the MCMC
        if d11Bsw_scaling_probability==0 or d11Bsw_initial_probability==0:
            continue

        # Calculate d11Bsw - interpolated
        d11Bsws = [d11Bsw_initial_jittered+(d11Bsw_scaling_jittered/2)*numpy.squeeze(shape) for shape in strontium_shapes]

        # Calculate probability where we have datapoints
        d11Bsw_probability = numpy.squeeze(numpy.array([d11Bsw_prior.getProbability([d11Bsw]) for d11Bsw_prior,d11Bsw in zip(d11Bsw_priors,d11Bsws[0],strict=True)]))

        # As we've translated and scaled Sr, it's possible that some d11Bsw's will be impossible
        # If any are impossible reject sample
        if any(d11Bsw_probability==0):
            continue

        # Use calcium and magnesium from prior sample as a guesstimate - convert units to mol/kg
        calcium_seed = calcium_gp.perturbSeed(markov_chain.final("calcium_seed"),preprocessing.calcium_seed_jitter)
        calcium_sample = calcium_gp.getSamples(1,seed=calcium_seed).samples

        temperature_seed = temperature_gp.perturbSeed(markov_chain.final("temperature_seed"),preprocessing.temperature_seed_jitter)
        temperature = temperature_gp.getSamples(1,seed=temperature_seed).samples

        magnesium_seed = magnesium_gp.perturbSeed(markov_chain.final("magnesium_seed"),preprocessing.magnesium_seed_jitter)
        magnesium_sample = magnesium_gp.getSamples(1,seed=magnesium_seed).samples
        # calcium_estimate = [calcium/1e3 for calcium in markov_chain.final("calcium")]
        # magnesium_estimate = [magnesium/1e3 for magnesium in markov_chain.final("magnesium")]

        # Now that we have a valid d11Bsw - calculate pH (which needs Kb)
        Kb = [Bunch({"KB":kgen.calc_K("KB",temp_c=temperature[0],calcium=calcium,magnesium=magnesium)}) for temperature,calcium,magnesium in zip(temperature,calcium_sample,magnesium_sample,strict=True)]
        pH_values = boron_isotopes.calculate_pH(Kb[0],d11Bsws[0],d11B4,epsilon)

        # Ensure none of the predictions for pH are NaN
        if any(numpy.isnan(pH_values)):
            continue

        # Create constraints from the pH values using precalculated pH uncertainty
        pH_constraints = [Sampling.Distribution(preprocessing.pH_x,"Gaussian",(pH_value,pH_uncertainty),location=location).normalise() for pH_value,location,pH_uncertainty in zip(pH_values,preprocessing.data["age"].values,pH_uncertainties,strict=True)]

        # Put the constraints into a two stage Gaussian process (removing very long term fluctuations and prescribed smoothness for remainder)
        pH_gp = (GaussianProcess().constrain(pH_constraints)
                                       .setKernel("rbf",(0.1,4),specified_mean=numpy.mean(pH_values))
                                       .query(preprocessing.interpolation_ages))
        
        # Generate a seed and use it to draw samples
        pH_seed = pH_gp.perturbSeed(markov_chain.final("pH_seed"),preprocessing.pH_seed_jitter)
        pH_gp.getSamples(1,seed=pH_seed)
        
        # Ensure none of the predictions for pH are NaN
        pH_skip = False
        for pH_sample in pH_gp.samples:
            if numpy.any(numpy.isnan(pH_sample)):
                pH_skip = True
        if pH_skip:
            continue

        omega_gp = (GaussianProcess().constrain(omega_constraints)
                                            .setKernel("rbf",(1,20))
                                            .query(preprocessing.interpolation_ages))
        omega_seed = omega_gp.perturbSeed(markov_chain.final("omega_seed"),preprocessing.omega_seed_jitter)
        omega_gp.getSamples(1,seed=omega_seed)
        omega_sample = omega_gp.samples
            
        # Now we have valid pH and DIC evolutions, quantify the carbonate system
        csys_variable_dic = [Csys(pHtot=numpy.squeeze(pH),OmegaC=numpy.squeeze(omega),T_in=numpy.squeeze(temperature),T_out=numpy.squeeze(temperature),Ca=numpy.squeeze(calcium),Mg=numpy.squeeze(magnesium),unit="mol") for pH,omega,temperature,calcium,magnesium in zip(pH_gp.samples,omega_sample,temperature,calcium_sample,magnesium_sample,strict=True)]
          
        # Calculate saturation state - using original calcium as this is for down/upscaling
        # omega = (calcium_sample[-1]*csys_variable_dic[-1].CO3)/csys_variable_dic[-1].Ks.KspC

        # Extract the parameters - in convenient units
        pH = [csys["pHtot"] for csys in csys_variable_dic]
        dic = [csys["DIC"]*1e6 for csys in csys_variable_dic]
        co2 = [csys["pCO2"]*1e6 for csys in csys_variable_dic]
        alkalinity = [csys["TA"]*1e6 for csys in csys_variable_dic]

        pH_distribution = Sampling.Distribution.fromSamples(pH[0],bin_edges=preprocessing.pH_x).normalise()
        
        # Get the probability of each of the parameters
        epsilon_probability = preprocessing.epsilon_sampler.getProbability([epsilon])
        pH_probability = pH_prior[0].getProbability(pH[0])
        dic_probability = dic_prior[0].getProbability(dic[-1]) 
        co2_probability = co2_prior[0].getProbability(co2[-1])
        alkalinity_probability = alkalinity_prior[0].getProbability(alkalinity[-1])
        # Reject the sample if any are 0
        if any(dic_probability==0) or any(pH_probability==0) or any(co2_probability==0) or any(alkalinity_probability==0):
            continue

         
        # Also processing at temperature=25 degrees to eliminate site specific temperature effect
        Kb_25 =  [Bunch({"KB":kgen.calc_K("KB",temp_c=25,calcium=calcium,magnesium=magnesium)}) for calcium,magnesium in zip(calcium_sample,magnesium_sample,strict=True)]
        # Then convert the interpolated pH to interpolated d11B4
        d11B4_interpolated = [boron_isotopes.calculate_d11B4(pH,Kb,d11Bsw,epsilon) for pH,d11Bsw,Kb in zip(pH_gp.samples,d11Bsws,Kb_25,strict=True)]
        # And d11B4 into what would hypothetically have been measured
        d11B_measured_interpolated = [preprocessing.species_inverse_function(d11B4) for d11B4 in d11B4_interpolated]

        # Pull out variables in typical units
        pH_to_store = pH_gp.samples
        dic_to_store = [csys["DIC"]*1e6 for csys in csys_variable_dic]
        co2_to_store = [csys["pCO2"]*1e6 for csys in csys_variable_dic]
        omega_to_store = [(csys.Ca*csys.CO3)/csys.Ks.KspC for csys in csys_variable_dic]
        magnesium_to_store = [magnesium*1e3 for magnesium in magnesium_sample]
        calcium_to_store = [calcium*1e3 for calcium in calcium_sample]
        co3_to_store = [csys.CO3*1e6 for csys in csys_variable_dic]
        alkalinity_to_store = [csys.TA*1e6 for csys in csys_variable_dic]

                
        # Calculate sample probability
        # Don't need DIC or CO2 cumulative because they're flat distributions, either 0 or equal everywhere
        d11Bsw_log_probability = sum(numpy.log(d11Bsw_probability))
        pH_log_probability = sum(numpy.log(pH_probability))
        # pH_quantile_probability = numpy.log(pH_prior[0].getProbability(pH_distribution.quantile([0.75])[0]))
        epsilon_log_probability = numpy.log(epsilon_probability) 
        cumulative_probability = d11Bsw_log_probability+pH_log_probability+epsilon_log_probability

        if cumulative_probability<markov_chain.final("probability"):
            probability_difference = 10**(cumulative_probability-markov_chain.final("probability"))
            r = numpy.random.random(1)[0]
            if r>probability_difference:
                continue

        current_sample = (current_sample.addField("probability",cumulative_probability,precision=5)
                                        .addField("d11Bsw",d11Bsws,precision=2)
                                        .addField("d11B4_original",d11B4,precision=2)
                                        .addField("d11B4_original_probability",d11B4,precision=5)
                                        .addField("d11B4",d11B4_interpolated,precision=2)
                                        .addField("d11Bm",d11B_measured_interpolated,precision=2)
                                        .addField("epsilon",epsilon,precision=5)
                                        .addField("pH",pH_to_store,precision=3)
                                        .addField("pH_seed",pH_seed,precision=5)
                                        .addField("pH_paired",pH_values,precision=3)
                                        .addField("co2",co2_to_store,precision=0)
                                        .addField("dic",dic_to_store,precision=0)
                                        .addField("d11Bsw_initial",d11Bsw_initial_jittered,precision=2)
                                        .addField("d11Bsw_scaling",d11Bsw_scaling_jittered,precision=3)
                                        .addField("omega",omega_to_store,precision=2)
                                        .addField("omega_seed",omega_seed,precision=5)
                                        .addField("calcium",calcium_to_store,precision=2)
                                        .addField("calcium_seed",calcium_seed,precision=5)
                                        .addField("magnesium",magnesium_to_store,precision=2)
                                        .addField("magnesium_seed",magnesium_seed,precision=5)
                                        .addField("co3",co3_to_store,precision=0)
                                        .addField("alkalinity",alkalinity_to_store,precision=0)
                                        .addField("temperature",temperature,precision=2)
                                        .addField("temperature_seed",temperature_seed
                                        ,precision=5))
        
        markov_chain = markov_chain.addSample(current_sample)
        print(len(markov_chain))
    return markov_chain

markov_chain = getInitialSample()
markov_chain = iterate(markov_chain,preprocessing.number_of_samples)
markov_chain.toJSON("./data/markov_chain_saturationstate.json")

print("End")