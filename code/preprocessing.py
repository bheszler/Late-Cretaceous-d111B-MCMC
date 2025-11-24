import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import numpy,pandas,cbsyst
from geochemistry_helpers import Sampling,GaussianProcess

def calculate_d11BT_range(d11B4,epsilonB):
    return [(minimum,maximum) for minimum,maximum in zip(d11B4,calculate_d11BT_maximum(d11B4,epsilonB))]
def calculate_d11BT_maximum(d11B4,epsilonB):
    RBO4 = cbsyst.boron_isotopes.d11_to_R11(d11B4)
    alphaB = cbsyst.boron_isotopes.epsilon_to_alpha(epsilonB)

    maximum_RBOT = RBO4*alphaB
    return cbsyst.boron_isotopes.R11_to_d11(maximum_RBOT)

## Define any preprocessing functions
def importData(name=None):
    import pandas
    if name.lower()=="boron":
        data = pandas.read_excel("./data/463_511_d11B.xlsx",header=0,usecols="A:H",names=["sample","site","age","d11B_foram","d11B_foram_uncertainty","species","habitat", "AlCa"])
        data = data[data["habitat"] == "Mixed layer"]
        data = data[data["site"] == 463]
        data = data[data["AlCa"] <= 120]
        a = 5
    elif name.lower()=="strontium":
        data = pandas.read_excel("./data/cretaceous_SIS_old.xlsx",header=0,usecols="A:D",names=["age","strontium","strontium_uncertainty", "reference"])
        a = 5
    elif name.lower()=="calcium_magnesium":
        calcium_data = pandas.read_excel("./data/calcium_combined_metrics_10000runs.xlsx",header=0,sheet_name="Calcium_Metrics",usecols="A:D",names=["age","calcium","calcium_low","calcium_high"])
        magnesium_data = pandas.read_excel("./data/magnesium_combined_metrics.xlsx",header=0,sheet_name="Magnesium_Metrics",usecols="A:D",names=["age","magnesium","magnesium_low","magnesium_high"])
        data = pandas.merge(calcium_data,magnesium_data,on="age")
        data = data[(data["age"]>=50) & (data["age"]<=150)]
        #data = pandas.read_excel("./Data/Input/Boundary_Conditions.xlsx",header=1,usecols="A,D,E,F,G,H,I",names=["age","calcium","calcium_low","calcium_high","magnesium","magnesium_low","magnesium_high"],sheet_name="Seawater_Relevant")
        a = 5
    elif name.lower()=="temperature":
        # data = pandas.read_excel("./data/463_511_d11B.xlsx",header=0,usecols="C,B,G,I,J,K,H",names=["age","site","habitat","temperature","upper","lower","AlCa"])
        data = pandas.read_excel("./data/463_511_planktics_calculations_updated.xlsx",header=0,usecols="A,C,G:J,L",names=["age","site","habitat","temperature","upper","lower","AlCa"])
        data["uncertainty"] = (data["upper"]-data["lower"])/2
        data = data.dropna(subset=["age","temperature"])
        data = data[data["habitat"] == "Mixed layer"]
        data = data[data["site"] == 463]
        data = data[data["AlCa"] <= 120]

    return data
def recombineData(data,name):
    if name.lower()=="boron":
        data = data[~(data["notes"]=="Anomalous d18O") | (data["notes"]=="Dubious d18O")]
        data.loc[:,"d18O"] = pandas.to_numeric(data["d18O"],errors='coerce')
        data = data.groupby(["age","horizon"]).agg({'author':'first',
                                                        'd11B4':numpy.nanmean,
                                                        'd11B_uncertainty':numpy.nanmean,
                                                        'd18O':numpy.nanmean,
                                                        'exclude':numpy.nanmean}).reset_index()        
        data["d18O_uncertainty"] = 0.5
        data.loc[data["d18O"].isnull(),"d18O_uncertainty"] = 1.5
        data["d18O"].fillna(data["d18O"].dropna().mean(),inplace=True)
        data["d11B4_uncertainty"] = data["d11B_uncertainty"]/0.7735
    elif name.lower()=="oxygen":
        data = data[~(data["notes"]=="Anomalous d18O") | (data["notes"]=="Dubious d18O")]
        data.loc[:,"d18O"] = pandas.to_numeric(data["d18O"],errors='coerce')
        data = data.groupby(["age","horizon"]).agg({'author':'first',
                                                        'd11B4':numpy.nanmean,
                                                        'd11B_uncertainty':numpy.nanmean,
                                                        'd18O':numpy.nanmean,
                                                        'exclude':numpy.nanmean}).reset_index()        
        data["d18O_uncertainty"] = 0.5
        data.loc[data["d18O"].isnull(),"d18O_uncertainty"] = 1
        data["d18O"].fillna(data["d18O"].dropna().mean(),inplace=True)        
        data["d11B4_uncertainty"] = data["d11B_uncertainty"]/0.7735
    elif name.lower()=="strontium":
        pass
    return data
def refineData(data,name):
    if name.lower()=="boron":
        data = data.dropna(subset=["age","d11B4","d18O"])
        data = data[data.exclude==0]
    elif name.lower()=="strontium":
        data = data.dropna(subset=["age","strontium","strontium_uncertainty"])
    elif name.lower()=="oxygen":
        data = data.dropna(subset=["age","d11B4","d18O"])
        data = data[data.exclude==0]
    elif name.lower()=="carbon":
        data["d13C"] = pandas.to_numeric(data["d13C"],errors="coerce")
        data = data.dropna(subset=["age","d13C"])
    return data
def sortByAge(data):
    return data.sort_values("age",ascending=False).reset_index()

def getData(name=None):
    data = importData(name).dropna().sort_values("age",ascending=False).reset_index()
    return data
def getd11BswRange(d11B4,epsilon,plot=False):
    from cbsyst import boron_isotopes

    d11Bsw_range = calculate_d11BT_range(d11B4,epsilonB=epsilon)
    return d11Bsw_range

## Define any variables
# equally_spaced_ages = [numpy.arange(101.0,86.0,-0.1),numpy.arange(78.0,66.0,-0.1)]
equally_spaced_ages = [numpy.arange(100.89,87.6,-0.1),numpy.arange(77.31,66.0,-0.1)]
strontium_x = numpy.arange(0.7,0.71,1e-5)
temperature_x = numpy.arange(-50,50,0.1)
d18O_x = numpy.arange(-50,50,0.01)
pH_x = numpy.arange(-1,18,0.01)
carbon_x = numpy.arange(-1e5,1e6,10)
carbon_logx = numpy.arange(-50,50,0.01)
d11B_x = numpy.arange(-50,100,0.1)
saturation_state_x = numpy.arange(-100,1000,0.01)
epsilon_x = numpy.arange(10,50,0.01)
number_of_samples = 1111

# tiepoint_dic_edges = [1600,3500]
tiepoint_dic_edges = [1800,2300]


#dic_priors = [
#                            # Sampling.Sampler(carbon_x,"Flat",(1461,3237),"Monte_Carlo",location=102.5).normalise(),
#                            Sampling.Sampler(carbon_x,"Flat",(1357,3242),"Monte_Carlo",location=97.5).normalise(),
#                            Sampling.Sampler(carbon_x,"Flat",(1345,2460),"Monte_Carlo",location=92.5).normalise(),
#                            Sampling.Sampler(carbon_x,"Flat",(1357,2428),"Monte_Carlo",location=87.5).normalise(),
#                            # Sampling.Sampler(carbon_x,"Flat",(1392,3165),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                            Sampling.Sampler(carbon_x,"Flat",(1650,3232),"Monte_Carlo",location=77.5).normalise(),
#                            Sampling.Sampler(carbon_x,"Flat",(1781,3165),"Monte_Carlo",location=72.5).normalise(),
#                            Sampling.Sampler(carbon_x,"Flat",(1654,3232),"Monte_Carlo",location=67.5).normalise(),
#                            # Sampling.Sampler(carbon_x,"Flat",(1654,3232),"Monte_Carlo",location=62.5).normalise()
#                            ]
#pH_priors = [
#                        # Sampling.Distribution(pH_x,"Flat",(7.31,7.74),location=102.5).normalise(),
#                        Sampling.Distribution(pH_x,"Flat",(7.28,7.77),location=97.5).normalise(),
#                        Sampling.Distribution(pH_x,"Flat",(7.25,7.66),location=92.5).normalise(),
#                        Sampling.Distribution(pH_x,"Flat",(7.25,7.71),location=87.5).normalise(),
#                        # Sampling.Distribution(pH_x,"Flat",(7.33,7.76),location=82.5).normalise(), # Is in the data gap
#                        Sampling.Distribution(pH_x,"Flat",(7.38,7.81),location=77.5).normalise(),
#                        Sampling.Distribution(pH_x,"Flat",(7.41,7.81),location=72.5).normalise(),
#                        Sampling.Distribution(pH_x,"Flat",(7.38,7.80),location=67.5).normalise(),
#                        # Sampling.Distribution(pH_x,"Flat",(7.38,7.80),location=62.5).normalise()
#                        ]

###### With CCD Estimates built in cGENIE######

# dic_priors = [
#                             # Sampling.Sampler(carbon_x,"Flat",(1461,3237),"Monte_Carlo",location=102.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1357,3896),"Monte_Carlo",location=97.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1221,2969),"Monte_Carlo",location=92.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1218,2923),"Monte_Carlo",location=87.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1392,3165),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                             Sampling.Sampler(carbon_x,"Flat",(1895,3748),"Monte_Carlo",location=77.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(2023,3651),"Monte_Carlo",location=72.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1900,3748),"Monte_Carlo",location=67.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1654,3232),"Monte_Carlo",location=62.5).normalise()
#                             ]
# pH_priors = [
#                         # Sampling.Distribution(pH_x,"Flat",(7.31,7.74),location=102.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.28,7.77),location=97.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.23,7.66),location=92.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.23,7.71),location=87.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.33,7.76),location=82.5).normalise(), # Is in the data gap
#                         Sampling.Distribution(pH_x,"Flat",(7.5,7.91),location=77.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.52,7.91),location=72.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.5,7.9),location=67.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.38,7.80),location=62.5).normalise()
#                         ]

##### Independent constraints (not binned) CCD Estimates built in cGENIE 1x-10x CO2######

# dic_priors = [
#                             Sampling.Sampler(carbon_x,"Flat",(873,3866),"Monte_Carlo",location=100.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(873,3896),"Monte_Carlo",location=97.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1655,2370),"Monte_Carlo",location=92.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(772,2944),"Monte_Carlo",location=87.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1392,3165),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                             Sampling.Sampler(carbon_x,"Flat",(1163,3748),"Monte_Carlo",location=77.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1189,3744),"Monte_Carlo",location=72.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1166,3748),"Monte_Carlo",location=67.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1654,3232),"Monte_Carlo",location=62.5).normalise()
#                             ]
# pH_priors = [
#                         Sampling.Distribution(pH_x,"Flat",(7.24,7.94),location=100.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.25,7.96),location=97.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.16,7.41),location=92.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.18,7.86),location=87.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.33,7.76),location=82.5).normalise(), # Is in the data gap
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.17),location=77.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.17),location=72.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.17),location=67.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.38,7.80),location=62.5).normalise()
#                         ]

###### Independent constraints (not binned) CCD Estimates built in cGENIE 1x-10x CO2 with updated age model######

# dic_priors = [
#                             Sampling.Sampler(carbon_x,"Flat",(871,3941),"Monte_Carlo",location=100.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(869,3941),"Monte_Carlo",location=97.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(772,2913),"Monte_Carlo",location=92.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(772,2951),"Monte_Carlo",location=87.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1392,3165),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                             Sampling.Sampler(carbon_x,"Flat",(1166,3748),"Monte_Carlo",location=77.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1256,3712),"Monte_Carlo",location=72.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1192,3744),"Monte_Carlo",location=67.5).normalise(),
#                             # Sampling.Sampler(carbon_x,"Flat",(1654,3232),"Monte_Carlo",location=62.5).normalise()
#                             ]
# pH_priors = [
#                         Sampling.Distribution(pH_x,"Flat",(7.24,7.98),location=100.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.24,7.98),location=97.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.15,7.85),location=92.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.18,7.88),location=87.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.33,7.76),location=82.5).normalise(), # Is in the data gap
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.19),location=77.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.52,8.19),location=72.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.19),location=67.5).normalise(),
#                         # Sampling.Distribution(pH_x,"Flat",(7.38,7.80),location=62.5).normalise()
#                         ]

##### Independent constraints (not binned) CCD Estimates built in cGENIE 1x-10x CO2 with updated age model, corrected climate sensitivities, smoothed######

# dic_priors = [
#                             Sampling.Sampler(carbon_x,"Flat",(1075,3941),"Monte_Carlo",location=100.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(977,2951),"Monte_Carlo",location=97.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1357,2266),"Monte_Carlo",location=92.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(871,2304),"Monte_Carlo",location=87.5).normalise(), # New
#                             Sampling.Sampler(carbon_x,"Flat",(1244,3748),"Monte_Carlo",location=77.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1434,3712),"Monte_Carlo",location=72.5).normalise(),
#                             Sampling.Sampler(carbon_x,"Flat",(1430,3712),"Monte_Carlo",location=67.5).normalise(),
#                             ]
# pH_priors = [
#                         Sampling.Distribution(pH_x,"Flat",(7.26,7.98),location=100.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.24,7.93),location=97.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.18,7.57),location=92.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.17,7.87),location=87.5).normalise(), # New
#                         Sampling.Distribution(pH_x,"Flat",(7.45,8.19),location=77.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.58,8.19),location=72.5).normalise(),
#                         Sampling.Distribution(pH_x,"Flat",(7.49,8.19),location=67.5).normalise(),
#                         ]

##### Independent constraints (not binned) CCD Estimates built in cGENIE 1x-10x CO2 with updated age model, corrected climate sensitivities, final age model smoothed######

dic_priors = [
                            Sampling.Sampler(carbon_x,"Flat",(1075,3941),"Monte_Carlo",location=100.5).normalise(),
                            Sampling.Sampler(carbon_x,"Flat",(977,2951),"Monte_Carlo",location=97.5).normalise(),
                            Sampling.Sampler(carbon_x,"Flat",(1357,2266),"Monte_Carlo",location=92.5).normalise(),
                            Sampling.Sampler(carbon_x,"Flat",(871,2304),"Monte_Carlo",location=87.5).normalise(), 
                            Sampling.Sampler(carbon_x,"Flat",(1244,3748),"Monte_Carlo",location=77.5).normalise(),
                            Sampling.Sampler(carbon_x,"Flat",(1434,3712),"Monte_Carlo",location=72.5).normalise(),
                            Sampling.Sampler(carbon_x,"Flat",(1430,3712),"Monte_Carlo",location=67.5).normalise(),
                            ]
pH_priors = [
                        Sampling.Distribution(pH_x,"Flat",(7.26,7.99),location=100.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.24,7.93),location=97.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.18,7.57),location=92.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.18,7.87),location=87.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.45,8.19),location=77.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.58,8.19),location=72.5).normalise(),
                        Sampling.Distribution(pH_x,"Flat",(7.49,8.19),location=67.5).normalise(),
                        ]



dic_prior_locations = [prior.location for prior in dic_priors]
pH_prior_locations = [prior.location for prior in pH_priors]

# Load the data
data = getData("boron")
temperature_data = getData("temperature")

omega_prior = [Sampling.Sampler(saturation_state_x,"Gaussian",(6,2),"Monte_Carlo").normalise()]
omega_constraints = [Sampling.Sampler(saturation_state_x,"Gaussian",(6,2),"Monte_Carlo",location=age).normalise() for age in data["age"].values]

# epsilon = 27.2
epsilon_distribution_1 = Sampling.Distribution(epsilon_x,"Gaussian",(27.2,0.3)).normalise()
epsilon_distribution_2 = Sampling.Distribution(epsilon_x,"Gaussian",(26.0,0.5)).normalise()
# epsilon_sampler = Sampling.Sampler(epsilon_x,"Manual",epsilon_distribution_1.probabilities+epsilon_distribution_2.probabilities,"Monte_Carlo").normalise()
# Use only epsilon_distribution_1 for the sampler
epsilon_sampler = Sampling.Sampler(epsilon_x, "Manual", epsilon_distribution_1.probabilities, "Monte_Carlo").normalise()
epsilon_jitter_sampler = Sampling.Sampler(numpy.arange(-2,2,0.001),"Gaussian",(0,0.01),"Monte_Carlo").normalise()

interpolation_ages = [getData("boron")["age"].to_numpy(),dic_prior_locations,pH_prior_locations]+ equally_spaced_ages

## Species calibration
species_gradient = 1.0
species_intercept = 0.0
species_function = lambda measured: (measured-species_intercept)/species_gradient
species_inverse_function = lambda borate: (borate*species_gradient)+species_intercept

## Calculate d11B4 - for now assuming it is the same as d11B_foram
data["d11B4"] = species_function(data["d11B_foram"].values)
data["d11B4_uncertainty"] = data["d11B_foram_uncertainty"]

# Prescribe the index of the 'tiepoint' sample
tiepoint_index = -1

## Define priors
# Can reuse the same one if the prior is the same across the time series
# Uncertainty for d11B4 is at 2std, so half it
d11B4_priors = [Sampling.Sampler(d11B_x,"Gaussian",(d11B4,d11B4_uncertainty),"Monte_Carlo",location=age).normalise() for age,d11B4,d11B4_uncertainty in zip(data["age"].values,data["d11B4"].values,data["d11B4_uncertainty"].values,strict=True)]

# strontium_scaling_prior = Sampling.Sampler(numpy.arange(-2,2,0.01),"Flat",(-1,1),"Monte_Carlo").normalise()
d11Bsw_scaling_prior = Sampling.Sampler(numpy.arange(-50,50,0.01),"Flat",(-40,40),"Monte_Carlo").normalise()
d11Bsw_scaling_initial = Sampling.Sampler(numpy.arange(-50,50,0.01),"Flat",(-25.0,25.0),"Monte_Carlo").normalise()
d11Bsw_tiepoint_initial = Sampling.Sampler(numpy.arange(-50,50,0.01),"Flat",(39.3-0.5,39.3+0.5),"Monte_Carlo").normalise()

d11Bsw_scaling_jitter_sampler = Sampling.Sampler(numpy.arange(-10,10,1e-3),"Gaussian",(0,0.5),"Monte_Carlo").normalise()  
d11Bsw_tiepoint_jitter_sampler = Sampling.Sampler(numpy.arange(-10,10,1e-3),"Gaussian",(0,0.1),"Monte_Carlo").normalise()
# uncertainty/100 check with original code - changed this ti /20 based on first script
d11B4_jitter_samplers = [Sampling.Sampler(numpy.arange(-1,1,0.01),"Gaussian",(0,uncertainty/20),"Monte_Carlo").normalise() for uncertainty in data["d11B4_uncertainty"].values]
pH_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]
dic_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]
d11Bsw_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]

calcium_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]
magnesium_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]
temperature_seed_jitter = [numpy.array([0.1]*len(group)) for group in interpolation_ages]

#initial_dic_initial = Sampling.Sampler(
#    numpy.arange(0, 10000, 10), "Flat", (2000 - 50, 2000 + 50), "Monte_Carlo"
#).normalise()

tiepoint_dic_sampler = [Sampling.Sampler(carbon_x,"Flat",(tiepoint_dic_edges[0],tiepoint_dic_edges[1]),"Monte_Carlo").normalise()]
tiepoint_dic_jitter_sampler = [Sampling.Sampler(numpy.arange(-1e4,1e4,10),"Gaussian",(0,50),"Monte_Carlo").normalise()]

dic_fraction_sampler = [Sampling.Sampler(numpy.arange(-5,5,0.01),"Flat",(-1,1),"Monte_Carlo").normalise()]
dic_fraction_jitter_sampler = [Sampling.Sampler(numpy.arange(-5,5,1e-3),"Gaussian",(0,0.05),"Monte_Carlo").normalise()]

print('End')