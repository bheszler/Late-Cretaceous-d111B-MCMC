import numpy
from matplotlib import pyplot
import pandas
from geochemistry_helpers import Sampling,GaussianProcess
import preprocessing

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

number_of_samples = 1000
boron_data = preprocessing.data

# temperature_calibration = lambda d18O : 15.7 - 4.36*((d18O-(-1))) + 0.12*((d18O-(-1))**2)
temperature = pandas.read_excel("./data/463_511_planktics_calculations.xlsx",header=0,usecols="A,C,G:J",names=["age","site","habitat","temperature","upper","lower"])
temperature["uncertainty"] = (temperature["upper"]-temperature["lower"])/2
temperature = temperature.dropna(subset=["age","temperature"])
temperature = temperature[temperature["habitat"] == "Mixed layer"]
temperature = temperature[temperature["site"] == 463]
temperature=temperature["temperature"].values

#assumed_temperature = 25.0
#temperature = [25.0] * len(boron_data)
pH_uncertainties = []
for d11B4_prior, temperature_sample in zip(preprocessing.d11B4_priors,temperature):
    d11B4_prior.getSamples(number_of_samples)

    # A nominal d11Bsw
    Ks = Bunch(kgen.calc_Ks(temp_c=numpy.mean(temperature_sample)))
    d11Bsw = boron_isotopes.calculate_d11BT(8,Ks,d11B4_prior.values[0],27.2)

    Ks = Bunch(kgen.calc_Ks(temp_c=temperature_sample,sal=35,p_bar=0))
    pH = boron_isotopes.calculate_pH(Ks,d11Bsw,d11B4_prior.samples,27.2)

    pH_uncertainties += [numpy.nanstd(pH)]

numpy.savetxt("./data/pH_uncertainties.csv",pH_uncertainties)

a = 5

print("End")