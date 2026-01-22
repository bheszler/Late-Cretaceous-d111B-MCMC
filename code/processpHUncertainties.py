import numpy
from matplotlib import pyplot as plt
import pandas
from geochemistry_helpers import Sampling,GaussianProcess
import preprocessing

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

number_of_samples = 1000
boron_data = preprocessing.data

temperature = pandas.read_excel(io="./data/Table1_raw_data_input.xlsx",header=0,usecols="A,C,J,Q,S,T,U",names=["age","site","habitat","AlCa","temperature","upper","lower"])
temperature["uncertainty"] = (temperature["upper"]-temperature["lower"])/2
temperature = temperature.dropna(subset=["age","temperature"])
temperature = temperature[temperature["habitat"] == "Mixed layer"]
# temperature = temperature[temperature["site"] == 463]
temperature = temperature[temperature["AlCa"] <= 120]
temperature = temperature["temperature"].to_numpy(dtype=float)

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