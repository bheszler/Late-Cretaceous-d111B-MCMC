import numpy
from matplotlib import pyplot

from geochemistry_helpers import Sampling,GaussianProcess
import preprocessing

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

number_of_samples = 1000
boron_data = preprocessing.data

# temperature_calibration = lambda d18O : 15.7 - 4.36*((d18O-(-1))) + 0.12*((d18O-(-1))**2)

assumed_temperature = 25.0

pH_uncertainties = []
for d11B4_prior in preprocessing.d11B4_priors:
    d11B4_prior.getSamples(number_of_samples)
    temperature = assumed_temperature

    # A nominal d11Bsw
    Ks = Bunch(kgen.calc_Ks(temp_c=numpy.mean(temperature)))
    d11Bsw = boron_isotopes.calculate_d11BT(8,Ks,d11B4_prior.values[0],27.2)

    Ks = Bunch(kgen.calc_Ks(temp_c=temperature,sal=35,p_bar=0))
    pH = boron_isotopes.calculate_pH(Ks,d11Bsw,d11B4_prior.samples,27.2)

    pH_uncertainties += [numpy.nanstd(pH)]

numpy.savetxt("./data/pH_uncertainties.csv",pH_uncertainties)

a = 5


