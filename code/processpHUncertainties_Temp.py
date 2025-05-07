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

# 35 at 65, 45 at 100
temperature_gradient = (45-35)/(100-65)
temperature_intercept = 35-temperature_gradient*65
temperature_function = lambda age: temperature_gradient*age+temperature_intercept
temperature = [temperature_function(age) for age in preprocessing.interpolation_ages]
# temperature_uncertainty = temperature+1.0

assumed_temperature = temperature


print(temperature)
print(type(temperature))
print(len(temperature))

# Flatten the list of numpy arrays into a single 1D array
temperature_flattened = numpy.concatenate(temperature)

# Reshape temperature to (392, 1)
temperature = numpy.array(temperature_flattened)[:, None]  # Shape (392, 1)

pH_uncertainties = []
for d11B4_prior in preprocessing.d11B4_priors:
    d11B4_prior.getSamples(number_of_samples)  # Initialize the samples

    # Expand d11B4_prior.samples to match the shape of temperature
    d11B4_samples_expanded = numpy.tile(d11B4_prior.samples, (temperature.shape[0], 1))  # Shape (392, 1000)

    # A nominal d11Bsw
    d11Bsw = boron_isotopes.calculate_d11BT(8, Bunch(kgen.calc_Ks(temp_c=25, sal=35, p_bar=0)), d11B4_prior.values[0], 27.2)

    # Calculate Ks for each temperature
    Ks = [Bunch(kgen.calc_Ks(temp_c=temp, sal=35, p_bar=0)) for temp in temperature.flatten()]  # One Ks per temperature

    # Calculate pH for each temperature and sample
    pH = numpy.array([
        boron_isotopes.calculate_pH(K, d11Bsw, d11B_samples, 27.2)
        for K, d11B_samples in zip(Ks, d11B4_samples_expanded)
    ])

    # Append the standard deviation of pH
    pH_uncertainties.append(numpy.nanstd(pH))

# Save pH uncertainties to a CSV file
numpy.savetxt("./data/pH_uncertainties.csv", pH_uncertainties)

print("End")