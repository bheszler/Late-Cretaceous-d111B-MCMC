import json
import numpy as np
import pandas as pd
from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import preprocessing,processCalciumMagnesium
from matplotlib.patches import Polygon,Rectangle

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen
# Load and process MCMC samples
markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)

# Gaussian Process for δ11Bsw
d11Bsw_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages, preprocessing.d11B_x)
d11Bsw_gp.fromMCMCSamples(markov_chain.accumulate("d11Bsw"))

figure_1, ax = pyplot.subplots(figsize=(6, 8))
d11Bsw_gp.plotPcolor(axis=ax, invert_x=True, colourbar=False, map="Purples", mask=True, vmin=0.001, vmax=0.04)
ax.set_ylabel("$\delta^{11}B_{sw}$")
ax.set_ylim((30, 40))
pyplot.show()

print(type(d11Bsw_gp.samples))
print(len(d11Bsw_gp.samples))  # should match len(preprocessing.interpolation_ages)
print(type(d11Bsw_gp.samples[0]))
print(d11Bsw_gp.samples[0].shape if hasattr(d11Bsw_gp.samples[0], 'shape') else len(d11Bsw_gp.samples[0]))
print(len(preprocessing.interpolation_ages))
ages = preprocessing.interpolation_ages[0]  # or [1], whichever aligns with the GP
print(len(ages))  # Make sure this is 43
# Use only the first set of samples
samples = d11Bsw_gp.samples[0]  # shape: (1000, 43)

# Transpose to (43, 1000): one row per age
samples_T = samples.T

# Calculate stats
mean_d11Bsw = np.mean(samples_T, axis=1)
lower_d11Bsw = np.percentile(samples_T, 2.5, axis=1)
upper_d11Bsw = np.percentile(samples_T, 97.5, axis=1)

d11Bsw_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean δ11Bsw": mean_d11Bsw,
    "Lower 95% CI": lower_d11Bsw,
    "Upper 95% CI": upper_d11Bsw
})

print(d11Bsw_df.head())

# Save the DataFrame to an Excel file
output_file = "d11Bsw_statistics_binned_CCD.xlsx"
d11Bsw_df.to_excel(output_file, index=False)
