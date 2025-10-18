import json
import numpy as np
import pandas as pd
from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import preprocessing,processCalciumMagnesium, plot_lines_valid_omega
from matplotlib.patches import Polygon,Rectangle

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen
# Load and process MCMC samples
markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)
markov_chain = plot_lines_valid_omega.markov_chain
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
mean_d11Bsw = np.median(samples_T, axis=1)
lower_d11Bsw = np.percentile(samples_T, 2.5, axis=1)
upper_d11Bsw = np.percentile(samples_T, 97.5, axis=1)

d11Bsw_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean δ11Bsw": mean_d11Bsw,
    "Lower 95% CI": lower_d11Bsw,
    "Upper 95% CI": upper_d11Bsw
})

print(d11Bsw_df.head())

# Calculate Omega stats

saturation_state_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.saturation_state_x)
saturation_state_gp.fromMCMCSamples(markov_chain.accumulate("omega"))

samples = saturation_state_gp.samples[0]  # shape: (1000, 43)
samples_T = samples.T

mean_Omega = np.median(samples_T, axis=1)
lower_Omega = np.percentile(samples_T, 2.5, axis=1)
upper_Omega = np.percentile(samples_T, 97.5, axis=1)

Omega_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean Omega": mean_Omega,
    "Lower 95% CI": lower_Omega,
    "Upper 95% CI": upper_Omega
})

print(Omega_df.head())

# Save the DataFrame to an Excel file
output_file = "d11Bsw_statistics_binned_CCD.xlsx"
d11Bsw_df.to_excel(output_file, index=False)

# Save the DataFrame to an Excel file
output_file = "Omega_statistics_binned_CCD.xlsx"
Omega_df.to_excel(output_file, index=False)


import matplotlib.pyplot as plt
import numpy as np

# Assuming Omega_df has been created earlier

# Plot the mean Omega values
plt.figure(figsize=(8, 6))
plt.plot(Omega_df["Age (Ma)"], Omega_df["Mean Omega"], color='blue', label="Mean Omega")

# Plot the error bands (95% CI)
plt.fill_between(Omega_df["Age (Ma)"], Omega_df["Lower 95% CI"], Omega_df["Upper 95% CI"], 
                 color='blue', alpha=0.3, label="95% CI")

# Add labels and title
plt.xlabel('Age (Ma)')
plt.ylabel('Mean δ11Bsw')
plt.title('Omega with 95% CI')
plt.legend()

# Show the plot
plt.tight_layout()
plt.show()


co2_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.carbon_x)
co2_gp.fromMCMCSamples(markov_chain.accumulate("co2"))

samples = co2_gp.samples[0]  # shape: (1000, 43)
samples_T = samples.T

mean_co2 = np.median(samples_T, axis=1)
lower_co2 = np.percentile(samples_T, 2.5, axis=1)
upper_co2 = np.percentile(samples_T, 97.5, axis=1)

co2_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean Omega": mean_co2,
    "Lower 95% CI": lower_co2,
    "Upper 95% CI": upper_co2
})

print(co2_df.head())

output_file = "CO2_binned_CCD.xlsx"
co2_df.to_excel(output_file, index=False)


# calcium_gp,magnesium_gp = processCalciumMagnesium.calculateCalciumMagnesium()
# calcium_samples = calcium_gp.samples[0].T
# magnesium_samples = magnesium_gp.samples[0].T
# mean_calcium = np.median(calcium_samples, axis=1)
# lower_calcium = np.percentile(calcium_samples, 2.5, axis=1)
# upper_calcium = np.percentile(calcium_samples, 97.5, axis=1)
# mean_magnesium = np.median(magnesium_samples, axis=1)
# lower_magnesium = np.percentile(magnesium_samples, 2.5, axis=1)
# upper_magnesium = np.percentile(magnesium_samples, 97.5, axis=1)
# calcium_df = pd.DataFrame({
#     "Age (Ma)": ages,
#     "Mean Calcium": mean_calcium,
#     "Lower 95% CI": lower_calcium,
#     "Upper 95% CI": upper_calcium
# })
# magnesium_df = pd.DataFrame({
#     "Age (Ma)": ages,
#     "Mean Magnesium": mean_magnesium,
#     "Lower 95% CI": lower_magnesium,
#     "Upper 95% CI": upper_magnesium
# })
# print(calcium_df.head())
# print(magnesium_df.head())