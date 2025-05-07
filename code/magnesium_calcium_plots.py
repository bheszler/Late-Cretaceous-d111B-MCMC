from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import numpy,pandas
import numpy as np
import preprocessing,processCalciumMagnesium
from scipy.stats import linregress
import matplotlib.pyplot as plt

from preprocessing import importData  # Import the function from preprocessing

# Load calcium and magnesium data using the importData function
calcium_magnesium = importData("calcium_magnesium")

# Extract data
calcium_data = calcium_magnesium["calcium"].to_numpy()
calcium_low = calcium_magnesium["calcium_low"].to_numpy()
calcium_high = calcium_magnesium["calcium_high"].to_numpy()

magnesium_data = calcium_magnesium["magnesium"].to_numpy()
magnesium_low = calcium_magnesium["magnesium_low"].to_numpy()
magnesium_high = calcium_magnesium["magnesium_high"].to_numpy()

ages = calcium_magnesium["age"].to_numpy()

# Calculate magnesium/calcium ratio and its bounds
magnesium_calcium_ratio = magnesium_data / calcium_data
magnesium_calcium_ratio_low = magnesium_low / calcium_high
magnesium_calcium_ratio_high = magnesium_high / calcium_low

# Create subplots
fig, axes = plt.subplots(nrows=3, sharex=True, figsize=(8, 10))

# Plot calcium with confidence intervals
axes[0].plot(ages, calcium_data, color="blue", label="Calcium")
axes[0].fill_between(ages, calcium_low, calcium_high, color="blue", alpha=0.2, label="Confidence Interval")
axes[0].invert_xaxis()  # Invert x-axis for geological time
axes[0].set_ylabel("Calcium (mmol/kg)")
axes[0].legend()
axes[0].grid()

# Plot magnesium with confidence intervals
axes[1].plot(ages, magnesium_data, color="green", label="Magnesium")
axes[1].fill_between(ages, magnesium_low, magnesium_high, color="green", alpha=0.2, label="Confidence Interval")
axes[1].invert_xaxis()  # Inherit inverted x-axis
axes[1].set_ylabel("Magnesium (mmol/kg)")
axes[1].legend()
axes[1].grid()

# Plot magnesium/calcium ratio with confidence intervals
axes[2].plot(ages, magnesium_calcium_ratio, color="purple", label="Magnesium/Calcium")
axes[2].fill_between(ages, magnesium_calcium_ratio_low, magnesium_calcium_ratio_high, color="purple", alpha=0.2, label="Confidence Interval")
axes[2].invert_xaxis()  # Inherit inverted x-axis
axes[2].set_ylabel("Mg/Ca Ratio")
axes[2].set_xlabel("Age (Ma)")
axes[2].legend()
axes[2].grid()

# Add a title and adjust layout
fig.suptitle("Calcium, Magnesium, and Mg/Ca Ratio Over Time with Confidence Intervals")
plt.tight_layout(rect=[0, 0, 1, 0.96])  # Adjust layout to fit the title
plt.show()