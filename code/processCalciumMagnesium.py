from geochemistry_helpers import Sampling,GaussianProcess
from matplotlib import pyplot
import preprocessing
import numpy

def calculateCalciumMagnesium():
    calcium_magnesium = preprocessing.importData("calcium_magnesium")

    calcium_magnesium["calcium"] = calcium_magnesium["calcium"]/1e3
    calcium_magnesium["magnesium"] = calcium_magnesium["magnesium"]/1e3

    calcium_magnesium["calcium_low"] = calcium_magnesium["calcium_low"]/1e3
    calcium_magnesium["calcium_high"] = calcium_magnesium["calcium_high"]/1e3
    calcium_magnesium["calcium_uncertainty"] = (calcium_magnesium["calcium_high"]-calcium_magnesium["calcium_low"])/2

    calcium_magnesium["magnesium_low"] = calcium_magnesium["magnesium_low"]/1e3
    calcium_magnesium["magnesium_high"] = calcium_magnesium["magnesium_high"]/1e3
    calcium_magnesium["magnesium_uncertainty"] = (calcium_magnesium["magnesium_high"]-calcium_magnesium["magnesium_low"])/2

    ion_x = numpy.arange(0,100.1,0.1)/1e3

    calcium_magnesium = calcium_magnesium.iloc[0::100]

    calcium_constraints =  [Sampling.Sampler(ion_x,"Gaussian",(calcium,calcium_uncertainty),"Monte_Carlo",location=age).normalise() for age,calcium,calcium_uncertainty in zip(calcium_magnesium["age"].values,calcium_magnesium["calcium"].values,calcium_magnesium["calcium_uncertainty"].values,strict=True) if not numpy.isnan(calcium)]
    magnesium_constraints =  [Sampling.Sampler(ion_x,"Gaussian",(magnesium,magnesium_uncertainty),"Monte_Carlo",location=age).normalise() for age,magnesium,magnesium_uncertainty in zip(calcium_magnesium["age"].values,calcium_magnesium["magnesium"].values,calcium_magnesium["magnesium_uncertainty"].values,strict=True) if not numpy.isnan(magnesium)]

    calcium_gp = GaussianProcess().constrain(calcium_constraints).setKernel("rbf",(1,20)).query(preprocessing.interpolation_ages)
    magnesium_gp = GaussianProcess().constrain(magnesium_constraints).setKernel("rbf",(1,20)).query(preprocessing.interpolation_ages)

    return (calcium_gp,magnesium_gp)



import pandas as pd
import matplotlib.pyplot as plt

# --- Load data ---
calcium_data = pd.read_excel(
    "./data/calcium_combined_metrics_10000runs.xlsx",
    sheet_name="Calcium_Metrics",
    usecols="A:D", names=["age", "calcium", "calcium_low", "calcium_high"]
)
magnesium_data = pd.read_excel(
    "./data/magnesium_combined_metrics.xlsx",
    sheet_name="Magnesium_Metrics",
    usecols="A:D", names=["age", "magnesium", "magnesium_low", "magnesium_high"]
)

# Merge and filter age range
raw_data = pd.merge(calcium_data, magnesium_data, on="age")
raw_data = raw_data[(raw_data["age"] >= 50) & (raw_data["age"] <= 150)]

# --- Compute GPs ---
calcium_gp, magnesium_gp = calculateCalciumMagnesium()
ages = preprocessing.interpolation_ages[0]

calcium_mean = calcium_gp.means[0].flatten()
magnesium_mean = magnesium_gp.means[0].flatten()

# --- Plot ---
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# --- Calcium ---
ax = axes[0]
ax.plot(ages, calcium_mean * 1e3, color="royalblue", lw=2, label="Calcium GP mean")
ax.scatter(raw_data["age"], raw_data["calcium"], color="black", s=25, label="Raw data", zorder=3)
ax.fill_between(raw_data["age"],
                raw_data["calcium_low"], raw_data["calcium_high"],
                color="gray", alpha=0.3, label="Data uncertainty")
ax.invert_xaxis()
ax.set_ylabel("Calcium (mmol/kg)")
ax.set_title("Calcium and Magnesium vs. Age")
ax.legend()

# --- Magnesium ---
ax = axes[1]
ax.plot(ages, magnesium_mean * 1e3, color="firebrick", lw=2, label="Magnesium GP mean")
ax.scatter(raw_data["age"], raw_data["magnesium"], color="black", s=25, label="Raw data", zorder=3)
ax.fill_between(raw_data["age"],
                raw_data["magnesium_low"], raw_data["magnesium_high"],
                color="gray", alpha=0.3, label="Data uncertainty")
ax.invert_xaxis()
ax.set_xlabel("Age (Ma)")
ax.set_ylabel("Magnesium (mmol/kg)")
ax.legend()

plt.tight_layout()
plt.show()
