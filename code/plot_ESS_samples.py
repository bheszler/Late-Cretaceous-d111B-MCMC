import json
import numpy as np
import pandas as pd
from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import preprocessing,processCalciumMagnesium, plot_lines_valid_omega
from matplotlib.patches import Polygon,Rectangle
import matplotlib.pyplot as plt
from scipy.stats import linregress


from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

# Load and process MCMC samples
markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)
markov_chain = plot_lines_valid_omega.markov_chain
d11B4_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.d11B_x)
d11Bsw_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.d11B_x)
pH_gp = GaussianProcess().constrain(preprocessing.pH_priors).setQueryLocations(preprocessing.interpolation_ages)    
dic_gp = GaussianProcess().constrain(preprocessing.dic_priors).setQueryLocations(preprocessing.interpolation_ages)
co2_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.carbon_x)
saturation_state_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.saturation_state_x)


d11B4_gp.fromMCMCSamples(markov_chain.accumulate("d11B4"))
d11Bsw_gp.fromMCMCSamples(markov_chain.accumulate("d11Bsw"))
pH_gp.fromMCMCSamples(markov_chain.accumulate("pH"))
co2_gp.fromMCMCSamples(markov_chain.accumulate("co2"))
dic_gp.fromMCMCSamples(markov_chain.accumulate("dic"))
saturation_state_gp.fromMCMCSamples(markov_chain.accumulate("omega"))

calcium_gp,magnesium_gp = processCalciumMagnesium.calculateCalciumMagnesium()
strontium_gp = makeStrontiumGP()

ages = preprocessing.interpolation_ages[0]  # or [1], whichever aligns with the GP


d11Bsw_samples = d11Bsw_gp.samples[0]
d11Bsw_samples = d11Bsw_samples.T

# Calculate stats
mean_d11Bsw = np.median(d11Bsw_samples, axis=1)
lower_d11Bsw = np.percentile(d11Bsw_samples, 2.5, axis=1)
upper_d11Bsw = np.percentile(d11Bsw_samples, 97.5, axis=1)

d11Bsw_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean δ11Bsw": mean_d11Bsw,
    "Lower 95% CI": lower_d11Bsw,
    "Upper 95% CI": upper_d11Bsw
})

print(d11Bsw_df.head())

# Calculate Omega stats

Omega_samples = saturation_state_gp.samples[0]  
Omega_samples = Omega_samples.T

mean_Omega = np.median(Omega_samples, axis=1)
lower_Omega = np.percentile(Omega_samples, 2.5, axis=1)
upper_Omega = np.percentile(Omega_samples, 97.5, axis=1)

Omega_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean Omega": mean_Omega,
    "Lower 95% CI": lower_Omega,
    "Upper 95% CI": upper_Omega
})

print(Omega_df.head())


co2_samples = co2_gp.samples[0]
co2_samples = co2_samples.T
mean_co2 = np.median(co2_samples, axis=1)
lower_co2 = np.percentile(co2_samples, 2.5, axis=1)
upper_co2 = np.percentile(co2_samples, 97.5, axis=1)

co2_df = pd.DataFrame({
    "Age (Ma)": ages,
    "Mean CO2": mean_co2,
    "Lower 95% CI": lower_co2,
    "Upper 95% CI": upper_co2
})

print(co2_df.head())

# Calculate the error (half the range between upper and lower CI)
error_co2 = (upper_co2 - lower_co2) / 2

# Create the scatter plot with error bars
plt.figure(figsize=(8, 6))
plt.errorbar(ages, mean_co2, yerr=error_co2, fmt='o', color='b', label="CO2 Concentration", 
             markersize=6, linestyle="none", elinewidth=2, capsize=3)

# Reverse the x-axis
plt.gca().invert_xaxis()

# Labels and title
plt.xlabel("Age (Ma)", fontsize=12)
plt.ylabel("CO2 Concentration", fontsize=12)
plt.title("Age vs CO2 Concentration", fontsize=14)
plt.legend()

# Show grid and tight layout
plt.grid(True)
plt.tight_layout()
plt.show()



initial_co2 = 287.0  # ppm
climate_forcing_samples = (
    5.32 * np.log(mean_co2 / initial_co2) +
    0.39 * (np.log(mean_co2 / initial_co2))**2
)
climate_forcing_mean = climate_forcing_samples

# Function for radiative forcing with Etminan correction
def forcing_from_co2(C, C0=287.0):
    log_term = np.log(C / C0)
    return 5.32 * log_term + 0.39 * log_term**2

# Calculate forcing from mean, lower, and upper CO2 bounds
climate_forcing_mean = forcing_from_co2(mean_co2)
climate_forcing_lower = forcing_from_co2(lower_co2)
climate_forcing_upper = forcing_from_co2(upper_co2)

# Error = half-range between upper and lower
climate_forcing_error = (climate_forcing_upper - climate_forcing_lower) / 2

fig, ax1 = plt.subplots(figsize=(10, 6))

# --- CO2 plot ---
ax1.plot(ages, mean_co2, color="tab:blue", label="Mean CO2 (ppm)")
ax1.fill_between(ages, lower_co2, upper_co2, color="tab:blue", alpha=0.2, label="CO2 95% CI")

# --- Climate forcing ---
ax3 = ax1.twinx()
ax3.spines["right"].set_position(("outward", 60))
ax3.set_ylabel("Climate Forcing (ΔF, W/m²)", color="tab:green")
ax3.tick_params(axis="y", labelcolor="tab:green")

ax3.plot(ages, climate_forcing_mean, color="tab:green", linestyle="--", label="Mean Radiative Forcing (ΔF)")
ax3.fill_between(ages, climate_forcing_lower, climate_forcing_upper, color="tab:green", alpha=0.2, label="ΔF 95% CI")

# --- Formatting ---
ax1.set_xlabel("Age (Ma)")
ax1.set_ylabel("CO2 (ppm)")
ax1.invert_xaxis()

ax1.legend(loc="upper left")
ax3.legend(loc="lower right")

plt.tight_layout()
plt.show()



# Load your Excel sheet
df = pd.read_excel("./data/Judd_GMST_cret.xlsx")

# Extract needed columns
ages_gmst = df["AverageAge"].values
mean_GMST = df["GMST_50"].values
lower_GMST = df["GMST_05"].values
upper_GMST = df["GMST_95"].values

co2_mean_Judd = df["CO2_50"].values
co2_lower_Judd = df["CO2_05"].values
co2_upper_Judd = df["CO2_95"].values

# Calculate error bars (distance from mean to bounds)
gmst_err = [mean_GMST - lower_GMST, upper_GMST - mean_GMST]
co2_err_Judd = [co2_mean_Judd - co2_lower_Judd, co2_upper_Judd - co2_mean_Judd]

# --- Plot Ages vs GMST ---
plt.figure(figsize=(10, 6))

# Shaded error band
plt.fill_between(ages_gmst, lower_GMST, upper_GMST, color="skyblue", alpha=0.4, label="GMST 5–95%")

# Median line
plt.plot(ages_gmst, mean_GMST, color="blue", linewidth=2, label="GMST median")

# Reverse x-axis (geological convention)
plt.gca().invert_xaxis()

# Labels and title
plt.xlabel("Age (Ma)", fontsize=12)
plt.ylabel("GMST (°C)", fontsize=12)
plt.title("GMST through time", fontsize=14)

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# --- Plot CO2 vs GMST ---
plt.figure(figsize=(10, 6))
plt.errorbar(co2_mean_Judd, mean_GMST,
             xerr=co2_err_Judd, yerr=gmst_err,
             fmt='o', color='b', ecolor='lightgray', elinewidth=2, capsize=3,
             label="CO₂ vs GMST")

plt.xlabel("CO₂ concentration (ppm)")
plt.ylabel("GMST (°C)")
plt.title("CO₂ vs GMST with 5–95% uncertainty")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# reps = 1000  

# GMST_MC_list = []  

# for segment_ages in [ages]:  # Wrap 'ages' into a list to match the existing structure of your code
#     segment_ages = np.array(segment_ages)  # Ensure it's a numpy array
#     GMST_MC = np.full((len(segment_ages), reps), np.nan)

#     for i in range(reps):
#         noise = np.random.normal(loc=0, scale=0.5, size=len(segment_ages))
#         for j, age in enumerate(segment_ages):
#             if 60 <= age < 69.085:
#                 GMST_MC[j, i] = -0.6712 * age + 70.876 + noise[j]
#             elif 69.085 <= age < 77.91:
#                 GMST_MC[j, i] = 0.4111 * age - 3.8953 + noise[j]
#             elif 77.91 <= age < 84.675:
#                 GMST_MC[j, i] = 0.4855 * age - 9.6895 + noise[j]
#             elif 84.675 <= age < 87.545:
#                 GMST_MC[j, i] = 0.2914 * age + 6.7486 + noise[j]
#             elif 87.545 <= age < 91.645:
#                 GMST_MC[j, i] = 0.807 * age - 38.398 + noise[j]
#             elif 91.645 <= age < 97.2:
#                 GMST_MC[j, i] = -0.2571 * age + 59.131 + noise[j]
#             elif 97.2 <= age <= 106.85:
#                 GMST_MC[j, i] = -0.8418 * age + 115.97 + noise[j]
#             elif 106.85 <= age < 117.3:
#                 GMST_MC[j, i] = 0.5733 * age - 35.246 + noise[j]
    
#     GMST_MC_list.append(GMST_MC)

# # Now combine the two segments vertically (time axis)
# GMST_MC_all = np.vstack(GMST_MC_list)

# # Calculate median and quantiles for the combined data
# median_GMST = np.nanmedian(GMST_MC_all, axis=1)
# er_GMST = np.full((len(median_GMST), 4), np.nan)
# for x in range(len(median_GMST)):
#     er_GMST[x, :] = np.nanquantile(GMST_MC_all[x, :], [0.025, 0.14, 0.86, 0.975])

# combined_ages = np.concatenate(preprocessing.equally_spaced_ages)

# # Extract the median GMST values and the corresponding ages for plotting
# mean_GMST = median_GMST
# mean_co2 = co2_df["Mean CO2"].values
# lower_co2 = co2_df["Lower 95% CI"].values
# upper_co2 = co2_df["Upper 95% CI"].values

# # Calculate the error for GMST using the quantiles (2.5% and 97.5% percentiles)
# lower_GMST = er_GMST[:, 0]
# upper_GMST = er_GMST[:, 3]




from scipy.interpolate import interp1d

# --- Interpolate GMST onto CO2 ages ---
f_mean_gmst = interp1d(df["AverageAge"].values, df["GMST_50"].values,
                       kind="linear", bounds_error=False, fill_value="extrapolate")
f_lower_gmst = interp1d(df["AverageAge"].values, df["GMST_05"].values,
                        kind="linear", bounds_error=False, fill_value="extrapolate")
f_upper_gmst = interp1d(df["AverageAge"].values, df["GMST_95"].values,
                        kind="linear", bounds_error=False, fill_value="extrapolate")

# Now evaluate on your GP CO2 ages
gmst_interp_mean = f_mean_gmst(ages)
gmst_interp_lower = f_lower_gmst(ages)
gmst_interp_upper = f_upper_gmst(ages)

# Errors
gmst_interp_err = [gmst_interp_mean - gmst_interp_lower,
                   gmst_interp_upper - gmst_interp_mean]





plt.figure(figsize=(10, 6))

plt.errorbar(mean_co2, gmst_interp_mean,
             xerr=[mean_co2 - lower_co2, upper_co2 - mean_co2],
             yerr=gmst_interp_err,
             fmt='o', color='b', markersize=6, elinewidth=2, capsize=3,
             label="CO₂ vs GMST (interpolated)")

plt.xlabel("CO₂ concentration (ppm)")
plt.ylabel("GMST (°C)")
plt.title("CO₂ vs GMST (ages aligned)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()








plt.figure(figsize=(10, 6))

# Scatter with error bars for forcing
plt.errorbar(climate_forcing_mean, gmst_interp_mean,
             xerr=climate_forcing_error,
             yerr=gmst_interp_err,
             fmt='o', color='b', label="Climate Forcing vs GMST",
             markersize=6, elinewidth=2, capsize=3)

# Linear regression
slope, intercept, r_value, p_value, std_err = linregress(climate_forcing_mean, gmst_interp_mean)
regression_line = slope * climate_forcing_mean + intercept
plt.plot(climate_forcing_mean, regression_line, color="r", linestyle="--", label="Regression Line")

# ESS from slope × ΔF (canonical forcing for CO₂ doubling ~3.87 W/m²)
ESS = slope * 3.87

plt.xlabel("Climate Forcing (ΔF)", fontsize=12)
plt.ylabel("GMST (°C)", fontsize=12)
plt.title("Climate Forcing vs GMST", fontsize=14)
plt.text(0.5, 0.9, f"ESS = {ESS:.2f}", transform=plt.gca().transAxes,
         fontsize=12, color='r', ha='center')

plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()












import numpy as np
import matplotlib.pyplot as plt

# --- York regression implementation ---
def york_regression(x, y, x_err, y_err, max_iter=50, tol=1e-15):
    """
    York regression (York et al. 2004) for linear fit with errors in both x and y.
    x, y: data arrays
    x_err, y_err: 1σ uncertainties (arrays of same length as x,y)
    Returns slope, intercept, slope_err, intercept_err
    """
    x = np.asarray(x)
    y = np.asarray(y)
    x_err = np.asarray(x_err)
    y_err = np.asarray(y_err)

    w_x = 1 / x_err**2
    w_y = 1 / y_err**2

    # initial slope guess from ordinary least squares
    b = np.polyfit(x, y, 1)[0]

    for _ in range(max_iter):
        w = (w_x * w_y) / (b**2 * w_y + w_x)
        x_bar = np.sum(w * x) / np.sum(w)
        y_bar = np.sum(w * y) / np.sum(w)
        U = x - x_bar
        V = y - y_bar
        beta = w * (U / w_y + b * V / w_x)
        b_new = np.sum(w * beta * V) / np.sum(w * beta * U)
        if np.abs(b - b_new) < tol:
            b = b_new
            break
        b = b_new

    a = y_bar - b * x_bar

    # uncertainties (York 2004)
    x_hat = x_bar + beta
    y_hat = y_bar + b * beta
    chi2 = np.sum(((y - (a + b * x))**2) / (y_err**2 + b**2 * x_err**2))
    N = len(x)
    sigma_b = np.sqrt(1 / np.sum(w * U * V))
    sigma_a = np.sqrt(1/np.sum(w) + x_bar**2 * sigma_b**2)

    return b, a, sigma_b, sigma_a, chi2, N

# --- Prepare the data ---
x = climate_forcing_mean
y = gmst_interp_mean
x_err = climate_forcing_error
y_err = np.mean(gmst_interp_err, axis=0)   # take average of asymmetric errors for York

# --- Run York regression ---
slope, intercept, slope_err, intercept_err, chi2, N = york_regression(x, y, x_err, y_err)

# Regression line
x_line = np.linspace(min(x), max(x), 200)
y_line = slope * x_line + intercept

# Climate sensitivity (ESS)
ESS = slope * 3.87
ESS_err = slope_err * 3.87

# --- Plot ---
plt.figure(figsize=(10, 6))

# Scatter with error bars
plt.errorbar(x, y, xerr=x_err, yerr=gmst_interp_err,
             fmt='o', color='tab:blue', ecolor='lightgray',
             elinewidth=1.5, capsize=2.5, label="Data")

# Regression line
plt.plot(x_line, y_line, color="tab:red", lw=2,
         label=f"York regression\nslope = {slope:.2f} ± {slope_err:.2f}\nESS = {ESS:.2f} ± {ESS_err:.2f} °C per doubling")

# Labels and style
plt.xlabel("Radiative Forcing ΔF (W m⁻²)", fontsize=13)
plt.ylabel("GMST (°C)", fontsize=13)
plt.title("Earth System Sensitivity from CO₂ Forcing", fontsize=15, pad=15)

plt.legend(frameon=True, loc="upper left")
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
