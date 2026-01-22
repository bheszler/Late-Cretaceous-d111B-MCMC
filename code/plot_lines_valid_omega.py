from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import numpy,pandas
import preprocessing,processCalciumMagnesium
import matplotlib as mpl
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import seaborn as sns
from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen
from matplotlib.patches import Polygon,Rectangle

markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)

# Filter samples based on saturation state constraints from cGENIE

saturation_state_constraints =  [
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=100).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=97.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=95).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=92.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=90).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=87.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=77.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=75).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=72.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=70).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=67.5).normalise(),
                             ]

samples_with_valid_saturation_states = []
for sample in markov_chain.samples: # Iterate through each sample in the Markov chain
    saturation_states = sample.omega # Extract saturation states from the sample
    saturation_states_at_cgenie_ages = saturation_states[1] # Extract saturation states at cGENIE ages assuming the second element is the relevant data
    
    saturation_state_probabilities = []
    for saturation_state, constraint in zip(saturation_states_at_cgenie_ages, saturation_state_constraints,strict=True): # Iterate through saturation states and their limits
        saturation_state_probability = constraint.getProbability([saturation_state]) # As these are 'Flat' distributions, the probability will either be 0 (outside the limits) or >0 (inside the limits)
        saturation_state_probabilities.append(saturation_state_probability)

    if all(numpy.array(saturation_state_probabilities)>0):
        samples_with_valid_saturation_states.append(sample)

# Create a new Markov chain with only samples that have valid saturation states
markov_chain_with_valid_saturation_states = Sampling.MarkovChain()
for sample in samples_with_valid_saturation_states:
    markov_chain_with_valid_saturation_states = markov_chain_with_valid_saturation_states.addSample(sample)


markov_chain = markov_chain_with_valid_saturation_states


d11B4_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages, preprocessing.d11B_x)
d11Bsw_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages, preprocessing.d11B_x)
pH_gp = GaussianProcess().constrain(preprocessing.pH_priors).setQueryLocations(preprocessing.interpolation_ages)    
dic_gp = GaussianProcess().constrain(preprocessing.dic_priors).setQueryLocations(preprocessing.interpolation_ages)
co2_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages, preprocessing.carbon_x)
saturation_state_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages, preprocessing.saturation_state_x)

d11B4_gp.fromMCMCSamples(markov_chain.accumulate("d11B4"))
d11Bsw_gp.fromMCMCSamples(markov_chain.accumulate("d11Bsw"))
pH_gp.fromMCMCSamples(markov_chain.accumulate("pH"))
co2_gp.fromMCMCSamples(markov_chain.accumulate("co2"))
dic_gp.fromMCMCSamples(markov_chain.accumulate("dic"))
saturation_state_gp.fromMCMCSamples(markov_chain.accumulate("omega"))




calcium_gp,magnesium_gp = processCalciumMagnesium.calculateCalciumMagnesium()
strontium_gp = makeStrontiumGP()


# Use Helvetica + 7-pt font

mpl.rcParams["font.family"] = "Helvetica"
mpl.rcParams["mathtext.fontset"] = "custom"
mpl.rcParams["mathtext.bf"] = "Helvetica:bold"
mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7
mpl.rcParams["figure.titlesize"] = 7


figure_1, axes_1 = pyplot.subplots(
    nrows=9,
    sharex=True,
    # figsize=(180/25.4, 215/25.4),  # 180 mm × 215 mm
    figsize=(88/25.4, 170/25.4),  # 88 mm × 170 mm
    constrained_layout=True,
    gridspec_kw={
        "height_ratios": [0.1, 0.1, 1, 1, 1, 1, 1, 1, 1]
    }
)

# Top colored epoch bar
ax_cret = axes_1[0]   # Epochs
ax_epochs = axes_1[1]  # Stages

# Full-width green bar
rect = Rectangle(
    (66.04, 0),       
    101 - 66.04,      
    1,
    facecolor="#c6e09b",
    alpha=0.9
)
ax_cret.add_patch(rect)

ax_cret.text(
    83, 0.5, "Late Cretaceous",
    ha="center", va="center",
    fontsize=7, weight="bold", color="black"
)

ax_cret.set_xlim(101, 65)
ax_cret.set_ylim(0, 1)
ax_cret.axis("off")

# Epochs
ax_top = ax_epochs
epochs_cret = [66.04, 72.1, 83.6, 86.3, 89.8, 93.9, 100.5, 101]
enames_cret = ["Maast", "Camp", "Sa", "Co", "Tur", "Cen", "Alb"]
cols_cret = ["#F3EFA0", "#E7E995" ,"#D8E28C", "#CCDD82", "#BED77A", "#B2D171", "#c1dda6"]
for i in range(len(epochs_cret) - 1):
    left = epochs_cret[i+1]
    right = epochs_cret[i]
    width = right - left
    rect = patches.Rectangle((left, 0), width, 1, facecolor=cols_cret[i], alpha=0.9)
    ax_top.add_patch(rect)
    mid = left + width / 2
    ax_top.text(mid, 0.5, enames_cret[i], ha='center', va='center', fontsize=7, weight='bold')
ax_top.set_xlim(101, 65)
ax_top.set_ylim(0, 1)
ax_top.axis('off')


# d11B4
palette = sns.color_palette("Blues", 3)
blue = palette[-1] 

# RdYlGn palette (11 colours, like Fig1)
colors_463 = mpl.colormaps.get_cmap("RdYlGn").resampled(11)

species_styles = {
    "Rugoglobigerina rugosa":              {"marker": "o", "color": colors_463(0)},  
    "Whitenella aprica":              {"marker": "s", "color": colors_463(1)},  
    "Contusotruncana fornicata":           {"marker": "D", "color": colors_463(2)},  
    "Contusotruncana contusa":             {"marker": "v", "color": colors_463(3)},  
    "Planoheterohelix globulosa":           {"marker": "^", "color": colors_463(4)},  
    "Thalmanninella sp.":  {"marker": "v", "color": colors_463(5)},  
    "Thalmanninella globotruncanoides":   {"marker": "o", "color": colors_463(6)},  
    "Paracostellagerina libyca":              {"marker": "s", "color": colors_463(7)},  
    "Planomalina buxtorfi":            {"marker": "D", "color": colors_463(8)},  
}

ax = axes_1[2]

for species, style in species_styles.items():

    mask = preprocessing.data["species"] == species

    ax.errorbar(
        preprocessing.interpolation_ages[0][mask],
        preprocessing.data.loc[mask, "d11B4"],
        yerr=preprocessing.data.loc[mask, "d11B_foram_uncertainty"],
        fmt=style["marker"],
        markersize=6,
        markerfacecolor=style["color"],
        markeredgecolor="dimgray",
        markeredgewidth=0.8,
        ecolor="#d3d3d3",
        elinewidth=0.8,
        capsize=2,
        alpha=0.9,
        zorder=2
    )

d11B4_gp.plotSamples(axis=axes_1[2],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
d11B4_gp.plotSamples(axis=axes_1[2],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
d11B4_gp.plotMedian(axis=axes_1[2],group=-1,color="orange",zorder=0)
d11B4_gp.plotArea(axis=axes_1[2],group=-1,color="#56B4E9",alpha=0.5,zorder=1,set_axes=False)
d11B4_gp.plotArea(axis=axes_1[2],group=-2,color="#56B4E9",alpha=0.5,zorder=1,set_axes=False)
d11B4_gp.plotMedian(axis=axes_1[2],group=-2,color="#56B4E9",zorder=0)

axes_1[2].set_ylim((17,9))
axes_1[2].set_ylabel("$\\delta^{11}B\:(‰)$")

## Strontium

# Optionally, plot the mean and constraints for the strontium Gaussian Process
# strontium_gp.plotConstraints(color="#e98e42",axis=axes_1[3],fmt="o",zorder=1)
# strontium_gp.plotMean(color="black",axis=axes_1[3],zorder=2,group=-1)
# strontium_gp.plotMean(color="black",axis=axes_1[3],zorder=2,group=-2)
# axes_1[1].set_ylabel("$^{87}/_{86}$Sr")

# Plot the foraminifera strontium data
# Load the strontium data
strontium_data = preprocessing.getData("strontium")
other_data = strontium_data[strontium_data["reference"] != "This Study"]

axes_1[3].scatter(
    other_data["age"],
    other_data["strontium"],
    facecolors="none",
    edgecolors="#A9A9A9",
    s=10,
    zorder=1,
)

this_study_data = strontium_data[strontium_data["reference"] == "This Study"]

for species, style in species_styles.items():

    mask = this_study_data["species"] == species

    axes_1[3].errorbar(
        this_study_data["age"][mask],
        this_study_data["strontium"][mask],
        fmt=style["marker"],
        markersize=6,
        markerfacecolor=style["color"],
        markeredgecolor="dimgray",
        markeredgewidth=0.8,
        elinewidth=0.8,
        capsize=2,
        alpha=0.9,
        zorder=2
    )

axes_1[3].set_ylabel("$^{87}Sr/^{86}$Sr")


## d11Bsw
d11Bsw_gp.plotSamples(axis=axes_1[4],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotMedian(axis=axes_1[4],group=-1,color="purple",alpha=0.3,zorder=1)
d11Bsw_gp.plotArea(axis=axes_1[4],group=-1,color="purple",alpha=0.3,zorder=1,set_axes=False)
d11Bsw_gp.plotSamples(axis=axes_1[4],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotMedian(axis=axes_1[4],group=-2,color="purple",alpha=0.3,zorder=1)
d11Bsw_gp.plotArea(axis=axes_1[4],group=-2,color="purple",alpha=0.3,zorder=1,set_axes=False)

axes_1[4].set_ylabel("$\\delta^{11}B_{sw}\:(‰)$")
axes_1[4].set_ylim((32,40))

## pH
pH_gp.plotConstraints(axis=axes_1[5],color="black",zorder=3)

pH_gp.plotArea(axis=axes_1[5],group=-1,color="blue",alpha=0.3,set_axes=False)
pH_gp.plotMedian(axis=axes_1[5],group=-1,color="blue",zorder=2)
pH_gp.plotSamples(axis=axes_1[5],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
pH_gp.plotArea(axis=axes_1[5],group=-2,color="blue",alpha=0.3,set_axes=False)
pH_gp.plotMedian(axis=axes_1[5],group=-2,color="blue",zorder=2)
pH_gp.plotSamples(axis=axes_1[5],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)

axes_1[5].set_ylabel("pH")
axes_1[5].set_ylim((7.0,8.1))

## DIC
dic_gp.plotConstraints(axis=axes_1[6],color="black",zorder=3)

dic_gp.plotArea(axis=axes_1[6],group=-1,color="red",alpha=0.3,set_axes=False)
dic_gp.plotSamples(axis=axes_1[6],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
dic_gp.plotMedian(axis=axes_1[6],group=-1,color="red",zorder=2)
dic_gp.plotArea(axis=axes_1[6],group=-2,color="red",alpha=0.3,set_axes=False)
dic_gp.plotSamples(axis=axes_1[6],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
dic_gp.plotMedian(axis=axes_1[6],group=-2,color="red",zorder=2)


axes_1[6].set_ylabel("DIC (µmol/kg)")
axes_1[6].set_ylim((1000,4000))

## Saturation state

locations = numpy.array([100, 97.5, 95, 92.5, 90, 87.5, 77.5, 75, 72.5, 70, 67.5, 65])

lowers = numpy.array([3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82])
uppers = numpy.array([9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95])


midpoints = (lowers + uppers) / 2
errors = numpy.vstack((midpoints - lowers, uppers - midpoints))

axes_1[7].errorbar(locations, midpoints, yerr=errors, fmt='none', color='black', 
                   capsize=5, elinewidth=1.5, markeredgewidth=1.5, zorder=3)


saturation_state_gp.plotArea(axis=axes_1[7],group=-1,color="#1dab4c",alpha=0.3,set_axes=False)
saturation_state_gp.plotSamples(axis=axes_1[7],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
saturation_state_gp.plotMedian(axis=axes_1[7],group=-1,color="#1dab4c",zorder=2)
saturation_state_gp.plotArea(axis=axes_1[7],group=-2,color="#1dab4c",alpha=0.3,set_axes=False)
saturation_state_gp.plotSamples(axis=axes_1[7],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
saturation_state_gp.plotMedian(axis=axes_1[7],group=-2,color="#1dab4c",zorder=2)

axes_1[7].set_ylabel("Saturation\n state")
axes_1[7].set_ylim((0,15))

## CO2

co2_gp.plotArea(axis=axes_1[8],group=-1,color="orange",alpha=0.3,set_axes=False)
co2_gp.plotSamples(axis=axes_1[8],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
co2_gp.plotMedian(axis=axes_1[8],group=-1,color="orange",zorder=2)
co2_gp.plotArea(axis=axes_1[8],group=-2,color="orange",alpha=0.3,set_axes=False)
co2_gp.plotSamples(axis=axes_1[8],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
co2_gp.plotMedian(axis=axes_1[8],group=-2,color="orange",zorder=2)



axes_1[8].set_ylabel("CO$_2$ (ppm)")
axes_1[8].set_ylim((0,3000))

axes_1[-1].set_xlim((101,65))
axes_1[-1].set_xlabel("Age (Ma, GTS2020)")

axes_1[2].text(-0.17, 1, "a)", weight='bold', transform=axes_1[2].transAxes)
axes_1[3].text(-0.17, 1, "b)", weight='bold', transform=axes_1[3].transAxes)
axes_1[4].text(-0.17, 1, "c)", weight='bold', transform=axes_1[4].transAxes)
axes_1[5].text(-0.17, 1, "d)", weight='bold', transform=axes_1[5].transAxes)
axes_1[6].text(-0.17, 1, "e)", weight='bold', transform=axes_1[6].transAxes)
axes_1[7].text(-0.17, 1, "f)", weight='bold', transform=axes_1[7].transAxes)
axes_1[8].text(-0.17, 1, "g)", weight='bold', transform=axes_1[8].transAxes)

for ax in axes_1:
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

figure_1.subplots_adjust(left=0.15)
for ax in axes_1:
    ax.yaxis.set_label_coords(-0.17, 0.5)

# # Calculation of CO2 for samples from d11Bforam at Site 463
# # Recalculating CO2 from d11B from d11Bsw and DIC at datapoints

d11B_x = numpy.arange(-50,100,0.1)
d11B4_priors = [Sampling.Sampler(d11B_x,"Gaussian",(d11B4,d11B4_uncertainty),"Monte_Carlo",location=age).normalise() for age,d11B4,d11B4_uncertainty in zip(preprocessing.interpolation_ages[0],preprocessing.data["d11B_foram"].values,preprocessing.data["d11B_foram_uncertainty"].values,strict=True)]

carbonate_systems = []
for sample in markov_chain.samples:
    d11B4s = numpy.array([d11B4_prior.getSamples(1).samples[0] for d11B4_prior in preprocessing.d11B4_priors])
    d11Bsws = sample.d11Bsw
    dics = sample.dic

    temperatures = sample.temperature
    pressures = 0
    calciums = sample.calcium
    magnesiums = sample.magnesium
    epsilons = sample.epsilon

    ks = Bunch(kgen.calc_Ks(temp_c=numpy.array(temperatures[0]),
                            calcium=numpy.array(calciums[0])/1e3,
                            magnesium=numpy.array(magnesiums[0])/1e3))
    
    pHs = boron_isotopes.calculate_pH(ks,numpy.array(d11Bsws[0]),d11B4s,epsilons)
    if numpy.any(numpy.isnan(pHs)):
        continue
    csyss = Csys(pHtot=numpy.squeeze(pHs),DIC=numpy.array(dics[0]),T_in=numpy.array(temperatures[0]),T_out=numpy.array(temperatures[0]),Ca=numpy.array(calciums[0])/1e3,Mg=numpy.array(magnesiums[0])/1e3,unit="mol") 

    carbonate_systems.append(csyss)      


a = 5

ages = preprocessing.interpolation_ages[0]

CO2_array = numpy.array([csyss.pCO2 for csyss in carbonate_systems]) 

# Calculate median and std across samples
median_co2 = numpy.median(CO2_array, axis=0)
std_CO2 = numpy.std(CO2_array, axis=0)

# Calculate lower and upper percentiles
lower_co2 = numpy.percentile(CO2_array, 2.5, axis=0)
upper_co2 = numpy.percentile(CO2_array, 97.5, axis=0)

# Sort by age
sorted_indices = numpy.argsort(ages)
ages_sorted = ages[sorted_indices]
median_CO2_sorted = median_co2[sorted_indices]
std_CO2_sorted = std_CO2[sorted_indices]
lower_co2_sorted = lower_co2[sorted_indices]
upper_co2_sorted = upper_co2[sorted_indices]

error_co2 = [median_CO2_sorted - lower_co2_sorted, upper_co2_sorted - median_CO2_sorted]

# Create DataFrame for CO2 results
co2_df = pandas.DataFrame({
    "Age (Ma)": ages_sorted,
    "Median CO2": median_CO2_sorted,
    "Lower 95% CI": lower_co2_sorted,
    "Upper 95% CI": upper_co2_sorted,
    "Std CO2": std_CO2_sorted
})

# Adding CO2 points
axes_1[8].errorbar(ages_sorted, median_CO2_sorted, 
             yerr=error_co2,
                fmt='o', markerfacecolor='forestgreen', markeredgecolor = 'grey', label="CO2 Concentration", 
            markersize=6, ecolor = 'lightgrey',linestyle="none", elinewidth=0.8, capsize=2, alpha = 0.8, zorder = 4)


figure_1.savefig("./figures/Fig3_10000reps_rbf(0.1,2)_1111reps.pdf", format='pdf', dpi=450)

a = 5
print("End")