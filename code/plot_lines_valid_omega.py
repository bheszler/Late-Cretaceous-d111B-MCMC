from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import numpy,pandas
import preprocessing,processCalciumMagnesium
import matplotlib as mpl

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

co2_data = pandas.read_excel("./data/alkenone_co2.xlsx",usecols="A:C",names=["age","co2","reference"],header=0,sheet_name="Matlab")
co2_data = co2_data[co2_data["reference"] != "Witkowski et al. 2018"]

markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)


# Using the individual (closest in age) from cgGENIE, had to change 97.5 Ma to max omega max 9.7 to get working runs, also had to lower min omega for ages 77.5, 72.5 by 1 and 67.5 by 2##########
# saturation_state_constraints =  [
                                
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.95,8.46),"Monte_Carlo",location=100.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.95,9.7),"Monte_Carlo",location=97.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.06,8.72),"Monte_Carlo",location=92.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.81,8.73),"Monte_Carlo",location=87.5).normalise(),
#                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.0,9.2),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.1,9.94),"Monte_Carlo",location=77.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.46,9.81),"Monte_Carlo",location=72.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.1,9.92),"Monte_Carlo",location=67.5).normalise(),
#                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(2.1,9.9),"Monte_Carlo",location=62.5).normalise()
#                             ]

########## Using the 5 Myr binning approach, and for 67.5, 72.5, 77.5 had to lower the lower limit of omega by 1 to find working runs##########
# saturation_state_constraints =  [
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.06,8.46),"Monte_Carlo",location=100.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.16,8.7),"Monte_Carlo",location=97.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.86,9.58),"Monte_Carlo",location=92.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(4.33,8.82),"Monte_Carlo",location=87.5).normalise(),
#                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.0,9.2),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.1,8.98),"Monte_Carlo",location=77.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.56,8.88),"Monte_Carlo",location=72.5).normalise(),
#                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.1,8.88),"Monte_Carlo",location=67.5).normalise(),
#                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(2.1,9.9),"Monte_Carlo",location=62.5).normalise()
#                             ]

######## Using the min and max of omega for the whole time interval##########
saturation_state_constraints =  [
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=100.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=97.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=92.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=87.5).normalise(),
                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(5.0,9.2),"Monte_Carlo",location=82.5).normalise(), # Is in the data gap
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=77.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=72.5).normalise(),
                                 Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(3.82,9.92),"Monte_Carlo",location=67.5).normalise(),
                                 # Sampling.Sampler(preprocessing.saturation_state_x,"Flat",(2.1,9.9),"Monte_Carlo",location=62.5).normalise()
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


# --------------------------
# Use Helvetica + 7-pt font
# --------------------------
mpl.rcParams["font.family"] = "Helvetica"
mpl.rcParams["mathtext.fontset"] = "custom"
mpl.rcParams["mathtext.bf"] = "Helvetica:bold"
mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7
mpl.rcParams["figure.titlesize"] = 7

# If Helvetica isn't installed, fallback to Arial:
mpl.rcParams["font.sans-serif"] = ["Helvetica", "Arial"]

# figure_1,axes_1 = pyplot.subplots(nrows=7,sharex=True,figsize=(6,8))
figure_1, axes_1 = pyplot.subplots(
    nrows=7,
    sharex=True,
    # figsize=(180/25.4, 215/25.4),  # 180 mm × 215 mm
    figsize=(88/25.4, 170/25.4),  # 88 mm × 170 mm
    constrained_layout=True
)

# d11B4
# axes_1[0].scatter(preprocessing.interpolation_ages[0],preprocessing.data["d11B4"].to_numpy(),color="green",alpha=0.3,edgecolors="black",marker="D",zorder=1)
axes_1[0].errorbar(
    preprocessing.interpolation_ages[0],  
    preprocessing.data["d11B4"].to_numpy(),  
    yerr=preprocessing.data["d11B_foram_uncertainty"].to_numpy(), 
    fmt="D",  
    color="green",  
    alpha=0.3,  
    ecolor="black",  
    elinewidth=0.8,  
    capsize=2,  
    zorder=1
)

d11B4_gp.plotSamples(axis=axes_1[0],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
d11B4_gp.plotSamples(axis=axes_1[0],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
d11B4_gp.plotArea(axis=axes_1[0],group=-1,color="blue",alpha=0.5,zorder=1,set_axes=False)
d11B4_gp.plotArea(axis=axes_1[0],group=-2,color="blue",alpha=0.5,zorder=1,set_axes=False)

axes_1[0].set_ylim((9,17))
axes_1[0].set_ylabel("$\\delta^{11}B (‰)$")

# Strontium
# strontium_gp.plotConstraints(color="#e98e42",axis=axes_1[1],fmt="o",zorder=1)
# strontium_gp.plotMean(color="black",axis=axes_1[1],zorder=2,group=-1)
# strontium_gp.plotMean(color="black",axis=axes_1[1],zorder=2,group=-2)
# axes_1[1].set_ylabel("$^{87}/_{86}$Sr")

from matplotlib.patches import Polygon,Rectangle

# Plot the mean and constraints for the strontium Gaussian Process
# strontium_gp.plotMean(color="black", axis=axes_1[1], zorder=2, group=-1)
# strontium_gp.plotMean(color="black", axis=axes_1[1], zorder=2, group=-2)
strontium_gp.plotConstraints(color="#e98e42", axis=axes_1[1], fmt="o", zorder=1)

# Load the strontium data
strontium_data = preprocessing.getData("strontium")

# Filter the data to include only rows where "reference" is "This Study"
this_study_data = strontium_data[strontium_data["reference"] == "This Study"]

# Plot the points where "reference" is "This Study"
axes_1[1].scatter(
    this_study_data["age"],
    this_study_data["strontium"],
    label="This Study",
    color="darkred",
    marker="D",
    zorder=3,
    s=30
)

# Add labels and legend
axes_1[1].set_ylabel("$^{87}Sr/^{86}$Sr")
axes_1[1].legend(
    loc="lower right",  
    frameon=False       
)

# d11Bsw
d11Bsw_gp.plotSamples(axis=axes_1[2],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotArea(axis=axes_1[2],group=-1,color="purple",alpha=0.3,zorder=1,set_axes=False)
d11Bsw_gp.plotSamples(axis=axes_1[2],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotArea(axis=axes_1[2],group=-2,color="purple",alpha=0.3,zorder=1,set_axes=False)

axes_1[2].set_ylabel("$\\delta^{11}B_{sw} (‰)$")
axes_1[2].set_ylim((32,40))

# pH
pH_gp.plotConstraints(axis=axes_1[3],color="black",zorder=1)

pH_gp.plotArea(axis=axes_1[3],group=-1,color="orange",alpha=0.3,set_axes=False)
pH_gp.plotSamples(axis=axes_1[3],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
pH_gp.plotArea(axis=axes_1[3],group=-2,color="orange",alpha=0.3,set_axes=False)
pH_gp.plotSamples(axis=axes_1[3],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)

axes_1[3].set_ylabel("pH")
axes_1[3].set_ylim((7.0,8.1))

## DIC
dic_gp.plotConstraints(axis=axes_1[4],color="black",zorder=1)

dic_gp.plotArea(axis=axes_1[4],group=-1,color="red",alpha=0.3,set_axes=False)
dic_gp.plotSamples(axis=axes_1[4],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
dic_gp.plotArea(axis=axes_1[4],group=-2,color="red",alpha=0.3,set_axes=False)
dic_gp.plotSamples(axis=axes_1[4],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)

axes_1[4].set_ylabel("DIC (µmol/kg)")
axes_1[4].set_ylim((1000,4000))

## Saturation state
locations = numpy.array([100.5, 97.5, 92.5, 87.5, 77.5, 72.5, 67.5])

# Lower and upper bounds
# Using the individual (closest in age) cGENIE values
#lowers = numpy.array([4.16, 5.54, 5.5, 5.1, 5.92, 5.1])
#uppers = numpy.array([8.7, 9.58, 8.44, 8.98, 8.77, 8.88])

# Using the 5myr bins
# lowers = numpy.array([4.06, 4.16, 4.86, 4.33, 5.1, 5.56, 5.1])
# uppers = numpy.array([8.46, 8.7, 9.58, 8.82, 8.98, 8.88, 8.88])

# Using the min and max of omega for the whole time interval
lowers = numpy.array([3.82, 3.82, 3.82, 3.82, 3.82, 3.82, 3.82,])
uppers = numpy.array([9.95, 9.95, 9.95, 9.95, 9.95, 9.95, 9.95])

# Calculate midpoints and error distances
midpoints = (lowers + uppers) / 2
errors = numpy.vstack((midpoints - lowers, uppers - midpoints))  # symmetric error bars

# Plot vertical error bars
axes_1[5].errorbar(locations, midpoints, yerr=errors, fmt='none', color='black', 
                   capsize=5, elinewidth=1.5, markeredgewidth=1.5, zorder=3)

saturation_state_gp.plotArea(axis=axes_1[5],group=-1,color="#1dab4c",alpha=0.3,set_axes=False)
saturation_state_gp.plotSamples(axis=axes_1[5],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
saturation_state_gp.plotArea(axis=axes_1[5],group=-2,color="#1dab4c",alpha=0.3,set_axes=False)
saturation_state_gp.plotSamples(axis=axes_1[5],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)

axes_1[5].set_ylabel("Saturation\n state")
axes_1[5].set_ylim((0,15))

# CO2
unique_references = co2_data["reference"].unique()
colors = pyplot.cm.tab10.colors

for i, reference in enumerate(unique_references):
    subset = co2_data[co2_data["reference"] == reference]
    axes_1[6].scatter(subset["age"], subset["co2"], label=reference, color=colors[i % len(colors)], marker="o", zorder=3, s=7)


co2_gp.plotArea(axis=axes_1[6],group=-1,color="blue",alpha=0.3,set_axes=False)
co2_gp.plotSamples(axis=axes_1[6],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
co2_gp.plotArea(axis=axes_1[6],group=-2,color="blue",alpha=0.3,set_axes=False)
co2_gp.plotSamples(axis=axes_1[6],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)

axes_1[6].legend(
    loc="upper right",
    frameon=False
)

axes_1[6].set_ylabel("CO$_2$ (ppm)")
axes_1[6].set_ylim((0,3000))

axes_1[-1].set_xlim((101,65))
axes_1[-1].set_xlabel("Age (Ma, GTS2020)")

axes_1[0].text(-0.17, 1, "a)", transform=axes_1[0].transAxes)
axes_1[1].text(-0.17, 1, "b)", transform=axes_1[1].transAxes)
axes_1[2].text(-0.17, 1, "c)", transform=axes_1[2].transAxes)
axes_1[3].text(-0.17, 1, "d)", transform=axes_1[3].transAxes)
axes_1[4].text(-0.17, 1, "e)", transform=axes_1[4].transAxes)
axes_1[5].text(-0.17, 1, "f)", transform=axes_1[5].transAxes)
axes_1[6].text(-0.17, 1, "g)", transform=axes_1[6].transAxes)

for ax in axes_1:
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

figure_1.subplots_adjust(left=0.15)
for ax in axes_1:
    ax.yaxis.set_label_coords(-0.17, 0.5)
    # ax.yaxis.set_label_coords(-0.07, 0.5)
figure_1.savefig("./figures/Fig3_88x170.pdf", format='pdf', dpi=450)

a = 5
print("End")