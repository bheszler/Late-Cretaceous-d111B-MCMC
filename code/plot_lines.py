from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import numpy,pandas
import preprocessing,processCalciumMagnesium

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

co2_data = pandas.read_excel("./data/alkenone_co2.xlsx",usecols="A:C",names=["age","co2","reference"],header=0,sheet_name="Matlab")
co2_data = co2_data[co2_data["reference"] != "Witkowski et al. 2018"]

markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)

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


figure_1,axes_1 = pyplot.subplots(nrows=7,sharex=True,figsize=(6,8))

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
axes_1[0].set_ylabel("$\\delta^{11}B_{4}$")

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
axes_1[1].set_ylabel("$^{87}/_{86}$Sr")
axes_1[1].legend(
    loc="lower right",  
    fontsize="x-small",  
    frameon=False       
)

# d11Bsw
d11Bsw_gp.plotSamples(axis=axes_1[2],group=-1,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotArea(axis=axes_1[2],group=-1,color="purple",alpha=0.3,zorder=1,set_axes=False)
d11Bsw_gp.plotSamples(axis=axes_1[2],group=-2,zorder=0, color="#d3d3d3", linewidth=0.2)
d11Bsw_gp.plotArea(axis=axes_1[2],group=-2,color="purple",alpha=0.3,zorder=1,set_axes=False)

axes_1[2].set_ylabel("$\\delta^{11}B_{sw}$")
axes_1[2].set_ylim((34,40))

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

axes_1[4].set_ylabel("DIC")
axes_1[4].set_ylim((1000,4000))

## Saturation state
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

axes_1[6].set_ylabel("CO$_2$")
axes_1[6].set_ylim((0,3000))

axes_1[-1].set_xlim((101,65))
axes_1[-1].set_xlabel("Age (Ma)")

figure_1.savefig("./figures/newCa_10000_updated_age_model_new_climsens_constraints_omega_unfiltered_1111reps_kernel(1,20)_smooth_DICtiepoint_final_agemodel.png",dpi=600)

a = 5
print("End")