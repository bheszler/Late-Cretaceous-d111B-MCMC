from matplotlib import pyplot
from geochemistry_helpers import Sampling,GaussianProcess
from processStrontium import makeStrontiumGP
import numpy,pandas
import preprocessing,processCalciumMagnesium

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)

# markov_chain = Sampling.MarkovChain()
# for sample in markov_chain_original.samples:
#     if sample.dic_fraction<=0.0:
#         markov_chain = markov_chain.addSample(sample)

# d11B4_gp = GaussianProcess().setQueryLocations([preprocessing.interpolation_ages[0]],preprocessing.d11B_x)
d11B4_25_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.d11B_x)
dic_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.carbon_x)
d11Bsw_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.d11B_x)
pH_gp = GaussianProcess().constrain(preprocessing.pH_prior).setQueryLocations(preprocessing.interpolation_ages)    
co2_gp = GaussianProcess().constrain(preprocessing.co2_prior).setQueryLocations(preprocessing.interpolation_ages)
saturation_state_gp = GaussianProcess().setQueryLocations(preprocessing.interpolation_ages,preprocessing.saturation_state_x)

pH_paired = numpy.array(markov_chain.accumulate("pH_paired"))
pH_paired_mean = numpy.mean(pH_paired,axis=0)
pH_paired_standard_deviation = numpy.std(pH_paired,axis=0)

# d11B4_gp.fromMCMCSamples(d11B4_markov_chain.accumulate("d11B4"))
d11B4_25_gp.fromMCMCSamples(markov_chain.accumulate("d11B4"))
d11Bsw_gp.fromMCMCSamples(markov_chain.accumulate("d11Bsw"))
pH_gp.fromMCMCSamples(markov_chain.accumulate("pH"))
co2_gp.fromMCMCSamples(markov_chain.accumulate("co2"))
dic_gp.fromMCMCSamples(markov_chain.accumulate("dic"))
saturation_state_gp.fromMCMCSamples(markov_chain.accumulate("omega"))

# d18O = preprocessing.data["d18O"].to_numpy()
# temperature = 15.7 - 4.36*((d18O-(-1))) + 0.12*((d18O-(-1))**2)
# temperature_constraints = [Sampling.Distribution(preprocessing.temperature_x,"Gaussian",(temperature,0.1),location=location).normalise() for temperature,location in zip(temperature,preprocessing.data["age"].to_numpy(),strict=True)]
# temperature_gp,temperature_mean_gp = GaussianProcess().constrain(temperature_constraints).removeLocalMean(fraction=(10,2))
# temperature_gp = temperature_gp.setKernel("rbf",(1,5),specified_mean=0).query(preprocessing.interpolation_ages).addLocalMean(temperature_mean_gp)

assumed_temperature = 25.0
assumed_calcium = 10.0/1e3
assumed_magnesium = 50.0/1e3


# calcium_gp,magnesium_gp = processCalciumMagnesium.calculateCalciumMagnesium()
strontium_gp = makeStrontiumGP()

# Kb = Bunch({"KB":kgen.calc_K("KB",temp_c=temperature,calcium=calcium_gp.means[0][0],magnesium=magnesium_gp.means[0][0])})
Kb = Bunch({"KB":kgen.calc_K("KB",temp_c=assumed_temperature,calcium=assumed_calcium,magnesium=assumed_magnesium)})
pH_values = boron_isotopes.calculate_pH(Kb,20,preprocessing.data["d11B4"].to_numpy(),27.2)

# Kb_25 = Bunch({"KB":kgen.calc_K("KB",temp_c=25,calcium=calcium_gp.means[0][0],magnesium=magnesium_gp.means[0][0])})
Kb_25 = Bunch({"KB":kgen.calc_K("KB",temp_c=25,calcium=assumed_calcium,magnesium=assumed_magnesium)})
d11B4_at_25 = boron_isotopes.calculate_d11B4(pH_values,Kb_25,20,27.2)


figure_1,axes_1 = pyplot.subplots(nrows=7,sharex=True,figsize=(6,8))

# axes_1[0].scatter(preprocessing.interpolation_ages[0],d11B4_at_25,color="orange",alpha=0.5,edgecolors="black",marker="D",zorder=3)
axes_1[0].scatter(preprocessing.interpolation_ages[0],preprocessing.data["d11B4"].to_numpy(),color="green",alpha=0.3,edgecolors="black",marker="D",zorder=0)
d11B4_25_gp.plotMean(axis=axes_1[0],group=1,color="grey",zorder=2)
d11B4_25_gp.plotArea(axis=axes_1[0],group=1,color="blue",alpha=0.5,zorder=1,set_axes=False)

axes_1[0].set_ylim((6,18))
axes_1[0].set_ylabel("$\delta^{11}B_{4}$")



from matplotlib.patches import Polygon,Rectangle

strontium_gp.plotMean(color="black",axis=axes_1[1],zorder=2,group=-1)
strontium_gp.plotConstraints(color="#e98e42",axis=axes_1[1],fmt="o",zorder=1)
axes_1[1].set_ylabel("$^{87}/_{86}$Sr")

d11Bsw_gp.plotPcolor(axis=axes_1[2],invert_x=True,colourbar=False,map="Purples",mask=True,vmin=0.001,vmax=0.04)
axes_1[2].set_ylabel("$\delta^{11}B_{sw}$")
axes_1[2].set_ylim((30,40))

x = pH_gp.queries[-1][0].bin_midpoints
y = numpy.array([query.location for query in pH_gp.queries[-1]])
probabilities = numpy.transpose(numpy.array([query.probabilities for query in pH_gp.queries[-1]]))
probabilities = 5*(probabilities/numpy.max(probabilities))
probabilities[probabilities>1] = 1
probabilities[probabilities<0.01] = 0
cmap = pyplot.get_cmap('rainbow')

for x_index in range(len(x)-1):
    for y_index in range(len(y)-1):
        if probabilities[x_index,y_index]!=0:
            rect = Rectangle((y[y_index],x[x_index]), y[y_index+1]-y[y_index], x[x_index+1]-x[x_index], 
                            facecolor=cmap(255-int((x[x_index]-7.5)*(255/0.75))), alpha=probabilities[x_index,y_index], edgecolor='none')
            axes_1[3].add_patch(rect)


axes_1[3].set_ylabel("pH")
axes_1[3].set_ylim((7.0,8.1))

axes_1[3].errorbar(preprocessing.interpolation_ages[0],pH_paired_mean,yerr=pH_paired_standard_deviation*2,linestyle="none",color="red",alpha=0.5,marker="D",zorder=3)

axes_1[3].set_xlim((max(preprocessing.equally_spaced_ages),min(preprocessing.equally_spaced_ages)))

## DIC
dic_gp.plotArea(axis=axes_1[4],group=1,color="red",alpha=0.3)
dic_gp.plotMedian(axis=axes_1[4],group=1,color="red",zorder=2)

axes_1[4].set_ylabel("DIC")
axes_1[4].set_ylim((0,5000))

## Saturation state
saturation_state_gp.plotArea(axis=axes_1[5],group=1,color="#1dab4c",alpha=0.3)
saturation_state_gp.plotMedian(axis=axes_1[5],group=1,color="#1dab4c",zorder=2)

axes_1[5].set_ylabel("Saturation\n state")
axes_1[5].set_ylim((0,20))

co2_data = pandas.read_excel("./data/alkenone_co2.xlsx",usecols="A:C",names=["age","co2","reference"],header=0,sheet_name="Matlab")
#axes_1[6].scatter(co2_data["age"],co2_data["co2"],color="black",marker=".",zorder=3)

unique_references = co2_data["reference"].unique()
colors = pyplot.cm.tab10.colors  # Use a colormap for unique colors

for i, reference in enumerate(unique_references):
    subset = co2_data[co2_data["reference"] == reference]
    axes_1[6].scatter(subset["age"], subset["co2"], label=reference, color=colors[i % len(colors)], marker="o", zorder=3, s=7)


co2_gp.plotArea(axis=axes_1[6],group=1,color="blue",alpha=0.3)
co2_gp.plotMedian(axis=axes_1[6],group=1,color="blue",zorder=2)


axes_1[6].set_ylabel("CO$_2$")
axes_1[6].set_ylim((0,2000))

axes_1[-1].set_xlabel("Age (Ma)")
axes_1[-1].set_xlim((max(preprocessing.equally_spaced_ages),min(preprocessing.equally_spaced_ages)))

figure_1.savefig("./figures/plot_saturationstate_new_mixed_tex86temp_463_KPg_smoothing(0.1,5)_myCaconc2_DIC_1000-2500_edges1800-2300_pHinitial7.8_pHunc_tex86temp_AlCa120.png",dpi=600)

a = 5
print("End")