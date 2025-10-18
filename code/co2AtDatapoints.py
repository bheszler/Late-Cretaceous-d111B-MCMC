import numpy,pandas,json
from geochemistry_helpers import Sampling,GaussianProcess

from cbsyst import boron_isotopes,Csys
from cbsyst.helpers import Bunch
import kgen

import preprocessing


markov_chain = Sampling.MarkovChain().fromJSON("./data/markov_chain_saturationstate.json").burn(10)
data = pandas.read_excel('./data/463_511_d11B.xlsx')

d11B_x = numpy.arange(-50,100,0.1)
d11B4_priors = [Sampling.Sampler(d11B_x,"Gaussian",(d11B4,d11B4_uncertainty*1),"Monte_Carlo",location=age).normalise() for age,d11B4,d11B4_uncertainty in zip(data["Age"].values,data["d11Bforam"].values,data["2sd"].values,strict=True)]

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
                            p_bar=pressures,
                            calcium=numpy.array(calciums[0])/1e3,
                            magnesium=numpy.array(magnesiums[0])/1e3))
    
    pHs = boron_isotopes.calculate_pH(ks,numpy.array(d11Bsws[0]),d11B4s,epsilons)
    if numpy.any(numpy.isnan(pHs)):
        continue
    csyss = Csys(pHtot=numpy.squeeze(pHs),DIC=numpy.array(dics[0]),T_in=numpy.array(temperatures[0]),T_out=numpy.array(temperatures[0]),Ca=numpy.array(calciums[0])/1e3,Mg=numpy.array(magnesiums[0])/1e3,unit="mol") 

    carbonate_systems.append(csyss)      




a = 5
