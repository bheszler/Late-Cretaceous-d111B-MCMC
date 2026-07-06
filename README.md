# Late Cretaceous Carbonate System Reconstruction

This repository contains the Python workflow used to reconstruct Late Cretaceous carbonate chemistry based on planktic foraminiferal boron isotope (δ11B) measurements.

The workflow combines:

- Gaussian Process to interpolate proxy records through time
- Monte Carlo sampling to propagate analytical and proxy uncertainties
- Markov Chain Monte Carlo (MCMC) sampling to estimate:
  - seawater boron isotopes (δ11Bsw)
  - seawater pH
  - dissolved inorganic carbon (DIC)
  - carbonate saturation state (Ωcalcite)
  - atmospheric CO₂
  - alkalinity

The carbonate system calculations are performed using **cbsyst**, while Gaussian Process interpolation and probabilistic sampling use the `geochemistry_helpers` package.

## Workflow

### 1. `preprocessing.py`

This script prepares all data and defines the probabilistic priors used throughout the reconstruction.

- imports raw boron isotopes, temperature, calcium, magnesium and strontium
- filters unsuitable samples
- defines uncertainty distributions
- constructs prior probability distributions
- defines interpolation grids
- prepares Gaussian Process inputs
- creates Monte Carlo samplers for all parameters

Running this script loads all datasets and creates the objects required.

### 2. `processpHUncertainties.py`

Calculates the propagated uncertainty in reconstructed pH arising from analytical uncertainty in δ11B measurements and TEX86 BAYSPAR temperatures.

For each boron isotope measurement the script:

It saves estimated pH uncertainty to

```
data/pH_uncertainties.csv
```
### 3. `processCalciumMagnesium.py`

This script constructs Gaussian Processes from back-calculated calcium and magnesium from literature (Zeebe and Tyrrell 2019).

- imports calcium and magnesium records and their associated uncertainties
- defines Gaussian uncertainty distributions for each
- fits Gaussian Process models to interpolate both ion concentrations through time
- returns Gaussian Processes that are used by `processBoronSaturationState.py` during carbonate system calculations

This script is called automatically by the main reconstruction workflow and does not need to be run separately.

### 4. `processBoronSaturationState.py`

This is the main calculation.

The script:

- imports Gaussian Process reconstructions of temperature, calcium, magnesium
- constructs Gaussian Process models for seawater pH, dissolved inorganic carbon (DIC), and seawater boron isotope composition (δ¹¹Bsw)
- combines these reconstructions with measured foraminiferal δ11B values to calculate the carbonate system using `cbsyst`
- generates an initial physically consistent solution that satisfies all constraints
- uses a Markov Chain Monte Carlo (MCMC) algorithm to iteratively sample the parameter space
- propagates uncertainties in proxy measurements, equilibrium fractionation, temperature, calcium, magnesium, and carbonate chemistry throughout the reconstruction
- stores the accepted parameter sets as a Markov chain

Final results are written to

```
data/markov_chain_saturationstate.json
```

## Input data

The workflow expects the following datasets inside the `data/` directory:

- `Table1_raw_data_input.xlsx`
- `calcium_combined_metrics.xlsx`
- `magnesium_combined_metrics.xlsx`

Additional files are generated automatically during execution.


## Required packages to run the code

- numpy
- pandas
- matplotlib
- cbsyst
- kgen
- geochemistry_helpers

## Running the workflow

Run the scripts in the following order:

```bash
python preprocessing.py
python processpHUncertainties.py
python processBoronSaturationState.py
```

The second script generates pH uncertainties required by the final MCMC reconstruction.


## Outputs

- pH_uncertainties
- markov_chain_saturationstate

## Plots

Use `plot_lines.py` to plot all the replicates run. 
Use `plot_lines_valid_omega.py` to filter for valid saturation states

Further plots can be generated in `CO2_pH_at_datapoints.ipynb` and `Figure_CO2_ESS.ipynb`

## Notes

The workflow is designed for Late Cretaceous planktic foraminiferal boron isotope records and accompanying proxy datasets. Many priors (e.g. DIC and pH) are based on cGENIE simulations and can be modified within `preprocessing.py` for alternative scenarios.

