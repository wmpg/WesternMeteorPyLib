# DynestyMetSim

**DynestyMetSim** is a tool designed to automate fitting of the erosion model given in MetSimErosion to observational meteor data, namely meteor light curves and dynamics.

## Table of Contents
- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
  - [Step by Step: from a Manual Fit to the Uncertainties](#step-by-step-from-a-manual-fit-to-the-uncertainties)
  - [Runs Started in the MetSim GUI](#runs-started-in-the-metsim-gui)
  - [Quick Fit](#quick-fit)
  - [Basic Command](#basic-command)
  - [Monitoring Progress](#monitoring-progress)
  - [Resuming Runs](#resuming-runs)
  - [Choosing the Sampler](#choosing-the-sampler)
- [How the Simulation is Compared with the Observations](#how-the-simulation-is-compared-with-the-observations)
- [Configuration](#configuration)
  - [The Prior File](#the-prior-file)
  - [The Camera File](#the-camera-file)
  - [The Light Curve File](#the-light-curve-file)
  - [USG/CNEOS Fireballs](#usgcneos-fireballs)
  - [Starting from a Manual Fit](#starting-from-a-manual-fit)
  - [The Wake](#the-wake)
  - [Relative Noise of the Light Curve](#relative-noise-of-the-light-curve)
  - [Drag Coefficient](#drag-coefficient)
  - [Recovered Mass and Calibration Error](#recovered-mass-and-calibration-error)
  - [Advanced Configuration](#advanced-configuration)
- [Output Description](#output-description)
- [Programmatic Data Access](#programmatic-data-access)

---

## Overview

The tool searches a specified input directory for `.pickle` data files. If multiple matching pickle files are found for the same input folder or any other subfolders, unite all the data together in a single dataset and run nested sampling (with nautilus https://nautilus-sampler.readthedocs.io, or dynesty https://dynesty.readthedocs.io/en/v3.0.0/), each event found in the input directory is one by one process and saved in a separate folder.

**Key Features:**
* **Automated Data Fusion:** Combines .pickle trajectory data automatically based on timestamps.
* **Robust Execution:** Designed as a "run and forget" tool. If a run fails, it logs the error and proceeds to the next solution without halting (the log file will be called log_error_ ).
* **Resume Capability:** If interrupted, the code can resume from the existing `_nautilus.h5` or `.dynesty` file without overwriting previous progress. Note: .dynesty files can be finicky and may fail to load if they were created on a different machine or under a slightly different conda environment.
* **MetSim Compatibility:** Supports MetSim JSON data as inputs for model validation if specified as input, the code will introduce noise (if requested) to test how the posteriory distribution is affectd by noise.
* **LogL for Metsim json files :** The code computes the logL likelihood for the json files in the MetSim format found in the input directory, initially with the first guess of lag and luminoisty noise and later when the simulations are done recomputs them again with the best guess of the noise found.

---

## Code Structure

| Module | Content |
|---|---|
| `DynestyMetSim.py` | Command line, input and output folders, sampler run |
| `Observations.py` | Light curve and lag of the meteor, noise estimates, initial mass |
| `Wake.py` | Measured wake profiles and their comparison with the simulated wake |
| `Cameras.py` | `.camera` files, which choose the stations and their settings |
| `Priors.py` | `.prior` and `.extraprior` files, prior transform |
| `FitPriors.py` | Prior files made from a manual MetSim fit |
| `FitProblem.py` | Observations, priors and start values of a fit made from the MetSim GUI |
| `QuickFit.py` | [Quick fit](#quick-fit), which improves a manual fit without the nested sampling |
| `FitRun.py` | [Runs started in the MetSim GUI](#runs-started-in-the-metsim-gui): their folders, state and results |
| `Likelihood.py` | MetSim run with the sampled parameters, comparison with the observations |
| `Nautilus.py` | Run and results of the nautilus sampler |
| `FitProgress.py` | Ranges of the parameters during a run with nautilus, and the time left |
| `Results.py` | Results restored from the backup file |
| `Plots.py` | Plots and tables of the results |

All functions can also be imported from `DynestyMetSim.py`.

---

## System Requirements

* **Operating System:** **Linux is strongly recommended**.
    * *Note:* Running on Windows is possible but discouraged, as the process may hang or freeze during long simulations.
* **Hardware:** These simulations are computationally intensive.
    * With nautilus, synthetic faint meteors with one erosion fragment took a bit more than an hour on one core if they were easy to fit, and 7 hours or more if not. More cores make it faster.
    * Simulations of fireballs with many fragments are slower. Fit only some of the parameters first (`--fit_params`). With 9 parameters and 13 fragmentation entries, a fit with nautilus took 3 hours on 7 cores.
    * With dynesty: typically **1 to 2 days** on 96 cores per meteor, and up to **6 days** for bright fireballs or bad data.

## installation--setup

Install nautilus and dynesty in the wmpl conda environment. Nautilus is the default sampler, and dynesty is always needed, as its functions are used for the plots.
```text
pip install nautilus-sampler h5py dynesty
```
specific error with dynsty installation please check : https://dynesty.readthedocs.io/en/v3.0.0/index.html

WMPL works without these packages, they are only needed for these fits. If only dynesty is installed, use `--sampler dynesty`.

---

## Usage

### Step by Step: from a Manual Fit to the Uncertainties
1. Fit the meteor by hand in the MetSim GUI until the simulation is close to the observations, and save the fit (see [the guide of the GUI](../Docs/MetSimGUI.md)). Without a manual fit, start from one of the prior files in `wmpl/Dynesty/priors` with `--prior`.
   A rough manual fit is enough if you improve it with a [quick fit](#quick-fit), e.g. in the fit window of the GUI.
2. Check that everything is loaded correctly, without starting the fit:
    ```
    python -m wmpl.Dynesty.DynestyMetSim event_trajectory.pickle --output_dir results --metsim_json event_sim_fit.json --lc light_curve.csv -plot
    ```
    Look at the `_LumLag_plot.png` in the output folder. Leave out `--lc` if the light curve is in the trajectory file.
3. Fit a few parameters first, with fewer live points. This shows if the manual fit is a good start:
    ```
    python -m wmpl.Dynesty.DynestyMetSim event_trajectory.pickle --output_dir results --metsim_json event_sim_fit.json --lc light_curve.csv --fit_params m_init,v_init,sigma --nlive 400
    ```
    The start of the output compares the manual fit with the observations. Stop if it warns that they do not match.
4. Start a new run (`-new`) with more parameters, or without `--fit_params` to fit all of them, and without `--nlive` for the final results.
5. Look at the results in the `_results` folder. In `_correlation_plot.png`, a parameter whose distribution fills its whole range is not constrained by the observations, and one which piles up at the edge needs a wider range. Compare the best fit in `fit_plots` with the observations before you trust any uncertainty.

Which options are needed depends on the observations:

| Observations | Options |
| :--- | :--- |
| Faint meteor with EMCCD or CAMO | none, the stations are chosen by their names |
| Other cameras, or a choice of stations | [`--camera`](#the-camera-file) |
| Fireball with a separate light curve | [`--lc`](#the-light-curve-file) |
| Fireball seen by US government sensors (CNEOS) | [`--usg`](#usgcneos-fireballs) with a manual fit or a prior file |
| Fireball with a manual fit | [`--metsim_json`](#starting-from-a-manual-fit), [`--rel_noise`](#relative-noise-of-the-light-curve), and `--fit_params` if it has many fragments |
| CAMO meteor with a measured wake | none if the wake files are in the folder of the pickle file or its subfolders, otherwise [`--wake`](#the-wake) |
| Meteorite fall, or a light curve with an uncertain calibration | [`--final_mass`, `--mag_offset`](#recovered-mass-and-calibration-error) |
| Light curve or lag which cannot be trusted | `--fit_data lag` or `--fit_data lum` |

The easiest way for a meteor which was fitted in the MetSim GUI is to start the run there, see [Runs Started in the MetSim GUI](#runs-started-in-the-metsim-gui).

### Runs Started in the MetSim GUI
The [fit window of the MetSim GUI](../Docs/MetSimGUI.md#fitting-in-the-fit-window) leads in four steps from the choice of the data and the priors to the result. It shows how the ranges of the parameters become narrower during the run, and the time which is left. No prior file is needed. The run is a separate process of this program with the option `--fit_problem`:

```
python -m wmpl.Dynesty.DynestyMetSim event_nautilus_1/event_fit_problem.json --fit_problem --cores 8 --nlive 2000
```

The `_fit_problem.json` file is written by the GUI. It has the observed points, the priors and all settings of the simulation, so the run is the same on every computer. Only `--output_dir`, `--cores`, `--nlive`, `-new`, `-plot` and `-NoBackup` can be used with it. The same command resumes a run, and the run stops and saves its checkpoint if there is a file `run.stop` in its folder. At the start it is checked that the log-likelihood of the manual fit is the same as in the GUI.

These runs write their state to `run_status.json`, and the best solution and the ranges of the parameters so far to `run_history.json`, at most every 10 seconds. This takes at most 0.3% of the time of the run, and does not change its samples. [What the ranges mean and how good the time left is](../Docs/MetSimGUI.md#step-4-the-fit) is explained in the guide of the GUI.

The bands in the plots of these runs are made from 2000 samples, which are drawn in proportion to their weights, while the tables use all samples.

### Quick Fit
The quick fit improves a manual fit saved by the MetSim GUI in seconds to a few minutes. It finds the most likely values of the parameters you choose, e.g. the mass and the speed, or one fragment while everything else stays fixed. It gives **no uncertainties**, so it does not replace the nested sampling, but it saves the work of the last small changes by hand and gives the nested sampling a good start. It needs neither nautilus nor dynesty.

The easiest way to use it is the button `Improve the start` in the [fit window of the MetSim GUI](../Docs/MetSimGUI.md#improving-the-start-in-seconds), where you tick the parameters and see the result in the plots before you accept it. It can also be run on a saved fit:

```
python -m wmpl.Dynesty.QuickFit event_trajectory.pickle --metsim_json event_sim_fit.json --lc light_curve.csv --fit_params m_init,v_init,EF0
```

The improved fit is saved next to the manual one as `event_sim_fit_quick.json`, or with the next free number. No existing file is ever replaced, and nothing is saved if no better values were found. Open the new file in the GUI with `--load`, or give it to the nested sampling with `--metsim_json`.

![Quick fit of a simulated fireball](../Docs/figures/Dynesty_quick_fit.png)

*A simulated fireball seen by three stations, with a noise of 0.1 mag and 32 m. The mass, the speed and the height, mass and erosion coefficient of its four fragmentation entries are wrong in the manual fit. The quick fit of these 13 parameters took 223 simulations and reduced the RMS from 0.34 to 0.10 mag and from 155 to 30 m. In the right panel the points of the quick fit have the colors of the stations.*

A table compares the manual and the improved fit. The speed and the zenith angle are relative to the ground, as in the GUI, and all values have the units of the JSON file:

```
Parameter                          Before        After       Lowest      Highest
v_init                            25291.8      25531.3      23791.8      26791.8
m_init                           0.488222     0.492165    0.0976444      2.44111
height_EF0                        65539.2      65503.6      64496.6      68539.2
mass_percent_EF0                  21.4667      26.6189      10.7334      42.9334
erosion_coeff_EF0             1.24176e-06  5.05953e-07  1.24176e-07  1.24176e-05
height_EF1                        63453.9      63233.9      60453.9      64496.6
mass_percent_EF1                  25.3833      28.0684      12.6917      50.7667
erosion_coeff_EF1             1.13839e-07  8.82746e-08  1.13839e-08  1.13839e-06
height_F0                           55116      54661.2      53736.1        58116
mass_percent_F0                   4.59307        7.205      2.29654      9.18614
height_EF2                        52356.3      51860.8      49356.3      53736.1
mass_percent_EF2                  26.7387       18.148      13.3694      53.4774
erosion_coeff_EF2             1.14965e-07  7.39502e-08  1.14965e-08  1.14965e-06

RMS of the light curve (mag)       0.3402      0.09584
RMS of the lag (m)                  155.4        30.13
Log-likelihood                    -4761.5      -3994.8
```

| Flag | Description |
| :--- | :--- |
| `--fit_params` | Fitted parameters or fragmentation entries, separated by commas, with the same names and ranges as [for the nested sampling](#starting-from-a-manual-fit). |
| `--output_dir` | Folder of the improved fit, by default the one of the manual fit. |
| `--lc`, `--ecsv`, `--met` | Additional observations, as in the MetSim GUI. Give the same ones as for the manual fit. |
| `--fit_data` | `lum`, `lag` or both (the default). |
| `--height_window` | Lowest and highest height of the fitted points (km). |
| `--fps` | Frames per second of the stations, e.g. `XX0001:30`. The simulated light is averaged over the frames. By default the rate is computed from the times of the points, so it **has to be given if only every n-th frame was measured**. The used rates are printed at the start, so check them. |
| `--rel_noise` | Fit also a [noise relative to the luminosity](#relative-noise-of-the-light-curve). This is the default if the light curve covers more than 4 magnitudes. |
| `--pick_pos` | Pick position in the frame, 0.5 (the center) by default, which is different from the nested sampling. |
| `--notimeoffset` | Fixes the simulation to the time of the first lag point. |
| `--max_sims` | Largest number of simulations, 1000 by default. |
| `--cores` | Number of cores, by default all available ones up to 16. |

**What you should know:**
* **Fit few parameters at a time.** Mass and speed take about 20 simulations, five parameters about 60, and the heights of all entries of a fireball 100 to 500. A fit of all parameters rarely tells which of them matter.
* **The likelihood cannot get worse.** The manual fit is only replaced by values with a higher likelihood of the light curve and the lag together, so one of them can fit less well than before. If the likelihood improves by less than the number of fitted parameters, there is a note that the points hardly support the change.
* **There can be a better fit which was not found**, and nothing tells you. This happens mostly if the heights of several entries are far off. Run the quick fit again from its result or from another manual fit, and see if it ends at the same values.
* **Parameters at the limit** of their range are marked in the table. The best value can then be outside of the range. Run the quick fit again from the new file, as the ranges are always around its values. This often happens with heights, which can only be moved to the middle between two entries.
* **Stop it with Ctrl+C.** The best values so far are kept.
* **The simulation has to cover all points.** If the one of the manual fit is too short, values are searched with which it is long enough. If there are none, the fit does not start and prints the reason.
* **`h_kill` and `v_kill` are lowered if they are in the way.** They end the simulation, so with a `v_kill` of 3 km/s a meteor which was observed down to 2.5 km/s could only be fitted with a wrong mass or speed. The fit lowers `h_kill` to 5 km below the last point if the simulation gets closer than 2 km to it, and `v_kill` to 1 km/s if the simulated speed at the last point is less than twice `v_kill`. The last point is the lowest one or the last one of the lag, whichever the simulation reaches later. The message tells you if this was done, the lower values are saved with the improved fit, and "Before" in the table is the manual fit with the lower values.
* **The magnitudes have to be measured.** Trajectory files of cameras without photometry often have a constant magnitude, e.g. +6.5. There is a warning with the names of the stations whose light curve is more than 3 mag from the simulation, or hardly changes while the simulated one does. Use another light curve with `--lc` then, or fit only the lag with `--fit_data lag`.
* Look at the result in the GUI before you use it. A good fit with unphysical values usually means that a fixed parameter is wrong, or that an entry is missing.

**How it works:** the likelihood is [the one of the nested sampling](#how-the-simulation-is-compared-with-the-observations), without the priors. The noise of the light curve and of the lag is set to its most likely value for every simulation, which needs no additional simulations. All parameters are moved together with least-squares steps, for which the derivatives are computed from simulations with changes of 2% of the range, as smaller changes are lost in the small jumps of the simulated light curve. Five steps of different lengths are tried at the same time and the best one is kept. As a fragment often fits at several heights, every fitted entry is also tried every 400 m over its whole range, from the highest entry to the lowest.

**How well it works:** it was tried on 148 simulated faint meteors and fireballs with noise, whose manual fits had errors of the size made by hand (e.g. 30% in the mass, 120 m/s in the speed, 400 m in the heights and 60% in the erosion coefficients). A fit was successful if it was as likely as the true values (a log-likelihood which was at most 1 lower):

| Meteors | Fitted parameters | Successful | Simulations (median) | Nelder-Mead with as many simulations |
| :--- | :--- | :--- | :--- | :--- |
| Faint | Mass, speed | 24 of 24 | 19 | 23 of 24 |
| Faint | Mass, speed, ablation, erosion height and coefficient | 24 of 24 | 51 | 4 of 24 |
| Fireballs | Mass, speed | 24 of 24 | 19 | 13 of 24 |
| Fireballs | Mass, speed, ablation, erosion coefficients of one or two entries | 24 of 24 | 44 | 3 of 24 |
| Fireballs | Height, mass and erosion coefficient of one entry | 24 of 24 | 57 | 23 of 24 |
| Fireballs with 4 to 10 entries | All heights | 27 of 28 | 226 | 18 of 28 |

The fit of the heights which failed had two entries at the limits of their ranges, and it was successful when the quick fit was run again from its result. With errors twice as large, 66 of 72 fits of the second, fourth and fifth row were successful at once, and four of the others when they were run again because the mass of the entry was at its limit.

It can also be used in a script:
```python
from wmpl.Dynesty.FitProblem import makeFitProblem
from wmpl.Dynesty.QuickFit import loadManualFit, makeFitPool, quickFit

if __name__ == "__main__":

    const, traj, lum_points, lag_points = loadManualFit("event_trajectory.pickle", "event_sim_fit.json")
    problem = makeFitProblem(const, lum_points, lag_points, traj.rbeg_ele, fit_params=['m_init', 'v_init'])

    with makeFitPool(4) as pool:
        result = quickFit(problem, pool=pool)

    print(result.message, result.rms_mag, result.rms_lag)

    # Get the constants of the improved fit, with the speed relative to the ground
    const_fit = problem.fittedConstants(result.values, const)
    print(const_fit.m_init, const_fit.v_init)
```
The speed and the zenith angle in `result.values` are the ones of the simulation, which are not relative to the ground.

### Basic Command
To run the simulation, provide the path to the input folder containing your data and the path to the configuration files (if the configuration files are already in the input folder no need to specify).

```
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_INPUT_FOLDER" --output_dir "PATH_TO_OUTPUT_FOLDER" --prior "PATH_TO_PRIOR_FILE"
```

* **Input Folder:** Can contain either a single pickle trajectory file, or a folder containing multiple pickle trajectory files for batch processing. Multiple paths can be separated by a comma.
* **Output Folder:** The folder where it will be generated a new folder named after each event found in the input folder. If unspecified, results are saved in each of the input directory found with pickle data.
* **Prior File:** Bayesian priors for the model parameters. Select one of the templates in wmpl/Dynesty/priors, as appropriate for your case, of create a custom file. If unspecified, the tool looks for a `.prior` file in the input directory. If none is found, it defaults to a modified single fragmentation model (~stony_meteoroid_1ErosFrag.prior).

**Example with multiple inputs:**
```
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_INPUT_FOLDER_1, PATH_TO_INPUT_FOLDER_2" --output_dir "PATH_TO_OUTPUT_FOLDER" --prior "PATH_TO_PRIOR_FILE"
```
remember if you put both PATH_TO_INPUT_FOLDER_1 and PATH_TO_INPUT_FOLDER_2 in the same folder and run it from the folder where both are stored the code will do the exact same as separating them with a comma, as long as they have all different events (or for the events that share the same name it will try to merge camera data).

### Command Line Arguments

| Flag | Description |
| :--- | :--- |
| `--output_dir` | Specifies the directory where results and logs will be saved. |
| `--prior` | Path to the `.prior` configuration file. |
| `--extraprior` | Path to an `.extraprior` file for advanced tuning (e.g., dust release, erosion heights). |
| `--metsim_json` | Path to a JSON file saved by the MetSim GUI. The priors are made around this manual fit, see [Starting from a Manual Fit](#starting-from-a-manual-fit). |
| `--fit_params` | Parameters to fit with `--metsim_json`, separated by commas. |
| `--rel_noise` | Fit also a [noise relative to the luminosity](#relative-noise-of-the-light-curve) with `--metsim_json`, for light curves which span many magnitudes. |
| `--mag_offset` | Fit also the [error in the calibration of the light curve](#recovered-mass-and-calibration-error) with `--metsim_json`, with a normal prior of this standard deviation (mag). |
| `--final_mass` | [Mass of the recovered main meteorite](#recovered-mass-and-calibration-error) (kg) with `--metsim_json`, which the main fragment has to have at the end of the simulation. |
| `--final_mass_min` | As `--final_mass`, but only as a lower limit of the final mass (kg). |
| `--final_mass_error` | Relative error of `--final_mass` or `--final_mass_min`, 0.05 by default. |
| `--camera` | Path to a `.camera` file, which chooses the stations and their settings, see [The Camera File](#the-camera-file). |
| `--lc` | Path to a CSV file with the light curve, which is used in place of the one in the pickle file, see [The Light Curve File](#the-light-curve-file). |
| `--wake` | Folder with the [wake profiles](#the-wake) measured with mirfit (`wid_*.txt`), which are fitted together with the light curve and the lag. By default they are looked for in the folder of the pickle file and in its subfolders. |
| `--n_wakes` | Number of wake profiles which are fitted, 10 by default, see [The Wake](#the-wake). `0` fits all. |
| `--fit_problem` | The input is a `_fit_problem.json` file saved by the MetSim GUI, see [Runs Started in the MetSim GUI](#runs-started-in-the-metsim-gui). |
| `--usg` | The input is a USG/CNEOS input file of the MetSim GUI, and only its light curve is fitted, see [USG/CNEOS Fireballs](#usgcneos-fireballs). |
| `--pick_pos` | Position of the picks in the frames (0 to 1), as the meteor moves during the exposure. The heights of the light curve are moved to the end of the frames. <br>• `0`: Leading edge (default).<br>• `0.5`: Centroid (recommended for fireballs).<br>• `1`: Trailing edge. |
| `--cores` | Specify the number of CPU cores to use. Default uses all available cores. Every process uses one thread, so a run does not use more cores than given here. |
| `--fit_data` | Data to fit: `lum` (light curve), `lag`, [`wake`](#the-wake), or several of them separated by commas, e.g. `lum,lag`. All the available data by default, so the light curve and the lag, and the wake if there are wake files. The noise of the data which is not fitted is not sampled. An existing run is always resumed and plotted with the data it was started with. |
| `--notimeoffset` | Fixes the simulation to the time of the first lag point. By default the time at which it passes the height of that point is fitted for every simulation. |
| `--sampler` | Sampler: `nautilus` (the default) or `dynesty`, see [Choosing the Sampler](#choosing-the-sampler). An existing run is resumed with its own sampler. |
| `--nlive` | Number of live points. By default 2000 for nautilus and 500 for dynesty. It is only used at the start of a new run, and a resumed run keeps its number. |
| `-new` | Starts a new run instead of resuming the last one. The runs are numbered, see [Resuming Runs](#resuming-runs). |
| `-all` | Merges all available data from multiple cameras, only necessary if using EMCCD and CAMO narrow-field, wide-field data! By default the code will take lightcurve from EMCCD if not present it will combine CAMO narrow-field with wide-field data, while for the deceleration (lag) the code will take first CAMO narrow-field, then if not present EMCCD and if neither are present it will use CAMO wide-field. |
| `-plot` | Generates plots based on the current state of the last run (`_nautilus.h5` or `.dynesty` file) without continuing it. Useful to make sure everything is loaded correctly before a run, and to check on its progress. |
| `-NoBackup` | Skips the generation of the `posterior_backup.pkl.gz` file (gets overwritten at the end of a run, it must save the backup). Saves ~5-20 minutes if extended data is not needed (if `posterior_backup.pkl.gz` is already present it's not going to generate a new file in any case, only if a run has finished). |

### Monitoring Progress
Nautilus prints a table, the last line of which is updated during the run:

* **`Status`** — `Bounding` while it searches for the region of the next samples, `Sampling` while it draws them, and `Computing` during the simulations.
* **`Calls`** — Number of simulations so far.
* **`f_live`** — Fraction of the evidence in the live points. The search for the regions of high likelihood ends when it drops below 0.01. Its samples are then discarded, and the results are made from new ones.
* **`N_eff`** — Effective number of samples. The run ends when it reaches 10 000.
* **`log Z`** — Current estimate of the log-evidence.

Most meteors need 50 000 to 100 000 simulations, but some need several times more, and their time can only be predicted roughly from the first part of the run. The fit window of the MetSim GUI shows [an estimate of the time left](../Docs/MetSimGUI.md#step-4-the-fit).

#### If the effective samples do not grow

`N_eff` can fall for a short time at the beginning of the final sampling. If it falls again and again, the search has missed a part of the good solutions, usually because of too few live points. The final sampling then finds some of them by chance, and each one counts more than many of the others. Such a run could go on for days, so it prints this note once:

```
NOTE: There are only 43 effective samples after 3193250 simulations. The search has probably missed good solutions, and the run may take very long. Stop it, and start a new one with more live points, e.g. -new --nlive 2000
```

Follow the advice, as more time does not help much. A resumed run keeps its number of live points, so `-new` is needed.

![Effective samples of the same meteor with 1000 and 2000 live points](../Docs/figures/Dynesty_live_points.png)

*The final sampling of two runs of the same meteor with 15 parameters. With 1000 live points it was stuck, and had 43 effective samples after 3 million simulations. With 2000 live points, the default, it had 2900 after 17 000.*

The run with 1000 live points already had 1100 effective samples before they fell, so many effective samples do not prove that nothing was missed. Use at least 2000 live points for final results, and repeat an important run with more of them to see if the ranges stay the same.

With `--sampler dynesty` the terminal displays this status line instead:

```text
328433it [59:38:25,  7.78s/it, batch: 3 | bound: 4 | nc: 97 | ncall: 2878565 | eff(%):  0.971 | loglstar: -437.933 < -436.032 < -432.656 | logz: -472.176 +/-  0.219 | stop:  1.179]
```

What each part means:

* **`328433it`** — Total number of accepted **iterations** so far.
* **`[59:38:25, 7.78s/it, ...]`**

  * `59:38:25` = **elapsed wall time**
  * `7.78s/it` = **average time per iteration**
* **`batch: 3`** — **Dynamic nested sampling batch** index (Dynesty may add batches of live points to refine the solution).
* **`bound: 4`** — Current **bounding region** used to draw proposals (higher values usually mean later/updated bounds, often tighter regions around high-likelihood parts of parameter space).
* **`nc: 97`** — Number of **proposal attempts / likelihood calls needed to accept the last sample** (higher = harder to find a valid point under the current likelihood constraint).
* **`ncall: 2878565`** — **Total number of log-likelihood evaluations** so far (main driver of runtime).
* **`eff(%): 0.971`** — **Sampling efficiency** (accepted samples per likelihood call, in percent; low efficiency means many rejected proposals).
* **`loglstar: -437.933 < -436.032 < -432.656`** — **Log-likelihood constraint / bounds** summary for the current stage:

  * middle value is the current **likelihood threshold** (new samples must exceed this),
  * outer values summarize the current lower/upper context reported by Dynesty (early on these may show `-inf` and `inf`).
* **`logz: -472.176 +/- 0.219`** — Current estimate of **log-evidence** (`logZ`) and its **uncertainty**.
* **`stop: 1.179`** — **Stopping metric**: how close Dynesty is to termination (a “remaining evidence / stopping” diagnostic). When this drops below the configured stopping threshold, Dynesty stops.

more in: https://dynesty.readthedocs.io/en/v3.0.0/quickstart.html

**To visualize intermediate results:**
You can generate plots of the current progress without interrupting the run:
```
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_INPUT_FOLDER" -plot
```
* This generates images in the output folder showing loaded data (e.g., `LumLag_pot`).
* It updates the `log_` file with current stats.

### Resuming Runs
If a simulation is interrupted, simply run the command again pointing to the same output folder. The code will detect the `_nautilus.h5` or `.dynesty` file and resume the calculation with the same sampler.

The runs of an event in the same folder are numbered. If there is already a run, `-new` or a first run with the other sampler gets the next number, e.g. `event_n1_nautilus.h5`, and the number is in the names of its plots, tables and backup file too, so nothing of the earlier runs is overwritten. The last run is resumed and plotted, or with `--sampler` the last one of that sampler. To plot an earlier run, copy its files to another folder and give its prior file with `--prior`.

If the prior file was changed but still has the same name, the new version is saved as `prior_EVENT_n1.txt`, with the name of the event and the number of the run. Use separate output folders for runs which are started at the same time.

A `.dynesty` file can only be loaded with the version of dynesty it was made with. If it cannot be loaded, the results are taken from the `_posterior_backup.pkl.gz` file of the run in the output folder if there is one, and otherwise the event is skipped with a message.

### Choosing the Sampler
[Nautilus](https://nautilus-sampler.readthedocs.io) (Lange 2023, MNRAS 525, 3181) finds the regions of high likelihood with neural networks and needs fewer simulations than dynesty, so it is the default. Dynesty can be used with:
```bash
python -m wmpl.Dynesty.DynestyMetSim /path/to/input --output_dir /path/to/output --prior file.prior --sampler dynesty
```

The number of simulations needed for synthetic meteors with known parameters:

| Model | Fitted parameters | nautilus | dynesty |
|---|---|---|---|
| Single body | 6 | 54 000 to 80 000 | 510 000 to 670 000 |
| One erosion fragment | 11 | 64 000 to 718 000 | 880 000 to 1 130 000 |

The range of nautilus for the erosion model is from 12 meteors, half of which needed fewer than 85 000 simulations. The range of dynesty is only from 5 of those, all of which were easy to fit.

Both samplers give the same parameters and evidence within the scatter between runs. Compared with an independent calculation, the uncertainties of the parameters were within 8% for nautilus and within 20% for dynesty.

* Two settings of nautilus are changed, because it often takes more time to find the next region than to run the simulations. The search uses four small neural networks, so at most four cores work during that time:
  * The training of the networks ends when it improves them by less than 0.0001, and not only when there is no improvement at all. A region is then found 2 to 4 times faster. The regions are slightly larger, so 3 to 12% more simulations are needed.
  * Every core runs 25 simulations before nautilus takes the results, as all cores wait while it saves them and draws new samples. There are at least 100 simulations in a batch, and not more than live points.

  An Orionid with 11 parameters took 45 minutes instead of 68 on 12 cores. The fit of the Winchcombe fireball did not become faster (3 hours for 9 parameters on 7 cores), because one simulation with its 13 fragmentation entries takes about 0.2 s and almost all of the time is spent on them. The results are the same with both settings:

  ![Winchcombe with both settings](../Docs/figures/Dynesty_nautilus_settings.png)

  *The lag of Cardiff is not used. The points at which the light curve and the lag deviate from the model are the same with both settings.*

  A run which was started by an older version can be resumed, and goes on with these settings.
* The checkpoint is the file ending with `_nautilus.h5`, and the priors of the run are saved next to it in a `.priors.json` file, and which data is fitted in a `.ground_frame` file. Keep the three files together.
* The run can only be resumed or plotted with the same priors. If the `.prior` file was changed the event is skipped, and the changed parameters are named. This is also checked for new dynesty runs, but not for the ones made before their priors were saved.
* The parameters with a normal prior (`norm`) are sampled uniformly within 8 sigma of their means, and the prior is put into the weights of the samples. The meaning of the prior is the same. This matters if the data only limit such a parameter in combination with others, e.g. the speed and the heights of the fragments of a fireball which only has a light curve.
* Runs which were started before this was added have no `"sampled uniformly"` in their `.priors.json` file. They can still be plotted and continued, but keep their old way of sampling and can have too narrow ranges in such a case. A note is printed, and it is best to repeat them with `-new`.
* The plots, tables and the backup file are the same as for dynesty, except for the `_dynesty_runplot.png` which needs the live points of dynesty.
* The plots of a run which is not finished are preliminary, and a note is added to the summary.
* The checkpoint is written after every batch of simulations. During the sampling it is changed in place, so it can be damaged if the computer is switched off or the disk is full. A copy of it is therefore saved about every 10 minutes in a file ending with `_nautilus.h5.copy`, which is deleted when the run has finished. If the checkpoint cannot be read, the run goes on from the copy and prints a note, and the samples are the same as without the interruption.

---

## How the Simulation is Compared with the Observations

Every sample of the parameters is run with the [MetSim ablation model](../Docs/MetSim.md), and its likelihood is the product of two parts:

* **Light curve:** the simulated luminosity (W) is compared with the observed one at the same heights. If the exposure of the camera is longer than the time step of the simulation, the luminosity is averaged over the exposure, and a step at the edge of a frame counts with the part of it which is in the frame.
* **Lag:** the length along the path of the leading fragment is compared with the observed one at the same times (m). The observed and the simulated lag use the same speed.

Points which are ignored in the trajectory solution are not used for the lag, but their magnitudes stay in the light curve, as in the MetSim GUI: only their positions are not reliable, so they are placed at the height at which the meteor was at their times. A station with all points ignored is not used for either part. Points of the light curve fainter than magnitude +8 are not used. The number of points of the light curve of ignored stations is printed at the start. An event is skipped with a message if all points of the stations used for the lag are ignored; other stations can then be chosen with a camera file.

The light curves of USG/CNEOS fireballs are compared in time instead of in height, see [USG/CNEOS Fireballs](#usgcneos-fireballs).

The wake can be compared too, see [The Wake](#the-wake).

The noise of the light curve and the lag is a normal distribution with one width for all points, `noise_lum` in W and `noise_lag` in m (a [relative noise](#relative-noise-of-the-light-curve) can be added, and USG/CNEOS fireballs always have one). Both are fitted together with the other parameters. This has some consequences:

* The noise of the light curve is the same for the bright and the faint points. For a fireball which brightens by many magnitudes the brightest part decides the fit, and the faint beginning has almost no weight. Use a [relative noise](#relative-noise-of-the-light-curve) for it.
* A simulation which ends before the last observed point is rejected.
* The uncertainties only include the noise of the observations. They do not include errors of the model, of the zero-magnitude power or of the luminous efficiency. The mass depends directly on the last two.

---

## Configuration

### The Prior File
The `.prior` file defines the range and distribution of parameters for the simulation. You can edit this file to adjust the model.

**Format:**
`Variable_Name, Min/Sigma/Alpha, Max/Mean/Mode, Option`

* Lines starting with `#` are comments.
* Numpy functions (e.g., `np.pi`) are supported in expressions, and you can also reference observation-based helper variables in expressions: h_beg (begin height, default=max(height)), h_end (end height, default=min(height)), h_peak (peak luminosity height), plus v_0/m_0/zc_0 (initial speed/mass/zenith-angle guesses) and n_lag0/n_lum0 (initial noise guesses for lag/lum) and lum_max/lum_min (highest and lowest observed luminosity above zero, W). Expressions can have commas inside brackets, e.g. `np.maximum(n_lum0,10)`

**Distribution Options:**
* **(default)**: Uniform distribution between Min and Max.
* `nan`: Sets default values or estimates the most likely value (e.g., for `v_init`, `zenith_angle`).
* `norm`: Normal distribution. Interprets inputs as `Sigma` and `Mean`. (Recommended for velocity or zenith angle).
* `invgamma`: Inverse Gamma distribution. Interprets inputs as `Alpha` and `Mode`. (Recommended for noise uncertainty; peaks at mode with a long tail).
* `log`: Takes the log10 of the range. Use for priors spanning multiple orders of magnitude.
* `fix`: Fixes the parameter to the first value provided.

**Example Configuration:**

```properties
# name var, min/sigma/alpha, max/mean/mode, options

v_init, 500, nan, norm              # Velocity [m/s] (Gaussian)
zenith_angle, nan, fix              # Zenith angle [rad] (Fixed)
m_init, nan, nan                    # Initial mass [kg]
rho, 10, 4000                       # Density [kg/m^3]
sigma, 0.001/1e6, 0.05/1e6          # Ablation coeff [kg/J]
erosion_height_start,nan,nan     	  # erosion_height_start [m]
erosion_coeff,0.0,1e-6,log          # erosion_coeff [kg/J] (np.log10 applied)
erosion_mass_index,1,3          		# erosion_mass_index [-]
erosion_mass_min,5e-12,1e-9,log     # erosion_mass_min [kg] (np.log10 applied)
erosion_mass_max,1e-10,1e-7,log    	# erosion_mass_max [kg] (np.log10 applied)
noise_lag, 10, nan, invgamma        # Lag noise [m] (Inverse Gamma)
noise_lum, 5, nan, invgamma         # Luminosity noise [J/s]
```

The same can be express with helper variables as :
```properties
# name var, min/sigma/alpha, max/mean/mode, options

v_init, 500, v_0, norm              # Velocity [m/s] (Gaussian)
zenith_angle, zc_0, fix             # Zenith angle [rad] (Fixed)
m_init, 10**(np.floor(np.log10(m_0)-1)), 2*10**(np.floor(np.log10(m_0)+1))  # Initial mass [kg]
rho, 10, 4000, log                  # Density [kg/m^3] (Log10 applied)
sigma, 0.001/1e6, 0.05/1e6          # Ablation coeff [kg/J]
erosion_height_start,h_beg-100-(h_beg - h_peak)/2,h_beg + 100+(h_beg - h_peak)/2 # erosion_height_start [m]
erosion_coeff,0.0,1e-6,log          # erosion_coeff [kg/J] (np.log10 applied)
erosion_mass_index,1,3          		# erosion_mass_index [-]
erosion_mass_min,5e-12,1e-9,log     # erosion_mass_min [kg] (np.log10 applied)
erosion_mass_max,1e-10,1e-7,log    	# erosion_mass_max [kg] (np.log10 applied)
noise_lag, 10, n_lag0, invgamma     # Lag noise [m] (Inverse Gamma)
noise_lum, 5, n_lum0, invgamma      # Luminosity noise [J/s] (Inverse Gamma)
```

**Notes on Specific Settings:**
* **Fragmentation:** To disable double fragmentation, remove the second fragmentation parameters from the prior file (it will be set at 1 km effectively disabling it).
* **Camera Settings:** If using non-standard cameras, fix the Zero Magnitude Power and FPS (these will be the same values share across all the cameras if more than one camera type are present):
    ```properties
    P_0m, 840, fix
    fps, 20, fix
    ```
* **Shape change coefficient:** `shape_change_coeff` is the exponent mu of the mass in the cross-section of the main fragment and the fragments, from 0 (the cross-section kept) to MetSim's 2/3 (the shape kept). The name in the prior file is `shape_change_coeff`, as `mu` is MetSim's mean atomic mass. The grains keep 2/3, and a fragment has the shape of the shape factor when it is born. A fragmentation entry which takes mass from a fragment keeps the shape it has then. Fix it (`shape_change_coeff, 0, fix`) or sample it (`shape_change_coeff, 0, 2/3`, or `nan, nan` for the same range). Without the line, or with `shape_change_coeff, nan, fix`, it is 2/3.

### The Camera File
By default the stations are chosen by their names, which is made for the EMCCD (`1G`, `2G`, `1F`, `2F`) and CAMO cameras (`1T`, `2T`, `1K`, `2K`). For other cameras, or for another choice of stations, put a file ending with `.camera` in the folder of the pickle file, or give it with `--camera`:

```text
# Light curve from the EMCCD cameras
ID = 1G,2G,1F,2F
P_0m = 935
fps = 32
data = lum

# Lag from the CAMO narrow-field cameras
ID = 1T,2T
P_0m = 840
fps = 80
data = lag
```

* `ID` starts a new block. It lists full station names or parts of them, so `1T` stands for `01T`. A full name goes before a part of a name, and a station which matches two blocks otherwise is an error. Short parts can match other stations too, e.g. `1F` is a part of the GMN station `HR001F`, so check the list of stations printed at the start.
* `P_0m` is the power of a zero-magnitude meteor (W) in the band of the camera. If it is not given it is taken from the prior file, and otherwise it is 935 W for the EMCCD cameras and 840 W for all others.
* `fps` is the number of frames per second. If it is not given it is taken from the prior file, or computed from the times of the frames.
* `data` is what the stations are used for: `lum` (light curve), `lag`, `lum,lag` (both, the default) or `none`. If no station has one of them, only the other one is fitted. A light curve is always needed for the initial mass, so if no station has `lum` it is computed from the magnitudes of the `lag` stations, or of all stations if the `lag` stations have much fewer. The stations are printed.

The stations which are not in the file are not used. The file has priority over `-all` and over `P_0m` and `fps` in the prior file. It is copied to the output folder if this is not in the folder of the observations, and a run can only be resumed and plotted with the same stations and settings. An event which cannot be used with the file is skipped with a message.

Every station keeps its own `P_0m` and exposure in the comparison with the simulation. If `P_0m` is different, the magnitudes are converted to the `P_0m` of the station with the most points in the light curve. The simulated curves in the plots have the exposure of this station, and the residuals the exposure of the camera of each point. All stations have the same noise.

The file `cameras/EMCCD_CAMO.camera` has the settings which are used by default if there are both EMCCD and CAMO narrow-field cameras.

### Rejected Samples

Samples MetSim cannot be run with get a likelihood of zero (`-inf` in the logarithm) and are not simulated: values which are not finite, a mass, density or speed which is not positive, a negative ablation or erosion coefficient, an entry angle at or below the horizon, a fragmentation entry with more than 100% of the mass, or a smallest grain mass larger than the largest one, also when one of the two is fixed. A sample is also rejected if its simulation has too many fragments, which takes more than about 20 s: the sum of the fragments over all time steps may not exceed 50 million (`MAX_FRAGMENT_STEPS` in `Likelihood.py`). The limit does not depend on the speed of the computer or on what else it runs, so the result of a fit does not depend on it either.

A fixed value which is not physical stops the run at the start with a message, as no sample could be simulated with it. Any other error also stops the run, so that problems in the code are not hidden.

### The Light Curve File
The light curve of a fireball is often measured separately, as the cameras used for the trajectory are saturated. It can be given with `--lc` in the same CSV format as in the MetSim GUI, with the time (s), the height (km) and the absolute magnitude of every point:
```
# Station: XX0001
0.10,85.2,-3.2
0.14,84.6,-3.4
```
The file can have several stations. It replaces the whole light curve of the pickle file, and the lag is still taken from the pickle file. This also works if the pickle file has no light curve at all.
* The clocks of the stations are aligned by the heights to the station which begins the highest, so the times do not have to agree with the trajectory. If a station has no heights in common with that one, its times are used as they are, with a warning. Stations with less than 3 points are not used.
* The zero-magnitude power is taken from the prior file (`P_0m,1500,fix`) or from the manual fit. Without it 840 W is used, with a warning, as the mass depends directly on it. A `.camera` file only chooses the stations of the lag.
* The initial noise is computed from the scatter between the points next to each other.
* It can only be used for one event at a time, and a run cannot be resumed with another light curve. The file can be renamed or moved, only its content is checked.

### USG/CNEOS Fireballs
Fireballs seen by US government sensors have a light curve, but their motion is not measured. There is only one speed, one direction and the height at the peak brightness. They are given in the same input file as in the MetSim GUI, see [its format](../Docs/MetSimGUI.md#usgcneos-input-file). Start with a manual fit in the GUI, and then run:
```
python -m wmpl.Dynesty.DynestyMetSim usg_input.txt --usg --output_dir results --metsim_json usg_input_sim_fit.json --fit_params m_init,v_init,EF0
```
The input is one file and not a folder. Without a manual fit, give a prior file made for fireballs with `--prior`. The default priors are for faint meteors, so they are not used.

How it is compared with the simulation:
* Only the light curve is fitted, and there is no lag. **The light curve is compared in time**, because the heights in the GUI are computed at a constant speed and are too low after the fireball slows down. A manual fit made by these heights can therefore be shifted in time, so look at `*_manual_fit_USG_light_curve.png`, which is made at the start and also with `-plot`.
* The time is zero at the brightest point. The simulation is placed in time so that its leading fragment passes the peak height at time zero. A simulation which does not reach this height is rejected, and before and after the simulation there is no light. The simulated light is averaged over the time between the points, or over a time step if it is longer.
* Use a time step `dt` of 5 ms or less, which is the default of the GUI. With 10 ms, the simulated light curve of a well measured fireball with sharp flares can differ by more than the noise.
* The reported height of the peak is not exact. With a manual fit it is fitted too, as `peak_height`, with a normal distribution of 1 km around the reported height. The 1 km is our choice and not a published uncertainty. In a prior file, use e.g. `peak_height,2000,h_peak,norm` for 2 km. Without this line the reported height is used as it is.
* **Only the fireball is fitted, and not the noise around it.** The noise floor of the sensor is the scatter of the first or the last tenth of the points, whichever is smaller but not zero, so the light curve should have some points before or after the fireball. If the light goes below zero there, the zero level is uncertain, and this error is added to the noise floor. The noise floor is at least 0.1% of the peak. There is a warning if the zero level is far off, or if there are no points without the fireball. In the light curves we have tried it is between -15 and -17 mag, and -19 mag for one with a wrong zero level. The fireball is first found where the light curve, smoothed over 9 points, is clearly (3 sigma) above the noise floor. It is then extended to where the light curve, smoothed over 31 points, meets the noise floor. All points in between are fitted, also the faint ones between two flares. The range is printed at the start, and the points which are not fitted are gray in the plots.
* The points before and after the fireball are only an upper limit. The simulation can have any brightness well below 3 sigma of the noise floor there, but it is less likely if it is brighter, as this light would have been seen.
* The noise of the fitted points has two parts, the constant `noise_lum` (W) for the faint points and `noise_lum_rel` for the bright ones, which is relative to the luminosity. The difference to the simulation is computed as `(asinh(r*L_obs/n) - asinh(r*L_sim/n))/r`, where `n` is `noise_lum` and `r` is `noise_lum_rel`. This is the difference in watts for faint points and in magnitudes for bright ones, so a simulation which is two times too bright is as unlikely as one which is two times too faint. With a manual fit, `noise_lum` is fixed to the noise floor, and `noise_lum_rel` is fitted between 0.001 and 1. It is mostly the error of the model, e.g. 0.05 means that the simulation is typically within 5% of the light curve. This way, the faint parts of the fireball are also fitted, and not only the peak. In a prior file, add `noise_lum,n_lum0,fix` and `noise_lum_rel,0.001,1,log`. Without `noise_lum_rel`, there is one constant noise for all points, and the brightest part dominates the fit.
* **Check `noise_lum_rel` in the results.** If it is above about 0.3, the simulation does not follow the light curve, e.g. because the manual fit misses a flare. There is a warning then. The mass and its uncertainties are wrong in this case, even if the range is narrow. Start from a better manual fit, or fit more parameters.
* The zero-magnitude power is `P_0m_bolo` of the input file, if there is none in the prior file or the manual fit.
* The luminous efficiency is taken from the manual fit or the prior file. A `lum_eff` without a `lum_eff_type` is a constant one, in percent. If the prior file has neither, a constant one is computed from the total optical energy `E` in kilotons of TNT as `12.12*E^0.115` percent (Brown et al., 2002, Nature 420, 294).
* With a prior file, the simulation is stopped at 3 km/s and at a height of 1 km, unless the file gives `v_kill` and `h_kill`. With a manual fit, it is stopped at the `h_kill` of the fit, and at its `v_kill` but at most 1 km/s.
* Only the USG light curve is fitted. Other light curves in the input file (`additional_lcs`) are not used.

The plots show the light curve in time, with the simulated heights above them (`*_USG_light_curve.png` and `*_posterior_bands_USG_light_curve.png`). There are no plots of the lag and the speed.

**What can be learned from it:** the light curve gives the times of the fragmentations and how much light every part made. The mass depends directly on the assumed luminous efficiency, and it also depends on the speed, which is only known from the one reported value. Different densities and ablation coefficients can give almost the same light curve, so fix the values which you know from elsewhere, and check in `_correlation_plot.png` which parameters are constrained.

### Starting from a Manual Fit
If you have already fitted the event by hand in the MetSim GUI, the priors can be made from the saved JSON file:
```
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_PICKLE_FILE" --output_dir "PATH_TO_OUTPUT_FOLDER" --metsim_json "PATH_TO_JSON_FILE"
```
Every parameter gets a range around its value in the manual fit, including the parameters of every fragmentation entry:

| Parameters | Range |
| :--- | :--- |
| Initial speed, zenith angle | normal distribution, 500 m/s and 0.01 rad |
| Mass | 1/5 to 5 times the value |
| Bulk densities | 1/2 to 2 times, 100 to 8000 kg/m^3 |
| Ablation coefficients | 1/5 to 5 times |
| Drag coefficients | 1/1.5 to 1.5 times |
| Erosion coefficients, grain masses | 1/10 to 10 times |
| Mass indices | +/- 0.5, 1 to 3 |
| Heights | +/- 3 km, for the fragmentation entries only to the middle between two entries |
| Mass percentage of a fragmentation entry | 1/2 to 2 times, up to 100% |

The zenith angle, the drag coefficient of the main fragment and the grain density are fixed if they are not chosen, and so are the number of fragments and the values which are zero or empty in the manual fit. The other settings, e.g. the luminous efficiency model and the distribution of the grain masses, are taken from the manual fit, with these exceptions:
* The run always uses the tabulated atmosphere of the observations. Manual fits saved by older versions used a polynomial one, so their simulated light curve and lag are slightly different (up to about 0.5 mag and 500 m for the fireballs this was tested on).
* The simulation is only stopped below 1 km/s and below the lowest fitted observation, so that it covers all observed points.

Parameters which are equal in the manual fit stay equal: the density, the ablation and the erosion coefficient after the erosion change and the erosion coefficient of the disruption follow the main ones, and fragmentation entries at the same height stay together. They are only fitted separately if they are named in `--fit_params`, e.g. `erosion_rho_change` or `height_D0`. In the prior files this is written as the name of the other parameter in place of a value, e.g. `erosion_rho_change,rho,fix`.

If the density decreases at the erosion change, the second density is fixed when the first one is fitted, as the sampler only allows a density which increases.

A fireball with many fragmentation entries has too many parameters to fit all of them at once. Choose them with `--fit_params`, and the others are fixed to the manual fit:
* `--fit_params m_init,v_init,rho` fits the mass, the speed and the density.
* `--fit_params EF1` fits all parameters of the second `EF` entry. The entries are counted from 0 for every type.
* `--fit_params height_EF0,mass_percent_EF0` fits only these two parameters.

The noise of the lag and the light curve is always fitted. The priors are saved in the output folder as a `.prior` and an `.extraprior` file with the name of the JSON file. To change the ranges, edit copies of them and use them with `--prior` and `--extraprior`.

At the start the manual fit is compared with the observations. If a light curve was loaded into the GUI from a separate file, the same file has to be given with `--lc`. There is a warning if the light curves are different. An event is skipped if there is no light curve brighter than magnitude +8 at all, also if only the lag is fitted. Meteors which go up again after their lowest point cannot be fitted.

A simulated fireball shows how well the parameters can be recovered. It was made with 13 fragmentation entries, and has the same points as the observations of the Winchcombe fireball, with a noise of 12% in the brightness and 90 m in the length. Nine parameters were fitted with nautilus, and the others were fixed to their true values:

![Fit of a simulated fireball](../Docs/figures/Dynesty_simulated_fireball.png)

*All nine true values are inside the 95% ranges. The initial mass is known to 3%, but the ablation coefficient above 66 km is hardly limited by the data, as little mass is lost there.*

### The Wake
The CAMO narrow-field cameras resolve the wake, the light of the grains which fall behind the leading fragment. Its shape shows how fast the meteoroid erodes and how fast the grains ablate, which the light curve and the lag alone often do not tell apart.

Measure the wake in mirfit, which saves one `wid_<site>_<frame>.txt` file for every frame. If these files are in the folder of the pickle file or in one of its subfolders, e.g. in the `_mir` folder of the event, they are found and fitted automatically:
```bash
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_PICKLE_FILE" --output_dir "PATH_TO_OUTPUT_FOLDER" --metsim_json "PATH_TO_JSON_FILE"
```
The folder is printed as `Wake found in: ...`, and `Fitted data: lum, lag, wake` shows that the wake is fitted. This also works for a folder with many events (`"PATH_TO_FOLDER"` in place of the pickle file), where every event gets its own wake. The files are only used if the leading fragment in them is on the track of the meteor (within 0.1 deg of the picks from at least one site), so the wake of another meteor in the same folder is not taken by mistake. If no files match, or if the meteor is not visible in them, a note is printed and only the other data are fitted. If there are several folders with different files for the same meteor, the event is skipped and the folders are listed. Choose one of them, or a folder in another place, with `--wake "PATH_TO_WAKE_FOLDER"`.

To leave the wake out of the fit, e.g. because it is of poor quality, use `--fit_data lum,lag`. The best fit is then only compared with it.

Look at the measured wakes before a long fit. They are plotted in `_measured_wake.png` in the output folder when the run starts, or with `-plot` without starting a fit:

![Measured wake of a simulated CAMO meteor](../Docs/figures/Dynesty_measured_wake.png)

*A simulated CAMO meteor. The points are the measured brightness, relative to the peak. The blue line is a leading fragment without a wake, as wide as the point spread function of the camera, so the wake is what is above the line. The gray band is the noise of the background, which is only visible in the faint frames. The frames with gray titles are not fitted.*

Check that the peak is close to zero, where the leading fragment was measured (the fit allows a shift of up to 20 m), that there is no star in the wake, and that the background is flat. The titles have the site and the number of the frame, so a bad `wid_<site>_<frame>.txt` file can be found and removed. The number of files which cannot be used is printed at the start. Most of them are usually empty, which are the frames rejected in mirfit.

The wake files are copied to the folder `wake_files` in the output folder, like the pickle and the prior files. The output folder is then all that is needed to resume the fit or to make the plots again, e.g. on another computer:
```bash
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_OUTPUT_FOLDER_OF_THE_EVENT/PICKLE_FILE"
```
The results are saved in the same folder. Add the options which change the used data, such as `--n_wakes`, `--all_cameras` or `--lc`, if the run was started with them. Output folders of runs from before December 31, 2026 have no copy of the wake. It is added if the run is resumed or plotted once with the original files.

The files of the sites in the pickle file are used. The file `wid_01_<frame>.txt` belongs to the station `1`, as in the trajectories of mirfit, or to `01T`, also with an ending such as `01T'-Mirfit`, if the trajectory has other cameras too. If there are separate pickle files for the EMCCD and the CAMO cameras, the wake is taken from the one with the sites of the wake files. `--wake` only works for one event per run, and the same wake files are needed to resume or plot a run which fits the wake. A run which was started without the wake is resumed without it. To fit only some of the data, use `--fit_data`, e.g. `--fit_data lag,wake`.

![Fit of a simulated CAMO meteor with the wake](../Docs/figures/Dynesty_wake.png)

*A simulated CAMO meteor of magnitude +1.7 with a speed of 30 km/s. The upper panels show 6 of the 12 fitted wakes with a noise of 6%. Below are the medians and the 95% ranges of the 8 fitted parameters, with and without the wake, compared with the true values. The other parameters, such as the density, were fixed to their true values, so the ranges of a real meteor are wider.*

How the wake is compared:
* **Which frames:** 10 frames are fitted, not all of them, as neighbouring frames show almost the same wake. They are chosen automatically: the frames of every site are split by height into equal parts, and the frame with the brightest leading fragment compared to the noise is taken from every part. A site with only a few frames leaves the rest of its share to the other one. For simulated CAMO meteors with 30 frames, the ranges of the parameters from 10 frames were about 1.4 times wider than from all 30, and every simulation took about a third of the time. Choosing the frames between which the wake changes the most did not give narrower ranges. Change the number with `--n_wakes`; `--n_wakes 0` fits all frames. The other frames are plotted as "not fitted", so they are an independent check of the fit. A run which fits the wake can only be resumed or plotted with the same number.
* **Which part:** from 200 m behind the leading fragment to 40 m in front of it, at the heights of the measured frames. The simulated wake is interpolated between the time steps.
* **Only the shape counts.** The brightness scale of every frame is free, as the brightness is already in the light curve, and so is a small background. The leading fragment may be up to 20 m away from the measured position. The likelihood is averaged over all of these.
* **Blur of the camera:** the simulated wake is blurred with a point spread function made of a narrow and a wide Gaussian. It is measured for every site on the front side of the wakes, where most of the light comes from the leading fragment. If there are fewer than 3 bright profiles, the usual function for the spacing of the points is used, which is wider where the track is foreshortened, and a note is printed. The grains close to it can make the function look slightly too wide. For six CAMO events, the narrow part was about 20% wider than across the track in the videos (2.4 and 2.1 pixels), where there is no wake, and the wide part was the same (14 pixels). The point spread function is fixed in the fit on purpose. If it was fitted, it would become narrower or wider to make up for a sharp peak or a wake which the simulation does not have. The uncertainties of the parameters therefore do not include its error. In 12 simulated meteors, a narrow part which was 23% too wide usually changed the erosion coefficient by about 2 of its uncertainties and the other parameters by about half of theirs. The largest changes were 10% in the ablation coefficient, 3% in the erosion coefficient and 0.2 km in the height at which the erosion starts.
* **Noise:** the noise of the background is measured in front of the meteor. The error relative to the brightness is fitted as `noise_wake`, e.g. 0.1 for 10%. As for the [relative noise of the light curve](#relative-noise-of-the-light-curve), the difference is relative for the bright parts of the wake and absolute for the faint ones, so the faint end of the wake counts as much as the peak. Neighbouring points along the wake are not independent, which is taken into account.

A `noise_wake` above about 0.3 means that the simulation does not have the shape of the wake, even if the light curve and the lag fit well. Compare the measured and the simulated wakes in `*_best_fit_wake.png`, `*_mode_wake.png`, `*_mean_wake.png`, `*_median_wake.png`, and the corresponding MetSim-style stacked `*_wake_overview.png` plots in the `fit_plots` folder. With `--metsim_json`, the wake of the manual fit is plotted in `_manual_fit_wake.png` before the run starts, also with `-plot`. Look at it first.

It is worth checking first if the light curve and the lag alone predict the wake, as a fit with the wake has narrow ranges even if the model cannot explain all the data:
1. Fit only the light curve and the lag with `--fit_data lum,lag`. The best fit is then compared with all measured wakes in `_best_fit_wake.png`, and the relative error of the predicted wake is printed and saved in the log. Look at the plot too: most points are in the smooth tail, so the error can be small even if the simulated leading fragment is much too faint or too bright. A finished run without the wake can also be compared later, with `-plot`.
2. Fit everything in another output folder, without `--fit_data`, and compare the ranges of the parameters.

If the parameters of the second fit are inside the ranges of the first one, the wake only makes the solution more precise. If they are far outside of them, the model is missing something, e.g. a second erosion stage or a fragmentation, and the narrow ranges of the second fit should not be trusted. Do not use the result of the first fit as the prior of the second one, as the light curve and the lag would then be counted twice.

With a prior file, `noise_wake` is added with a range from 0.02 to 1, unless the file has its own line:
```text
noise_wake, 0.02, 1, log   # Error relative to the brightness of the wake
```
Without limits, a prior with a peak has it at 0.2, with an alpha of 10 for `invgamma` and a sigma of 0.1 for `norm`.

With the wake, the simulation releases fractions of a grain in every time step instead of whole grains (`erosion_grain_fractions` in MetSim). The wake is then the average of many meteoroids with the same parameters and changes smoothly with them. With whole grains, the wake jumps whenever a large grain is released a step earlier or later, and the sampler cannot find its way. A real wake with only a few large grains can therefore differ from the simulated one by individual grains, which `noise_wake` takes in. All simulations of the run use the fractions, also those of the light curve and the lag, and the option is saved in the `_sim_fit_dynesty_*.json` files, so MetSim gives the same wake.

The simulations with the wake have a time step of at most 5 ms, which is short enough also for fast meteors: the log likelihood of the wake of an Orionid changed by less than 3 per frame with a 10 times shorter step. Correcting the samples of a fit of a real CAMO meteor with 10 wakes to a step of 1.25 ms moved the medians of all parameters by less than 10% of their 95% ranges. They take longer than the simulations without the wake, about 0.5 s for a typical CAMO meteor and several seconds for a slow one with large grains. The slowest ones are the ones with a disruption into very small grains, with more than 100 000 fragments at the same time. The limit of the number of fragments is the same as without the wake, so do not make the time step much shorter for slow meteors.

Every process of a run uses one thread for the numerical libraries. In versions from before December 30, 2026 every process used as many threads as there are cores, and fits with the wake were then many times slower, as the likelihood of the wake solves many small systems of equations:

| Processes on as many cores | One thread each | As many threads as cores each |
|---|---|---|
| 8 | 13 to 16 simulations/s | 1.1 simulations/s |
| 24 | 37 simulations/s | 0.5 simulations/s |

With such a version, set the number of threads before the run, e.g. `export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` on Linux. A run which was started without it can be resumed with it. Fits without the wake are not affected much.

### Relative Noise of the Light Curve
A light curve which spans many magnitudes should be fitted with a noise relative to the luminosity besides the constant one. The constant noise `noise_lum` (W) is then the noise of the faint points, and `noise_lum_rel` the noise of the bright ones, e.g. 0.1 for 10%, or about 0.1 mag. The difference to the simulation is computed in watts for the faint points and in magnitudes for the bright ones, [as for the USG/CNEOS fireballs](#usgcneos-fireballs), so every part of the light curve counts.

With `--metsim_json`, add `--rel_noise`:
```bash
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_PICKLE_FILE" --output_dir "PATH_TO_OUTPUT_FOLDER" --metsim_json "PATH_TO_JSON_FILE" --rel_noise
```
With a prior file, use these lines in it, so that `noise_lum` can go down to the noise of the faintest points:
```text
noise_lum, lum_min/10, lum_max, log   # Constant noise [W]
noise_lum_rel, 0.001, 1, log          # Relative noise
```
The gray band in the residuals of the luminosity shows both parts together. A `noise_lum_rel` above about 0.3 means that the simulation does not follow the light curve.

### Drag Coefficient
Fireballs should be fitted with a product of the drag coefficient and the shape factor of 0.78, and faint meteors with the default of 1.21. The [MetSim guide](../Docs/MetSim.md#the-drag-coefficient-078-for-fireballs-121-for-faint-meteors) explains why and which value to use for sizes in between. With `--metsim_json`, both values are taken from the manual fit. With a prior file, add these lines for a fireball:
```text
gamma, 1.0, fix                       # Drag coefficient
shape_factor, 0.78, fix               # Shape factor
```

### Recovered Mass and Calibration Error
The deceleration only gives the drag relative to the mass: with the same lag, the mass goes as the drag coefficient `gamma` to the power of three. The mass itself comes from the light curve. An error in the calibration of the magnitudes therefore changes the mass and the drag coefficient together, and the fit does not show it. If a meteorite was recovered, its mass can separate them.

With `--metsim_json`, give the mass of the main meteorite and how uncertain the calibration is, and choose the drag coefficient with `--fit_params`, as it is otherwise fixed:
```bash
python -m wmpl.Dynesty.DynestyMetSim "PATH_TO_PICKLE_FILE" --output_dir "PATH_TO_OUTPUT_FOLDER" --metsim_json "PATH_TO_JSON_FILE" --rel_noise --fit_params v_init,m_init,sigma,gamma --final_mass 0.81 --mag_offset 0.5
```
With a prior file, use these lines in it:
```text
mag_offset, 0.5, 0, norm              # Error of the magnitudes, observed minus true [mag]
final_mass, 0.81, fix                 # Mass of the recovered meteorite [kg]
final_mass_error, 0.05, fix           # Its relative error
```
* **Final mass.** It is compared with the mass of the main fragment at the end of the simulation, as one more measurement: `ln(m_sim/final_mass)` has a normal distribution with the standard deviation `final_mass_error`. Use a larger error than that of the scale if small pieces are missing. The simulation has to continue until the ablation stops. If a final mass is given, it therefore ends at 1 km/s or at a height of 1 km, unless `v_kill` or `h_kill` is in the prior file. With a manual fit, `h_kill` is the one of the manual fit, and there is a warning at the start if it ends faster than 3 km/s.
* **Lower limit.** If a large part may not have been found, use `--final_mass_min` or `final_mass_min` in the prior file. Only the simulations which end with a smaller mass are then penalized.
* **Only the main fragment is compared.** If the meteorite comes from a fragment which was released on the way (`F` or `EF`), or if the main fragment is disrupted, the mass cannot be used.
* **Calibration error.** `mag_offset` shifts the whole light curve and is positive if it was measured too faint, so that the meteoroid is heavier than it seems. It does not describe an error which changes with the brightness, e.g. saturation. Without a recovered mass, it mostly makes the ranges of the mass and the drag coefficient as wide as the calibration allows.
* **The final mass in the results.** The log file has the median and the 95% range of the final mass of the main fragment if it is above 1 g, also if no recovered mass was given, and the speed at which the simulation ends. Compare the mass with the recovered one before you use it in the fit, as a good agreement is a check of the model. Without a final mass, a run with a prior file ends just below the last observed point by default. Add `v_kill, 1000, fix` and `h_kill, 1000, fix` for this comparison, as the mass is too high if the ablation goes on below the observed part. The log says so if the speed at the end is above 3 km/s. The final mass is not computed with `-NoBackup`.
* The simulated light curves in the plots include the fitted `mag_offset`, so they can be compared with the observations directly. The MetSim GUI does not use `mag_offset`, so the light curve is not shifted if the JSON file of a solution is opened there. A JSON file saved by the GUI has neither the offset nor the final mass, so its log likelihood in the plots cannot be compared with the one of the best fit.

Twenty simulated falls of 2 to 28 kg show what the options do. The magnitudes of each fall are shifted by a random calibration error with a standard deviation of 0.5 mag:

![Fits of simulated falls with a calibration error](../Docs/figures/Dynesty_final_mass.png)

*Medians and 95% ranges, divided by the true values. Most grey ranges are smaller than the symbols.*

* Without the options, the ranges are about 1% wide and the true initial mass is outside them in all 20 falls.
* With `--mag_offset 0.5`, it is inside in all 20, but the mass is only known to about a factor of 2.
* With the recovered mass as well, the initial mass is known to +/- 11%, and it is inside the range in 18 of the 20 falls, and at its edge in the other two.

These are single bodies which do not fragment, so the results of real falls are less exact.

### Advanced Configuration
For greater flexibility, use the `--extraprior` flag with a specialized file. This allows tuning of over 30 variables, including dust release and specific erosion height changes (useful for fireballs or to introduce a third fragmentation).
* *Warning:* Adding too many variables (>30) may prevent the sampler from converging on a solution.
* The fragments made by an `F` or `EF` entry can break again, as in the model of Borovička et al. (2013): give the entry a name (`name,G,fix`) and the entries that break its fragments that name as the parent (`parent,G,fix`). The `gamma` of an `M`, `F`, `EF` or `D` entry is the drag coefficient of the fragments it makes or changes. The entries are applied in the order of the file.

---

## Output Description

### Initial Output
Upon starting, the tool creates the output directory containing:
1.  Copies of input pickle and prior files, and of the [wake files](#the-wake) in the folder `wake_files`.
2.  `report.txt`: Trajectory solution details.
3.  `log_[timestamp]_combined.txt`: Contains prior ranges and initial status.
4.  Initial data plots (to verify data loading): `*_LumLag_plot.png` with the light curve and the lag, and `*_measured_wake.png` with the [wake](#the-wake).

### Final Results
When finished, a `_results` folder is generated (e.g., `20191023_091225_results`).

**Key Files:**
* **`fit_plots/`**: Folder containing best-fit model images.
* **`*.json`**: Solution files compatible with the MetSim GUI.
* **`*_correlation_plot.png`**: Parameter correlations.
* **`*_posterior_bands_vs_height.png`**: Shows the range where most solutions lie (generated only if the backup file is created).
* **`fit_plots/*_{best_fit,mode,mean,median}_wake.png` and `*_wake_overview.png`**: Measured and simulated wake profiles for each posterior solution (best fit, mode, mean, and median), if the [wake](#the-wake) is present. `*_wake.png` shows up to 32 frames in a grid (fitted frames first), and `*_wake_overview.png` shows the fitted heights stacked vertically in the MetSim overview format.
* **`*_USG_light_curve.png`**: Light curve of a USG/CNEOS fireball in time, in place of the plots in height.
* **`*_rho_mass_weighted_distribution.png`**: Useful for multiple fragmentations; shows mass-weighted density.
* **`*_tau_distribution.png`**: Luminous efficiency ($\tau$) derived from photometric mass ($\tau = 2 E_{rad} / (m_{init} v_0^2)$).
* **`fit_plots/*_best_fit_lum_eff.png`**: Luminous efficiency of the best fit against height, of all light (weighted by the luminosity), the main fragment, the grains and the fragmentation entries. It comes from the efficiency model used in the simulation (`lum_eff_type`) and is not measured. It is the same plot as the one of the luminous efficiency in the MetSim GUI.
* **`posterior_backup.pkl.gz`**: A compressed archive containing comprehensive simulation data (samples, weights, best guesses, erosion dynamics).

---

## Programmatic Data Access

The `posterior_backup.pkl.gz` file contains detailed simulation data stored in a dictionary structure. This way the results can still be loaded if the `.dynesty` file cannot be opened on another computer. The results of nautilus are only taken from it if the priors are the same. All plots can be recreated from the backup file except for 2 plots from dynesty that require to open the original .dynesty file (i.e. _dynesty_runplot.png and _trace_plot.png).

### Structure of Backup Data
```python
backup_small = {
    "dynesty": {
        "file_name": file_name,  # event/run id

        "samples": [...],              # dynesty samples (nsamp, ndim)
        "importance_weights": [...],   # dynesty weights for samples
        "weights": [...],              # pipeline weights for samples

        "logl": [...],                 # log-likelihood per sample
        "logwt": [...],                # log-weights per sample
        "logz": [...],                 # evidence history (final = logz[-1])
        "logzerr": [...],              # evidence err history (or None)

        "niter": ...,                  # total iterations
        "ncall": ...,                  # total likelihood calls
        "eff": ...,                    # sampling efficiency (%)
        "summary": "...",              # summary text block

        "variables": [...],            # parameter names (matches samples columns)
        "flags_dict": {...},           # prior flags
        "fixed_values": {...},         # fixed params from .prior

        "median": [...],               # posterior median
        "mean": [...],                 # posterior mean
        "approx_modes": [...],         # approx posterior modes
        "95_CI_lower": [...],          # 95% CI lower
        "95_CI_upper": [...],          # 95% CI upper

        "rho_array": [...],            # rho per sample/sim
        "rho_mass_weighted_estimate": {...},  # rho stats [median][low95][high95]
        "const_backups": {...}         # extra physics diagnostics
    },
    "best_guess": {
            'luminosity': ..., "abs_magnitude": ..., "velocity": ..., "lag": ...
       }, # Best fit points
    "bands": {                        # Posterior bands for plotting
        "lum": ..., "mag": ..., "vel": ..., "lag": ...
    },
}
```

### Python Example: Loading Data
Use the following snippet to load and access the backup file:

```python
import gzip
import pickle
import os
import numpy as np

# Assuming 'name' is your filename and 'output_dir' is your path
backup_file = "20191023_091225_posterior_backup.pkl.gz"
file_path = os.path.join(output_dir, backup_file)

print(f"Using backup file: {backup_file}")

with gzip.open(file_path, "rb") as f:
    backup_small = pickle.load(f)

# Example: Accessing Mass Weighted Density (Rho)
rho_data = backup_small['dynesty']['rho_mass_weighted_estimate']
rho_median = rho_data['median']
rho_low = rho_data['low95']
rho_high = rho_data['high95']

print(f"Rho: {rho_median} (+{rho_high} / -{rho_low})")
```
