# NestedSamplerMetSim

**NestedSamplerMetSim** automates fitting of the erosion model in MetSimErosion to observed meteor data: light curves,
dynamics (lag) and, when available, the wake. Fits are done with nested sampling, using either dynesty
(https://dynesty.readthedocs.io/en/v3.0.0/) or nautilus (https://nautilus-sampler.readthedocs.io/).

## Table of Contents
- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Installation and Setup](#installation-and-setup)
- [Usage](#usage)
  - [Basic Command](#basic-command)
  - [Input Files](#input-files)
  - [Command Line Arguments](#command-line-arguments)
  - [Choosing the Sampler](#choosing-the-sampler)
  - [Choosing the Data to Fit](#choosing-the-data-to-fit)
  - [Lag Likelihood](#lag-likelihood)
  - [Earth's Rotation and Atmosphere](#earths-rotation-and-atmosphere)
  - [Camera File](#camera-file)
  - [Priors from a MetSim Fit JSON](#priors-from-a-metsim-fit-json)
  - [Refining the Priors with a Previous Posterior](#refining-the-priors-with-a-previous-posterior)
  - [Monitoring Progress](#monitoring-progress)
  - [Resuming Runs](#resuming-runs)
- [Configuration](#configuration)
  - [The Prior File](#the-prior-file)
  - [Advanced Configuration](#advanced-configuration)
- [Output Description](#output-description)
- [Programmatic Data Access](#programmatic-data-access)

---

## Overview

The tool searches the input path for observation files: trajectory `.pickle` files, USG/CNEOS light-curve `.txt`
files and MetSim `.json` files. Pickle files of the same event, in the same folder or in subfolders, are merged into
a single dataset. Each event is then fitted one after the other, and its results are saved in a separate folder.

**Key Features:**
* **Two samplers:** dynamic nested sampling with dynesty (default) or nautilus, selected with `--sampler`. Inputs,
  outputs and plots are the same for both (see [Choosing the Sampler](#choosing-the-sampler)).
* **Simulated relative to the ground:** MetSim simulates the meteor relative to the rotating atmosphere, with a
  density table from the NRLMSIS model over the whole simulation (see
  [Earth's Rotation and Atmosphere](#earths-rotation-and-atmosphere)).
* **Automated data fusion:** pickle trajectories of the same event are combined automatically by their time stamps.
* **Camera control:** a `.camera` file sets, per station, the zero-magnitude power `P_0m`, the frame rate, and if
  the station is used for the light curve, the lag, both, or neither.
* **Wake fitting:** when `wid_*.txt` wake files are found next to the pickle, the wake is added to the likelihood.
* **USG/CNEOS fireballs:** USG light-curve `.txt` files can be fitted (light curve only, coarser time step).
* **Priors from a MetSim fit:** a `.prior`/`.extraprior` pair centred on a manual MetSim fit `.json` can be generated
  automatically (`--metsim_json`).
* **Robust execution:** designed as a "run and forget" tool. If a run fails, the error is logged (the log file is
  renamed `error_log_...`), and the next event is processed.
* **Resume capability:** an interrupted run continues from its checkpoint (`.dynesty` or `_nautilus.h5`) without
  overwriting progress. Note: `.dynesty` files can fail to load on a different machine or a slightly different conda
  environment, so the `posterior_backup.pkl.gz` file is kept as a portable copy of the results.
* **MetSim JSON validation:** MetSim `.json` solutions can be used as input to test the method on synthetic data, with
  optional noise added. The log-likelihood of every MetSim `.json` found in the input folder is also computed,
  first with the initial noise guess and again at the end with the best-fit noise.

---

## System Requirements

* **Operating System:** **Linux is strongly recommended**.
    * *Note:* running on Windows is possible but discouraged, as the process may hang during long simulations. The
      per-simulation timeout only works on Linux.
* **Hardware:** the simulations are computationally intensive.
    * Typical runtime: **1 to 2 days** on 96 cores per meteor.
    * Complex cases (bright fireballs, wake fitting or bad data): up to **6 days** per event.
* On a SLURM cluster, the number of cores defaults to `SLURM_CPUS_PER_TASK` when `--cores` is not given.

## Installation and Setup

Install dynesty in the wmpl conda environment:
```text
pip install dynesty
```
For installation problems with dynesty see https://dynesty.readthedocs.io/en/v3.0.0/index.html

Nautilus is optional, and needed only with `--sampler nautilus` (its checkpoint file needs h5py):
```text
pip install nautilus-sampler h5py
```
Either sampler is enough on its own. Without dynesty, the results and plots of a nautilus run are still produced.

The atmosphere density table needs `pymsis>=0.13` (in the WMPL `requirements.txt`):
```text
pip install "pymsis>=0.13"
```

---

## Usage

### Basic Command
Give the path to the input folder with your data and, optionally, the output folder and prior file (a prior file
already in the input folder is found automatically).

```
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER" --output_dir "PATH_TO_OUTPUT_FOLDER" --prior "PATH_TO_PRIOR_FILE"
```

* **Input path:** a single file (`.pickle`, MetSim `.json` or USG `.txt`) or a folder searched recursively. Several
  paths can be separated by commas.
* **Output folder:** a folder named after each event is created in it. If not given, results are saved next to the
  input data.
* **Prior file:** Bayesian priors of the model parameters. Use one of the templates in `wmpl/Dynesty/priors` or write
  your own. If not given, the order of choice is: the first `.prior` file in the folder of the observation, then a
  prior generated from a MetSim fit `.json` in that folder (see
  [Priors from a MetSim Fit JSON](#priors-from-a-metsim-fit-json)), then the built-in default ranges (a modified
  single fragmentation model).

**Example with multiple inputs:**
```
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER_1,PATH_TO_INPUT_FOLDER_2" --output_dir "PATH_TO_OUTPUT_FOLDER" --prior "PATH_TO_PRIOR_FILE"
```
Putting both folders in one parent folder and giving the parent has the same effect, as long as the events have
different names. Events with the same name are merged (their camera data are combined).

### Input Files

| File | How it is found | Notes |
| :--- | :--- | :--- |
| `*_trajectory.pickle` | Any `.pickle` in the input path | Pickles of the same event are merged. |
| USG/CNEOS `.txt` | `.txt` with `usg` in the name and a `usg_intensity_data` block | Light curve only, `dt = 0.04 s`, 2 erosion bins per decade of mass, `lum_eff` fixed to the Brown et al. (2002) value unless set in the prior. |
| MetSim `.json` | Given as input | Generates a synthetic observation from the MetSim solution (used for validation). |
| `.prior` / `.extraprior` | `--prior` / `--extraprior`, else the first one in the observation folder | See [Configuration](#configuration). |
| `.camera` | `--camera`, else the first one in the observation folder | See [Camera File](#camera-file). |
| `wid_*.txt` | Any in the folder of the pickle (or a `wake_data_*.json` saved by an earlier run) | Wake data, see [Choosing the Data to Fit](#choosing-the-data-to-fit). |
| MetSim fit `.json` | `--metsim_json`, or a fit `.json` sharing the event name when no `.prior` is present | See [Priors from a MetSim Fit JSON](#priors-from-a-metsim-fit-json). |

### Command Line Arguments

| Flag | Description |
| :--- | :--- |
| `INPUT_PATH` | Folder(s) or file(s) to process, comma separated. Can be left out only with `--metsim_json`, to generate the prior files without running. |
| `--output_dir` | Folder where the results and logs are saved. Default: next to the input data. |
| `--prior` | Path to the `.prior` file. |
| `--extraprior` | Path to an `.extraprior` file with extra fragmentations (e.g. dust release, erosion height changes). |
| `--camera` | Path to a `.camera` file, or to a folder with one. Default: the first `.camera` file in the observation folder, otherwise the cameras are picked automatically (EMCCD/CAMO rules, see `-all`). |
| `--metsim_json` | Path to a MetSim fit `.json`: writes `<json name>.prior` and `<json name>.extraprior` next to it, centred on the fit, and uses them for the run. `--prior`/`--extraprior` then act as templates. |
| `--sampler` | `dynesty` (checkpoint `.dynesty`) or `nautilus` (checkpoint `_nautilus.h5`). Default: the sampler of the checkpoint already present, dynesty if there is none. |
| `--nlive` | Number of live points. Default: 500 for dynesty, 2000 for nautilus. |
| `--fit_data` | Data used in the likelihood: `auto` (default, all available: `lum`, `lag` and `wake` if present) or a list such as `lum,lag`, `lum` (e.g. USG fireballs) or `wake`. The noise of the data not fitted is not sampled. Overrides `-NoWake`. |
| `-NoWake` | Do not use the wake data, even if present. Has no effect when `--fit_data` is not `auto`. |
| `-forcewake` | Compute the wake heights from the main trajectory pickle, mapping the wid site IDs (e.g. `wid_01_...` to `01T`) to the station at the same site, so no extra pickle with the wid site IDs is needed. |
| `--noise_wake_limit` | Wake x coordinate (m) where the noise tail starts. Also the wake likelihood cut-off with `--region_method threshold`. Default: `-100`. |
| `--region_method` | How the wake noise tail and cut-off are found: `threshold` (default) uses `--noise_wake_limit` at every height, `adaptive` estimates a cut-off at each height. |
| `--lum_noise_method` | How `noise_lum` is estimated when it is not in the prior: `snr` (SNR based, inverse gamma prior), `scatter` (flat prior between the luminosity scatter at the start and at the end of the light curve), or `auto` (default: `snr` for pickles, `scatter` for USG files). |
| `-normLogL` | Weight each likelihood term (lum, lag, wake) by `N_ref/N_k`, with `N_ref` the mean number of points of the terms used, so every data type has the same weight. The total number of points, and so the width of the posterior, is kept. Without it, lum and lag are not weighted, and the wake is weighted by `(N_lum + N_lag)/N_wake`. |
| `--priorposteriorupdate` | Path to a `.prior` file. Narrows the priors to the 95% credible intervals of the existing run in the output folder, merges them with this file, and starts a new run. See [Refining the Priors](#refining-the-priors-with-a-previous-posterior). |
| `--pick_pos` | Pick position in the meteor frame, any value from `0` to `1`: `0` leading edge picks (default), `0.5` centroid of the entire meteor, `1` trailing edge. The heights of the light curve are moved by this fraction of the height step between frames. |
| `--lag_likelihood` | `lag` (default) or `length`, see [Lag Likelihood](#lag-likelihood). |
| `--notimeoffset` | Only with `--lag_likelihood length`: pass the simulation through the first lag point, instead of fitting the time at which it passes that height. |
| `--atm` | NRLMSIS model of the atmosphere density table: `2.1` (default), `2.0` or `00` (NRLMSISE-00). |
| `--atmtime` | UTC time at which the atmosphere is evaluated, `YYYYMMDD-HHMMSS`. Default: the reference time of the data. |
| `--atmsw` | Solar and geomagnetic activity of the MSIS model: `real` (default, measured F10.7 and Ap of the date, downloaded from CelesTrak) or `constant` (F10.7 = 150, Ap = 4). |
| `--cores` | Number of CPU cores. Default: `SLURM_CPUS_PER_TASK` if set, otherwise all available cores. |
| `-all` | Merge the data of all cameras. Only needed when EMCCD and CAMO narrow- and wide-field data are all present. By default, the light curve comes from EMCCD, or else CAMO narrow-field combined with wide-field. The lag comes from CAMO narrow-field, then EMCCD, then CAMO wide-field. Ignored when a `.camera` file is used. |
| `-new` | Start a new run instead of resuming from an existing checkpoint in the output folder. |
| `-plot` | Only make the plots from the current checkpoint (or from `posterior_backup.pkl.gz`) without sampling. Useful to check the data loading, or the progress of a running job. |
| `-progr` | Print the sampler progress line during the run (off by default from the command line). |
| `-NoBackup` | Skip writing `posterior_backup.pkl.gz` at the end of a run. Saves about 5-20 minutes if the extended data are not needed. An existing backup file is never regenerated. |

### Choosing the Sampler

```
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER" --sampler nautilus --nlive 2000
```
Without `--sampler`, each event uses the sampler of the checkpoint found in its folder (`.dynesty` or
`_nautilus.h5`), so mixed folders can be re-plotted or resumed with one command. All post-processing (plots, JSON
fits, backup file) is the same for both samplers.

**Notes on nautilus** (from the test runs so far):
* It is faster for faint meteors, where it speeds up the computation by about an order of magnitude compared with
  dynesty.
* It does not yet seem to work well with fireball data. Use dynesty for fireballs.
* Its checkpoint (`_nautilus.h5`) stores more data and is usually about an order of magnitude larger than a
  `.dynesty` file, so saving the state is less efficient. Keep this in mind for the disk space of large batches.
* The dynesty run plot is not made for nautilus runs, and the trace plot has no connected traces, as both need the
  dynesty live-point history.

### Choosing the Data to Fit

By default, every data type available is fitted: light curve (`lum`), lag (`lag`) and, when `wid_*.txt` files are
found, the wake (`wake`). Some examples:

```
# Light curve only (e.g. USG fireballs or poor dynamics)
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH" --fit_data lum

# Light curve and lag, ignoring the wake files
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH" --fit_data lum,lag

# Give every data type the same weight in the likelihood
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH" -normLogL
```

With `--fit_data auto`, the wake is fitted whenever wake files are found. If the `.prior` file has no wake
parameters (`noise_wake`, `wake_norm`, `wake_align`), the wake plots of the best fit are made with both the peak and
the area normalizations. When the wake is excluded (`--fit_data` without `wake`), the wake files are not used.

### Lag Likelihood

The lag of the leading fragment is compared with the observations in one of two ways, chosen with
`--lag_likelihood`:

* **`lag` (default):** the observed heights are mapped onto the simulated lag of the leading fragment, computed with
  the same initial speed as the observed lag (`lag = length - v_init*time`), and the simulated lag is zeroed at the
  first lag point. A simulation that does not reach all the observed lag points is rejected.
* **`length`:** the simulated lengths are compared with the observed ones at the observed times. The time at which
  the simulation passes the height of the first lag point is fitted to all the lengths of every simulation, so an
  error on the first point does not shift the whole lag. The fitted offset is written in the results and in the
  saved JSON files (`lag_time_offset`). With `--notimeoffset`, the simulation passes exactly through the first point.

With both, only the part of the simulation where the leading fragment descends is used: if the leading fragment
ends and a fragment behind it takes the lead higher up, the simulation is cut at that point instead of being
interpolated back up. The light curve is cut in the same way. Frames of an integrated light curve after the end of
the simulation are scored as dark (0 W), so simulations that end too early are penalized, not rewarded.

### Earth's Rotation and Atmosphere

The trajectory solver gives the initial speed and zenith angle in the inertial frame, while the meteor moves through
an atmosphere that rotates with the Earth. The sampled `v_init` and `zenith_angle` stay inertial, as in the
trajectory, and each simulation is converted to the ground frame by the speed of the Earth's rotation along the
path (`v_rotation`, a few tens to a few hundred m/s). The rotation is added back to the simulated lengths and speeds
before they are compared with the observations, and it is saved as `v_rotation` in the JSON files, which then open
in the MetSim GUI in the same frame. The photometric mass guess uses the average speed relative to the ground.

A run made this way writes a marker file `<checkpoint>.ground_frame` next to its checkpoint (copied with it to the
output folder), and the backup file records `ground_frame`. Checkpoints made with older versions have no marker:
`-plot` replays their samples as they were made (inertial frame, polynomial atmosphere) and prints a note, while
resuming them is refused (start again with `-new`).

The atmosphere density is a table computed with NRLMSIS over the whole height range of the simulation, instead of
the polynomial fitted over the observed heights. The polynomial (`dens_co`) is still computed and saved. The model,
time and space weather are set with `--atm`, `--atmtime` and `--atmsw`. If the space weather cannot be downloaded,
a warning is printed and constant values are used.

### Camera File

A `.camera` file gives the settings of each station in blocks of `key = value` lines, separated by an empty line:

```properties
# Camera file

ID = 1G,2G,1F,2F
P_0m = 935
fps = 32
data = lum

ID = 1K,2K
P_0m = 840
fps = 80
data = lum

ID = 1T,2T
P_0m = 840
fps = 80
data = lag
```

* `ID`: comma separated station IDs. A station matches an ID exactly (case insensitive), or when the ID is part of
  its name (e.g. `1T` matches `01T` and `01T'-Mirfit`).
* `P_0m`: power of a zero magnitude meteor (W). Optional.
* `fps`: frame rate. Optional, otherwise computed from the median time between frames.
* `data`: `lum`, `lag`, `lum,lag` (or `both`), or `none`.
* **Stations of the trajectory not listed in the `.camera` file are not used.**
* The `.camera` file has priority over `-all` and over the `P_0m`/`fps` lines of the `.prior` file. A `P_0m` fixed in
  the prior is replaced by the camera value.
* Different stations may have different frame rates. The light curve integration uses the frame rate of each point.
* If no station has `data = lag`, the lag is not fitted.

The `.camera` file used is copied to the output folder.

### Priors from a MetSim Fit JSON

To explore the posterior around a manual MetSim fit, generate the priors from its `.json`:

```
# Only write <json name>.prior and <json name>.extraprior next to the json
python -m wmpl.Dynesty.NestedSamplerMetSim --metsim_json "PATH/EVENT_sim_fit_latest.json"

# Write them and run the fit
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER" --metsim_json "PATH/EVENT_sim_fit_latest.json"
```

Without templates, the usual ranges are used around the JSON values, only for the active parts of the fit (erosion,
erosion change, disruption). Each fragmentation entry of the JSON becomes a block of the `.extraprior` (height +/- 3
km, number fixed). JSON values that differ from what the run would use anyway are fixed, so the run reproduces the
JSON. `P_0m` is fixed to the JSON value (a `.camera` file still has priority).

With `--prior` and/or `--extraprior` the given files act as templates, with the usual prior syntax:
* `name, nan, fix` or `name, value, fix`: fixed to the JSON value.
* `name, nan, nan[, log]`: range around the JSON value (`x0/2` to `2*x0`, or one decade below and above for `log`).
* `name, min, max[, flags]`: `x0` in the expressions is the JSON value, e.g. `erosion_coeff, x0/100, x0*100, log`.
  A numeric range that does not contain the JSON value is re-centred on it.
* `norm`/`invgamma` with `nan`: the mean/mode is the JSON value.

The `.extraprior` is always written (empty when the JSON has no fragmentation), so that no other `.extraprior` in
the observation folder is picked up.

If no `.prior` is found in an observation folder, a MetSim fit `.json` in that folder whose name starts like the
observation (up to the second `_`, e.g. `EN040326_201155`) is used the same way. A file with `latest` in the name
is preferred.

### Refining the Priors with a Previous Posterior

```
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER" --priorposteriorupdate "PATH_TO_PRIOR_FILE"
```
Reads the run already in the output folder, narrows each bound to its 95% credible interval (with 10% padding), and
merges it with the given `.prior` file into a new prior. When the checkpoint is in the output folder it is renamed
`<event>_initial_priors.dynesty` (or `_initial_priors_nautilus.h5`), so the sampling starts again with the new
priors. With `-plot` nothing is sampled, because the old checkpoint no longer matches the new bounds.

### Monitoring Progress
Run with `-progr` to print the dynesty status line:

```text
328433it [59:38:25,  7.78s/it, batch: 3 | bound: 4 | nc: 97 | ncall: 2878565 | eff(%):  0.971 | loglstar: -437.933 < -436.032 < -432.656 | logz: -472.176 +/-  0.219 | stop:  1.179]
```

* **`328433it`**: total number of accepted **iterations** so far.
* **`59:38:25`**: **elapsed wall time**. **`7.78s/it`**: **average time per iteration**.
* **`batch: 3`**: **dynamic nested sampling batch** index (dynesty may add batches of live points to refine the
  solution).
* **`bound: 4`**: current **bounding region** used to draw proposals.
* **`nc: 97`**: number of **likelihood calls needed to accept the last sample** (higher = harder to find a valid
  point).
* **`ncall: 2878565`**: **total number of log-likelihood evaluations** (main driver of runtime).
* **`eff(%): 0.971`**: **sampling efficiency** (accepted samples per likelihood call, in percent).
* **`loglstar: -437.933 < -436.032 < -432.656`**: **log-likelihood bounds** of the current batch. The middle value
  is the current threshold new samples must exceed.
* **`logz: -472.176 +/- 0.219`**: current **log-evidence** and its **uncertainty**.
* **`stop: 1.179`**: **stopping metric**. Dynesty stops when it drops below the stopping threshold.

More in: https://dynesty.readthedocs.io/en/v3.0.0/quickstart.html

**To visualize intermediate results** without interrupting the run:
```
python -m wmpl.Dynesty.NestedSamplerMetSim "PATH_TO_INPUT_FOLDER" -plot
```
This writes the plots of the current state to the output folder and updates the `log_` file with the current
statistics.

### Resuming Runs
If a run is interrupted, run the same command again with the same output folder. The checkpoint (`.dynesty` or
`_nautilus.h5`) is found, and the run continues. Use `-new` to start over instead.

---

## Configuration

### The Prior File
The `.prior` file defines the range and distribution of each parameter.

**Format:**
`Variable_Name, Min/Sigma/Alpha, Max/Mean/Mode, Option`

* Lines starting with `#` are comments.
* Numpy functions (e.g. `np.pi`) can be used in the expressions, together with these helper variables computed from
  the observations:

| Variable | Meaning |
| :--- | :--- |
| `h_beg`, `h_end` | Begin and end height (m), the highest and lowest observed points |
| `h_peak` | Height of the peak luminosity (m) |
| `h_beg_wake`, `h_end_wake` | Begin and end height of the wake data (m) |
| `v_0`, `m_0`, `zc_0` | Initial guesses of the speed (m/s), mass (kg) and zenith angle (rad) |
| `n_lag0`, `n_lum0`, `n_wake0` | Initial guesses of the lag, luminosity and wake noise |
| `peak_lum`, `low_lum` | Peak and lowest observed luminosity (W) |
| `x0` | Only with `--metsim_json` templates: the value of the MetSim fit |

**Distribution Options:**
* **(default)**: uniform between Min and Max.
* `nan`: use the default range, or estimate the most likely value from the data (e.g. for `v_init`,
  `zenith_angle`).
* `norm`: normal distribution, the inputs are `Sigma` and `Mean` (recommended for speed or zenith angle).
* `invgamma`: inverse gamma distribution, the inputs are `Alpha` and `Mode` (recommended for noise, peaks at the
  mode with a long tail).
* `log`: sample the log10 of the range. Use for priors spanning several orders of magnitude.
* `fix`: fix the parameter to the first value.

**Example Configuration:**

```properties
# name var, min/sigma/alpha, max/mean/mode, options

v_init, 500, nan, norm              # Velocity [m/s] (Gaussian)
zenith_angle, nan, fix              # Zenith angle [rad] (Fixed)
m_init, nan, nan                    # Initial mass [kg]
rho, 10, 4000                       # Density [kg/m^3]
sigma, 0.001/1e6, 0.05/1e6          # Ablation coeff [kg/J]
erosion_height_start, nan, nan      # erosion_height_start [m]
erosion_coeff, 0.0, 1e-6, log       # erosion_coeff [kg/J] (np.log10 applied)
erosion_mass_index, 1, 3            # erosion_mass_index [-]
erosion_mass_min, 5e-12, 1e-9, log  # erosion_mass_min [kg] (np.log10 applied)
erosion_mass_max, 1e-10, 1e-7, log  # erosion_mass_max [kg] (np.log10 applied)
noise_lag, 10, nan, invgamma        # Lag noise [m] (Inverse Gamma)
noise_lum, 5, nan, invgamma         # Luminosity noise [J/s]
```

The same with helper variables:
```properties
# name var, min/sigma/alpha, max/mean/mode, options

v_init, 500, v_0, norm              # Velocity [m/s] (Gaussian)
zenith_angle, zc_0, fix             # Zenith angle [rad] (Fixed)
m_init, 10**(np.floor(np.log10(m_0)-1)), 2*10**(np.floor(np.log10(m_0)+1))  # Initial mass [kg]
rho, 10, 4000, log                  # Density [kg/m^3] (Log10 applied)
sigma, 0.001/1e6, 0.05/1e6          # Ablation coeff [kg/J]
erosion_height_start, h_beg-100-(h_beg - h_peak)/2, h_beg + 100+(h_beg - h_peak)/2 # erosion_height_start [m]
erosion_coeff, 0.0, 1e-6, log       # erosion_coeff [kg/J] (np.log10 applied)
erosion_mass_index, 1, 3            # erosion_mass_index [-]
erosion_mass_min, 5e-12, 1e-9, log  # erosion_mass_min [kg] (np.log10 applied)
erosion_mass_max, 1e-10, 1e-7, log  # erosion_mass_max [kg] (np.log10 applied)
noise_lag, 10, n_lag0, invgamma     # Lag noise [m] (Inverse Gamma)
noise_lum, 5, n_lum0, invgamma      # Luminosity noise [J/s] (Inverse Gamma)
```

When the wake is fitted, its noise is sampled as `noise_wake` (e.g. `noise_wake, 5, n_wake0, invgamma`).

**Notes on Specific Settings:**
* **Fragmentation:** to disable the second fragmentation, remove its parameters from the prior file (its height is
  then set to 1 m, which disables it).
* **Simulation settings:** `dt`, `erosion_bins_per_10mass` and `lum_eff_type` fixed in the prior file override the
  values chosen by the code (by default `dt` is 0.005 s above 30 km/s, 0.01 s below, and 0.04 s for USG; and
  `lum_eff_type` is 5). The log lists all the simulation values that are not in the prior file.
* **Camera settings:** for non-standard cameras without a `.camera` file, fix the zero magnitude power and the frame
  rate (shared by all the cameras):
    ```properties
    P_0m,840,fix
    fps,20,fix
    ```

### Advanced Configuration
For more flexibility, use `--extraprior` with a specialised file. It allows tuning of over 30 variables, including
dust release and erosion height changes (useful for fireballs or to add a third fragmentation).
* *Warning:* too many variables (>30) may prevent the sampler from converging.

---

## Output Description

### Initial Output
At the start, the tool creates the output folder with:
1.  Copies of the input pickle, prior, extraprior and camera files.
2.  `report.txt`: trajectory solution details.
3.  `log_<event>.txt`: prior ranges, the simulation values not in the prior file, the lag likelihood, the
    atmosphere model, and the initial status.
4.  `obs_data_<event>.json`: the observation data as loaded.
5.  `wake_data_<event>.json`: the wake data as loaded (if any). It can replace the `wid_*.txt` files in later runs.
6.  Initial plots of the data, and of every MetSim `.json` found compared with the observations (`json_plots/`).

### Final Results
At the end, a `_results` folder is created (e.g. `20191023_091225_results`).

**Key Files:**
* **`fit_plots/`**: best-fit model plots (best guess, mean, median, mode).
* **`*.json`**: solutions that can be opened in the MetSim GUI.
* **`*_correlation_plot.png`**: parameter correlations.
* **`*_posterior_bands_vs_height.png`**: range where most solutions lie (only made with the backup file).
* **`*_rho_mass_weighted_distribution.png`**: mass-weighted density, useful with several fragmentations.
* **`*_tau_distribution.png`**: luminous efficiency ($\tau$) from the photometric mass
  ($\tau = 2 E_{rad} / (m_{init} v_0^2)$).
* **Wake plots** (when wake data are present): overview of the observed and simulated wake, and the residuals of the
  best fit.
* **`posterior_backup.pkl.gz`**: compressed archive with the complete results (samples, weights, best guesses,
  erosion dynamics).
* **`<checkpoint>.ground_frame`**: marker that the run was simulated relative to the ground (see
  [Earth's Rotation and Atmosphere](#earths-rotation-and-atmosphere)).

---

## Programmatic Data Access

The `posterior_backup.pkl.gz` file stores the results in a dictionary. It can be opened on any machine, even when
the `.dynesty` file cannot. All plots can be remade from it, except two that need the original `.dynesty` file
(`_dynesty_runplot.png` and `_trace_plot.png`). The structure is the same for both samplers.

### Structure of Backup Data
```python
backup_small = {
    "dynesty": {
        "file_name": file_name,        # event/run id

        "samples": [...],              # samples (nsamp, ndim)
        "importance_weights": [...],   # sampler weights of the samples
        "weights": [...],              # pipeline weights of the samples

        "logl": [...],                 # log-likelihood per sample
        "logwt": [...],                # log-weights per sample
        "logz": [...],                 # evidence history (final = logz[-1])
        "logzerr": [...],              # evidence error history (or None)

        "niter": ...,                  # total iterations
        "ncall": ...,                  # total likelihood calls
        "eff": ...,                    # sampling efficiency (%)
        "summary": "...",              # summary text block

        "variables": [...],            # parameter names (match the sample columns)
        "flags_dict": {...},           # prior flags
        "fixed_values": {...},         # fixed parameters from the .prior

        "median": [...],               # posterior median
        "mean": [...],                 # posterior mean
        "approx_modes": [...],         # approximate posterior modes
        "95_CI_lower": [...],          # 95% CI lower
        "95_CI_upper": [...],          # 95% CI upper

        "rho_array": [...],            # rho per sample/sim
        "rho_mass_weighted_estimate": {...},  # rho stats [median][low95][high95]
        "const_backups": {...},        # extra physics diagnostics
        "ground_frame": True,          # simulated relative to the ground (False for older runs)
    },
    "best_guess": {
            "luminosity": ..., "abs_magnitude": ..., "velocity": ..., "lag": ...
       },                              # best fit points
    "bands": {                         # posterior bands for plotting
        "lum": ..., "mag": ..., "vel": ..., "lag": ...
    },
}
```

### Python Example: Loading Data

```python
import gzip
import pickle
import os

# Assuming 'output_dir' is the results folder
backup_file = "20191023_091225_posterior_backup.pkl.gz"
file_path = os.path.join(output_dir, backup_file)

with gzip.open(file_path, "rb") as f:
    backup_small = pickle.load(f)

# Example: mass weighted density (rho)
rho_data = backup_small['dynesty']['rho_mass_weighted_estimate']
print(f"Rho: {rho_data['median']} (95% CI {rho_data['low95']} - {rho_data['high95']})")
```
