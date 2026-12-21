"""
Nested sampling with Dynesty and Nautilus for MetSim meteor data, generate plots and tables 
for given trajectory.pickle file or generate new observation from metsim.json solution file
for EMCCD and CAMO cameras.

Author: Maximilian Vovk
Date: 2025-02-25
"""


import base64
import copy
import datetime
import gzip
import io
import json
import math
import multiprocessing
import os
import pickle
import re
import shutil
import signal
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Iterator
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed


import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import gaussian_filter as norm_kde
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit, minimize
from scipy.stats import norm, invgamma
# Import the correct scipy.integrate.simpson function
try:
    from scipy.integrate import simps as simpson
except ImportError:
    from scipy.integrate import simpson as simpson
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import matplotlib.cm as cm
from matplotlib.ticker import MaxNLocator, ScalarFormatter, FormatStrFormatter
from matplotlib.colors import Normalize
import matplotlib.gridspec as gridspec

try:
    import dynesty
    from dynesty import plotting as dyplot
    from dynesty.utils import quantile as _quantile
    DYNESTY_FOUND = True
except ImportError:
    print("Dynesty package not found. Install dynesty to use the Dynesty functions.")
    DYNESTY_FOUND = False

try:
    import nautilus
    from scipy.special import logsumexp
    NAUTILUS_FOUND = True
except ImportError:
    NAUTILUS_FOUND = False

if not DYNESTY_FOUND:
    # Minimal stand-ins for the dynesty.utils helpers used in post-processing,
    # so a nautilus-only install can still produce the results and plots.
    def _quantile(x, q, weights=None):
        x = np.atleast_1d(x)
        q = np.atleast_1d(q)
        if weights is None:
            return np.percentile(x, list(100.0 * q))
        weights = np.atleast_1d(weights)
        idx = np.argsort(x)
        sw = weights[idx]
        cdf = np.cumsum(sw)[:-1]
        cdf /= cdf[-1]
        cdf = np.append(0, cdf)
        return np.interp(q, cdf, x[idx]).tolist()

    def _resampleEqual(samples, weights, rstate=None):
        rstate = np.random.default_rng() if rstate is None else rstate
        nsamples = len(weights)
        positions = (rstate.random() + np.arange(nsamples)) / nsamples
        cumulative_sum = np.cumsum(weights)
        cumulative_sum /= cumulative_sum[-1]
        idx = np.searchsorted(cumulative_sum, positions)
        return samples[rstate.permutation(np.minimum(idx, nsamples - 1))]
else:
    _resampleEqual = dynesty.utils.resample_equal

# Nested sampling backends selectable with --sampler, and the checkpoint file
# suffix each one writes (nautilus requires an HDF5 '.h5' extension).
SAMPLER_FILE_EXT = {"dynesty": ".dynesty", "nautilus": "_nautilus.h5"}

from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults, loadConstants, saveConstants, loadWakeFile, plotWakeOverview, WakeContainter, loadUSGInputFile
from wmpl.MetSim.MetSimErosion import energyReceivedBeforeErosion
from wmpl.MetSim.MetSimErosion import Constants, runSimulation, zenithAngleAtSimulationBegin
from wmpl.MetSim.ML.GenerateSimulations import MetParam, generateErosionSim, saveProcessedList
from wmpl.Utils.Math import lineFunc, meanAngle, mergeClosePoints
from wmpl.Utils.Physics import calcMass, dynamicPressure, calcRadiatedEnergy
from wmpl.Utils.TrajConversions import J2000_JD, date2JD
from wmpl.Utils.AtmosphereDensity import fitAtmPoly
from wmpl.Utils.Pickling import loadPickle
from wmpl.MetSim.MetSimErosionCyTools import luminousEfficiency


class TimeoutException(Exception):
    """Custom exception for timeouts."""
    pass

def timeoutHandler(signum, frame):
    raise TimeoutException("Function execution timed out")


# create a txt file where you save everything that has been printed
class Logger(object):
    def __init__(self, directory=".", filename="log.txt"):
        self.terminal = sys.stdout
        os.makedirs(directory, exist_ok=True)  # <-- add exist_ok=True
        filepath = os.path.join(directory, filename)
        self.log = open(filepath, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # This might be necessary as stdout could call flush
        self.terminal.flush()

    def close(self):
        # Close the log file when done
        self.log.close()


def jsonDefault(o):
    # numpy arrays -> lists
    if isinstance(o, np.ndarray):
        return o.tolist()

    # numpy scalars -> python scalars
    if isinstance(o, (np.integer, np.floating, np.bool_)):
        return o.item()

    # sets -> lists
    if isinstance(o, set):
        return list(o)

    # custom objects -> dict (best effort)
    if hasattr(o, "__dict__"):
        return vars(o)

    # last resort (keeps the dump from crashing)
    return str(o)



def meteorAbsMagnitudeToApparent(abs_mag, distance):
    """ Calculate apparent magnitude from absolute magnitude and distance.

    Either a single set of values can be given (i.e. every argument is a float number), or all arguments
    must be numpy arrays.

    Arguments:
        abs_mag: [float or ndarray] Absolute magnitude of the meteor.
        distance: [float or ndarray] Distance to the meteor (meters).

    Return:
        apparent_mag: [float or ndarray] Apparent magnitude.

    """

    return 5*np.log10(distance/100000) + abs_mag


def _prepUniqueSorted(x, y):
    o = np.argsort(x)
    x = np.asarray(x)[o]
    y = np.asarray(y)[o]
    _, ui = np.unique(x, return_index=True)
    return x[ui], y[ui]

def buildGlobalTimeAxis(
    data,
    height_key="height",
    time_key="time",
    station_key="flag_station",
    length_key="length",     # optional in data
    lag_key="lag",           # optional in data
    v_init=None,             # if given, recompute lag = length - v_init*time
    min_overlap_pts=8,
    offset_tol=2e-3,):
    """ Align station clocks to the station that starts at the highest altitude.

    If length exists, also align length and re-zero it at the same global start.
    If v_init is provided and length exists, recompute lag from (length,time).

    Arguments:
        data: [dict] Dictionary containing the observation data (height, time, station, etc.).

    Keyword arguments:
        height_key: [str] Key for height data. "height" by default.
        time_key: [str] Key for time data. "time" by default.
        station_key: [str] Key for station identifiers. "flag_station" by default.
        length_key: [str] Key for length data. "length" by default.
        lag_key: [str] Key for lag data. "lag" by default.
        v_init: [float] Initial velocity. If provided, lag is recomputed. None by default.
        min_overlap_pts: [int] Minimum number of overlapping points required for alignment. 8 by default.
        offset_tol: [float] Offset tolerance for time alignment. 2e-3 by default.

    Return:
        out: [dict] Updated data dictionary with aligned time (and optionally length/lag).
        did_align: [bool] True if alignment was performed.

    """
    out = {k: np.asarray(v) for k, v in data.items()}
    h = out[height_key].astype(float)
    t = out[time_key].astype(float)
    s = out[station_key]

    stations = np.unique(s)
    if stations.size <= 1:
        # sort by time + set t0 at first finite
        idx = np.argsort(t)
        out = {k: np.asarray(v)[idx] for k, v in out.items()}
        return out, False

    # Reference station = highest max height
    maxh = {st: np.nanmax(h[s == st]) for st in stations}
    ref = max(maxh, key=maxh.get)

    # ref t(h)
    href, tref = _prepUniqueSorted(h[s == ref], t[s == ref])
    href_min, href_max = np.nanmin(href), np.nanmax(href)
    def refOfH(hq): return np.interp(hq, href, tref)

    # need alignment?
    need_align = False
    for st in stations:
        if st == ref:
            continue
        hs, ts = _prepUniqueSorted(h[s == st], t[s == st])
        h_lo = max(href_min, np.nanmin(hs))
        h_hi = min(href_max, np.nanmax(hs))
        if h_hi <= h_lo:
            continue
        h_match = hs[(hs >= h_lo) & (hs <= h_hi)]
        if h_match.size < min_overlap_pts:
            continue
        dt = refOfH(h_match) - np.interp(h_match, hs, ts)
        if np.abs(np.nanmedian(dt)) > offset_tol:
            need_align = True
            break

    # Align time (and optionally length/lag)
    if need_align:
        t_new = t.copy()

        # If we have length, we will align it too
        has_length = (length_key in out)
        L_new = out[length_key].astype(float).copy() if has_length else None

        for st in stations:
            if st == ref:
                continue
            ms = (s == st)
            hs, ts = _prepUniqueSorted(h[ms], t[ms])

            h_lo = max(href_min, np.nanmin(hs))
            h_hi = min(href_max, np.nanmax(hs))
            if h_hi <= h_lo:
                continue

            h_match = hs[(hs >= h_lo) & (hs <= h_hi)]
            if h_match.size < min_overlap_pts:
                h_match = np.array([h_lo, h_hi], dtype=float)

            # time offset
            offset_t = np.nanmedian(refOfH(h_match) - np.interp(h_match, hs, ts))
            t_new[ms] = t[ms] + offset_t

            # length offset (match length(h) on overlap)
            if has_length:
                href2, Lref = _prepUniqueSorted(h[s == ref], out[length_key][s == ref])
                def lrefOfH(hq): return np.interp(hq, href2, Lref)

                hs2, Ls = _prepUniqueSorted(h[ms], out[length_key][ms])
                offset_L = np.nanmedian(lrefOfH(h_match) - np.interp(h_match, hs2, Ls))
                L_new[ms] = out[length_key][ms] + offset_L

        out[time_key] = t_new
        if has_length:
            out[length_key] = L_new

        # Global start = reference station top point (highest height)
        ref_mask = (s == ref)
        idx_ref_top = np.nanargmax(h[ref_mask])

        t0 = out[time_key][ref_mask][idx_ref_top]
        out[time_key] = out[time_key] - t0

        if has_length:
            L0 = out[length_key][ref_mask][idx_ref_top]
            out[length_key] = out[length_key] - L0

        # Recompute lag consistently if possible
        if has_length and (v_init is not None):
            out[lag_key] = out[length_key] - (float(v_init)*out[time_key])
        elif lag_key in out:
            # at least re-zero lag at the same global start
            lag0 = out[lag_key][ref_mask][idx_ref_top]
            out[lag_key] = out[lag_key] - lag0

    # Finally sort by time (required for integration)
    idx = np.argsort(out[time_key])
    out = {k: np.asarray(v)[idx] for k, v in out.items()}

    # Drop duplicate times
    tt = out[time_key]
    _, keep = np.unique(tt, return_index=True)
    keep = np.sort(keep)
    out = {k: np.asarray(v)[keep] for k, v in out.items()}

    return out, need_align



_WAKE_ANALYSIS_FIELDS = (
    "noise_wake",
    "noise_region_start_x",
    "logl_len_max",
    "region_method",
    "noise_region_used",
)


def _wakeContainerHeight(wake_container):
    """Return the representative height of a wake container."""
    try:
        return float(wake_container.points[0].ht)
    except (AttributeError, IndexError, TypeError, ValueError):
        return np.nan


def _resolveWakeValue(value, wake_containers, ht_ref, altitudes=None,
                        container_attr=None, default=None):
    """Resolve a scalar or per-height wake value at ``ht_ref``.

    ``value`` may be a scalar, a one-element array, or an array containing one
    value per wake height. When ``value`` is None, the value is read directly
    from the nearest wake container using ``container_attr``.
    """
    wake_containers = list(wake_containers or [])
    wake_heights = np.array([_wakeContainerHeight(wc) for wc in wake_containers], dtype=float)

    if wake_heights.size and np.any(np.isfinite(wake_heights)):
        container_idx = int(np.nanargmin(np.abs(wake_heights - float(ht_ref))))
    else:
        container_idx = 0

    # An explicit scalar/array takes priority over stored metadata.
    if value is not None:
        try:
            arr = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            arr = np.asarray([], dtype=float)

        if arr.ndim == 0:
            resolved = float(arr)
            return resolved if np.isfinite(resolved) else default

        arr = arr.reshape(-1)
        if arr.size == 1:
            resolved = float(arr[0])
            return resolved if np.isfinite(resolved) else default

        if altitudes is not None:
            try:
                altitude_arr = np.asarray(altitudes, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                altitude_arr = np.asarray([], dtype=float)

            if altitude_arr.size == arr.size and np.any(np.isfinite(altitude_arr)):
                idx = int(np.nanargmin(np.abs(altitude_arr - float(ht_ref))))
                resolved = float(arr[idx])
                return resolved if np.isfinite(resolved) else default

        if arr.size == len(wake_containers) and arr.size:
            resolved = float(arr[container_idx])
            return resolved if np.isfinite(resolved) else default

    # Read the value directly from the closest wake container.
    if container_attr and wake_containers:
        resolved = getattr(wake_containers[container_idx], container_attr, None)
        try:
            resolved = float(resolved)
        except (TypeError, ValueError):
            resolved = np.nan
        if np.isfinite(resolved):
            return resolved

    return default


def _wakeResultArrays(results, value_key):
    """Extract one result value and its altitude from result dictionaries."""
    if not isinstance(results, (list, tuple)):
        return None, None

    values = []
    heights = []
    for result in results:
        if not isinstance(result, dict) or value_key not in result:
            continue
        values.append(result.get(value_key, np.nan))
        heights.append(result.get("ht_m", np.nan))

    if not values:
        return None, None

    return np.asarray(values, dtype=float), np.asarray(heights, dtype=float)


def _attachWakeAnalysisToContainers(wake_containers, results, region_method):
    """Attach noise and LogL-region metadata directly to each wake container."""
    result_lookup = {
        (int(result["site_id"]), int(result["frame_n"])): result
        for result in results
        if isinstance(result, dict) and "site_id" in result and "frame_n" in result
    }

    for wake_container in wake_containers:
        key = (int(wake_container.site_id), int(wake_container.frame_n))
        result = result_lookup.get(key)
        if result is None:
            continue

        wake_container.noise_wake = result.get("noise_median_abs_resid", np.nan)
        wake_container.noise_region_start_x = result.get("noise_start_x", np.nan)
        wake_container.logl_len_max = result.get("logl_len_max", np.nan)
        wake_container.region_method = region_method
        wake_container.noise_region_used = result.get("region_used", region_method)


###############################################################################
# Function: plotting function
###############################################################################

def plotJSONDataVsObs(obs_data, out_folder, best_noise_lum=0, best_noise_lag=0, best_noise_wake=0, wake_data=None):
    """ Plot data from json files in the output folder against observations.

    The real LogL is computed with the best noise levels if provided. Initially is defined as guess.

    Arguments:
        obs_data: [object] Object containing the observational data.
        out_folder: [str] Path to the output folder.

    Keyword arguments:
        best_noise_lum: [float] Best noise level for luminosity. 0 by default.
        best_noise_lag: [float] Best noise level for lag. 0 by default.
        best_noise_wake: [float] Best noise level for wake. 0 by default.
    Return:
        None

    """

    # check if there are json files in the output folder that could be plotted
    json_files = [f for f in os.listdir(out_folder) if f.endswith('.json')]

    # delete any json file that start with obs_data_
    json_files = [f for f in json_files if not f.startswith('obs_data_')]

    # delete any json file that start with obs_data_
    json_files = [f for f in json_files if not f.startswith('wake_data_')]

    # delete any json file that ends with _with_noise.json
    json_files = [f for f in json_files if not f.endswith('with_noise.json')]

    for const_json_name in json_files:
        print(f"Plotting simulation from json file: {const_json_name}")
        # create the full path to the json file
        const_json_file = os.path.join(out_folder, const_json_name)
        try:
            # Load the constants from the JSON files
            const_manual, _ = loadConstants(const_json_file)
            const_manual.dens_co = np.array(const_manual.dens_co)
            # # Run the simulation
            # frag_main, results_list, wake_results = runSimulation(const_manual, compute_wake=False)
            # simulation_manual_MetSim_object = SimulationResults(const_manual, frag_main, results_list, wake_results)
            # delete the .json from the name:
            json_name = const_json_name[:-5]

            # create a fake guess_real dictionary to run logLikelihoodDynesty
            fixed_values_manual = {}
            for key in const_manual.__dict__.keys():
                # put all the keys in fixed_values_manual
                fixed_values_manual[key] = const_manual.__dict__[key]

            print(f"Loaded manual constants {const_json_name}:\n"
                      + ", ".join(fixed_values_manual.keys()))

            # Rebuild the manual fragmentation entries using the same flattened
            # variable names expected by constructConstants/addFragToConst, e.g.
            # height_EF0, mass_percent_EF0, grain_mass_min_D0, etc.
            #
            # Read the entries directly from the JSON so that only the original
            # input values are used (and not output-only fields populated after a
            # previous simulation, such as time, dynamic pressure, or final mass).
            with open(const_json_file, "r", encoding="utf-8") as json_handle:
                const_manual_json = json.load(json_handle)

            fragmentation_entries = const_manual_json.get("fragmentation_entries", []) or []

            # Do not pass the raw list of dictionaries to constructConstants.
            # addFragToConst will recreate proper FragmentationEntry objects from
            # the flattened fixed values below.
            fixed_values_manual.pop("fragmentation_entries", None)

            # Only parameters understood by addFragToConst are copied. Parameters
            # set to null/NaN are deliberately omitted so addFragToConst can fall
            # back to the corresponding global meteoroid/erosion value.
            fragmentation_parameters = {
                "M":  ("height", "sigma", "erosion_coeff",
                       "grain_mass_min", "grain_mass_max", "mass_index"),
                "A":  ("height", "sigma", "gamma"),
                "F":  ("height", "number", "mass_percent", "sigma"),
                "EF": ("height", "number", "mass_percent", "sigma",
                       "erosion_coeff", "grain_mass_min",
                       "grain_mass_max", "mass_index"),
                "D":  ("height", "mass_percent", "grain_mass_min",
                       "grain_mass_max", "mass_index"),
            }

            frag_type_counts = defaultdict(int)
            loaded_fragmentation_variables = []

            for fragmentation_entry in fragmentation_entries:
                if not isinstance(fragmentation_entry, dict):
                    fragmentation_entry = vars(fragmentation_entry)

                frag_type = str(fragmentation_entry.get("frag_type", "")).strip().upper()
                if frag_type not in fragmentation_parameters:
                    print(f"Warning: unsupported fragmentation type {frag_type!r} "
                          f"in {const_json_name}; entry skipped.")
                    continue

                # Number entries separately within each fragmentation type:
                # EF0, D0, EF1, D1, EF2, ...
                frag_index = frag_type_counts[frag_type]
                frag_type_counts[frag_type] += 1
                frag_suffix = f"{frag_type}{frag_index}"

                for parameter_name in fragmentation_parameters[frag_type]:
                    value = fragmentation_entry.get(parameter_name)

                    # JSON null -> None. Also reject empty strings and NaNs, but
                    # preserve valid zero values.
                    if value is None:
                        continue
                    if isinstance(value, str) and not value.strip():
                        continue
                    if isinstance(value, (float, np.floating)) and np.isnan(value):
                        continue

                    fixed_name = f"{parameter_name}_{frag_suffix}"
                    fixed_values_manual[fixed_name] = value
                    loaded_fragmentation_variables.append(fixed_name)

            if loaded_fragmentation_variables:
                print("Loaded manual fragmentation variables:\n"
                      + ", ".join(loaded_fragmentation_variables))



            flags_dict_manual = {"v_init": ["norm"],
                                    "zenith_angle": ["norm"]}
            guess_manual = [const_manual.v_init, const_manual.zenith_angle]
            # reate a folder to save the plots from the json files
            json_plots_folder = os.path.join(out_folder, "json_plots")
            if not os.path.exists(json_plots_folder):
                os.makedirs(json_plots_folder,  exist_ok=True)
            if best_noise_lum!=0:
                guess_manual.append(best_noise_lum)
                flags_dict_manual["noise_lum"] = ["invgamma"]
            if best_noise_lag!=0:
                guess_manual.append(best_noise_lag)
                flags_dict_manual["noise_lag"] = ["invgamma"]


            # compute log likelihood between obs_data and simulation_manual_MetSim_object
            print("obs_data.P_0m = ", obs_data.P_0m)
            print("fixed_values_manual.P_0m = ", fixed_values_manual.get('P_0m', 'not present'))
            manual_logL = logLikelihoodDynesty(guess_manual, obs_data, flags_dict_manual, fixed_values_manual, timeout=20)
            # run the simulation with the same parameters and same proecess as in run_simulation
            var_names_manual = list(flags_dict_manual.keys())
            simulation_manual_MetSim_object = runSimulationDynesty(guess_manual, obs_data, var_names_manual, fixed_values_manual, flag_wake=False)
            print("the P_0m in the simulation_manual_MetSim_object is: ", simulation_manual_MetSim_object.const.P_0m)
            if best_noise_lum!=0 or best_noise_lag!=0:
                print(f"{json_name} real LogL = {manual_logL:.1f}")
                # Plot the data with residuals and the best fit
                plotSimVsObsResiduals(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL={manual_logL:.1f}')
                plotObsVsHeight(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL={manual_logL:.1f}')
                if wake_data is not None:
                    plotWakeOverviewOptions(simulation_manual_MetSim_object, wake_data, json_plots_folder, json_name, normalization_method="peak", align_method="correlate", noise_guess=best_noise_wake , color = 'slategray')
                    plotWakeOverviewOptions(simulation_manual_MetSim_object, wake_data, json_plots_folder, json_name+'_LogL', normalization_method="peak", align_method="correlate", noise_guess=best_noise_wake , color = 'slategray', lenMax=None)

            else:
                print(f"{json_name} intial guess LogL ~ {manual_logL:.1f}")
                # Plot the data with residuals and the best fit
                plotSimVsObsResiduals(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL$\\approx${manual_logL:.1f}')
                plotObsVsHeight(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL$\\approx${manual_logL:.1f}')
                if wake_data is not None:
                    plotWakeOverviewOptions(simulation_manual_MetSim_object, wake_data, json_plots_folder, json_name, normalization_method="peak", align_method="correlate", color = 'slategray')
                    plotWakeOverviewOptions(simulation_manual_MetSim_object, wake_data, json_plots_folder, json_name+'_LogL', normalization_method="peak", align_method="correlate", color = 'slategray', lenMax=None)

        except Exception as e:
            print(f"Error encountered loading json file {const_json_file}: {e}")
    try:
        if hasattr(obs_data, 'const') and wake_data is not None and obs_data.noise_wake is not np.nan:

            json_plots_folder = os.path.join(out_folder, "json_plots")
            if not os.path.exists(json_plots_folder):
                os.makedirs(json_plots_folder,  exist_ok=True)

            const_obs_dict = obs_data.const

            const_obs = Constants()
            const_obs.__dict__.update(const_obs_dict)

            # Make sure dens_co is a numpy array if needed
            const_obs.dens_co = np.array(const_obs.dens_co)

            # Run the simulation
            frag_main, results_list, wake_results = runSimulation(const_obs, compute_wake=True)
            simulation_MetSim_object_wake = SimulationResults(const_obs, frag_main, results_list, wake_results)

            wake_noise_plot = (
                obs_data.noise_wake_array
                if getattr(obs_data, "noise_wake_array", None) is not None
                else obs_data.noise_wake
            )
            plotWakeOverviewOptions(simulation_MetSim_object_wake, wake_data, json_plots_folder, "wake_fit_against_noise_overview", normalization_method="peak", align_method="correlate", noise_guess=wake_noise_plot, color = 'slategray')
            plotWakeOverviewOptions(simulation_MetSim_object_wake, wake_data, json_plots_folder, "wake_fit_against_noise_LogL", normalization_method="peak", align_method="correlate", noise_guess=wake_noise_plot, color = 'slategray', lenMax=None)
    except Exception as e:
        print(f"Error encountered running wake simulation for obs_data probably use an old format: {e}")


def _wakeOverviewCuts(sr, wake_containers, wake_samples=8,
                      first_height_ratio=0.1, final_height_ratio=0.75,
                      likelihood_sr=None, max_likelihood_heights=8):
    """Return (simulation, index, reference height, likelihood cut) rows.

    Keep the usual diagnostic cuts, add at most eight actual likelihood cuts,
    and merge exact-height duplicates. The latter use the selected-height run,
    not an approximation from the all-height diagnostic run.
    """
    valid = [i for i, w in enumerate(sr.wake_results) if w is not None]
    count = min(int(wake_samples), len(valid))
    if not wake_containers or count <= 0:
        return []
    heights = np.asarray([_wakeContainerHeight(w) for w in wake_containers])
    rows = []
    for i, fraction in enumerate(np.linspace(first_height_ratio, final_height_ratio, count)):
        if len(valid) == count:
            height = float(sr.leading_frag_height_arr[valid[i]])
        else:
            height = float(np.max(heights) - fraction * np.ptp(heights))
        index = valid[int(np.argmin(np.abs(np.asarray(sr.brightest_height_arr)[valid] - height)))]
        rows.append((sr, index, height, False))
    if likelihood_sr is not None:
        selected = [i for i, w in enumerate(likelihood_sr.wake_results) if w is not None]
        limit = min(8, max(0, int(max_likelihood_heights)))
        if len(selected) > limit:
            selected = [selected[i] for i in np.linspace(0, len(selected)-1, limit, dtype=int)]
        for index in selected:
            height = float(likelihood_sr.leading_frag_height_arr[index])
            row = (likelihood_sr, index, height, True)
            duplicate = next((j for j, old in enumerate(rows)
                              if np.isclose(old[2], height, rtol=0, atol=1e-6)), None)
            if duplicate is None:
                rows.append(row)
            else:
                rows[duplicate] = row
        rows.sort(key=lambda row: row[2], reverse=True)
    return rows


def _wakePlotADUScale(wake_ref, wake_container, normalization_method, peak_region=20):
    """Undo observation-to-model scaling for display only (not likelihoods)."""
    obs_y = np.asarray([p.intens_sum for p in wake_container.points], dtype=float)
    obs_x = np.asarray([p.leading_frag_length for p in wake_container.points], dtype=float)
    sim_y = np.asarray(wake_ref.wake_luminosity_profile, dtype=float)
    sim_x = np.asarray(wake_ref.length_array, dtype=float)
    if normalization_method == "peak":
        numerator, denominator = np.max(obs_y), np.max(sim_y)
    elif normalization_method == "area":
        region = np.inf if peak_region is None else peak_region
        obs_mask = np.abs(obs_x - obs_x[np.argmax(obs_y)]) < region
        sim_mask = np.abs(sim_x - sim_x[np.argmax(sim_y)]) < region
        numerator = np.trapz(obs_y[obs_mask], obs_x[obs_mask])
        denominator = np.trapz(sim_y[sim_mask], sim_x[sim_mask])
    else:
        # No normalisation: the caller supplies curves on the same intensity scale.
        return 1.0
    if not np.isfinite(denominator) or denominator == 0 or not np.isfinite(numerator):
        raise ValueError("Cannot express this wake profile in ADUs: invalid normalisation")
    return float(numerator / denominator)


def computeBestFitWakeRMSD(all_height_sr, likelihood_sr, wake_data,
                          normalization_method="peak", align_method="correlate",
                          distance_range=(-80.0, 200.0), diagnostic_samples=8,
                          peak_region=20.0):
    """Noise-independent profile RMSD in observed ADUs, evaluated post-fit.

    s is the raw observed along-track distance minus its intensity-peak position,
    positive behind the head. Use the same fixed -80 <= s <= 200 m window in
    both runs. This does not use sigma_wake or the noise-based logl_len_max.
    Normalisation/alignment match the wake processing; outside model support
    the existing interpolator predicts zero. Each observed profile is counted
    once, with likelihood heights taking priority over diagnostic-only heights.
    'Likelihood' means the selected-height simulation supplied by the caller;
    in a luminosity+lag-only run these are evaluation/reference heights.
    """
    import hashlib

    if wake_data is None or len(wake_data) == 0:
        return None
    if normalization_method not in ("peak", "area"):
        raise ValueError("ADU RMSD requires peak or area normalisation")
    lo, hi = map(float, distance_range)
    if not np.isfinite(lo + hi) or lo >= hi:
        raise ValueError("Invalid wake RMSD distance range")
    wake_data = list(wake_data)
    observed_heights = np.asarray([_wakeContainerHeight(wc) for wc in wake_data])
    selected = []
    if likelihood_sr is not None:
        selected = [(likelihood_sr, i, float(likelihood_sr.leading_frag_height_arr[i]))
                    for i, w in enumerate(likelihood_sr.wake_results) if w is not None]
    diagnostic = [(sr, i, ht) for sr, i, ht, _ in
                  _wakeOverviewCuts(all_height_sr, wake_data, wake_samples=diagnostic_samples)]
    result = {
        "schema_version": 1,
        "settings": {"normalization": normalization_method, "alignment": align_method,
                     "peak_region_m": float(peak_region), "distance_range_m": [lo, hi],
                     "distance_reference": "observed_peak_positive_behind_head",
                     "outside_model_support": "zero", "units": "ADU",
                     "aggregation": "sqrt(sum_squared_residuals / n_points)"},
        "groups": {}, "skipped": [],
    }
    used_observations = set()
    for group, cuts in (("likelihood", selected), ("diagnostic_only", diagnostic)):
        # Different requested heights can map to the same observed profile.
        # Retain the simulation closest in height to that observation.
        nearest = {}
        for sr, index, ht in cuts:
            ci = int(np.argmin(np.abs(observed_heights - ht)))
            if ci in used_observations:
                continue
            error = abs(observed_heights[ci] - ht)
            if ci not in nearest or error < nearest[ci][0]:
                nearest[ci] = (error, sr, index, ht)
        records = []
        for ci, (_, sr, index, ht) in sorted(nearest.items()):
            used_observations.add(ci)
            wc = wake_data[ci]
            try:
                raw_x = np.asarray([p.leading_frag_length for p in wc.points], dtype=float)
                raw_y = np.asarray([p.intens_sum for p in wc.points], dtype=float)
                if not len(raw_y) or not np.all(np.isfinite(raw_x)) or not np.all(np.isfinite(raw_y)):
                    raise ValueError("Non-finite or empty observed profile")
                s = raw_x - raw_x[np.argmax(raw_y)]
                mask = (s >= lo) & (s <= hi)
                if not np.any(mask):
                    raise ValueError("No observed samples inside RMSD window")
                _, model, _, observed = wakeNormalizeAlignReduce(
                    sr.wake_results[index], wc, peak_region=peak_region,
                    normalization_method=normalization_method, align_method=align_method,
                    lenMax=0, interp=True,
                )
                scale = _wakePlotADUScale(sr.wake_results[index], wc,
                                          normalization_method, peak_region=peak_region)
                model = np.asarray(model, dtype=float) * scale
                observed = np.asarray(observed, dtype=float) * scale
                if model.shape != raw_y.shape or observed.shape != raw_y.shape:
                    raise ValueError("RMSD interpolation changed the observed sampling")
                if not np.all(np.isfinite(model[mask])):
                    raise ValueError("Non-finite simulated values inside RMSD window")
                # raw_y is the measured ADU value; no fitted variance enters.
                residual = model[mask] - raw_y[mask]
                sse = float(np.sum(residual ** 2))
                if not np.isfinite(sse):
                    raise ValueError("Non-finite squared residual sum")
                n = int(np.sum(mask))
                # Hash original observed positions/intensities in the scoring
                # window: downstream comparisons must use the same data.
                data = np.column_stack((raw_x[mask], raw_y[mask])).astype("<f8")
                fingerprint = hashlib.sha256(data.tobytes()).hexdigest()
                records.append({
                    "simulation_height_m": float(sr.leading_frag_height_arr[index]),
                    "reference_height_m": float(ht),
                    "observed_height_m": float(observed_heights[ci]),
                    "site_id": str(getattr(wc, "site_id", "")),
                    "frame_n": str(getattr(wc, "frame_n", "")),
                    "observed_data_sha256": fingerprint,
                    "n_points": n, "sum_squared_residuals_adu2": sse,
                    "rmsd_adu": float(np.sqrt(sse / n)),
                })
            except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
                result["skipped"].append({"group": group, "reference_height_m": float(ht),
                                          "reason": str(exc)})
        n = sum(r["n_points"] for r in records)
        sse = sum(r["sum_squared_residuals_adu2"] for r in records)
        result["groups"][group] = {
            "n_profiles": len(records), "n_points": n,
            "sum_squared_residuals_adu2": sse,
            "rmsd_adu": float(np.sqrt(sse / n)) if n else None,
            "profiles": records,
        }
    return result


def _writeBestFitWakeRMSD(stream, result):
    """Write readable RMSD summaries and per-height values to the log only."""
    if result is None:
        return
    settings = result["settings"]
    lo, hi = settings["distance_range_m"]
    stream.write("\nBest-fit wake RMSD (ADU; lower is better)\n")
    stream.write(f"Processing: {settings['normalization']} normalisation; "
                 f"{settings['alignment']} alignment\n")
    stream.write(f"Distance window: {lo:g} to {hi:g} m from observed peak "
                 "(positive behind the head)\n")
    stream.write("RMSD = sqrt(sum of squared residuals / number of samples); "
                 "no noise weighting.\n")
    names = {"likelihood": "Likelihood heights", "diagnostic_only": "Diagnostic-only heights"}
    for group, values in result["groups"].items():
        rmsd = values["rmsd_adu"]
        value = "unavailable" if rmsd is None else f"{rmsd:.3f} ADU"
        stream.write(f"\n{names.get(group, group)}: {value} "
                     f"({values['n_profiles']} profiles, {values['n_points']} samples)\n")
        if values["profiles"]:
            stream.write("  Observed height [km]  Simulated height [km]  Site  Frame  Samples  RMSD [ADU]\n")
        for row in sorted(values["profiles"], key=lambda p: p["observed_height_m"], reverse=True):
            stream.write(f"  {row['observed_height_m']/1000:20.3f}  "
                         f"{row['simulation_height_m']/1000:21.3f}  "
                         f"{row['site_id']:>4}  {row['frame_n']:>5}  "
                         f"{row['n_points']:7d}  {row['rmsd_adu']:10.3f}\n")
    for item in result.get("skipped", []):
        stream.write(f"Skipped {item['group']} profile at "
                     f"{item['reference_height_m']/1000:.3f} km: {item['reason']}\n")


def _writeBestFitWakeScores(stream, score, n_lum, n_lag,
                            normalization_method, align_method, normalize_logl=False):
    """Write best-fit wake-only scores; no rows for absent wake data."""
    if score is None:
        return
    raw = score["log_likelihood"]
    n = score["n_points"]
    if n <= 0 or not np.isfinite(raw):
        stream.write("Best fit wake logL: unavailable (no valid wake likelihood)\n")
        return
    if normalize_logl:
        # same weights as logLikelihoodDynesty with -normLogL
        alpha = logLNormalizedWeights([n_lum, n_lag, n])[-1]
        stream.write("Log-likelihood normalized by the number of points of lum, lag and wake (-normLogL)\n")
    else:
        alpha = (n_lum + n_lag) / n
    stream.write(f"Best fit wake logL (unweighted): {raw:.12g}\n")
    stream.write(f"Best fit wake logL (weighted contribution): {alpha * raw:.12g}\n")
    stream.write(f"Best fit wake alpha: {alpha:.12g}; N_wake: {n}; "
                 f"N_heights: {len(score['per_height'])}\n")
    stream.write(f"Best fit wake processing: normalisation={normalization_method}; "
                 f"alignment={align_method}; noise in likelihood intensity scale\n")
    for row in score['per_height']:
        stream.write(
            "Best fit wake cut: "
            f"h_sim={row['simulation_height_m']:.6f} m; "
            f"h_obs={row['observed_height_m']:.6f} m; site={row['site_id']}; "
            f"N={row['n_points']}; noise={row['noise']:.12g}; "
            f"region={row['region_m']:.6f} m; logL={row['log_likelihood']:.12g}\n"
        )


def plotWakeOverviewOptions(sr, wake_containers, plot_dir, event_name, site_id=None, wake_samples=8,
                     first_height_ratio=0.1, final_height_ratio=0.75, peak_region=20,
                     normalization_method="peak", align_method="correlate", lenMax=0,
                     noise_guess=None, color='black', likelihood_sr=None, max_likelihood_heights=8):
    """ Plot the wake at a range of heights showing the match between the observed and simulated wake.

    Arguments:
        sr: [SimulationResults object] Simulation results.
        wake_containers: [list of WakeContainer objects] List of wake containers.
        plot_dir: [str] Path to the directory where the plots will be saved.
        event_name: [str] Name of the event.

    Keyword arguments:
        site_id: [int] Name of the site where the meteor was observed. 1 for Tavistock and 2 for Elginfield.
            If None, both will be taken.
        wake_samples: [int] Number of wake samples to plot.
        first_height_ratio: [float] Fraction of the wake height to probe for the first sample. 0 is the height
            when tracking began and 1 is the height when the tracking stopped.
        final_height_ratio: [float] Fraction of the wake height to probe for the last sample. 0 is the height
            when tracking began and 1 is the height when the tracking stopped.
        peak_region: [float] Region around the peak to use for the wake normalization (m). If None, the whole
            wake will be used.
        lenMax: [float, array-like, or None] A scalar is used at every height, an array is matched to the wake
            heights, 0 shows the full wake, and None reads ``logl_len_max`` from each wake container.
        likelihood_sr: [SimulationResults or None] Add the actual computed likelihood heights to the
            diagnostic overview. Their simulated profiles are drawn in thick black.
        max_likelihood_heights: [int] Maximum added likelihood heights (capped at eight).
        noise_guess: [float, array-like, or None] A scalar is used at every height, an array is matched to the wake
            heights, and None reads ``noise_wake`` from each wake container.

    """

    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    # likelihood_sr adds actual log-likelihood cuts to the usual diagnostic set.
    wake_containers = list(wake_containers)
    if site_id is not None:
        wake_containers = [w for w in wake_containers if w.site_id == site_id]
    cuts = _wakeOverviewCuts(
        sr, wake_containers, wake_samples, first_height_ratio, final_height_ratio,
        likelihood_sr=likelihood_sr, max_likelihood_heights=max_likelihood_heights,
    )
    if not cuts:
        raise ValueError("No observed/simulated wake profiles available to plot")
    if peak_region is None:
        peak_region = np.inf

    fig, axes = plt.subplots(figsize=(8, max(8, 1.0 * len(cuts))),
                             nrows=len(cuts), sharex=True)
    axes = np.atleast_1d(axes)

    # Keep the limits from all displayed cuts. Because the subplots share the
    # x-axis, the final common range must be set only once after the loop.
    plotted_logl_regions = []
    plotted_x_arrays = []

    # Length at which text is plotted for a full-wake plot.
    txt_len_coord = 50 # m

    # Loop through the heights
    for i, (cut_sr, wake_res_indx_ref, ht_ref, is_likelihood_cut) in enumerate(cuts):
        wake_heights = np.asarray([_wakeContainerHeight(w) for w in wake_containers])
        ht_ref_idx = int(np.argmin(np.abs(wake_heights - ht_ref)))
        wake_container_ref = wake_containers[ht_ref_idx]

        # Resolve the LogL region at this altitude. ``lenMax=None`` uses the
        # value stored directly on the nearest wake container.
        len_max_this_height = _resolveWakeValue(
            lenMax, wake_containers, ht_ref,
            container_attr="logl_len_max", default=100.0 if lenMax is None else 0.0,
        )
        interp_flag = not np.isclose(len_max_this_height, 0.0)
        if interp_flag and np.isfinite(len_max_this_height):
            plotted_logl_regions.append(abs(float(len_max_this_height)))

        # Get the wake results
        ( wake_len_array, wake_lum_array, # Return the simulated wake at the ref ht
            obs_len_array, obs_lum_array # Return the observed wake at the ref ht
        ) = wakeNormalizeAlignReduce(cut_sr.wake_results[wake_res_indx_ref], wake_container_ref,
                                     peak_region=peak_region,
                                     normalization_method=normalization_method, align_method=align_method,
                                     lenMax=len_max_this_height, interp=interp_flag)

        # Save all finite x values so the non-LogL/full-wake fallback can still
        # use the actual plotted data range.
        for x_array in (wake_len_array, obs_len_array):
            x_array = np.asarray(x_array, dtype=float)
            finite_x = x_array[np.isfinite(x_array)]
            if finite_x.size:
                plotted_x_arrays.append(finite_x)

        # Retain the likelihood-scale arrays for the optional diagnostic score.
        wake_lum_likelihood = wake_lum_array
        obs_lum_likelihood = obs_lum_array
        adu_scale = _wakePlotADUScale(
            cut_sr.wake_results[wake_res_indx_ref], wake_container_ref,
            normalization_method, peak_region=peak_region,
        )
        wake_lum_array = np.asarray(wake_lum_array) * adu_scale
        obs_lum_array = np.asarray(obs_lum_array) * adu_scale
        axes[i].plot(obs_len_array, obs_lum_array, color="black", linestyle="--",
                     linewidth=1, alpha=0.75)
        axes[i].plot(
            wake_len_array, wake_lum_array,
            color="black" if is_likelihood_cut else color,
            linestyle="solid", linewidth=2.5 if is_likelihood_cut else 1,
            alpha=1.0 if is_likelihood_cut else 0.75,
        )
        axes[i].set_ylabel("ADUs", fontsize=8)
        axes[i].yaxis.set_major_locator(MaxNLocator(nbins=2))
        axes[i].tick_params(axis="y", labelsize=6)
        if is_likelihood_cut:
            axes[i].text(0.98, 0.86, "Likelihood height", transform=axes[i].transAxes,
                         ha="right", va="top", fontsize=8, fontweight="bold")

        # Get the height label as halfway between the peak model wake and 0
        txt_ht = np.max(wake_lum_array)/2

        if len(wake_len_array) == len(obs_len_array):
            # axes[i].scatter(obs_len_array, obs_lum_array, color="red", s=5, alpha=0.75)
            for jj in range(len(obs_len_array)):
                axes[i].plot([obs_len_array[jj],wake_len_array[jj]] , [obs_lum_array[jj], wake_lum_array[jj]], ":xk", alpha=0.75, markersize=1, linewidth=0.2)
            noise_logl = _resolveWakeValue(
                noise_guess, wake_containers, ht_ref,
                container_attr="noise_wake", default=1.0,
            )
            # compute the loglikehood between the two wakes
            log_likelihood_wake = np.nansum(-0.5*np.log(2*np.pi*noise_logl**2) - 0.5/(noise_logl**2)*(obs_lum_likelihood - wake_lum_likelihood) ** 2)
            txt_len_coord = -1*len_max_this_height + 30  # m
            # Set the height label
            axes[i].text(
                txt_len_coord, txt_ht,
                "{:.3f} km\nLogL={:.2f}\nNoise={:.2f} ADUs\nRegion={:.1f} m".format(
                    ht_ref/1000, log_likelihood_wake, abs(adu_scale)*noise_logl, len_max_this_height
                ),
                fontsize=8, ha="left", va="center"
            )

        else:
            axes[i].text(txt_len_coord, txt_ht, "{:.1f} km".format(ht_ref/1000), fontsize=8, ha="right", va="center")

    # # Remove Y ticks on all axes
    # for ax in axes:
    #     ax.set_yticks([])

    # Set the X label
    axes[-1].set_xlabel("Length (m)", fontsize=12)

    # Use the longest displayed likelihood region for every subplot. This
    # keeps all cuts directly comparable and prevents a later fixed -100 m
    # limit from hiding part of a longer adaptive region.
    if plotted_logl_regions:
        longest_region = np.nanmax(plotted_logl_regions)

        if plotted_x_arrays:
            common_x_max = max(np.nanmax(x_array) for x_array in plotted_x_arrays)
        else:
            common_x_max = 0.0

        axes[-1].set_xlim(-longest_region, common_x_max)

    # elif plotted_x_arrays:
    #     # Full-wake plot: use the complete range actually present in the data.
    #     common_x_min = min(np.nanmin(x_array) for x_array in plotted_x_arrays)
    #     common_x_max = max(np.nanmax(x_array) for x_array in plotted_x_arrays)
    #     axes[-1].set_xlim(common_x_min, common_x_max)

    else:
        axes[-1].set_xlim(-200, 80)

    # Invert X axis. sharex=True propagates this range to every row.
    axes[-1].invert_xaxis()

    handles = [Line2D([0], [0], color="black", linestyle="--", linewidth=1,
                      label="Observed"),
               Line2D([0], [0], color=color, linewidth=1, label="Simulated (diagnostic cut)")]
    if likelihood_sr is not None:
        handles.append(Line2D([0], [0], color="black", linewidth=2.5,
                              label="Simulated (likelihood height)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=8)
    # put the legend close to the top of the figure
    fig.subplots_adjust(top=0.97)
    # fig.suptitle("Linear intensity; independent y-scale for each height", y=0.945, fontsize=9)

    # Remove vertical space between subplots
    plt.subplots_adjust(hspace=0)

    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir, exist_ok=True)

    # Save the plot
    plt.savefig(os.path.join(plot_dir, "{:s}_wake_overview_N{:s}_A{:s}.png".format(event_name, normalization_method, align_method)), dpi=300,
                bbox_inches="tight")

    # Close the plot
    plt.close(fig)

    return os.path.join(plot_dir, "{:s}_wake_overview_N{:s}_A{:s}.png".format(event_name, normalization_method, align_method))




def plotWakeSimVsObsResiduals(sr, wake_containers, plot_dir, event_name, site_id=None, wake_samples=8,
                     first_height_ratio=0.1, final_height_ratio=0.75, peak_region=20,
                     xlim=(-200, 80), dpi=300):
    """
    Same visual style as WMPL plotWakeOverview, but consider if observed-only is present.
    Labels show HEIGHT (km) from pt.ht computed during wake loading.
    """

    # If sr provided, reuse WMPL plotWakeOverview directly
    if sr is not None:

        plotWakeOverview(
            sr, wake_containers, plot_dir, event_name,
            site_id=site_id,
            wake_samples=wake_samples,
            first_height_ratio=first_height_ratio,
            final_height_ratio=final_height_ratio,
            peak_region=peak_region,
        )

    else:

        os.makedirs(plot_dir, exist_ok=True)

        # optional filter by site
        if site_id is not None:
            wake_containers = [wc for wc in wake_containers if int(wc.site_id) == int(site_id)]
        if not wake_containers:
            raise RuntimeError("No wake containers available (after filtering).")

        heights = np.array([wc.points[0].ht for wc in wake_containers], dtype=float)
        ht_min, ht_max = np.nanmin(heights), np.nanmax(heights)
        ht_range = ht_max - ht_min

        fracs = np.linspace(first_height_ratio, final_height_ratio, int(wake_samples))

        fig, axes = plt.subplots(figsize=(8, 8), nrows=len(fracs), sharex=True)

        for i, f in enumerate(fracs):
            ht_ref_target = ht_max - f * ht_range
            idx = int(np.nanargmin(np.abs(heights - ht_ref_target)))
            wc = wake_containers[idx]
            ht_ref = float(wc.points[0].ht)

            x = np.array([pt.leading_frag_length for pt in wc.points], dtype=float)
            y = np.array([pt.intens_sum for pt in wc.points], dtype=float)

            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            if x.size == 0:
                continue

            # normalize area near peak
            if peak_region is None:
                peak_region = np.inf
            xpk = x[np.argmax(y)]
            region = np.abs(x - xpk) < peak_region
            area = np.trapz(y[region], x[region]) if np.any(region) else np.trapz(y, x)
            if area != 0 and np.isfinite(area):
                y = y / area

            # WMPL convention: plot distance behind leading fragment with negative sign
            axes[i].plot(-x, y, color="black", linestyle="--", linewidth=1, alpha=0.85)
            axes[i].text(0.98, 0.55, f"{ht_ref/1000:.1f} km",
                        transform=axes[i].transAxes, ha="right", va="center", fontsize=8)
            axes[i].set_yticks([])

        axes[-1].set_xlabel("Length (m)", fontsize=12)
        if xlim is not None:
            axes[-1].set_xlim(*xlim)
        axes[-1].invert_xaxis()

        plt.subplots_adjust(hspace=0)

        out_path = os.path.join(plot_dir, f"{event_name}_wake_overview_obs.png")
        plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

# Plotting function
def plotSimVsObsResiduals(obs_data, sim_data=None, output_folder='', file_name='', color_sim='black', label_sim='Best Fit'):
    """ Plot the observations vs simulation data with residuals.

    Arguments:
        obs_data: [object] Object containing the observational data.

    Keyword arguments:
        sim_data: [object] Object containing the simulation data. None by default.
        output_folder: [str] Path to the output folder. Empty string by default.
        file_name: [str] Name of the file. Empty string by default.
        color_sim: [str] Color for the simulation plot. 'black' by default.
        label_sim: [str] Label for the simulation plot. 'Best Fit' by default.

    Return:
        None

    """

    # no velocity/lag observations (e.g. USG light curve only): plot only the simulation in those panels
    has_lag = getattr(obs_data, 'has_lag', True)

    # Create the figure and main GridSpec with specified height ratios
    fig = plt.figure(figsize=(14, 6))
    gs_main = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[1, 1], width_ratios=[1, 1, 1, 1])

    # Define colormap
    cmap = plt.get_cmap("tab10")
    station_colors = {}  # Dictionary to store colors assigned to stations

    ### ABSOLUTE MAGNITUDES PLOT ###

    # Create a sub GridSpec for Plot 0 and Plot 1 with width ratios
    gs01 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[0, 0:2], wspace=0, width_ratios=[3, 1])

    # Plot 0 and 1: Side by side, sharing the y-axis
    ax0 = fig.add_subplot(gs01[0])
    ax1 = fig.add_subplot(gs01[1], sharey=ax0)

    # for each station in obs_data_plot
    for station in np.unique(obs_data.stations_lum):
        # Assign a unique color if not already used
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)  # Use modulo to cycle colors
        # plot the height vs. absolute_magnitudes
        ax0.plot(obs_data.absolute_magnitudes[np.where(obs_data.stations_lum == station)], \
                 obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, 'x--', \
                 color=station_colors[station], label=station)
    # chek if np.unique(obs_data.stations_lag) and np.unique(obs_data.stations_lum) are the same
    # print('testing unique stations plot',np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum))
    if has_lag and not np.array_equal(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum)):
        # take the one that are not in the other in lag
        stations_lag = np.setdiff1d(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum))
        if len(stations_lag) != 0:
            # take the one that are shared between lag and lum
            # stations_lag = np.intersect1d(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum))
            # print('stations_lag',stations_lag)
            # Suppose stations_lag is your array of station IDs you care about
            mask = np.isin(obs_data.stations_lag, stations_lag)
            # Filter heights for only those stations
            filtered_heights = obs_data.height_lag[mask]
            # Get the maximum of that subset
            max_height_lag = filtered_heights.max()
            # print a horizonal along the x axis at the height_lag[0] darkgray
            ax0.axhline(y=max_height_lag/1000, color='gray', linestyle='-.', linewidth=1, label=f"{', '.join(stations_lag)}", zorder=2)

    ax0.set_xlabel('Absolute Magnitudes')
    # flip the x-axis
    ax0.invert_xaxis()
    ax0.legend()
    # ax0.tick_params(axis='x', rotation=45)
    ax0.set_ylabel('Height [km]')
    ax0.grid(True, linestyle='--', color='lightgray')
    # save the x-axis limits
    xlim_abs_mag = ax0.get_xlim()
    # fix the x-axis limits to xlim_abs_mag
    ax0.set_xlim(xlim_abs_mag)
    # save the y-axis limits
    ylim_abs_mag = ax0.get_ylim()
    # fix the y-axis limits to ylim_abs_mag
    ax0.set_ylim(ylim_abs_mag)


    ax1.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_mag, obs_data.noise_mag, color='darkgray', alpha=0.2)
    ax1.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_mag*2, obs_data.noise_mag*2, color='lightgray', alpha=0.2)
    ax1.plot([0, 0], [np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000],color='lightgray')
    ax1.set_xlabel('Res.Mag')
    # flip the x-axis
    # ax1.invert_xaxis()
    # ax1.tick_params(axis='x', rotation=45)
    ax1.tick_params(labelleft=False)  # Hide y-axis tick labels
    ax1.grid(True, linestyle='--', color='lightgray')

    ### LUMINOSITY PLOT ###

    # Create a sub GridSpec for Plot 0 and Plot 1 with width ratios
    gs02 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[1, 0:2], wspace=0, width_ratios=[3, 1])

    # Plot 0 and 1: Side by side, sharing the y-axis
    ax4 = fig.add_subplot(gs02[0])
    ax5 = fig.add_subplot(gs02[1], sharey=ax4)

    # for each station in obs_data_plot
    for station in np.unique(obs_data.stations_lum):
        # Assign a unique color if not already used
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)  # Use modulo to cycle colors
        # plot the height vs. absolute_magnitudes
        ax4.plot(obs_data.luminosity[np.where(obs_data.stations_lum == station)], \
                 obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, 'x--', \
                 color=station_colors[station], label=station)
    # chek if np.unique(obs_data.stations_lag) and np.unique(obs_data.stations_lum) are the same
    if has_lag and not np.array_equal(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum)):
        if len(stations_lag) != 0:
            # print a horizonal along the x axis at the height_lag[0] darkgray
            ax4.axhline(y=max_height_lag/1000, color='gray', linestyle='-.', linewidth=1, label=f"{', '.join(stations_lag)}", zorder=2)
    ax4.set_xlabel('Luminosity [W]')
    # ax4.tick_params(axis='x', rotation=45)
    ax4.set_ylabel('Height [km]')
    ax4.grid(True, linestyle='--', color='lightgray')
    # save the x-axis limits
    xlim_lum = ax4.get_xlim()
    # fix the x-axis limits to xlim_lum
    ax4.set_xlim(xlim_lum)
    # save the y-axis limits
    ylim_lum = ax4.get_ylim()
    # fix the y-axis limits to ylim_lum
    ax4.set_ylim(ylim_lum)

    ax5.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_lum, obs_data.noise_lum, color='darkgray', alpha=0.2)
    ax5.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_lum*2, obs_data.noise_lum*2, color='lightgray', alpha=0.2)
    ax5.plot([0, 0], [np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000],color='lightgray')
    ax5.set_xlabel('Res.Lum [J/s]')
    # ax5.tick_params(axis='x', rotation=45)
    ax5.tick_params(labelleft=False)  # Hide y-axis tick labels
    ax5.grid(True, linestyle='--', color='lightgray')

    ### VELOCITY PLOT ###

    # Plot 2 and 6: Vertically stacked, sharing the x-axis (Time) with height ratios
    if has_lag:
        gs_col2 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[:, 2], hspace=0, height_ratios=[3, 1])
        ax2 = fig.add_subplot(gs_col2[0, 0])
        ax6 = fig.add_subplot(gs_col2[1, 0], sharex=ax2)
    else:
        ax2 = fig.add_subplot(gs_main[:, 2])

    # for each station in obs_data_plot
    for station in (np.unique(obs_data.stations_lag) if has_lag else []):
        # Assign a unique color if not already used
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)  # Use modulo to cycle colors
        vel_plot= obs_data.velocities[np.where(obs_data.stations_lag == station)]/1000
        time_plot = obs_data.time_lag[np.where(obs_data.stations_lag == station)]
        # plot the height vs. absolute_magnitudes
        ax2.plot(time_plot[1:], \
                 vel_plot[1:], '.', \
                 color=station_colors[station], label=station)
    ax2.set_ylabel('Velocity [km/s]')
    ax2.grid(True, linestyle='--', color='lightgray')
    if has_lag:
        ax2.legend()
        ax2.tick_params(labelbottom=False)  # Hide x-axis tick labels
        # save the x-axis limits
        xlim_vel = ax2.get_xlim()
        # fix the x-axis limits to xlim_vel
        ax2.set_xlim(xlim_vel)
        # save the y-axis limits
        ylim_vel = ax2.get_ylim()
        # fix the y-axis limits to ylim_vel
        ax2.set_ylim(ylim_vel)
    else:
        ax2.set_xlabel('Time [s]')


    # pick the earliest "second" time across stations (fallback to first time)
    second_times = []
    for station in (np.unique(obs_data.stations_lag) if has_lag else []):
        station_time = obs_data.time_lag[np.where(obs_data.stations_lag == station)]
        if station_time.size >= 2:
            second_times.append(np.sort(station_time)[1])
        elif station_time.size == 1:
            second_times.append(station_time[0])

    if len(second_times) == 0:
        second_time = np.nanmin(obs_data.time_lag)
    else:
        second_time = np.nanmin(second_times)

    # Plot 6: Res.Vel vs. Time
    if has_lag:
        ax6.fill_between([second_time, np.max(obs_data.time_lag)], -obs_data.noise_vel/1000, obs_data.noise_vel/1000, color='darkgray', alpha=0.2)
        ax6.fill_between([second_time, np.max(obs_data.time_lag)], -obs_data.noise_vel*2/1000, obs_data.noise_vel*2/1000, color='lightgray', alpha=0.2)
        ax6.plot([second_time, np.max(obs_data.time_lag)], [0, 0], color='lightgray')
        ax6.set_xlabel('Time [s]')
        ax6.set_ylabel('Res.Vel [km/s]')
        ax6.grid(True, linestyle='--', color='lightgray')

    ### LAG PLOT ###

    # Plot 3 and 7: Vertically stacked, sharing the x-axis (Time) with height ratios
    if has_lag:
        gs_col3 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[:, 3], hspace=0, height_ratios=[3, 1])
        ax3 = fig.add_subplot(gs_col3[0, 0])
        ax7 = fig.add_subplot(gs_col3[1, 0], sharex=ax3)
    else:
        ax3 = fig.add_subplot(gs_main[:, 3])

    # for each station in obs_data_plot
    for station in (np.unique(obs_data.stations_lag) if has_lag else []):
        # Assign a unique color if not already used
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)  # Use modulo to cycle colors
        # plot the height vs. absolute_magnitudes
        ax3.plot(obs_data.time_lag[np.where(obs_data.stations_lag == station)], \
                 obs_data.lag[np.where(obs_data.stations_lag == station)], 'x:', \
                 color=station_colors[station], label=station)
    ax3.set_ylabel('Lag [m]')
    ax3.grid(True, linestyle='--', color='lightgray')
    if has_lag:
        ax3.tick_params(labelbottom=False)  # Hide x-axis tick labels
        # save the x-axis limits
        xlim_lag = ax3.get_xlim()
        # fix the x-axis limits to xlim_lag
        ax3.set_xlim(xlim_lag)
        # save the y-axis limits
        ylim_lag = ax3.get_ylim()
        # fix the y-axis limits to ylim_lag
        ax3.set_ylim(ylim_lag)

        # Plot 7: Res.Vel vs. Time
        ax7.fill_between([np.min(obs_data.time_lag), np.max(obs_data.time_lag)], -obs_data.noise_lag, obs_data.noise_lag, color='darkgray', alpha=0.2)
        ax7.fill_between([np.min(obs_data.time_lag), np.max(obs_data.time_lag)], -obs_data.noise_lag*2, obs_data.noise_lag*2, color='lightgray', alpha=0.2)
        ax7.plot([np.min(obs_data.time_lag), np.max(obs_data.time_lag)], [0, 0], color='lightgray')
        ax7.set_xlabel('Time [s]')
        ax7.set_ylabel('Res.Lag [m]')
        ax7.grid(True, linestyle='--', color='lightgray')
    else:
        ax3.set_xlabel('Time [s]')

    # Adjust the overall layout to prevent overlap
    plt.subplots_adjust(wspace=0.4, hspace=0.4)

    # make the suptitle
    # fig.suptitle(file_name)

    # check if 'const' in the object obs_data.keys()
    if hasattr(obs_data, 'const'):

        ax0.plot(obs_data.abs_magnitude, obs_data.leading_frag_height_arr/1000, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)
        # inerpoate the abs_magnitude_arr to the leading_frag_height_arr
        no_noise_mag = np.interp(obs_data.height_lum,
                                        np.flip(obs_data.leading_frag_height_arr),
                                        np.flip(obs_data.abs_magnitude))
        ax0.legend()
        # make the difference between the no_noise_mag and the obs_data.abs_magnitude
        diff_mag = no_noise_mag - obs_data.absolute_magnitudes
        ax1.plot(diff_mag, obs_data.height_lum/1000, '.', markersize=3, color='black', label='No Noise')

        # # for ax5 add a noise that changes for the left and right side of the curve base on the -2.5*np.log10((self.luminosity_arr+self.noise_lum)/self.P_0m) and 2.5*np.log10((self.luminosity_arr+self.noise_lum)/self.P_0m)
        # ax1.fill_betweenx(obs_data.leading_frag_height_arr/1000, \
        #                   -2.5*(np.log10((obs_data.luminosity_arr-obs_data.noise_lum)/obs_data.P_0m)-np.log10((obs_data.luminosity_arr)/obs_data.P_0m)), \
        #                   -2.5*(np.log10((obs_data.luminosity_arr+obs_data.noise_lum)/obs_data.P_0m)-np.log10((obs_data.luminosity_arr)/obs_data.P_0m)), \
        #                     color='darkgray', alpha=0.2)
        # ax1.fill_betweenx(obs_data.leading_frag_height_arr/1000, \
        #                   -2.5*(np.log10((obs_data.luminosity_arr-2*obs_data.noise_lum)/obs_data.P_0m)-np.log10((obs_data.luminosity_arr)/obs_data.P_0m)), \
        #                   -2.5*(np.log10((obs_data.luminosity_arr+2*obs_data.noise_lum)/obs_data.P_0m)-np.log10((obs_data.luminosity_arr)/obs_data.P_0m)), \
        #                     color='lightgray', alpha=0.2)

        ax4.plot(obs_data.luminosity_arr, obs_data.leading_frag_height_arr/1000, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)

        # interpolate to make sure they are the same length and discard points after height starts increasing if it does at any point obs_metsim_obj.traj.observations[0].model_ht
        no_noise_lum = np.interp(obs_data.height_lum,
                                        np.flip(obs_data.leading_frag_height_arr),
                                        np.flip(obs_data.luminosity_arr))

        # make the difference between the no_noise_intensity and the obs_data.luminosity_arr
        diff_lum = obs_data.luminosity - no_noise_lum
        ax5.plot(diff_lum, obs_data.height_lum/1000, '.', markersize=3, color='black', label='No Noise')


        # find the obs_data.leading_frag_height_arr index is close to np.max(obs_data.height_lum) wihouth nan
        index = np.argmin(np.abs(obs_data.leading_frag_height_arr[~np.isnan(obs_data.leading_frag_height_arr)]-np.max(obs_data.height_lag)))
        # plot velocity_arr vs leading_frag_time_arr
        ax2.plot(obs_data.time_arr-obs_data.time_arr[index], \
                 obs_data.leading_frag_vel_arr/1000, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)
        ax2.legend()

        # inerpoate the velocity_arr to the leading_frag_time_arr
        no_noise_vel = np.interp(obs_data.height_lag,
                                    np.flip(obs_data.leading_frag_height_arr),
                                    np.flip(obs_data.leading_frag_vel_arr))

        # make the difference between the no_noise_vel and the obs_data.velocities
        diff_vel = obs_data.velocities - no_noise_vel
        if has_lag:
            ax6.plot(obs_data.time_lag, diff_vel/1000, '.', markersize=3, color='black', label='No Noise')

        # plot lag_arr vs leading_frag_time_arr withouth nan values
        lag_no_noise = (obs_data.leading_frag_length_arr-obs_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(obs_data.time_arr-obs_data.time_arr[index]))
        lag_no_noise -= lag_no_noise[index]
        # plot lag_arr vs leading_frag_time_arr
        ax3.plot(obs_data.time_arr-obs_data.time_arr[index], \
                 lag_no_noise, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)

        # inerpoate the lag_arr to the leading_frag_time_arr
        no_noise_lag = np.interp(obs_data.height_lag,
                                    np.flip(obs_data.leading_frag_height_arr),
                                    np.flip(lag_no_noise))

        # make the difference between the no_noise_lag and the obs_data.lag
        diff_lag = obs_data.lag - no_noise_lag
        if has_lag:
            ax7.plot(obs_data.time_lag, diff_lag, '.', markersize=3, color='black', label='No Noise')

    #     fig.suptitle(f"Simulated Test case {file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing
    # else:
    #     fig.suptitle(f"{file_name}", fontsize=16, fontweight='bold')

    # Check if sim_data was provided
    if sim_data is not None:

        # # Plot simulated data
        # ax0.plot(sim_data.abs_magnitude, sim_data.leading_frag_height_arr/1000,'--', color=color_sim, label='wmpl')
        # ax4.plot(sim_data.luminosity_arr, sim_data.leading_frag_height_arr/1000,'--', color=color_sim, label='wmpl')

        # Always regenerate absolute magnitude from the simulated luminosity
        # using the same P_0m that was used for the observational luminosity.
        sim_luminosity_plot, sim_abs_magnitude_plot, _ = prepareSimulationPhotometry(
            sim_data, obs_data, integrate_to_camera=True
        )

        # Plot simulated data
        ax0.plot(sim_abs_magnitude_plot, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)
        ax0.legend()

        # inerpoate the abs_magnitude_arr to the leading_frag_height_arr
        sim_mag = np.interp(obs_data.height_lum,
                                        np.flip(sim_data.leading_frag_height_arr),
                                        np.flip(sim_abs_magnitude_plot))

        # make the difference between the no_noise_mag and the obs_data.abs_magnitude
        sim_diff_mag = sim_mag - obs_data.absolute_magnitudes
        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lum):
            # plot the height vs. absolute_magnitudes
            ax1.plot(sim_diff_mag[np.where(obs_data.stations_lum == station)], \
                    obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, '.', \
                    color=station_colors[station], label=station)

        ax4.plot(sim_luminosity_plot, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)

        # interpolate to make sure they are the same length and discard points after height starts increasing if it does at any point obs_metsim_obj.traj.observations[0].model_ht
        sim_lum = np.interp(obs_data.height_lum,
                                        np.flip(sim_data.leading_frag_height_arr),
                                        np.flip(sim_luminosity_plot))

        # make the difference between the no_noise_intensity and the obs_data.luminosity_arr
        sim_diff_lum = obs_data.luminosity - sim_lum
        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lum):
            # plot the height vs. absolute_magnitudes
            ax5.plot(sim_diff_lum[np.where(obs_data.stations_lum == station)], \
                    obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, '.', \
                    color=station_colors[station], label=station)

        # find the obs_data.leading_frag_height_arr index is close to np.max(obs_data.height_lum) wihouth nan
        index = np.argmin(np.abs(sim_data.leading_frag_height_arr[~np.isnan(sim_data.leading_frag_height_arr)]-np.max(obs_data.height_lag)))
        # plot velocity_arr vs leading_frag_time_arr
        ax2.plot(sim_data.time_arr-sim_data.time_arr[index], sim_data.leading_frag_vel_arr/1000, color=color_sim, label=label_sim)
        ax2.legend()

        # inerpoate the velocity_arr to the leading_frag_time_arr
        sim_vel = np.interp(obs_data.height_lag,
                                    np.flip(sim_data.leading_frag_height_arr),
                                    np.flip(sim_data.leading_frag_vel_arr))

        # make the difference between the no_noise_vel and the obs_data.velocities
        sim_diff_vel = obs_data.velocities - sim_vel

        # for each station in obs_data_plot
        for station in (np.unique(obs_data.stations_lag) if has_lag else []):
            time_plot= obs_data.time_lag[np.where(obs_data.stations_lag == station)]
            vel_plot = sim_diff_vel[np.where(obs_data.stations_lag == station)]/1000
            # plot the height vs. absolute_magnitudes
            ax6.plot(time_plot[1:], \
                    vel_plot[1:], '.', \
                        color=station_colors[station], label=station)

        # plot lag_arr vs leading_frag_time_arr withouth nan values
        sim_lag = (sim_data.leading_frag_length_arr-sim_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(sim_data.time_arr-sim_data.time_arr[index]))

        sim_lag -= sim_lag[index]
        # plot lag_arr vs leading_frag_time_arr
        ax3.plot(sim_data.time_arr-sim_data.time_arr[index], sim_lag, color=color_sim, label=label_sim)

        # inerpoate the lag_arr to the leading_frag_time_arr
        sim_lag = np.interp(obs_data.height_lag,
                                    np.flip(sim_data.leading_frag_height_arr),
                                    np.flip(sim_lag))

        # make the difference between the no_noise_lag and the obs_data.lag
        sim_diff_lag = obs_data.lag - sim_lag

        # for each station in obs_data_plot
        for station in (np.unique(obs_data.stations_lag) if has_lag else []):
            # plot the height vs. absolute_magnitudes
            ax7.plot(obs_data.time_lag[np.where(obs_data.stations_lag == station)], \
                    sim_diff_lag[np.where(obs_data.stations_lag == station)], '.', \
                        color=station_colors[station], label=station)


    # Save the plot
    print('file saved: '+output_folder +os.sep+ file_name+'_LumLag_plot.png')
    # fig.savefig(output_folder +os.sep+ file_name +'_LumLag_plot.png', dpi=300)

    # save the figure
    fig.savefig(output_folder +os.sep+ file_name +'_LumLag_plot.png',
            bbox_inches='tight',
            pad_inches=0.1,       # a little padding around the edge
            dpi=300)

    # Display the plot
    plt.close(fig)


# ---- globals for worker processes ----
_GLOBALS = {}

def _initWorker(obs_data, variables, flags_dict, fixed_values, align_height):
    # set once per process to avoid re-pickling per task
    _GLOBALS['obs_data'] = obs_data
    _GLOBALS['variables'] = variables
    _GLOBALS['flags_dict'] = flags_dict
    _GLOBALS['fixed_values'] = fixed_values
    _GLOBALS['align_height'] = align_height

def _applyLogFlagsToSample(sample, variables, flags_dict):
    s = np.array(sample, dtype=float).copy()
    for i, var in enumerate(variables):
        flags = flags_dict.get(var, [])
        if isinstance(flags, (list, tuple)) and ('log' in flags):
            s[i] = 10.0**s[i]
    return s

def _computeSimLag(sim, obs_data):
    """
    Compute lag exactly as in your snippet:
        index = argmin |h - np.max(obs_data.height_lag)|
        lag = (L - L[index]) - obs_data.v_init*(t - t[index])
        lag -= lag[index]
    Uses the closest *valid* height index (maps back to full array index).
    """
    h = np.asarray(sim.leading_frag_height_arr)
    t = np.asarray(sim.time_arr)
    L = np.asarray(sim.leading_frag_length_arr)

    # Fallback if no height_lag in obs_data
    height_lag = getattr(obs_data, 'height_lag', None)
    if height_lag is None or len(height_lag) == 0:
        ref_h = np.asarray(getattr(obs_data, 'height_lum', [np.nan]))[0]
    else:
        ref_h = np.nanmax(np.asarray(height_lag))

    valid = ~np.isnan(h)
    if not np.any(valid):
        return np.full_like(h, np.nan, dtype=float)

    h_valid = h[valid]
    idx_in_valid = np.argmin(np.abs(h_valid - ref_h))
    # map back to full-array index to avoid off-by-one when NaNs exist
    idx = np.flatnonzero(valid)[idx_in_valid]

    v0 = getattr(obs_data, 'v_init', np.nan)  # use obs_data.v_init as in your code
    lag = (L - L[idx]) - (v0*(t - t[idx]))
    lag = lag - lag[idx]  # zero at reference
    return lag


def _workerSimulateAndInterp(sample_equal_row, sample_row):
    """
    Runs one posterior sample through runSimulation() and returns
    (lum_at_hl, mag_at_hl, vel_at_hl, lag_at_hl) as 1D arrays.
    Returns None on failure (caller will skip).
    """
    try:
        obs_data     = _GLOBALS['obs_data']
        variables    = _GLOBALS['variables']
        flags_dict   = _GLOBALS['flags_dict']
        fixed_values = _GLOBALS['fixed_values']
        align_height = _GLOBALS['align_height']

        pars = _applyLogFlagsToSample(sample_equal_row, variables, flags_dict)
        sim  = runSimulationDynesty(pars, obs_data, variables, fixed_values)

        # NEW: integrate per your condition
        _maybeIntegrateLuminosity(sim, obs_data)

        # build lag exactly per your definition
        sim_lag = _computeSimLag(sim, obs_data)


        # prepare monotone height for interp
        h  = np.asarray(sim.leading_frag_height_arr)
        ok = ~np.isnan(h)
        if np.count_nonzero(ok) < 4:
            return {"error": "Simulation produced fewer than four finite height points"}
        h  = h[ok]
        order = np.argsort(h)  # increasing
        h   = h[order]
        lum = np.asarray(sim.luminosity_arr)[ok][order]
        mag = np.asarray(sim.abs_magnitude)[ok][order]
        vel = np.asarray(sim.leading_frag_vel_arr)[ok][order]
        lag = np.asarray(sim_lag)[ok][order]

        hl = np.asarray(obs_data.height_lum)
        hv = np.asarray(obs_data.height_lag)

        lum_hl = np.interp(hl, h, lum, left=np.nan, right=np.nan)
        mag_hl = np.interp(hl, h, mag, left=np.nan, right=np.nan)
        vel_hv = np.interp(hv, h, vel, left=np.nan, right=np.nan)
        lag_hv = np.interp(hv, h, lag, left=np.nan, right=np.nan)

        # mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]

        #############################################################################
        # save the real variables not reweigted #
        #############################################################################

        pars_real = _applyLogFlagsToSample(sample_row, variables, flags_dict)
        sim_real  = runSimulationDynesty(pars_real, obs_data, variables, fixed_values)

        const_saved = sim_real.const  # save original const

        # check if erosion_height_change is in variables
        if 'erosion_height_change' in variables:
            mass_at_erosion_change = const_saved.mass_at_erosion_change
            erosion_height_change = const_saved.erosion_height_change
            h_raw = np.asarray(sim_real.leading_frag_height_arr)
            mass = np.asarray(sim_real.mass_total_active_arr)

            min_len = min(h_raw.size, mass.size)
            h_raw = h_raw[:min_len]
            mass = mass[:min_len]

            # if mass_before is None use the old method with aligned height/mass arrays
            if mass_at_erosion_change is None:
                idx = np.nanargmin(np.abs(h_raw - erosion_height_change))
                mass_at_erosion_change = mass[idx]

            erosion_dyn_press_change = sim_real.leading_frag_dyn_press_arr[np.nanargmin(np.abs(h_raw - erosion_height_change))]

            # compute rho_mass_weighted
            erosion_rho_change = const_saved.erosion_rho_change
            if 'erosion_rho_change' in variables:
                rho_mass_weighted = const_saved.rho*(abs(const_saved.m_init-mass_at_erosion_change)/const_saved.m_init) + erosion_rho_change*(mass_at_erosion_change/const_saved.m_init)
                rho_volume_weighted = const_saved.m_init/((abs(const_saved.m_init-mass_at_erosion_change)/const_saved.rho) + (mass_at_erosion_change/erosion_rho_change))
            else:
                rho_mass_weighted = const_saved.rho
                rho_volume_weighted = const_saved.rho

            if 'erosion_coeff_change' in variables:
                erosion_coeff_mass_weighted = const_saved.erosion_coeff*(abs(const_saved.m_init-mass_at_erosion_change)/const_saved.m_init) + const_saved.erosion_coeff_change*(mass_at_erosion_change/const_saved.m_init)
            else:
                erosion_coeff_mass_weighted = const_saved.erosion_coeff

            if 'erosion_sigma_change' in variables:
                sigma_mass_weighted = const_saved.sigma*(abs(const_saved.m_init-mass_at_erosion_change)/const_saved.m_init) + const_saved.erosion_sigma_change*(mass_at_erosion_change/const_saved.m_init)
            else:
                sigma_mass_weighted = const_saved.sigma

        else:
            mass_at_erosion_change = const_saved.mass_at_erosion_change
            erosion_dyn_press_change = None
            rho_mass_weighted = const_saved.rho
            rho_volume_weighted = const_saved.rho
            erosion_coeff_mass_weighted = const_saved.erosion_coeff
            sigma_mass_weighted = const_saved.sigma
            
        # compute the erosion energy per surface and per mass because by default const_saved.energy_per_cs_before_erosion and const_saved.energy_per_mass_before_erosion are empty
        eeucs_curr, eeum_curr = energyReceivedBeforeErosion(const_saved)

        const_backup = {
        "rho_mass_weighted": rho_mass_weighted,
        "rho_volume_weighted": rho_volume_weighted,
        "erosion_coeff_mass_weighted": erosion_coeff_mass_weighted,
        "sigma_mass_weighted": sigma_mass_weighted,
        "erosion_beg_vel": const_saved.erosion_beg_vel if hasattr(const_saved, 'erosion_beg_vel') else None,
        "erosion_beg_mass": const_saved.erosion_beg_mass if hasattr(const_saved, 'erosion_beg_mass') else None,
        "erosion_beg_dyn_press": const_saved.erosion_beg_dyn_press if hasattr(const_saved, 'erosion_beg_dyn_press') else None,
        "mass_at_erosion_change": mass_at_erosion_change,
        "dyn_press_at_erosion_change": erosion_dyn_press_change,
        "energy_per_cs_before_erosion": eeucs_curr,
        "energy_per_mass_before_erosion": eeum_curr,
        "main_mass_exhaustion_ht": const_saved.main_mass_exhaustion_ht if hasattr(const_saved, 'main_mass_exhaustion_ht') else None,
        "main_bottom_ht": const_saved.main_bottom_ht if hasattr(const_saved, 'main_bottom_ht') else None
        }

        # # add to const_backup also all variables
        # for var in variables:
        #     # print(f"Checking variable {var} in const_saved...")
        #     if hasattr(const_saved, var):
        #         # print(f"Adding {var} to const_backup with value {getattr(const_saved, var)}")
        #         const_backup[var] = getattr(const_saved, var)

        return lum_hl, mag_hl, vel_hv, lag_hv, const_backup
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}

def _quantilesFromSamples(arr_2d, qs):
    """arr_2d shape (S,H). Returns dict of quantiles along axis=0 ignoring NaNs."""
    out = {}
    for name, q in qs.items():
        out[name] = np.nanquantile(arr_2d, q, axis=0, method='linear')
    return out

def _maybeIntegrateLuminosity(sim, obs_data):
    """Apply camera integration and refresh magnitude using obs_data.P_0m."""
    try:
        luminosity, magnitude, P_0m = prepareSimulationPhotometry(
            sim, obs_data, integrate_to_camera=True
        )
        sim.luminosity_arr = luminosity
        sim.abs_magnitude = magnitude
        if hasattr(sim, 'const'):
            sim.const.P_0m = P_0m
    except Exception:
        # Posterior workers handle invalid simulations separately. Preserve the
        # raw arrays here if only the optional plotting conversion fails.
        pass

def _finiteValuesAndWeights(values, weights=None, context="distribution"):
    """Return finite 1-D values and normalized matching weights.

    Invalid posterior simulations are represented by NaN. They must be removed
    before calling dynesty quantiles or NumPy histograms. This helper also makes
    data restored from ``.tolist()`` backups numeric again.
    """
    values_arr = np.asarray(values, dtype=float).reshape(-1)

    if weights is None:
        mask = np.isfinite(values_arr)
        weights_arr = None
    else:
        weights_arr = np.asarray(weights, dtype=float).reshape(-1)
        if weights_arr.size != values_arr.size:
            raise ValueError(
                f"{context}: values/weights length mismatch "
                f"({values_arr.size} != {weights_arr.size})"
            )
        mask = np.isfinite(values_arr) & np.isfinite(weights_arr) & (weights_arr >= 0.0)

    dropped = int(values_arr.size - np.count_nonzero(mask))
    values_arr = values_arr[mask]
    if weights_arr is not None:
        weights_arr = weights_arr[mask]

    if values_arr.size == 0:
        raise ValueError(f"{context}: no finite values are available")

    if weights_arr is not None:
        weight_sum = float(np.sum(weights_arr))
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            raise ValueError(f"{context}: finite weights have a non-positive sum")
        weights_arr = weights_arr/weight_sum

    if dropped:
        print(f"[{context}] Dropped {dropped} non-finite value/weight pairs.")

    return values_arr, weights_arr


def _plotDistribWeighted(rho_mass_weighted_list, weights, output_folder="", file_name="name",var_name="var", label="var", colors='black', ax_dist=None):
    if not (DYNESTY_FOUND or NAUTILUS_FOUND):
        return np.nan, np.nan, np.nan

    print("Creating distribution plot...")
    values, weights_use = _finiteValuesAndWeights(
        rho_mass_weighted_list, weights, context=f"{var_name} distribution"
    )

    var_corrected_lo, var_corrected_median, var_corrected_hi = _quantile(
        values, [0.025, 0.5, 0.975], weights=weights_use
    )

    if ax_dist is None:
        fig = plt.figure(figsize=(8, 6))
        ax_dist = fig.add_subplot(111)
        save_file = True
    else:
        fig = ax_dist.figure
        save_file = False

    smooth = 0.02
    lo, hi = float(np.min(values)), float(np.max(values))
    if not hi > lo:
        # np.histogram requires a non-zero finite range when range is explicit.
        delta = max(abs(lo)*1e-6, 1e-12)
        lo, hi = lo - delta, hi + delta

    nbins = int(round(10./smooth))
    hist, edges = np.histogram(values, bins=nbins, weights=weights_use, range=(lo, hi))
    hist = norm_kde(hist, 10.0)
    bin_centers = 0.5*(edges[:-1] + edges[1:])

    ax_dist.fill_between(bin_centers, hist, color=colors, alpha=0.6)
    ax_dist.axvline(var_corrected_median, color=colors, linestyle='--', linewidth=1.5)
    ax_dist.axvline(var_corrected_lo, color=colors, linestyle='--', linewidth=1.5)
    ax_dist.axvline(var_corrected_hi, color=colors, linestyle='--', linewidth=1.5)

    plus = var_corrected_hi - var_corrected_median
    minus = var_corrected_median - var_corrected_lo
    fmt = lambda v: f"{v:.4g}" if np.isfinite(v) else "---"
    title = rf"Tot N. finite runs {len(values)} — {label} = {fmt(var_corrected_median)}$^{{+{fmt(plus)}}}_{{-{fmt(minus)}}}$"
    ax_dist.set_title(title, fontsize=20)
    ax_dist.tick_params(axis='y', left=False, labelleft=False)
    ax_dist.set_ylabel("")
    ax_dist.set_xlabel(f'{label}', fontsize=20)
    ax_dist.spines['left'].set_visible(False)
    ax_dist.spines['right'].set_visible(False)
    ax_dist.spines['top'].set_visible(False)

    if save_file:
        fig.savefig(
            os.path.join(output_folder, f"{file_name}_{var_name}_distribution.png"),
            bbox_inches='tight'
        )
        plt.close(fig)

    return var_corrected_median, var_corrected_lo, var_corrected_hi

def posteriorBandsVsHeightParallel(
    dynesty_results,
    obs_data,
    flags_dict,
    fixed_values,
    output_folder='',
    file_name='',
    nsamples=500,
    seed=0,
    n_workers=None,          # default: os.cpu_count()-1
    chunksize=8,             # tune for your machine
    color_best='black',
    label_best='Best Fit'):
    """ Parallel computation of posterior bands at observation heights/times.

    This function resamples the Dynesty posterior (equal weights), runs simulations in parallel
    for each sample, and computes quantile bands for luminosity, magnitude, velocity, and lag.
    It also plots the results and returns a dictionary of data.

    Arguments:
        dynesty_results: [object] Result object from dynesty sampling.
        obs_data: [object] Object containing the observational data.
        flags_dict: [dict] Dictionary of flags for parameters.
        fixed_values: [dict] Dictionary of fixed parameter values.

    Keyword arguments:
        output_folder: [str] Path to save plots. '' by default.
        file_name: [str] Base name for output files. '' by default.
        nsamples: [int] Number of posterior samples to draw. 500 by default.
        seed: [int] Random seed for resampling. 0 by default.
        n_workers: [int] Number of parallel workers. Defaults to os.cpu_count()-1.
        chunksize: [int] Chunksize for process pool. 8 by default.
        color_best: [str] Color for the best fit line in plots. 'black' by default.
        label_best: [str] Label for the best fit line. 'Best Fit' by default.

    Return:
        results: [dict] Dictionary containing:
            - 'samples_eq': Resampled parameters.
            - 'weights': weights used.
            - 'lum_samples', 'mag_samples', 'vel_samples', 'lag_samples': Arrays of simulated data.
            - 'bands': Dictionary of quantile bands for each observable.
            - 'best_guess': Dictionary of best fit data.
            - 'sim_best': Simulation object for the best fit.
            - 'rho_mass_weighted_estimate': Statistics on mass-weighted density.

    """

    if not (DYNESTY_FOUND or NAUTILUS_FOUND):
        print("No nested sampling package found. Install dynesty or nautilus to use these functions.")
        return None

    rng = np.random.default_rng(seed)
    variables = list(flags_dict.keys())

    # Validate the Results object before equal-weight resampling.
    samples_raw = np.asarray(dynesty_results.samples, dtype=float)
    w = np.asarray(dynesty_results.importance_weights(), dtype=float).reshape(-1)
    if samples_raw.ndim != 2 or samples_raw.shape[0] != w.size:
        raise ValueError(
            f"Posterior samples/weights shape mismatch: {samples_raw.shape} versus {w.shape}"
        )

    valid_rows = np.all(np.isfinite(samples_raw), axis=1) & np.isfinite(w) & (w >= 0.0)
    dropped_rows = int(samples_raw.shape[0] - np.count_nonzero(valid_rows))
    samples_raw = samples_raw[valid_rows]
    w = w[valid_rows]
    weight_sum = float(np.sum(w))
    if samples_raw.shape[0] == 0 or not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise RuntimeError("Dynesty posterior has no finite samples with usable importance weights")
    w = w/weight_sum

    if dropped_rows:
        print(f"[{file_name}] Dropped {dropped_rows} invalid posterior rows before resampling.")
    print(
        f"[{file_name}] Posterior diagnostics: {samples_raw.shape[0]} finite samples, "
        f"weight sum={np.sum(w):.6f}, finite logL="
        f"{np.count_nonzero(np.isfinite(np.asarray(dynesty_results.logl, dtype=float)))}"
    )

    samples_eq = _resampleEqual(samples_raw, w)
    if nsamples is not None and nsamples < samples_eq.shape[0]:
        idx_keep = rng.choice(samples_eq.shape[0], size=nsamples, replace=False)
        samples_eq = samples_eq[idx_keep]

    H_l = len(obs_data.height_lum)
    H_v = len(obs_data.height_lag) if hasattr(obs_data, 'height_lag') and len(obs_data.height_lag) > 0 else len(obs_data.height_lum)
    S = samples_eq.shape[0]

    lum_samples = np.full((S, H_l), np.nan)
    mag_samples = np.full((S, H_l), np.nan)
    vel_samples = np.full((S, H_v), np.nan)
    lag_samples = np.full((S, H_v), np.nan)
    const_backups = [None]*S  # to store const backups if needed
    failure_reasons = defaultdict(int)

    align_height = np.max(obs_data.height_lag) if hasattr(obs_data, 'height_lag') and len(obs_data.height_lag) > 0 \
                   else np.max(obs_data.height_lum)

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 1)
        # n_workers = multiprocessing.cpu_count()

    # --- try parallel; if anything goes wrong, do sequential as fallback ---
    ran_parallel = False
    try:
        ctx = multiprocessing.get_context("spawn")  # Windows-safe
        print(f"[{file_name}] Running {S} simulations with {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_initWorker,
            initargs=(obs_data, variables, flags_dict, fixed_values, align_height),
        ) as ex:
            # submit and keep a map to their sample index
            future_to_idx = {
                ex.submit(_workerSimulateAndInterp, samples_eq[sidx], samples_eq[sidx]): sidx
                for sidx in range(S)
            }

            done = 0
            for fut in as_completed(future_to_idx):
                sidx = future_to_idx[fut]
                res = fut.result()
                if isinstance(res, dict) and "error" in res:
                    failure_reasons[res["error"]] += 1
                elif res is not None:
                    lum_hl, mag_hl, vel_hl, lag_hl, const_backup = res
                    lum_samples[sidx] = lum_hl
                    mag_samples[sidx] = mag_hl
                    vel_samples[sidx] = vel_hl
                    lag_samples[sidx] = lag_hl
                    const_backups[sidx] = const_backup
                done += 1
                # progress print
                print(f"[{file_name}] {done}/{S} simulations done", flush=True)

        ran_parallel = True
    except Exception as e:
        print(f"[meteor uncertainty bands plot] Parallel run failed ({e}). Falling back to sequential.", flush=True)

    if not ran_parallel:
        print(f"[{file_name}] Running {S} simulations sequentially...", flush=True)
        _initWorker(obs_data, variables, flags_dict, fixed_values, align_height)
        done = 0
        for sidx in range(S):
            res = _workerSimulateAndInterp(samples_eq[sidx], samples_eq[sidx])
            if isinstance(res, dict) and "error" in res:
                failure_reasons[res["error"]] += 1
            elif res is not None:
                lum_hl, mag_hl, vel_hl, lag_hl, const_backup = res
                lum_samples[sidx] = lum_hl
                mag_samples[sidx] = mag_hl
                vel_samples[sidx] = vel_hl
                lag_samples[sidx] = lag_hl
                const_backups[sidx] = const_backup
            done += 1
            print(f"[{file_name}] {done}/{S} simulations done", flush=True)

    successful = sum(const is not None for const in const_backups)
    print(f"[{file_name}] Successful posterior simulations: {successful}/{S}")
    if failure_reasons:
        print(f"[{file_name}] Most common posterior-simulation failures:")
        for reason, count in sorted(failure_reasons.items(), key=lambda item: item[1], reverse=True)[:5]:
            print(f"  {count:6d} x {reason}")
    if successful == 0:
        common_reason = max(failure_reasons, key=failure_reasons.get) if failure_reasons else "unknown failure"
        raise RuntimeError(
            "All posterior-band MetSim simulations failed. The Dynesty checkpoint is preserved, "
            "but uncertainty bands and mass-weighted-density products cannot be generated. "
            f"Most common failure: {common_reason}"
        )

    # Quantile bands
    qs = {
        "p16": 0.158655, "p50": 0.5, "p84": 0.841345,
        "p025": 0.025, "p975": 0.975,
        "p00015": 0.00135, "p99985": 0.99865
    }
    bands_lum = _quantilesFromSamples(lum_samples, qs)
    bands_mag = _quantilesFromSamples(mag_samples, qs)
    bands_vel = _quantilesFromSamples(vel_samples, qs)
    bands_lag = _quantilesFromSamples(lag_samples, qs)

    # Best-guess curve (re-use your existing code)
    best_idx  = int(np.argmax(dynesty_results.logl))
    best_pars = _applyLogFlagsToSample(dynesty_results.samples[best_idx], variables, flags_dict)
    sim_best  = runSimulationDynesty(best_pars, obs_data, variables, fixed_values)
    _maybeIntegrateLuminosity(sim_best, obs_data)
    best_lag_full = _computeSimLag(sim_best, obs_data)


    ok = ~np.isnan(sim_best.leading_frag_height_arr)
    order = np.argsort(sim_best.leading_frag_height_arr[ok])
    hb = sim_best.leading_frag_height_arr[ok][order]
    hl = np.asarray(obs_data.height_lum)
    hv = np.asarray(obs_data.height_lag)

    best_lum = np.interp(hl, hb, np.asarray(sim_best.luminosity_arr)[ok][order], left=np.nan, right=np.nan)
    best_mag = np.interp(hl, hb, np.asarray(sim_best.abs_magnitude)[ok][order], left=np.nan, right=np.nan)
    best_vel = np.interp(hv, hb, np.asarray(sim_best.leading_frag_vel_arr)[ok][order], left=np.nan, right=np.nan)
    best_lag = np.interp(hv, hb, np.asarray(best_lag_full)[ok][order], left=np.nan, right=np.nan)

    # (Optional) call your previous plotting routine here to draw bands + obs + best.
    # You can keep the exact plotting code you already have, just swap in the arrays
    # from lum_samples/mag_samples/... and bands_* dicts.

    # ---- PLOT & SAVE ----
    _plotBandsObsBest(
        obs_data,
        hl, hv,
        bands_lum, bands_mag, bands_vel, bands_lag,
        best_lum, best_mag, best_vel, best_lag,
        output_folder=output_folder,
        file_name=file_name,
        color_best=color_best,
        label_best=label_best
    )

    # ---- PLOT & SAVE ----

    # extract the rho_mass_weighted from const_backups
    rho_mass_weighted_list = []
    rho_volume_weighted_list = []
    for const in const_backups:
        if const is not None:
            rho_mass_weighted_list.append(const["rho_mass_weighted"])
            rho_volume_weighted_list.append(const["rho_volume_weighted"])
        else:
            rho_mass_weighted_list.append(np.nan)
            rho_volume_weighted_list.append(np.nan)

    # These simulations came from equal-weight resampled posterior points, so
    # their derived rho values must also be summarized with equal weights.
    rho_mass_weighted_list = np.asarray(rho_mass_weighted_list, dtype=float)
    rho_finite = rho_mass_weighted_list[np.isfinite(rho_mass_weighted_list)]
    if rho_finite.size:
        rho_low95_real, rho_median_real, rho_high95_real = _quantile(
            rho_finite, [0.025, 0.5, 0.975], weights=None
        )
    else:
        print(f"[{file_name}] Warning: no finite mass-weighted density values were produced.")
        rho_low95_real = rho_median_real = rho_high95_real = np.nan

    return {
        'samples_eq': samples_eq,
        'weights': w,
        'lum_samples': lum_samples,
        'mag_samples': mag_samples,
        'vel_samples': vel_samples,
        'lag_samples': lag_samples,
        'bands': {
            'lum': bands_lum,
            'mag': bands_mag,
            'vel': bands_vel,
            'lag': bands_lag,
        },
        'best_guess': {
            'luminosity': best_lum,
            'abs_magnitude': best_mag,
            'velocity': best_vel,
            'lag': best_lag,
        },
        'sim_best': sim_best,
        'const_backups': const_backups,
        'rho_array': rho_mass_weighted_list,
        'rho_mass_weighted_estimate': {
            'median': rho_median_real,
            'low95': rho_low95_real,
            'high95': rho_high95_real,
        }
    }


def _plotBandsObsBest(
    obs_data,
    hl, hv,                                  # heights (m) used for interpolation
    bands_lum, bands_mag, bands_vel, bands_lag,
    best_lum, best_mag, best_vel, best_lag,
    output_folder='', file_name='', color_best='black', label_best='Best Fit'):
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    # Backups store arrays with .tolist(); restore numeric arrays at the plotting boundary.
    def _numericBandDict(band_dict, name):
        if not isinstance(band_dict, dict):
            raise TypeError(f"{name} must be a dictionary of quantile arrays")
        return {key: np.asarray(value, dtype=float) for key, value in band_dict.items()}

    bands_lum = _numericBandDict(bands_lum, "bands_lum")
    bands_mag = _numericBandDict(bands_mag, "bands_mag")
    bands_vel = _numericBandDict(bands_vel, "bands_vel")
    bands_lag = _numericBandDict(bands_lag, "bands_lag")
    best_lum = np.asarray(best_lum, dtype=float)
    best_mag = np.asarray(best_mag, dtype=float)
    best_vel = np.asarray(best_vel, dtype=float)
    best_lag = np.asarray(best_lag, dtype=float)

    for attr in (
        "height_lum", "height_lag", "luminosity", "absolute_magnitudes",
        "velocities", "lag", "stations_lum", "stations_lag",
    ):
        if hasattr(obs_data, attr):
            setattr(obs_data, attr, np.asarray(getattr(obs_data, attr)))

    heights_km_lum = np.asarray(hl, dtype=float)/1000.0
    heights_km_lag = np.asarray(hv, dtype=float)/1000.0

    # no velocity/lag observations (e.g. USG light curve only): plot only the simulation in those panels
    has_lag = getattr(obs_data, 'has_lag', True)

    fig = plt.figure(figsize=(15, 4))
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.3)

    ax_lum = fig.add_subplot(gs[0, 0])
    ax_mag = fig.add_subplot(gs[0, 1])
    ax_vel = fig.add_subplot(gs[0, 2])
    ax_lag = fig.add_subplot(gs[0, 3])

    def shade(ax, lo3, hi3, lo2, hi2, lo1, hi1, y):
        # 3σ (light), 2σ (mid), 1σ (dark)
        ax.fill_betweenx(y, lo3, hi3, color='gray', alpha=0.10, linewidth=0)
        ax.fill_betweenx(y, lo2, hi2, color='gray', alpha=0.18, linewidth=0)
        ax.fill_betweenx(y, lo1, hi1, color='gray', alpha=0.28, linewidth=0)

    # --- stable station colors across panels ---
    cmap = plt.get_cmap("tab10")
    station_colors = {}
    plotted_stations = set()

    station_handles = []
    station_labels  = []

    # --- LUMINOSITY ---
    shade(ax_lum, bands_lum["p00015"], bands_lum["p99985"],
                 bands_lum["p025"],   bands_lum["p975"],
                 bands_lum["p16"],    bands_lum["p84"], heights_km_lum)
    for st in np.unique(getattr(obs_data, 'stations_lum', [])):
        # Assign a unique color if not already used
        if st not in station_colors:
            station_colors[st] = cmap(len(station_colors) % 10)
        m = obs_data.stations_lum == st
        ax_lum.plot(
            obs_data.luminosity[m], obs_data.height_lum[m]/1000.0,
            linestyle='--', marker='x', markersize=4, linewidth=1,
            color=station_colors.get(st, 'C0'),
            label=str(st) if st not in plotted_stations else None
        )
        plotted_stations.add(st)
    ax_lum.plot(best_lum, heights_km_lum, color=color_best, lw=1.8, label=label_best)
    ax_lum.set_xlabel("Luminosity [W]")
    ax_lum.set_ylabel("Height [km]")
    ax_lum.grid(True, linestyle='--', color='lightgray')
    # get the x and y axis limit values
    xlim = ax_lum.get_xlim()
    ylim = ax_lum.get_ylim()
    # fix the x and y axis limit for the lum
    ax_lum.set_xlim(xlim)
    ax_lum.set_ylim(ylim)

    # --- ABS MAG ---
    shade(ax_mag, bands_mag["p00015"], bands_mag["p99985"],
                 bands_mag["p025"],   bands_mag["p975"],
                 bands_mag["p16"],    bands_mag["p84"], heights_km_lum)
    for st in np.unique(getattr(obs_data, 'stations_lum', [])):
        if st not in station_colors:
            station_colors[st] = cmap(len(station_colors) % 10)
        m = obs_data.stations_lum == st
        h, = ax_mag.plot(
            obs_data.absolute_magnitudes[m], obs_data.height_lum[m]/1000.0,
            linestyle='--', marker='x', markersize=4, linewidth=1,
            color=station_colors.get(st, 'C0'),
        )
        station_handles.append(h); station_labels.append(str(st))
    ax_mag.plot(best_mag, heights_km_lum, color=color_best, lw=1.8)
    ax_mag.set_xlabel("Abs. Magnitude")
    ax_mag.invert_xaxis()
    ax_mag.grid(True, linestyle='--', color='lightgray')
    # get the x and y axis limit values
    xlim = ax_mag.get_xlim()
    ylim = ax_mag.get_ylim()
    # fix the x and y axis limit for the abs mag
    ax_mag.set_xlim(xlim)
    ax_mag.set_ylim(ylim)

    # --- VELOCITY (km/s) ---
    shade(ax_vel, bands_vel["p00015"]/1000.0, bands_vel["p99985"]/1000.0,
                 bands_vel["p025"]/1000.0,   bands_vel["p975"]/1000.0,
                 bands_vel["p16"]/1000.0,    bands_vel["p84"]/1000.0, heights_km_lag)
    for st in (np.unique(getattr(obs_data, 'stations_lag', [])) if has_lag else []):
        if st not in station_colors:
            station_colors[st] = cmap(len(station_colors) % 10)
        vel_plot_st= obs_data.velocities[np.where(obs_data.stations_lag == st)]/1000
        height_plot_st = obs_data.height_lag[np.where(obs_data.stations_lag == st)]/1000.0
        ax_vel.plot(
           vel_plot_st[1:], height_plot_st[1:],
            linestyle='--', marker='x', markersize=4, linewidth=1,
            color=station_colors.get(st, 'C0'),
        )
    ax_vel.plot(best_vel/1000.0, heights_km_lag, color=color_best, lw=1.8)
    ax_vel.set_xlabel("Velocity [km/s]")
    ax_vel.grid(True, linestyle='--', color='lightgray')
    # get the x and y axis limit values
    xlim = ax_vel.get_xlim()
    ylim = ax_vel.get_ylim()
    # fix the x and y axis limit for the velocity
    ax_vel.set_xlim(xlim)
    ax_vel.set_ylim(ylim)

    # --- LAG (m) ---
    shade(ax_lag, bands_lag["p00015"], bands_lag["p99985"],
                 bands_lag["p025"],   bands_lag["p975"],
                 bands_lag["p16"],    bands_lag["p84"], heights_km_lag)

    for st in (np.unique(getattr(obs_data, 'stations_lag', [])) if has_lag else []):
        if st not in station_colors:
            station_colors[st] = cmap(len(station_colors) % 10)
        m = obs_data.stations_lag == st
        h, = ax_lag.plot(
            obs_data.lag[m], obs_data.height_lag[m]/1000.0,
            linestyle='--', marker='x', markersize=4, linewidth=1,
            color=station_colors.get(st, 'C0'),
            label=str(st)
        )
        station_handles.append(h); station_labels.append(str(st))
    best_line, = ax_lag.plot(best_lag, heights_km_lag, color=color_best, lw=1.8, label=label_best)
    ax_lag.set_xlabel("Lag [m]")
    ax_lag.grid(True, linestyle='--', color='lightgray')
    # get the x and y axis limit values
    xlim = ax_lag.get_xlim()
    ylim = ax_lag.get_ylim()
    # fix the x and y axis limit for the lag
    ax_lag.set_xlim(xlim)
    ax_lag.set_ylim(ylim)

    # --- Legend with σ labels ---
    proxy_1s = Patch(facecolor='gray', alpha=0.28, label='1σ')
    proxy_2s = Patch(facecolor='gray', alpha=0.18, label='2σ')
    proxy_3s = Patch(facecolor='gray', alpha=0.10, label='3σ')

    # take the index of the unique station_handles and station_labels
    unique_stations = {}
    for h, l in zip(station_handles, station_labels):
        if l not in unique_stations:
            unique_stations[l] = h
    station_handles = list(unique_stations.values())
    station_labels  = list(unique_stations.keys())

    handles = [best_line] + station_handles + [proxy_1s, proxy_2s, proxy_3s]
    labels  = [label_best] + station_labels + ['1σ', '2σ', '3σ']
    ax_lag.legend(handles, labels, loc='best', fontsize=8, frameon=True)
    # add a suptitle with file_name if it contains a date-time stamp like YYYYMMDD_HHMMSS
    if file_name:
        m = re.search(r'\d{8}_\d{6}', file_name)
        if m:
            fig.suptitle(m.group(0))

    plt.tight_layout()
    if output_folder and file_name:
        outpath = os.path.join(output_folder, file_name + "_posterior_bands_vs_height.png")
        fig.savefig(outpath, dpi=300, bbox_inches='tight')
        print(f"[saved] {outpath}")
    plt.close(fig)


def posteriorBandsTopkCheck(
    dynesty_results,
    obs_data,
    flags_dict,
    fixed_values,
    top_k=10,
    output_folder='',
    file_name='topk_check',
    n_workers=None,
    color_best='black',
    label_best='Best Fit',):
    """ Quick-check version: run only the best `top_k` samples (highest logl).

    This function selects the top k samples from the posterior based on log-likelihood,
    creates a subset of results, and runs the parallel band computation on this subset.
    Useful for quick visualization of the best fits.

    Arguments:
        dynesty_results: [object] Result object from dynesty sampling.
        obs_data: [object] Object containing the observational data.
        flags_dict: [dict] Dictionary of flags for parameters.
        fixed_values: [dict] Dictionary of fixed parameter values.

    Keyword arguments:
        top_k: [int] Number of top samples to use. 10 by default.
        output_folder: [str] Path to save plots. '' by default.
        file_name: [str] Base name for output files. 'topk_check' by default.
        n_workers: [int] Number of parallel workers. None by default (uses posteriorBandsVsHeightParallel default).
        color_best: [str] Color for the best fit line in plots. 'black' by default.
        label_best: [str] Label for the best fit line. 'Best Fit' by default.

    Return:
        results: [dict] Dictionary containing the same structure as posteriorBandsVsHeightParallel.
            - 'samples_eq': Subset of parameters (top k).
            - 'weights': Equal weights/zeros (as passed to parallel func).
            - 'lum_samples', 'mag_samples', ...: Arrays of simulated data for the top k samples.
            - ... (see posteriorBandsVsHeightParallel for full details).

    """
    # pick top-K by log-likelihood
    logl = np.asarray(dynesty_results.logl)
    if top_k <= 0:
        raise ValueError("top_k must be >= 1")
    k = min(top_k, logl.size)
    top_idx = np.argsort(logl)[-k:]  # ascending -> take last k
    # keep in descending order (optional)
    top_idx = top_idx[np.argsort(logl[top_idx])[::-1]]

    # build a tiny dynesty-like view for reuse of the parallel function
    class _MiniResult:
        pass
    mini = _MiniResult()
    mini.samples = np.asarray(dynesty_results.samples)[top_idx]
    # fabricate equal weights for top-k (we won’t resample inside)
    mini.logwt   = np.zeros(k, dtype=float)
    mini.logl    = logl[top_idx]

    # Reuse the parallel function but tell it “nsamples=k” so it won’t subsample
    return posteriorBandsVsHeightParallel(
        dynesty_results=mini,
        obs_data=obs_data,
        flags_dict=flags_dict,
        fixed_values=fixed_values,
        output_folder=output_folder,
        file_name=file_name,
        nsamples=k,
        n_workers=n_workers,
        color_best=color_best,
        label_best=label_best,
    )


def plotObsVsHeight(obs_data, sim_data=None, output_folder='', file_name='', color_sim='black', label_sim='Best Fit'):
    """ Plot various observables vs height (Luminosity, Absolute Magnitude, Velocity, Lag).

    Arguments:
        obs_data: [object] Object containing the observational data.

    Keyword arguments:
        sim_data: [object] Object containing the simulation data. None by default.
        output_folder: [str] Path to the output folder. Empty string by default.
        file_name: [str] Name of the file. Empty string by default.
        color_sim: [str] Color for the simulation plot. 'black' by default.
        label_sim: [str] Label for the simulation plot. 'Best Fit' by default.

    Return:
        None

    """
    fig = plt.figure(figsize=(15, 4))
    # # take only the reg ex with YYYYMMDD_HHMMSS
    file_name_print = re.search(r'\d{8}_\d{6}', file_name)
    # check if file_name_print is a None type object you can use .group(0)
    if file_name_print is not None:
        fig.suptitle(file_name_print.group(0))

    gs_main = gridspec.GridSpec(1, 4, figure=fig, wspace=0.3)

    cmap = plt.get_cmap("tab10")
    station_colors = {}
    station_handles = []
    station_labels  = []

    def getColor(station):
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)
        return station_colors[station]

    # no velocity/lag observations (e.g. USG light curve only): plot only the simulation in those panels, no residuals
    has_lag = getattr(obs_data, 'has_lag', True)

    # Define plotting grid pairs (main, residual) with shared y-axis
    axes = []
    for i in range(4):
        if i >= 2 and not has_lag:
            axes.append((fig.add_subplot(gs_main[0, i]), None))
            continue
        gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[0, i], wspace=0, width_ratios=[3, 1])
        ax_main = fig.add_subplot(gs[0])
        ax_resid = fig.add_subplot(gs[1], sharey=ax_main)
        axes.append((ax_main, ax_resid))

    ax_lum, ax_lum_res = axes[0]
    ax_mag, ax_mag_res = axes[1]
    ax_vel, ax_vel_res = axes[2]
    ax_lag, ax_lag_res = axes[3]

    #### OBSERVATIONAL DATA ####

    # LUMINOSITY (with camera legend)
    for station in np.unique(obs_data.stations_lum):
        mask = obs_data.stations_lum == station
        color = getColor(station)
        ax_lum.plot(obs_data.luminosity[mask], obs_data.height_lum[mask]/1000, 'x--', color=color)

    # # Draw a line for extra lag-only cameras (not in lum)
    # if not np.array_equal(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum)):
    #     stations_lag_only = np.setdiff1d(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum))
    #     if len(stations_lag_only) > 0:
    #         mask = np.isin(obs_data.stations_lag, stations_lag_only)
    #         ax_lum.plot(obs_data.luminosity[mask], obs_data.height_lag[mask]/1000, 'x--', color='gray', label='Lag-only')

    ax_lum.set_xlabel("Luminosity [W]")
    ax_lum.set_ylabel("Height [km]")
    ax_lum.grid(True, linestyle='--', color='lightgray')

    ax_lum_res.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_lum, obs_data.noise_lum, color='darkgray', alpha=0.2)
    ax_lum_res.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -2*obs_data.noise_lum, 2*obs_data.noise_lum, color='lightgray', alpha=0.2)
    ax_lum_res.plot([0, 0], ax_lum.get_ylim(), color='lightgray')
    ax_lum_res.set_xlabel("Res. Lum")
    ax_lum_res.grid(True, linestyle='--', color='lightgray')
    ax_lum_res.tick_params(labelleft=False)

    # ABS MAGNITUDE
    for station in np.unique(obs_data.stations_lum):
        mask = obs_data.stations_lum == station
        color = getColor(station)
        h, = ax_mag.plot(obs_data.absolute_magnitudes[mask], obs_data.height_lum[mask]/1000, 'x--', color=color)
        station_handles.append(h); station_labels.append(str(station))
    ax_mag.set_xlabel("Abs. Magnitude")
    ax_mag.invert_xaxis()
    ax_mag.grid(True, linestyle='--', color='lightgray')

    ax_mag_res.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -obs_data.noise_mag, obs_data.noise_mag, color='darkgray', alpha=0.2)
    ax_mag_res.fill_betweenx([np.min(obs_data.height_lum)/1000,np.max(obs_data.height_lum)/1000], -2*obs_data.noise_mag, 2*obs_data.noise_mag, color='lightgray', alpha=0.2)
    ax_mag_res.plot([0, 0], ax_mag.get_ylim(), color='lightgray')
    ax_mag_res.set_xlabel("Res. Mag")
    ax_mag_res.grid(True, linestyle='--', color='lightgray')
    ax_mag_res.tick_params(labelleft=False)

    # VELOCITY
    for station in (np.unique(obs_data.stations_lag) if has_lag else []):
        mask = obs_data.stations_lag == station
        color = getColor(station)
        height_plot = obs_data.height_lag[mask]/1000
        vel_plot = obs_data.velocities[mask]/1000
        ax_vel.plot(vel_plot[1:], height_plot[1:], 'x--', color=color)
    ax_vel.set_xlabel("Velocity [km/s]")
    ax_vel.grid(True, linestyle='--', color='lightgray')

    if has_lag:
        ax_vel_res.fill_betweenx([np.min(obs_data.height_lag)/1000,np.max(obs_data.height_lag)/1000], -obs_data.noise_vel/1000, obs_data.noise_vel/1000, color='darkgray', alpha=0.2)
        ax_vel_res.fill_betweenx([np.min(obs_data.height_lag)/1000,np.max(obs_data.height_lag)/1000], -2*obs_data.noise_vel/1000, 2*obs_data.noise_vel/1000, color='lightgray', alpha=0.2)
        ax_vel_res.plot([0, 0], ax_vel.get_ylim(), color='lightgray')
        ax_vel_res.set_xlabel("Res. Vel")
        ax_vel_res.grid(True, linestyle='--', color='lightgray')
        ax_vel_res.tick_params(labelleft=False)

    # LAG
    for station in (np.unique(obs_data.stations_lag) if has_lag else []):
        mask = obs_data.stations_lag == station
        color = getColor(station)
        # obs_data.lag[mask] = (obs_data.length[mask]) - ((24610)*(obs_data.time_lag[mask]))
        h, = ax_lag.plot(obs_data.lag[mask], obs_data.height_lag[mask]/1000, 'x--', color=color, label=station)
        station_handles.append(h); station_labels.append(str(station))
    ax_lag.set_xlabel("Lag [m]")
    ax_lag.grid(True, linestyle='--', color='lightgray')

    if has_lag:
        ax_lag_res.fill_betweenx([np.min(obs_data.height_lag)/1000,np.max(obs_data.height_lag)/1000], -obs_data.noise_lag, obs_data.noise_lag, color='darkgray', alpha=0.2)
        ax_lag_res.fill_betweenx([np.min(obs_data.height_lag)/1000,np.max(obs_data.height_lag)/1000], -2*obs_data.noise_lag, 2*obs_data.noise_lag, color='lightgray', alpha=0.2)
        ax_lag_res.plot([0, 0], ax_lag.get_ylim(), color='lightgray')
        ax_lag_res.set_xlabel("Res. Lag")
        ax_lag_res.grid(True, linestyle='--', color='lightgray')
        ax_lag_res.tick_params(labelleft=False)

    ### FIX AXIS LIMITS BEFORE PLOTTING SIM DATA ###
    for ax_main, ax_res in axes:
        if ax_res is None:
            # simulation only panel: same heights as the light curve, x range set by the simulation
            ax_main.set_ylim(ax_lum.get_ylim())
            continue
        xlim = ax_main.get_xlim()
        ylim = ax_main.get_ylim()
        ax_main.set_xlim(xlim)
        ax_main.set_ylim(ylim)
        ax_res.set_ylim(ylim)

    # # only for lag plot use the same y limits as mag plot
    # ax_lag.set_ylim(ax_mag.get_ylim())
    # ax_lag_res.set_ylim(ax_mag.get_ylim())
    # # for the max value of the x axis of te lag plot is 100 and keep the min value the same
    # ax_lag.set_xlim(ax_lag.get_xlim()[0], 100)


    #### SIMULATED DATA (Interpolated) ####
    if sim_data is not None:
        # # Integrate luminosity/magnitude if needed
        # if (1/obs_data.fps_lum) > sim_data.const.dt:
        #     sim_data.luminosity_arr, sim_data.abs_magnitude = integrateLuminosity(
        #         sim_data.time_arr, sim_data.time_arr, sim_data.luminosity_arr,
        #         sim_data.const.dt, obs_data.fps_lum, obs_data.P_0m
        #     )

        # Use a single photometric convention for every fit plot. In particular,
        # this honors a P_0m override supplied in the prior file.
        sim_luminosity_plot, sim_abs_magnitude_plot, _ = prepareSimulationPhotometry(
            sim_data, obs_data, integrate_to_camera=True
        )

        # SMOOTH PLOTTING using time-based sampling
        ax_lum.plot(sim_luminosity_plot, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)
        ax_mag.plot(sim_abs_magnitude_plot, sim_data.leading_frag_height_arr/1000, color=color_sim)
        ax_vel.plot(sim_data.leading_frag_vel_arr/1000, sim_data.leading_frag_height_arr/1000, color=color_sim)

        index = np.argmin(np.abs(sim_data.leading_frag_height_arr[~np.isnan(sim_data.leading_frag_height_arr)]-np.max(obs_data.height_lag)))
        # plot lag_arr vs leading_frag_time_arr withouth nan values
        sim_lag = (sim_data.leading_frag_length_arr-sim_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(sim_data.time_arr-sim_data.time_arr[index]))
            #   - ((24710)*(sim_data.time_arr-sim_data.time_arr[index]))
        sim_lag -= sim_lag[index]

        best_line, = ax_lag.plot(sim_lag, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)

        ###################################################################################
        # The photometric observations can start below the erosion heights.
        ###################################################################################

        # # The photometric observations can start below the erosion heights. Since
        # # the axes were frozen above, axhline would then be drawn outside the
        # # visible range (while still appearing in the velocity and lag panels).
        # # Expand only the photometric height ranges enough to show both markers,
        # # and keep their residual panels aligned with the corresponding main axes.
        # erosion_heights_km = np.asarray([
        #     sim_data.const.erosion_height_start,
        #     sim_data.const.erosion_height_change,
        # ], dtype=float)/1000
        # erosion_heights_km = erosion_heights_km[np.isfinite(erosion_heights_km)]

        # if erosion_heights_km.size:
        #     for ax_main, ax_res in ((ax_lum, ax_lum_res), (ax_mag, ax_mag_res)):
        #         y0, y1 = ax_main.get_ylim()
        #         y_min, y_max = min(y0, y1), max(y0, y1)
        #         marker_min = np.min(erosion_heights_km)
        #         marker_max = np.max(erosion_heights_km)
        #         margin = max(1.0, 0.02*(y_max - y_min))

        #         y_min = min(y_min, marker_min - margin)
        #         y_max = max(y_max, marker_max + margin)
        #         new_ylim = (y_min, y_max) if y0 < y1 else (y_max, y_min)
        #         ax_main.set_ylim(new_ylim)
        #         ax_res.set_ylim(new_ylim)

        # # add the sim_data.const.erosion_height_start a : line with below written "start of erosion outer shell"
        # ax_lum.axhline(y=sim_data.const.erosion_height_start/1000, color='gray', linestyle=':', linewidth=1.8)
        # # add a text "start of erosion outer shell" benith the line
        # ax_lum.text(ax_lum.get_xlim()[0]+1, sim_data.const.erosion_height_start/1000 - 1, "start of erosion outer shell", color='black', fontsize=8, verticalalignment='bottom', horizontalalignment='left')
        # # add the end of the erosion of the outer shell above the sim_data.const.erosion_height_change line
        # ax_lum.text(ax_lum.get_xlim()[0]+1, sim_data.const.erosion_height_change/1000 + 0.5, "end of erosion outer shell", color='black', fontsize=8, verticalalignment='bottom', horizontalalignment='left')
        # # add the sim_data.const.erosion_height_change a -. line with below written "start of erosion inner shell"
        # ax_lum.axhline(y=sim_data.const.erosion_height_change/1000, color='gray', linestyle='-.', linewidth=1.8) # , linewidth=1
        # ax_lum.text(ax_lum.get_xlim()[0]+1, sim_data.const.erosion_height_change/1000 - 1, "start of erosion inner shell", color='black', fontsize=8, verticalalignment='bottom', horizontalalignment='left')

        # ax_mag.axhline(y=sim_data.const.erosion_height_start/1000, color='gray', linestyle=':', linewidth=1.8)
        # ax_mag.axhline(y=sim_data.const.erosion_height_change/1000, color='gray', linestyle='-.', linewidth=1.8)

        # ax_vel.axhline(y=sim_data.const.erosion_height_start/1000, color='gray', linestyle=':', linewidth=1.8)
        # ax_vel.axhline(y=sim_data.const.erosion_height_change/1000, color='gray', linestyle='-.', linewidth=1.8)

        # ax_lag.axhline(y=sim_data.const.erosion_height_start/1000, color='gray', linestyle=':', linewidth=1.8)
        # ax_lag.axhline(y=sim_data.const.erosion_height_change/1000, color='gray', linestyle='-.', linewidth=1.8)




        # RESIDUALS (interpolated at obs heights)
        lum_res = obs_data.luminosity - np.interp(obs_data.height_lum, np.flip(sim_data.leading_frag_height_arr), np.flip(sim_luminosity_plot))
        mag_res = np.interp(obs_data.height_lum, np.flip(sim_data.leading_frag_height_arr), np.flip(sim_abs_magnitude_plot)) - obs_data.absolute_magnitudes
        vel_res = (obs_data.velocities - np.interp(obs_data.height_lag, np.flip(sim_data.leading_frag_height_arr), np.flip(sim_data.leading_frag_vel_arr)))/1000
        lag_res = obs_data.lag - np.interp(obs_data.height_lag, np.flip(sim_data.leading_frag_height_arr), np.flip(sim_lag))

        # ax_lum_res.plot(lum_res, obs_data.height_lum/1000, '.', color=color_sim)
        # ax_mag_res.plot(mag_res, obs_data.height_lum/1000, '.', color=color_sim)
        # ax_vel_res.plot(vel_res, obs_data.height_lag/1000, '.', color=color_sim)
        # ax_lag_res.plot(lag_res, obs_data.height_lag/1000, '.', color=color_sim)

        # LUMINOSITY residuals (station-based)
        for station in np.unique(obs_data.stations_lum):
            mask = np.where(obs_data.stations_lum == station)
            ax_lum_res.plot(lum_res[mask], obs_data.height_lum[mask]/1000, '.', color=station_colors[station])

        # MAGNITUDE residuals (station-based)
        for station in np.unique(obs_data.stations_lum):
            mask = np.where(obs_data.stations_lum == station)
            ax_mag_res.plot(mag_res[mask], obs_data.height_lum[mask]/1000, '.', color=station_colors[station])

        # VELOCITY residuals (station-based)
        for station in (np.unique(obs_data.stations_lag) if has_lag else []):
            mask = np.where(obs_data.stations_lag == station)
            height_plot = obs_data.height_lag[mask]/1000
            vel_plot = vel_res[mask]
            ax_vel_res.plot(vel_plot[1:], height_plot[1:], '.', color=station_colors[station])

        # LAG residuals (station-based)
        for station in (np.unique(obs_data.stations_lag) if has_lag else []):
            mask = np.where(obs_data.stations_lag == station)
            ax_lag_res.plot(lag_res[mask], obs_data.height_lag[mask]/1000, '.', color=station_colors[station])

    # take the index of the unique station_handles and station_labels
    unique_stations = {}
    for h, l in zip(station_handles, station_labels):
        if l not in unique_stations:  # exclude stations 01G and 02G from the legend  and l != '01G' and l != '02G'
            unique_stations[l] = h
    station_handles = list(unique_stations.values())
    station_labels  = list(unique_stations.keys())

    handles = [best_line] + station_handles
    labels  = [label_sim] + station_labels
    ax_lag.legend(handles, labels, loc='best', fontsize=8, frameon=True)

    ### Finalize and save ###
    plt.tight_layout()
    fig.savefig(os.path.join(output_folder, file_name + '_vs_height.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plotBestFitLumEfficiency(sim_results, obs_data, output_folder='', file_name=''):
    """Plot and summarize the luminous efficiency of the best-fit simulation.

    For ``lum_eff_type == 0``, ``const.lum_eff`` is already the fixed luminous
    efficiency in percent, so it is used directly and no efficiency model is
    re-evaluated.

    For all varying luminous-efficiency models, the simulation already contains
    the luminosity-weighted total efficiency in ``tau_total_arr`` (ratio). The
    reported statistics are therefore computed directly from the best-fit
    simulation as ``100*tau_total_arr``. When photometric observations are
    available, the median/range are evaluated only over the observed height
    interval so that unobserved parts of the simulated trajectory do not bias
    the summary.

    Returns:
        tau_median, tau_min, tau_max: Luminous efficiency statistics in percent.
    """

    const = sim_results.const
    lum_eff_type = int(getattr(const, 'lum_eff_type', 0))

    heights = np.asarray(sim_results.leading_frag_height_arr, dtype=float)
    finite_heights = np.isfinite(heights)
    if not np.any(finite_heights):
        raise ValueError('Best-fit simulation has no finite leading-fragment heights.')

    # Observed photometric height interval, used for the reported summary.
    obs_heights = np.asarray(getattr(obs_data, 'height_lum', []), dtype=float).reshape(-1)
    obs_heights = obs_heights[np.isfinite(obs_heights)]
    if obs_heights.size:
        obs_h_min = float(np.nanmin(obs_heights))
        obs_h_max = float(np.nanmax(obs_heights))
    else:
        obs_h_min = None
        obs_h_max = None

    # Type 0 is already given in percent in the constants. Do not recompute it.
    if lum_eff_type == 0:
        tau_median = float(const.lum_eff)
        tau_min = tau_median
        tau_max = tau_median
        tau_total_pct = np.full(heights.shape, tau_median, dtype=float)
        summary_region = 'fixed luminous efficiency'

    else:
        # MetSim stores tau arrays as ratios; convert to percent for plotting/reporting.
        tau_total_pct = 100.0*np.asarray(sim_results.tau_total_arr, dtype=float)

        valid = finite_heights & np.isfinite(tau_total_pct) & (tau_total_pct > 0.0)

        # Ignore timesteps with no emitted light, where a total luminous efficiency
        # is not observationally meaningful.
        luminosity = np.asarray(getattr(sim_results, 'luminosity_arr', []), dtype=float)
        if luminosity.shape == tau_total_pct.shape:
            valid &= np.isfinite(luminosity) & (luminosity > 0.0)

        summary_mask = valid.copy()
        summary_region = 'full simulated luminous trajectory'

        # Prefer the portion of the simulation constrained by photometry.
        if obs_h_min is not None and obs_h_max is not None:
            observed_mask = valid & (heights >= obs_h_min) & (heights <= obs_h_max)
            if np.any(observed_mask):
                summary_mask = observed_mask
                summary_region = 'observed photometric height range'

        tau_values = tau_total_pct[summary_mask]
        if tau_values.size == 0:
            raise ValueError('No finite positive luminous-efficiency values in the best-fit simulation.')

        tau_median = float(np.nanmedian(tau_values))
        tau_min = float(np.nanmin(tau_values))
        tau_max = float(np.nanmax(tau_values))

    # Save the best-fit luminous-efficiency curve beside the other fit plots.
    plot_dir = output_folder # os.path.join(output_folder, 'fit_plots')
    # os.makedirs(plot_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 7))

    # Total luminous efficiency.
    valid_total = finite_heights & np.isfinite(tau_total_pct)
    ax.plot(tau_total_pct[valid_total], heights[valid_total]/1000.0,
            color='k', linewidth=1.5, label='Total')

    # Main and erosion/grain contributions, matching the WMPL GUI convention.
    if lum_eff_type != 0:
        tau_main = 100.0*np.asarray(getattr(sim_results, 'tau_main_arr', []), dtype=float)
        if tau_main.shape == heights.shape:
            mask = finite_heights & np.isfinite(tau_main)
            ax.plot(tau_main[mask], heights[mask]/1000.0,
                    color='blue', linestyle='solid', linewidth=1, alpha=0.6, label='Main')

        tau_eroded = 100.0*np.asarray(getattr(sim_results, 'tau_eroded_arr', []), dtype=float)
        if tau_eroded.shape == heights.shape:
            mask = finite_heights & np.isfinite(tau_eroded)
            ax.plot(tau_eroded[mask], heights[mask]/1000.0,
                    color='purple', linestyle='dashed', linewidth=1, alpha=0.6, label='Erosion')

        # Individual complex-fragmentation contributions, when MetSim populated them.
        main_f_label = False
        main_ef_label = False
        grains_ef_label = False
        grains_d_label = False

        for frag_entry in (getattr(const, 'fragmentation_entries', None) or []):

            main_height = np.asarray(getattr(frag_entry, 'main_height_data', []), dtype=float)
            main_tau = np.asarray(getattr(frag_entry, 'main_tau', []), dtype=float)
            if main_height.size and main_tau.size and main_height.shape == main_tau.shape:
                label = None
                line_color = None

                if frag_entry.frag_type == 'F':
                    line_color = 'blue'
                    if not main_f_label:
                        label = 'Main F'
                        main_f_label = True

                elif frag_entry.frag_type == 'EF':
                    line_color = 'green'
                    if not main_ef_label:
                        label = 'Main EF'
                        main_ef_label = True

                if line_color is not None:
                    mask = np.isfinite(main_height) & np.isfinite(main_tau)
                    ax.plot(100.0*main_tau[mask], main_height[mask]/1000.0,
                            color=line_color, linestyle='dashed', linewidth=1,
                            alpha=0.5, label=label)

            grains_height = np.asarray(getattr(frag_entry, 'grains_height_data', []), dtype=float)
            grains_tau = np.asarray(getattr(frag_entry, 'grains_tau', []), dtype=float)
            if grains_height.size and grains_tau.size and grains_height.shape == grains_tau.shape:
                label = None
                line_color = None

                if frag_entry.frag_type == 'EF':
                    line_color = 'purple'
                    if not grains_ef_label:
                        label = 'Grains EF'
                        grains_ef_label = True

                elif frag_entry.frag_type == 'D':
                    line_color = 'red'
                    if not grains_d_label:
                        label = 'Grains D'
                        grains_d_label = True

                if line_color is not None:
                    mask = np.isfinite(grains_height) & np.isfinite(grains_tau)
                    ax.plot(100.0*grains_tau[mask], grains_height[mask]/1000.0,
                            color=line_color, linestyle='dashed', linewidth=1,
                            alpha=0.5, label=label)

    # Mark the interval over which the median is calculated.
    if obs_h_min is not None and obs_h_max is not None:
        ax.axhspan(obs_h_min/1000.0, obs_h_max/1000.0,
                   color='lightgray', alpha=0.25, label='Observed photometry')

    ax.axvline(tau_median, color='gray', linestyle=':', linewidth=1.2,
               label=f'Median = {tau_median:.3f}%')

    # y-axis is height in km is ranges from (obs_h_min-1000)/1000.0 and (obs_h_max+1000)/1000.0
    if obs_h_min is not None and obs_h_max is not None:
        ax.set_ylim((obs_h_min-1000)/1000.0, (obs_h_max+1000)/1000.0)

    ax.set_ylabel('Height [km]')
    ax.set_xlabel('Luminous efficiency [%]')
    ax.grid(True, linestyle='--', color='lightgray')
    ax.legend(fontsize=8)
    fig.tight_layout()

    out_path = os.path.join(plot_dir, file_name + '_lum_eff_vs_height.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    if lum_eff_type == 0:
        print(f'Luminous efficiency: {tau_median:.4f} % (fixed; lum_eff_type=0)')
    else:
        print(
            f'Best-fit luminous efficiency: median {tau_median:.4f} %, '
            f'range ({tau_min:.4f} - {tau_max:.4f}) % over the {summary_region}'
        )

    print(f'Saved best-fit luminous-efficiency plot: {out_path}')

    return tau_median, tau_min, tau_max


def plotDynestyResults(dynesty_run_results, obs_data, flags_dict, fixed_values, output_folder='', file_name='', log_file='', cores=None, save_backup=False, finish_run=False, wake_data=None):
    """ Plot the dynesty results (trace plots, corner plots) and save them.

    Arguments:
        dynesty_run_results: [object] Result object from dynesty sampling.
        obs_data: [object] Object containing the observational data.
        flags_dict: [dict] Dictionary of flags for parameters.
        fixed_values: [dict] Dictionary of fixed parameter values.
        wake_data: [object] Optional wake data to include wake parameters in the summary and plots.
    Keyword arguments:
        output_folder: [str] Path to save plots. '' by default.
        file_name: [str] Base name for output files. '' by default.
        log_file: [str] Path to log file. '' by default.
        cores: [int] Number of cores (unused in this function but kept for signature compatibility). None by default.
        save_backup: [bool] Flag to save backup json files. False by default.

    Return:
        None

    """

    if not (DYNESTY_FOUND or NAUTILUS_FOUND):
        print("No nested sampling package found. Install dynesty or nautilus to use these functions.")
        return

    if log_file == '':
        log_file = os.path.join(output_folder, f"log_{file_name}.txt")

    flag_wake=False
    if wake_data is not None and len(wake_data) > 0:
        flag_wake=True
        print("\nWake data provided. Will include wake parameters in the dynesty summary and plots if available.\n")

    # check if _combined in the file_name
    if '_combined' in file_name:
        # remove _combined from the file_name
        file_name = file_name.replace('_combined', '')

    # Capture the printed output of summary()
    summary_buffer = io.StringIO()
    sys.stdout = summary_buffer  # Redirect stdout
    print(dynesty_run_results.summary())
    # dynesty_run_results.summary()  # This prints to the buffer instead of stdout
    sys.stdout = sys.__stdout__  # Reset stdout
    summary_str = summary_buffer.getvalue()  # Get the captured text
    # delete None if present
    summary_str = summary_str.replace('None', '')
    # print the summary to screen
    print(summary_str)
    # nautilus results have no live-point history / particle IDs: skip the runplot and the connected traces
    is_nautilus = isinstance(dynesty_run_results, RestoredDynestyResults) and dynesty_run_results.get("sampler") == "nautilus"
    try:
        if is_nautilus:
            raise ValueError("the runplot needs the dynesty live-point history, not available for nautilus runs")
        fig, axes = dyplot.runplot(dynesty_run_results,
                                    label_kwargs={"fontsize": 15},  # Reduce axis label size
                                    )
        # save the figure
        plt.savefig(output_folder +os.sep+ file_name +'_dynesty_runplot.png',
                    bbox_inches='tight',
                    pad_inches=0.1,       # a little padding around the edge
                    dpi=300)
        plt.close(fig)
    except Exception as e:
        print(f"\nError generating dynesty runplot: {e}\nSkipping dynesty runplot generation, only possible when .dynesty is correctly read.\n")

    variables = list(flags_dict.keys())

    # logwt = dynesty_run_results.logwt

    # # Subtract the maximum logwt for numerical stability
    # logwt_shifted = logwt - np.max(logwt)
    # weights = np.exp(logwt_shifted)

    samples_results = np.asarray(dynesty_run_results.samples, dtype=float)
    logl_results = np.asarray(dynesty_run_results.logl, dtype=float)
    weights = np.asarray(dynesty_run_results.importance_weights(), dtype=float).copy()

    print(
        "Dynesty result diagnostics: "
        f"samples={samples_results.shape}, "
        f"non-finite sample values={np.size(samples_results) - np.count_nonzero(np.isfinite(samples_results))}, "
        f"finite logL={np.count_nonzero(np.isfinite(logl_results))}/{logl_results.size}, "
        f"finite weights={np.count_nonzero(np.isfinite(weights))}/{weights.size}"
    )

    weights[~np.isfinite(weights) | (weights < 0.0)] = 0.0
    weight_sum = float(np.sum(weights))
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise RuntimeError(
            "Dynesty importance weights are all invalid. Check whether every likelihood was -inf "
            "and inspect the checkpoint before plotting."
        )
    weights /= weight_sum

    samples_equal = samples_results.copy()

    # all_samples = dynesty.utils.resample_equal(dynesty_run_results.samples, weights)

    # Mapping of original variable names to LaTeX-style labels
    variable_map = {
        'v_init': r"$v_0$ [km/s]",
        'zenith_angle': r"$z_c$ [rad]",
        'm_init': r"$m_0$ [kg]",
        'rho': r"$\rho$ [kg/m$^3$]",
        'sigma': r"$\sigma$ [kg/MJ]",
        'erosion_height_start': r"$h_e$ [km]",
        'erosion_coeff': r"$\eta$ [kg/MJ]",
        'erosion_mass_index': r"$s$",
        'erosion_mass_min': r"$m_{l}$ [kg]",
        'erosion_mass_max': r"$m_{u}$ [kg]",
        'erosion_height_change': r"$h_{e2}$ [km]",
        'erosion_coeff_change': r"$\eta_{2}$ [kg/MJ]",
        'erosion_rho_change': r"$\rho_{2}$ [kg/m$^3$]",
        'erosion_sigma_change': r"$\sigma_{2}$ [kg/MJ]",
        'compressive_strength': r"$P_{compress}$ [Pa]",
        'disruption_height': r"$h_{disr}$ [km]",
        'disruption_erosion_coeff': r"$\eta_{disr}$ [kg/MJ]",
        'disruption_mass_index': r"$s$",
        'disruption_mass_min_ratio': r"$m_{min}/m_{disr}$",
        'disruption_mass_max_ratio': r"$m_{max}/m_{disr}$",
        'disruption_mass_grain_ratio': r"$m_{gr}/m_{disr}$",
        'height': r"$h$ [km]",
        'mass_percent': r"$m_{percent}$ [\%]",
        'number': r"$N$",
        'sigma': r"$\sigma$ [kg/MJ]",
        'erosion_coeff': r"$\eta$ [kg/MJ]",
        'grain_mass_min': r"$m_{l}$ [kg]",
        'grain_mass_max': r"$m_{u}$ [kg]",
        'mass_index': r"$s$",
        'wake_psf': r"$PSF_{wake}$ [m]",
        'noise_lag': r"$\sigma_{lag}$ [m]",
        'noise_lum': r"$\sigma_{lum}$ [W]",
        'noise_wake': r"$\sigma_{wake}$ [ADUs]"
    }

    # Mapping of original variable names to LaTeX-style labels
    variable_map_plot = {
        'v_init': r"$v_0$ [m/s]",
        'zenith_angle': r"$z_c$ [rad]",
        'm_init': r"$m_0$ [kg]",
        'rho': r"$\rho$ [kg/m$^3$]",
        'sigma': r"$\sigma$ [kg/J]",
        'erosion_height_start': r"$h_e$ [m]",
        'erosion_coeff': r"$\eta$ [kg/J]",
        'erosion_mass_index': r"$s$",
        'erosion_mass_min': r"$m_{l}$ [kg]",
        'erosion_mass_max': r"$m_{u}$ [kg]",
        'erosion_height_change': r"$h_{e2}$ [m]",
        'erosion_coeff_change': r"$\eta_{2}$ [kg/J]",
        'erosion_rho_change': r"$\rho_{2}$ [kg/m$^3$]",
        'erosion_sigma_change': r"$\sigma_{2}$ [kg/J]",
        'compressive_strength': r"$P_{compress}$ [Pa]",
        'disruption_height': r"$h_{disr}$ [m]",
        'disruption_erosion_coeff': r"$\eta_{disr}$ [kg/J]",
        'disruption_mass_index': r"$s$",
        'disruption_mass_min_ratio': r"$m_{min}/m_{disr}$",
        'disruption_mass_max_ratio': r"$m_{max}/m_{disr}$",
        'disruption_mass_grain_ratio': r"$m_{gr}/m_{disr}$",
        'height': r"$h$ [m]",
        'mass_percent': r"$m_{percent}$ [\%]",
        'number': r"$N$",
        'sigma': r"$\sigma$ [kg/J]",
        'erosion_coeff': r"$\eta$ [kg/J]",
        'grain_mass_min': r"$m_{l}$ [kg]",
        'grain_mass_max': r"$m_{u}$ [kg]",
        'mass_index': r"$s$",
        'wake_psf': r"$PSF_{wake}$ [m]",
        'noise_lag': r"$\sigma_{lag}$ [m]",
        'noise_lum': r"$\sigma_{lum}$ [W]",
        'noise_wake': r"$\sigma_{wake}$ [ADUs]"
    }

    # check if there are variables in the flags_dict that are not in the variable_map
    for variable in variables:

        fragmentation_regex = r'_([A-Z]{1,2})\d+'
        # check if variable is a fragmentation variable
        if re.search(fragmentation_regex, variable):
            # save in regex_var and take the variable without the fragmentation part
            fragm_type = re.search(fragmentation_regex, variable).group(0)
            # print(f"Found fragmentation variable: {fragm_type}")
            # now take the one that matches the regex
            variable_with_no_fragm_type = variable.replace(fragm_type, "")
            # print(f"Found fragmentation type: {variable_with_no_fragm_type}")
            # delete the _ from fragm_type
            fragm_type = fragm_type.replace("_", "")
            # add to the fragmentation map for the variable the name that is identical to regex_var
            variable_map[variable] = fragm_type+' '+variable_map[variable_with_no_fragm_type]
            variable_map_plot[variable] = fragm_type+' '+variable_map_plot[variable_with_no_fragm_type]

        if variable not in variable_map:
            print(f"Warning: {variable} not found in variable_map")
            # Add the variable to the map with a default label
            variable_map[variable] = variable
        if variable not in variable_map_plot:
            print(f"Warning: {variable} not found in variable_map_plot")
            # Add the variable to the map with a default label
            variable_map_plot[variable] = variable
    labels = [variable_map[variable] for variable in variables]
    labels_plot = [variable_map_plot[variable] for variable in variables]

    ndim = len(variables)
    sim_num = np.argmax(dynesty_run_results.logl)
    # print('Best Fit index:', sim_num)
    # copy the Best Fit values
    best_guess = copy.deepcopy(dynesty_run_results.samples[sim_num])
    best_guess_table = copy.deepcopy(dynesty_run_results.samples[sim_num])
    # for variable in variables: for
    for i, variable in enumerate(variables):
        if 'log' in flags_dict[variable]:
            samples_equal[:, i] = 10**(samples_equal[:, i])
            # all_samples[:, i] = 10**(all_samples[:, i])
            best_guess[i] = 10**(best_guess[i])
            best_guess_table[i] = 10**(best_guess_table[i])
            labels_plot[i] =r"$\log_{10}$(" +labels_plot[i]+")"
        # check variable is 'v_init' or 'erosion_height_start' divide by 1000
        if 'v_init' in variable or 'height' in variable:
            samples_equal[:, i] = samples_equal[:, i]/1000
            best_guess_table[i] = best_guess_table[i]/1000
        # check variable is 'erosion_coeff' or 'sigma' divide by 1e6
        if 'sigma' in variable or 'erosion_coeff' in variable:
            samples_equal[:, i] = samples_equal[:, i]*1e6
            best_guess_table[i] = best_guess_table[i]*1e6

    constjson_bestfit = Constants()

    constjson_bestfit.__dict__['P_0m'] = obs_data.P_0m
    constjson_bestfit.__dict__['lum_eff_type'] = obs_data.lum_eff_type
    constjson_bestfit.__dict__['disruption_on'] = obs_data.disruption_on
    constjson_bestfit.__dict__['wake_psf'] = obs_data.wake_psf
    constjson_bestfit.__dict__['wake_heights'] = obs_data.wake_heights
    constjson_bestfit.__dict__['dens_co'] = obs_data.dens_co
    constjson_bestfit.__dict__['dt'] = obs_data.dt
    constjson_bestfit.__dict__['erosion_bins_per_10mass'] = getattr(obs_data, 'erosion_bins_per_10mass', constjson_bestfit.erosion_bins_per_10mass)
    constjson_bestfit.__dict__['h_kill'] = obs_data.h_kill
    constjson_bestfit.__dict__['v_kill'] = obs_data.v_kill

    # change Constants that have the same variable names and the one fixed
    for variable in variables:
        if variable in constjson_bestfit.__dict__.keys():
            constjson_bestfit.__dict__[variable] = best_guess[variables.index(variable)]

    normalization_method = "peak"
    align_method = "correlate"
    # do te same for the fixed values
    for variable in fixed_values.keys():
        if variable in constjson_bestfit.__dict__.keys():
            constjson_bestfit.__dict__[variable] = fixed_values[variable]
            print(f"Fixed value for {variable}: {fixed_values[variable]}")
        if variable == 'wake_norm':
            normalization_method = fixed_values[variable]
        if variable == 'wake_align':
            align_method = fixed_values[variable]

    # no wake options in the prior (wake not part of the fit): plot both peak and area normalizations
    wake_in_prior = any(k in variables or k in fixed_values for k in ('noise_wake', 'wake_norm', 'wake_align'))
    wake_norm_methods = [normalization_method] if wake_in_prior else ["peak", "area"]

    def plotWakeOverviewAllNorms(*args, likelihood_heights=False, **kwargs):
        # wake not in the prior: no likelihood heights assumed, only the plain overview
        if likelihood_heights and not wake_in_prior:
            return
        for norm_method in wake_norm_methods:
            plotWakeOverviewOptions(*args, normalization_method=norm_method, align_method=align_method, **kwargs)

    noise_wake_array = None
    altitudes_noises_wake = None
    flag_wake_varing_noise = False
    for variable in fixed_values.keys():
        if 'ht' in variable:
            flag_wake_varing_noise = True
            if hasattr(obs_data, 'altitudes_noises_wake'):
                altitudes_noises_wake = obs_data.altitudes_noises_wake
            if hasattr(obs_data, 'noise_wake_array'):
                noise_wake_array = obs_data.noise_wake_array


    def convertToSerializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif obj is None:
            return None
        elif isinstance(obj, dict):
            return {key: convertToSerializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convertToSerializable(item) for item in obj]
        else:
            return obj

    print('Best Fit:')
    # write the best fit variable names and then the Best Fit values
    for i in range(len(best_guess)):
        print(variables[i],':\t', best_guess[i])
    # print('logL:', dynesty_run_results.logl[sim_num])
    # copy the dynesty_run_results results to a variable avoid overwriting the original one
    dynesty_run_results_new = copy.deepcopy(dynesty_run_results)
    obs_data_logL = copy.deepcopy(obs_data)
    best_guess_logL = logLikelihoodDynesty(dynesty_run_results_new.samples[sim_num], obs_data_logL, flags_dict, fixed_values, timeout=20, wake_data=wake_data)
    print('logL:', best_guess_logL, ' dynesty logL:', dynesty_run_results.logl[sim_num])

    real_logL = None
    diff_logL = None
    if hasattr(obs_data, 'const'):

        # copy the variables list
        variables_real = copy.deepcopy(variables)
        flags_dict_real = copy.deepcopy(flags_dict)
        fixed_values_real = copy.deepcopy(fixed_values)
        # chek in variables there is noise_lag or noise_lum and if so remove it from the list
        if 'noise_lag' in variables:
            variables_real.remove('noise_lag')
            del flags_dict_real['noise_lag']
            # add in the fixed_values_real the noise_lag value that was introduced
            fixed_values_real['noise_lag'] = obs_data.noise_lag
        if 'noise_lum' in variables:
            variables_real.remove('noise_lum')
            del flags_dict_real['noise_lum']
            # add in the fixed_values_real the noise_lum value that was introduced
            fixed_values_real['noise_lum'] = obs_data.noise_lum
        if 'noise_wake' in variables:
            variables_real.remove('noise_wake')
            del flags_dict_real['noise_wake']
            # add in the fixed_values_real the noise_wake value that was introduced
            fixed_values_real['noise_wake'] = obs_data.noise_wake

        # feed variables in the obs_data.const of obs_data as guess_var
        guess_real = [obs_data.const[variable] for variable in variables_real if variable in obs_data.const]

        # remove the 'log' from the flags_dict_copy
        for variable in variables_real:
            if 'log' in flags_dict_real[variable]:
                flags_dict_real[variable] = [flag for flag in flags_dict_real[variable] if flag != 'log']

        real_logL = logLikelihoodDynesty(guess_real, obs_data, flags_dict_real, fixed_values_real, timeout=20, wake_data=wake_data)
        diff_logL = best_guess_logL - real_logL
        # use logLikelihoodDynesty to compute the logL
        print('REAL logL:', real_logL)
        print('DIFF logL:', diff_logL)

    ### PLOT best fit ###

    # create a folder to save the fit plots
    if not os.path.exists(output_folder +os.sep+ 'fit_plots'):
        os.makedirs(output_folder +os.sep+ 'fit_plots')

    best_guess_obj_plot = runSimulationDynesty(best_guess, obs_data, variables, fixed_values, flag_wake=flag_wake)

    best_wake_score = None
    best_wake_rmsd = None
    if flag_wake:
        # obs_data_logL retains the best sample's fitted/fixed noise, even when
        # later truth/mode/mean/median evaluations change obs_data in place.
        best_wake_score = computeWakeLogLikelihood(
            best_guess_obj_plot, wake_data, obs_data_logL,
            normalization_method=normalization_method, align_method=align_method,
            return_details=True,
        )

    tau_median = np.nan
    tau_min = np.nan
    tau_max = np.nan
    try:
        tau_median, tau_min, tau_max = plotBestFitLumEfficiency(
            best_guess_obj_plot, obs_data, output_folder=output_folder, file_name=file_name
        )
    except Exception as e:
        print(f"Error summarizing best-fit luminous efficiency: {e}")

    try:
        # find erosion change height
        if 'erosion_height_change' in variables and 'm_init' in variables:
            erosion_height_change = best_guess[variables.index('erosion_height_change')]
            m_init = best_guess[variables.index('m_init')]

            heights = np.array(best_guess_obj_plot.leading_frag_height_arr, dtype=np.float64)[:-1]
            mass_best = np.array(best_guess_obj_plot.mass_total_active_arr, dtype=np.float64)[:-1]

            # mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]
            mass_before = best_guess_obj_plot.const.mass_at_erosion_change
            # if mass_before is None use the old method
            if mass_before is None:
                mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]

            # plot the two density the first one on top and te second one after
            plt.subplots(2, 1, figsize=(5, 10))
            plt.subplot(2, 1, 1)
            ax = plt.gca()
            # plot the
            _plotDistribWeighted(
                samples_equal[:, variables.index('rho')].astype(float),
                weights=weights,
                output_folder=output_folder,
                file_name=file_name,
                var_name='rho',
                label='$\\rho$ [kg/m$^3$]',
                colors='gray',
                ax_dist=ax
            )
            plt.subplot(2, 1, 2)
            ax = plt.gca()
            _plotDistribWeighted(
                samples_equal[:, variables.index('erosion_rho_change')].astype(float),
                weights=weights,
                output_folder=output_folder,
                file_name=file_name,
                var_name='erosion_rho_change',
                label='$\\rho_{2}$ [kg/m$^3$]',
                colors='darkgray',
                ax_dist=ax
            )

            # save the figure
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, file_name + '_rho_distrib_two_rhos.png'), dpi=300, bbox_inches='tight')
            plt.close()

            # # precise erosion tal energy calculation ########################
            rho_total_arr = samples_equal[:, variables.index('rho')].astype(float)*(abs(m_init-mass_before)/m_init) + samples_equal[:, variables.index('erosion_rho_change')].astype(float)*(mass_before/m_init)
        else:
            rho_total_arr = samples_equal[:, variables.index('rho')].astype(float)

        rho_median_approx, rho_low95_approx, rho_high95_approx = _plotDistribWeighted(
            rho_total_arr,
            weights=weights,
            output_folder=output_folder,
            file_name=file_name,
            var_name='rho_mass_weighted',
            label='$\\rho$ [kg/m$^3$]')
        # rho_low95_approx, rho_median_approx, rho_high95_approx = _quantile(rho_total_arr, [0.025, 0.5, 0.975], weights=weights)
        print(f"Approx. mass weighted $\\rho$ : {rho_median_approx:.2f} 95CI ({rho_low95_approx:.2f} - {rho_high95_approx:.2f}) kg/m^3")
    except Exception as e:
        print(f"Error calculating rho distributions: {e}\nSkipping rho distribution calculations.\n")

    # Recompute best-fit magnitude with the prior-selected P_0m before using
    # the residuals to estimate the magnitude noise shown in fit_plots.
    _, best_guess_abs_magnitude_plot, _ = prepareSimulationPhotometry(
        best_guess_obj_plot, obs_data, integrate_to_camera=True
    )
    sim_mag = np.interp(obs_data.height_lum,
                                    np.flip(best_guess_obj_plot.leading_frag_height_arr),
                                    np.flip(best_guess_abs_magnitude_plot))

    # make the difference between the no_noise_mag and the obs_data.abs_magnitude
    sim_diff_mag = sim_mag - obs_data.absolute_magnitudes

    obs_data.noise_mag = np.nanstd(sim_diff_mag)


    try:
        # make a timer so that it does not take too much in
        fixed_values_final_mass = copy.deepcopy(fixed_values)
        # run the best simulations with h_kill = 1 and v_kill = 1.7
        fixed_values_final_mass['h_kill'] = 1
        fixed_values_final_mass['v_kill'] = 2500 # set to 2500 m/s to avoid killing the simulation too early and have a better estimate of the total radiated energy
        # constjson_bestfit_final_mass.__dict__['h_kill'] = 1
        # constjson_bestfit_final_mass.__dict__['v_kill'] = 2500 # set to 2500 m/s to avoid killing the simulation too early and have a better estimate of the total radiated energy
        best_guess_obj_plot_kill = runSimulationDynesty(best_guess, obs_data, variables, fixed_values_final_mass)
        # print the file_name then the initial mass the final mass
        final_mass = best_guess_obj_plot_kill.mass_total_active_arr[-2]
        final_mass_percent = (final_mass/best_guess_obj_plot_kill.mass_total_active_arr[0])*100
        size_final = ((final_mass/(4/3*np.pi*best_guess_obj_plot_kill.const.rho))**(1/3))*2 * 1e6 # diameter in microns
        print(f"Initial stop : {file_name}, initial mass: {best_guess_obj_plot.mass_total_active_arr[0]:.2g} kg, final mass: {best_guess_obj_plot.mass_total_active_arr[-2]:.2g} kg, final mass in percent {((best_guess_obj_plot.mass_total_active_arr[-2]/best_guess_obj_plot.mass_total_active_arr[0])*100):.2g} %")
        print(f"Stop at 2.5 km/s {file_name}: initial mass: {best_guess_obj_plot.mass_total_active_arr[0]:.2g} kg, final mass: {final_mass:.2g} kg, final mass in percent {(final_mass_percent):.2g} %, final size: {size_final:.2f} microns")

        # create a plot that shows how the mass [:-1] varies against height [:-1]
        plt.subplots(1, 3, figsize=(15, 5))

        plt.subplot(1, 3, 2)
        # plt.plot(best_guess_obj_plot.leading_frag_height_arr[:-1], best_guess_obj_plot.mass_total_active_arr[:-1], label='Best Fit')
        plt.plot(best_guess_obj_plot_kill.mass_total_active_arr[:-1],best_guess_obj_plot_kill.leading_frag_height_arr[:-1]/1000,'k', label='Best Fit')
        # create a shaded are where we see the meteor give the observe values  np.max(obs_data.height_lum)/1000 and np.min(obs_data.height_lum)/1000
        plt.axhspan(np.min(obs_data.height_lum)/1000, np.max(obs_data.height_lum)/1000, color='lightgray', alpha=0.5, label='Observed meteor data')
        # if the final velocity is higher than 1.71 then the stop was because the mass was below 10^-14 kg
        if best_guess_obj_plot_kill.leading_frag_vel_arr[-2] > 2510:
           # plt.text(final_mass, best_guess_obj_plot_kill.leading_frag_height_arr[-2]/1000, 'Stop at mass limit', color='red', fontsize=8, ha='center', va='bottom')
            plt.plot(final_mass, best_guess_obj_plot_kill.leading_frag_height_arr[-2]/1000, 'rx', label=f"Fully ablated (stop at mass limit)")
        # # else:
        #     # put dot where it reac 1.7 km/s i.e. at the end of the plot
        #     plt.plot(final_mass, best_guess_obj_plot_kill.leading_frag_height_arr[-2]/1000, 'ro', label=f"Stop at {best_guess_obj_plot_kill.leading_frag_vel_arr[-2]/1000:.2f} km/s")


        # display the leggen left up
        plt.legend(loc='upper left', fontsize=10)
        # add the label
        # plt.ylabel('Height [km]')
        plt.xlabel('Mass [kg]')
        # take the current y axis value
        y_axis = plt.gca().get_ylim()
        # start the y axis np.max(obs_data.height_lum)/1000 + 10
        plt.ylim(y_axis[0], np.max(obs_data.height_lum)/1000 + 10)
        # make x log
        plt.xscale('log')
        # plt.title(f"Mass vs Height for {file_name}")
        plt.grid(True, linestyle='--', color='lightgray')

        plt.subplot(1, 3, 1)
        # put the absolute magnitude vs height plot with the obs_data and the best_guess_obj_plot
        # plt.plot(obs_data.absolute_magnitudes, obs_data.height_lum/1000, color='k', label='Observed data')
        _, best_guess_kill_abs_magnitude_plot, _ = prepareSimulationPhotometry(
            best_guess_obj_plot_kill, obs_data, integrate_to_camera=True
        )
        plt.plot(best_guess_kill_abs_magnitude_plot[:-1], best_guess_obj_plot_kill.leading_frag_height_arr[:-1]/1000, color='k', label='Best Fit')
        plt.axhspan(np.min(obs_data.height_lum)/1000, np.max(obs_data.height_lum)/1000, color='lightgray', alpha=0.5, label='Observed meteor data')
        plt.xlabel('Absolute Magnitude [-]')
        plt.ylabel('Height [km]')
        plt.grid(True, linestyle='--', color='lightgray')
        plt.ylim(y_axis[0], np.max(obs_data.height_lum)/1000 + 10)
        # invert the x axis
        plt.gca().invert_xaxis()
        plt.legend(loc='upper left', fontsize=10)
        plt.subplot(1, 3, 3)
        # put the velocity data
        plt.plot(best_guess_obj_plot_kill.leading_frag_vel_arr[:-1]/1000, best_guess_obj_plot_kill.leading_frag_height_arr[:-1]/1000, color='k', label='Best Fit')
        plt.axhspan(np.min(obs_data.height_lum)/1000, np.max(obs_data.height_lum)/1000, color='lightgray', alpha=0.5, label='Observed meteor data')

        if best_guess_obj_plot_kill.leading_frag_vel_arr[-2] < 2510:
            #put dot where it reac 1.7 km/s i.e. at the end of the plot
            plt.plot(best_guess_obj_plot_kill.leading_frag_vel_arr[-2]/1000, best_guess_obj_plot_kill.leading_frag_height_arr[-2]/1000, 'ro', label=f"Stop at {best_guess_obj_plot_kill.leading_frag_vel_arr[-2]/1000:.2f} km/s")

        plt.legend(loc='upper left', fontsize=10)
        plt.ylim(y_axis[0], np.max(obs_data.height_lum)/1000 + 10)
        plt.grid(True, linestyle='--', color='lightgray')
        plt.xlabel('Velocity [km/s]')
        # plt.ylabel('Height [km]')

        plt.tight_layout()
        plt.savefig(output_folder +os.sep+ file_name +'_mass_vs_height.png', dpi=300, bbox_inches='tight')
        plt.close()


    except Exception as e:
        print("Error calculating tau real:", e)

    # try:
    #     # find the index of m_init in variables
    #     tau_real = (calcRadiatedEnergy(np.array(obs_data.time_lum), np.array(obs_data.absolute_magnitudes), P_0m=obs_data.P_0m))/(simpson(np.array(best_guess_obj_plot.luminosity_arr[index_up:index_down]),x=np.array(best_guess_obj_plot.time_arr[index_up:index_down]))/(tau_median/100.0))*100
    #     print(f"first heigth obs: {np.max(obs_data.height_lum):.2f} m, last height obs: {obs_data.height_lum[-1]:.2f} m, first height sim: {best_guess_obj_plot.leading_frag_height_arr[index_up]:.2f} m, last height sim: {best_guess_obj_plot.leading_frag_height_arr[index_down]:.2f} m")
    #     print(f"total radiated energy:", calcRadiatedEnergy(np.array(obs_data.time_lum), np.array(obs_data.absolute_magnitudes), P_0m=obs_data.P_0m), "J and total simulated radiated energy:",simpson(np.array(best_guess_obj_plot.luminosity_arr[index_up:index_down]),x=np.array(best_guess_obj_plot.time_arr[index_up:index_down]))/(tau_median/100.0),"J")
    #     print(f"Tau real best fit: {tau_real:.4f} %")
    # except Exception as e:
    #     print("Error calculating tau real:", e)
    #     tau_real = None

    # Plot the data with residuals and the best fit
    plotSimVsObsResiduals(obs_data_logL, best_guess_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_best_fit")
    plotObsVsHeight(obs_data_logL, best_guess_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_best_fit")
    # plotObsVsHeight(obs_data, None, output_folder , file_name + "_data_only")
    if flag_wake:
        noise_wake_plot = (None if getattr(obs_data_logL, "noise_wake_array", None) is not None
                           else obs_data_logL.noise_wake)
        try:
            plotWakeOverviewAllNorms(best_guess_obj_plot, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_bestLogL", likelihood_heights=True, noise_guess=noise_wake_plot, lenMax=None)
        except Exception as e:
            print(f"Error plotting wake overview options: {e}")
        # put None to wake_heights in obs_data_NoneWakeHeights
        obs_data_NoneWakeHeights = copy.deepcopy(obs_data)
        obs_data_NoneWakeHeights.wake_heights = None
        # if among fixed_values there is wake_heights remove it
        fixed_NoneWakeHeights = copy.deepcopy(fixed_values)
        if 'wake_heights' in fixed_NoneWakeHeights:
            del fixed_NoneWakeHeights['wake_heights']
        best_guess_obj_plot_NoneWakeHeights = runSimulationDynesty(best_guess, obs_data_NoneWakeHeights, variables, fixed_NoneWakeHeights, flag_wake=flag_wake)
        # Post-fit diagnostic only: use existing simulations, no new inversion.
        # Fixed observed-distance window; independent of fitted wake noise.
        try:
            best_wake_rmsd = computeBestFitWakeRMSD(
                best_guess_obj_plot_NoneWakeHeights, best_guess_obj_plot, wake_data,
                normalization_method=normalization_method, align_method=align_method,
            )
        except (ValueError, FloatingPointError, ZeroDivisionError) as exc:
            print(f"Best-fit wake RMSD unavailable: {exc}")
        plotWakeOverviewAllNorms(best_guess_obj_plot_NoneWakeHeights, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_best", noise_guess=noise_wake_plot)
        plotWakeOverviewAllNorms(
            best_guess_obj_plot_NoneWakeHeights, wake_data, output_folder + os.sep + 'fit_plots',
            file_name + "_best_withLikelihoodHeights",
            likelihood_heights=True,
            noise_guess=noise_wake_plot, color='black',
            likelihood_sr=best_guess_obj_plot, max_likelihood_heights=8,
        )

    _ = constructConstants(best_guess, obs_data, variables, fixed_values, dir_path=output_folder +os.sep+ 'fit_plots', file_name= file_name + '_sim_fit_dynesty_BestGuess.json')

    ### TABLE OF POSTERIOR SUMMARY STATISTICS ###

    def summaryResultsTable(results,
                            variables,
                            labels_plot,
                            flags_dict_total,
                            smooth=0.02):
        """ Summarize dynesty results, using the sample of max weight as the mode.

        Arguments:
            results: [object] Dynesty results object.
            variables: [list] List of variable names.
            labels_plot: [list] List of variable labels for plotting.
            flags_dict_total: [dict] Dictionary of flags for parameter transformation.

        Keyword arguments:
            smooth: [float or int] Smoothing parameter for histogram, or number of bins if int. 0.02 by default.

        Return:
            summary_df: [pandas.DataFrame] DataFrame containing detailed statistics (Low95, Mode, Mean, Median, High95) with units.
            summary_df_sml: [pandas.DataFrame] DataFrame containing statistics with only log transformations applied.

        """
        samples = np.asarray(results.samples, dtype=float)  # shape (nsamps, ndim)
        weights = np.asarray(results.importance_weights(), dtype=float).reshape(-1)

        if samples.ndim != 2 or samples.shape[0] != weights.size:
            raise ValueError(f"Summary samples/weights mismatch: {samples.shape} versus {weights.shape}")

        # normalize only finite, non-negative weights
        w = weights.copy()
        w[~np.isfinite(w) | (w < 0.0)] = 0.0
        w_sum = float(np.sum(w))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            raise RuntimeError("Cannot summarize posterior: importance weights are invalid")
        w /= w_sum

        # find the single sample index with highest weight
        mode_idx = np.nanargmax(w)   # index of peak-weight sample
        mode_raw = samples[mode_idx] # array shape (ndim,)

        rows = []
        rows_sml = []
        for i, (var, lab) in enumerate(zip(variables, labels_plot)):
            x = samples[:, i].astype(float)
            # Keep only finite coordinates with usable weights.
            mask = np.isfinite(x) & np.isfinite(w) & (w >= 0.0)
            x_valid = x[mask]
            w_valid = w[mask]
            if x_valid.size == 0 or np.sum(w_valid) <= 0.0:
                rows.append((var, lab, *([np.nan]*6)))
                rows_sml.append((var, lab, *([np.nan]*6)))
                continue
            w_valid = w_valid/np.sum(w_valid)

            # weighted quantiles
            low95, med, high95 = _quantile(x_valid,
                                        [0.025, 0.5, 0.975],
                                        weights=w_valid)
            # weighted mean
            mean_raw = np.sum(x_valid*w_valid)
            # simple mode from max-weight sample
            mode_value = mode_raw[i]

            # mode via corner logic, using the same finite subset.
            lo, hi = float(np.min(x_valid)), float(np.max(x_valid))
            if not hi > lo:
                mode_Ndim = lo
            else:
                if isinstance(smooth, int):
                    hist, edges = np.histogram(
                        x_valid, bins=smooth, weights=w_valid, range=(lo, hi)
                    )
                else:
                    nbins = int(round(10./smooth))
                    hist, edges = np.histogram(
                        x_valid, bins=nbins, weights=w_valid, range=(lo, hi)
                    )
                    hist = norm_kde(hist, 10.0)
                centers = 0.5*(edges[1:] + edges[:-1])
                mode_Ndim = centers[np.argmax(hist)]

            # now apply your log & unit transforms *after* computing stats
            def transform(v):
                if 'log' in flags_dict_total.get(var, ''):
                    v = 10**v
                if 'v_init' in var or 'height' in var:
                    v = v/1e3
                if 'sigma' in var or 'erosion_coeff' in var:
                    v = v*1e6
                return v

            def logTransf(v):
                if 'log' in flags_dict_total.get(var, ''):
                    v = 10**v
                return v

            rows.append((
                var,
                lab,
                transform(low95),
                transform(mode_value),
                transform(mode_Ndim),
                transform(mean_raw),
                transform(med),
                transform(high95),
            ))

            rows_sml.append((
                var,
                lab,
                logTransf(low95),
                logTransf(mode_value),
                logTransf(mode_Ndim),
                logTransf(mean_raw),
                logTransf(med),
                logTransf(high95),
            ))
        # sort by variable name


        return pd.DataFrame( rows,columns=["Variable","Label","Low95","Mode","Mode_{Ndim}","Mean","Median","High95"]), pd.DataFrame( rows_sml,columns=["Variable","Label","Low95","Mode","Mode_{Ndim}","Mean","Median","High95"])


    summary_df, summary_df_sml = summaryResultsTable(
    dynesty_run_results,
    variables,
    labels,
    flags_dict
    )

    posterior_mean = summary_df['Mean'].values
    posterior_median = summary_df['Median'].values
    approx_modes = summary_df['Mode'].values
    approx_modes_Ndim = summary_df['Mode_{Ndim}'].values
    lower_95 = summary_df['Low95'].values
    upper_95 = summary_df['High95'].values

    all_samples_mean = summary_df_sml['Mean'].values
    all_samples_median = summary_df_sml['Median'].values
    approx_modes_all = summary_df_sml['Mode'].values
    approx_modes_Ndim_all = summary_df_sml['Mode_{Ndim}'].values

    # # Posterior mean (per dimension)
    # posterior_mean = np.mean(samples_equal, axis=0)      # shape (ndim,)
    # all_samples_mean = np.mean(all_samples, axis=0)      # shape (ndim,)

    # # Posterior median (per dimension)
    # posterior_median = np.median(samples_equal, axis=0)  # shape (ndim,)
    # all_samples_median = np.median(all_samples, axis=0)  # shape (ndim,)

    # # 95% credible intervals (2.5th and 97.5th percentiles)
    # lower_95 = np.percentile(samples_equal, 2.5, axis=0)   # shape (ndim,)
    # upper_95 = np.percentile(samples_equal, 97.5, axis=0)  # shape (ndim,)

    # # Function to approximate mode using histogram binning
    # def approximate_mode_1d(samples):
    #     hist, bin_edges = np.histogram(samples, bins='auto', density=True)
    #     idx_max = np.argmax(hist)
    #     return 0.5*(bin_edges[idx_max] + bin_edges[idx_max + 1])

    # approx_modes = [approximate_mode_1d(samples_equal[:, d]) for d in range(ndim)]
    # approx_modes_all = [approximate_mode_1d(all_samples[:, d]) for d in range(ndim)]

    ### MODE PLOT and json ###

    approx_mode_obj_plot = runSimulationDynesty(approx_modes_all, obs_data, variables, fixed_values, flag_wake=flag_wake)

    # Plot the data with residuals and the best fit
    plotSimVsObsResiduals(obs_data_logL, approx_mode_obj_plot, output_folder +os.sep+ 'fit_plots', file_name+'_mode','red', 'Mode')
    plotObsVsHeight(obs_data_logL, approx_mode_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_mode_height", color_sim='red', label_sim='Mode')

    if flag_wake:
        # check for each var_name in flags_dict if there is "log" in the flags_dict
        for i, var_name in enumerate(variables):
            if var_name == 'noise_wake' and flag_wake:
                noise_wake_plot = approx_modes_all[i]
        try:
            plotWakeOverviewAllNorms(approx_mode_obj_plot, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_modeLogL", likelihood_heights=True, noise_guess=noise_wake_plot, color = 'red', lenMax=None)
        except Exception as e:
            print(f"Error plotting wake overview options for mode: {e}")
        
        approx_mode_obj_plot_NoneWakeHeights = runSimulationDynesty(approx_modes_all, obs_data_NoneWakeHeights, variables, fixed_NoneWakeHeights, flag_wake=flag_wake)
        plotWakeOverviewAllNorms(approx_mode_obj_plot_NoneWakeHeights, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_mode", noise_guess=noise_wake_plot, color = 'red')
        plotWakeOverviewAllNorms(
            approx_mode_obj_plot_NoneWakeHeights, wake_data, output_folder + os.sep + 'fit_plots',
            file_name + "_mode_withLikelihoodHeights",
            likelihood_heights=True,
            noise_guess=noise_wake_plot, color='red',
            likelihood_sr=approx_mode_obj_plot, max_likelihood_heights=8,
        )

    _ = constructConstants(approx_modes_all, obs_data, variables, fixed_values, dir_path=output_folder +os.sep+ 'fit_plots', file_name= file_name + '_sim_fit_dynesty_mode.json')

    ### MEAN PLOT and json ###

    mean_obj_plot = runSimulationDynesty(all_samples_mean, obs_data, variables, fixed_values, flag_wake=flag_wake)

    # Plot the data with residuals and the best fit
    plotSimVsObsResiduals(obs_data_logL, mean_obj_plot, output_folder +os.sep+ 'fit_plots', file_name+'_mean','blue', 'Mean')
    plotObsVsHeight(obs_data_logL, mean_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_mean_height", color_sim='blue', label_sim='Mean')

    if flag_wake:
        # check for each var_name in flags_dict if there is "log" in the flags_dict
        for i, var_name in enumerate(variables):
            if var_name == 'noise_wake' and flag_wake:
                noise_wake_plot = all_samples_mean[i]

        try:
            plotWakeOverviewAllNorms(mean_obj_plot, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_meanLogL", likelihood_heights=True, noise_guess=noise_wake_plot, color = 'blue', lenMax=None)
        except Exception as e:
            print(f"Error plotting wake overview options for mean: {e}")    
        mean_obj_plot_NoneWakeHeights = runSimulationDynesty(all_samples_mean, obs_data_NoneWakeHeights, variables, fixed_NoneWakeHeights, flag_wake=flag_wake)
        plotWakeOverviewAllNorms(mean_obj_plot_NoneWakeHeights, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_mean", noise_guess=noise_wake_plot, color = 'blue')
        plotWakeOverviewAllNorms(
            mean_obj_plot_NoneWakeHeights, wake_data, output_folder + os.sep + 'fit_plots',
            file_name + "_mean_withLikelihoodHeights",
            likelihood_heights=True,
            noise_guess=noise_wake_plot, color='blue',
            likelihood_sr=mean_obj_plot, max_likelihood_heights=8,
        )

    _ = constructConstants(all_samples_mean, obs_data, variables, fixed_values, dir_path=output_folder +os.sep+ 'fit_plots', file_name= file_name + '_sim_fit_dynesty_mean.json')

    ### MEDIAN PLOT and json ###

    median_obj_plot = runSimulationDynesty(all_samples_median, obs_data, variables, fixed_values, flag_wake=flag_wake)

    # Plot the data with residuals and the best fit
    plotSimVsObsResiduals(obs_data_logL, median_obj_plot, output_folder +os.sep+ 'fit_plots', file_name+'_median','cornflowerblue', 'Median')
    plotObsVsHeight(obs_data_logL, median_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_median_height", color_sim='cornflowerblue', label_sim='Median')

    if flag_wake:
        # check for each var_name in flags_dict if there is "log" in the flags_dict
        for i, var_name in enumerate(variables):
            if var_name == 'noise_wake' and flag_wake:
                noise_wake_plot = all_samples_median[i]

        try:
            plotWakeOverviewAllNorms(median_obj_plot, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_medianLogL", likelihood_heights=True, noise_guess=noise_wake_plot, color = 'cornflowerblue', lenMax=None)
        except Exception as e:
            print(f"Error plotting wake overview options for median: {e}")
        median_obj_plot_NoneWakeHeights = runSimulationDynesty(all_samples_median, obs_data_NoneWakeHeights, variables, fixed_NoneWakeHeights, flag_wake=flag_wake)
        plotWakeOverviewAllNorms(median_obj_plot_NoneWakeHeights, wake_data, output_folder +os.sep+ 'fit_plots', file_name + "_median", noise_guess=noise_wake_plot, color = 'cornflowerblue')
        plotWakeOverviewAllNorms(
            median_obj_plot_NoneWakeHeights, wake_data, output_folder + os.sep + 'fit_plots',
            file_name + "_median_withLikelihoodHeights",
            likelihood_heights=True,
            noise_guess=noise_wake_plot, color='cornflowerblue',
            likelihood_sr=median_obj_plot, max_likelihood_heights=8,
        )

    _ = constructConstants(all_samples_median, obs_data, variables, fixed_values, dir_path=output_folder +os.sep+ 'fit_plots', file_name= file_name + '_sim_fit_dynesty_median.json')

    ### PLOT JSON DATA VS OBS ###

    # check if dynesty_run_results_new.samples[sim_num] or fixed_values have noise_lag or noise_lum
    # default to 0 (= not used) so lum-only or lag-only fits do not crash
    best_noise_lag = 0
    best_noise_lum = 0
    if 'noise_lag' in variables:
        best_noise_lag = dynesty_run_results_new.samples[sim_num][variables.index('noise_lag')]
    elif 'noise_lag' in fixed_values.keys():
        best_noise_lag = fixed_values['noise_lag']
    else:
        print('No noise_lag found in variables or fixed_values')
    if 'noise_lum' in variables:
        best_noise_lum = dynesty_run_results_new.samples[sim_num][variables.index('noise_lum')]
    elif 'noise_lum' in fixed_values.keys():
        best_noise_lum = fixed_values['noise_lum']
    else:
        print('No noise_lum found in variables or fixed_values')

    if 'noise_wake' in variables:
        best_noise_wake = dynesty_run_results_new.samples[sim_num][variables.index('noise_wake')]
        print('Correct the LogL with the best noise values for the json files (if any):')
        plotJSONDataVsObs(obs_data,output_folder,best_noise_lum=best_noise_lum,best_noise_lag=best_noise_lag, best_noise_wake=best_noise_wake, wake_data=wake_data)
    elif 'noise_wake' in fixed_values.keys():
        best_noise_wake = fixed_values['noise_wake']
        print('Correct the LogL with the best noise values for the json files (if any):')
        plotJSONDataVsObs(obs_data,output_folder,best_noise_lum=best_noise_lum,best_noise_lag=best_noise_lag, best_noise_wake=best_noise_wake, wake_data=wake_data)
    else:
        print('No noise_wake found in variables or fixed_values')
        print('Correct the LogL with the best noise values for the json files (if any):')
        plotJSONDataVsObs(obs_data,output_folder,best_noise_lum=best_noise_lum,best_noise_lag=best_noise_lag)

    ### PLOT posterior bands vs height and save to backup ###

    if save_backup:

        # check if there is a _posterior_backup.pkl.gz file in the output_folder
        backup_file_check = (findCombinedNameVariant(output_folder, file_name, "_posterior_backup.pkl.gz")
                             or os.path.join(output_folder, f"{file_name}_posterior_backup.pkl.gz"))
        # if exists load it, unless finish_run is True then it has to run again just to overwrite any
        if os.path.exists(backup_file_check) and finish_run == False:
            print(f"Loading existing backup file: {backup_file_check}")
             # to load the backup file later
            with gzip.open(backup_file_check, "rb") as f:
                # backup_small = pickle.load(f)
                backup_small = loadGzipPickleWithFallback(backup_file_check)

            bands_lum = {k: np.asarray(v, dtype=float) for k, v in backup_small['bands']['lum'].items()}
            bands_mag = {k: np.asarray(v, dtype=float) for k, v in backup_small['bands']['mag'].items()}
            bands_vel = {k: np.asarray(v, dtype=float) for k, v in backup_small['bands']['vel'].items()}
            bands_lag = {k: np.asarray(v, dtype=float) for k, v in backup_small['bands']['lag'].items()}

            best_lum = np.asarray(backup_small['best_guess']['luminosity'], dtype=float)
            best_mag = np.asarray(backup_small['best_guess']['abs_magnitude'], dtype=float)
            best_vel = np.asarray(backup_small['best_guess']['velocity'], dtype=float)
            best_lag = np.asarray(backup_small['best_guess']['lag'], dtype=float)

            hl = np.asarray(obs_data.height_lum)
            hv = np.asarray(obs_data.height_lag)

            _plotBandsObsBest(
                obs_data,
                hl, hv,
                bands_lum, bands_mag, bands_vel, bands_lag,
                best_lum, best_mag, best_vel, best_lag,
                output_folder=output_folder,
                file_name=f'{file_name}',
                color_best='black',
                label_best='Best Fit'
            )

        else:
            ## TAKES A LOT OF TIME IF NSAMPLES IS NONE ###
            print(f"Running all the simulations to have the uncertaty regions with {cores} cores")

            # # ONLY FOR TESTING PURPOSES
            # backup_data = posteriorBandsTopkCheck(
            #     dynesty_run_results, obs_data, flags_dict, fixed_values,
            #     top_k=10, output_folder=output_folder, file_name=f'{file_name}_top1000_check',
            # )

            backup_data = posteriorBandsVsHeightParallel(
                dynesty_results=dynesty_run_results,
                obs_data=obs_data,
                flags_dict=flags_dict,
                fixed_values=fixed_values,
                output_folder=output_folder,
                file_name=f'{file_name}',
                nsamples=None,  # use all samples
                n_workers=cores,
            )

            # save the backup_data to a json file
            backup_small = {
                "dynesty": {
                    "file_name": file_name,
                    "samples": np.asarray(dynesty_run_results.samples, dtype=np.float64).tolist(),
                    "importance_weights": np.asarray(dynesty_run_results.importance_weights(), dtype=np.float64).tolist(),
                    "weights": np.asarray(weights, dtype=np.float64).tolist(),
                    "logl": np.asarray(dynesty_run_results.logl, dtype=np.float64).tolist(),
                    "logwt": np.asarray(dynesty_run_results.logwt, dtype=np.float64).tolist(),
                    "logz": np.asarray(dynesty_run_results.logz, dtype=np.float64).tolist(),
                    "logzerr": np.asarray(dynesty_run_results.logzerr, dtype=np.float64).tolist()
                            if dynesty_run_results.logzerr is not None else None,
                    "niter": dynesty_run_results.niter,
                    "ncall": dynesty_run_results.ncall,
                    "eff": dynesty_run_results.eff,
                    "summary": str(dynesty_run_results.summary()),
                    "variables": variables,
                    "flags_dict": flags_dict,
                    "fixed_values": fixed_values,
                    "median": np.asarray(posterior_median, dtype=np.float32).tolist(),
                    "mean": np.asarray(posterior_mean, dtype=np.float32).tolist(),
                    "approx_modes": np.asarray(approx_modes, dtype=np.float32).tolist(),
                    "95_CI_lower": np.asarray(lower_95, dtype=np.float32).tolist(),
                    "95_CI_upper": np.asarray(upper_95, dtype=np.float32).tolist(),
                    "rho_array": np.asarray(backup_data["rho_array"], dtype=np.float32).tolist(),
                    "rho_mass_weighted_estimate": {
                        k: float(v) for k, v in backup_data["rho_mass_weighted_estimate"].items()
                    },
                    "const_backups": backup_data["const_backups"],
                },

                "best_guess": {
                    k: np.asarray(v, dtype=np.float32).tolist()
                    for k, v in backup_data["best_guess"].items()
                },

                "bands": {
                    k: {
                        q: np.asarray(v, dtype=np.float32).tolist()
                        for q, v in backup_data["bands"][k].items()
                    }
                    for k in ("lum", "mag", "vel", "lag")
                },
            }

            backup_file = os.path.join(output_folder, f"{file_name}_posterior_backup.pkl.gz")
            with gzip.open(backup_file, "wb", compresslevel=4) as f:
                pickle.dump(backup_small, f, protocol=pickle.HIGHEST_PROTOCOL)

            # # to load the backup file later
            # backup_file = os.path.join(output_folder, f"{file_name}_posterior_backup.pkl.gz")
            # with gzip.open(backup_file, "rb") as f:
            #     backup_small = pickle.load(f)

        rho_median_real, rho_lo_real, rho_hi_real = backup_small['dynesty']['rho_mass_weighted_estimate']['median'], backup_small['dynesty']['rho_mass_weighted_estimate']['low95'], backup_small['dynesty']['rho_mass_weighted_estimate']['high95']
        rho_total_arr = np.asarray(backup_small['dynesty']['rho_array'], dtype=float)

        # rho_array is generated from equal-weight posterior resampling.
        weights_plot = None

        _plotDistribWeighted(
            rho_total_arr,
            weights=weights_plot,
            output_folder=output_folder,
            file_name=file_name,
            var_name='rho_mass_weighted',
            label='$\\rho$ [kg/m$^3$]'
        )
        print(
            f"Real mass weighted $\\rho$ : {rho_median_real:.2f} 95CI ({rho_lo_real:.2f} - {rho_hi_real:.2f}) kg/m^3"
        )


    ### GENERATE LATEX TABLE ###

    truth_values_plot = {}
    # if 'dynesty_run_results has const
    if hasattr(obs_data, 'const'):

        truth_values_plot = {}

        # Extract values from dictionary
        for variable in variables:
            if variable in obs_data.const:  # Use dictionary lookup instead of hasattr()
                truth_values_plot[variable] = obs_data.const[variable]
            else:
                print(f"Warning: {variable} not found in obs_data.const")

        # if 'noise_lag' take it from obs_data.noise_lag
        if 'noise_lag' in flags_dict.keys():
            truth_values_plot['noise_lag'] = obs_data.noise_lag
        # if 'noise_mag' take it from obs_data.noise_mag
        if 'noise_lum' in flags_dict.keys():
            truth_values_plot['noise_lum'] = obs_data.noise_lum
        # if 'noise_wake' take it from obs_data.noise_wake
        if 'noise_wake' in flags_dict.keys():
            truth_values_plot['noise_wake'] = obs_data.noise_wake


        def toScalar(x):
            if isinstance(x, (list, tuple, np.ndarray)):
                arr = np.asarray(x)
                if arr.size == 1:
                    return float(arr.ravel()[0])
                else:
                    print(f"Warning: expected scalar but got array with shape {arr.shape}: {x}")
                    return np.nan
            return float(x) if x is not None else np.nan

        truths = np.array(
            [toScalar(truth_values_plot.get(variable, np.nan)) for variable in variables],
            dtype=float
        )

        # # Convert to array safely
        # truths = np.array([truth_values_plot.get(variable, np.nan) for variable in variables])

        # Apply log10 safely if needed
        for variable in variables:
            if 'log' in flags_dict.get(variable, []):
                if variable in truth_values_plot:
                    truth_values_plot[variable] = np.log10(truth_values_plot[variable]) #np.log10(np.maximum(truth_values_plot[variable], 1e-10))
                else:
                    print(f"Skipping {variable}: Missing from truth_values_plot")

        for i, variable in enumerate(variables):
            # check variable is 'v_init' or 'erosion_height_start' divide by 1000
            if 'v_init' in variable or 'height' in variable:
                truths[i] = truths[i]/1000
            # check variable is 'erosion_coeff' or 'sigma' divide by 1e6
            if 'sigma' in variable or 'erosion_coeff' in variable:
                truths[i] = truths[i]*1e6

        # Compare to true theta
        # bias = posterior_mean - truths
        bias = best_guess_table - truths
        abs_error = np.abs(bias)
        rel_error = abs_error/np.abs(truths)*100

        # Coverage check
        coverage_mask = (truths >= lower_95) & (truths <= upper_95)
        print("Coverage mask per dimension:", coverage_mask)
        print("Fraction of dimensions covered:", coverage_mask.mean())

        # Generate LaTeX table
        latex_str = r"""\begin{table}[htbp]
    \centering
    \renewcommand{\arraystretch}{1.2} % Increase row height for readability
    \setlength{\tabcolsep}{4pt} % Adjust column spacing
    \resizebox{\textwidth}{!}{ % Resizing table to fit page width
    \begin{tabular}{lrrrrrrr|rr|c}
    \hline
    Parameter & 2.5CI & True Value & Best Fit & Mode & Mean & Median & 97.5CI & Abs.Error & Rel.Error\% & Cover \\
    \hline

    """
        for i, label in enumerate(labels):
            coverage_val = "\ding{51}" if coverage_mask[i] else "\ding{55}"  # Use checkmark/x for coverage
            latex_str += (f"    {label} & {lower_95[i]:.4g} & {truths[i]:.4g} & {best_guess_table[i]:.4g} & {approx_modes[i]:.4g} "
                        f"& {posterior_mean[i]:.4g} & {posterior_median[i]:.4g} & {upper_95[i]:.4g} "
                        f"& {abs_error[i]:.4g} & {rel_error[i]:.4g}\% & {coverage_val} \\\\\n") #\hline\n

    else:
        # Generate LaTeX table
        latex_str = r"""\begin{table}[htbp]
    \centering
    \renewcommand{\arraystretch}{1.2} % Increase row height for readability
    \setlength{\tabcolsep}{4pt} % Adjust column spacing
    \resizebox{\textwidth}{!}{ % Resizing table to fit page width
    \begin{tabular}{lrrrrrr}
    \hline
    Parameter & 2.5CI & Best Fit & Mode & Mean & Median & 97.5CI\\
    \hline

    """
        # & Mode
        # {approx_modes[i]:.4g} &
        for i, label in enumerate(labels):
            latex_str += (f"    {label} & {lower_95[i]:.4g} & {best_guess_table[i]:.4g} & {approx_modes[i]:.4g} & {posterior_mean[i]:.4g} "
                        f"& {posterior_median[i]:.4g} & {upper_95[i]:.4g} \\\\\n") #  \hline\n

    latex_str += r"""\hline
    \end{tabular}}
    \caption{"""

    # check if the file_name has a _ in it if so put \ before it
    if '_' in file_name:
        file_name_caption = file_name.replace('_', '\_')
    else:
        file_name_caption = file_name

    if hasattr(obs_data, 'const'):
        latex_str += f"Posterior summary statistics for {file_name_caption} test case. The Best Fit is the simulation with the highest likelihood. Absolute and relative errors are calculated based on the Best Fit. The Cover column indicates whether the true value lies within the 95\% CI."
    else:
        latex_str += f"Posterior summary statistics for {file_name_caption} meteor. The Best Fit is the simulation with the highest likelihood."
    latex_str += r"""}
    \label{tab:posterior_summary}
    \end{table}"""


    # Save to a .tex file
    with open(output_folder+os.sep+file_name+"_results_table.tex", "w") as f:
        f.write(latex_str)
        f.close()

    # drop the summary of a previous call (e.g. a -plot run on the checkpoint while the run was still going),
    # so the log keeps only the latest summary after the header
    if os.path.isfile(log_file):
        with open(log_file, "r") as f:
            log_text = f.read()
        old_summary = re.search(r"\n\s*Summary[^\n]*\n=+\n", log_text)
        if old_summary:
            with open(log_file, "w") as f:
                f.write(log_text[:old_summary.start()]+'\n')

    # add to the log_file
    with open(log_file, "a") as f:
        f.write('\n'+summary_str)
        # f.write("H info.gain: "+str(np.round(dynesty_run_results.information[-1],3))+'\n')
        f.write("niter i.e number of metsim simulated events\n")
        f.write("ncall i.e. number of likelihood evaluations\n")
        f.write("eff(%) i.e. (niter/ncall)*100 eff. of the logL call \n")
        f.write("logz i.e. final estimated evidence\n")
        # f.write("H info.gain i.e. big H very small peak posterior, low H broad posterior distribution no need for a lot of live points\n")
        try:
            if int(best_guess_obj_plot.const.lum_eff_type) == 0:
                f.write(f"\nLuminous efficiency: {tau_median:.2f} % (fixed; lum_eff_type=0)\n")
            else:
                f.write(
                    f"\nBest-fit luminous efficiency: median {tau_median:.2f} %, "
                    f"range ({tau_min:.2f} - {tau_max:.2f}) % over observed photometric heights\n"
                )
            f.write(f"Approx. mass weighted $\\rho$ : {rho_median_approx:.2f} 95CI ({rho_low95_approx:.2f} - {rho_high95_approx:.2f}) kg/m^3\n")
            if save_backup:
                f.write(f"Real mass weighted $\\rho$ : {rho_median_real:.2f} 95CI ({rho_lo_real:.2f} - {rho_hi_real:.2f}) kg/m^3\n")
        except:
            pass
        f.write("\nBest fit Noise:\n")
        f.write("{:<8}|{:>12}|{:>12}|{:>12}|{:>12}|\n".format(
            "Noise:", "Abs.Mag [-]", "Lum [W]", "Vel [km/s]", "Lag [m]"))
        f.write("{:<8}|{:>12.2f}|{:>12.2f}|{:>12.2f}|{:>12.2f}|\n".format(
            "Value:", obs_data.noise_mag, obs_data.noise_lum, obs_data.noise_vel/1000, obs_data.noise_lag))
        f.write("\nBest fit:\n")
        for i in range(len(best_guess)):
            f.write(variables[i]+':\t'+str(best_guess[i])+'\n')
        try:
            f.write("\nBest fit initial and final masses:\n")
            f.write("{:<16}|{:>12}|{:>12}|{:>12}|{:>12}|\n".format(
                "Name:", "m_init [kg]", "m_final [kg]", "m_final% [%]", "d_final [μm]"))
            f.write("{:<16}|{:>12.2g}|{:>12.2g}|{:>12.2g}|{:>12.2g}|\n".format(
                file_name, best_guess_obj_plot.const.m_init, final_mass, final_mass_percent, size_final))
        except:
            pass
        f.write('\nBest fit logL: '+str(best_guess_logL)+'\n') # dynesty_run_results.logl[sim_num])+'\n')
        normalize_logl = getattr(obs_data_logL, "normalize_logl", False)
        report_fit_data = getattr(obs_data_logL, "fit_data", ("lum", "lag", "wake"))
        if normalize_logl:
            # only the terms used in the log-likelihood count for the normalized weights
            n_lum_report = len(obs_data_logL.luminosity) if "lum" in report_fit_data else 0
            n_lag_report = len(obs_data_logL.lag) if "lag" in report_fit_data else 0
        else:
            n_lum_report, n_lag_report = len(obs_data_logL.luminosity), len(obs_data_logL.lag)
        _writeBestFitWakeScores(
            f, best_wake_score, n_lum_report, n_lag_report,
            normalization_method, align_method, normalize_logl=normalize_logl,
        )
        _writeBestFitWakeRMSD(f, best_wake_rmsd)
        if diff_logL is not None:
            f.write('REAL logL: '+str(real_logL)+'\n')
            f.write('Diff logL (Best fit - REAL): '+str(diff_logL)+'\n')
            f.write('Rel.Error % diff logL: '+str(abs(diff_logL/real_logL)*100)+'%\n')
            f.write('\nCoverage mask per dimension: '+str(coverage_mask)+'\n')
            f.write('Fraction of dimensions covered: '+str(coverage_mask.mean())+'\n')


    # Print LaTeX code for quick copy-pasting
    print(latex_str)

    ### Plot distribution of samples ###

    combined_samples_copy_plot = copy.deepcopy(dynesty_run_results.samples)
    labels_plot_copy_plot = labels.copy()
    if hasattr(obs_data, 'const'):
        truth_values_plot_distr = truths.copy()
    for j, var in enumerate(variables):
        if 'log' in flags_dict.get(var, '') and not ('mass_min' in var or 'mass_max' in var or 'm_init' in var or 'compressive_strength' in var):
            combined_samples_copy_plot[:, j] = 10 ** combined_samples_copy_plot[:, j]
        if 'log' in flags_dict.get(var, '') and ('mass_min' in var or 'mass_max' in var or 'm_init' in var or 'compressive_strength' in var):
            labels_plot_copy_plot[j] =r"$\log_{10}$(" +labels_plot_copy_plot[j]+")"
        if 'v_init' in var or 'height' in var:
            combined_samples_copy_plot[:, j] = combined_samples_copy_plot[:, j]/1000.0
        if 'sigma' in var or 'erosion_coeff' in var:
            combined_samples_copy_plot[:, j] = combined_samples_copy_plot[:, j]*1e6

    print('saving distribution plot...')

    # Extract from combined_results
    samples = combined_samples_copy_plot
    # samples = combined_results.samples
    weights = dynesty_run_results.importance_weights()
    w = weights/np.sum(weights)
    ndim = samples.shape[1]

    # Plot grid settings
    if ndim > 12:
        ncols = 5
    else:
        ncols = 4
    nrows = math.ceil(ndim/ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5*ncols, 2.5*nrows))
    axes = axes.flatten()

    # Define smoothing value
    smooth = 0.02  # or pass it as argument

    for i in range(ndim):
        ax = axes[i]
        x = samples[:, i].astype(float)
        mask = np.isfinite(x) & np.isfinite(w) & (w >= 0.0)
        x_valid = x[mask]
        w_valid = w[mask]

        if x_valid.size == 0 or np.sum(w_valid) <= 0.0:
            print(f"Skipping marginal plot for {variables[i]}: no finite weighted samples")
            ax.axis('off')
            continue
        w_valid = w_valid/np.sum(w_valid)

        # Compute histogram
        lo, hi = float(np.min(x_valid)), float(np.max(x_valid))
        if not hi > lo:
            delta = max(abs(lo)*1e-6, 1e-12)
            lo, hi = lo - delta, hi + delta
        if isinstance(smooth, int):
            hist, edges = np.histogram(x_valid, bins=smooth, weights=w_valid, range=(lo, hi))
        else:
            nbins = int(round(10./smooth))
            hist, edges = np.histogram(x_valid, bins=nbins, weights=w_valid, range=(lo, hi))
            hist = norm_kde(hist, 10.0)  # dynesty-style smoothing

        centers = 0.5*(edges[1:] + edges[:-1])

        # Fill under the curve
        ax.fill_between(centers, hist, color='blue', alpha=0.6)

        # ax.plot(centers, hist, color='blue')
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))

        # Set label + quantile title
        row = summary_df.iloc[i]
        label = row["Label"]
        median = row["Median"]
        low = row["Low95"]
        high = row["High95"]
        minus = median - low
        plus = high - median

        if 'log' in flags_dict.get(variables[i], '') and ('mass_min' in variables[i] or 'mass_max' in variables[i] or 'm_init' in variables[i] or 'compressive_strength' in variables[i]):
            # put a dashed blue line at the median
            ax.axvline(np.log10(median), color='blue', linestyle='--', linewidth=1.5)
            # put a dashed Blue line at the 2.5 and 97.5 percentiles
            ax.axvline(np.log10(low), color='blue', linestyle='--', linewidth=1.5)
            ax.axvline(np.log10(high), color='blue', linestyle='--', linewidth=1.5)
            if hasattr(obs_data, 'const'):
                # put a dashed black line at the truth value
                ax.axvline(np.log10(truth_values_plot_distr[i]), color='black', linewidth=1.5)

        else:
            # put a dashed blue line at the median
            ax.axvline(median, color='blue', linestyle='--', linewidth=1.5)
            # put a dashed Blue line at the 2.5 and 97.5 percentiles
            ax.axvline(low, color='blue', linestyle='--', linewidth=1.5)
            ax.axvline(high, color='blue', linestyle='--', linewidth=1.5)
            if hasattr(obs_data, 'const'):
                # put a dashed black line at the truth value
                ax.axvline(truth_values_plot_distr[i], color='black', linewidth=1.5)

        fmt = lambda v: f"{v:.4g}" if np.isfinite(v) else "---"
        title = rf"{label} = {fmt(median)}$^{{+{fmt(plus)}}}_{{-{fmt(minus)}}}$"
        ax.set_title(title, fontsize=15)
        ax.set_xlabel(labels_plot_copy_plot[i], fontsize=12)

    # Remove unused axes
    for j in range(ndim, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    # plt.show()
    plt.savefig(output_folder+os.sep+file_name+'_distrib_plot.png',
            bbox_inches='tight',
            pad_inches=0.1,       # a little padding around the edge
            dpi=300)
    plt.close(fig)

    ### Plot the trace plot ###

    print('saving trace plot...')
    try:
        if hasattr(obs_data, 'const'):
            # 25310it [5:59:39,  1.32s/it, batch: 0 | bound: 10 | nc: 30 | ncall: 395112 | eff(%):  6.326 | loglstar:   -inf < -16256.467 <    inf | logz: -16269.475 +/-  0.049 | dlogz: 15670.753 >  0.010]
            truth_plot = np.array([truth_values_plot[variable] for variable in variables])
            fig, axes = dyplot.traceplot(dynesty_run_results, truths=truth_plot, labels=labels_plot,
                                        label_kwargs={"fontsize": 15},  # Reduce axis label size
                                        title_kwargs={"fontsize": 15},  # Reduce title font size
                                        title_fmt='.2e',  # Scientific notation for titles
                                        truth_color='black', show_titles=True,
                                        trace_cmap='viridis', connect=not is_nautilus,
                                        connect_highlight=range(5))
            # # make a super title
            # fig.suptitle(f"Simulated Test case {file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing

        else:

            fig, axes = dyplot.traceplot(dynesty_run_results, labels=labels_plot,
                                        label_kwargs={"fontsize": 15},  # Reduce axis label size
                                        title_kwargs={"fontsize": 15},  # Reduce title font size
                                        title_fmt='.2e',  # Scientific notation for titles
                                        show_titles=True,
                                        trace_cmap='viridis', connect=not is_nautilus,
                                        connect_highlight=range(5))
            # # make a super title
            # fig.suptitle(f"{file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing

        # Adjust spacing and tick label size
        fig.subplots_adjust(hspace=0.5)  # Increase spacing between plots

        # make so that the the upper part of plot that is not used cropped out

        # save the figure
        plt.savefig(output_folder+os.sep+file_name+'_trace_plot.png',
                bbox_inches='tight',
                pad_inches=0.1,       # a little padding around the edge
                dpi=300)

        # show the trace plot
        # plt.show()
        plt.close(fig)
    except Exception as e:
        print(f"\nError generating trace plot: {e}\nSkipping trace plot generation, only possible when .dynesty file is correctly read.\n")

    ### Plot the corner plot ###

    print('saving correlation plot...')

    # Define weighted correlation
    def weightedCorr(x, y, w):
        """Weighted Pearson correlation of x and y with weights w."""
        w = np.asarray(w)
        x = np.asarray(x)
        y = np.asarray(y)
        w_sum = w.sum()
        x_mean = (w*x).sum()/w_sum
        y_mean = (w*y).sum()/w_sum
        cov_xy = (w*(x - x_mean)*(y - y_mean)).sum()/w_sum
        var_x  = (w*(x - x_mean)**2).sum()/w_sum
        var_y  = (w*(y - y_mean)**2).sum()/w_sum
        return cov_xy/np.sqrt(var_x*var_y)


    samples = dynesty_run_results['samples'].T  # shape (ndim, nsamps)
    weights = dynesty_run_results.importance_weights()

    try:

        # Trace Plots
        fig, axes = plt.subplots(ndim, ndim, figsize=(35, 15))
        axes = axes.reshape((ndim, ndim))  # reshape axes

        # Plot grid settings
        if ndim > 12:
            label_fontsize = 10
            title_fontsize = 12
        else:
            label_fontsize = 13
            title_fontsize = 18

        if hasattr(obs_data, 'const'):
            # Increase spacing between subplots
            fg, ax = dyplot.cornerplot(
                dynesty_run_results,
                color='blue',
                truths=truth_plot,  # Use the defined truth values
                truth_color='black',
                show_titles=True,
                max_n_ticks=3,
                quantiles=None,
                labels=labels_plot,  # Update axis labels
                label_kwargs={"fontsize": label_fontsize},  # Reduce axis label size
                title_kwargs={"fontsize": title_fontsize},  # Reduce title font size
                title_fmt='.2e',  # Scientific notation for titles
                fig=(fig, axes[:, :ndim])
            )
            # add a super title
            # fg.suptitle(f"Simulated Test case {file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing

        else:

            # Increase spacing between subplots
            fg, ax = dyplot.cornerplot(
                dynesty_run_results,
                color='blue',
                show_titles=True,
                max_n_ticks=3,
                quantiles=None,
                labels=labels_plot,  # Update axis labels
                label_kwargs={"fontsize": label_fontsize},  # Reduce axis label size
                title_kwargs={"fontsize": title_fontsize},  # Reduce title font size
                title_fmt='.2e',  # Scientific notation for titles
                fig=(fig, axes[:, :ndim])
            )
            # add a super title
            # fg.suptitle(f"{file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing

        # # Reduce tick size
        # for ax_row in ax:
        #     for ax_ in ax_row:
        #         ax_.tick_params(axis='both', labelsize=6)  # Reduce tick number size

        # Apply scientific notation and horizontal tick labels
        for ax_row in ax:
            for ax_ in ax_row:
                ax_.tick_params(axis='both', labelsize=10, direction='in')

                # Set tick labels to be horizontal
                for label in ax_.get_xticklabels():
                    label.set_rotation(0)
                for label in ax_.get_yticklabels():
                    label.set_rotation(45)

                if ax_ is None:
                    continue  # if cornerplot left some entries as None

                # Get the actual major tick locations.
                x_locs = ax_.xaxis.get_majorticklocs()
                y_locs = ax_.yaxis.get_majorticklocs()

                # Only update the formatter if we actually have tick locations:
                if len(x_locs) > 0:
                    ax_.xaxis.set_major_formatter(FormatStrFormatter('%.4g'))
                if len(y_locs) > 0:
                    ax_.yaxis.set_major_formatter(FormatStrFormatter('%.4g'))

        for i in range(ndim):
            for j in range(ndim):
                # In some corner-plot setups, the upper-right triangle can be None
                if ax[i, j] is None:
                    continue

                # Remove y-axis labels (numbers) on the first column (j==0)
                if j != 0:
                    ax[i, j].set_yticklabels([])
                    # or ax[i, j].tick_params(labelleft=False) if you prefer

                # Remove x-axis labels (numbers) on the bottom row (i==ndim-1)
                if i != ndim - 1:
                    ax[i, j].set_xticklabels([])
                    # or ax[i, j].tick_params(labelbottom=False)


        # Overlay weighted correlations in the upper triangle
        norm = Normalize(vmin=-1, vmax=1)
        cmap = cm.get_cmap('coolwarm')

        cmap = plt.colormaps['coolwarm']
        norm = Normalize(vmin=-1, vmax=1)

        for i in range(ndim):
            for j in range(ndim):
                if j <= i or ax[i, j] is None:
                    continue

                panel = ax[i, j]
                x = samples[j]
                y = samples[i]
                weigh_corr = weightedCorr(x, y, weights)

                color = cmap(norm(weigh_corr))
                # paint the background patch
                panel.patch.set_facecolor(color)
                panel.patch.set_alpha(1.0)

                # fallback rectangle if needed
                panel.add_patch(
                    plt.Rectangle(
                        (0,0), 1, 1,
                        transform=panel.transAxes,
                        facecolor=color,
                        zorder=0
                    )
                )

                panel.text(
                    0.5, 0.5,
                    f"{weigh_corr:.2f}",
                    transform=panel.transAxes,
                    ha='center', va='center',
                    fontsize=25, color='black'
                )
                panel.set_xticks([]); panel.set_yticks([])
                for spine in panel.spines.values():
                    spine.set_visible(False)

        # fg.subplots_adjust(
        #     left=0.05, right=0.95,    # whatever margins you like
        #     bottom=0.05, top=0.8,    # top < 1.0 to open space for the suptitle
        #     wspace=0.1, hspace=0.3)  # Increase spacing between plots

        # Adjust spacing and tick label size
        fg.subplots_adjust(wspace=0.1, hspace=0.3, top=0.978) # Increase spacing between plots

        # save the figure
        plt.savefig(output_folder+os.sep+file_name+'_correlation_plot.png', dpi=300)

        # close the figure
        plt.close(fig)
    except Exception as e:
        print(f"\nError generating correlation plot: {e}\nSkipping correlation plot generation, only possible when .dynesty file is correctly read.\n")

    # Build the NxN matrix of weigh_corr_ij
    corr_mat = np.zeros((ndim, ndim))
    for i in range(ndim):
        for j in range(ndim):
            corr_mat[i, j] = weightedCorr(samples[i], samples[j], weights)

    # Wrap it in a DataFrame (so you get row/column labels)
    df_corr = pd.DataFrame(
        corr_mat,
        index=labels_plot,
        columns=labels_plot
    )

    # Save to CSV (or TSV, whichever you prefer)
    outpath = os.path.join(
        output_folder,
        f"{file_name}_weighted_correlation_matrix.csv"
    )
    df_corr.to_csv(outpath, float_format="%.4f")
    print(f"Saved weighted correlation matrix to:\n  {outpath}")


###############################################################################
# Function: read prior to generate bounds
###############################################################################

def loadPriorsAndGenerateBounds(object_meteor, file_path="", user_inputs=None):
    """ Read the prior file and generate the bounds, flags, and fixed values for the dynesty sampler.

    Arguments:
        object_meteor: [object] Meteor object containing observational data.

    Keyword arguments:
        file_path: [str] Path to the prior file. Empty string by default.
        user_inputs: [dict] Dictionary of user override values. None by default.

    Return:
        bounds: [list] List of tuples defining the bounds for each parameter.
        flags_dict: [dict] Dictionary of flags for parameter transformation (e.g., 'log', 'norm').
        fixed_values: [dict] Dictionary of fixed parameter values.

    """

    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Heights (compute defaults from object if not provided)
    h_beg_default, h_end_default, h_peak_default, h_beg_wake_default, h_end_wake_default = extractHeightsFromStations(object_meteor)

    h_beg  = float(user_inputs.get("h_beg",  h_beg_default))
    h_end  = float(user_inputs.get("h_end",  h_end_default))
    h_peak = float(user_inputs.get("h_peak", h_peak_default))
    h_beg_wake = float(user_inputs.get("h_beg_wake",  h_beg_wake_default))
    h_end_wake = float(user_inputs.get("h_end_wake",  h_end_wake_default))
    v_0 = user_inputs.get("v_0", user_inputs.get("v_init", getattr(object_meteor, "v_init", np.nan)))
    m_0 = user_inputs.get("m_0", user_inputs.get("m_init", getattr(object_meteor, "m_init", np.nan)))
    zc_0 = user_inputs.get("zc_0", user_inputs.get("zenith_angle", getattr(object_meteor, "zenith_angle", np.nan)))
    n_lag0 = user_inputs.get("n_lag0", getattr(object_meteor, "noise_lag", np.nan))
    n_lum0 = user_inputs.get("n_lum0", getattr(object_meteor, "noise_lum", np.nan))
    n_wake0 = user_inputs.get("n_wake0", getattr(object_meteor, "noise_wake", np.nan))
    peak_lum_default, low_lum_default = extractLumLimits(object_meteor)
    peak_lum = float(user_inputs.get("peak_lum", peak_lum_default))
    low_lum = float(user_inputs.get("low_lum", low_lum_default))


    flare_start_end, flare_start_init = findStrongestFlare(object_meteor.height_lum, object_meteor.absolute_magnitudes)

    # Helper: prefer user override, else object_meteor attr/dict
    def getEstimate(name):
        if name in user_inputs and user_inputs[name] is not None and not (isinstance(user_inputs[name], float) and np.isnan(user_inputs[name])):
            return user_inputs[name]
        if hasattr(object_meteor, name):
            return getattr(object_meteor, name)
        if name in getattr(object_meteor, "__dict__", {}):
            return object_meteor.__dict__[name]
        return None


    # Default bounds
    default_bounds = {
        "v_init": (500, np.nan),
        "zenith_angle": (0.01, np.nan),
        "m_init": (np.nan, np.nan),
        "rho": (100, 4000),
        "sigma": (0.001/1e6, 0.05/1e6),
        "erosion_height_start": (
            h_beg - 100 - (h_beg - h_peak)/2,
            h_beg + 100 + (h_beg - h_peak)/2),
        # h_beg -100- (h_beg - h_peak),\
        # h_beg +100+ abs(h_beg - h_end)),
        "erosion_coeff": (1/1e12, 2/1e6),  # log transformation applied later
        "erosion_mass_index": (1, 3),
        "erosion_mass_min": (5e-12, 1e-9),  # log transformation applied later
        "erosion_mass_max": (1e-10, 1e-7),  # log transformation applied later
        "rho_grain": (3000, 3500),
        "erosion_height_change": (h_end - 100, h_beg + 100),
        "erosion_rho_change": (100, 4000),
        "erosion_sigma_change": (0.001/1e6, 0.05/1e6),
        "erosion_coeff_change": (1/1e12, 2/1e6),  # log transformation applied later
        "noise_lag": (10, object_meteor.noise_lag), # more of a peak around the real value
        "noise_lum": (5, object_meteor.noise_lum), # look for more values at higher uncertainty can be because of the noise
        "noise_wake": (8, object_meteor.noise_wake) # look for more values at higher uncertainty can be because of the noise
    }

    default_flags = {
        "v_init": ["norm"],
        "zenith_angle": ["norm"],
        "m_init": [],
        "rho": [],
        "sigma": [],
        "erosion_height_start": [],
        "erosion_coeff": ["log"],
        "erosion_mass_index": [],
        "erosion_mass_min": ["log"],
        "erosion_mass_max": ["log"],
        "rho_grain": [],
        "erosion_height_change": [],
        "erosion_coeff_change": ["log"],
        "erosion_rho_change": [],
        "erosion_sigma_change": [],
        "noise_lag": ["invgamma"],
        "noise_lum": ["invgamma"],
        "noise_wake": ["invgamma"]
    }

    # scatter noise estimate (e.g. USG fireballs): flat prior between the start and end scatter of the light curve
    noise_lum_bounds = getattr(object_meteor, "noise_lum_bounds", None)
    if noise_lum_bounds is not None:
        default_bounds["noise_lum"] = tuple(noise_lum_bounds)
        default_flags["noise_lum"] = []

    rho_grain_real = 3000
    if hasattr(object_meteor, 'const'):
        if hasattr(object_meteor.const, 'rho_grain'):
            rho_grain_real = object_meteor.const.rho_grain
        else:
            if isinstance(object_meteor.const, dict):
                if "rho_grain" in object_meteor.const:
                    rho_grain_real = object_meteor.const["rho_grain"]
                # check if object_meteor.const.rho_grain exist as key
                if "rho_grain" in object_meteor.const.keys():
                    rho_grain_real = object_meteor.const["rho_grain"]

    if file_path == "":
        print("No prior file provided. Using default bounds.")
        default_bounds.pop("zenith_angle")
        default_bounds.pop("rho_grain")
        default_bounds.pop("erosion_height_change")
        default_bounds.pop("erosion_coeff_change")
        default_bounds.pop("erosion_rho_change")
        default_bounds.pop("erosion_sigma_change")

        bounds = [default_bounds[key] for key in default_bounds]
        flags_dict = {key: default_flags.get(key, []) for key in default_bounds}

        # for the one that have log transformation, apply it
        for i, key in enumerate(default_bounds):
            if "log" in flags_dict[key]:
                bounds[i] = np.log10(bounds[i][0]), np.log10(bounds[i][1])

        def isNanSafe(x):
            try:
                return np.isnan(float(x))
            except (TypeError, ValueError):
                return False

        # check if any of the values are np.nan and replace them with the object_meteor values
        for i, key in enumerate(default_bounds):
            bounds[i] = list(bounds[i])
            est = getEstimate(key)

            if isNanSafe(bounds[i][0]) and est is not None:
                est = float(est)
                bounds[i][0] = est - 10**int(np.floor(np.log10(abs(est))))

            if isNanSafe(bounds[i][1]) and est is not None and "norm" in flags_dict[key]:
                bounds[i][1] = float(est)

            elif isNanSafe(bounds[i][1]) and est is not None:
                est = float(est)
                bounds[i][1] = est + 10**int(np.floor(np.log10(abs(est))))

            bounds[i] = tuple(bounds[i])
            
        # checck if stil any bounds are np.nan and raise an error
        for i, key in enumerate(default_bounds):
            if isNanSafe(bounds[i][0]) or isNanSafe(bounds[i][1]):
                raise ValueError(f"The value for {key} is np.nan and it is not in the dictionary")

        fixed_values = {
            "zenith_angle": float(getEstimate("zenith_angle") if getEstimate("zenith_angle") is not None else object_meteor.zenith_angle),
            "rho_grain": rho_grain_real,
            "erosion_height_change": 1,
            "erosion_coeff_change": 1/1e7,
            "erosion_rho_change": rho_grain_real,
            "erosion_sigma_change": 0.001/1e6
        }

    else:
        bounds = []
        flags_dict = {}
        fixed_values = {}

        eval_ctx = {
            "h_beg": h_beg, "h_end": h_end, "h_peak": h_peak,
            "flare_start_init": flare_start_init, "flare_start_end": flare_start_end,
            "v_0": v_0, "m_0": m_0, "zc_0": zc_0, "n_lag0": n_lag0, "n_lum0": n_lum0, "n_wake0": n_wake0,
            "h_beg_wake": h_beg_wake, "h_end_wake": h_end_wake,
            "peak_lum": peak_lum, "low_lum": low_lum,
            "np": np
        }

        def safeEval(value):
            try:
                return eval(value, {"__builtins__": {}, "np": np, **eval_ctx}, {})
            except Exception:
                return value

        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                # parts = line.split('#')[0].strip().split(',')
                # name = parts[0].strip()
                raw = line.split('#', 1)[0].strip()
                parts = splitTopLevelCommas(raw)
                name = parts[0].strip()

                if "fix" in parts:
                    val = parts[1].strip() if len(parts) > 1 else "nan"
                    evaluated_val = safeEval(val)
                    # print(f"Fixing parameter '{name}' to value: {evaluated_val}")
                    fixed_values[name] = np.nan if str(val).lower() == "nan" else evaluated_val
                    # Only proceed with fallback logic if it's numeric and NaN
                    if isinstance(fixed_values[name], (int, float)) and np.isnan(fixed_values[name]):
                        est = getEstimate(name)
                        if est is not None:
                            fixed_values[name] = est
                        elif name == "erosion_height_start":
                            fixed_values[name] = h_beg
                        else:
                            fixed_values[name] = np.mean(default_bounds[name])
                    continue

                min_val = parts[1].strip() if len(parts) > 1 else "nan"
                max_val = parts[2].strip() if len(parts) > 2 else "nan"
                flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []
                line_bounds, line_flags = default_bounds, default_flags
                if name == "noise_lum" and noise_lum_bounds is not None and ("invgamma" in flags or "norm" in flags):
                    # the scatter default is a flat range, for invgamma/norm go back to the (shape, mode) default
                    line_bounds = {**default_bounds, "noise_lum": (5, object_meteor.noise_lum)}
                    line_flags = {**default_flags, "noise_lum": ["invgamma"]}
                # Handle NaN values and default replacement
                min_val = safeEval(min_val) if isinstance(min_val, str) and min_val.lower() != "nan" else line_bounds.get(name, (np.nan, np.nan))[0]
                max_val = safeEval(max_val) if isinstance(max_val, str) and max_val.lower() != "nan" else line_bounds.get(name, (np.nan, np.nan))[1]
                # print(f"Setting bounds for '{name}': min={min_val}, max={max_val}, flags={flags}")

                min_val, max_val, flags = boundsMinMaxFlags(
                    name, object_meteor, min_val, max_val, flags, line_bounds, line_flags
                )
                # Store flags
                flags_dict[name] = flags
                bounds.append((min_val, max_val))

    variable_loaded = list(fixed_values.keys()) + list(flags_dict.keys())

    if 'v_init' not in variable_loaded:
        fixed_values['v_init'] = float(getEstimate("v_init") if getEstimate("v_init") is not None else object_meteor.v_init)
    if 'zenith_angle' not in variable_loaded:
        fixed_values['zenith_angle'] = float(getEstimate("zenith_angle") if getEstimate("zenith_angle") is not None else object_meteor.zenith_angle)
    if 'm_init' not in variable_loaded:
        fixed_values['m_init'] = float(getEstimate("m_init") if getEstimate("m_init") is not None else object_meteor.m_init)
    if 'rho_grain' not in variable_loaded:
        fixed_values['rho_grain'] = rho_grain_real
    if 'erosion_height_change' not in variable_loaded:
        fixed_values['erosion_height_change'] = 1
    # USG fireballs: constant Brown et al. (2002) luminous efficiency if lum_eff is not in the .prior file
    lum_eff_brown = getattr(object_meteor, 'lum_eff_brown', None)
    if lum_eff_brown is not None and 'lum_eff' not in variable_loaded and 'lum_eff_type' not in flags_dict \
            and fixed_values.get('lum_eff_type', 0) == 0:
        fixed_values['lum_eff_type'] = 0
        fixed_values['lum_eff'] = lum_eff_brown
        print(f"USG: lum_eff not in the prior, fixed to the Brown et al. (2002) value {lum_eff_brown:.2f} % (lum_eff_type=0)")

    # if len(bounds) + len(fixed_values) < 10:
    #     raise ValueError("The number of bounds and fixed values should 10 or above")

    return bounds, flags_dict, fixed_values


def appendExtraPriorsToBounds(object_meteor, bounds, flags_dict, fixed_values, file_path, user_inputs=None):
    """ Append extra priors from a .extraprior file to existing bounds, flags, and fixed values.

    Adds numbering to identical fragment types (e.g., M0, M1).
    Ensures all required fragmentation parameters are present per block context.

    Arguments:
        object_meteor: [object] Meteor object containing observational data.
        bounds: [list] Existing bounds list.
        flags_dict: [dict] Existing flags dictionary.
        fixed_values: [dict] Existing fixed values dictionary.
        file_path: [str] Path to the extra prior file.

    Keyword arguments:
        user_inputs: [dict] Dictionary of user override values. None by default.

    Return:
        bounds: [list] Updated bounds list.
        flags_dict: [dict] Updated flags dictionary.
        fixed_values: [dict] Updated fixed values dictionary.

    """

    # optional user overrides
    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Heights (begin ~ max(height), end ~ min(height), peak ~ max luminosity)
    h_beg_default, h_end_default, h_peak_default, h_beg_wake_default, h_end_wake_default = extractHeightsFromStations(object_meteor)

    h_beg  = float(user_inputs.get("h_beg",  h_beg_default))
    h_end  = float(user_inputs.get("h_end",  h_end_default))
    h_peak = float(user_inputs.get("h_peak", h_peak_default))
    h_beg_wake = float(user_inputs.get("h_beg_wake",  h_beg_wake_default))
    h_end_wake = float(user_inputs.get("h_end_wake",  h_end_wake_default))

    # Also allow v_0/m_0/zc_0 naming if you want to reference them in expressions
    v_0 = user_inputs.get("v_0", user_inputs.get("v_init", getattr(object_meteor, "v_init", np.nan)))
    m_0 = user_inputs.get("m_0", user_inputs.get("m_init", getattr(object_meteor, "m_init", np.nan)))
    zc_0 = user_inputs.get("zc_0", user_inputs.get("zenith_angle", getattr(object_meteor, "zenith_angle", np.nan)))
    n_lag0 = user_inputs.get("n_lag0", getattr(object_meteor, "noise_lag", np.nan))
    n_lum0 = user_inputs.get("n_lum0", getattr(object_meteor, "noise_lum", np.nan))
    n_wake0 = user_inputs.get("n_wake0", getattr(object_meteor, "noise_wake", np.nan))
    peak_lum_default, low_lum_default = extractLumLimits(object_meteor)
    peak_lum = float(user_inputs.get("peak_lum", peak_lum_default))
    low_lum = float(user_inputs.get("low_lum", low_lum_default))

    if not file_path.endswith(".extraprior"):
        print("WARNING: Provided file is not an .extraprior file, return bounds, flags and fixed parameters")
        return bounds, flags_dict, fixed_values

    flare_start_end, flare_start_init = findStrongestFlare(object_meteor.height_lum, object_meteor.absolute_magnitudes)

    default_bounds = {
        "height": (flare_start_end, flare_start_init),
        "sigma": (0.001/1e6, 0.05/1e6),
        "erosion_coeff": (1/1e12, 2/1e6),
        "grain_mass_min": (5e-12, 1e-9),
        "grain_mass_max": (1e-10, 1e-7),
        "mass_index": (1, 3),
        "gamma": (0.5, 1),
        "mass_percent": (10, 100),
        "number": (1, 3)
    }

    default_flags = {
        "height": [],
        "sigma": [],
        "erosion_coeff": [],
        "grain_mass_min": [],
        "grain_mass_max": [],
        "mass_index": [],
        "gamma": [],
        "mass_percent": [],
        "number": []
    }

    # copy to the default_bounds the one from bounds that are already defined
    for i, bound in enumerate(bounds):
        orig_key = list(flags_dict.keys())[i]
        key = orig_key

        if key == "erosion_mass_index":
            key = "mass_index"
        elif key == "erosion_mass_min":
            key = "grain_mass_min"
        elif key == "erosion_mass_max":
            key = "grain_mass_max"

        if key in default_bounds:
            default_bounds[key] = bound
            # print(f"Updated default_bounds[{key}] = {bound}")

            # small fix: if we remapped the name, fetch flags from the original key
            default_flags[key] = flags_dict.get(orig_key, [])
            # print(f"Updated default_flags[{key}] = {flags_dict.get(orig_key, [])}")

    extraprior_bounds = []
    extraprior_flags = {}
    extraprior_fixed = {}

    current_type = None
    current_index = -1
    current_defined_vars = []

    # safe_eval can use user-friendly symbols
    eval_ctx = {
        "h_beg": h_beg, "h_end": h_end, "h_peak": h_peak,
        "flare_start_init": flare_start_init, "flare_start_end": flare_start_end,
        "v_0": v_0, "m_0": m_0, "zc_0": zc_0, "n_lag0": n_lag0, "n_lum0": n_lum0, "n_wake0": n_wake0,
        "h_beg_wake": h_beg_wake, "h_end_wake": h_end_wake,
        "peak_lum": peak_lum, "low_lum": low_lum,
        "np": np
    }

    def safeEval(value):
        try:
            return eval(value, {"__builtins__": {}, "np": np, **eval_ctx}, {})
        except Exception:
            return value

    # make indexing per-fragment-type (M0, M1, F0, ...)
    type_counts = defaultdict(int)

    def finalizeFragmentBlock():
        nonlocal current_type, current_index, current_defined_vars, extraprior_fixed
        if current_type is None:
            return

        suffix = f"{current_type}{current_index}"

        if current_type == "M":
            required_vars = ["height", "erosion_coeff"]
        elif current_type == "A":
            required_vars = ["height", "sigma", "gamma"]
        elif current_type == "F":
            required_vars = ["height", "number", "mass_percent", "sigma"]
        elif current_type == "EF":
            required_vars = ["height", "number", "mass_percent", "erosion_coeff",
                             "grain_mass_min", "grain_mass_max", "mass_index"]
        elif current_type == "D":
            required_vars = ["height", "mass_percent", "grain_mass_min", "grain_mass_max", "mass_index"]
        else:
            required_vars = []

        for var in required_vars:
            var_name = f"{var}_{suffix}"
            if var_name in extraprior_fixed or var_name in extraprior_flags:
                continue

            # use sensible defaults for FIXED missing required vars (because fixed values won't be repaired later)
            if var == "height":
                default_val = float(h_beg)  # "first frame height" equivalent
            elif var == "number":
                default_val = 1
            elif var == "mass_percent":
                default_val = 10
            elif var == "gamma":
                default_val = 1.2
            elif var == "mass_index":
                default_val = 2.0
            elif var == "sigma":
                # Use typical default (mid of bounds, or pick a known canonical if you prefer)
                default_val = float(np.mean(default_bounds["sigma"]))
            elif var == "erosion_coeff":
                default_val = float(np.mean(default_bounds["erosion_coeff"]))
            elif var == "grain_mass_min":
                default_val = float(np.mean(default_bounds["grain_mass_min"]))
            elif var == "grain_mass_max":
                default_val = float(np.mean(default_bounds["grain_mass_max"]))
            else:
                default_val = 1

            extraprior_fixed[var_name] = default_val
            print(f"Added missing required param as FIX: {var_name} = {default_val}")

        current_defined_vars.clear()

    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            if line.startswith('- '):
                finalizeFragmentBlock()
                current_type = line[2:].strip()
                current_index = type_counts[current_type]
                type_counts[current_type] += 1
                continue

            # parts = line.split('#')[0].strip().split(',')
            # name = parts[0].strip()
            raw = line.split('#', 1)[0].strip()
            parts = splitTopLevelCommas(raw)
            name = parts[0].strip()

            var_name = f"{name}_{current_type}{current_index}"

            if "fix" in parts:
                val = parts[1].strip() if len(parts) > 1 else "nan"
                evaluated_val = safeEval(val)
                extraprior_fixed[var_name] = np.nan if str(evaluated_val).lower() == "nan" else evaluated_val
                # Only proceed with fallback logic if it's numeric and NaN
                if isinstance(extraprior_fixed[var_name], (int, float)) and np.isnan(extraprior_fixed[var_name]):
                    if "number" in var_name:
                        extraprior_fixed[var_name] = 1
                    elif "mass_percent" in var_name:
                        extraprior_fixed[var_name] = 10
                    elif "height" in var_name:
                        extraprior_fixed[var_name] = float(h_beg)
                    elif name in default_bounds:
                        extraprior_fixed[var_name] = float(np.mean(default_bounds[name]))
                    else:
                        extraprior_fixed[var_name] = 1
                continue

            min_val = parts[1].strip() if len(parts) > 1 else "nan"
            max_val = parts[2].strip() if len(parts) > 2 else "nan"
            flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []
            # Handle NaN values and default replacement
            min_val = safeEval(min_val) if isinstance(min_val, str) and min_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[0]
            max_val = safeEval(max_val) if isinstance(max_val, str) and max_val.lower() != "nan" else default_bounds.get(name, (np.nan, np.nan))[1]

            min_val, max_val, flags = boundsMinMaxFlags(name, object_meteor, min_val, max_val, flags, default_bounds, default_flags)

            extraprior_flags[var_name] = flags
            extraprior_bounds.append((min_val, max_val))

    finalizeFragmentBlock()

    bounds.extend(extraprior_bounds)
    flags_dict.update(extraprior_flags)
    fixed_values.update(extraprior_fixed)

    return bounds, flags_dict, fixed_values


def boundsMinMaxFlags(name, object_meteor, min_val, max_val, flags, default_bounds, default_flags):
    """ Calculate the bounds, min, max, and flags for a given parameter.

    Arguments:
        name: [str] Name of the parameter.
        object_meteor: [object] Meteor object containing observational data.
        min_val: [float] Minimum value for the parameter.
        max_val: [float] Maximum value for the parameter.
        flags: [list] List of flags for the parameter.
        default_bounds: [dict] Dictionary of default bounds.
        default_flags: [dict] Dictionary of default flags.

    Return:
        min_val: [float] Calculated minimum value.
        max_val: [float] Calculated maximum value.
        flags: [list] List of flags for the parameter.

    """

    # check if min_val is a string and replace it with np.nan
    if isinstance(min_val, str):
        # raise an error
        raise ValueError(f"{name} : ERROR loading min_val = {min_val}")
        # print(f"{name} : ERROR loading max_val = {max_val}, converting to default value")
        # min_val = np.nan
    if isinstance(max_val, str):
        raise ValueError(f"{name} : ERROR loading max_val = {max_val}")
        # print(f"{name} : ERROR loading max_val = {max_val}, converting to default value")
        # max_val = np.nan

    #### vel, mass, zenith ####
    # check if name=='v_init' or zenith_angle or m_init or erosion_height_start values are np.nan and replace them with the object_meteor values
    if np.isnan(min_val) and name in object_meteor.__dict__ and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            min_val = object_meteor.__dict__[name]/10/2
    if np.isnan(min_val) and name in object_meteor.__dict__:
        # if norm in default_flags[name] then divide by 10
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = object_meteor.__dict__[name] + default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            # min_val = object_meteor.__dict__[name] - 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))))#object_meteor.__dict__[name]/10/2
            min_val = 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))) - 1)#object_meteor.__dict__[name]/10/2

    if np.isnan(max_val) and name in object_meteor.__dict__ and ("norm" in flags or "invgamma" in flags):
        max_val = object_meteor.__dict__[name]
    if np.isnan(max_val) and name in object_meteor.__dict__:
        # if norm in default_flags[name] then divide by 10
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            max_val = object_meteor.__dict__[name] + default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            # max_val = object_meteor.__dict__[name] + 10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))))#object_meteor.__dict__[name]/10/2
            max_val = 2*10**int(np.floor(np.log10(abs(object_meteor.__dict__[name]))) + 1)#object_meteor.__dict__[name]/10/2

    #### rest of variables ####
    if np.isnan(min_val) and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            min_val = default_bounds.get(name, (np.nan, np.nan))[0]
        else:
            min_val = (default_bounds.get(name, (np.nan, np.nan))[1]-default_bounds.get(name, (np.nan, np.nan))[0])/10/2
    elif np.isnan(min_val):
        min_val = default_bounds.get(name, (np.nan, np.nan))[0]

    if np.isnan(max_val) and ("norm" in flags or "invgamma" in flags):
        if "norm" in default_flags[name] or "invgamma" in default_flags[name]:
            max_val = default_bounds.get(name, (np.nan, np.nan))[1]
        else:
            max_val = np.mean([default_bounds.get(name,(np.nan, np.nan))[1],default_bounds.get(name,(np.nan, np.nan))[0]])
    elif np.isnan(max_val):
        max_val = default_bounds.get(name, (np.nan, np.nan))[1]

    # check if min_val > max_val, then swap them cannot have negative values
    if min_val > max_val and "invgamma" not in flags:
        print(f"Min/sigma > MAX/mean : Swapping {min_val} and {max_val} for {name}")
        min_val, max_val = max_val, min_val

    # Apply log10 transformation if needed
    if "log" in flags:
        # check if any values is 0 and if it is, replace it with the default value
        if min_val == 0:
            min_val = 1/1e12
        # Apply log10 transformation
        min_val, max_val = np.log10(min_val), np.log10(max_val)

    # check if any of the values are np.nan raise an error
    if np.isnan(min_val) or np.isnan(max_val):
        raise ValueError(f"The value for {name} is np.nan and it is not in the dictionary")
    # check if inf in the values and raise an error
    if np.isinf(min_val) or np.isinf(max_val):
        raise ValueError(f"The value for {name} is inf and it is not in the dictionary")

    return min_val, max_val, flags


def findStrongestFlare(height, magnitude, preflare_points=-1, sigma_threshold=3):
    """ Detect all flares (onset to end) and select the strongest one based on envelope length.

    Arguments:
        height: [array-like] Heights (descending order).
        magnitude: [array-like] Absolute magnitude (brightness).

    Keyword arguments:
        preflare_points: [int] Number of points to fit baseline parabola. -1 by default (auto-detect).
        sigma_threshold: [float] Sigma threshold for flare detection. 3 by default.

    Return:
        min_height: [float] Minimum height of the strongest flare onset range.
        max_height: [float] Maximum height of the strongest flare onset range.

    """

    def parabola(x, a, b, c):
        return a*x**2 + b*x + c

    height_real = height

    height = np.array(height)
    magnitude = np.array(magnitude)

    # Normalize height for numerical stability
    height_norm = height/1e5

    if preflare_points <= 1:
        # preflare_points = int(len(height)/3)
        preflare_points = int(np.argmin(magnitude)/2)
        if preflare_points <= 1:
            print("No flares detected.")
            return np.max(height_real)+100, np.min(height_real)-100

    lower_bounds = [0, -np.inf, -np.inf]
    upper_bounds = [np.inf, np.inf, np.inf]

    # Fit parabola with bounds
    popt, _ = curve_fit(
        parabola,
        height_norm[:preflare_points],
        magnitude[:preflare_points],
        bounds=(lower_bounds, upper_bounds)
    )
    # Compute parabola fit
    parabola_fit = parabola(height_norm, *popt)

    # Compute residuals (observed - parabola)
    residuals = magnitude - parabola_fit

    # Baseline residual stats
    baseline_mean = np.mean(residuals[:preflare_points])
    baseline_std = np.std(residuals[:preflare_points])

    # Loop to find all flare onset and end pairs
    flares = []
    in_flare = False
    onset_idx = None

    for idx in range(preflare_points, len(residuals)):
        if not in_flare:
            # Flare onset detection
            if residuals[idx] < baseline_mean - sigma_threshold*baseline_std:
                onset_idx = idx
                in_flare = True
        else:
            # Flare end detection (merge-back to parabola)
            if residuals[idx] >= baseline_mean - sigma_threshold*baseline_std:
                end_idx = idx
                flares.append((onset_idx, end_idx))
                in_flare = False

    # Handle case where flare never merged back
    if in_flare and onset_idx is not None:
        flares.append((onset_idx, len(residuals)-1))

    if not flares:
        print("No flares detected.")
        return np.max(height_real)+100, np.min(height_real)-100

    # Select flare with largest envelope length
    flare_lengths = [abs(height[start] - height[end]) for start, end in flares]
    strongest_idx = np.argmax(flare_lengths)
    strongest_onset_idx, strongest_end_idx = flares[strongest_idx]

    strongest_flare_onset = height[strongest_onset_idx]
    strongest_flare_end = height[strongest_end_idx]

    # now find the peak of the flare in betwenen strongest_flare_onset and strongest_flare_end
    flare_peak_idx = np.argmin(magnitude[strongest_onset_idx:strongest_end_idx]) + strongest_onset_idx
    strongest_flare_peak = height[flare_peak_idx]

    # Compute search range around onset
    # envelope_length = flare_lengths[strongest_idx]
    # search_range = envelope_fraction*envelope_length
    search_range = abs(strongest_flare_peak-strongest_flare_onset)/2
    # flare_start_range = (strongest_flare_onset - search_range, strongest_flare_onset + search_range)
    print(f"Strongest flare detected: Onset={strongest_flare_onset}, End={strongest_flare_end}, Peak={strongest_flare_peak}")
    return strongest_flare_onset - search_range, strongest_flare_onset + search_range


def splitTopLevelCommas(s: str):
    parts, buf = [], []
    depth = 0
    for ch in s:
        if ch in "[({":
            depth += 1
        elif ch in "])}":
            depth = max(0, depth - 1)

        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)

    parts.append("".join(buf).strip())
    return parts


def extractHeightsFromStations(object_meteor):
    """Extract heights from stations containing '01T' or '02T' in stations_lag and stations_lum."""

    # Defaults from luminosity heights
    h_beg_default  = float(np.nanmax(object_meteor.height_lum))
    h_end_default  = float(np.nanmin(object_meteor.height_lum))
    h_peak_default = float(object_meteor.height_lum[np.nanargmax(object_meteor.luminosity)])

    CAMO_heights = []

    # --- Lag stations/heights ---
    for i, station in enumerate(object_meteor.stations_lag):
        station = str(station)  # robust if it's bytes/object dtype
        if ("01T" in station) or ("02T" in station):
            if i < len(object_meteor.height_lag):
                CAMO_heights.append(object_meteor.height_lag[i])

    # --- Lum stations/heights ---
    for i, station in enumerate(object_meteor.stations_lum):
        station = str(station)
        if ("01T" in station) or ("02T" in station):
            if i < len(object_meteor.height_lum):
                CAMO_heights.append(object_meteor.height_lum[i])

    CAMO_heights = np.asarray(CAMO_heights, dtype=float)
    CAMO_heights = CAMO_heights[np.isfinite(CAMO_heights)]  # drop NaN/inf

    if CAMO_heights.size > 0:
        h_beg_wake_default = float(np.nanmax(CAMO_heights))
        h_end_wake_default = float(np.nanmin(CAMO_heights))
    else:
        print("No CAMO station found in stations_lag or stations_lum. Using default h_beg and h_end for wake.")
        h_beg_wake_default = h_beg_default
        h_end_wake_default = h_end_default

    return h_beg_default, h_end_default, h_peak_default, h_beg_wake_default, h_end_wake_default


def isUSGInputFile(file_path):
    """True for a USG/CNEOS MetSim input .txt file: 'usg' in the name and a usg_intensity_data block inside."""
    file_name = os.path.basename(file_path).lower()
    if not (file_name.endswith(".txt") and "usg" in file_name):
        return False
    try:
        with open(file_path, 'r', errors='ignore') as f:
            return "usg_intensity_data" in f.read()
    except OSError:
        return False


def extractLumLimits(object_meteor):
    """Return peak_lum (brightest luminosity) and low_lum (faintest positive luminosity) of the light curve in W."""
    lum = np.asarray(getattr(object_meteor, "luminosity", []), dtype=float)
    lum = lum[np.isfinite(lum) & (lum > 0)]
    if lum.size == 0:
        return np.nan, np.nan
    return float(np.max(lum)), float(np.min(lum))


###############################################################################
# Load observation data and create an object
###############################################################################

def integrateLuminosity(all_simulated_time, time_fps, luminosity_arr, dt, fps, P_0m):
    """ Integrate the luminosity over time and create a new luminosity array.

    Arguments:
        all_simulated_time: [ndarray] Array of all simulated time steps.
        time_fps: [ndarray] Array of time steps corresponding to the frames (observed time).
        luminosity_arr: [ndarray] Array of simulated luminosity values corresponding to `all_simulated_time`.
        dt: [float] Simulation time step (not actively used in simple mean calculation but kept for signature).
        fps: [float or ndarray] Frames per second, defining the integration window (1/fps). An array gives the
            fps of each `time_fps` point (cameras with different fps).
        P_0m: [float] Power of a zero-magnitude meteor (approx 840 W).

    Return:
        new_luminosity_arr: [ndarray] integrated/averaged luminosity at `time_fps` points.
        new_abs_magnitude: [ndarray] Calculated absolute magnitude from the new luminosity.

    """

    # make a copy of the luminosity_arr to make the new_luminosity_arr
    new_luminosity_arr = np.full(len(time_fps), np.nan)
    new_abs_magnitude = np.full(len(time_fps), np.nan)
    per_point_fps = np.ndim(fps) > 0
    # new_luminosity_arr = self.luminosity_arr
    for i in range(len(time_fps)):
        fps_i = fps[i] if per_point_fps else fps
        # pick all the self.time_arr between time_sampled_lum[i]-1/fps and time_sampled_lum[i] in self.time_arr
        mask = (all_simulated_time > time_fps[i]-1/fps_i) & (all_simulated_time <= time_fps[i])
        # sum them together and divide by 1/self.fps_lum
        # new_luminosity_arr[i] = (np.sum(luminosity_arr[mask])*dt)/abs(np.max(all_simulated_time[mask])-np.min(all_simulated_time[mask])) # 1/self.fps_lum
        # simply take the mean of the luminosity_arr[mask] and assign it to new_luminosity_arr[i]
        new_luminosity_arr[i] = np.mean(luminosity_arr[mask])
        new_abs_magnitude[i] = -2.5*np.log10(new_luminosity_arr[i]/P_0m)
    return new_luminosity_arr, new_abs_magnitude


def getPhotometricZeroPoint(obs_data=None, sim_data=None):
    """Return the positive finite P_0m used for data/model comparisons.

    The observation object's P_0m is the source of truth because the observed
    luminosity array is constructed from the measured absolute magnitudes using
    that value. This also reflects a P_0m override read from the prior file.
    The simulation value is used only as a fallback.
    """
    candidates = []
    if obs_data is not None:
        candidates.append(getattr(obs_data, 'P_0m', None))
    if sim_data is not None:
        sim_const = getattr(sim_data, 'const', None)
        if sim_const is not None:
            candidates.append(getattr(sim_const, 'P_0m', None))
        candidates.append(getattr(sim_data, 'P_0m', None))

    for value in candidates:
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            return value

    raise ValueError(
        "A positive finite P_0m is required to convert luminosity to absolute magnitude"
    )


def luminosityToAbsoluteMagnitude(luminosity, P_0m):
    """Convert luminosity in watts to absolute magnitude using P_0m."""
    luminosity = np.asarray(luminosity, dtype=float)
    P_0m = float(P_0m)
    if not np.isfinite(P_0m) or P_0m <= 0:
        raise ValueError(f"P_0m must be positive and finite, got {P_0m!r}")

    magnitude = np.full(luminosity.shape, np.nan, dtype=float)
    valid = np.isfinite(luminosity) & (luminosity > 0)
    magnitude[valid] = -2.5*np.log10(luminosity[valid]/P_0m)
    return magnitude


def prepareSimulationPhotometry(sim_data, obs_data, integrate_to_camera=True):
    """Return plotting luminosity and magnitude with one consistent P_0m.

    SimulationResults.abs_magnitude may have been cached by WMPL using its
    original/default P_0m. For every comparison plot, magnitude is therefore
    regenerated from the simulated luminosity using obs_data.P_0m, including a
    P_0m value overridden in the prior file.

    Camera exposure integration is performed on a copy, so calling several plot
    functions for the same simulation cannot integrate the light curve twice.
    """
    if sim_data is None:
        raise ValueError("sim_data cannot be None")

    P_0m = getPhotometricZeroPoint(obs_data=obs_data, sim_data=sim_data)
    luminosity = np.asarray(sim_data.luminosity_arr, dtype=float).copy()

    if integrate_to_camera:
        dt = getattr(getattr(sim_data, 'const', None), 'dt', getattr(sim_data, 'dt', None))
        fps = getattr(obs_data, 'fps_lum', None)
        time_arr = np.asarray(getattr(sim_data, 'time_arr', []), dtype=float)

        try:
            dt = float(dt)
            fps = float(fps)
            can_integrate = (
                np.isfinite(dt) and dt > 0 and
                np.isfinite(fps) and fps > 0 and
                time_arr.size == luminosity.size and
                (1.0/fps) > dt
            )
        except (TypeError, ValueError):
            can_integrate = False

        if can_integrate:
            luminosity, _ = integrateLuminosity(
                time_arr,
                time_arr,
                luminosity,
                dt,
                fps,
                P_0m,
            )
            luminosity = np.asarray(luminosity, dtype=float)

    magnitude = luminosityToAbsoluteMagnitude(luminosity, P_0m)
    return luminosity, magnitude, P_0m


def findCameraFile(camera_path="", folder=""):
    """ Return the .camera file to use: camera_path if it is a file, the first .camera file in camera_path if
    it is a folder, otherwise the first .camera file in folder (the observation folder). "" if none found. """
    for path in (camera_path, folder):
        if not path:
            continue
        if os.path.isfile(path):
            return path
        if os.path.isdir(path):
            camera_files = sorted(f for f in os.listdir(path) if f.endswith(".camera"))
            if camera_files:
                return os.path.join(path, camera_files[0])
        if path == camera_path:
            raise FileNotFoundError(f"Camera file/folder {camera_path} not found or without .camera files")
    return ""


def readCameraFile(file_path):
    """ Read a .camera file, blocks of 'key = value' lines separated by an empty line, e.g.:

        ID = 1G,2G,1F,2F    # stations that share these settings (matched exactly, or as part of the station name)
        P_0m = 935          # power of a zero magnitude meteor [W] (optional, default as without the .camera file)
        fps = 32            # frames per second (optional, default from the median time between the frames)
        data = lum          # lum, lag, lum,lag or none (data used for the luminosity and/or the lag)

    Stations of the trajectory not in the .camera file are not used.

    Return:
        entries: [list] One dict per block with 'ids' (list), 'P_0m' and 'fps' (float, nan if not given) and 'data' (set).
    """
    entries = []
    current = {}

    def closeBlock():
        if not current:
            return
        if 'id' not in current:
            raise ValueError(f"{file_path}: camera block without ID: {current}")
        data = {d for d in re.split(r"[\s,;]+", current.get('data', 'lum,lag').lower()) if d}
        if 'both' in data or 'all' in data:
            data = {'lum', 'lag'}
        unknown = data - {'lum', 'lag', 'none'}
        if unknown:
            raise ValueError(f"{file_path}: unknown data {unknown} for {current['id']}, use lum, lag, lum,lag or none")
        entries.append({
            'ids': [s.strip() for s in current['id'].split(',') if s.strip()],
            'P_0m': float(current['p_0m']) if current.get('p_0m', 'nan').lower() not in ('', 'nan') else np.nan,
            'fps': float(current['fps']) if current.get('fps', 'nan').lower() not in ('', 'nan') else np.nan,
            'data': data - {'none'},
        })
        current.clear()

    with open(file_path, 'r') as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if not line:
                closeBlock()
                continue
            if '=' not in line:
                continue
            key, value = [s.strip() for s in line.split('=', 1)]
            key = key.lower()
            # a new ID starts a new block also without an empty line in between
            if key == 'id' and 'id' in current:
                closeBlock()
            current[key] = value
    closeBlock()

    print(f"Camera file {file_path}:")
    for entry in entries:
        print(f"  {','.join(entry['ids'])}: P_0m={entry['P_0m']} W, fps={entry['fps']}, data={sorted(entry['data']) or 'none'}")
    return entries


def matchCameraEntry(station_id, camera_entries):
    """ Return the .camera entry of a station: exact match first (case insensitive), then an ID contained in the
    station name (e.g. 1T in 01T or 01T'-Mirfit). None if the station is not in the .camera file. """
    station = str(station_id).upper()
    for entry in camera_entries:
        if any(station == cam_id.upper() for cam_id in entry['ids']):
            return entry
    for entry in camera_entries:
        if any(cam_id.upper() in station for cam_id in entry['ids']):
            return entry
    return None


class ObservationData:
    """ Class to load the observation data and create an object.

    Arguments:
        obs_file_path: [str or list] Path to the observation file(s) (pickle or json).

    Keyword arguments:
        use_all_cameras: [bool] Flag to use all cameras. False by default.
        lag_noise_prior: [float] Prior estimate for lag noise (in meters). 40 by default.
        lum_noise_prior: [float] Prior estimate for luminosity noise (in mag). 2.5 by default.
        fps_prior: [float] Prior override for FPS. np.nan by default.
        P_0m_prior: [float] Prior override for P_0m (power of zero magnitude, in Watts). np.nan by default.
        pick_position: [float] Pick position in the meteor frame, from 0 (leading edge) to 1 (trailing edge),
            0.5 for the centroid. 0 by default.
        prior_file_path: [str] Path to a prior file. Empty string by default.
        lum_noise_method: [str] How to estimate noise_lum when not given in the prior file: 'snr' (SNR based,
            invgamma prior), 'scatter' (flat prior between the scatter at the start and end of the light curve)
            or 'auto' (snr for .pickle, scatter for USG .txt). 'auto' by default.
        camera_file: [str] Path to a .camera file (see readCameraFile) giving for each station P_0m, fps and if
            it is used for the luminosity and/or the lag (.pickle only). It has priority over use_all_cameras and
            the P_0m/fps of the prior file. Empty string (default) to pick the cameras as before.

    """
    def __init__(self, obs_file_path, use_all_cameras=False, lag_noise_prior=40, lum_noise_prior=2.5, noise_wake_prior=100,
                 fps_prior=np.nan, P_0m_prior=np.nan, pick_position=0, prior_file_path="", lum_noise_method="auto",
                 camera_file=""):
        self.noise_lag = lag_noise_prior
        self.noise_lum = lum_noise_prior
        self.noise_wake = noise_wake_prior
        self.file_name = obs_file_path
        self.is_usg = False
        self.has_lag = True
        # per luminosity point fps, only set with a .camera file (cameras with different fps), None otherwise
        self.fps_lum_arr = None
        self.camera_file = camera_file

        # check obs_file_path is a list if so take the first element
        if isinstance(obs_file_path, list):
            obs_file_path = obs_file_path[0]

        # check if the file is a json file
        if obs_file_path.endswith('.pickle'):
            self.lum_noise_method = "snr" if lum_noise_method == "auto" else lum_noise_method
            self.loadPickleData(use_all_cameras,pick_position,prior_file_path, fps_prior, P_0m_prior, camera_file)
        elif obs_file_path.endswith('.json'):
            self.lum_noise_method = lum_noise_method
            self.loadJSONData(use_all_cameras)
        elif obs_file_path.endswith('.txt'):
            self.lum_noise_method = "scatter" if lum_noise_method == "auto" else lum_noise_method
            self.has_lag = False
            self.loadUSGData(prior_file_path, fps_prior, P_0m_prior)
        else:
            # file type not supported
            raise ValueError("File type not supported, only .json, .pickle and USG .txt files are supported")

    def saveToJSON(self, filepath="output.json"):
        """Save all attributes of self to a JSON file (numpy arrays converted to lists)."""

        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            return obj

        data = {k: convert(v) for k, v in self.__dict__.items()}

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        print(f"Saved object state to {filepath}")

    def loadPickleData(self, use_all_cameras=False, pick_position=0, prior_file_path="", fps_prior=np.nan,
                       P_0m_prior=np.nan, camera_file=""):
        """ Load the pickle file(s) and create a dictionary keyed by each file name.

        Each file's data (e.g., list of station IDs, dens_co, zenith_angle, etc.) goes into a sub-dict.

        Keyword arguments:
            use_all_cameras: [bool] Flag to use all cameras (i.e. not filtering for specific types). False by default.
            pick_position: [float] Pick position in the meteor frame, from 0 (leading edge) to 1 (trailing
                edge), 0.5 for the centroid. 0 by default.
            prior_file_path: [str] Path to a prior file. Empty string by default.
            fps_prior: [float] Prior override for FPS. np.nan by default.
            P_0m_prior: [float] Prior override for P_0m (power of zero magnitude, in Watts). np.nan by default.
            camera_file: [str] Path to a .camera file with P_0m, fps and data (lum/lag) of each station. If given
                it decides which stations are used for luminosity and lag. Empty string by default.

        """

        print('Loading pickle file(s):', self.file_name)

        camera_entries = readCameraFile(camera_file) if camera_file else None
        if camera_entries is not None:
            if use_all_cameras:
                print("NOTE: .camera file given, -all/--all_cameras is ignored")
            if not np.isnan(P_0m_prior) or not np.isnan(fps_prior):
                print("NOTE: .camera file given, P_0m/fps of the prior file are ignored for the observations")

        # Top-level dictionary.
        combined_obs_dict = {}
        const = Constants()
        # check if it is not an array
        if not isinstance(self.file_name, list):
            self.file_name = [self.file_name]

        trajs = {current_file_name: loadPickle(*os.path.split(current_file_name)) for current_file_name in self.file_name}

        # each pickle has the time_data relative to its own jdt_ref (all start ~0 s), with more pickles of the
        # same meteor shift them to the UTC reference time of the earliest one so the frames line up in time
        jdt_ref_common = min([traj.jdt_ref for traj in trajs.values() if hasattr(traj, 'orbit')], default=None)

        obs_dict = []  # accumulates everything from all files
        # Loop over each pickle file
        for current_file_name, traj in trajs.items():

            # Skip if there's no .orbit attribute
            if not hasattr(traj, 'orbit'):
                print(f"Trajectory data not found in file: {current_file_name}")
                continue

            time_shift = (traj.jdt_ref - jdt_ref_common)*86400 # s
            if len(trajs) > 1:
                print(f"Time shift of {os.path.basename(current_file_name)} to the common reference time: {time_shift:.4f} s")

            # self.v_init=traj.orbit.v_init+100
            # self.stations = []

            obs_data_dict = []
            for obs in traj.observations:
                # print('Station:', obs.station_id)

                # check that fps is not nan and P_0m is not nan
                if np.isnan(P_0m_prior):
                    # print('P_0m is not set, consider it as CAMO-narrowfield if 1 and 2 in camera station (i.e. output from .Met file)')
                    # check if the station_id is in the old format from .Met solution normally is CAMO narrow-field
                    if "1" == obs.station_id:
                        obs.station_id = obs.station_id.replace("1", "01T")
                    elif "2" == obs.station_id:
                        obs.station_id = obs.station_id.replace("2", "02T")
                    else:
                        # P_0m of the photometry if stored in the trajectory (e.g. 1500 W for EN fireballs)
                        P_0m = getattr(traj, 'P_0m', 840)
                else:
                    P_0m = P_0m_prior

                # check if among obs.station_id there is one of the following 01T or 02T
                if "1T" in obs.station_id or "2T" in obs.station_id:
                    P_0m = 840
                elif "1K" in obs.station_id or "2K" in obs.station_id:
                    P_0m = 840
                elif "1G" in obs.station_id or "2G" in obs.station_id or "1F" in obs.station_id or "2F" in obs.station_id:
                    P_0m = 935
                # else:
                #     print(obs.station_id,'Station uknown\nMake sure the station is either EMCCD or CAMO (i.e. contains in the name 1T, 2T, 1K, 2K, 1G, 2G, 1F, 2F)')
                #     continue

                # the .camera file has priority on the P_0m of the station
                camera_fps = np.nan
                if camera_entries is not None:
                    camera_entry = matchCameraEntry(obs.station_id, camera_entries)
                    if camera_entry is not None:
                        camera_fps = camera_entry['fps']
                        if not np.isnan(camera_entry['P_0m']):
                            P_0m = camera_entry['P_0m']

                # check if obs.absolute_magnitudes is a 'NoneType' object
                if obs.absolute_magnitudes is None:
                    # create an array with the same length as obs.model_ht and fill it with 15
                    obs.absolute_magnitudes = np.array([15.5]*len(obs.model_ht))

                try:
                    apparent_magnitudes_test = np.array(meteorAbsMagnitudeToApparent(np.array(obs.absolute_magnitudes), np.array(obs.meas_range))) # model_range
                except Exception as e:
                    apparent_magnitudes_test = np.array(obs.magnitudes)
                apparent_magnitudes_test = np.asarray(apparent_magnitudes_test, dtype=float)
                apparent_magnitudes_test = np.where(np.isfinite(apparent_magnitudes_test), apparent_magnitudes_test, 20.0)

                absolute_magnitudes = np.asarray(obs.absolute_magnitudes, dtype=float)
                absolute_magnitudes = np.where(np.isfinite(absolute_magnitudes), absolute_magnitudes, 20.0)
                
                obs_data_camera = {
                    # make an array that is long as len(obs.model_ht) and has only obs.station_id
                    'flag_station': np.array([obs.station_id]*len(obs.model_ht)),
                    'flag_file': np.array([current_file_name]*len(obs.model_ht)),
                    'height': np.array(obs.model_ht), # m
                    'absolute_magnitudes': absolute_magnitudes, # mag
                    'luminosity': np.array(P_0m*(10 ** (absolute_magnitudes/(-2.5)))), # const.P_0m)
                    'time': np.array(obs.time_data) + time_shift, # s
                    'ignore_list': np.array(obs.ignore_list),
                    'velocities': np.array(obs.velocities), # m/s
                    'lag': np.array(obs.lag), # m
                    'length': np.array(obs.state_vect_dist), # m
                    'time_lag': np.array(obs.time_data) + time_shift, # s
                    'height_lag': np.array(obs.model_ht), # m
                    'apparent_magnitudes': apparent_magnitudes_test#np.array(meteorAbsMagnitudeToApparent(np.array(obs.absolute_magnitudes), np.array(obs.meas_range))) # model_range
                    }
                if camera_entries is not None:
                    obs_data_camera['fps'] = np.full(len(obs.model_ht), camera_fps, dtype=float)
                    obs_data_camera['P_0m'] = np.full(len(obs.model_ht), P_0m, dtype=float)
                obs_data_camera['velocities'][0] = obs.v_init
                obs_data_dict.append(obs_data_camera)
            
            obs_dict.extend(obs_data_dict)  # Add this file's data to the big list
            
        # ceck if obs_dict is empty
        if len(obs_dict) == 0:
            print('No valid station data found')
            return

        # Combine obs1 and obs2
        for key in obs_dict[0].keys():
            combined_obs_dict[key] = np.concatenate([obs[key] for obs in obs_dict])

        sorted_indices = np.argsort(combined_obs_dict['time'])
        for key in obs_dict[0].keys():
            combined_obs_dict[key] = combined_obs_dict[key][sorted_indices]

        # take all the unique values of the flag_station
        unique_stations = np.unique(combined_obs_dict['flag_station'])
        print('Unique stations:', unique_stations)

        # check if 1T 2T 1G 2G 1F 2F 1K 2K are present in unique_stations (not needed with a .camera file)
        if camera_entries is None and not any(("1T" in station) or
                ("2T" in station) or 
                ("1G" in station) or 
                ("2G" in station) or 
                ("1F" in station) or 
                ("2F" in station) or 
                ("1K" in station) or 
                ("2K" in station) 
                for station in unique_stations):
            print('Not EMCCD nor CAMO station found! Use all cameras since it is not known which one is best for luminosity or lag')
            use_all_cameras = True

        if camera_entries is not None:
            lum_data, lag_data, lum_files, lag_files = self.selectCamerasFromFile(combined_obs_dict, unique_stations, camera_entries)

        # check if among the unique_stations there is one of the following 01T or 02T
        elif use_all_cameras==False:

            # check if among unique_stations there is one of the following 01G or 02G or 01F or 02F
            if any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                camera_name_lag = [camera for camera in unique_stations if "1G" in camera or "2G" in camera or "1F" in camera or "2F" in camera]
                lum_data, lum_files = self.extractLumData(combined_obs_dict, camera_name_lag)
                self.P_0m = 935
                self.fps_lum = 32
            elif any(("1K" in station) or ("2K" in station) or ("1T" in station) or ("2T" in station) for station in unique_stations):
                camera_name_lag = [camera for camera in unique_stations if "1K" in camera or "2K" in camera or "1T" in camera or "2T" in camera]
                lum_data, lum_files = self.extractLumData(combined_obs_dict, camera_name_lag)
                self.P_0m = 840
                self.fps_lum = 80
            else:
                # print the unique_stations
                print(unique_stations,'no known camera found')
                return

            # check if among unique_stations there is one of the following 01T or 02T
            if any(("1T" in station) or ("2T" in station) for station in unique_stations):
                # find the name of the camera that has 1T or 2T
                camera_name_lag = [camera for camera in unique_stations if "1T" in camera or "2T" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 80
            elif any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                # find the name of the camera that has 1G or 2G or 1F or 2F
                camera_name_lag = [camera for camera in unique_stations if "1G" in camera or "2G" in camera or "1F" in camera or "2F" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 32
            elif any(("1K" in station) or ("2K" in station) for station in unique_stations):
                # find the name of the camera that has 1K or 2K
                camera_name_lag = [camera for camera in unique_stations if "1K" in camera or "2K" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 80
            else:
                # print the unique_stations
                print(unique_stations,'no known camera found')
                return

        else:
            lag_data = combined_obs_dict
            lum_data = combined_obs_dict
            lum_files = self.file_name
            lag_files = self.file_name

            # if it is a list of files consider a warning
            if len(lag_files) > 1:
                print('WARNING: Multiple files detected. Using all cameras for lag, the recorded data might have different starting time.')

            if any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                self.P_0m = 935
                self.fps_lum = 32
                self.fps_lag = 32
            elif any(("1K" in station) or ("2K" in station) or ("1T" in station) or ("2T" in station) for station in unique_stations):
                self.P_0m = 840
                self.fps_lum = 80
                self.fps_lag = 80
            else:
                # print(unique_stations,'no known camera found')
                # return
                if np.isnan(P_0m_prior):
                    # P_0m of the photometry if stored in the trajectory (e.g. 1500 W for EN fireballs)
                    self.P_0m = getattr(traj, 'P_0m', 840)
                    print(f'P_0m is not set, consider it as P_0m={self.P_0m}')
                else:
                    self.P_0m = P_0m_prior
                if np.isnan(fps_prior):
                    # take for each of the station with photometry the median time in betwen the frames (robust to missing frames)
                    for station in unique_stations:
                        indices = np.where((lum_data['flag_station'] == station) & (lum_data['absolute_magnitudes'] < 8))[0]
                        if len(indices) < 2:
                            continue
                        time_diffs = np.diff(lum_data['time'][indices])
                        self.fps_lum = np.round(1/np.median(time_diffs))
                        self.fps_lag = np.round(1/np.median(time_diffs))
                    print('Computed fps_lag and fps_lum for each camera', self.fps_lum)
                else:
                    self.fps_lum = fps_prior
                    self.fps_lag = fps_prior

        # for the lum data delete all the keys that have values above 8
        if np.any(lum_data['absolute_magnitudes'] > 8):
            print(obs.station_id,'Found values below 8 absolute magnitudes :', lum_data['absolute_magnitudes'][lum_data['absolute_magnitudes'] > 8])
            # delete any values above 8 absolute_magnitudes and delete the corresponding values in the other arrays
            lum_data = {key: lum_data[key][lum_data['absolute_magnitudes'] < 8] for key in lum_data.keys()}

        # # print all the keys in the lag_data
        # print('Keys in lag_data:',lag_data.keys())
        # # print all the keys in the lum_data
        # print('Keys in lum_data:',lum_data.keys())
        # print(lum_files)
        # print(lag_files)

        self.lum_files = lum_files
        self.lag_files = lag_files

        v_init_list = []
        for curr_lag_file in lag_files:
            # take the v_init from the trajectory file
            traj=loadPickle(*os.path.split(curr_lag_file))
            # get the trajectory
            # v_avg = traj.v_avg
            v_init_list.append(traj.orbit.v_init+100)
        # do the mean of the v_init_list
        self.v_init = np.mean(v_init_list)

        # sort base on the lag_data['height'] from the biggest to the smallest
        sorted_indices_lag = np.argsort(lag_data['height'])[::-1]
        lag_data = {key: lag_data[key][sorted_indices_lag] for key in lag_data.keys()}

        # sort base on the lum_data['height'] from the biggest to the smallest
        sorted_indices_lum = np.argsort(lum_data['height'])[::-1]
        lum_data = {key: lum_data[key][sorted_indices_lum] for key in lum_data.keys()}

        if self.fps_lum > 80:
            offset_tol_use=0.2*(1/self.fps_lum)
        else:
            offset_tol_use=0.2*(1/80.0)
        lum_data, lum_aligned = buildGlobalTimeAxis(lum_data,offset_tol=offset_tol_use)
        if lum_aligned:
            print('Luminosity data aligned to global time axis.')

        if self.fps_lag > 80:
            offset_tol_use=0.2*(1/self.fps_lag)
        else:
            offset_tol_use=0.2*(1/80.0)
        lag_data, lag_aligned = buildGlobalTimeAxis(
            lag_data,
            offset_tol=offset_tol_use,
            v_init=self.v_init,          # important: recompute lag from length & time
            length_key="length",
            lag_key="lag",)
        if lag_aligned:
            print('Lag data aligned to global time axis.')

        # # Now these are safe for your integration windows:
        # assert np.all(np.diff(lum_data["time"]) >= 0)
        # assert np.all(np.diff(lag_data["time"]) >= 0)

        # put all the lag_data in the object
        self.velocities = lag_data['velocities']
        self.lag = lag_data['lag']
        self.length = lag_data['length']
        self.height_lag = lag_data['height']
        self.time_lag = lag_data['time']
        self.stations_lag = lag_data['flag_station']
        # put all the lum_data in the object
        self.height_lum = lum_data['height']
        self.absolute_magnitudes = lum_data['absolute_magnitudes']
        self.luminosity = lum_data['luminosity']
        self.time_lum = lum_data['time']
        self.stations_lum = lum_data['flag_station']
        self.apparent_magnitudes = lum_data['apparent_magnitudes']
        if camera_entries is not None:
            self.fps_lum_arr = np.asarray(lum_data['fps'], dtype=float)

        # adjusy the pick position to the leading edge of the luminosity if already leading edge useless
        unique_stations = np.unique(self.stations_lum)
        # for each station in unique_stations find the index of the first value of self.height_lum
        for station in unique_stations:
            # Get all indices where this station appears
            indices = np.where(self.stations_lum == station)[0]

            # Compute the differences between consecutive heights
            diffs = np.diff(self.height_lum[indices])

            # Prepend the first difference to match the array length
            diffheight = np.concatenate(([diffs[0]], diffs))

            # Subtract half of diffheight from the heights
            self.height_lum[indices] = self.height_lum[indices] - diffheight*pick_position

        # for lag measurements start from 0 for length and time
        self.length = self.length-self.length[0]
        self.time_lag = self.time_lag-np.min(self.time_lag)
        self.time_lum = self.time_lum-np.min(self.time_lum)

        # usually noise_lum = 2.5
        if self.lum_noise_method == "scatter":
            self.fitLumNoiseScatter()
        elif np.isnan(self.noise_lum):
            self.noise_lum = self.fitLumNoise()
            print('Assumed Noise in luminosity based on SNR:',self.noise_lum)
        self.noise_mag = 0.1

        # usually noise_lag = 40 or 5 for CAMO
        if np.isnan(self.noise_lag):
            self.noise_lag = self.fitLagNoise()
            print('Assumed Noise in lag based on polynomial fit:',self.noise_lag)
        self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)

        zenith_angle_list = []
        m_init_list = []
        for curr_lum_file in lum_files:
            # take the m_init_list from the trajectory file
            traj=loadPickle(*os.path.split(curr_lum_file))

            # now find the zenith angle mass v_init and dens_co
            dens_fit_ht_beg = 180000
            dens_fit_ht_end = traj.rend_ele - 5000
            if dens_fit_ht_end < 14000:
                dens_fit_ht_end = 14000

            lat_mean = np.mean([traj.rbeg_lat, traj.rend_lat])
            lon_mean = meanAngle([traj.rbeg_lon, traj.rend_lon])
            jd_dat=traj.jdt_ref

            # Fit the polynomail describing the density
            self.dens_co = fitAtmPoly(lat_mean, lon_mean, dens_fit_ht_end, dens_fit_ht_beg, jd_dat)
            zenith_angle_list.append(zenithAngleAtSimulationBegin(const.h_init, traj.rbeg_ele, traj.orbit.zc, const.r_earth))
            time_mag_arr = []
            avg_t_diff_max = 0
            # take only the stations that are unique in the stations_lum
            lum_stations = np.unique(self.stations_lum)
            # Extract time vs. magnitudes from the trajectory pickle file
            for obs in traj.observations:
                # print('Station:', obs.station_id)

                if np.isnan(P_0m_prior):
                    # check if the station_id is in the old format from .Met solution
                    if "1" == obs.station_id:
                        obs.station_id = obs.station_id.replace("1", "01T")
                    elif "2" == obs.station_id:
                        obs.station_id = obs.station_id.replace("2", "02T")

                # check if the station_id is not in the lum_stations and continue
                if obs.station_id not in lum_stations:
                    continue

                # If there are not magnitudes for this site, skip it
                if obs.absolute_magnitudes is None:
                    continue

                # Compute average time difference
                avg_t_diff_max = max(avg_t_diff_max, np.median(obs.time_data[1:] - obs.time_data[:-1]))

                for t, mag in zip(obs.time_data[obs.ignore_list == 0], \
                    obs.absolute_magnitudes[obs.ignore_list == 0]):

                    if (mag is not None) and (not np.isnan(mag)) and (not np.isinf(mag)):
                        time_mag_arr.append([t, mag])



            # Sort array by time
            time_mag_arr = np.array(sorted(time_mag_arr, key=lambda x: x[0]))

            # check if not enough values to unpack (expected 2, got 0)
            if len(time_mag_arr) == 0:
                print('No valid luminosity data found')
                continue

            time_arr, mag_arr = time_mag_arr.T

            # Average out the magnitudes
            time_arr, mag_arr = mergeClosePoints(time_arr, mag_arr, avg_t_diff_max, method='avg')

            m_init_list.append(self._photometricMass(time_arr, mag_arr, traj.orbit.v_avg, prior_file_path))

        # do the mean of the zenith_angle_list and m_init_list
        self.zenith_angle = np.mean(zenith_angle_list)
        self.m_init = np.mean(m_init_list)

        # ### DEBUG purposes ###
        # json_file_path = self.file_name[0]
        # # save the data to a json file base on self.obs_file_path but with .json extension for DEBUGGING purposes
        # if json_file_path.endswith('.pickle'):
        #     json_file_path = json_file_path.replace('.pickle', '.json')
        # self.saveToJSON(json_file_path)

    def selectCamerasFromFile(self, combined_obs_dict, unique_stations, camera_entries):
        """ Pick the luminosity and lag stations, P_0m and fps from the .camera file entries.

        Stations not in the .camera file are not used. A station without fps in the .camera file gets the fps
        from the median time between its frames. Without lag stations the lag of the luminosity stations is
        kept as placeholder and not fitted (has_lag = False).

        Return:
            lum_data, lag_data, lum_files, lag_files
        """
        lum_cams, lag_cams = [], []
        for station in unique_stations:
            entry = matchCameraEntry(station, camera_entries)
            if entry is None:
                print(f"Station {station} not in the .camera file: not used")
                continue
            if not entry['data']:
                print(f"Station {station}: data = none in the .camera file, not used")
            if 'lum' in entry['data']:
                lum_cams.append(station)
            if 'lag' in entry['data']:
                lag_cams.append(station)
        print("Stations used for luminosity:", lum_cams)
        print("Stations used for lag:", lag_cams)

        if not lum_cams:
            raise ValueError(f"No station with data = lum in the .camera file among the stations {list(unique_stations)}")

        # fps not in the .camera file: median time between the frames of the station (robust to missing frames)
        for station in sorted(set(lum_cams + lag_cams)):
            st_mask = combined_obs_dict['flag_station'] == station
            if np.all(np.isnan(combined_obs_dict['fps'][st_mask])):
                time_diffs = np.diff(np.sort(combined_obs_dict['time'][st_mask]))
                time_diffs = time_diffs[time_diffs > 0]
                if len(time_diffs) == 0:
                    raise ValueError(f"Cannot compute the fps of station {station}, give it in the .camera file")
                combined_obs_dict['fps'][st_mask] = np.round(1/np.median(time_diffs))
                print(f"Station {station}: fps not in the .camera file, computed from the frame time: {combined_obs_dict['fps'][st_mask][0]}")

        def mostPoints(cams):
            # station with the most points, its P_0m/fps are the scalar ones of the event
            return max(cams, key=lambda st: np.sum(combined_obs_dict['flag_station'] == st))

        lum_data, lum_files = self.extractLumData(combined_obs_dict, lum_cams)
        main_lum = combined_obs_dict['flag_station'] == mostPoints(lum_cams)
        self.P_0m = float(combined_obs_dict['P_0m'][main_lum][0])
        self.fps_lum = float(combined_obs_dict['fps'][main_lum][0])
        if len(np.unique(lum_data['P_0m'])) > 1 or len(np.unique(lum_data['fps'])) > 1:
            print(f"NOTE: luminosity stations with different P_0m {np.unique(lum_data['P_0m'])} W / fps {np.unique(lum_data['fps'])}: "
                  f"each station is converted and integrated with its own, P_0m={self.P_0m} W of {mostPoints(lum_cams)} is used for the magnitudes")

        if lag_cams:
            lag_data, lag_files = self.extractLagData(combined_obs_dict, lag_cams)
            self.fps_lag = float(combined_obs_dict['fps'][combined_obs_dict['flag_station'] == mostPoints(lag_cams)][0])
        else:
            print("WARNING: no station with data = lag in the .camera file, the lag is not fitted")
            lag_data, lag_files = self.extractLagData(combined_obs_dict, lum_cams)
            self.fps_lag = self.fps_lum
            self.has_lag = False

        return lum_data, lag_data, lum_files, lag_files

    def extractLagData(self, combined_obs_dict, camera_name_lag):
        """ Extract lag data from the combined observation dictionary. """

        lag_dict = []
        combined_lag_dict = {}
        lag_files = []
        # now for each of the camera_name save it in the lag_data
        for camera in camera_name_lag:
            lag_file=np.unique(combined_obs_dict['flag_file'][combined_obs_dict['flag_station'] == camera])[0]
            # the velocities, lag, height, time, flag_station and the unique flag_file
            lag_data = {
                'velocities': combined_obs_dict['velocities'][combined_obs_dict['flag_station'] == camera],
                'lag': combined_obs_dict['lag'][combined_obs_dict['flag_station'] == camera],
                'length': combined_obs_dict['length'][combined_obs_dict['flag_station'] == camera],
                'height': combined_obs_dict['height_lag'][combined_obs_dict['flag_station'] == camera],
                'time': combined_obs_dict['time_lag'][combined_obs_dict['flag_station'] == camera],
                'flag_station': combined_obs_dict['flag_station'][combined_obs_dict['flag_station'] == camera],
                'ignore_list': combined_obs_dict['ignore_list'][combined_obs_dict['flag_station'] == camera]
            }
            # Create a mask of all rows which have ignore_list == 0
            ignore_mask = (lag_data['ignore_list'] == 0)

            # Now rebuild lag_data so that each array is filtered by ignore_mask
            lag_data = {key: lag_data[key][ignore_mask] for key in lag_data.keys()}

            lag_dict.append(lag_data)
            lag_files.append(lag_file)

        # sort the indices by time in lag_dict
        for key in lag_dict[0].keys():
            combined_lag_dict[key] = np.concatenate([obs[key] for obs in lag_dict])

        sorted_indices = np.argsort(combined_lag_dict['time'])
        for key in lag_dict[0].keys():
            combined_lag_dict[key] = combined_lag_dict[key][sorted_indices]

        return combined_lag_dict, lag_files

    def extractLumData(self, combined_obs_dict, camera_name_lum):
        """ Extract luminosity data from the combined observation dictionary. """

        # consider that has to have height_lum absolute_magnitudes luminosity time_lum stations_lum apparent_magnitudes
        lum_dict = []
        combined_lum_dict = {}
        lum_files = []
        # now for each of the camera_name save it in the lum_data
        for camera in camera_name_lum:
            lum_file=np.unique(combined_obs_dict['flag_file'][combined_obs_dict['flag_station'] == camera])[0]
            # the velocities, lag, height, time, flag_station and the unique flag_file
            lum_data = {
                'height': combined_obs_dict['height'][combined_obs_dict['flag_station'] == camera],
                'absolute_magnitudes': combined_obs_dict['absolute_magnitudes'][combined_obs_dict['flag_station'] == camera],
                'luminosity': combined_obs_dict['luminosity'][combined_obs_dict['flag_station'] == camera],
                'time': combined_obs_dict['time'][combined_obs_dict['flag_station'] == camera],
                'flag_station': combined_obs_dict['flag_station'][combined_obs_dict['flag_station'] == camera],
                'apparent_magnitudes': combined_obs_dict['apparent_magnitudes'][combined_obs_dict['flag_station'] == camera]
            }
            # per point fps and P_0m of the camera (only with a .camera file)
            for key in ('fps', 'P_0m'):
                if key in combined_obs_dict:
                    lum_data[key] = combined_obs_dict[key][combined_obs_dict['flag_station'] == camera]
            # Extract heights
            heights = lum_data['height']
            # Compute differences between consecutive heights
            diffs = np.diff(heights)
            # Prepend the first difference to align array lengths
            diffheight = np.concatenate(([diffs[0]], diffs))
            # Compute middle heights
            lum_data['height_middle'] = heights - diffheight/2
            lum_dict.append(lum_data)
            lum_files.append(lum_file)
        # sort the indices by time in lum_dict
        for key in lum_dict[0].keys():
            combined_lum_dict[key] = np.concatenate([obs[key] for obs in lum_dict])

        sorted_indices = np.argsort(combined_lum_dict['time'])
        for key in lum_dict[0].keys():
            combined_lum_dict[key] = combined_lum_dict[key][sorted_indices]

        return combined_lum_dict, lum_files

    def fitLagNoise(self):
        ''' Define the lag fit noise '''
        # Fit a polynomial to the lag data

        def lagPoly(t, a, b, c, t0):
            """
            Quadratic lag function.
            """

            # Only take times <= t0
            t_before = t[t <= t0]

            # Only take times > t0
            t_after = t[t > t0]

            # Compute the lag linearly before t0
            l_before = np.zeros_like(t_before) # +c

            # Compute the lag quadratically after t0
            l_after = -abs(a)*(t_after - t0)**3 - abs(b)*(t_after - t0)**2

            c = 0

            lag_funct = np.concatenate((l_before, l_after))

            lag_funct = lag_funct - lag_funct[0]

            return lag_funct

        def lagPolyRes(params, t_time, l_data):
            """
            Residual function for the optimization.
            """

            return np.sum((l_data - lagPoly(t_time, *params))**2)

        # initial guess of deceleration decel equal to linear fit of velocity
        p0 = [np.mean(self.lag), 0, 0, np.mean(self.time_lag)]

        opt_res = minimize(lagPolyRes, p0, args=(np.array(self.time_lag), np.array(self.lag)), method='Nelder-Mead')

        # sample the fit for the velocity and acceleration
        a_t0, b_t0, c_t0, t0 = opt_res.x
        fitted_lag_t0 = lagPoly(self.time_lag, a_t0, b_t0, c_t0, t0)
        residuals_t0 = self.lag - fitted_lag_t0
        # avg_residual = np.mean(abs(residuals))
        rmsd_lag_polyn = np.sqrt(np.mean(residuals_t0**2))

        return rmsd_lag_polyn

    def fitLumNoise(self):
        ''' Define the SNR luminosity noise '''

        # Compute the SNR of the luminosity data
        shower_code = self.findIAUCode()
        # check if shower_code is None
        if shower_code is None:
            print("No IAU code found")
        else:
            print("Shower code:", shower_code)

        const = np.nan
        # if the last 3 letters of dir_pickle_files are DRA set const 8.0671
        if shower_code == 'DRA':
            const = 8.0671
        elif shower_code == 'CAP':
            const = 7.8009
        elif shower_code == 'ORI':
            const = 7.3346

        if np.isnan(const):
            # inverse polinomial fit
            velocities = np.array([20, 23, 66])*1000 # km/s
            offsets = np.array([8.0671, 7.8009, 7.3346]) # constant values

            log_velocities = np.log(velocities)
            log_offsets = np.log(offsets)

            b, log_a = np.polyfit(log_velocities, log_offsets, 1)
            a = np.exp(log_a)

            const = a*self.v_init**b

        apparent_mag = np.max(self.apparent_magnitudes)
        # find the index of the apparent magnitude in the list
        index = np.where(np.array(self.apparent_magnitudes) == apparent_mag)[0][0]

        lum_noise = self.luminosity[index]/10**((apparent_mag-const)/(-2.5))

        return lum_noise

    def fitLumNoiseScatter(self, edge_fraction=0.1, min_points=10):
        """ Estimate the luminosity noise from the scatter at the start and at the end of the light curve.

        The standard deviation of the luminosity in the first and last `edge_fraction` of the data are
        used as the lower and upper bounds of a flat prior on noise_lum (stored in self.noise_lum_bounds).
        If no noise was given in the prior file, self.noise_lum is set to their mean.
        Meant for USG/CNEOS light curves that record the background before and after the fireball.
        """
        lum = np.asarray(self.luminosity, dtype=float)
        lum = lum[np.isfinite(lum)]
        n_edge = min(max(min_points, int(edge_fraction*len(lum))), len(lum)//2)
        if n_edge < 2:
            print("WARNING: Not enough luminosity points to estimate the scatter noise.")
            return
        sigma_start = float(np.std(lum[:n_edge]))
        sigma_end = float(np.std(lum[-n_edge:]))
        low, high = min(sigma_start, sigma_end), max(sigma_start, sigma_end)
        # Avoid a degenerate flat prior when the two edges have almost the same scatter, use at least a factor 2 range
        if high < 2*low:
            center = np.sqrt(low*high)
            low, high = center/np.sqrt(2), center*np.sqrt(2)
        self.noise_lum_bounds = (low, high)
        print(f"Luminosity noise from start/end scatter: start {sigma_start:.4g} W, end {sigma_end:.4g} W -> flat prior [{low:.4g}, {high:.4g}] W")
        if np.isnan(self.noise_lum):
            self.noise_lum = np.mean([sigma_start, sigma_end])
            print('Assumed Noise in luminosity based on start/end scatter:', self.noise_lum)

    def _photometricMass(self, time_arr, mag_arr, v_avg, prior_file_path="", default_lum_eff=0.7):
        """ Compute the photometric mass, using lum_eff and lum_eff_type from the prior file if given, default_lum_eff [%] otherwise. """

        # # Calculate the radiated energy
        # radiated_energy = calcRadiatedEnergy(np.array(time_arr), np.array(mag_arr), P_0m=self.P_0m)
        lum_eff_type_val = None
        lum_eff_type_fixed = False
        luminous_efficiency = None
        if prior_file_path != "":

            with open(prior_file_path, 'r') as file:
                for line in file:
                    stripped = line.strip().split('#')[0]  # Remove comments
                    if not stripped or ',' not in stripped:
                        continue

                    parts = [p.strip() for p in stripped.split(',')]

                    if parts[0] == 'lum_eff_type':
                        try:
                            lum_eff_type_val = int(parts[1])
                            lum_eff_type_fixed = 'fix' in parts[2:]
                        except (IndexError, ValueError):
                            continue

                    elif parts[0] == 'lum_eff':
                        try:
                            val1 = float(parts[1])
                            val2 = None

                            # Try parse second value if it exists and isn't 'fix'
                            if len(parts) > 2:
                                second = parts[2].lower()
                                if second != 'fix':
                                    val2 = float(second)
                            is_fixed = 'fix' in parts[2:]

                            if is_fixed:
                                luminous_efficiency = val1
                            elif val2 is not None:
                                luminous_efficiency = np.mean([val1, val2])
                            else:
                                luminous_efficiency = val1  # fallback to first
                        except (IndexError, ValueError):
                            continue

            if not (lum_eff_type_val == 0 and lum_eff_type_fixed):
                luminous_efficiency = default_lum_eff  # fallback default

        else:
            luminous_efficiency = default_lum_eff

        print("NOTE: The mass was computing using a constant luminous efficiency",luminous_efficiency,"%")

        # Compute the photometric mass
        photom_mass = calcMass(np.array(time_arr), np.array(mag_arr), v_avg, tau=luminous_efficiency/100, P_0m=self.P_0m)

        # run in case we have a diffrent lum_eff_type than constant luminous efficiency to better estimate the correct mass range
        if lum_eff_type_val is not None and not (lum_eff_type_val == 0 and lum_eff_type_fixed):
            # Get the luminous efficiency
            tau_lum_eff_type = luminousEfficiency(lum_eff_type_val, luminous_efficiency, self.v_init, photom_mass)
            print("NOTE: Adjusting luminous efficiency for the given lum_eff_type new luminous efficiency =", tau_lum_eff_type)
            if tau_lum_eff_type <= 0:
                print("WARNING: Computed non-physical luminous efficiency. Using constant value instead.")
            else:
                # Recompute the photometric mass with the new luminous efficiency
                photom_mass = calcMass(np.array(time_arr), np.array(mag_arr), v_avg, tau=tau_lum_eff_type, P_0m=self.P_0m)

        return photom_mass

    def loadUSGData(self, prior_file_path="", fps_prior=np.nan, P_0m_prior=np.nan):
        """ Load a USG/CNEOS input .txt file (WMPL MetSim USG format).

        USG light curves only have luminosity (no lag/velocity data), the lag arrays are filled with
        placeholders and only 'lum' is flagged as available for the log-likelihood.
        By default P_0m comes from the file (P_0m_bolo, normally 3030 W), the fps from the frame time
        step, and the simulation dt is set to 0.04 s in setupDirAndRunDynesty. All can be overridden in the .prior file.
        """

        usg_file = self.file_name[0] if isinstance(self.file_name, list) else self.file_name
        print('Loading USG file:', usg_file)

        usg_data, traj = loadUSGInputFile(*os.path.split(usg_file))
        obs = traj.observations[0]
        const = Constants()

        self.is_usg = True
        self.P_0m = float(usg_data.P_0m_bolo) if np.isnan(P_0m_prior) else P_0m_prior

        # Sort by time, keep negative intensities (pure noise) as they are part of the measured scatter
        time_data = np.asarray(obs.time_data, dtype=float)
        sort_idx = np.argsort(time_data)
        time_data = time_data[sort_idx]
        height = np.asarray(obs.model_ht, dtype=float)[sort_idx]
        intensity = np.asarray(usg_data.usg_intensity_data, dtype=float)[:, 1][sort_idx]
        # same conversion used by wmpl for the magnitudes: M = -2.5 log10(I/248)
        luminosity = self.P_0m*intensity/248

        # Brown et al. (2002) median luminous efficiency: tau = 0.1212 Eo^0.115, Eo optical energy in kt TNT
        # (isotropic emission, Eo = 4pi int(I dt)), used by default if lum_eff is not in the .prior file
        optical_energy_kt = 4*np.pi*np.trapz(intensity, time_data)/4.185e12
        self.lum_eff_brown = 100*0.1212*optical_energy_kt**0.115
        print(f'USG optical energy: {optical_energy_kt:.4f} kt -> Brown et al. (2002) luminous efficiency: {self.lum_eff_brown:.2f} %')

        absolute_magnitudes = luminosityToAbsoluteMagnitude(luminosity, self.P_0m)
        visible = np.isfinite(absolute_magnitudes)
        # replace the non-positive points with the faintest magnitude so magnitude based tools do not break
        absolute_magnitudes = np.where(visible, absolute_magnitudes, np.nanmax(absolute_magnitudes))

        if np.isnan(fps_prior):
            self.fps_lum = float(np.round(1/np.median(np.diff(time_data))))
            print('Computed fps from the USG frame time:', self.fps_lum)
        else:
            self.fps_lum = fps_prior
        self.fps_lag = self.fps_lum

        self.v_init = float(traj.orbit.v_init)
        self.lum_files = [usg_file]
        self.lag_files = [usg_file]

        # luminosity data
        station = np.array([obs.station_id]*len(time_data))
        self.height_lum = height
        self.time_lum = time_data - time_data[0]
        self.luminosity = luminosity
        self.absolute_magnitudes = absolute_magnitudes
        self.apparent_magnitudes = absolute_magnitudes.copy()
        self.stations_lum = station

        # no dynamics measured: placeholders on the luminosity points, not used in the fit
        self.height_lag = height.copy()
        self.time_lag = self.time_lum.copy()
        self.lag = np.zeros_like(height)
        self.length = self.v_init*self.time_lag
        self.velocities = np.full_like(height, self.v_init)
        self.stations_lag = station.copy()

        # luminosity noise: flat prior between the scatter at the start and at the end of the data
        if self.lum_noise_method == "snr":
            print("WARNING: SNR luminosity noise is not available for USG data, use start/end scatter instead.")
        self.fitLumNoiseScatter()
        self.noise_mag = 0.1
        # lag is not fitted, keep a finite value for the code that uses it
        if np.isnan(self.noise_lag):
            self.noise_lag = 1.0
        self.noise_vel = self.noise_lag*np.sqrt(2)*self.fps_lag

        # atmosphere density and zenith angle
        dens_fit_ht_beg = 180000
        dens_fit_ht_end = max(traj.rend_ele - 5000, 14000)
        lat_mean = np.mean([traj.rbeg_lat, traj.rend_lat])
        lon_mean = meanAngle([traj.rbeg_lon, traj.rend_lon])
        self.dens_co = fitAtmPoly(lat_mean, lon_mean, dens_fit_ht_end, dens_fit_ht_beg, traj.jdt_ref)
        self.zenith_angle = zenithAngleAtSimulationBegin(const.h_init, traj.rbeg_ele, traj.orbit.zc, const.r_earth)

        # photometric mass only from the points clearly above the noise
        significant = visible & (luminosity > 3*np.nanmin(self.noise_lum_bounds)) if hasattr(self, 'noise_lum_bounds') else visible
        if np.sum(significant) < 2:
            significant = visible
        self.m_init = self._photometricMass(time_data[significant], absolute_magnitudes[significant], traj.orbit.v_avg, prior_file_path, default_lum_eff=self.lum_eff_brown)

    def findIAUCode(self):
        # check if self.file_name is a array or a string
        if not isinstance(self.file_name, str):
            # check if among the file_name there is one that contains _mir if so take it
            if any("_mir" in f for f in self.file_name):
                # take the first element of the array that contains _mir
                file_name_IAU = [f for f in self.file_name if "_mir" in f][0]
            else:
                # take the first element of the array
                file_name_IAU = self.file_name[0]
        else:
            file_name_IAU = self.file_name
        # Get the directory where self.file_name is stored
        file_dir = os.path.dirname(file_name_IAU)

        # Define the filenames to look for
        report_file = None
        for file_name in os.listdir(file_dir):
            if file_name.endswith("report.txt"):
                print("Found report.txt file to extract IAU code")
                report_file = file_name
                break
        if report_file is None:
            for file_name in os.listdir(file_dir):
                if file_name.endswith("report_sim.txt"):
                    print("Found report_sim.txt file to extract IAU code")
                    report_file = file_name
                    break

        # If no report file is found, return None
        if report_file is None:
            print("No report .txt file found in the directory")
            return None

        # Open and read the report file
        report_path = os.path.join(file_dir, report_file)
        with open(report_path, 'r', encoding='utf-8') as file:
            for line in file:
                match = re.search(r"IAU code =\s+(\S+)", line)
                if match:
                    return match.group(1)  # Extracted IAU code

        return None  # Return None if no match is found

    def _photometricAdjustment(self,unique_stations,peak_abs_mag_CAMO):

        print("NOTE: Applying photometric adjustment to mach the luminosity of the two stations")

        # Find indices of each station in self.stations_lum
        station_0_indices = np.where(self.stations_lum == unique_stations[0])[0]
        station_1_indices = np.where(self.stations_lum == unique_stations[1])[0]

        # Extract corresponding time arrays
        time_0 = self.time_lum[station_0_indices]
        time_1 = self.time_lum[station_1_indices]

        # Define a common time grid (union of both time arrays, sorted)
        common_time = np.linspace(max(time_0.min(), time_1.min()), min(time_0.max(), time_1.max()), num=100)

        # Interpolate absolute magnitudes onto the common time grid
        absolute_magnitudes_0 = np.interp(common_time, time_0, self.absolute_magnitudes[station_0_indices])
        absolute_magnitudes_1 = np.interp(common_time, time_1, self.absolute_magnitudes[station_1_indices])

        # Compute the mean
        avg_mag_0 = np.mean(absolute_magnitudes_0)
        avg_mag_1 = np.mean(absolute_magnitudes_1)
        # take the 4 smallest values from the absolute_magnitudes_0 and absolute_magnitudes_1
        small4_0 = np.mean(np.sort(absolute_magnitudes_0)[:4])
        small4_1 = np.mean(np.sort(absolute_magnitudes_1)[:4])
        # Compute the average difference between the two stations
        avg_diff = np.sqrt(np.mean((absolute_magnitudes_0 - absolute_magnitudes_1) ** 2))

        if peak_abs_mag_CAMO is not None:
            diff_0 = np.abs(peak_abs_mag_CAMO - small4_0)
            diff_1 = np.abs(peak_abs_mag_CAMO - small4_1)
            if diff_0 < diff_1 and avg_mag_0 < avg_mag_1:
                self.absolute_magnitudes[station_1_indices] -= avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))
            elif diff_0 < diff_1 and avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_1_indices] += avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))
            elif diff_0 > diff_1 and avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_0_indices] -= avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
            elif diff_0 > diff_1 and avg_mag_0 < avg_mag_1:
                self.absolute_magnitudes[station_0_indices] += avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
        else:
            # Apply correction to station_0's absolute magnitudes
            if avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_0_indices] -= avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
            else:
                self.absolute_magnitudes[station_1_indices] -= avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))



    def loadJSONData(self, use_all_cameras):

        '''
        dict_keys(['const', 'frag_main', 'time_arr', 'luminosity_arr', 'luminosity_main_arr', 'luminosity_eroded_arr',
        'electron_density_total_arr', 'tau_total_arr', 'tau_main_arr', 'tau_eroded_arr', 'brightest_height_arr',
        'brightest_length_arr', 'brightest_vel_arr', 'leading_frag_height_arr', 'leading_frag_length_arr',
        'leading_frag_vel_arr', 'leading_frag_dyn_press_arr', 'mass_total_active_arr', 'main_mass_arr',
        'main_height_arr', 'main_length_arr', 'main_vel_arr', 'main_dyn_press_arr', 'abs_magnitude',
        'abs_magnitude_main', 'abs_magnitude_eroded', 'wake_results', 'wake_max_lum'])

        in const

        dict_keys(['dt', 'total_time', 'n_active', 'm_kill', 'v_kill', 'h_kill', 'len_kill', 'h_init', 'P_0m',
        'dens_co', 'r_earth', 'total_fragments', 'wake_psf', 'wake_extension', 'rho', 'm_init', 'v_init',
        'shape_factor', 'sigma', 'zenith_angle', 'gamma', 'rho_grain', 'lum_eff_type', 'lum_eff', 'mu',
        'erosion_on', 'erosion_bins_per_10mass', 'erosion_height_start', 'erosion_coeff', 'erosion_height_change',
        'erosion_coeff_change', 'erosion_rho_change', 'erosion_sigma_change', 'erosion_mass_index', 'erosion_mass_min',
        'erosion_mass_max', 'disruption_on', 'compressive_strength', 'disruption_height', 'disruption_erosion_coeff',
        'disruption_mass_index', 'disruption_mass_min_ratio', 'disruption_mass_max_ratio', 'disruption_mass_grain_ratio',
        'fragmentation_on', 'fragmentation_show_individual_lcs', 'fragmentation_entries', 'fragmentation_file_name',
        'electron_density_meas_ht', 'electron_density_meas_q', 'erosion_beg_vel', 'erosion_beg_mass', 'erosion_beg_dyn_press',
        'mass_at_erosion_change', 'energy_per_cs_before_erosion', 'energy_per_mass_before_erosion', 'main_mass_exhaustion_ht', 'main_bottom_ht'])
        '''

        print(f"Loading json file: {self.file_name}")

        base_name_atm = os.path.splitext(os.path.basename(self.file_name))[0]
        out_folder = os.path.dirname(self.file_name)

        # Read the JSON file
        with open(self.file_name, 'r') as f:
            data_dict = json.load(f)

        # check if data_dict has the key time_lag
        if 'time_lag' in data_dict.keys():

            # Convert lists back to numpy arrays where necessary
            def restoreData(obj):
                if isinstance(obj, dict):
                    return {k: restoreData(v) for k, v in obj.items()}

                elif isinstance(obj, list):
                    # If all items are numeric, convert to np.array of floats
                    if all(isinstance(i, (int, float)) for i in obj):
                        return np.array(obj)

                    # If all items are strings, convert to np.array of strings
                    if all(isinstance(i, str) for i in obj):
                        return np.array(obj, dtype=str)

                    # Otherwise, recurse in case it's a nested list
                    return [restoreData(v) for v in obj]

                else:
                    return obj

            restored_dict = restoreData(data_dict)
            self.__dict__.update(restored_dict)

            # check if self.fps exist for old version of the code
            if 'fps' in restored_dict.keys():
                if restored_dict['fps'] == 32:
                    self.fps_lum = 32
                    self.fps_lag = 32
                else:
                    self.fps_lum = 32
                    self.fps_lag = 80

            if self.noise_wake is not np.nan:
                # check if in out_folder there is a file that have wake_data_ in their name
                if not any(f.startswith(f"wake_data") for f in os.listdir(out_folder)):
                    print("Genenerating noisy wake data...")
                    self.loadJSONwake(const,base_name_atm,out_folder)

        else:

            # Load the constants
            const, _ = loadConstants(self.file_name)
            const.dens_co = np.array(const.dens_co)

            # const_nominal.P_0m = 935

            # const.disruption_on = False

            const.lum_eff_type = 5

            if const.v_init < 30000:
                print('v_init < 30000 use 0.01 dt')
                const.dt = 0.01
                # const_nominal.erosion_bins_per_10mass = 5
            else:
                print('v_init > 30000 use 0.005 dt')
                const.dt = 0.005
                # const_nominal.erosion_bins_per_10mass = 10

            # Run the simulation
            frag_main, results_list, wake_results = runSimulation(const, compute_wake=False )
            simulation_MetSim_object = SimulationResults(const, frag_main, results_list, wake_results)

            # Store results in the object
            self.__dict__.update(simulation_MetSim_object.__dict__)

            # self.noise_lum = 2.5
            if np.isnan(self.noise_lum):
                self.noise_lum = 2.5
                print('Assumed default Noise in luminosity:',self.noise_lum)
            self.noise_mag = 0.1

            self.P_0m = self.const.P_0m
            self.fps_lum = 32

            if 1/self.fps_lum > self.const.dt:

                # integration time step lumionosity
                self.luminosity_arr, self.abs_magnitude = integrateLuminosity(self.time_arr, self.time_arr,
                    self.luminosity_arr, self.const.dt, self.fps_lum, self.P_0m)

            # add a gausian noise to the luminosity of 2.5
            lum_obs_data = self.luminosity_arr + np.random.normal(loc=0, scale=self.noise_lum, size=len(self.luminosity_arr))

            # Identify indices where lum_obs_data > 0
            positive_indices = np.where(lum_obs_data > 0)[0]  # Get only valid indices

            # If no positive values exist, return empty list
            if len(positive_indices) == 0:
                indices_visible = []
                return
            else:
                # Find differences between consecutive indices
                diff = np.diff(positive_indices)

                # Identify breaks (where difference is more than 1)
                breaks = np.where(diff > 1)[0]

                # Split the indices into uninterrupted sequences
                sequences = np.split(positive_indices, breaks + 1)

                # Find the longest sequence
                indices_visible = max(sequences, key=len)

            # Store the constants
            self.v_init = self.const.v_init
            self.zenith_angle = self.const.zenith_angle
            self.m_init = self.const.m_init

            self.dens_co = np.array(self.const.dens_co)

            # Compute absolute magnitudes
            absolute_magnitudes_check = -2.5*np.log10(lum_obs_data/self.P_0m)

            # Check if absolute_magnitudes_check exceeds 8
            if len(indices_visible) > 0:
                mask = absolute_magnitudes_check[indices_visible] > 8  # Only check relevant indices
                if np.any(mask):
                    print('Found values below 8 absolute magnitudes:', absolute_magnitudes_check[indices_visible][mask])

                    # Remove invalid indices
                    indices_visible = indices_visible[~mask]

                    # If gaps exist, extract longest continuous segment
                    indices_visible = np.sort(indices_visible)
                    diff = np.diff(indices_visible)
                    breaks = np.where(diff > 1)[0]
                    sequences = np.split(indices_visible, breaks + 1)
                    indices_visible = max(sequences, key=len) if sequences else []

            # extra filter that ensures no NaNs remain in the height array:
            finite_mask = np.isfinite(self.leading_frag_height_arr[indices_visible])
            indices_visible = indices_visible[finite_mask]

            # Select time, magnitude, height, and length above the visibility limit
            time_visible = self.time_arr[indices_visible]
            # the rest of the arrays are the same length as time_arr
            lum_visible = lum_obs_data[indices_visible]
            ht_visible   = self.leading_frag_height_arr[indices_visible]
            len_visible  = self.leading_frag_length_arr[indices_visible]
            vel_visible  = self.leading_frag_vel_arr[indices_visible]

            mag_visible  = self.abs_magnitude[indices_visible]
            maglim=8
            # check that all are below 8 mag_visible
            if np.any(mag_visible > maglim):
                print('Found values below',maglim,'absolute magnitudes:', mag_visible[mag_visible > maglim])
                # delete any values above 8 absolute_magnitudes and delete the corresponding values in the other arrays
                time_visible = time_visible[mag_visible < maglim]
                lum_visible = lum_visible[mag_visible < maglim]
                ht_visible = ht_visible[mag_visible < maglim]
                len_visible = len_visible[mag_visible < maglim]
                vel_visible = vel_visible[mag_visible < maglim]

            # Resample the time to the system FPS
            lum_interpol = scipy.interpolate.CubicSpline(time_visible, lum_visible)
            ht_interpol  = scipy.interpolate.CubicSpline(time_visible, ht_visible)
            len_interpol = scipy.interpolate.CubicSpline(time_visible, len_visible)
            vel_interpol = scipy.interpolate.CubicSpline(time_visible, vel_visible)

            fps_lum = 32
            if use_all_cameras == False:
                self.stations = ['01G','02G','01T','02T']
                self.fps_lag = 80
                # self.noise_lag = 5
                if np.isnan(self.noise_lag):
                    self.noise_lag = 5
                self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)
                # multiply by a number between 0.6 and 0.4 for the time to track for CAMO
                time_to_track = (time_visible[-1]-time_visible[0])*np.random.uniform(0.3,0.6)
                time_sampled_lag, stations_array_lag = self.mimicCameraFPS(time_visible, time_to_track,
                    self.fps_lag, self.stations[2], self.stations[3])
                time_sampled_lum, stations_array_lum = self.mimicCameraFPS(time_visible, 0, fps_lum,
                    self.stations[0], self.stations[1])
            else:
                self.stations = ['01F','02F']
                self.fps_lag = 32
                # self.noise_lag = 40
                if np.isnan(self.noise_lag):
                    self.noise_lag = 40
                self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)
                time_to_track = 0
                time_sampled_lag, stations_array_lag = self.mimicCameraFPS(time_visible, time_to_track,
                    self.fps_lag, self.stations[0], self.stations[1])
                time_sampled_lum, stations_array_lum = time_sampled_lag, stations_array_lag

            # Create new mag, height and length arrays at FPS frequency
            self.stations_lum = stations_array_lum
            self.time_lum = time_sampled_lum - time_sampled_lum[0]
            self.height_lum = ht_interpol(time_sampled_lum)
            self.luminosity = lum_interpol(time_sampled_lum) # after the integration
            self.absolute_magnitudes = -2.5*np.log10(self.luminosity/self.P_0m) # P_0m*(10 ** (obs.absolute_magnitudes/(-2.5)))

            # mag_sampled = mag_interpol(time_sampled_lum)
            self.stations_lag = stations_array_lag
            self.height_lag = ht_interpol(time_sampled_lag)
            self.time_lag = time_sampled_lag - time_sampled_lag[0]

            # Find the index closest to the first height without NaNs
            index = np.argmin(np.abs(self.leading_frag_height_arr[~np.isnan(self.leading_frag_height_arr)]
                                      - self.height_lag[0]))

            # Compute the theoretical lag (without noise)
            lag_no_noise = (self.leading_frag_length_arr - self.leading_frag_length_arr[index]) - \
                           (self.v_init*(self.time_arr - self.time_arr[index]))
            lag_no_noise -= lag_no_noise[index]

            # Interpolate to align with observed height_lag
            self.lag = np.interp(self.height_lag, np.flip(self.leading_frag_height_arr), np.flip(lag_no_noise)) + np.random.normal(loc=0, scale=self.noise_lag, size=len(time_sampled_lag))

            self.length = len_interpol(time_sampled_lag)
            self.length = self.length - self.length[0]
            self.length = self.length + np.random.normal(loc=0, scale=self.noise_lag, size=len(time_sampled_lag))

            # velocity noise
            self.velocities = vel_interpol(time_sampled_lag) + np.random.normal(loc=0, scale=self.noise_vel, size=len(time_sampled_lag))

            # Make const behave like a dict
            if hasattr(self, 'const'):
                self.const = self.const.__dict__

            self.new_json_file_save = self._saveJSONData()

            if self.noise_wake is not np.nan:
                print("Genenerating noisy wake data...")
                self.loadJSONwake(const,base_name_atm,out_folder)


    def loadJSONwake(self,const,base_name_atm,out_folder):

        # Run the simulation
        frag_main, results_list, wake_results = runSimulation(const, compute_wake=True)
        simulation_MetSim_object_wake = SimulationResults(const, frag_main, results_list, wake_results)

        wake_res_indx_ref = []
        for altitude in self.height_lag:
            idx = np.nanargmin(np.abs(altitude - simulation_MetSim_object_wake.brightest_height_arr))
            wake_res_indx_ref.append(idx)

        wake_results = [simulation_MetSim_object_wake.wake_results[idx] for idx in wake_res_indx_ref]

        # actual station names, if available
        stations_each_wake=self.stations_lag
        station_name_to_id={"01T": 1, "02T": 2}  # replace if needed
        theta_profiles=None
        phi_profiles=None
        state_vect_dist_profiles=None
        amp_profiles=None
        r_profiles=None
        b_profiles=None
        c_profiles=None
        start_frame=32

        def _safeGet( arr, i, default=None):
            """Safely get arr[i], returning default if arr is None or too short."""
            if arr is None:
                return default
            try:
                return arr[i]
            except (IndexError, TypeError):
                return default


        def _alternateStationIDs(n_frames, start_with=1):
            """Return alternating station ids like 1,2,1,2,..."""
            out = []
            current = start_with
            for _ in range(n_frames):
                out.append(current)
                current = 2 if current == 1 else 1
            return out

        n_frames = len(wake_results)

        # If no station information is given, alternate 1 and 2
        if stations_each_wake is None:
            site_ids = _alternateStationIDs(n_frames)
        else:
            site_ids = []
            for i, st in enumerate(stations_each_wake):
                if isinstance(st, (int, np.integer)):
                    site_ids.append(int(st))
                elif station_name_to_id is not None:
                    site_ids.append(station_name_to_id.get(st, 1 if i % 2 == 0 else 2))
                else:
                    # fallback: alternate if names are not mapped
                    site_ids.append(1 if i % 2 == 0 else 2)

        wake_containers = []
        # enumarate fro the last to the first
        for frame_idx, wake_res in enumerate(wake_results):

            # These define the number of wake points for this frame
            intens_sum_arr = np.asarray(wake_res.wake_luminosity_profile, dtype=float)
            length_array = np.asarray(wake_res.length_array, dtype=float)*(-1)  # convert to positive lengths if needed

            # multiply by 30000 and add the self.noise_wake as a gaussian noise to the intens_sum_arr
            intens_sum_arr = intens_sum_arr*3000 + np.random.normal(loc=0, scale=self.noise_wake*2, size=len(intens_sum_arr))
            # intens_sum_arr = intens_sum_arr + np.random.normal(loc=0, scale=self.noise_wake*2, size=len(intens_sum_arr))

            # Same height for all points in this frame
            ht_frame = self.height_lag[frame_idx] if frame_idx < len(self.height_lag) else None

            # Optional arrays
            th_arr = theta_profiles[frame_idx] if theta_profiles is not None else None
            phi_arr = phi_profiles[frame_idx] if phi_profiles is not None else None
            svd_arr = state_vect_dist_profiles[frame_idx] if state_vect_dist_profiles is not None else None
            r_arr = r_profiles[frame_idx] if r_profiles is not None else None
            b_arr = b_profiles[frame_idx] if b_profiles is not None else None
            c_arr = c_profiles[frame_idx] if c_profiles is not None else None
            amp_arr = amp_profiles[frame_idx] if amp_profiles is not None else None

            # # Optional amplitude
            # amp_arr = (
            #     np.asarray(amp_profiles[frame_idx], dtype=float)
            #     if amp_profiles is not None
            #     else np.maximum(intens_sum_arr, 0.0)
            # )

            points = []

            for j in range(len(length_array)):
                if intens_sum_arr[j] > 1 and j%3 == 0:  # Only include points with significant luminosity and at intervals to reduce data size
                    point = {
                        "n": j-start_frame,
                        "th": None if th_arr is None else float(_safeGet(th_arr, j)),
                        "phi": None if phi_arr is None else float(_safeGet(phi_arr, j)),
                        "intens_sum": float(intens_sum_arr[j]),
                        "amp": float(_safeGet(amp_arr, j, 0.0)),
                        "r": float(_safeGet(r_arr, j, 0.0)) if _safeGet(r_arr, j) is not None else 0.0,
                        "b": None if b_arr is None else (
                            None if _safeGet(b_arr, j) is None else float(_safeGet(b_arr, j))
                        ),
                        "c": None if c_arr is None else (
                            None if _safeGet(c_arr, j) is None else float(_safeGet(c_arr, j))
                        ),
                        "state_vect_dist": None if svd_arr is None else float(_safeGet(svd_arr, j)),
                        "ht": None if ht_frame is None else float(ht_frame),
                        "leading_frag_length": float(length_array[j]),
                    }
                    points.append(point)
            # put the points in the inverse order so that the first point is the closest to the leading fragment
            points = points[::-1]
            wake_containers.append({
                "site_id": int(site_ids[frame_idx]),
                "frame_n": int(start_frame + frame_idx),
                "points": points,
            })

        wake_container_data = {"wake_containers": wake_containers}

        output_data = {
            "metadata": {
                "event": self.file_name
            },
            "wake_containers": wake_container_data["wake_containers"]
        }

        with open(os.path.join(out_folder,f"wake_data_{base_name_atm}.json".format(base_name=base_name_atm)), "w") as f:
            json.dump(output_data, f, indent=4)



    def mimicCameraFPS(self, time_visible, time_to_track, fps, station1, station2):
        """ Mimic the camera FPS by sampling the time array.

        Arguments:
            time_visible: [ndarray] Array of time steps where the meteor is visible.
            time_to_track: [float] Duration of tracking time to skip at start (simulating tracking delay).
            fps: [float] Frames per second of the camera.
            station1: [str] Name of the first station.
            station2: [str] Name of the second station.

        Return:
            time_sampled: [ndarray] Array of time steps sampled at the camera FPS.
            stations: [ndarray] Array of station names corresponding to `time_sampled`.

        """

        # Sample the time according to the FPS from one camera
        time_sampled_cam1 = np.arange(np.min(time_visible)+time_to_track, np.max(time_visible), 1.0/fps)

        # Simulate sampling of the data from a second camera, with a random phase shift
        time_sampled_cam2 = time_sampled_cam1 + np.random.uniform(-1.0/fps, 1.0/fps)

        # Ensure second camera does not start before time_visible[0]
        time_sampled_cam2 = time_sampled_cam2[time_sampled_cam2 >= np.min(time_visible)]

        # The second camera will only capture 50 - 100% of the data, simulate this
        cam2_portion = np.random.uniform(0.5, 1.0)
        cam2_start = np.random.uniform(0, 1.0 - cam2_portion)
        cam2_start_index = int(cam2_start*len(time_sampled_cam2))
        cam2_end_index = int((cam2_start + cam2_portion)*len(time_sampled_cam2))

        # Cut the cam2 time to the portion of the data it will capture
        time_sampled_cam2 = time_sampled_cam2[cam2_start_index:cam2_end_index]

        # Cut the time array to the length of the visible data
        time_sampled_cam2 = time_sampled_cam2[(time_sampled_cam2 >= np.min(time_visible))
                                            & (time_sampled_cam2 <= np.max(time_visible))]

        # Combine the two camera time arrays
        time_sampled = np.sort(np.concatenate([time_sampled_cam1, time_sampled_cam2]))

        # # find the index of the time_sampled_cam1 in time_sampled
        # index_cam1 = np.searchsorted(time_sampled,time_sampled_cam1)
        # find the index of the time_sampled_cam2 in time_sampled
        index_cam2 = np.searchsorted(time_sampled,time_sampled_cam2)
        # create a array with self.station[-1] for the length of time_sampled
        stations = np.array([station1]*len(time_sampled))
        # replace the values of the index_cam1 with self.stations[0]
        stations[index_cam2] = station2

        return time_sampled,stations


    def _saveJSONData(self):
        """Save the object to a JSON file."""

        # Deep copy to avoid modifying the original object
        json_self_save = copy.deepcopy(self)

        # Convert all numpy arrays in `self2` to lists
        def convertToSerializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convertToSerializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convertToSerializable(v) for v in obj]
            elif hasattr(obj, '__dict__'):  # Convert objects with __dict__
                return convertToSerializable(obj.__dict__)
            else:
                return obj  # Leave as is if it's already serializable

        serializable_dict = convertToSerializable(json_self_save.__dict__)

        # Define file path for saving
        json_file_save = os.path.splitext(self.file_name)[0] + "_with_noise.json"
        # check if the file exists if so give a _1, _2, _3, etc. at the end of the file name
        i_json = 1
        if os.path.exists(json_file_save):
            while os.path.exists(json_file_save):
                json_file_save = os.path.splitext(self.file_name)[0] + f"_{i_json}_with_noise.json"
                i_json += 1

        # update the file name
        self.file_name = json_file_save

        # Write to JSON file
        with open(json_file_save, 'w') as f:
            json.dump(serializable_dict, f, indent=4)

        print("Saved fit parameters with noise to:", json_file_save)

        return json_file_save



###############################################################################
# find dynestyfile and priors
###############################################################################

FIT_DATA_TERMS = ("lum", "lag", "wake")
FIT_DATA_NOISE = {"lum": "noise_lum", "lag": "noise_lag", "wake": "noise_wake"}


def resolveFitData(fit_data, obs_data, wake_data=None, use_wake_data=True):
    """ Select the data terms used in the log-likelihood.

    Arguments:
        fit_data: [str or list] 'auto' to use all the data available (lum, lag and wake if present and
            use_wake_data), or a list/comma separated string of terms e.g. ['lum','lag'], 'lum', ['wake'].
            An explicit list overrides use_wake_data (-NoWake).
        obs_data: [ObservationData] Observation object.

    Keyword arguments:
        wake_data: [list] Wake containers or None.
        use_wake_data: [bool] False to drop the wake in 'auto' mode (-NoWake).

    Return:
        terms: [list] Terms used in the log-likelihood.
        unused_noise: [list] Noise parameters not to sample: the ones of terms with no data or explicitly excluded.
    """
    available = []
    if np.any(np.isfinite(np.asarray(getattr(obs_data, "luminosity", []), dtype=float))):
        available.append("lum")
    if getattr(obs_data, "has_lag", True) and len(getattr(obs_data, "lag", [])) > 0:
        available.append("lag")
    if wake_data is not None:
        available.append("wake")

    if isinstance(fit_data, str):
        fit_data = [t for t in re.split(r"[\s,;]+", fit_data.strip("[]() ").replace("'", "").replace('"', "").lower()) if t]
    else:
        fit_data = [str(t).strip().lower() for t in fit_data]

    explicit = fit_data != ["auto"]
    if explicit:
        unknown = [t for t in fit_data if t not in FIT_DATA_TERMS]
        if unknown:
            raise ValueError(f"Unknown fit data {unknown}, use 'auto' or any of {list(FIT_DATA_TERMS)}")
        missing = [t for t in fit_data if t not in available]
        if missing:
            print(f"WARNING: requested fit data {missing} not available for this event (available: {available})")
        terms = [t for t in FIT_DATA_TERMS if t in fit_data and t in available]
    else:
        terms = [t for t in available if t != "wake" or use_wake_data]

    if not terms:
        raise ValueError(f"No data left to fit (requested {fit_data}, available {available})")
    print("Data used in the log-likelihood:", terms)

    # -NoWake alone keeps sampling noise_wake (as before) so older runs can still be resumed/plotted
    unused_noise = [FIT_DATA_NOISE[t] for t in FIT_DATA_TERMS if t not in terms and (explicit or t not in available)]
    return terms, unused_noise


def setupDirAndRunDynesty(input_dir, output_dir='', prior='', resume=True, use_all_cameras=True,
    only_plot=True, cores=None, pool_MPI=None, pick_position=0, extraprior_file='', save_backup=True,
    use_wake_data=True, noise_wake_limit=-100, region_method="threshold", priorFile_to_update_with_posteriors="",
    print_progress=True, sampler=None, n_live=None, fit_data="auto", lum_noise_method="auto", force_wake=False,
    normalize_logl=False, camera_file="", metsim_json=""):
    """ Create the output folder if it doesn't exist and run the Dynesty simulation.

    Arguments:
        input_dir: [str or list] Input directory path(s) or file path(s) containing observations.

    Keyword arguments:
        output_dir: [str] Path to the output directory. Empty string by default.
        prior: [str] Path to the prior file. Empty string by default.
        resume: [bool] Flag to resume a previous run. True by default.
        use_all_cameras: [bool] Flag to use all cameras. True by default.
        only_plot: [bool] Flag to only generate plots and skip the Dynesty run. True by default.
        cores: [int] Number of CPU cores to use. None by default (uses all available).
        pool_MPI: [object] MPI pool object for parallel execution. None by default.
        pick_position: [float] Pick position in the meteor frame, from 0 (leading edge) to 1 (trailing edge),
            0.5 for the centroid. 0 by default.
        extraprior_file: [str] Path to an extra prior file. Empty string by default.
        save_backup: [bool] Flag to save a backup of the results. True by default.
        sampler: [str] Nested sampling backend, 'dynesty' or 'nautilus'. None (default) uses the sampler of the
            results file already present (.dynesty or _nautilus.h5), dynesty if there is none.
        n_live: [int] Number of live points. None uses the sampler default (dynesty 500, nautilus 2000).
        fit_data: [str or list] Data used in the log-likelihood, 'auto' or a list of 'lum', 'lag', 'wake'
            (see resolveFitData). Overrides use_wake_data. 'auto' by default.
        lum_noise_method: [str] 'auto', 'snr' or 'scatter', how to estimate noise_lum (see ObservationData).
        force_wake: [bool] Compute the wake heights from the main trajectory pickle, mapping the wid site IDs
            (e.g. 1) to the stations at the same site (e.g. 01T), so no extra pickle with the wid site IDs is needed. False by default.
        normalize_logl: [bool] Weight the lum, lag and wake log-likelihood terms by their number of points so
            each data type has the same weight (see logLNormalizedWeights). False by default.
        camera_file: [str] Path to a .camera file or a folder with one (see readCameraFile). Empty (default)
            uses the first .camera file in the observation folder if present, otherwise picks the cameras as before.
        metsim_json: [str] Path to a MetSim fit .json. If given a .prior (and .extraprior) centered on its values
            is generated next to it (see generatePriorsFromMetSimJSON), using prior and extraprior_file as
            templates, and used for the run. Empty string by default.

    Return:
        None

    """

    if metsim_json:
        prior, extraprior_file = generatePriorsFromMetSimJSON(metsim_json, template_prior=prior,
                                                              template_extraprior=extraprior_file)
        if not input_dir:
            print("No input data given, only generated the prior files from the MetSim json.")
            return

    if sampler is not None and sampler not in SAMPLER_FILE_EXT:
        raise ValueError(f"Unknown sampler '{sampler}', choose one of {list(SAMPLER_FILE_EXT)}.")
    if sampler == "dynesty" and not DYNESTY_FOUND:
        print("Dynesty package not found. Install dynesty or run with sampler='nautilus'.")
        return
    if sampler == "nautilus" and not NAUTILUS_FOUND:
        print("Nautilus package not found. Install nautilus-sampler or run with sampler='dynesty'.")
        return
    print(f"Nested sampler: {sampler or 'auto (existing results file, dynesty if none)'}")

    # initlize cml_args
    class cml_args:
        pass

    # The default value is [5] meters, which is based on the wmpl version used to run the simulation.
    # If the wmpl version used to run the simulation is different, this value may need to be adjusted to 5.
    wake_psf = [5]
    try:
        constjson_test = Constants()
        constjson_test.__dict__['wake_psf'] = wake_psf
        constjson_test.__dict__['disruption_on'] = False
        _, _, _ = runSimulation(constjson_test, compute_wake=use_wake_data)
    except Exception as e:
        print(f"This is an old version of wmpl ({e}), wake runs might take longer!")
        wake_psf = 5

    if noise_wake_limit > 0:
        print(f"wake data below -{noise_wake_limit} luminosity will be considered noise and not used in the dynesty fit")
        noise_wake_limit = -abs(noise_wake_limit)


    cml_args.input_dir = input_dir
    cml_args.output_dir = output_dir
    cml_args.prior = prior
    cml_args.use_all_cameras = use_all_cameras
    cml_args.resume = resume
    cml_args.only_plot = only_plot
    cml_args.cores = cores
    cml_args.extraprior_file = extraprior_file

    # If no core count given, use all
    if cml_args.cores is None:
        slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK')
        if slurm_cpus is not None:
            cml_args.cores = int(slurm_cpus)
        else:
            cml_args.cores = multiprocessing.cpu_count()

    # If user specified a non-empty prior but the file doesn't exist, exit
    if cml_args.prior != "" and not os.path.isfile(cml_args.prior):
        print(f"File {cml_args.prior} not found.")
        print("Specify a valid .prior path or leave it empty.")
        sys.exit()

    # Handle comma-separated input paths
    if ',' in cml_args.input_dir:
        cml_args.input_dir = cml_args.input_dir.split(',')
        print('Number of input directories/files:', len(cml_args.input_dir))
    else:
        cml_args.input_dir = [cml_args.input_dir]

    # Process each input path
    for input_dirfile in cml_args.input_dir:
        print(f"Processing {input_dirfile} look for all files...")

        # Use the class to find .dynesty, load prior, and decide output folders
        finder = autoSetupDynestyFiles(
            input_dir_or_file=input_dirfile,
            prior_file=cml_args.prior,
            resume=cml_args.resume,
            output_dir=cml_args.output_dir,
            use_all_cameras=cml_args.use_all_cameras,
            pick_position=pick_position,
            extraprior_file=cml_args.extraprior_file,
            noise_wake_limit=noise_wake_limit,
            region_method=region_method,   # ADDED
            force_wake=force_wake,
            sampler=sampler,
            lum_noise_method=lum_noise_method,
            camera_file=camera_file
        )

        # check if finder is empty
        if not finder.base_names:
            print("No files found in the input directory.")
            continue

        # Each discovered or created .dynesty is in input_folder_file
        # with its matching prior info
        for i, (base_name, dynesty_info, prior_path, out_folder, report_txt) in enumerate(zip(
            finder.base_names,
            finder.input_folder_file,
            finder.priors,
            finder.output_folders,
            finder.report_txt)):

            dynesty_file, pickle_file, bounds, flags_dict, fixed_values = dynesty_info
            # sampler not given: use the one of the results file found (dynesty for a new run)
            event_sampler = sampler or samplerFromFile(dynesty_file)
            if sampler is None:
                print(f"Nested sampler for {base_name}: {event_sampler} ({os.path.basename(dynesty_file)})")
                if not (DYNESTY_FOUND if event_sampler == "dynesty" else NAUTILUS_FOUND):
                    print(f"{event_sampler} package not found, cannot use {dynesty_file}. Skipping {base_name}.")
                    continue
            obs_data = finder.obsInstance(base_name)
            obs_data.file_name = pickle_file # update teh file name in the observation data object
            wake_data = finder.wakeInstance(base_name)
            # pick the data used in the log-likelihood (lum, lag, wake), --fit_data overrides -NoWake
            obs_data.fit_data, unused_noise = resolveFitData(fit_data, obs_data, wake_data, use_wake_data)
            for noise_name in unused_noise:
                if noise_name in flags_dict:
                    print(f"Not sampling {noise_name}, its data is not used in the log-likelihood")
                    bounds = [b for b, key in zip(bounds, flags_dict) if key != noise_name]
                    flags_dict.pop(noise_name)
            if "wake" not in obs_data.fit_data:
                wake_data = None
            # log-likelihood terms normalized by their number of points (carried by obs_data to the workers)
            obs_data.normalize_logl = bool(normalize_logl)
            if obs_data.normalize_logl:
                print("Log-likelihood terms", obs_data.fit_data, "normalized by their number of points (-normLogL)")
            # the .camera file gives the P_0m of the data, a P_0m fixed in the prior would only change the simulated magnitudes
            if getattr(obs_data, "camera_file", "") and 'P_0m' in fixed_values and fixed_values['P_0m'] != obs_data.P_0m:
                print(f"NOTE: P_0m fixed in the prior ({fixed_values['P_0m']} W) replaced by the one of the .camera file ({obs_data.P_0m} W)")
                fixed_values['P_0m'] = obs_data.P_0m

            # update the log file with the error join out_folder,"log_"+base_name+".txt"
            log_file_path = os.path.join(out_folder, f"log_{base_name}.txt")

            dynesty_file, bounds, flags_dict, fixed_values, prior_path = setupDynestyOutputDir(out_folder, obs_data, bounds, flags_dict, fixed_values, pickle_file, dynesty_file, prior_path, base_name, log_file_path, report_txt, wake_data, noise_wake_limit, region_method, priorFile_to_update_with_posteriors)

            ### set up obs_data const values to run same simultaions in run_simulation #################

            # if the real_event has an initial velocity lower than 30000 set "dt": 0.005 to "dt": 0.01
            if getattr(obs_data, "is_usg", False):
                # USG fireballs: coarser time step (as in the USG MetSim fits)
                obs_data.dt = 0.04
            elif obs_data.v_init < 30000:
                obs_data.dt = 0.01
                # const_nominal.erosion_bins_per_10mass = 5
            else:
                obs_data.dt = 0.005
                # const_nominal.erosion_bins_per_10mass = 10
            # a dt fixed in the .prior file has priority
            if 'dt' in fixed_values:
                obs_data.dt = fixed_values['dt']

            # USG fireballs: coarser erosion mass bins (as in the USG MetSim fits), otherwise the MetSim default
            if getattr(obs_data, "is_usg", False):
                obs_data.erosion_bins_per_10mass = 2
            else:
                obs_data.erosion_bins_per_10mass = Constants().erosion_bins_per_10mass
            # a erosion_bins_per_10mass fixed in the .prior file has priority
            if 'erosion_bins_per_10mass' in fixed_values:
                obs_data.erosion_bins_per_10mass = fixed_values['erosion_bins_per_10mass']

            obs_data.disruption_on = False

            obs_data.lum_eff_type = 5
            # a lum_eff_type fixed in the .prior file (or the USG Brown et al. 2002 default) has priority
            if 'lum_eff_type' in fixed_values:
                obs_data.lum_eff_type = int(fixed_values['lum_eff_type'])

            obs_data.h_kill = np.min([np.min(obs_data.height_lum),np.min(obs_data.height_lag)])-1000
            # check if the h_kill is smaller than 0
            if obs_data.h_kill < 0:
                obs_data.h_kill = 1
            # check if np.min(obs_data.velocity[-1]) is smaller than v_init-10000
            if np.min(obs_data.velocities) < obs_data.v_init-10000:
                obs_data.v_kill = obs_data.v_init-10000
                # strongly decelerating fireballs: the slowest 10% of the points (robust to single noisy velocities)
                # are below the cap, go 5 km/s below them to not kill the simulation before the end of the data
                slowest = np.sort(obs_data.velocities)[:max(3, len(obs_data.velocities)//10)]
                if np.median(slowest) < obs_data.v_init-10000:
                    obs_data.v_kill = np.median(slowest)-5000
            else:
                obs_data.v_kill = np.min(obs_data.velocities)-5000
            # check if the v_kill is smaller than 0
            if obs_data.v_kill < 0:
                obs_data.v_kill = 1
            # USG has no measured deceleration (constant velocity placeholder), use the MetSim default
            if getattr(obs_data, "is_usg", False):
                obs_data.v_kill = Constants().v_kill

            obs_data.wake_psf = wake_psf # PSF width in meters base on the wmpl version used to run the simulation,
            # this is used to set the width of the wake in the dynesty model. The default value is 5 meters, which is based on the wmpl version used to run the simulation.
            # If the wmpl version used to run the simulation is different, this value may need to be adjusted accordingly.

            # # # if wake_psf is an array, set the wake heights to be h_beg_wake_default*0.95, h_beg_wake_default*0.8, h_beg_wake_default*0.5
            # if isinstance(wake_psf, list):
            # this can be done becuase the version of wmpl is correct
            _, _, _, h_beg_wake_default, h_end_wake_default = extractHeightsFromStations(obs_data)
            diff_height= h_beg_wake_default-h_end_wake_default
            obs_data.wake_heights = [diff_height*0.9+h_end_wake_default, diff_height*0.7+h_end_wake_default, diff_height*0.5+h_end_wake_default]

            # write in the log all the simulation constants not set in the .prior file (defaults or set by the code)
            # sampled parameters get their lower bound as placeholder (needed to build fragments), they are not printed
            const_defaults = constructConstants([low_val for low_val, _ in bounds], obs_data, list(flags_dict.keys()), fixed_values)
            # sys.stdout = Logger(out_folder, os.path.basename(log_file_path))
            print("  Other simulation values (not in the prior file, default or set by the code):")
            with np.printoptions(threshold=20):
                for const_name, const_val in sorted(const_defaults.__dict__.items()):
                    if const_name not in flags_dict and const_name not in fixed_values and const_name != "fragmentation_entries":
                        print(f"    {const_name}: {const_val}")
            # sys.stdout.close()
            # sys.stdout = sys.__stdout__

            ##################################################################################################
            if save_backup:
                print("NOTE: Saving backup of dynesty files restuls.")

            # Plot obs data vs json file if present
            plotJSONDataVsObs(obs_data, out_folder, wake_data = wake_data)

            obs_data_json_file = os.path.join(out_folder, f"obs_data_{base_name}.json")
            with open(obs_data_json_file, "w") as f:
                json.dump(vars(obs_data), f, indent=4, default=jsonDefault)


            if not cml_args.only_plot:

                # start a timer to check how long it takes to run dynesty
                start_time = time.time()
                # Run dynesty
                try:
                    if event_sampler == "nautilus":
                        dsampler_results = nautilusMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, cml_args.cores, output_folder=out_folder,
                                                           pool_MPI=pool_MPI, wake_data=wake_data, print_progress=print_progress, n_live=n_live)
                    else:
                        dsampler = dynestyMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, cml_args.cores, output_folder=out_folder,
                                                  pool_MPI=pool_MPI, wake_data=wake_data, print_progress=print_progress, n_live=n_live)
                        dsampler_results = dsampler.results
                    try:
                        plotDynestyResults(
                            dsampler_results, obs_data, flags_dict, fixed_values,
                            out_folder, base_name, log_file_path, cml_args.cores,
                            save_backup=save_backup, finish_run=True, wake_data=wake_data
                        )
                    except Exception as plot_exc:
                        plot_trace = traceback.format_exc()
                        message = (
                            f"\nDynesty sampling completed, but post-processing/plotting failed: "
                            f"{plot_exc}\n{plot_trace}\n"
                        )
                        with open(log_file_path, "a") as log_file:
                            log_file.write(message)
                        print(message)

                except Exception as e:
                    # Open the file in append mode and write the error message
                    with open(log_file_path, "a") as log_file:
                        log_file.write(f"\nError encountered in dynesty sampling: {e}\n{traceback.format_exc()}\n")
                    print(f"\nError encountered in dynesty sampling: {e}\n")
                    # now try and plot the dynesty file results
                    try:
                        dsampler_results = restoreSamplerResults(dynesty_file, bounds, flags_dict)

                    except Exception as e:
                        with open(log_file_path, "a") as log_file:
                            log_file.write(f"\nError encountered loading the dynestsy file : {e}\nNote: .dynesty files can be finicky and may fail to load if they were created on a different machine or under a slightly different conda environment.\n")
                        print(f"\nError encountered loading the dynestsy file: {e}\nNote: .dynesty files can be finicky and may fail to load if they were created on a different machine or under a slightly different conda environment.\n")

                        # try to load the backup dynesty file if present {base_name}_posterior_backup.pkl.gz
                        backup_dynesty_file = (findCombinedNameVariant(out_folder, base_name, "_posterior_backup.pkl.gz")
                                               or os.path.join(out_folder, f"{base_name}_posterior_backup.pkl.gz"))
                        if os.path.isfile(backup_dynesty_file):
                            try:
                                dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file)
                                print(f"Loaded backup dynesty file: {backup_dynesty_file}")
                            except Exception as e:
                                with open(log_file_path, "a") as log_file:
                                    log_file.write(f"\nError encountered loading the backup dynestsy file : {e}\n")
                                print(f"\nError encountered loading the backup dynestsy file: {e}\n")
                        else:
                            # check if there is any file in dynesty_folder that ends with .dynesty and try to load it
                            backup_dynesty_file = [f for f in os.listdir(out_folder) if f.endswith("_posterior_backup.pkl.gz")]
                            backup_dynesty_file = [os.path.join(out_folder, f) for f in backup_dynesty_file]
                            if backup_dynesty_file and os.path.isfile(backup_dynesty_file[0]):
                                try:
                                    dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file[0])
                                    print(f"Loaded backup dynesty file: {backup_dynesty_file[0]}")
                                except Exception as e:
                                    with open(log_file_path, "a") as log_file:
                                        log_file.write(f"\nError encountered loading the backup dynestsy file : {e}")
                                    print(f"\nError encountered loading the backup dynestsy file: {e}")
                            else:
                                with open(log_file_path, "a") as log_file:
                                    log_file.write(f"\nNo backup dynesty file found at: {backup_dynesty_file}")
                                print(f"No backup dynesty file found at: {backup_dynesty_file}")

                    try:
                        plotDynestyResults(dsampler_results, obs_data, flags_dict, fixed_values, out_folder, base_name,log_file_path,cml_args.cores,save_backup=save_backup, wake_data=wake_data)
                    except Exception as e:
                        with open(log_file_path, "a") as log_file:
                            log_file.write(f"\nError encountered plotting the dynestsy results : {e}\n")
                        print(f"\nError encountered plotting the dynestsy results: {e}\n")


                    # take only the name of the log file and the path
                    path_log_file, log_file_name = os.path.split(log_file_path)
                    # chenge the name log_file_name of the log_file_path to log_file_path_error adding error_ at the beginning
                    log_file_path_error = os.path.join(path_log_file, f"error_{log_file_name}")
                    # rename the log_file_path to log_file_path_error
                    try:
                        os.remove(log_file_path_error)
                    except FileNotFoundError:
                        pass
                    os.rename(log_file_path, log_file_path_error)
                    print(f"Log file renamed to {log_file_path_error}")
                    log_file_path = log_file_path_error

                # Save the time it took to run dynesty
                end_time = time.time()
                elapsed_time = datetime.timedelta(seconds=end_time - start_time)

                # Add this time to the log file (use the correct log file path)
                with open(log_file_path, "a") as log_file:
                    log_file.write(f"\nTime to run dynesty: {elapsed_time}")

                # Print the time to run dynesty in hours, minutes, and seconds
                print(f"Time to run dynesty: {elapsed_time}")

            # only plot also from a posterior backup alone (named with or without _combined)
            elif cml_args.only_plot and (os.path.isfile(dynesty_file) or findCombinedNameVariant(out_folder, base_name, "_posterior_backup.pkl.gz")):
                print("Only plotting requested. Skipping dynesty run.")

                try:
                    dsampler_results = restoreSamplerResults(dynesty_file, bounds, flags_dict)

                except Exception as e:
                    with open(log_file_path, "a") as log_file:
                        log_file.write(f"\nError encountered loading the dynestsy file : {e}\nNote: .dynesty files can be finicky and may fail to load if they were created on a different machine or under a slightly different conda environment.\n")
                    print(f"\nError encountered loading the dynestsy file: {e}\nNote: .dynesty files can be finicky and may fail to load if they were created on a different machine or under a slightly different conda environment.\n")

                    # try to load the backup dynesty file if present {base_name}_posterior_backup.pkl.gz
                    backup_dynesty_file = (findCombinedNameVariant(out_folder, base_name, "_posterior_backup.pkl.gz")
                                           or os.path.join(out_folder, f"{base_name}_posterior_backup.pkl.gz"))
                    if os.path.isfile(backup_dynesty_file):
                        try:
                            dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file)
                            print(f"Loaded backup dynesty file: {backup_dynesty_file}")
                        except Exception as e:
                            with open(log_file_path, "a") as log_file:
                                log_file.write(f"\nError encountered loading the backup dynestsy file : {e}")
                            print(f"\nError encountered loading the backup dynestsy file: {e}")
                    else:
                        # check if there is any file in dynesty_folder that ends with .dynesty and try to load it
                        backup_dynesty_file = [f for f in os.listdir(out_folder) if f.endswith("_posterior_backup.pkl.gz")]
                        backup_dynesty_file = [os.path.join(out_folder, f) for f in backup_dynesty_file]
                        if backup_dynesty_file and os.path.isfile(backup_dynesty_file[0]):
                            try:
                                dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file[0])
                                print(f"Loaded backup dynesty file: {backup_dynesty_file[0]}")
                            except Exception as e:
                                with open(log_file_path, "a") as log_file:
                                    log_file.write(f"\nError encountered loading the backup dynestsy file : {e}")
                                print(f"\nError encountered loading the backup dynestsy file: {e}")
                        else:
                            with open(log_file_path, "a") as log_file:
                                log_file.write(f"\nNo backup dynesty file found at: {backup_dynesty_file}")
                            print(f"No backup dynesty file found at: {backup_dynesty_file}")

                # dsampler = dynesty oad DynamicNestedSampler by restore(dynesty_file)
                plotDynestyResults(dsampler_results, obs_data, flags_dict, fixed_values, out_folder, base_name,log_file_path,cml_args.cores,save_backup=save_backup, wake_data=wake_data)

            else:
                print("Fail to generate dynesty plots, dynasty file not found:",dynesty_file)
                if priorFile_to_update_with_posteriors != "":
                    print("Since you provided a prior file to update with posteriors, the bounds have changed and the dynesty file does no longer correlate to these new bounds, you need to run dynesty.")
                print("If you want to run the dynasty file set only_plot to False")



@dataclass
class RestoredDynestyResults:
    """Small 'dynesty Results-like' wrapper."""
    samples: np.ndarray
    logl: np.ndarray
    logwt: np.ndarray
    logz: np.ndarray
    logzerr: np.ndarray | None = None
    niter: int | None = None
    ncall: int | None = None
    eff: float | None = None
    _summary_text: str | None = None

    # anything else you want to stash/retrieve by key
    _extra: dict[str, Any] = field(default_factory=dict)

    # ---- dict-like interface ----
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self._extra:
            return self._extra[key]
        raise KeyError(key)

    def get(self, key: str, default=None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> Iterator[str]:
        base = [f.name for f in self.__dataclass_fields__.values()
                if not f.name.startswith("_")]
        # base includes _extra only if you didn't filter; so keep this simple:
        base = ["samples", "logl", "logwt", "logz", "logzerr", "niter", "ncall", "eff"]
        return iter(base + list(self._extra.keys()))

    def items(self):
        for k in self.keys():
            yield k, self.get(k)

    def importanceWeights(self) -> np.ndarray:
        """
        Reconstruct normalized posterior weights (same concept as dynesty's importance_weights()).
        """
        if self.logz is None or len(self.logz) == 0:
            raise ValueError("Cannot compute importance weights: missing logz.")
        logz_final = self.logz[-1]

        # Unnormalized weights
        w = np.exp(self.logwt - logz_final)

        # Normalize safely
        s = np.sum(w)
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Importance weights are not finite/positive after reconstruction.")
        return w / s
    importance_weights = importanceWeights  # Compatibility alias required by Python/dynesty.

    def summary(self) -> str:
        # Prefer stored exact text so printing reproduces exactly
        if self._summary_text is not None:
            return self._summary_text

        # Otherwise rebuild something close to dynesty's summary output
        w_eff = self.eff if self.eff is not None else float("nan")
        niter = self.niter if self.niter is not None else len(self.samples)
        ncall = self.ncall if self.ncall is not None else -1
        logz = self.logz[-1] if self.logz is not None and len(self.logz) else float("nan")
        logzerr = (self.logzerr[-1] if self.logzerr is not None and len(self.logzerr) else float("nan"))

        # check if ncall is an array
        if isinstance(ncall, (list, np.ndarray)):
            # sum all the ncall values
            ncall = np.sum(ncall)

        return (
            "Summary\n"
            "=======\n"
            f"niter: {niter}\n"
            f"ncall: {ncall}\n"
            f"eff(%):  {w_eff:.3f}\n"
            f"logz: {logz:.3f} +/-  {logzerr:.3f}\n"
        )


class RemappingUnpickler(pickle.Unpickler):
    def findClass(self, module, name):
        # --- NumPy compatibility ---
        if module == "numpy._core.numeric":
            module = "numpy.core.numeric"
        elif module == "numpy.core.numeric":
            module = "numpy._core.numeric"

        # --- dynesty compatibility ---
        elif module == "dynesty.internal_samplers":
            module = "dynesty.nestedsamplers"
        elif module == "dynesty.nestedsamplers":
            module = "dynesty.internal_samplers"

        return super().find_class(module, name)
    find_class = findClass  # Compatibility alias required by Python/dynesty.


def loadGzipPickleWithFallback(path):
    # First try normal loading
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError as e:
        print(f"Normal pickle load failed: {e}")
        print("Retrying with remapping unpickler...")

    # Retry with remapping
    with gzip.open(path, "rb") as f:
        return RemappingUnpickler(f).load()

class RemappingUnpickler(pickle.Unpickler):
    def findClass(self, module, name):
        if module == "numpy._core.numeric":
            module = "numpy.core.numeric"
        elif module == "dynesty.internal_samplers":
            module = "dynesty.nestedsamplers"
        return super().find_class(module, name)
    find_class = findClass  # Compatibility alias required by Python/dynesty.


def loadGzipPickleWithFallback(path):
    try:
        with gzip.open(path, "rb") as f:
            return pickle.load(f)
    except (ModuleNotFoundError, ImportError, AttributeError) as e:
        print(f"Normal pickle load failed: {e}")
        print("Retrying with remapping unpickler...")
        with gzip.open(path, "rb") as f:
            return RemappingUnpickler(f).load()


def restoreBackupDynesty(backup_file: str):
    print(f"Loading existing backup file: {backup_file}")
    backup_small = loadGzipPickleWithFallback(backup_file)

    d = backup_small["dynesty"]

    dynesty_res = RestoredDynestyResults(
        samples=np.asarray(d["samples"], dtype=np.float64),
        logl=np.asarray(d["logl"], dtype=np.float64),
        logwt=np.asarray(d["logwt"], dtype=np.float64),
        logz=np.asarray(d["logz"], dtype=np.float64),
        logzerr=np.asarray(d["logzerr"], dtype=np.float64) if d.get("logzerr") is not None else None,
        niter=d.get("niter"),
        ncall=d.get("ncall"),
        eff=d.get("eff"),
        _summary_text=d.get("summary"),
    )

    best_guess = {
        k: np.asarray(v, dtype=np.float32)
        for k, v in backup_small.get("best_guess", {}).items()
    }

    bands = backup_small.get("bands", {})
    bands_lum = {k: np.asarray(v, dtype=np.float32) for k, v in bands.get("lum", {}).items()}
    bands_mag = {k: np.asarray(v, dtype=np.float32) for k, v in bands.get("mag", {}).items()}
    bands_vel = {k: np.asarray(v, dtype=np.float32) for k, v in bands.get("vel", {}).items()}
    bands_lag = {k: np.asarray(v, dtype=np.float32) for k, v in bands.get("lag", {}).items()}

    backup_small["best_guess"] = best_guess
    backup_small["bands"] = {
        "lum": bands_lum,
        "mag": bands_mag,
        "vel": bands_vel,
        "lag": bands_lag,
    }

    return dynesty_res, (bands_lum, bands_mag, bands_vel, bands_lag), backup_small


def samplerFromFile(file_path):
    """ Return which nested sampler ('dynesty' or 'nautilus') wrote a checkpoint file, based on its suffix. """
    return "nautilus" if str(file_path).endswith(SAMPLER_FILE_EXT["nautilus"]) else "dynesty"


def findCombinedNameVariant(folder, base_name, suffix, time_tol=2):
    """ Find an existing file folder/<name><suffix> where name is base_name with or without '_combined'
    (also the bare YYYYMMDD_HHMMSS timestamp), so runs saved under the other naming are still loaded.
    If none exists, take any <suffix> file in the folder starting with a timestamp within time_tol seconds,
    e.g. 20200520_035855_trajectory.dynesty for 20200520_035856_combined (combined pickles can shift the
    timestamp by a second).

    Arguments:
        folder: [str] Folder to look in.
        base_name: [str] Base name of the event (e.g. '20191023_091225_combined' or '20191023_091225_trajectory').
        suffix: [str] File suffix, e.g. '.dynesty', '_nautilus.h5' or '_posterior_backup.pkl.gz'.

    Keyword arguments:
        time_tol: [float] Max difference in seconds between the timestamps. 2 by default.

    Return:
        path: [str] Path of the first existing variant, None if none exists.
    """
    stem = base_name.replace('_combined', '')
    names = [base_name, stem, stem + '_combined']
    timestamp = re.match(r"^(\d{8}_\d{6})", stem)
    if timestamp:
        names += [timestamp.group(1), timestamp.group(1) + '_combined']
    for name in dict.fromkeys(names):
        path = os.path.join(folder, name + suffix)
        if os.path.isfile(path):
            return path

    if not timestamp or not os.path.isdir(folder):
        return None
    base_time = datetime.datetime.strptime(timestamp.group(1), "%Y%m%d_%H%M%S")
    candidates = []
    for file_name in os.listdir(folder):
        file_time = re.match(r"^(\d{8}_\d{6})", file_name)
        if not file_name.endswith(suffix) or not file_time:
            continue
        dt = abs((datetime.datetime.strptime(file_time.group(1), "%Y%m%d_%H%M%S") - base_time).total_seconds())
        if dt <= time_tol:
            # closest in time first, then the shortest name (e.g. not the _n1 copies)
            candidates.append((dt, len(file_name), file_name))
    if not candidates:
        return None
    path = os.path.join(folder, min(candidates)[2])
    print(f"No {base_name}{suffix} found, using {os.path.basename(path)} (timestamp within {time_tol} s)")
    return path


def nautilusToResults(sampler):
    """ Convert a nautilus Sampler into the dynesty-like RestoredDynestyResults used by all post-processing.

    Samples are sorted by increasing logL (like dynesty), and logwt/logz are set so that
    importance_weights() returns the nautilus posterior weights. 'logvol' holds the prior volume
    enclosed by each logL contour, so dynesty trace plots also work.

    Arguments:
        sampler: [nautilus.Sampler] Sampler after (or during) a run.

    Return:
        results: [RestoredDynestyResults] dynesty-like results object.

    """
    points, log_w, log_l = sampler.posterior()
    keep = np.isfinite(log_l) & np.isfinite(log_w)
    order = np.argsort(log_l[keep], kind="stable")
    points, log_w, log_l = points[keep][order], log_w[keep][order], log_l[keep][order]

    log_z = float(sampler.log_z)
    logwt = log_w + log_z
    logz = np.logaddexp.accumulate(logwt)
    # Prior volume of each point (log_w = log_v + log_l - log_z) and volume enclosed above each logL
    log_v = log_w - log_l + log_z
    logvol = np.logaddexp.accumulate(log_v[::-1])[::-1]

    n_eff = float(sampler.n_eff)
    n_like = int(sampler.n_like)
    # nautilus gives no evidence error; 1/sqrt(N_eff) is the usual rough estimate
    logz_err = 1.0 / np.sqrt(n_eff) if n_eff > 0 else np.nan
    eff = 100.0 * n_eff / n_like if n_like > 0 else np.nan

    summary_text = (
        "Summary (nautilus)\n"
        "=======\n"
        f"niter: {len(log_l)}\n"
        f"ncall: {n_like}\n"
        f"eff(%):  {eff:.3f}\n"
        f"n_eff: {n_eff:.1f}\n"
        f"logz: {log_z:.3f} +/-  {logz_err:.3f}\n"
    )

    return RestoredDynestyResults(
        samples=np.asarray(points, dtype=np.float64),
        logl=log_l,
        logwt=logwt,
        logz=logz,
        logzerr=np.full_like(logz, logz_err),
        niter=len(log_l),
        ncall=n_like,
        eff=eff,
        _summary_text=summary_text,
        _extra={"logvol": logvol, "sampler": "nautilus", "n_eff": n_eff},
    )


def restoreSamplerResults(sampler_file, bounds, flags_dict):
    """ Load the results stored in a .dynesty or _nautilus.h5 checkpoint file.

    Arguments:
        sampler_file: [str] Path to the checkpoint file.
        bounds: [list] Prior bounds used for the run (needed to map nautilus unit-cube points to parameters).
        flags_dict: [dict] Prior flags used for the run.

    Return:
        results: dynesty Results object or dynesty-like RestoredDynestyResults (nautilus).

    """
    if samplerFromFile(sampler_file) == "nautilus":
        if not NAUTILUS_FOUND:
            raise ImportError("Nautilus package not found, cannot read " + sampler_file)
        # The likelihood is never called, the stored points are only read back
        sampler = nautilus.Sampler(priorDynesty, logLikelihoodDynesty, n_dim=len(flags_dict),
                                   prior_kwargs={"bounds": bounds, "flags_dict": flags_dict},
                                   filepath=sampler_file, resume=True)
        return nautilusToResults(sampler)
    return dynesty.DynamicNestedSampler.restore(sampler_file).results


def wakeSiteAliasTrajectory(traj, wake_files):
    """ Make a trajectory usable by loadWakeFile when its station IDs do not match the wid site IDs.

    loadWakeFile looks up the station position with the site ID of the wid file name (wid_01_045.txt -> '1'),
    which may only exist in another pickle of the meteor. Here each missing site is mapped to the station of the
    trajectory at the same site (e.g. '1' -> "01T'-Mirfit", CAMO 'T' stations preferred over '01G'), the
    wake heights are then the projection of the wake line of sight on this trajectory.

    Arguments:
        traj: [Trajectory] Trajectory object.
        wake_files: [list] Paths of the wid_*.txt files.

    Return:
        traj: [Trajectory or SimpleNamespace] The same trajectory if all the sites are present, otherwise a
            copy with the aliased stations added.
    """
    station_ids = [str(obs.station_id) for obs in traj.observations]
    site_ids = sorted({str(int(os.path.basename(f).split('_')[1])) for f in wake_files})

    alias_obs = []
    for site_id in site_ids:
        if site_id in station_ids:
            continue
        # stations at the same site: '01T', "01T'-Mirfit", '01G', '1G'... not '011' or '10T'
        candidates = [obs for obs in traj.observations
                      if re.match(rf"^0*{site_id}(?!\d)", str(obs.station_id))]
        if not candidates:
            print(f"-forcewake: no station found for wake site {site_id} among {station_ids}")
            continue
        candidates.sort(key=lambda obs: not re.match(rf"^0*{site_id}T", str(obs.station_id)))
        print(f"-forcewake: wake site {site_id} -> station {candidates[0].station_id}")
        alias_obs.append(SimpleNamespace(station_id=site_id, lat=candidates[0].lat,
                                         lon=candidates[0].lon, ele=candidates[0].ele))

    if not alias_obs:
        return traj

    return SimpleNamespace(observations=list(traj.observations) + alias_obs, jdt_ref=traj.jdt_ref,
                           state_vect_mini=traj.state_vect_mini, radiant_eci_mini=traj.radiant_eci_mini)


def saveWakeContainersJson(wake_containers, out_json_path, metadata=None):
    """
    Serialize a list of WMPL WakeContainter objects to a JSON file.

    Args:
        wake_containers: list[WakeContainter]
        out_json_path: str
        metadata: optional dict (e.g., {"event": "...", "traj_pickle": "..."} )

    Returns:
        out_json_path
    """

    def toJSONSafe(x):
        # numpy scalars -> python scalars
        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            x = float(x)

        # floats: map NaN/inf -> None for JSON
        if isinstance(x, float):
            return x if math.isfinite(x) else None

        return x

    payload = {
        "version": 1,
        "metadata": metadata or {},
        "wake_containers": []
    }

    for wc in wake_containers:
        wc_dict = {
            "site_id": int(wc.site_id),
            "frame_n": int(wc.frame_n),
            "wake_analysis": {
                field_name: toJSONSafe(getattr(wc, field_name, None))
                for field_name in _WAKE_ANALYSIS_FIELDS
                if hasattr(wc, field_name)
            },
            "points": []
        }

        for p in wc.points:
            wc_dict["points"].append({
                "n": toJSONSafe(p.n),
                "th": toJSONSafe(p.th),
                "phi": toJSONSafe(p.phi),
                "intens_sum": toJSONSafe(p.intens_sum),
                "amp": toJSONSafe(p.amp),
                "r": toJSONSafe(p.r),
                "b": toJSONSafe(p.b),
                "c": toJSONSafe(p.c),
                "state_vect_dist": toJSONSafe(p.state_vect_dist),
                "ht": toJSONSafe(p.ht),
                "leading_frag_length": toJSONSafe(getattr(p, "leading_frag_length", 0.0)),
            })

        payload["wake_containers"].append(wc_dict)

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return out_json_path


def loadWakeContainersJson(json_path):
    """
    Load wake containers saved by save Wake Containers Json and reconstruct
    WMPL WakeContainter objects.

    Args:
        json_path: str

    Returns:
        (wake_containers, metadata)
    """

    def fromJSONSafe(x):
        # restore None -> np.nan for numeric fields
        return np.nan if x is None else x

    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    wake_containers = []
    for wc_d in payload.get("wake_containers", []):
        wc = WakeContainter(wc_d["site_id"], wc_d["frame_n"])

        for field_name, field_value in wc_d.get("wake_analysis", {}).items():
            if field_name in _WAKE_ANALYSIS_FIELDS:
                setattr(wc, field_name, fromJSONSafe(field_value))

        for p in wc_d.get("points", []):
            wc.addPoint(
                fromJSONSafe(p["n"]),
                fromJSONSafe(p["th"]),
                fromJSONSafe(p["phi"]),
                fromJSONSafe(p["intens_sum"]),
                fromJSONSafe(p["amp"]),
                fromJSONSafe(p["r"]),
                fromJSONSafe(p["b"]),
                fromJSONSafe(p["c"]),
                fromJSONSafe(p["state_vect_dist"]),
                fromJSONSafe(p["ht"]),
            )
            wc.points[-1].leading_frag_length = fromJSONSafe(p.get("leading_frag_length", 0.0))

        wake_containers.append(wc)

    metadata = payload.get("metadata", {})
    return wake_containers, metadata


def setupDynestyOutputDir(out_folder, obs_data, bounds, flags_dict, fixed_values, pickle_files='', dynesty_file='', prior_path='', base_name='', log_file_path='', report_txt='', wake_data=None, noise_wake_limit=-100, region_method="threshold", priorFile_to_update_with_posteriors=''):
    """
    Create the output folder and set up the log file.
    """
    # check if the out_folder is empty and set it to the same folder as the dynesty_file
    if log_file_path == '':
        log_file_path = os.path.join(out_folder, f"log_{base_name}.txt")
        base_name_log = "log_{base_name}.txt"
    else:
        base_name_log = os.path.basename(log_file_path)

    print("--------------------------------------------------")
    # check if a file with the name "log"+n_PC_in_PCA+"_"+str(len(df_sel))+"ev.txt" already exist
    if os.path.exists(log_file_path):
        # clear the file
        with open(log_file_path, "w") as log_file:
            log_file.write("")
        # # remove the file
        # os.remove(log_file_path)
    sys.stdout = Logger(out_folder,base_name_log) #
    print(f"Meteor:", base_name)
    print("  File name:    ", pickle_files)
    print("  Report file: ", report_txt)
    print("  Dynesty file: ", dynesty_file)
    print("  Prior file:   ", prior_path)
    print("  Output folder:", out_folder)
    print("  Bounds:")
    param_names = list(flags_dict.keys())
    for (low_val, high_val), param_name in zip(bounds, param_names):
        print(f"    {param_name}: [{low_val}, {high_val}] flags={flags_dict[param_name]}")
    print("  Fixed Values: ", fixed_values)
    if wake_data is not None:
        wake_data_present = True
        print("  Wake data : True")
    else:
        wake_data_present = False
        print("  Wake data : False")
    print("  Data in the log-likelihood:", getattr(obs_data, "fit_data", "auto"))
    print("  Log-likelihood normalized by number of points (-normLogL):", getattr(obs_data, "normalize_logl", False))
    if getattr(obs_data, "camera_file", ""):
        print("  Camera file:", obs_data.camera_file)
        print("  Stations lum:", list(np.unique(obs_data.stations_lum)), "P_0m:", obs_data.P_0m, "fps_lum:",
              np.unique(obs_data.fps_lum_arr) if obs_data.fps_lum_arr is not None else obs_data.fps_lum)
        print("  Stations lag:", list(np.unique(obs_data.stations_lag)) if obs_data.has_lag else "none (lag not fitted)",
              "fps_lag:", obs_data.fps_lag)
    # Close the Logger to ensure everything is written to the file STOP COPY in TXT file
    sys.stdout.close()
    # Reset sys.stdout to its original value if needed
    sys.stdout = sys.__stdout__
    print("--------------------------------------------------")

    # create output folder and put the image
    os.makedirs(out_folder, exist_ok=True)
    plotSimVsObsResiduals(obs_data, output_folder=out_folder, file_name=base_name)
    if wake_data_present:
        plotWakeSimVsObsResiduals(None, wake_data, plot_dir=out_folder, event_name=base_name)
        # Compute first so every container receives its per-height noise and
        # LogL-region metadata before the wake JSON is written.
        wake_noise_plots_dir = os.path.join(out_folder, "wake_noise_plots")
        # os.makedirs(wake_noise_plots_dir, exist_ok=True)
        computeWakeNoiseXAltitude(
            wake_data, save_plots=False, output_dir=wake_noise_plots_dir,
            x_threshold=noise_wake_limit, region_method=region_method,
        )
        saveWakeContainersJson(
            wake_data,
            os.path.join(out_folder, f"wake_data_{base_name}.json"),
            metadata={
                "event": base_name,
                "traj_pickle": pickle_files,
                "region_method": region_method,
                "noise_wake_limit": noise_wake_limit,
            },
        )

    if os.path.isfile(report_txt):
        # copy the report file to the output folder if not already there
        report_txt_in_output_path = os.path.join(out_folder,os.path.basename(report_txt))
        if not os.path.exists(report_txt_in_output_path):
            shutil.copy(report_txt, out_folder)
            print("report file copied to output folder:", report_txt_in_output_path)

    camera_file = getattr(obs_data, "camera_file", "")
    if camera_file and os.path.isfile(camera_file):
        # copy the .camera file to the output folder if not already there
        camera_file_output = os.path.join(out_folder, os.path.basename(camera_file))
        if not os.path.exists(camera_file_output):
            shutil.copy(camera_file, out_folder)
            print("camera file copied to output folder:", camera_file_output)

    update_priors_with_posteriors = False
    if priorFile_to_update_with_posteriors != '':
        update_priors_with_posteriors = True

    # chek if prior path is an array or a string
    if isinstance(prior_path, list):
        for prior_or_extra in prior_path:
            # add the prior pr
            if prior_or_extra != "":
                # check if there is a prior file with the same name in the output_folder
                prior_file_output = os.path.join(out_folder,os.path.basename(prior_or_extra))
                if not os.path.exists(prior_file_output):
                    shutil.copy(prior_or_extra, out_folder)
                    print("prior or extraprior file copied to output folder:", prior_file_output)

    else:
        # add the prior pr
        if prior_path != "":
            # check if there is a prior file with the same name in the output_folder
            prior_file_output = os.path.join(out_folder,os.path.basename(prior_path))
            if not os.path.exists(prior_file_output):
                shutil.copy(prior_path, out_folder)
                print("prior file copied to output folder:", prior_file_output)
            # # folder where is stored the pickle_file
            # prior_file_input = os.path.join(os.path.dirname(pickle_file),os.path.basename(prior_path))
            # if not os.path.exists(prior_file_input):
            #     shutil.copy(prior_path, os.path.dirname(pickle_file))
            #     print("prior file copied to input folder:", prior_file_input)

    dynesty_file_in_output_path = os.path.join(out_folder,os.path.basename(dynesty_file))
    # check if dynesty_file exist and if update_priors_with_posteriors is True
    if update_priors_with_posteriors and os.path.isfile(dynesty_file):
        print("Updating priors with posteriors...")
        # update the prior file with the posterior file
        bounds, flags_dict, fixed_values, prior_file_output = updatePriorsFromPosteriors(dynesty_file, bounds, flags_dict, fixed_values, base_name, prior_file_output, log_file_path, obs_data, priorFile_to_update_with_posteriors)
        # except Exception as e:
        #     print(f"Error encountered loading the dynestsy file for updating priors: {e}")
        #     print("Proceeding without updating priors.")
        if dynesty_file_in_output_path == dynesty_file:
            # try to change the name of dynesty_file to {base_name}_initial_priors.dynesty
            try:
                new_dynesty_file = os.path.join(out_folder, f"{base_name}_initial_priors{SAMPLER_FILE_EXT[samplerFromFile(dynesty_file)]}")
                os.rename(dynesty_file, new_dynesty_file)
                print(f"Renamed dynesty file to {new_dynesty_file} for updating priors.")
                # dynesty_file_in_output_path = new_dynesty_file
            except Exception as e:
                print(f"Error encountered renaming the dynesty file for updating priors: {e}")
                print("Proceeding without renaming the dynesty file.")
    else:
        # copy the dynesty file to the output folder if not already there
        if not os.path.exists(dynesty_file_in_output_path) and os.path.isfile(dynesty_file):
            shutil.copy(dynesty_file, out_folder)
            print("dynesty file copied to output folder:", dynesty_file_in_output_path)

    # Dictionary to track count of each base name
    base_name_counter = {}

    for pickle_file in pickle_files:

        # Check that the file actually exists
        if not os.path.isfile(pickle_file):
            print("Original observation file not found, not copied:", pickle_file)
            continue

        # Extract the base filename
        base_name = os.path.basename(pickle_file)

        # Check if we've seen this filename before
        if base_name in base_name_counter:
            base_name_counter[base_name] += 1
            # Insert a suffix to differentiate
            root, ext = os.path.splitext(base_name)
            new_base_name = f"{root}_{base_name_counter[base_name]}{ext}"
        else:
            # First time seeing this base_name
            base_name_counter[base_name] = 0
            new_base_name = base_name

        # Compute the destination path
        dest_path = os.path.join(out_folder, new_base_name)

        # check if pickle_file and dest_path are the same
        if pickle_file != dest_path:
            # Copy the file
            shutil.copy(pickle_file, dest_path)
            print(f"Copied {pickle_file} to {dest_path}")

    return dynesty_file_in_output_path, bounds, flags_dict, fixed_values, prior_path


def updatePriorsFromPosteriors(dynesty_file, bounds, flags_dict, fixed_values, base_name='',
                               prior_file_output='', log_file_path='', obs_data =None,
                               priorFile_to_update_with_posteriors='', ci=0.95,
                               pad_frac=0.10, min_width_frac=0.02):
    """
    Shrink bounds using posterior weighted credible intervals.

    IMPORTANT:
    - This updates bounds in the SAME SPACE as dynesty samples.
      If you sampled log10(params), then new bounds remain log10.
      So do NOT 10** the CI values here.

    Arguments:
        bounds: list of (min,max) tuples for sampled parameters (same order as variables)
        flags_dict: dict mapping param name -> list of flags
        fixed_values: dict of fixed params (unchanged here)
        results: dynesty results object
    Keyword:
        ci: credible interval (default 0.95)
        pad_frac: pad new interval by this fraction of its width (avoid too-tight bounds)
        min_width_frac: minimum width relative to |center| (avoid zero-width bounds)
        priorFile_to_update_with_posteriors: path to prior file to update with posteriors (default '')
    Returns:
        new_bounds, flags_dict, fixed_values
    """
    dynesty_folder = os.path.dirname(dynesty_file)
    print(f"Attempting to load dynesty results from: {dynesty_file}")
    # try:
    try:
        dsampler_results = restoreSamplerResults(dynesty_file, bounds, flags_dict)
    except Exception as e:
        # try to load the backup dynesty file if present {base_name}_posterior_backup.pkl.gz
        backup_dynesty_file = (findCombinedNameVariant(dynesty_folder, base_name, "_posterior_backup.pkl.gz")
                               or os.path.join(dynesty_folder, f"{base_name}_posterior_backup.pkl.gz"))
        if os.path.isfile(backup_dynesty_file):
            try:
                dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file)
                print(f"Loaded backup dynesty file: {backup_dynesty_file}")
            except Exception as e:
                print(f"\nError encountered loading the backup dynestsy file: {e}")
                return bounds, flags_dict, fixed_values
        else:
            # check if there is any file in dynesty_folder that ends with .dynesty and try to load it
            backup_dynesty_file = [f for f in os.listdir(dynesty_folder) if f.endswith("_posterior_backup.pkl.gz")]
            backup_dynesty_file = [os.path.join(dynesty_folder, f) for f in backup_dynesty_file]
            if backup_dynesty_file and os.path.isfile(backup_dynesty_file[0]):
                try:
                    dsampler_results, _ , _ = restoreBackupDynesty(backup_dynesty_file[0])
                    print(f"Loaded backup dynesty file: {backup_dynesty_file[0]}")
                except Exception as e:
                    print(f"\nError encountered loading the backup dynestsy file: {e}")
                    return bounds, flags_dict, fixed_values
            else:
                print(f"No backup dynesty file found at: {backup_dynesty_file}")
                return bounds, flags_dict, fixed_values

    samples = np.asarray(dsampler_results.samples, dtype=float)
    weights = np.asarray(dsampler_results.importance_weights(), dtype=float)

    # normalize weights
    w = weights / np.nansum(weights)

    alpha = 0.5 * (1.0 - float(ci))
    q_lo, q_hi = alpha, 1.0 - alpha

    variables = list(flags_dict.keys())

    # sanity check in case there are new added variables change the priors util the old ones
    if samples.shape[1] < len(variables):
        # # delete the varibles are over the size of samples.shape[1]
        # variables = variables[:samples.shape[1]]
        raise ValueError(
            f"Mismatch: results.samples has ndim={samples.shape[1]}, "
            f"but flags_dict has {len(variables)} variables. "
            "Ensure the variable order used in the run matches flags_dict order."
        )
    if len(bounds) != len(variables):
        raise ValueError(
            f"Mismatch: bounds has {len(bounds)} entries, "
            f"but flags_dict has {len(variables)} variables."
        )

    new_bounds = list(bounds)
    delete_index = []
    delete_flags = []
    for i, var in enumerate(variables):
        x = samples[:, i]
        m = np.isfinite(x) & np.isfinite(w)
        x_valid = x[m]
        w_valid = w[m]
        if x_valid.size == 0:
            continue

        if var == "noise_lag" or var == "noise_lum": #  or var == "noise_wake"
            # pick the best value of the posterior (maximum weight)
            max_idx = np.argmax(w_valid)
            best_val = x_valid[max_idx]
            # delete this from the bounds and flags_dict and add to fixed_values
            fixed_values[var] = best_val
            delete_index.append(i)
            delete_flags.append(var)
        else:
            w_valid = w_valid / np.sum(w_valid)

            mask = ~np.isnan(x) & ~np.isnan(w)
            x_valid = x[mask]
            w_valid = w[mask]

            # renormalize after masking
            w_valid = w_valid / np.sum(w_valid)

            # weighted quantiles (dynesty.utils.quantile is perfect if you have it)
            lo_ci, hi_ci = _quantile(x_valid, [q_lo, q_hi], weights=w_valid)

            lo_ci = float(lo_ci)
            hi_ci = float(hi_ci)

            # Pad the credible interval and enforce a minimum width before it
            # becomes the new bound. Without this the box collapses to the raw
            # 95% CI, which (a) can be razor-thin and (b) can exclude the truth
            # if the coarse run was slightly mis-centred -- the classic cause of
            # a narrowed re-run that stalls or locks onto the wrong mode. For
            # log-sampled params the samples are already in log10 space, so the
            # padding is applied in log space (the right thing).
            ci_width = hi_ci - lo_ci
            pad = pad_frac*ci_width
            lo_ci = lo_ci - pad
            hi_ci = hi_ci + pad

            # Floor the width relative to the original prior width for this
            # parameter, so a very tight CI cannot produce a near-zero-width box.
            old_lo, old_hi = bounds[i]
            min_width = min_width_frac*abs(float(old_hi) - float(old_lo))
            if (hi_ci - lo_ci) < min_width:
                centre = 0.5*(hi_ci + lo_ci)
                lo_ci = centre - 0.5*min_width
                hi_ci = centre + 0.5*min_width

            # Never widen beyond the original prior bounds (the data already
            # excluded outside that range; respect the physics the user set).
            if lo_ci < float(old_lo):
                lo_ci = float(old_lo)
            if hi_ci > float(old_hi):
                hi_ci = float(old_hi)

            new_bounds[i] = (lo_ci, hi_ci)
            # if flags_dict has somthing that is not log then replace it with ""
            if "log" not in flags_dict.get(var, []):
                flags_dict[var] = []

    if delete_index:
        # delete the bounds and flags_dict for the variables in delete_index
        for idx in sorted(delete_index, reverse=True):
            del new_bounds[idx]
        for var in delete_flags:
            if var in flags_dict:
                del flags_dict[var]

    # if priorFile_to_update_with_posteriors is not empty use it to add to the new prior file data
    if priorFile_to_update_with_posteriors != '' and obs_data is not None:
        print(f"Updating prior file with additional priors from: {priorFile_to_update_with_posteriors}")
        # read the priorFile_to_update_with_posteriors and add the fixed values to the new prior file
        bounds_to_add, flags_dict_to_add, fixed_values_to_add = loadPriorsAndGenerateBounds(obs_data, file_path=priorFile_to_update_with_posteriors)
        variables_to_add = list(flags_dict_to_add.keys())
        # delete any varaibles_to_add that are already in variables
        for var in variables_to_add:
            if var in variables:
                idx = variables.index(var)
                del bounds_to_add[idx]
                del flags_dict_to_add[var]
                if var in fixed_values_to_add:
                    del fixed_values_to_add[var]
        # now check if the fix variables in fixed_values_to_add in variables and if so delete them from fixed_values_to_add
        for var in list(fixed_values_to_add.keys()):
            if var in variables:
                del fixed_values_to_add[var]

        # extend the new_bounds, flags_dict, fixed_values
        new_bounds.extend(bounds_to_add)
        flags_dict.update(flags_dict_to_add)
        fixed_values.update(fixed_values_to_add)

    if prior_file_output != '':
        # write new prior file
        new_name_prior = prior_file_output.replace(".prior", "_updated_with_posteriors.prior")
        variables = list(flags_dict.keys())
        with open(new_name_prior, "w") as f:
            f.write("# Updated prior file with posterior credible intervals\n")
            f.write("# what is writen after '#' is ignored\n")
            f.write("# name var, min/sigma/alpha, max/mean/mode, options\n")
            for (low_val, high_val), param_name in zip(new_bounds, variables):
                flags = flags_dict.get(param_name, [])
                flags_str = ", ".join(flags) if flags else ""
                if flags_str == 'log':
                    low_val = 10**low_val
                    high_val = 10**high_val
                f.write(f"{param_name}, {low_val}, {high_val}, {flags_str}\n")
            for param_name, fixed_val in fixed_values.items():
                f.write(f"{param_name}, {fixed_val}, fix\n")
        print(f"\nUpdated prior file written to: {new_name_prior}")
        # write the new bounds, flags_dict, and fixed_values to the log file
        if log_file_path != '' and os.path.exists(log_file_path):
            out_folder,base_name_log = os.path.split(log_file_path)
            sys.stdout = Logger(out_folder,base_name_log) #
            print("  Updated Prior file:   ", new_name_prior)
            print("  New Bounds:")
            param_names = list(flags_dict.keys())
            for (low_val, high_val), param_name in zip(new_bounds, param_names):
                print(f"    {param_name}: [{low_val}, {high_val}] flags={flags_dict[param_name]}")
            print("  Fixed Values: ", fixed_values)
            # Close the Logger to ensure everything is written to the file STOP COPY in TXT file
            sys.stdout.close()
            # Reset sys.stdout to its original value if needed
            sys.stdout = sys.__stdout__
            print("--------------------------------------------------")
        # change the name of the prior file to have _updated_with_posteriors at the end
        try:
            old_name_prior = prior_file_output.replace(".prior", ".old_prior")
            # delete the new_name_prior if it already exists
            os.rename(prior_file_output, old_name_prior)
            print(f"Renamed updated prior file to: {old_name_prior}")
        except Exception as e:
            print(f"Error encountered renaming the updated prior file: {e}")
            print("Proceeding without renaming the updated prior file.")

    return new_bounds, flags_dict, fixed_values, new_name_prior

def readSimParams(file_path, user_inputs=None, object_meteor=None):
    """
    check if present and read the prior file and return the bounds, flags, and fixed values.
    """

    # default values
    noise_lag_prior = np.nan
    noise_lum_prior = np.nan
    noise_wake_prior = np.nan
    P_0m = np.nan
    fps = np.nan

    user_inputs = {} if user_inputs is None else dict(user_inputs)

    # Build optional eval context (so expressions like n_lag0 work)
    # NOTE: object_meteor is optional; if not given, h_* fall back to NaN.
    h_beg = np.nan
    h_end = np.nan
    h_peak = np.nan
    peak_lum = np.nan
    low_lum = np.nan
    if object_meteor is not None and hasattr(object_meteor, "height_lum") and hasattr(object_meteor, "luminosity"):
        h_beg  = float(np.max(object_meteor.height_lum))
        h_end  = float(np.min(object_meteor.height_lum))
        h_peak = float(object_meteor.height_lum[np.argmax(object_meteor.luminosity)])
        peak_lum, low_lum = extractLumLimits(object_meteor)

    # Allow aliases
    if "n_lag0" in user_inputs and "noise_lag" not in user_inputs:
        user_inputs["noise_lag"] = user_inputs["n_lag0"]
    if "n_lum0" in user_inputs and "noise_lum" not in user_inputs:
        user_inputs["noise_lum"] = user_inputs["n_lum0"]
    if "n_wake0" in user_inputs and "noise_wake" not in user_inputs:
        user_inputs["noise_wake"] = user_inputs["n_wake0"]

    eval_ctx = {
        "h_beg": user_inputs.get("h_beg", h_beg),
        "h_end": user_inputs.get("h_end", h_end),
        "h_peak": user_inputs.get("h_peak", h_peak),

        "v_0": user_inputs.get("v_0", user_inputs.get("v_init", np.nan)),
        "m_0": user_inputs.get("m_0", user_inputs.get("m_init", np.nan)),
        "z_0": user_inputs.get("z_0", user_inputs.get("zenith_angle", np.nan)),

        "n_lag0": user_inputs.get("n_lag0", user_inputs.get("noise_lag", np.nan)),
        "n_lum0": user_inputs.get("n_lum0", user_inputs.get("noise_lum", np.nan)),
        "n_wake0": user_inputs.get("n_wake0", user_inputs.get("noise_wake", np.nan)),

        "peak_lum": user_inputs.get("peak_lum", peak_lum),
        "low_lum": user_inputs.get("low_lum", low_lum),
    }


    # def safe_eval(value):
    #     try:
    #         return eval(value, {"__builtins__": {}, "np": np, **eval_ctx}, {})
    #     except Exception:
    #         return value

    def safeEval(value):
        """Evaluate numeric expressions safely; return np.nan if it can't be evaluated."""
        if not isinstance(value, str):
            return value
        v = value.strip()
        if v.lower() == "nan":
            return np.nan
        try:
            out = eval(v, {"__builtins__": {}, "np": np, **eval_ctx}, {})
            # ensure scalar numeric; otherwise treat as invalid here
            if isinstance(out, (int, float, np.number)):
                return float(out)
            return np.nan
        except Exception:
            return np.nan

    # Read .prior file, ignoring comment lines
    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            parts = line.split('#')[0].strip().split(',')
            name = parts[0].strip()

            if name not in ["noise_lag", "noise_lum", "noise_wake", "fps", "P_0m"]:
                continue

            # Handle fixed values
            if "fix" in parts:
                val = parts[1].strip() if len(parts) > 1 else "nan"
                val_fixed = safeEval(val)
                if not np.isnan(val_fixed):
                    if name == "noise_lag":
                        noise_lag_prior = val_fixed
                    elif name == "noise_lum":
                        noise_lum_prior = val_fixed
                    elif name == "noise_wake":
                        noise_wake_prior = val_fixed
                    elif name == "fps":
                        fps = val_fixed
                    elif name == "P_0m":
                        P_0m = val_fixed
                continue

            min_val = parts[1].strip() if len(parts) > 1 else "nan"
            max_val = parts[2].strip() if len(parts) > 2 else "nan"
            flags = [flag.strip() for flag in parts[3:]] if len(parts) > 3 else []

            min_val = safeEval(min_val)
            max_val = safeEval(max_val)

            if np.isnan(max_val):
                continue

            if ("norm" in flags or "invgamma" in flags):
                chosen = max_val
            else:
                chosen = np.mean([min_val, max_val]) if not np.isnan(min_val) else max_val

            if name == "noise_lag":
                noise_lag_prior = chosen
            elif name == "noise_lum":
                noise_lum_prior = chosen
            elif name == "noise_wake":
                noise_wake_prior = chosen
            elif name == "fps":
                fps = chosen
            elif name == "P_0m":
                P_0m = chosen

    return noise_lag_prior, noise_lum_prior, noise_wake_prior, fps, P_0m


###############################################################################
# Generate .prior/.extraprior files from a MetSim fit .json
###############################################################################

# Usual lines of the .prior files in the priors folder, used when no template .prior is given.
# x0 is replaced by the json value, nan,nan gives a range of orders of magnitude around it (log) or x0/2-2*x0.
# Each group is written only if active in the json (erosion_on, erosion change height, disruption_on).
JSON_DEFAULT_PRIOR_LINES = [
    ("main", "v_init,500,x0,norm"),
    ("main", "zenith_angle,nan,fix"),
    ("main", "m_init,nan,nan,log"),
    ("main", "rho,100,4000"),
    ("main", "sigma,0.001/1e6,0.05/1e6"),
    ("erosion", "erosion_height_start,x0-100-(h_beg-h_peak)/2,x0+100+(h_beg-h_peak)/2"),
    ("erosion", "erosion_coeff,0.0,1e-6,log"),
    ("erosion", "erosion_mass_index,1,3"),
    ("erosion", "erosion_mass_min,5e-12,1e-9,log"),
    ("erosion", "erosion_mass_max,1e-10,1e-7,log"),
    ("change", "erosion_height_change,np.minimum(h_end-100,x0-1000),np.maximum(h_beg+100,x0+1000)"),
    ("change", "erosion_rho_change,100,4000"),
    ("change", "erosion_sigma_change,0.001/1e6,0.05/1e6"),
    ("change", "erosion_coeff_change,0.0,1e-6,log"),
    ("disruption", "compressive_strength,0.1,100000,log"),
    ("disruption", "disruption_erosion_coeff,0.0,100e-6,log"),
    ("disruption", "disruption_mass_index,1,3"),
    ("disruption", "disruption_mass_min_ratio,0.00001,0.5,log"),
    ("disruption", "disruption_mass_max_ratio,0.00001,0.5,log"),
    ("disruption", "disruption_mass_grain_ratio,0,1"),
    ("noise", "noise_lag,10,n_lag0,invgamma"),
    ("noise", "noise_lum,5,n_lum0,invgamma"),
]

# json values that are fixed if they differ from the value the run would use, when not in the template
JSON_SETTABLE_KEYS = [
    "v_init", "zenith_angle", "m_init", "rho", "sigma", "shape_factor", "gamma", "rho_grain", "lum_eff_type",
    "lum_eff", "h_init", "dt", "erosion_on", "erosion_bins_per_10mass", "erosion_grain_distribution",
    "erosion_height_start", "erosion_coeff", "erosion_mass_index", "erosion_mass_min", "erosion_mass_max",
    "erosion_height_change", "erosion_rho_change", "erosion_sigma_change", "erosion_coeff_change",
    "disruption_on", "compressive_strength", "disruption_erosion_coeff", "disruption_mass_index",
    "disruption_mass_min_ratio", "disruption_mass_max_ratio", "disruption_mass_grain_ratio",
]

# Usual ranges of the fragmentation parameters in the .extraprior files (height is x0 +/- 3 km, number fixed)
JSON_DEFAULT_FRAG_RANGES = {
    "mass_percent": "10,100",
    "sigma": "0.001/1e6,0.05/1e6",
    "gamma": "0.4,2",
    "erosion_coeff": "nan,nan,log",
    "grain_mass_min": "nan,nan,log",
    "grain_mass_max": "nan,nan,log",
    "mass_index": "1,3",
}

# Inputs of each MetSim fragmentation type (the other keys of the json entries are outputs)
JSON_FRAG_FIELDS = {
    "M": ["height", "sigma", "erosion_coeff", "grain_mass_min", "grain_mass_max", "mass_index"],
    "A": ["height", "sigma", "gamma"],
    "F": ["height", "number", "mass_percent", "sigma"],
    "EF": ["height", "number", "mass_percent", "sigma", "erosion_coeff", "grain_mass_min", "grain_mass_max", "mass_index"],
    "D": ["height", "mass_percent", "grain_mass_min", "grain_mass_max", "mass_index"],
}

# Required by appendExtraPriorsToBounds, if None in the json they get the main body value (or 2.0 for the mass index)
JSON_FRAG_REQUIRED = {
    "M": ["erosion_coeff"], "A": ["sigma", "gamma"], "F": ["number", "mass_percent", "sigma"],
    "EF": ["number", "mass_percent", "erosion_coeff", "grain_mass_min", "grain_mass_max", "mass_index"],
    "D": ["mass_percent", "grain_mass_min", "grain_mass_max", "mass_index"],
}
JSON_FRAG_MAIN_VALUE = {"sigma": "sigma", "gamma": "gamma", "erosion_coeff": "erosion_coeff",
                        "grain_mass_min": "erosion_mass_min", "grain_mass_max": "erosion_mass_max"}


def _fmtPriorValue(value):
    """ Format a json value for a .prior file. """
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    return str(value)


def _isPriorNumber(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) \
        and np.isfinite(value)


def _decadeRange(x0, n_decades):
    """ Range of orders of magnitude around x0: 10^(floor(log10 x0)-n) to 10^(floor(log10 x0)+1+n). """
    decade = np.floor(np.log10(x0))
    return 10**(decade - n_decades), 10**(decade + 1 + n_decades)


def _jsonPriorLine(name, rest, x0, n_decades=1):
    """ Build one .prior/.extraprior line for a json value x0 from a template line.

    Arguments:
        name: [str] Parameter name.
        rest: [list] Template fields after the name: min/sigma, max/mean, flags (e.g. ['0.0', '1e-6', 'log']).
        x0: [float/bool/str] Value in the json (None if not in the json).

    Keyword arguments:
        n_decades: [int] Orders of magnitude below and above the decade of x0 for a nan,nan log range.

    Return:
        line: [str] Line for the prior file.
    """
    rest = [r.strip() for r in rest]
    template = ",".join([name] + rest)
    if x0 is None:
        if "x0" in template:
            print(f"WARNING: {name} is not in the json, x0 cannot be replaced in '{template}'")
        return template
    if "fix" in rest:
        return f"{name},{_fmtPriorValue(x0)},fix"
    if not _isPriorNumber(x0):
        print(f"WARNING: {name}={x0} in the json is not a number, fixed to it instead of '{template}'")
        return f"{name},{_fmtPriorValue(x0)},fix"

    min_s = rest[0] if len(rest) > 0 and rest[0] else "nan"
    max_s = rest[1] if len(rest) > 1 and rest[1] else "nan"
    flags = [f for f in rest[2:] if f]
    flag_s = "".join("," + f for f in flags)
    x0_s = _fmtPriorValue(x0)

    def sub(expr):
        return re.sub(r"\bx0\b", x0_s, expr)

    # norm/invgamma: (sigma or alpha, mean or mode), the mean/mode is the json value if not given
    if "norm" in flags or "invgamma" in flags:
        max_s = x0_s if max_s.lower() == "nan" else sub(max_s)
        return f"{name},{sub(min_s)},{max_s}{flag_s}"

    is_log = "log" in flags
    if is_log and x0 <= 0:
        print(f"NOTE: {name}={x0} in the json cannot have a log range, fixed to it")
        return f"{name},{x0_s},fix"

    if min_s.lower() == "nan" and max_s.lower() == "nan":
        if x0 == 0:
            print(f"NOTE: {name}=0 in the json, no range around it, fixed to it")
            return f"{name},{x0_s},fix"
        lo, hi = _decadeRange(x0, n_decades) if is_log else sorted([x0/2, 2*x0])
        return f"{name},{_fmtPriorValue(lo)},{_fmtPriorValue(hi)}{flag_s}"

    min_s, max_s = sub(min_s), sub(max_s)
    # numeric range (no data dependent symbols like h_beg): make sure it contains the json value
    try:
        lo = float(eval(min_s, {"__builtins__": {}, "np": np}, {}))
        hi = float(eval(max_s, {"__builtins__": {}, "np": np}, {}))
    except Exception:
        return f"{name},{min_s},{max_s}{flag_s}"
    lo, hi = min(lo, hi), max(lo, hi)
    lo_check = 1e-12 if (is_log and lo <= 0) else lo
    if lo_check <= x0 <= hi:
        return f"{name},{min_s},{max_s}{flag_s}"
    # recentre the range on the json value keeping its width (its orders of magnitude for log)
    # a linear range over orders of magnitude (e.g. grain masses 1e-4 to 1e3 without log) is recentred in decades too
    if is_log or (lo > 0 and hi/lo >= 100):
        half_decades = 0.5*np.log10(hi/lo_check)
        lo, hi = x0/10**half_decades, x0*10**half_decades
    else:
        half_width = 0.5*(hi - lo)
        lo, hi = x0 - half_width, x0 + half_width
        if lo_check >= 0 and lo < 0:
            lo = 0.0
        if name == "mass_percent":
            hi = min(hi, 100.0)
    print(f"NOTE: {name}={x0_s} of the json outside [{min_s}, {max_s}], range recentred on it: [{_fmtPriorValue(lo)}, {_fmtPriorValue(hi)}]")
    return f"{name},{_fmtPriorValue(lo)},{_fmtPriorValue(hi)}{flag_s}"


def _readPriorTemplate(file_path):
    """ Read the lines of a .prior template as [(name, rest_fields, comment), ...]. """
    lines = []
    with open(file_path, "r") as f:
        for line in f:
            raw, _, comment = line.strip().partition("#")
            raw = raw.strip()
            if not raw:
                continue
            parts = splitTopLevelCommas(raw)
            lines.append((parts[0].strip(), parts[1:], comment.strip()))
    return lines


def _readExtraPriorTemplate(file_path):
    """ Read the blocks of an .extraprior template as [(frag_type, [(name, rest_fields, comment), ...]), ...]. """
    blocks = []
    with open(file_path, "r") as f:
        for line in f:
            raw, _, comment = line.strip().partition("#")
            raw = raw.strip()
            if not raw:
                continue
            if raw.startswith("- "):
                blocks.append((raw[2:].strip(), []))
                continue
            if not blocks:
                print(f"WARNING: line '{raw}' before any '- TYPE' in {file_path}, skipped")
                continue
            parts = splitTopLevelCommas(raw)
            blocks[-1][1].append((parts[0].strip(), parts[1:], comment.strip()))
    return blocks


def _jsonRunDefaults(json_data):
    """ Value of each settable parameter the run would use if it is not in the prior file. """
    defaults = dict(Constants().__dict__)
    # set by setupDirAndRunDynesty / loadPriorsAndGenerateBounds / constructConstants
    defaults.update({
        "disruption_on": False, "lum_eff_type": 5, "rho_grain": 3000, "erosion_height_change": 1,
        "dt": 0.01 if json_data.get("v_init", 30000) < 30000 else 0.005,
        # the second stage inherits the first one when not in the prior
        "erosion_coeff_change": json_data.get("erosion_coeff"), "erosion_rho_change": json_data.get("rho"),
        "erosion_sigma_change": json_data.get("sigma"),
    })
    return defaults


def _sameValue(a, b):
    if _isPriorNumber(a) and _isPriorNumber(b):
        return bool(np.isclose(a, b, rtol=1e-9, atol=0))
    return a == b


def findMetSimJSON(input_files):
    """ Find a MetSim fit .json in the folder of the observation file(s) that shares part of their name.

    The shared part is the start of the file name up to the second '_' (e.g. 'EN040326_201155' for
    'EN040326_201155_trajectory.pickle', matching 'EN040326_201155_sim_fit_latest.json'). Only .json files with
    the MetSim fit constants (m_init, v_init, rho, sigma) are taken: one with 'latest' in its name if any
    (e.g. '..._sim_fit_latest.json'), otherwise the first one in alphabetical order.

    Arguments:
        input_files: [str or list] Observation file path(s).

    Return:
        json_path: [str] Path of the MetSim fit .json, empty string if none.
    """
    if not isinstance(input_files, (list, tuple)):
        input_files = [input_files]
    for input_file in input_files:
        folder = os.path.dirname(os.path.abspath(input_file))
        stem = os.path.splitext(os.path.basename(input_file))[0]
        prefix = "_".join(stem.split("_")[:2])
        if not prefix or not os.path.isdir(folder):
            continue
        # a '_latest' fit (e.g. ..._sim_fit_latest.json) wins over the other fits
        for f in sorted(os.listdir(folder), key=lambda name: ("latest" not in name.lower(), name)):
            # case-insensitive (e.g. EN181125_040337_trajectory.pickle and en181125_040337_sim_fit_latest.json)
            if not f.lower().endswith(".json") or prefix.lower() not in os.path.splitext(f)[0].lower():
                continue
            json_path = os.path.join(folder, f)
            try:
                with open(json_path, "r") as json_handle:
                    json_data = json.load(json_handle)
            except Exception:
                continue
            if isinstance(json_data, dict) and all(k in json_data for k in ("m_init", "v_init", "rho", "sigma")):
                return json_path
    return ""


def generatePriorsFromMetSimJSON(json_path, template_prior="", template_extraprior="", output_dir=""):
    """ Write a .prior and an .extraprior centered on the values of a MetSim fit .json.

    The templates say which parameters are sampled and how, with the usual .prior syntax:
        - 'name,nan,fix' or 'name,value,fix': fixed to the json value.
        - 'name,nan,nan[,log]': range around the json value, orders of magnitude for log (1 below and 1 above its
          decade, 2 for the grain masses), x0/2 to 2*x0 otherwise.
        - 'name,min,max[,flags]': x0 in the expressions is the json value (e.g. 'rho,x0/2,x0*2' or
          'erosion_coeff,x0/100,x0*100,log'), the data symbols (h_beg, h_end, h_peak, m_0, ...) can still be used.
          A numeric range that does not contain the json value is recentred on it (same width or decades).
        - norm/invgamma: the mean/mode is the json value if nan.
        - Template lines of parameters not in the json (e.g. noise_lag) are copied as they are.
    Without template the usual lines of the priors folder are used (JSON_DEFAULT_PRIOR_LINES), only for the
    active parts of the json (erosion, erosion change, disruption). Json values not in the template that
    differ from the value the run would use anyway are fixed (so the run reproduces the json). P_0m is fixed
    to the json value so the data are converted as in the manual fit (a .camera file still has priority).

    The .extraprior has one block for each json fragmentation entry. Without template: height +/- 3 km (not
    beyond the middle to the next fragmentation height), number fixed and the usual ranges of the priors
    folder for the rest (JSON_DEFAULT_FRAG_RANGES). With a template the k-th block of a type is used for the
    k-th json entry of that type (the last block of the type for the following ones), its parameters not in
    the block are fixed to the json value, and template blocks beyond the json entries of their type are added
    as new fragmentations. The .extraprior is always written (empty without fragmentation) so no other
    .extraprior is picked up from the observation folder.

    Arguments:
        json_path: [str] Path to the MetSim fit .json.

    Keyword arguments:
        template_prior: [str] Template .prior file. Empty string for the default lines.
        template_extraprior: [str] Template .extraprior file. Empty string for the default ranges.
        output_dir: [str] Folder of the generated files. Empty string for the folder of the json.

    Return:
        prior_path, extraprior_path: [str] Paths of the generated files.
    """
    with open(json_path, "r") as f:
        json_data = json.load(f)

    out_dir = output_dir or os.path.dirname(os.path.abspath(json_path))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(json_path))[0]
    prior_path = os.path.join(out_dir, stem + ".prior")
    extraprior_path = os.path.join(out_dir, stem + ".extraprior")
    for template in (template_prior, template_extraprior):
        if template and os.path.abspath(template) in (os.path.abspath(prior_path), os.path.abspath(extraprior_path)):
            raise ValueError(f"The template {template} would be overwritten by the generated file, rename it")

    print(f"\nGenerating the prior files from the MetSim json {json_path}")
    run_defaults = _jsonRunDefaults(json_data)
    erosion_on = bool(json_data.get("erosion_on", True))
    change_active = erosion_on and _isPriorNumber(json_data.get("erosion_height_change")) and json_data["erosion_height_change"] > 1
    disruption_on = bool(json_data.get("disruption_on", False))
    group_active = {"main": True, "noise": True, "erosion": erosion_on, "change": change_active, "disruption": disruption_on}
    # manual fit with fragmentations: wide log-uniform noise priors instead of the invgamma around the data noise
    has_frag = bool(json_data.get("fragmentation_entries")) and json_data.get("fragmentation_on", True)
    frag_noise_lines = {"noise_lag": "noise_lag,1,1000,log",
                        "noise_lum": "noise_lum,low_lum/100,low_lum*100,log"}
    # manual fit with fragmentations and no template .prior: speed centered on the data v_0, fixed density
    # range and ablation coefficient, used as they are (not centered on / fixed to the json value)
    frag_literal_lines = {"v_init": "v_init,1000,v_0,norm",
                          "rho": "rho,1600,3500",
                          "sigma": "sigma,0.005/1e6,fix"}
    literal_names = set()

    ### .prior ###
    if template_prior:
        template_lines = _readPriorTemplate(template_prior)
    else:
        template_lines = []
        for group, line in JSON_DEFAULT_PRIOR_LINES:
            if group_active[group]:
                comment = ""
                if has_frag:
                    name = line.split(",")[0]
                    if name in frag_literal_lines:
                        line = frag_literal_lines[name]
                        literal_names.add(name)
                        comment = "json with fragmentation_entries"
                    else:
                        line = frag_noise_lines.get(name, line)
                parts = splitTopLevelCommas(line)
                template_lines.append((parts[0], parts[1:], comment))
    if has_frag:
        # also added when the template does not have them (a template that has them keeps its own lines)
        template_names = {name for name, _, _ in template_lines}
        for name, line in frag_noise_lines.items():
            if name not in template_names:
                parts = splitTopLevelCommas(line)
                template_lines.append((parts[0], parts[1:], "json with fragmentation_entries"))
        print("NOTE: fragmentation_entries in the json, noise priors:", ", ".join(
            next(",".join([n] + r) for n, r, _ in template_lines if n == name) for name in frag_noise_lines))

    prior_lines = []
    in_prior = set()
    for name, rest, comment in template_lines:
        if name in in_prior:
            continue
        in_prior.add(name)
        x0 = None if name in literal_names else json_data.get(name)
        line = _jsonPriorLine(name, rest, x0)
        prior_lines.append(line + (f"\t\t# {comment}" if comment else ""))

    # json values not in the template: fix them if the run would use another value
    not_written = []
    for name in JSON_SETTABLE_KEYS:
        if name in in_prior or name not in json_data or json_data[name] is None:
            continue
        x0 = json_data[name]
        group = next((g for g, line in JSON_DEFAULT_PRIOR_LINES if line.split(",")[0] == name), "main")
        if not group_active[group]:
            continue
        if name == "lum_eff" and json_data.get("lum_eff_type", 0) != 0:
            # constant luminous efficiency only used with lum_eff_type 0
            continue
        # v_init, zenith_angle and m_init would come from the data
        if name in ("v_init", "zenith_angle", "m_init") or not _sameValue(x0, run_defaults.get(name)):
            prior_lines.append(f"{name},{_fmtPriorValue(x0)},fix\t\t# from the json (run default {_fmtPriorValue(run_defaults.get(name))})")
        else:
            not_written.append(name)
    # kill velocity of the fit: the run computes one from the data that can stop strongly decelerating fireballs
    # before their last observed points (e.g. 6 km/s vs 3 km/s of the fit), then the json fit itself is rejected
    if _isPriorNumber(json_data.get("v_kill")) and "v_kill" not in in_prior:
        prior_lines.append(f"v_kill,{_fmtPriorValue(json_data['v_kill'])},fix\t\t# from the json (the run computes it from the data otherwise)")
    # P_0m of the manual fit: the data magnitudes are converted with the same P_0m as the fit (a .camera file still has priority)
    if _isPriorNumber(json_data.get("P_0m")) and json_data["P_0m"] > 0 and "P_0m" not in in_prior:
        prior_lines.append(f"P_0m,{_fmtPriorValue(json_data['P_0m'])},fix\t\t# from the json (same P_0m as the manual fit)")
    if not erosion_on:
        print("NOTE: erosion_on is False in the json, the erosion parameters are not written")

    header = [f"# Generated by DynestyMetSim.py from {os.path.abspath(json_path)}",
              f"# on {datetime.datetime.now():%Y-%m-%d %H:%M}, template: {template_prior or 'usual lines of the priors folder'}",
              "# name var, min/sigma/alpha, max/mean/mode, options (see the .prior files in the priors folder)"]
    if not_written:
        header.append("# Same as the run default, not written: " + ", ".join(not_written))
    with open(prior_path, "w") as f:
        f.write("\n".join(header + [""] + prior_lines) + "\n")
    print(f"Prior file written: {prior_path}")
    for line in prior_lines:
        print("   ", line)

    ### .extraprior ###
    entries = json_data.get("fragmentation_entries") or []
    if entries and not json_data.get("fragmentation_on", True):
        print("NOTE: fragmentation_on is False in the json, the fragmentation entries are not used")
        entries = []
    template_blocks = _readExtraPriorTemplate(template_extraprior) if template_extraprior else []
    blocks_by_type = defaultdict(list)
    for frag_type, lines in template_blocks:
        blocks_by_type[frag_type].append(lines)

    frag_heights = [e.get("height") for e in entries if _isPriorNumber(e.get("height"))]
    extra_lines = []
    type_count = defaultdict(int)
    for entry in entries:
        frag_type = entry.get("frag_type")
        if frag_type not in JSON_FRAG_FIELDS:
            print(f"WARNING: unknown fragmentation type {frag_type} in the json, skipped")
            continue
        if entry.get("upward_only"):
            print(f"WARNING: {frag_type} at {entry.get('height')} m is upward only in the json, not supported by the prior files")
        k = type_count[frag_type]
        type_count[frag_type] += 1
        template_block = blocks_by_type[frag_type][min(k, len(blocks_by_type[frag_type]) - 1)] if blocks_by_type[frag_type] else None
        template_fields = {name: rest for name, rest, _ in (template_block or [])}

        extra_lines.append(f"- {frag_type}")
        for field in JSON_FRAG_FIELDS[frag_type]:
            x0 = entry.get(field)
            if x0 is None and field in JSON_FRAG_REQUIRED[frag_type]:
                # MetSim uses the main body value (mass index 2.0) when not given
                x0 = {"number": 1, "mass_percent": 100, "mass_index": 2.0}.get(field, json_data.get(JSON_FRAG_MAIN_VALUE.get(field)))
            if field in template_fields:
                extra_lines.append(_jsonPriorLine(field, template_fields[field], x0, n_decades=2 if "grain_mass" in field else 1))
            elif x0 is None:
                continue
            elif template_block is not None or field == "number" or entry.get(field) is None:
                # not in the template block, number, or a required value filled from the main body: fixed
                extra_lines.append(f"{field},{_fmtPriorValue(x0)},fix")
            elif field == "height":
                # +/- 3 km, not beyond the middle to the closest other fragmentation heights
                lower = [h for h in frag_heights if h < x0 - 1]
                upper = [h for h in frag_heights if h > x0 + 1]
                lo = max(x0 - 3000, (x0 + max(lower))/2) if lower else x0 - 3000
                hi = min(x0 + 3000, (x0 + min(upper))/2) if upper else x0 + 3000
                extra_lines.append(f"height,{_fmtPriorValue(lo)},{_fmtPriorValue(hi)}")
            else:
                extra_lines.append(_jsonPriorLine(field, splitTopLevelCommas(JSON_DEFAULT_FRAG_RANGES[field]), x0,
                                                  n_decades=2 if "grain_mass" in field else 1))
        # template lines of parameters that are not inputs of this type are copied
        for name, rest, _ in (template_block or []):
            if name not in JSON_FRAG_FIELDS[frag_type]:
                extra_lines.append(",".join([name] + rest))

    # template blocks beyond the json entries of their type: new fragmentations
    for frag_type, blocks in blocks_by_type.items():
        for lines in blocks[type_count[frag_type]:]:
            print(f"Template {frag_type} block beyond the json fragmentations of this type: added as a new fragmentation")
            extra_lines.append(f"- {frag_type}")
            extra_lines.extend(",".join([name] + rest) for name, rest, _ in lines)

    header = [f"# Generated by DynestyMetSim.py from {os.path.abspath(json_path)}",
              f"# on {datetime.datetime.now():%Y-%m-%d %H:%M}, template: {template_extraprior or 'usual ranges of the priors folder'}"]
    if not extra_lines:
        header.append("# No fragmentation in the json: empty on purpose (no other .extraprior is used)")
    with open(extraprior_path, "w") as f:
        f.write("\n".join(header + [""] + extra_lines) + "\n")
    print(f"Extraprior file written: {extraprior_path}")
    for line in extra_lines:
        print("   ", line)

    return prior_path, extraprior_path


def findWakeSignalExtent(x, y, peak_fraction=0.05, buffer_m=20.0,
                             smooth_window=7, min_tail_points=10):
                # fit smooth gaussian to wake profile find cut off for noise
    order = np.argsort(x)[::-1]  # head first, tail last
    x_s = x[order]
    y_s = y[order]

    # Clean NaN/Inf
    ok = np.isfinite(x_s) & np.isfinite(y_s)
    x_s = x_s[ok]
    y_s = y_s[ok]

    if len(x_s) < smooth_window + 2:
        # Too few points — fall back to fixed threshold
        return np.min(x_s), x_s[0], y_s[0], np.min(x_s)

    # Smooth to suppress pixel noise
    sw = min(smooth_window, len(y_s) // 2)
    if sw % 2 == 0:
        sw = max(3, sw - 1)
    if sw < 3:
        sw = 3
    y_smooth = savgol_filter(y_s, sw, polyorder=2)

    # Find peak
    peak_idx = np.argmax(y_smooth)
    peak_x = x_s[peak_idx]
    peak_y = y_smooth[peak_idx]

    if peak_y <= 0:
        # No real signal — everything is noise
        return np.min(x_s), peak_x, peak_y, np.min(x_s)

    # Threshold: signal is "ended" when intensity drops below this
    threshold = peak_fraction * peak_y

    # Walk from peak toward the tail (decreasing x)
    # Find the first point beyond the peak where y_smooth < threshold
    tail_region = np.arange(peak_idx, len(x_s))
    below_threshold = y_smooth[tail_region] < threshold

    if np.any(below_threshold):
        # First crossing
        drop_idx = tail_region[np.argmax(below_threshold)]
        drop_x = x_s[drop_idx]
    else:
        # Signal never drops below threshold — use the end of the array
        drop_x = x_s[-1]

    # Add buffer
    noise_start_x = drop_x - buffer_m

    # Check we have enough points in the noise region
    noise_mask = x_s <= noise_start_x
    n_noise = np.sum(noise_mask)

    if n_noise < min_tail_points:
        # Not enough points — reduce the buffer or use what we have
        # Try with no buffer
        noise_start_x = drop_x
        noise_mask = x_s <= noise_start_x
        n_noise = np.sum(noise_mask)

        if n_noise < min_tail_points:
            # Still not enough — use the last min_tail_points
            if len(x_s) >= min_tail_points:
                noise_start_x = x_s[-min_tail_points]
            else:
                noise_start_x = x_s[-1]

    return noise_start_x, peak_x, peak_y, drop_x


def computeWakeNoiseXAltitude(
    wake_containers,
    site_id=None,
    x_threshold=-100.0,
    tail_len=100.0,
    poly_order=2,
    keep_percent=95.0,
    min_points=8,
    use_plot_convention=True,
    save_plots=False,
    output_dir=None,
    region_method="threshold",   # ADDED: 'threshold' (current) or 'adaptive'
    peak_fraction=0.05,           # ADDED: adaptive signal-end threshold (frac of peak)
    buffer_m=20.0, ):             # ADDED: adaptive back-off past signal end (m)
    """
    Compute per-altitude noise from wake_containers by:
    1) selecting the 'noise region' (x <= x_threshold; else last tail_len of x-range),
    2) fitting a polynomial to intensity vs x,
    3) using trimmed median absolute residual as noise.

    Args:
        wake_containers: list of WakeContainter (WMPL)
        site_id: int or None
        x_threshold: float, e.g. -100 (meters)
        tail_len: float, used if x_threshold not covered
        poly_order: int (2 for quadratic)
        keep_percent: float, e.g. 95 -> keep central 95% residuals
        min_points: minimum points needed to fit; else fallback
        use_plot_convention: bool
            - True  => x = -leading_frag_length (matches your plotting convention in overview)
            - False => x = leading_frag_length (raw)

    Returns:
        results: list of dicts with keys:
            ht_m, ht_km, site_id, frame_n,
            noise_median_abs_resid,
            resid_percentiles, npts_total, npts_used,
            poly_coeffs (highest power first),
            region_used ("threshold", "adaptive", or a fallback),
            noise_start_x (negative plot-coordinate where the noise begins),
            logl_len_max (positive wake length used by the likelihood)
        overall_noise: robust median across altitudes (median of per-altitude noise)

    The computed values are also attached directly to each wake container as
    ``noise_wake``, ``noise_region_start_x``, and ``logl_len_max``.
    """

    # Filter by site if requested
    if site_id is not None:
        wake_containers = [wc for wc in wake_containers if int(wc.site_id) == int(site_id)]

    if not wake_containers:
        raise ValueError("No wake_containers available after filtering.")

    # Percentile cut for trimming outliers
    lo = (100.0 - keep_percent) / 2.0
    hi = 100.0 - lo

    results = []

    for wc in wake_containers:
        # Altitude for this wake (WMPL uses points[0].ht as container height)
        ht_m = float(wc.points[0].ht) if wc.points else np.nan

        # Build x,y
        if use_plot_convention:
            x = np.array([-pt.leading_frag_length for pt in wc.points], dtype=float)
        else:
            x = np.array([pt.leading_frag_length for pt in wc.points], dtype=float)

        y = np.array([pt.intens_sum for pt in wc.points], dtype=float)

        # Clean
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]

        # Determine the signal/noise boundary independently from the polynomial
        # fit. The same boundary is used as the wake likelihood cutoff.
        if x.size:
            if region_method == "adaptive":
                noise_start_x = findWakeSignalExtent(
                    x, y, peak_fraction=peak_fraction, buffer_m=buffer_m
                )[0]
            else:
                noise_start_x = float(x_threshold)
            logl_len_max = abs(float(noise_start_x))
        else:
            noise_start_x = np.nan
            logl_len_max = np.nan

        if x.size < max(min_points, poly_order + 2):
            # Not enough points -> skip or fallback
            # Fallback: robust scale of y (trimmed)
            if x.size == 0:
                continue
            y_lo, y_hi = np.percentile(y, [lo, hi])
            y_trim = y[(y >= y_lo) & (y <= y_hi)]
            noise = float(np.median(np.abs(y_trim - np.median(y_trim))))
            results.append({
                "ht_m": ht_m,
                "ht_km": ht_m / 1000.0,
                "site_id": int(wc.site_id),
                "frame_n": int(wc.frame_n),
                "noise_median_abs_resid": noise,
                "resid_percentiles": (np.nan, np.nan),
                "npts_total": int(ok.sum()),
                "npts_used": int(y_trim.size),
                "poly_coeffs": None,
                "region_used": "fallback_trimmed_y",
                "noise_start_x": float(noise_start_x) if np.isfinite(noise_start_x) else np.nan,
                "logl_len_max": float(logl_len_max) if np.isfinite(logl_len_max) else np.nan,
            })
            continue

        # --- Choose noise region ---
        x_min = float(np.min(x))

        if region_method == "adaptive":
            # Everything beyond the already-computed signal end is noise.
            mask = x <= noise_start_x
            region_used = "adaptive"
        else:
            # UNCHANGED original logic (now under else):
            # Primary: x <= x_threshold
            mask_thr = x <= x_threshold

            if np.any(mask_thr):
                mask = mask_thr
                region_used = "threshold"
            else:
                # Fallback: last tail_len of available x-range at the most-negative end:
                # take x in [x_min, x_min + tail_len]
                mask = x <= (x_min + tail_len)
                region_used = "tail"

        xr, yr = x[mask], y[mask]

        # Ensure enough points to fit
        if xr.size < max(min_points, poly_order + 2):
            # Expand tail if needed
            mask = x <= (x_min + max(tail_len, 2 * tail_len))
            xr, yr = x[mask], y[mask]
            region_used = "tail_expanded"

        if xr.size < max(min_points, poly_order + 2):
            # Still not enough -> fallback robust on yr
            y_lo, y_hi = np.percentile(yr, [lo, hi]) if yr.size else (np.nan, np.nan)
            y_trim = yr[(yr >= y_lo) & (yr <= y_hi)] if yr.size else np.array([])
            noise = float(np.median(np.abs(y_trim - np.median(y_trim)))) if y_trim.size else np.nan
            results.append({
                "ht_m": ht_m,
                "ht_km": ht_m / 1000.0,
                "site_id": int(wc.site_id),
                "frame_n": int(wc.frame_n),
                "noise_median_abs_resid": noise,
                "resid_percentiles": (np.nan, np.nan),
                "npts_total": int(ok.sum()),
                "npts_used": int(y_trim.size),
                "poly_coeffs": None,
                "region_used": "fallback_trimmed_y",
                "noise_start_x": float(noise_start_x) if np.isfinite(noise_start_x) else np.nan,
                "logl_len_max": float(logl_len_max) if np.isfinite(logl_len_max) else np.nan,
            })
            continue

        # --- Fit polynomial on region ---
        # Sort by x for numerical stability (not required but nice)
        idx = np.argsort(xr)
        xr, yr = xr[idx], yr[idx]

        coeffs = np.polyfit(xr, yr, deg=poly_order)
        yhat = np.polyval(coeffs, xr)
        resid = yr - yhat

        # --- Trim outliers of residuals ---
        r_lo, r_hi = np.percentile(resid, [lo, hi])
        resid_trim = resid[(resid >= r_lo) & (resid <= r_hi)]

        # Noise = median absolute residual (robust)
        noise = float(np.median(np.abs(resid_trim))) if resid_trim.size else float(np.median(np.abs(resid)))

        if save_plots:
            # Diagnostic plot make a second plot with the distribution of residuals and the thresholds
            plt.figure(figsize=(6, 4))
            plt.subplot(1, 2, 1)
            plt.scatter(x, y, color="gray", s=10, label="Data")
            plt.scatter(xr, yr, color="blue", s=20, label="Fit region")
            x_fit = np.linspace(np.min(xr), np.max(xr), 200)
            y_fit = np.polyval(coeffs, x_fit)
            plt.plot(x_fit, y_fit, color="red", linewidth=2, label="Poly fit")
            plt.suptitle(f"Wake noise at ht={ht_m/1000:.2f} km\nNoise={noise:.4f}") # , Region={region_used}
            plt.xlabel("Length [m]")
            plt.ylabel("Intensity [ADUs]")
            # invert x-axis
            plt.gca().invert_xaxis()
            plt.legend()
            plt.subplot(1, 2, 2)
            # put the residuals and the width of the bars is the same as the bin size of the histogram
            plt.hist(resid, bins=30, color="blue", alpha=0.7, label="Residuals")
            # put a red line in the center
            plt.axvline(0, color="red", linestyle="-", label="Zero resid")
            # put in the x axis label
            plt.xlabel("Residual intensity [ADUs]")
            plt.ylabel("Count")
            # make space so that count is not on the other plot
            plt.tight_layout()
            # plt.title("Residuals distribution")
            # plt.legend()
            plot_path = os.path.join(output_dir or "noise_wake_plots", f"noise_wake_ht_{int(ht_m)}m_site_{wc.site_id}_frame_{wc.frame_n}.png")
            os.makedirs(os.path.dirname(plot_path), exist_ok=True)
            plt.savefig(plot_path, dpi=200)
            plt.close()
            # print("Saved wake noise plot:", plot_path)

        results.append({
            "ht_m": ht_m,
            "ht_km": ht_m / 1000.0,
            "site_id": int(wc.site_id),
            "frame_n": int(wc.frame_n),
            "noise_median_abs_resid": noise,
            "resid_percentiles": (float(r_lo), float(r_hi)),
            "npts_total": int(ok.sum()),
            "npts_used": int(resid_trim.size),
            "poly_coeffs": [float(c) for c in coeffs],  # [a,b,c] for quadratic
            "region_used": region_used,
            "noise_start_x": float(noise_start_x),
            "logl_len_max": float(logl_len_max),
        })

    # Overall robust noise summary across altitudes
    noises = np.array([r["noise_median_abs_resid"] for r in results], dtype=float)
    altitudes_noise = np.array([r["ht_m"] for r in results], dtype=float)
    altitudes_noise = altitudes_noise[np.isfinite(noises)]
    noises = noises[np.isfinite(noises)]
    overall_noise = float(np.median(noises)) if noises.size else np.nan

    _attachWakeAnalysisToContainers(wake_containers, results, region_method)

    if save_plots:
        print(f"saved all noise fit in: {output_dir}")

    return results, overall_noise, noises, altitudes_noise



class autoSetupDynestyFiles:
    """
    Automatically prepares .dynesty output filenames and associated prior configurations
    for meteor observation data, supporting both single files and large directory trees
    with multiple observations and multi-camera clusters.

    Key Features:
    1. Flexible Input Handling:
       - Accepts either a single file or a directory as input.
       - Recursively traverses directories to locate `.pickle` files containing trajectory data.
       - Groups files into meteor clusters based on time proximity (within 1 second) and camera station overlap.
       - Clusters are constructed with preference for files already containing all stations. Otherwise, unique subsets are used.

    2. Dynesty File and Output Management:
       - For each cluster or file, constructs a corresponding `.dynesty` output file.
       - If a `.dynesty` file exists:
         - It is reused if `resume=True`.
         - A new version with an incrementing suffix (_n1, _n2, ...) is created if `resume=False`.
       - Output directories are organized by meteor base name. If an `output_dir` is provided, a subfolder is created there; otherwise, results remain in the same folder.

    3. Prior Configuration:
       - If a valid `prior_file` is given, it is applied to all observations.
       - Otherwise, the code searches the input file's directory for a `.prior` file.
       - If no prior is found, default values are used.
       - Additional support for reading prior noise estimates (lag and luminosity) from `.prior` files.

    4. Multi-Camera and Observation Instance Management:
       - Supports merging multiple `.pickle` files from different cameras into a single observation instance.
       - For each meteor, stores:
         - `.dynesty` file path
         - Input pickle file(s)
         - Prior bounds and flags
         - Output folder
         - Path to associated `report.txt` (or `report_sim.txt`) for IAU identification
         - Fully initialized `Observation Data` instance, accessible via `obsInstance(base_name)`

    This class streamlines the processing of diverse meteor datasets by automatically grouping observations, assigning priors, and managing file I/O in a reproducible way, enabling large-scale nested sampling analysis on multi-camera meteor networks.
    """

    def __init__(self, input_dir_or_file, prior_file="", resume=False, output_dir="", use_all_cameras=False,
                 pick_position=0, extraprior_file="", noise_wake_limit=-100, region_method="threshold",
                 sampler=None, lum_noise_method="auto", force_wake=False, camera_file=""):
        """ Initialize the autoSetupDynestyFiles class.

        Arguments:
            input_dir_or_file: [str] Path to the input directory or file.

        Keyword arguments:
            prior_file: [str] Path to the prior file. Empty string by default.
            resume: [bool] Flag to resume a previous run. False by default.
            output_dir: [str] Path to the output directory. Empty string by default.
            use_all_cameras: [bool] Flag to use all cameras. False by default.
            pick_position: [float] Pick position in the meteor frame, from 0 (leading edge) to 1 (trailing
                edge), 0.5 for the centroid. 0 by default.
            extraprior_file: [str] Path to an extra prior file. Empty string by default.
            noise_wake_limit: [int] Threshold for wake noise computation (default -100 m).
            sampler: [str] Nested sampler backend, 'dynesty' or 'nautilus'. Sets the checkpoint file suffix.
                None (default) takes an existing .dynesty or _nautilus.h5 file, .dynesty for a new run.
            lum_noise_method: [str] 'auto', 'snr' or 'scatter', how to estimate noise_lum (see ObservationData).
            force_wake: [bool] Compute the wake heights from the main trajectory, mapping the wid site IDs to
                the stations at the same site, instead of needing a pickle with the wid site IDs. False by default.
            camera_file: [str] Path to a .camera file or to a folder with one. If empty (default) the first
                .camera file in the folder of the observation is used if present, otherwise the cameras are
                picked as before.
        """
        self.camera_file = camera_file
        self.input_dir_or_file = input_dir_or_file
        self.prior_file = prior_file
        self.resume = resume
        self.output_dir = output_dir
        self.use_all_cameras = use_all_cameras
        self.pick_position = pick_position
        self.extraprior_file = extraprior_file  # to be filled if found
        self.noise_wake_limit = noise_wake_limit  # to be filled if found in prior file
        self.region_method = region_method  # ADDED: 'threshold' (default) or 'adaptive'
        self.sampler = sampler
        self.file_ext = SAMPLER_FILE_EXT[sampler or "dynesty"]  # '.dynesty' or '_nautilus.h5'
        self.lum_noise_method = lum_noise_method
        self.force_wake = force_wake

        # Prepare placeholders
        self.base_names = []        # [base_name, ...] (no extension)
        self.input_folder_file = [] # [(dynesty_file, input_file, bounds, flags_dict, fixed_values), ...]
        self.priors = []            # [used_prior_path_or_empty_string, ...]
        self.output_folders = []    # [output_folder_for_this_dynesty, ...]
        self.report_txt = []          # [report_txt_path, ...]
        self.observation_objects = {}  # {base_name: observation_instance}
        self.wake_objects = {} # {base_name: wake_container_instance, ...}

        # Kick off processing
        self.processInput()

    def processInput(self):
        """Decide if input is file or directory, build .dynesty, figure out prior, and store results."""
        if os.path.isfile(self.input_dir_or_file):
            # Single file case
            input_file = self.input_dir_or_file
            root = os.path.dirname(input_file)
            # take all the files in the folder
            files = os.listdir(root)
            self.mainDirConstructor(input_file,root,files)

        else:

            all_pickle_files = []

            # Walk through all subdirectories and find pickle files
            for root, dirs, files in os.walk(self.input_dir_or_file):
                pickle_files = [f for f in files if f.endswith('.pickle')]
                if not pickle_files:
                    continue

                # Flatten list using extend (instead of appending a list inside a list)
                all_pickle_files.extend(os.path.join(root, f) for f in pickle_files)

            print(all_pickle_files)

            # USG/CNEOS .txt input files (have 'usg' in the name), each one is a separate event
            for root, dirs, files in os.walk(self.input_dir_or_file):
                for f in files:
                    if isUSGInputFile(os.path.join(root, f)):
                        print("Found USG file:", os.path.join(root, f))
                        self.mainDirConstructor(os.path.join(root, f), root, files)

            if not all_pickle_files:
                return

            # Call function to process found pickle files
            clusters = self.combinePickleFiles(all_pickle_files)

            print(f"Found {len(clusters)} meteors in {self.input_dir_or_file}")
            for i, cluster_info in enumerate(clusters, start=1):
                # print(f"Cluster #{i}")
                print("meteor:", cluster_info['cluster_name'])
                # print("Filenames:", cluster_info['filenames'])
                print("Union stations:", cluster_info['union_stations'])
                # print("Time range:", cluster_info['jd_range'])
                # print("-----------------")

                # now check if only a single file is found in the cluster
                if len(cluster_info['filenames']) == 1:
                    input_file = cluster_info['filenames'][0]
                    root = os.path.dirname(input_file)
                    files = os.listdir(root)
                    self.mainDirConstructor(input_file,root,files)

                elif len(cluster_info['filenames']) > 1:
                    # Combine multiple files into a single observation instance
                    print("Multiple files found in the cluster. Combine them into a single observation instance.")
                    # chek if all cluster_info['filenames'] are in the same folder already
                    if all(os.path.dirname(cluster_info['filenames'][0]) == os.path.dirname(f) for f in cluster_info['filenames']):
                        root = os.path.dirname(cluster_info['filenames'][0])
                        files = os.listdir(root)
                        self.mainDirConstructor(cluster_info['filenames'],root,files,cluster_info['cluster_name'])
                    else:
                        # join self.input_dir_or_file and cluster_info['cluster_name'] to create a new folder
                        new_combined_input_folder = os.path.join(self.input_dir_or_file, cluster_info['cluster_name'])
                        # check if the folder exists
                        if os.path.exists(new_combined_input_folder):
                            root = new_combined_input_folder
                            files = os.listdir(root)
                            self.mainDirConstructor(cluster_info['filenames'],root,files,cluster_info['cluster_name'])
                        else:
                            self.mainDirConstructor(cluster_info['filenames'],new_combined_input_folder,[],cluster_info['cluster_name'])

    def makeWakeContainers(self, pickle_files):
        """
        Load wake data from wid_*.txt files in the input directory.
        Arguments:
            pickle_file: str or list of str
                Path(s) to the trajectory pickle file(s) for loading wake data.
        """

        # check if pikle_file it will be set as an array
        if not isinstance(pickle_files, list):
            pickle_files = [pickle_files]

        # try every pickle with its own station IDs first, then with -forcewake map the wid site IDs to the
        # stations at the same site (e.g. 1 -> 01T) if no pickle has them
        attempts = [(pk, False) for pk in pickle_files]
        if self.force_wake:
            attempts += [(pk, True) for pk in pickle_files]

        for pk, alias_sites in attempts:
            input_dir = os.path.dirname(pk)

            print(f"Searching for wake files in directory: {input_dir}")
            # walk in the input_dir and find all wid_*.txt files
            wake_files = []
            for root, dirs, files in os.walk(input_dir):
                for file in files:
                    if file.startswith('wid_') and file.endswith('.txt'):
                        wake_files.append(os.path.join(root, file))

            if len(wake_files) == 0:
                print("No wake files found in the input directory.")
                wake_json_files = []
                # check if file that starts with wake_data_ and ends with .json file is present
                for root, dirs, files in os.walk(input_dir):
                    for file in files:
                        if file.startswith('wake_data_') and file.endswith('.json'):
                            wake_json_files.append(os.path.join(root, file))
                # wake_json_files = [f for f in os.listdir(input_dir) if f.startswith('wake_data_') and f.endswith('.json')]
                if wake_json_files:
                    print("Found wake JSON file in the input directory.")
                    wake_json_file = os.path.join(input_dir, wake_json_files[0])
                    self.wake_containers, _ = loadWakeContainersJson(wake_json_file)
                    self.resultsXalt_wake, self.noise_wake, self.noise_wake_array, self.altitudes_noises_wake = computeWakeNoiseXAltitude(self.wake_containers, x_threshold=self.noise_wake_limit, region_method=self.region_method)
                    return
                else:
                    self.wake_containers = None
                    self.noise_wake = None
                    self.resultsXalt_wake = None
                    self.noise_wake_array = None
                    self.altitudes_noises_wake = None
                    continue

            print(f"Found {len(wake_files)} wake files in the input directory.")

            wake_containers = []
            try:
                traj = loadPickle(*os.path.split(pk))
                if hasattr(traj, "observations") and hasattr(traj, "jdt_ref") and hasattr(traj, "rbeg_ele"):
                        print(f"Loaded trajectory pickle: {pk}")
                if alias_sites:
                    traj = wakeSiteAliasTrajectory(traj, wake_files)
                for pk in wake_files:
                    try:
                        wc = loadWakeFile(traj, pk)
                        # wc = loadWakeFile_fixed(traj, fp)
                        if wc is not None:
                            wake_containers.append(wc)
                    except Exception as e:
                        print(f"\nFAILED loading {pk}: {e}")

            except Exception as e:
                    print(f"Not a trajectory / failed: {pk} ({e})")

            if not wake_containers:
                print("No valid wake files could be loaded.")
                self.wake_containers = None
                self.noise_wake = None
                self.resultsXalt_wake = None
                self.noise_wake_array = None
                self.altitudes_noises_wake = None
                continue
            else:
                print(f"Successfully loaded {len(wake_containers)} wake containers.")
                self.wake_containers = wake_containers
                self.resultsXalt_wake, self.noise_wake, self.noise_wake_array, self.altitudes_noises_wake = computeWakeNoiseXAltitude(self.wake_containers, x_threshold=self.noise_wake_limit, region_method=self.region_method)
                print(f"Initial wake noise guess: {self.noise_wake}")
                return


    def combinePickleFiles(self, all_pickle_files, time_threshold=1/86400):
        """
        Group the given pickle files by time (within `time_threshold` in JD).

        For each group (cluster):
        1) Compute the union of all stations (cameras) in that cluster.
        2) If at least one file in the cluster already has ALL stations,
            pick ONLY that/those file(s).
            Otherwise, pick all unique station sets (removing exact duplicates).
        3) Return a list of dicts, each with:
            'filenames':       the .pickle files selected for that cluster
            'union_stations':  sorted list of all stations
            'jd_range':        (min_jd, max_jd)
            'cluster_name':    string like "YYYYMMDD_HHMMSS.sss" from avg(min_jd, max_jd)
        """
        data = []
        for fullpath in all_pickle_files:
            folder, fname = os.path.split(fullpath)

            ## more optional filtering of files
            # if '_sim.pickle' in fname:
            #     print(f"Skipping simulation file: {fullpath}")
            #     continue
            # if 'Monte Carlo' in fullpath:
            #     print(f"Skipping MonteCarlo file: {fullpath}")
            #     continue
            # if '_skyfit2' in fullpath:
            #     print(f"Skipping skyfit2 file: {fullpath}")
            #     continue

            try:
                traj = loadPickle(folder, fname)  # your existing load function
            except Exception as e:
                print(f"Cannot load pickle {fullpath}: {e}")
                continue

            if not hasattr(traj, 'orbit'):
                print(f"Trajectory data not found in {fullpath}")
                continue

            jdt_ref = getattr(traj, 'jdt_ref', None)
            if jdt_ref is None:
                print(f"No jdt_ref found in {fullpath}")
                continue

            station_ids = []
            for obs in getattr(traj, 'observations', []):
                station_ids.append(obs.station_id)

            data.append({
                'filename': fullpath,
                'jdt_ref': jdt_ref,
                'stations': frozenset(station_ids)
            })

        if not data:
            print("No valid trajectory data found.")
            return []

        # Sort by time
        df = pd.DataFrame(data).sort_values('jdt_ref').reset_index(drop=True)

        # ---------------------------------------------
        # Cluster by checking consecutive files' times
        # ---------------------------------------------
        clusters_raw = []
        current_cluster = [df.iloc[0]]

        for i in range(1, len(df)):
            curr_row = df.iloc[i]
            prev_row = current_cluster[-1]
            if abs(curr_row['jdt_ref'] - prev_row['jdt_ref']) <= time_threshold:
                current_cluster.append(curr_row)
            else:
                clusters_raw.append(current_cluster)
                current_cluster = [curr_row]

        if current_cluster:
            clusters_raw.append(current_cluster)

        # -------------------------------------------------
        # Build final clusters, check for "all cameras" file
        # -------------------------------------------------
        clusters_result = []
        for cluster_rows in clusters_raw:
            # 1) Compute the union of all stations in this cluster
            union_stations = set()
            jd_values = []
            for row in cluster_rows:
                union_stations |= row['stations']
                jd_values.append(row['jdt_ref'])

            min_jd = min(jd_values)
            max_jd = max(jd_values)
            cluster_time = []
            for jd_value in jd_values:
                # transform the jd_value to a datetime object
                timestamp = (jd_value - 2440587.5)*86400.0
                dt = datetime.datetime.utcfromtimestamp(timestamp)
                base_str = dt.strftime("%Y%m%d_%H%M%S")
                msec = dt.microsecond // 1000
                cluster_time.append(f"{base_str}.{msec:03d}")
            # put jd_values in
            avg_jd = np.mean(jd_values)
            timestamp = (avg_jd - 2440587.5)*86400.0
            avg_dt = datetime.datetime.utcfromtimestamp(timestamp)

            base_str = avg_dt.strftime("%Y%m%d_%H%M%S")
            msec = avg_dt.microsecond // 1000
            # name after the timestamp of the earliest file (e.g. 20190629_064913_trajectory.pickle and
            # 20190629_064914_trajectory_wake.pickle -> 20190629_064913) so it matches the folder and
            # the existing dynesty/backup files, the averaged JD can round to the next second
            first_file_time = re.match(r"^(\d{8}_\d{6})", os.path.basename(cluster_rows[0]['filename']))
            if first_file_time:
                base_str = first_file_time.group(1)
            # cluster_name = f"{base_str}-{msec:03d}_combined"
            cluster_name = f"{base_str}_combined"

            # 2) See if any file in cluster_rows has ALL stations
            #    i.e., row['stations'] == union_stations
            files_with_all = [r for r in cluster_rows if r['stations'] == union_stations]

            if files_with_all:
                # Keep only the FIRST file that has the entire station set
                # If you prefer the last, do [-1] instead
                chosen = files_with_all[0]
                cluster_filenames = [chosen['filename']]
            else:
                # Otherwise, keep all unique station sets
                used_station_sets = set()
                cluster_filenames = []
                for row in cluster_rows:
                    if row['stations'] not in used_station_sets:
                        used_station_sets.add(row['stations'])
                        cluster_filenames.append(row['filename'])

            clusters_result.append({
                'cluster_name': cluster_name,
                'filenames': cluster_filenames,
                'union_stations': sorted(union_stations),
                'jd_range': (cluster_time)
            })

        return clusters_result


    def mainDirConstructor(self, input_file, root, files, base_name=""):
        """ Main function to return the observation instance """

        lag_noise_prior = np.nan
        lum_noise_prior = np.nan
        noise_wake_prior = np.nan
        fps_prior = np.nan
        P_0m_prior = np.nan
        extraprior_file = self.extraprior_file

        # .prior: given path, else the first one in the folder, else generated from a MetSim fit .json in the
        # folder of the observation file(s) sharing part of its name, else the default ranges
        if os.path.isfile(self.prior_file):
            prior_path = self.prior_file
        else:
            existing_prior_list = [f for f in files if f.endswith(".prior")]
            if existing_prior_list:
                prior_path = os.path.join(root, existing_prior_list[0])
                print(f"Take the first Prior file found in the same folder as the observation file: {prior_path}")
            else:
                prior_path = ""
                metsim_json = findMetSimJSON(input_file)
                if metsim_json:
                    print(f"No prior file found, generating it from the MetSim fit json found in the folder: {metsim_json}")
                    try:
                        prior_path, extraprior_file = generatePriorsFromMetSimJSON(metsim_json,
                            template_extraprior=self.extraprior_file if os.path.isfile(self.extraprior_file) else "")
                    except Exception as e:
                        print(f"WARNING: could not generate the priors from {metsim_json} ({e}), using the default prior ranges")
                        prior_path, extraprior_file = "", self.extraprior_file
                else:
                    print("No prior file or MetSim fit json found, using the default prior ranges")

        if prior_path:
            lag_noise_prior, lum_noise_prior, noise_wake_prior, fps_prior, P_0m_prior = readSimParams(prior_path)

        if not (np.isnan(lag_noise_prior) or np.isnan(lum_noise_prior)):
            print("Found noise in prior file: lag",lag_noise_prior,"m, lum",lum_noise_prior,"J/s")
        if not np.isnan(noise_wake_prior):
            print("Found wake noise in prior file:", noise_wake_prior)

        # .camera file: given path (file or folder), else the first one in the folder of the observation file(s)
        first_input = input_file[0] if isinstance(input_file, list) else input_file
        camera_file = findCameraFile(self.camera_file, os.path.dirname(first_input))
        if camera_file:
            print(f"Using camera file: {camera_file}")

        observation_instance = ObservationData(input_file, self.use_all_cameras, lag_noise_prior,
            lum_noise_prior, noise_wake_prior, fps_prior, P_0m_prior, self.pick_position, prior_path,
            lum_noise_method=self.lum_noise_method, camera_file=camera_file)

        if observation_instance.is_usg:
            # USG light curves have no wake data
            self.wake_containers = None
            self.noise_wake = None
            self.resultsXalt_wake = None
            self.noise_wake_array = None
            self.altitudes_noises_wake = None
        else:
            self.makeWakeContainers(input_file)

        observation_instance.noise_wake = self.noise_wake
        observation_instance.resultsXalt_wake = self.resultsXalt_wake
        observation_instance.altitudes_noises_wake = self.altitudes_noises_wake
        observation_instance.noise_wake_array = self.noise_wake_array

       # check if any camera was found if not return
        if not hasattr(observation_instance,'stations_lag'):
            print("No camera found in the observation file:", input_file)
            return

        # check if new_json_file_save is present in observation_instance
        if hasattr(observation_instance, 'new_json_file_save'):
            # change the input_file to the new_json_file_save
            input_file = observation_instance.new_json_file_save


        # check if input_file is a list
        if isinstance(input_file, list):
            # take the first file in the list
            file_name_no_ext = base_name
            input_files_save = input_file
            # check if among the file_name there is one that contains _mir if so take it
            if any("_mir" in f for f in input_file):
                # take the first element of the array that contains _mir
                file_name_IAU = [f for f in input_file if "_mir" in f][0]
            else:
                # take the first element of the array
                file_name_IAU = input_file[0]
        else:
            file_name_no_ext = os.path.splitext(input_file)[0]
            input_files_save = [input_file]
            file_name_IAU = input_file

        # Get the directory where self.file_name is stored
        file_dir_IAU = os.path.dirname(file_name_IAU)

        # Define the filenames to look for
        report_file = None
        for file_name in os.listdir(file_dir_IAU):
            if file_name.endswith("report.txt"):
                print("Found report.txt file to extract IAU code")
                report_file = file_name
                break
        if report_file is None:
            for file_name in os.listdir(file_dir_IAU):
                if file_name.endswith("report_sim.txt"):
                    print("Found report_sim.txt file to extract IAU code")
                    report_file = file_name
                    break
        # If no report file is found, return None
        if report_file is None:
            print("No report .txt file found in the directory")
            report_file = ''

        possible_dynesty = os.path.join(root, file_name_no_ext + self.file_ext)

        # Check for an existing .dynesty in the same folder, also named with or without '_combined'
        # (sampler not given: either a .dynesty or a _nautilus.h5, dynesty first)
        sampler_exts = [self.file_ext] if self.sampler else list(SAMPLER_FILE_EXT.values())
        existing_dynesty = next((path for path in (findCombinedNameVariant(root, os.path.basename(file_name_no_ext), ext)
                                                   for ext in sampler_exts) if path), None)
        if existing_dynesty is not None:
            if self.resume:
                dynesty_file = existing_dynesty
            else:
                dynesty_file = self.constructNewDynestyName(existing_dynesty)
        else:
            # No .dynesty => create from .pickle base name
            dynesty_file = possible_dynesty

        bounds, flags_dict, fixed_values = loadPriorsAndGenerateBounds(observation_instance,prior_path)

        # if given (or generated from the MetSim json) open the extra prior file and append the bounds, flags_dict, fixed_values
        if os.path.isfile(extraprior_file):
            bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(observation_instance,bounds, flags_dict, fixed_values, file_path=extraprior_file)
            # if extraprior_file is find then add the path to the prior_path as an array of strings but since is a single file, it will need to be exteded
            prior_path = [prior_path, extraprior_file]
        else:
            # Look for local .extraprior
            existing_extraprior_list = [f for f in files if f.endswith(".extraprior")]
            if existing_extraprior_list:
                extraprior_path = os.path.join(root, existing_extraprior_list[0])
                # print the prior path has been found
                print(f"Take the first extraprior file found in the same folder as the observation file: {extraprior_path}")
                bounds, flags_dict, fixed_values = appendExtraPriorsToBounds(observation_instance,bounds, flags_dict, fixed_values, file_path=extraprior_path)
                prior_path = [prior_path, extraprior_path]

        if base_name == "":
            base_name = self.extractBaseName(input_file)

        if self.output_dir=="":
            # # if root do not exist create it
            # if not os.path.exists(root):
            #     os.makedirs(root)
            # Output folder is not specified
            output_folder = root
        else:
            # Output folder is specified
            output_folder = os.path.join(self.output_dir, base_name)
            # if not os.path.exists(output_folder):
            #     os.makedirs(output_folder)

        # Store results
        self.base_names.append(base_name)
        self.input_folder_file.append((dynesty_file, input_files_save, bounds, flags_dict, fixed_values))
        self.priors.append(prior_path)
        self.output_folders.append(output_folder)
        self.report_txt.append(os.path.join(file_dir_IAU, report_file))
        self.observation_objects[base_name] = observation_instance
        self.wake_objects[base_name] = self.wake_containers

    def wakeInstance(self, base_name):
        """Return the observation instance corresponding to a specific base name."""
        return self.wake_objects.get(base_name, None)

    def obsInstance(self, base_name):
        """Return the observation instance corresponding to a specific base name."""
        return self.observation_objects.get(base_name, None)

    def extractBaseName(self, file_path):
        """ Extract the base name (timestamp) from a file path.

        Arguments:
            file_path: [str] Full path or filename of the file.

        Return:
            base_name: [str] Extracted base name (e.g. "YYYYMMDD_HHMMSS") or filename without extension.

        """
        filename = os.path.basename(file_path)  # Extract just the file name
        name_without_ext, _ = os.path.splitext(filename)  # Remove extension

        # Define regex pattern for YYYYMMDD_HHMMSS
        pattern = r"^(\d{8}_\d{6})"

        # Try to match the pattern
        match = re.match(pattern, name_without_ext)
        if match:
            return match.group(1)  # Return only the matched timestamp
        else:
            return name_without_ext  # Return the full name if no match

    def findPriorFile(self, folder):
        """Return the first .prior file found, or None if none."""
        for f in os.listdir(folder):
            if f.endswith(".prior"):
                return os.path.join(folder, f)
        return None

    def constructNewDynestyName(self, existing_dynesty_path):
        """ Generate a new unique filename to avoid overwriting an existing file.

        Appends _n1, _n2, etc. to the base name until no file collision occurs.

        Arguments:
            existing_dynesty_path: [str] The original path of the .dynesty file.

        Return:
            new_path: [str] A unique path that does not exist on the filesystem.

        """
        folder = os.path.dirname(existing_dynesty_path)
        ext = SAMPLER_FILE_EXT[samplerFromFile(existing_dynesty_path)]
        base = os.path.basename(existing_dynesty_path)[:-len(ext)]

        counter = 1
        while True:
            new_name = f"{base}_n{counter}{ext}"
            new_path = os.path.join(folder, new_name)
            if not os.path.exists(new_path):
                return new_path
            counter += 1


###############################################################################
# Function: run simulations
###############################################################################

def constructConstants(parameter_guess, real_event, var_names, fix_var, dir_path="", file_name=""):
    """ Construct the constants object for the simulation from the input parameters.

    Arguments:
        parameter_guess: [list/ndarray] List of parameter values (sampled).
        real_event: [object] Object containing the real event data (e.g. initial velocity, density coeffs).
        var_names: [list] List of variable names corresponding to `parameter_guess`.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        dir_path: [str] Directory path to save the constants. Empty string by default.
        file_name: [str] Filename to save the constants. Empty string by default.

    Return:
        const_nominal: [object] Constants object populated with the simulation parameters.

    """

    # Load the nominal simulation parameters
    const_nominal = Constants()
    const_nominal.dens_co = np.array(const_nominal.dens_co)

    dens_co=real_event.dens_co

    ### Calculate atmosphere density coeffs (down to the bottom observed height, limit to 15 km) ###

    # Assign the density coefficients
    const_nominal.dens_co = dens_co

    # # Turn on plotting of LCs of individual fragments
    # const_nominal.fragmentation_show_individual_lcs = True

    # if the real_event has an initial velocity lower than 30000 set "dt": 0.005 to "dt": 0.01
    const_nominal.dt = real_event.dt
    # 2 for USG fireballs, MetSim default otherwise (set with dt in the main setup)
    const_nominal.erosion_bins_per_10mass = getattr(real_event, "erosion_bins_per_10mass", const_nominal.erosion_bins_per_10mass)

    const_nominal.P_0m = real_event.P_0m

    const_nominal.disruption_on = real_event.disruption_on

    const_nominal.lum_eff_type = real_event.lum_eff_type

    # Minimum height [m]
    const_nominal.h_kill = real_event.h_kill

    # minim velocity [m/s]
    const_nominal.v_kill = real_event.v_kill

    # # Initial meteoroid height [m]
    # const_nominal.h_init = 180000

    const_nominal.wake_psf = real_event.wake_psf
    const_nominal.wake_heights = real_event.wake_heights

    # create a dictionary for var_names_frag and take the associated parameter_guess[i]
    var_dic_guess = {var_names: parameter_guess[i] for i, var_names in enumerate(var_names)}
    # print("var_dic_guess:", var_dic_guess)
    # regex for fragmentation variables
    fragmentation_regex = r'_([A-Z]{1,2})\d+'
    # from var_dic_guess take the variables that match the fragmentation_regex and create a new dictionary
    var_frag_dic = {var: var_dic_guess[var] for var in var_dic_guess if re.search(fragmentation_regex, var)}
    # print("var_frag_dic:", var_frag_dic)
    var_dic = {var: var_dic_guess[var] for var in var_dic_guess if var not in var_frag_dic}
    # print("var_dic:", var_dic)

    # Separate fragmentation fixed values from fix_var dictionary
    fix_var_frag_dic = {var: fix_var[var] for var in fix_var if re.search(fragmentation_regex, var)}
    # print("fix_var_frag_dic:", fix_var_frag_dic)
    fix_var = {var: fix_var[var] for var in fix_var if var not in fix_var_frag_dic}
    # print("fix_var:", fix_var)

    # # for loop for the var_cost that also give a number from 0 to the length of the var_cost
    # for i, var in enumerate(var_names):
    #     const_nominal.__dict__[var] = parameter_guess[i]

    var_guess_dic = list(var_dic.keys())
    # for loop for the fix_var that also give a number from 0 to the length of the fix_var
    for i, var in enumerate(var_guess_dic):
        const_nominal.__dict__[var] = var_dic[var]

    # first chack if fix_var is not {}
    if fix_var:
        var_names_fix = list(fix_var.keys())
        # for loop for the fix_var that also give a number from 0 to the length of the fix_var
        for i, var in enumerate(var_names_fix):
            const_nominal.__dict__[var] = fix_var[var]

    # If a second-stage property is not explicitly sampled or fixed,
    # inherit the corresponding first-stage value.
    inherited_change_parameters = {
        "erosion_coeff_change": "erosion_coeff",
        "erosion_rho_change": "rho",
        "erosion_sigma_change": "sigma",
    }

    for change_parameter, base_parameter in inherited_change_parameters.items():

        if change_parameter in var_dic or change_parameter in fix_var:
            continue

        const_nominal.__dict__[change_parameter] = copy.deepcopy(
            const_nominal.__dict__[base_parameter]
        )

    # fuse var_frag_dic and fix_var_frag_dic
    if var_frag_dic or fix_var_frag_dic:
        combined_frag_dic = {}
        combined_frag_dic.update(var_frag_dic)       # keep sampled variables (e.g., height_EF0)
        combined_frag_dic.update(fix_var_frag_dic)   # fixed values override if duplicated
        # use the function thaht add them in the const_nominal
        const_nominal = addFragToConst(const_nominal, combined_frag_dic)

    # check if const_nominal.wake_psf is a list and if it is not, make it a list with a single element
    if not isinstance(const_nominal.wake_psf, list):
        const_nominal.wake_psf = [const_nominal.wake_psf]

    if dir_path!="" and file_name!="":
        _, _, _ = runSimulation(const_nominal, compute_wake=False) # completes the some fields in const_nominal that will be saved
        saveConstants(const_nominal, dir_path, file_name)

    return const_nominal

def runSimulationDynesty(parameter_guess, real_event, var_names, fix_var, flag_wake=False):
    """ Run the MetSim simulation with the given parameters.

    Arguments:
        parameter_guess: [list/ndarray] List of parameter values (sampled).
        real_event: [object] Object containing the real event data (e.g. observation data).
        var_names: [list] List of variable names corresponding to `parameter_guess`.
        fix_var: [dict] Dictionary of fixed variables.

    Return:
        simulation_MetSim_object: [object] SimulationResults object containing the simulation results.

    """

    # Build and validate the constants before entering the Cython integrator.
    const_nominal = constructConstants(parameter_guess, real_event, var_names, fix_var)
    validateMetSimConstants(const_nominal)

    # Do not replace a failed sample with an unrelated nominal simulation.
    # The likelihood wrapper will reject recoverable numerical failures with -inf.
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        frag_main, results_list, wake_results = runSimulation(
            const_nominal, compute_wake=flag_wake
        )

    if results_list is None or len(results_list) == 0:
        raise InvalidMetSimSample("MetSim returned an empty results list")

    simulation_MetSim_object = SimulationResults(
        const_nominal, frag_main, results_list, wake_results
    )

    required_arrays = (
        "time_arr", "leading_frag_height_arr", "leading_frag_vel_arr",
        "leading_frag_length_arr", "luminosity_arr",
    )
    for name in required_arrays:
        array = np.asarray(getattr(simulation_MetSim_object, name, []), dtype=float)
        if array.size == 0 or not np.any(np.isfinite(array)):
            raise InvalidMetSimSample(f"MetSim returned no finite values in {name}")

    return simulation_MetSim_object

def addFragToConst(const_nominal, var_frag_dic):
    """ Add fragmentation variables from the dictionary into the constants object.

    Organizes variables by fragmentation type and index, creates FragmentationEntry objects,
    and appends them to the constants object.

    Arguments:
        const_nominal: [object] Constants object to be updated.
        var_frag_dic: [dict] Dictionary of fragmentation variables (e.g. {'height_M0': 90000, ...}).

    Return:
        const_nominal: [object] Updated Constants object.

    """

    frag_entries = {}

    # Group variables by fragment key (e.g., 'M0', 'EF1')
    for var_name, value in var_frag_dic.items():
        match = re.search(r'_([A-Z]{1,2})(\d+)$', var_name)
        if match:
            frag_type = match.group(1)  # 'M', 'A', 'EF', 'D', 'F'
            frag_index = int(match.group(2))
            frag_key = f"{frag_type}{frag_index}"

            if frag_key not in frag_entries:
                frag_entries[frag_key] = {"frag_type": frag_type}

            # Remove the suffix to get parameter name (e.g., height_M0 → height)
            match = re.match(r'^(.*)_([A-Z]{1,2}\d+)$', var_name)
            base_name = match.group(1)  # 'grain_mass_min'
            # frag_suffix = match.group(2)  # 'M0'
            # base_name = var_name[:var_name.rfind('_')] # wrong if there is _ in the base name
            frag_entries[frag_key][base_name] = value

    frag_entry_list = []

    for frag_key, frag_params in frag_entries.items():
        frag_type = frag_params["frag_type"]

        # Common parameters (initialize with None)
        height = frag_params.get("height", None)
        number = frag_params.get("number", None)
        mass_percent = frag_params.get("mass_percent", None)
        sigma = frag_params.get("sigma", None)
        gamma = frag_params.get("gamma", None)
        erosion_coeff = frag_params.get("erosion_coeff", None)
        grain_mass_min = frag_params.get("grain_mass_min", None)
        grain_mass_max = frag_params.get("grain_mass_max", None)
        mass_index = frag_params.get("mass_index", None)

        val = frag_params.get("mass_index", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            mass_index = const_nominal.erosion_mass_index
        else:
            mass_index = val
        val = frag_params.get("sigma", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            sigma = const_nominal.sigma
        else:
            sigma = val
        val = frag_params.get("gamma", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            gamma = const_nominal.gamma
        else:
            gamma = val
        val = frag_params.get("erosion_coeff", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            erosion_coeff = const_nominal.erosion_coeff
        else:
            erosion_coeff = val
        val = frag_params.get("grain_mass_min", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            grain_mass_min = const_nominal.erosion_mass_min
        else:
            grain_mass_min = val
        val = frag_params.get("grain_mass_max", None)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            grain_mass_max = const_nominal.erosion_mass_max
        else:
            grain_mass_max = val

        # check if number is not None
        if number is not None:
            # round it to the nearest integer
            number = int(round(number))

        # Now depending on frag_type, we validate required variables
        if frag_type == "M":
            # REQUIRED: height
            if height is None:
                raise ValueError(f"Missing height for Main Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="M",
                                            height=height,
                                            number=None,
                                            mass_percent=None,
                                            sigma=sigma,
                                            gamma=None,
                                            erosion_coeff=erosion_coeff,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index)
            frag_entry_list.append(frag_entry)

        elif frag_type == "A":
            if height is None:
                raise ValueError(f"Missing height for All Fragments change {frag_key}")
            frag_entry = FragmentationEntry(frag_type="A",
                                            height=height,
                                            number=None,
                                            mass_percent=None,
                                            sigma=sigma,
                                            gamma=gamma,
                                            erosion_coeff=None,
                                            grain_mass_min=None,
                                            grain_mass_max=None,
                                            mass_index=None)
            frag_entry_list.append(frag_entry)

        elif frag_type == "F":
            if height is None or number is None or mass_percent is None:
                raise ValueError(f"Missing required parameters for Single Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="F",
                                            height=height,
                                            number=number,
                                            mass_percent=mass_percent,
                                            sigma=sigma,
                                            gamma=None,
                                            erosion_coeff=None,
                                            grain_mass_min=None,
                                            grain_mass_max=None,
                                            mass_index=None)
            frag_entry_list.append(frag_entry)

        elif frag_type == "EF":
            if height is None or number is None or mass_percent is None or erosion_coeff is None or grain_mass_min is None or grain_mass_max is None or mass_index is None:
                raise ValueError(f"Missing required parameters for Eroding Fragment {frag_key}")
            frag_entry = FragmentationEntry(frag_type="EF",
                                            height=height,
                                            number=number,
                                            mass_percent=mass_percent,
                                            sigma=sigma,
                                            gamma=None,
                                            erosion_coeff=erosion_coeff,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index)
            frag_entry_list.append(frag_entry)

        elif frag_type == "D":
            if height is None or mass_percent is None or grain_mass_min is None or grain_mass_max is None:
                raise ValueError(f"Missing required parameters for Dust Release {frag_key}")
            frag_entry = FragmentationEntry(frag_type="D",
                                            height=height,
                                            number=None,
                                            mass_percent=mass_percent,
                                            sigma=None,
                                            gamma=None,
                                            erosion_coeff=None,
                                            grain_mass_min=grain_mass_min,
                                            grain_mass_max=grain_mass_max,
                                            mass_index=mass_index)
            frag_entry_list.append(frag_entry)

        else:
            raise ValueError(f"Unknown fragmentation type: {frag_type}")

    # Finalize into const_nominal
    const_nominal.fragmentation_on = True
    const_nominal.fragmentation_entries = frag_entry_list

    return const_nominal


def wakeNormalizeAlignReduce(wake_ref, wake_container_ref, peak_region=20, max_len_shift=50, normalization_method="peak", align_method="correlate", lenMax=0, interp=True):
    """ Extract the wake from the simulation results.

    Arguments:
        wake_ref: [SimulationResults object] Simulation results.
        wake_container_ref: [WakeContainer object] Wake container.

    Keyword arguments:
        peak_region: [float] Region around the peak to use for the wake normalization (m). If None, the whole
            wake will be used.
        max_len_shift: [float] Maximum length shift allowed when aligning the observed and simulated wakes (m).
            If the shift is larger than this, the wake will not be aligned.
        normalization_method: [str] Method to normalize the wake intensity. Options are "area" or "peak".
        align_method: [str] Method to align the observed and simulated wakes. Options are "correlate" or "peak".
        lenMax: [float] Maximum length of the wake to consider (m).
        interp: [bool] Whether to interpolate the simulated wake to the observed wake lengths.
    """

    # Extract the wake points from the containers
    len_ref_array = []
    wake_ref_intensity_array = []
    for wake_pt in wake_container_ref.points:
        len_ref_array.append(wake_pt.leading_frag_length)
        wake_ref_intensity_array.append(wake_pt.intens_sum)

    len_ref_array = np.array(len_ref_array)
    wake_ref_intensity_array = np.array(wake_ref_intensity_array)

    # Normalize the wake intensity so the areas are equal between the observed and simulated wakes
    if normalization_method == 'area':
        ### Normalize the wake intensity by area ###

        # Only take the points +/- peak_region m from the maximum intensity
        obslen_ref_max_intens = len_ref_array[np.argmax(wake_ref_intensity_array)]
        obslen_ref_filter = np.abs(len_ref_array - obslen_ref_max_intens) < peak_region
        obs_area_ref = np.trapz(wake_ref_intensity_array[obslen_ref_filter], len_ref_array[obslen_ref_filter])
        simlen_ref_max_intens = wake_ref.length_array[np.argmax(wake_ref.wake_luminosity_profile)]
        simlen_ref_filter = np.abs(wake_ref.length_array - simlen_ref_max_intens) < peak_region
        sim_area_ref = np.trapz(wake_ref.wake_luminosity_profile[simlen_ref_filter], wake_ref.length_array[simlen_ref_filter])

        # Normalize the observed wake intensity
        wake_ref_intensity_array = wake_ref_intensity_array*sim_area_ref/obs_area_ref

    elif normalization_method == 'peak':
        ### Normalize the wake intensity by peak luminosity ###

        simulated_peak_luminosity = np.max(wake_ref.wake_luminosity_profile)

        # Handle cases when the simulation doesn't exist
        if simulated_peak_luminosity is None:
            simulated_peak_luminosity = 0

        wake_ref_intensity_array *= simulated_peak_luminosity/np.max(wake_ref_intensity_array)


    # Align wake by peaks
    if align_method == 'peak':
        ### Align the observed and simulated wakes by their peaks ###

        # Store the max values
        simulated_peak_length = wake_ref.length_array[np.argmax(wake_ref.wake_luminosity_profile)]

        # Find the length of the peak intensity
        peak_len = len_ref_array[np.argmax(wake_ref_intensity_array)]

        # Offset lengths
        len_ref_array -= peak_len + simulated_peak_length

    elif align_method == 'correlate':
        ### Align the observed and simulated wakes by correlation ###

        # Interpolate the model values and sample them at observed points
        sim_wake_interp = scipy.interpolate.interp1d(wake_ref.length_array, \
            wake_ref.wake_luminosity_profile, bounds_error=False, fill_value=0)
        model_wake_obs_len_sample = sim_wake_interp(-len_ref_array)

        # Correlate the wakes and find the shift
        wake_shift = np.argmax(np.correlate(model_wake_obs_len_sample, wake_ref_intensity_array, \
            "full")) + 1

        # Find the index of the zero observed length
        obs_len_zero_indx = np.argmin(np.abs(len_ref_array))

        # Compute the length shift
        len_shift = len_ref_array[(obs_len_zero_indx + wake_shift)%len(model_wake_obs_len_sample)]

        # If the shift is larger than the maximum allowed, do not align the wakes
        if np.abs(len_shift) > max_len_shift:
            len_shift = 0

        # Add the offset to the observed length
        len_ref_array += len_shift

    sim_wake_ref_length = wake_ref.length_array
    sim_wake_ref_luminosity = wake_ref.wake_luminosity_profile

    if lenMax != 0:
        # Limit the length array to the specified maximum length
        length_filter = (len_ref_array < lenMax) & (-len_ref_array < wake_ref.length_array.max())
        # Limit the simulated wake to the specified maximum length
        length_filter_sim = sim_wake_ref_length > -lenMax

        len_ref_array = len_ref_array[length_filter]
        wake_ref_intensity_array = wake_ref_intensity_array[length_filter]
        sim_wake_ref_length = sim_wake_ref_length[length_filter_sim]
        sim_wake_ref_luminosity = sim_wake_ref_luminosity[length_filter_sim]

    if interp == True:
        # Interpolate the simulated wake to the observed wake lengths so they have the same length array
        sim_wake_interp_final = scipy.interpolate.interp1d(sim_wake_ref_length, \
            sim_wake_ref_luminosity, bounds_error=False, fill_value=0)
        sim_wake_ref_luminosity = sim_wake_interp_final(-len_ref_array)
        sim_wake_ref_length = -len_ref_array

    return (
        sim_wake_ref_length, sim_wake_ref_luminosity, # Return the simulated wake at the ref ht
        -len_ref_array, wake_ref_intensity_array # Return the observed wake at the ref ht
    )



###############################################################################
# Function: dynesty
###############################################################################


class InvalidMetSimSample(ValueError):
    """A physically invalid or numerically unstable MetSim parameter sample."""


_SIM_FAILURE_COUNTS = defaultdict(int)


def _isRecoverableMetSimError(exc):
    """Return True only for errors that indicate a bad numerical sample.

    Do not treat arbitrary exceptions as recoverable, otherwise programming
    errors can be silently hidden inside a long Dynesty run.
    """
    if isinstance(exc, (InvalidMetSimSample, FloatingPointError, OverflowError, ZeroDivisionError)):
        return True

    message = str(exc).lower()
    if isinstance(exc, TypeError):
        return ("complex" in message and "double" in message) or "non-zero imaginary" in message

    if isinstance(exc, ValueError):
        numerical_markers = (
            "math domain", "non-finite", "must be positive", "must be finite",
            "invalid metsim", "negative mass", "grain mass", "mass_percent",
        )
        return any(marker in message for marker in numerical_markers)

    return False


def _reportRejectedSample(exc, var_names, values, limit_per_error=3):
    """Print only the first few rejected samples of each error type per worker."""
    key = (type(exc).__name__, str(exc).splitlines()[0][:160])
    _SIM_FAILURE_COUNTS[key] += 1
    count = _SIM_FAILURE_COUNTS[key]
    if count > limit_per_error:
        return

    try:
        params = {name: float(value) for name, value in zip(var_names, values)}
    except Exception:
        params = dict(zip(var_names, values))

    print(
        f"Rejected MetSim sample [{count}/{limit_per_error}] "
        f"{type(exc).__name__}: {exc}; parameters={params}",
        file=sys.stderr,
        flush=True,
    )


def _requireFinitePositive(name, value, allow_zero=False):
    """Validate one optional scalar parameter."""
    if value is None:
        return
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidMetSimSample(f"{name} must be a finite scalar, got {value!r}") from exc

    if not np.isfinite(value):
        raise InvalidMetSimSample(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if value < 0:
            raise InvalidMetSimSample(f"{name} must be non-negative, got {value!r}")
    elif value <= 0:
        raise InvalidMetSimSample(f"{name} must be positive, got {value!r}")


def validateMetSimConstants(const):
    """Reject invalid constants before entering the Cython RK4 integrator."""
    for name in ("dt", "m_init", "v_init", "rho", "rho_grain",
                 "erosion_mass_min", "erosion_mass_max"):
        if hasattr(const, name):
            _requireFinitePositive(name, getattr(const, name))

    # Zero sigma/erosion can be used deliberately to disable a process, but
    # negative values are never physically meaningful.
    for name in ("sigma", "erosion_coeff"):
        if hasattr(const, name):
            _requireFinitePositive(name, getattr(const, name), allow_zero=True)

    if hasattr(const, "erosion_mass_min") and hasattr(const, "erosion_mass_max"):
        if float(const.erosion_mass_min) > float(const.erosion_mass_max):
            raise InvalidMetSimSample(
                f"erosion_mass_min ({const.erosion_mass_min}) exceeds "
                f"erosion_mass_max ({const.erosion_mass_max})"
            )

    if hasattr(const, "zenith_angle"):
        zenith_angle = float(const.zenith_angle)
        if not np.isfinite(zenith_angle) or not (0.0 <= zenith_angle <= np.pi/2):
            raise InvalidMetSimSample(
                f"zenith_angle must be in [0, pi/2] radians, got {zenith_angle}"
            )

    for index, entry in enumerate(getattr(const, "fragmentation_entries", []) or []):
        prefix = f"fragmentation_entries[{index}]"
        for name in ("height", "sigma", "erosion_coeff", "grain_mass_min",
                     "grain_mass_max", "mass_index", "gamma"):
            value = getattr(entry, name, None)
            if value is not None:
                _requireFinitePositive(f"{prefix}.{name}", value)

        number = getattr(entry, "number", None)
        if number is not None and int(number) < 1:
            raise InvalidMetSimSample(f"{prefix}.number must be at least 1, got {number}")

        mass_percent = getattr(entry, "mass_percent", None)
        if mass_percent is not None:
            mass_percent = float(mass_percent)
            if not np.isfinite(mass_percent) or not (0.0 < mass_percent <= 100.0):
                raise InvalidMetSimSample(
                    f"{prefix}.mass_percent must be in (0, 100], got {mass_percent}"
                )

        grain_min = getattr(entry, "grain_mass_min", None)
        grain_max = getattr(entry, "grain_mass_max", None)
        if grain_min is not None and grain_max is not None and float(grain_min) > float(grain_max):
            raise InvalidMetSimSample(
                f"{prefix}.grain_mass_min ({grain_min}) exceeds grain_mass_max ({grain_max})"
            )

    return const


def computeWakeLogLikelihood(simulation_results, wake_data, obs_metsim_obj,
                             normalization_method="peak", align_method="correlate",
                             return_details=False):
    """Evaluate the original, unweighted wake term on all computed wake cuts.

    Uses exactly the same nearest observed profiles, adaptive length regions,
    interpolation, normalisation, alignment and noise selection as the sampler.
    No plotting conversion or eight-height display cap is applied here.
    """
    if wake_data is None or len(wake_data) == 0:
        return {"log_likelihood": -np.inf, "n_points": 0, "per_height": []}
    # pick only the one that are not None simulation_results.wake_results
    wake_indices = [i for i, w in enumerate(simulation_results.wake_results) if w is not None]
    # # delete the ones that are not in wake_indices
    # for ii in sorted(set(range(len(simulation_results.wake_results))) - set(wake_indices), reverse=True):
    #     del simulation_results.wake_results[ii]
    log_likelihood_wake_array = np.zeros(len(wake_indices))
    per_height = []
    tot_num_values = 0
    # for each remaining simulation_results.wake_results get the height reference from the simulation results
    for jj in range(len(wake_indices)):
        # get the reference height from the simulation results
        ht_ref = simulation_results.leading_frag_height_arr[wake_indices[jj]] # sr.wake_results[len(height_fractions)-1 - i].leading_frag_length
        wake_heights = [wake_container.points[0].ht for wake_container in wake_data]

        # Find the container which are closest to reference height of the wake fraction
        ht_ref_idx = np.argmin(np.abs(np.array(wake_heights) - ht_ref))

        # Get the two containers with observations
        wake_container_ref = wake_data[ht_ref_idx]

        # Resolve the per-altitude likelihood region directly from the
        # wake container. resultsXalt_wake is only a fallback for older
        # in-memory objects that do not yet carry the metadata.
        len_max_this_height = _resolveWakeValue(
            None, wake_data, ht_ref, container_attr="logl_len_max", default=None
        )
        if len_max_this_height is None:
            len_max_values, len_max_heights = _wakeResultArrays(
                getattr(obs_metsim_obj, "resultsXalt_wake", None), "logl_len_max"
            )
            len_max_this_height = _resolveWakeValue(
                len_max_values, wake_data, ht_ref, altitudes=len_max_heights,
                default=100.0,
            )

        # Get the wake results
        (
            _, wake_lum_array, # Return the simulated wake at the ref ht
            _, obs_lum_array # Return the observed wake at the ref ht
        ) = wakeNormalizeAlignReduce(simulation_results.wake_results[wake_indices[jj]], wake_container_ref,
                                    normalization_method=normalization_method, align_method=align_method,
                                    lenMax=len_max_this_height, interp=True)

        # Use per-height noise unless noise_wake is sampled/fixed as a
        # scalar, in which case noise_wake_array is cleared above.
        if getattr(obs_metsim_obj, "noise_wake_array", None) is not None:
            noise_wake_this_height = _resolveWakeValue(
                None, wake_data, ht_ref, container_attr="noise_wake", default=None
            )
            if noise_wake_this_height is None:
                noise_wake_this_height = _resolveWakeValue(
                    obs_metsim_obj.noise_wake_array, wake_data, ht_ref,
                    altitudes=getattr(obs_metsim_obj, "altitudes_noises_wake", None),
                    default=obs_metsim_obj.noise_wake,
                )
        else:
            noise_wake_this_height = float(obs_metsim_obj.noise_wake)

        if not np.isfinite(noise_wake_this_height) or noise_wake_this_height <= 0:
            return {"log_likelihood": -np.inf, "n_points": 0, "per_height": []}

        log_likelihood_wake_array[jj] = np.nansum(-0.5*np.log(2*np.pi*noise_wake_this_height**2) - 0.5/(noise_wake_this_height**2)*(obs_lum_array - wake_lum_array) ** 2)
        n_points = int(np.sum(~np.isnan(obs_lum_array)))
        tot_num_values += n_points
        if return_details:
            per_height.append({
                "simulation_height_m": float(ht_ref),
                "observed_height_m": float(wake_container_ref.points[0].ht),
                "site_id": str(getattr(wake_container_ref, "site_id", "")),
                "n_points": n_points,
                "noise": float(noise_wake_this_height),
                "region_m": float(len_max_this_height),
                "log_likelihood": float(log_likelihood_wake_array[jj]),
            })
        # print("number of wake values:", np.sum(~np.isnan(obs_lum_array)), "log_likelihood_wake_array[jj]:", log_likelihood_wake_array[jj])
    log_likelihood_wake = np.sum(log_likelihood_wake_array)

    return {"log_likelihood": float(log_likelihood_wake),
            "n_points": int(tot_num_values), "per_height": per_height}


def logLNormalizedWeights(n_points):
    """ Weights of the log-likelihood terms normalized by their number of points (-normLogL).

    Each term k gets N_ref/N_k with N_ref the mean number of points of the terms with data: every data type has
    the same total weight and the sum of the weighted points stays the total number of points, so the posterior
    width is not inflated as with a plain 1/N_k.

    Arguments:
        n_points: [list] Number of finite points of each term.

    Return:
        weights: [list] Weight of each term (0 for terms without points).
    """
    used = [n for n in n_points if n > 0]
    if not used:
        return [0.0 for _ in n_points]
    n_ref = np.mean(used)
    return [n_ref/n if n > 0 else 0.0 for n in n_points]


def logLNormalizedSum(terms):
    """ Sum of (log_likelihood, n_points) terms weighted with logLNormalizedWeights. """
    weights = logLNormalizedWeights([n for _, n in terms])
    return float(sum(w*logl for (logl, _), w in zip(terms, weights) if w > 0))


def logLikelihoodDynesty(guess_var, obs_metsim_obj, flags_dict, fix_var, timeout=20, wake_data=None):
    """ Calculate the log-likelihood for Dynesty.

    Arguments:
        guess_var: [list/ndarray] List of parameter values (guess).
        obs_metsim_obj: [object] Observation object containing observed data.
        flags_dict: [dict] Dictionary of flags defining variable types and transformations.
        fix_var: [dict] Dictionary of fixed variables.

    Keyword arguments:
        timeout: [int] Timeout in seconds for the simulation. 20 by default.
        wake_data: [object] Wake data object None by default.

    Return:
        log_likelihood: [float] Calculated log-likelihood (or -np.inf if invalid/timeout).

    """

    # Work on a private float copy. Log transforms below must not mutate the
    # array owned by Dynesty or another caller.
    try:
        guess_var = np.asarray(guess_var, dtype=float).copy()
    except (TypeError, ValueError):
        return -np.inf

    if guess_var.ndim != 1 or guess_var.size != len(flags_dict) or not np.all(np.isfinite(guess_var)):
        return -np.inf

    # data terms used in the log-likelihood, set by resolveFitData() (default lum + lag + wake if present)
    fit_data = getattr(obs_metsim_obj, "fit_data", ("lum", "lag", "wake"))
    fit_lum = "lum" in fit_data
    fit_lag = "lag" in fit_data

    flag_wake = False
    if wake_data is not None and "wake" in fit_data:
        flag_wake = True

    align_method = "correlate"
    normalization_method = "peak"
    var_names_fix = list(fix_var.keys())
    # for loop for the fix_var that also give a number from 0 to the length of the fix_var
    for i, var_name in enumerate(var_names_fix):
        if var_name == 'noise_lag':
            obs_metsim_obj.noise_lag = fix_var[var_name]
        if var_name == 'noise_lum':
            obs_metsim_obj.noise_lum = fix_var[var_name]
        if var_name == 'noise_wake' and flag_wake:
            obs_metsim_obj.noise_wake = fix_var[var_name]
            if isinstance(obs_metsim_obj.noise_wake, str) and 'ht' in obs_metsim_obj.noise_wake:
                # special case to use a variable wake for altitudes
                obs_metsim_obj.altitudes_noises_wake = obs_metsim_obj.altitudes_noises_wake
                obs_metsim_obj.noise_wake_array = obs_metsim_obj.noise_wake_array
            else:
                obs_metsim_obj.altitudes_noises_wake = None
                obs_metsim_obj.noise_wake_array = None
        if var_name == 'wake_align' and flag_wake:
            align_method = fix_var[var_name]
        if var_name == 'wake_norm' and flag_wake:
            normalization_method = fix_var[var_name]


    var_names = list(flags_dict.keys())
    # check for each var_name in flags_dict if there is "log" in the flags_dict
    for i, var_name in enumerate(var_names):
        if 'log' in flags_dict[var_name]:
            guess_var[i] = 10 ** guess_var[i]
        if var_name == 'noise_lag':
            obs_metsim_obj.noise_lag = guess_var[i]
        if var_name == 'noise_lum':
            obs_metsim_obj.noise_lum = guess_var[i]
        if var_name == 'noise_wake' and flag_wake:
            obs_metsim_obj.noise_wake = guess_var[i]
            obs_metsim_obj.noise_wake_ht = None
            obs_metsim_obj.noise_wake_array = None

    # check if among the var_names there is a "erosion_mass_max" and if there is a "erosion_mass_min"
    if 'erosion_mass_max' in var_names and 'erosion_mass_min' in var_names:
        # check if the guess_var of the erosion_mass_max is smaller than the guess_var of the erosion_mass_min
        if guess_var[var_names.index('erosion_mass_max')] < guess_var[var_names.index('erosion_mass_min')]:
            return -np.inf  # immediately return -np.inf if times out

    # check if among the var_names there is a "erosion_mass_max" and if there is a "erosion_mass_min"
    if 'disruption_mass_max_ratio' in var_names and 'disruption_mass_min_ratio' in var_names:
        # check if the guess_var of the erosion_mass_max is smaller than the guess_var of the erosion_mass_min
        if guess_var[var_names.index('disruption_mass_max_ratio')] < guess_var[var_names.index('disruption_mass_min_ratio')]:
            return -np.inf  # immediately return -np.inf if times out

    if 'erosion_mass_max' in var_names and 'm_init' in var_names:
        # check if the guess_var of the erosion_mass_max is smaller than the guess_var of the m_init
        if guess_var[var_names.index('erosion_mass_max')] > guess_var[var_names.index('m_init')]:
            return -np.inf

    if 'erosion_height_start' in var_names and 'erosion_height_change' in var_names:
        # check if the guess_var of the erosion_height_start is smaller than the guess_var of the erosion_height_change
        if guess_var[var_names.index('erosion_height_change')] > guess_var[var_names.index('erosion_height_start')]:
            return -np.inf

    if 'erosion_rho_change' in var_names and 'rho' in var_names:
        # check if the guess_var of the erosion_height_start is smaller than the guess_var of the erosion_height_change
        if guess_var[var_names.index('rho')] > guess_var[var_names.index('erosion_rho_change')]:
            return -np.inf

    ### ONLY on LINUX ###

    try:
        if os.name == 'nt':
            # Windows has no SIGALRM; run without the Unix timeout.
            simulation_results = runSimulationDynesty(
                guess_var, obs_metsim_obj, var_names, fix_var, flag_wake=flag_wake
            )
        else:
            signal.signal(signal.SIGALRM, timeoutHandler)
            signal.alarm(timeout)
            try:
                simulation_results = runSimulationDynesty(
                    guess_var, obs_metsim_obj, var_names, fix_var, flag_wake=flag_wake
                )
            finally:
                signal.alarm(0)
    except TimeoutException as exc:
        _reportRejectedSample(exc, var_names, guess_var)
        return -np.inf
    except Exception as exc:
        if _isRecoverableMetSimError(exc):
            _reportRejectedSample(exc, var_names, guess_var)
            return -np.inf
        raise

    ### LUM CALC ###

    if fit_lum and getattr(obs_metsim_obj, "is_usg", False):
        # USG light curves extend before and after the fireball (pure noise), there the simulated luminosity is 0
        sim_ht = np.asarray(simulation_results.leading_frag_height_arr, dtype=float)
        valid = np.isfinite(sim_ht) & np.isfinite(simulation_results.luminosity_arr)
        if np.sum(valid) < 2:
            return -np.inf
        simulated_time = np.interp(obs_metsim_obj.height_lum, np.flip(sim_ht[valid]), np.flip(simulation_results.time_arr[valid]))
        if 1/obs_metsim_obj.fps_lum > simulation_results.const.dt:
            simulated_lc_intensity, _ = integrateLuminosity(simulation_results.time_arr - simulated_time[0], obs_metsim_obj.time_lum,
                simulation_results.luminosity_arr, simulation_results.const.dt, obs_metsim_obj.fps_lum, obs_metsim_obj.P_0m)
            simulated_lc_intensity = np.nan_to_num(simulated_lc_intensity, nan=0.0)
        else:
            simulated_lc_intensity = np.interp(obs_metsim_obj.height_lum, np.flip(sim_ht[valid]),
                np.flip(simulation_results.luminosity_arr[valid]), left=0.0, right=0.0)

    elif fit_lum:
        simulated_time = np.interp(obs_metsim_obj.height_lum,
                                           np.flip(simulation_results.leading_frag_height_arr),
                                           np.flip(simulation_results.time_arr))
        # check if the length of the lag_sim is the same as the length of the obs_metsim_obj.lag
        if np.sum(~np.isnan(simulated_time)) != np.sum(~np.isnan(obs_metsim_obj.time_lum)):
            return -np.inf

        # all simulated time is the time_arr subtract the first time of the simulation
        all_simulated_time = simulation_results.time_arr- simulated_time[0]#
        fps_lum_arr = getattr(obs_metsim_obj, "fps_lum_arr", None)
        if fps_lum_arr is not None:
            # .camera file: each luminosity point with the fps of its camera, integrate the frames longer than
            # the simulation time step and interpolate the others
            fps_lum_arr = np.asarray(fps_lum_arr, dtype=float)
            simulated_lc_intensity = np.interp(obs_metsim_obj.height_lum,
                                               np.flip(simulation_results.leading_frag_height_arr),
                                               np.flip(simulation_results.luminosity_arr))
            integrate_mask = (1/fps_lum_arr) > simulation_results.const.dt
            if np.any(integrate_mask):
                integrated_lum, _ = integrateLuminosity(all_simulated_time, obs_metsim_obj.time_lum[integrate_mask],
                    simulation_results.luminosity_arr, simulation_results.const.dt, fps_lum_arr[integrate_mask], obs_metsim_obj.P_0m)
                # frames after the end of the simulation emit no light (0 W)
                simulated_lc_intensity[integrate_mask] = np.nan_to_num(integrated_lum, nan=0.0)
        # find the integral of the luminosity in time in between FPS but not valid for CAMO narrowfield cameras as there is no smearing becuse it follows the meteor
        elif (1/obs_metsim_obj.fps_lum > simulation_results.const.dt): # and (not any('1T' in station for station in obs_metsim_obj.stations_lum) or not any('2T' in station for station in obs_metsim_obj.stations_lum)): # FPS is lower than the simulation time step need to integrate the luminosity
            simulated_lc_intensity, _ = integrateLuminosity(all_simulated_time,obs_metsim_obj.time_lum,simulation_results.luminosity_arr,simulation_results.const.dt,obs_metsim_obj.fps_lum,obs_metsim_obj.P_0m)
            # frames after the simulation ended are NaN: the meteor emits no light there (0 W), so they must be
            # penalized, otherwise np.nansum drops them and simulations that end early are rewarded
            simulated_lc_intensity = np.nan_to_num(simulated_lc_intensity, nan=0.0)
        else:
            # too high frame rate, just interpolate the luminosity
            simulated_lc_intensity = np.interp(obs_metsim_obj.height_lum,
                                               np.flip(simulation_results.leading_frag_height_arr),
                                               np.flip(simulation_results.luminosity_arr))
            # check if the length of the simulated_lc_intensity is the same as the length of the obs_metsim_obj.luminosity
            if np.sum(~np.isnan(simulated_lc_intensity)) != np.sum(~np.isnan(obs_metsim_obj.luminosity)):
                return -np.inf

    ### LAG CALC ###

    if fit_lag:
        lag_sim = simulation_results.leading_frag_length_arr - (obs_metsim_obj.v_init*simulation_results.time_arr)

        simulated_lag = np.interp(obs_metsim_obj.height_lag,
                                  np.flip(simulation_results.leading_frag_height_arr),
                                  np.flip(lag_sim))

        lag_sim = simulated_lag - simulated_lag[0]

        # check if the length of the lag_sim is the same as the length of the obs_metsim_obj.lag
        if np.sum(~np.isnan(lag_sim)) != np.sum(~np.isnan(obs_metsim_obj.lag)):
            return -np.inf

    if flag_wake:
        wake_score = computeWakeLogLikelihood(
            simulation_results, wake_data, obs_metsim_obj,
            normalization_method=normalization_method, align_method=align_method,
        )
        log_likelihood_wake = wake_score["log_likelihood"]
        tot_num_values = wake_score["n_points"]

    # # create a plot with the obs_metsim_obj.luminosity and simulated_lc_intensity
    # plt.figure(figsize=(12,5))
    # plt.subplot(1,2,1)
    # plt.title("Luminosity")
    # plt.plot(obs_metsim_obj.height_lum, obs_metsim_obj.luminosity, 'o', label='Observed', markersize=4)
    # plt.plot(obs_metsim_obj.height_lum, simulated_lc_intensity, '-', label='Interpolated')
    # plt.plot(obs_metsim_obj.height_lum, np.interp(obs_metsim_obj.height_lum,np.flip(simulation_results.leading_frag_height_arr),np.flip(simulation_results.luminosity_arr)), 'r--', label='Not Integrated', markersize=4)
    # plt.xlabel("Height (m)")
    # plt.ylabel("Luminosity (J/s)")
    # plt.legend()
    # plt.subplot(1,2,2)
    # plt.title("Lag")
    # plt.plot(obs_metsim_obj.height_lag, obs_metsim_obj.lag, 'o', label='Observed', markersize=4)
    # plt.plot(obs_metsim_obj.height_lag, lag_sim, '-', label='Interpolated')
    # plt.xlabel("Height (m)")
    # plt.ylabel("Lag (m)")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()

    ### Log Likelihood ###

    if getattr(obs_metsim_obj, "normalize_logl", False):
        # each data type (lum, lag, wake) weighted by N_ref/N_k so all have the same weight whatever their number of points
        terms = []
        if fit_lum:
            residual_lum = obs_metsim_obj.luminosity - simulated_lc_intensity
            terms.append((np.nansum(-0.5*np.log(2*np.pi*obs_metsim_obj.noise_lum**2) - 0.5/(obs_metsim_obj.noise_lum**2)*residual_lum**2),
                          np.sum(np.isfinite(residual_lum))))
        if fit_lag:
            residual_lag = obs_metsim_obj.lag - lag_sim
            terms.append((np.nansum(-0.5*np.log(2*np.pi*obs_metsim_obj.noise_lag**2) - 0.5/(obs_metsim_obj.noise_lag**2)*residual_lag**2),
                          np.sum(np.isfinite(residual_lag))))
        if flag_wake:
            if tot_num_values <= 0:
                return -np.inf
            terms.append((log_likelihood_wake, tot_num_values))
        log_likelihood_tot = logLNormalizedSum(terms)
        if not np.isfinite(log_likelihood_tot):
            return -np.inf
        return log_likelihood_tot

    log_likelihood_tot = 0.0
    n_lum_lag = 0
    if fit_lum:
        log_likelihood_lum = np.nansum(-0.5*np.log(2*np.pi*obs_metsim_obj.noise_lum**2) - 0.5/(obs_metsim_obj.noise_lum**2)*(obs_metsim_obj.luminosity - simulated_lc_intensity) ** 2)
        # print("log_likelihood_lum:", log_likelihood_lum)
        log_likelihood_tot += log_likelihood_lum
        n_lum_lag += len(obs_metsim_obj.luminosity)
    if fit_lag:
        log_likelihood_lag = np.nansum(-0.5*np.log(2*np.pi*obs_metsim_obj.noise_lag**2) - 0.5/(obs_metsim_obj.noise_lag**2)*(obs_metsim_obj.lag - lag_sim) ** 2)
        # print("log_likelihood_lag:", log_likelihood_lag)
        log_likelihood_tot += log_likelihood_lag
        n_lum_lag += len(obs_metsim_obj.lag)
    if flag_wake:
        # weight by the number of points in the wake to avoid overweighting the wake if there are many points
        if tot_num_values <= 0:
            return -np.inf
        # only wake fitted: no reweighting
        wake_weight = n_lum_lag/tot_num_values if n_lum_lag > 0 else 1.0
        log_likelihood_tot += wake_weight*log_likelihood_wake
        # log_likelihood_tot += ((np.max([len(obs_metsim_obj.lag),len(obs_metsim_obj.luminosity)]))/tot_num_values)*log_likelihood_wake

    if not np.isfinite(log_likelihood_tot):
        return -np.inf
    # elif logLtype=="wake":
    #     log_likelihood_tot = log_likelihood_lum + log_likelihood_lag
    #     # Wake terms at selected heights
    #     log_likelihood_wake = 0.0
    #     lambda_wake = 1.0  # weight for wake log-likelihood
    #     for idx in wake_indices:
    #         y = obs.wake_profiles[idx]       # 1D wake vector at that height
    #         s = sim.wake_profiles[idx]       # same grid; otherwise interpolate (see below)
    #         sig = obs.wake_sigma[idx]        # scalar or vector
    #         log_likelihood_wake += np.nansum(-0.5*np.log(2*np.pi*obs_metsim_obj.noise_lag**2) - 0.5/(obs_metsim_obj.noise_lag**2)*(obs_metsim_obj.wake - lag_sim) ** 2)

    #     log_likelihood_tot = log_likelihood_lum + log_likelihood_lag + lambda_wake * log_likelihood_wake

    return log_likelihood_tot


def priorDynesty(cube, bounds, flags_dict):
    """ Transform the unit cube samples to the prior distribution.

    Arguments:
        cube: [list/ndarray] Unit hypercube samples (values between 0 and 1).
        bounds: [list] List of tuples defining bounds or parameters (min/max or sigma/mean) for each variable.
        flags_dict: [dict] Dictionary of flags specifying the distribution type (e.g., 'norm', 'invgamma') for each variable.

    Return:
        x: [ndarray] Transformed parameter values in the prior space.

    """
    # Clip only exact numerical endpoints. ppf(0) and ppf(1) can produce
    # infinities for unbounded priors, which are never valid MetSim inputs.
    cube = np.asarray(cube, dtype=float)
    eps = np.finfo(float).eps
    cube_safe = np.clip(cube, eps, 1.0 - eps)
    x = cube_safe.copy()
    param_names = list(flags_dict.keys())
    i_prior=0
    for (min_or_sigma, MAX_or_mean), param_name in zip(bounds, param_names):
        # check if the flags_dict at index i is empty
        if 'norm' in flags_dict[param_name]:
            x[i_prior] = norm.ppf(cube_safe[i_prior], loc=MAX_or_mean, scale=min_or_sigma)
        elif 'invgamma' in flags_dict[param_name]:
            x[i_prior] = invgamma.ppf(cube_safe[i_prior], min_or_sigma, scale=MAX_or_mean*(min_or_sigma + 1))
        else:
            x[i_prior] = cube_safe[i_prior]*(MAX_or_mean - min_or_sigma) + min_or_sigma  # Scale and shift
        i_prior += 1

    return x


def _applyFixedNoise(obs_data, fixed_values):
    """ Copy fixed noise_lum / noise_lag values from the prior into the observation object. """
    if 'noise_lum' in fixed_values:
        obs_data.noise_lum = fixed_values['noise_lum']
        print("Fixed noise in luminosity to:", fixed_values['noise_lum'])
    if 'noise_lag' in fixed_values:
        obs_data.noise_lag = fixed_values['noise_lag']
        print("Fixed noise in lag to:", fixed_values['noise_lag'])


def dynestyMainRun(dynesty_file, obs_data, bounds, flags_dict, fixed_values, n_core=1, output_folder="",
                   pool_MPI=None, wake_data=None, print_progress=True, n_live=None):
    """ Main function to run the Dynesty nested sampling.

    Arguments:
        dynesty_file: [str] Path to the Dynesty checkpoint file.
        obs_data: [object] Observation object containing observed data.
        bounds: [list] List of tuples defining bounds or parameters for each variable.
        flags_dict: [dict] Dictionary of flags specifying the distribution type for each variable.
        fixed_values: [dict] Dictionary of fixed variables.

    Keyword arguments:
        n_core: [int] Number of CPU cores to use. 1 by default.
        output_folder: [str] Path to the output directory. Empty string by default.
        file_name: [str] Base name of the file (used for logging/naming). Empty string by default.
        log_file_path: [str] Full path to the log file. Empty string by default.
        pool_MPI: [object] MPI pool object for parallel execution. None by default.
        save_backup: [bool] Whether to save backup files. True by default.
        wake_data: [object] Wake data object for wake modeling. None by default.
    Return:
        None

    """

    print("Starting dynesty run...")
    # get variable names
    var_names = list(flags_dict.keys())
    # get the number of parameters
    ndim = len(var_names)
    print("Number of parameters:", ndim)

    _applyFixedNoise(obs_data, fixed_values)

    # Only override dynesty's default number of live points if requested
    nlive_kwargs = {} if n_live is None else {"nlive": n_live}

    # Master-only: do any setup that requires file I/O
    if (pool_MPI is None) or (pool_MPI.is_master()):
        # e.g. check if dynesty_file exists, remove old logs, etc.
        pass

    # If using MPI, set up the dynamic sampler with the pool
    if pool_MPI is not None:
        print("Using MPI for parallelization of multiple nodes")
        # =============== MPI branch ==================

        # check if file exists
        if not os.path.exists(dynesty_file):
            print("Starting new run:")
            ### NEW RUN

            # Provide logl_args and ptform_args with a single argument
            dsampler = dynesty.DynamicNestedSampler(logLikelihoodDynesty, priorDynesty, ndim,
                                                    logl_args=(obs_data, flags_dict, fixed_values, 20, wake_data),
                                                    ptform_args=(bounds, flags_dict),
                                                    sample='rslice', # nlive=1000,
                                                    pool = pool_MPI, **nlive_kwargs)
            dsampler.run_nested(print_progress=print_progress, checkpoint_file=dynesty_file)
            # dlogz_init=0.001,
        else:
            print("Resuming previous run:")
            print('Warning: make sure the number of parameters and the bounds are the same as the previous run!')

            ### RESUME:
            dsampler = dynesty.DynamicNestedSampler.restore(dynesty_file,
                                                            pool = pool_MPI)
            dsampler.run_nested(resume=True, print_progress=print_progress, checkpoint_file=dynesty_file)
                # dlogz_init=0.001,


    else:
        # =========== Normal multiprocessing ==========

        # check if file exists
        if not os.path.exists(dynesty_file):
            print("Starting new run:")
            # Start new run
            with dynesty.pool.Pool(n_core, logLikelihoodDynesty, priorDynesty,
                                logl_args=(obs_data, flags_dict, fixed_values, 20, wake_data),
                                ptform_args=(bounds, flags_dict)) as pool:
                ### NEW RUN
                dsampler = dynesty.DynamicNestedSampler(pool.loglike,
                                                        pool.prior_transform, ndim,
                                                        sample='rslice', # nlive=1000,
                                                        pool = pool, **nlive_kwargs)
                dsampler.run_nested(print_progress=print_progress, checkpoint_file=dynesty_file) #  dlogz_init=0.001,

        else:
            print("Resuming previous run:")
            print('Warning: make sure the number of parameters and the bounds are the same as the previous run!')
            # Resume previous run
            with dynesty.pool.Pool(n_core, logLikelihoodDynesty, priorDynesty,
                                logl_args=(obs_data, flags_dict, fixed_values, 20, wake_data),
                                ptform_args=(bounds, flags_dict)) as pool:
                ### RESUME:
                dsampler = dynesty.DynamicNestedSampler.restore(dynesty_file,
                                                                pool = pool)
                dsampler.run_nested(resume=True, print_progress=print_progress, checkpoint_file=dynesty_file) # dlogz_init=0.001,

    print('SUCCESS: dynesty results ready!\n')

    # check if output_folder is different from the dynesty_file folder
    if output_folder != os.path.dirname(dynesty_file):
        print("Copying dynesty file to output folder...")
        shutil.copy(dynesty_file, output_folder)
        print("dynesty file copied to:", output_folder)

    # plotDynestyResults(dsampler.results, obs_data, flags_dict, fixed_values, output_folder, base_name, log_file_path, n_core, save_backup=save_backup, finish_run=True)

    return dsampler


def nautilusMainRun(nautilus_file, obs_data, bounds, flags_dict, fixed_values, n_core=1, output_folder="",
                    pool_MPI=None, wake_data=None, print_progress=True, n_live=None):
    """ Main function to run the nautilus importance nested sampling, drop-in alternative to dynestyMainRun.

    Uses the same prior transform (priorDynesty) and likelihood (logLikelihoodDynesty) as dynesty.
    The run is checkpointed to nautilus_file (HDF5) and resumed from it if the file already exists.

    Arguments:
        nautilus_file: [str] Path to the nautilus checkpoint file (must end in .h5).
        obs_data: [object] Observation object containing observed data.
        bounds: [list] List of tuples defining bounds or parameters for each variable.
        flags_dict: [dict] Dictionary of flags specifying the distribution type for each variable.
        fixed_values: [dict] Dictionary of fixed variables.

    Keyword arguments:
        n_core: [int] Number of CPU cores to use. 1 by default.
        output_folder: [str] Path to the output directory. Empty string by default.
        pool_MPI: [object] MPI pool object for parallel execution. None by default.
        wake_data: [object] Wake data object for wake modeling. None by default.
        print_progress: [bool] Print nautilus progress. True by default.
        n_live: [int] Number of live points. None uses the nautilus default (2000).

    Return:
        results: [RestoredDynestyResults] dynesty-like results object built from the nautilus posterior.

    """

    print("Starting nautilus run...")
    ndim = len(flags_dict)
    print("Number of parameters:", ndim)

    _applyFixedNoise(obs_data, fixed_values)

    if os.path.exists(nautilus_file):
        print("Resuming previous run:")
        print('Warning: make sure the number of parameters and the bounds are the same as the previous run!')
    else:
        print("Starting new run:")

    if pool_MPI is not None:
        print("Using MPI for parallelization of multiple nodes")
        pool = pool_MPI
    else:
        # An integer makes nautilus build a multiprocessing pool that caches the likelihood (and its args) in each worker
        pool = n_core

    nlive_kwargs = {} if n_live is None else {"n_live": n_live}
    # nautilus puts positional *_args before the point (dynesty puts them after), so pass keywords
    sampler = nautilus.Sampler(priorDynesty, logLikelihoodDynesty, n_dim=ndim,
                               prior_kwargs={"bounds": bounds, "flags_dict": flags_dict},
                               likelihood_kwargs={"obs_metsim_obj": obs_data, "flags_dict": flags_dict,
                                                  "fix_var": fixed_values, "timeout": 20, "wake_data": wake_data},
                               pool=pool, filepath=nautilus_file, resume=True, **nlive_kwargs)
    try:
        sampler.run(verbose=print_progress)
    finally:
        if pool_MPI is None and sampler.pool_l is not None:
            sampler.pool_l.pool.close()
            sampler.pool_l.pool.join()

    print('SUCCESS: nautilus results ready!\n')

    if output_folder != os.path.dirname(nautilus_file):
        print("Copying nautilus file to output folder...")
        shutil.copy(nautilus_file, output_folder)
        print("nautilus file copied to:", output_folder)

    return nautilusToResults(sampler)







###############################################################################
if __name__ == "__main__":

    import argparse

    ### COMMAND LINE ARGUMENTS
    arg_parser = argparse.ArgumentParser(description="Run dynesty with optional .prior file.")

    arg_parser.add_argument('input_dir', metavar='INPUT_PATH', type=str, nargs='?', default="",
        help="Path to walk and find .pickle files and USG .txt files (with 'usg' in the name) or specific single file .pickle, .json or USG .txt file."
        "If you want multiple specific folder or files just divided them by ',' in between. "
        "Can be left out with --metsim_json to only generate the prior files.")

    arg_parser.add_argument('--output_dir', metavar='OUTPUT_DIR', type=str,
        default=r"",
        help="Where to store results. If empty, store in the input directory.")

    arg_parser.add_argument('--prior', metavar='PRIOR', type=str,
        default=r"",
        help="Path to a .prior file. If blank, we look in the .dynesty folder for other .prior files. " \
        "If no data given and none found not present resort to default built-in bounds.")

    arg_parser.add_argument('--extraprior', metavar='EXTRAPRIOR', type=str,
        default=r"",
        help="Path to an .extraprior file these are used to add more FragmentationEntry or diferent types of fragmentations. " \
        "If blank, no extraprior file will be used so will only use the prior file.")

    arg_parser.add_argument('-all','--all_cameras',
        help="If active use all data, if not only CAMO data for lag if present in pickle file. " \
        "If False, use CAMO data only for deceleration (by default is False). " \
        "When gnerating json simulations filr if False create a combination EMCCD CAMO data and if True EMCCD only",
        action="store_true")
    
    arg_parser.add_argument('-progr', '--print_progress', action="store_true",
        help="Print progress updates during the dynesty run.")

    arg_parser.add_argument('-new','--new_dynesty',
        help="If active restart a new dynesty run if not resume from existing .dynesty if found. " \
        "If False, create a new dynesty version.",
        action="store_false")

    arg_parser.add_argument('-NoBackup','--not_backup',
        help="Run all the simulation agin at th end saves the weighted mass bulk density and save a back with all the data" \
        "and creates the distribution plot takes, in general 10 more minute or more base on the number of cores available.",
        action="store_false")

    arg_parser.add_argument('-plot','--only_plot',
        help="If active only plot the results of the dynesty run, if not run dynesty and then plot all when finish.",
        action="store_true")

    arg_parser.add_argument('-NoWake','--use_wake_data',
        help="If wake data present not use it. Overridden by --fit_data if it is not 'auto'.",
        action="store_false")

    arg_parser.add_argument('-forcewake','-force_wake','--force_wake',
        help="Compute the wake heights from the main trajectory pickle mapping the wid site IDs (e.g. wid_01 -> 01T) "
        "to the stations at the same site, so no extra pickle with the wid site IDs is needed.",
        action="store_true")

    arg_parser.add_argument('--fit_data', metavar='FIT_DATA', type=str, default="auto",
        help="Data used in the log-likelihood: 'auto' (default) uses all the data available (lum, lag and wake if present), "
        "otherwise a list of lum, lag, wake e.g. \"['lum','lag']\" or lum,lag (no wake), lum (e.g. USG fireballs), wake. "
        "Overrides -NoWake. The noise of the terms not fitted is not sampled.")

    arg_parser.add_argument('--lum_noise_method', metavar='LUM_NOISE_METHOD', type=str, choices=('auto', 'snr', 'scatter'), default="auto",
        help="How to estimate noise_lum if not given in the .prior file: 'snr' SNR based (invgamma prior), "
        "'scatter' flat prior between the luminosity scatter at the start and at the end of the data, "
        "'auto' (default) snr for .pickle and scatter for USG .txt files.")

    arg_parser.add_argument('--noise_wake_limit', metavar='NOISE_WAKE_LIMIT', type=float, default=-100.0,
        help="Fixed wake x-coordinate where the noise tail begins. It is also used as the LogL cutoff when --region_method=threshold (default: -100 m).")

    arg_parser.add_argument('--region_method', metavar='REGION_METHOD', type=str, choices=('threshold', 'adaptive'), default="threshold",
        help="Method used for both the noise-estimation tail and wake LogL cutoff: 'threshold' uses --noise_wake_limit at every height; 'adaptive' estimates a separate cutoff at each height.")

    arg_parser.add_argument('--priorposteriorupdate', metavar='PRIORPOSTERIORUPDATE', type=str,
        default=r"",
        help="If active update the priors with the posteriors 95CI as new priors and create a new .prior file merging the data from this file.")

    arg_parser.add_argument('--pick_pos', metavar='PICK_POSITION_REAL', type=float, default=0.0,
        help="Pick position in the meteor frame, any value from 0 to 1: 0 for leading edge picks "
        "(default), 0.5 for the centroid of the entire meteor, 1 for the trailing edge.")

    arg_parser.add_argument('--cores', metavar='CORES', type=int, default=None,
        help="Number of cores to use. Default = all available.")

    arg_parser.add_argument('--sampler', metavar='SAMPLER', type=str, choices=tuple(SAMPLER_FILE_EXT), default=None,
        help="Nested sampling backend: 'dynesty' (checkpoint .dynesty) or 'nautilus' (checkpoint _nautilus.h5). "
        "Default = the sampler of the results file already present, dynesty if there is none. "
        "All other inputs and outputs are the same for both.")

    arg_parser.add_argument('--nlive', metavar='NLIVE', type=int, default=None,
        help="Number of live points. Default = sampler default (dynesty 500, nautilus 2000).")

    arg_parser.add_argument('-normLogL', '--normalize_logl', action="store_true",
        help="Normalize the log-likelihood terms used (lum, lag, wake) by their number of points: each term k is weighted "
        "by N_ref/N_k with N_ref the mean number of points of the terms used, so every data type has the same weight "
        "whatever its number of points (the total number of points, and so the posterior width, is kept). "
        "Without it lum and lag are not weighted and the wake is weighted by (N_lum+N_lag)/N_wake.")

    arg_parser.add_argument('--camera', metavar='CAMERA', type=str, default="",
        help="Path to a .camera file, or to a folder with one, giving for each station ID its P_0m, fps and "
        "data (lum, lag, lum,lag or none). Stations not in it are not used. If empty, the first .camera file in "
        "the folder of the observation is used if present, otherwise the cameras are picked as before (EMCCD/CAMO rules).")

    arg_parser.add_argument('--metsim_json', metavar='METSIM_JSON', type=str, default="",
        help="Path to a MetSim fit .json: generate a <json name>.prior (and .extraprior, always written so no local "
        ".extraprior is picked up) next to it centered on the json values and use them. --prior and --extraprior "
        "become templates: 'fix' keeps the json value, 'nan' gives the default range around it, x0 in an expression "
        "is the json value (e.g. erosion_coeff,x0/10,x0*10,log). Without templates the usual ranges of the priors "
        "folder are used. Values not in the templates that differ from the run default are fixed to the json value.")

    # Optional: suppress warnings
    # warnings.filterwarnings('ignore')

    # Parse
    cml_args = arg_parser.parse_args()

    if cml_args.input_dir == "" and cml_args.metsim_json == "":
        arg_parser.error("INPUT_PATH is required (it can be left out only with --metsim_json)")

    # check if the pick position is between 0 and 1
    if cml_args.pick_pos < 0 or cml_args.pick_pos > 1:
        raise ValueError("pick_position must be between 0 and 1, 0 leading edge, 0.5 centroid full meteor, 1 trailing edge.")

    setupDirAndRunDynesty(cml_args.input_dir, output_dir=cml_args.output_dir, prior=cml_args.prior, resume=cml_args.new_dynesty,
                          use_all_cameras=cml_args.all_cameras, only_plot=cml_args.only_plot, cores=cml_args.cores,
                          pick_position=cml_args.pick_pos, extraprior_file=cml_args.extraprior, save_backup=cml_args.not_backup,
                          use_wake_data=cml_args.use_wake_data, noise_wake_limit=cml_args.noise_wake_limit, region_method=cml_args.region_method,
                          priorFile_to_update_with_posteriors=cml_args.priorposteriorupdate, print_progress=cml_args.print_progress,
                          sampler=cml_args.sampler, n_live=cml_args.nlive, fit_data=cml_args.fit_data,
                          lum_noise_method=cml_args.lum_noise_method, force_wake=cml_args.force_wake,
                          normalize_logl=cml_args.normalize_logl, camera_file=cml_args.camera,
                          metsim_json=cml_args.metsim_json)

    print("\nDONE: Completed processing of all files in the input directory.\n")
