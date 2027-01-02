""" Plots and tables of the MetSim nested sampling results. """

from __future__ import print_function, division, absolute_import

import copy
import gzip
import io
import math
import multiprocessing
import os
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter as norm_kde
from scipy.stats import norm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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

from wmpl.Dynesty.Likelihood import integrateLuminosity, constructConstants, runSimulationDynesty, \
    leadingFragmentDescent, simulatedLengthsDynesty, simulatedLuminosityUSG, resolveTiedValues, \
    logLikelihoodDynesty
from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA
from wmpl.Dynesty.Wake import WAKE_LENGTH_BEHIND, WAKE_LENGTH_FRONT, WAKE_MAX_DT, bestWakeNoise, \
    matchWakes, pointSpread
from wmpl.Dynesty.Results import PROBLEM_SUFFIX, STATUS_FILE, RestoredDynestyResults
from wmpl.MetSim.GUI import loadConstants, plotLuminousEfficiency
from wmpl.MetSim.MetSimErosion import Constants, constantsToInertial
from wmpl.Utils.Physics import calcRadiatedEnergy, trapezoid


# Largest typical difference between the simulations and a USG light curve for which the mass can be used
USG_MAX_NOISE_LUM_REL = 0.3

# Smallest final mass of the main fragment which is reported (kg)
FINAL_MASS_REPORTED_MIN = 0.001

# Speed below which the ablation of a meteorite has stopped (m/s)
ABLATION_END_VELOCITY = 3000.0


def plotJSONDataVsObs(obs_data, out_folder, best_noise_lum=0, best_noise_lag=0, best_noise_lum_rel=0):
    """ Plot data from json files in the output folder against observations.
    
    The real LogL is computed with the best noise levels if provided. Initially is defined as guess.

    Arguments:
        obs_data: [object] Object containing the observational data.
        out_folder: [str] Path to the output folder.

    Keyword arguments:
        best_noise_lum: [float] Best noise level for luminosity. 0 by default.
        best_noise_lag: [float] Best noise level for lag. 0 by default.
        best_noise_lum_rel: [float] Best noise relative to the luminosity, 0 if it is not fitted. 0 by
            default.

    Return:
        None

    """

    # check if there are json files in the output folder that could be plotted
    json_files = [f for f in os.listdir(out_folder) if f.endswith('.json')]

    # delete any json file that start with obs_data_
    json_files = [f for f in json_files if not f.startswith('obs_data_')]

    # delete any json file that ends with _with_noise.json
    json_files = [f for f in json_files if not f.endswith('_with_noise.json')]

    # Skip the priors saved with the nautilus runs, and the input and the state of a run of the GUI
    json_files = [f for f in json_files if not f.endswith(('.priors.json', PROBLEM_SUFFIX, STATUS_FILE))]
    
    for const_json_name in json_files:
        print(f"Plotting simulation from json file: {const_json_name}")
        # create the full path to the json file
        const_json_file = os.path.join(out_folder, const_json_name)
        try:
            # Load the constants from the JSON files
            const_manual, const_json_manual = loadConstants(const_json_file)
            const_manual.dens_co = np.array(const_manual.dens_co)

            # Simulate each fit in the frame it was saved in, whatever the frame of the run
            obs_data = copy.copy(obs_data)
            obs_data.legacy_inertial_frame = 'v_rotation' not in const_json_manual

            # Convert constants saved relative to the ground to the inertial frame of the observations
            if not obs_data.legacy_inertial_frame:
                const_manual.v_rotation = getattr(obs_data, 'v_rotation', 0.0)
                constantsToInertial(const_manual)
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

            # Simulate the grains and the time steps as in the run if the wake is fitted
            if 'wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA):
                fixed_values_manual['erosion_grain_fractions'] = True
                fixed_values_manual['dt'] = min(const_manual.dt, WAKE_MAX_DT)

            flags_dict_manual = {"v_init": ["norm"],
                                    "zenith_angle": ["norm"]}
            guess_manual = [const_manual.v_init, const_manual.zenith_angle]
            # create a folder to save the plots from the json files
            json_plots_folder = os.path.join(out_folder, "json_plots")
            if not os.path.exists(json_plots_folder):
                os.makedirs(json_plots_folder)

            # Plot the USG light curves in time, with the likelihood for the noise of the observations
            if getattr(obs_data, 'usg_input', False):
                guess_manual.append(best_noise_lum or obs_data.noise_lum)
                flags_dict_manual["noise_lum"] = ["invgamma"]
                fixed_values_manual["noise_lum_rel"] = best_noise_lum_rel
                manual_logL = logLikelihoodDynesty(guess_manual, copy.copy(obs_data), flags_dict_manual, \
                    fixed_values_manual)
                simulation_manual = runSimulationDynesty(guess_manual, obs_data, list(flags_dict_manual), \
                    fixed_values_manual)
                plotUSGSimulation(obs_data, simulation_manual, json_plots_folder, json_name, \
                    color_sim='slategray', label_sim="LogL = {:.1f}".format(manual_logL))
                continue

            # Use the relative noise only if it was fitted
            fixed_values_manual["noise_lum_rel"] = best_noise_lum_rel

            if best_noise_lum!=0 and best_noise_lag!=0:
                guess_manual.extend([best_noise_lum, best_noise_lag])
                flags_dict_manual["noise_lum"] = ["invgamma"]
                flags_dict_manual["noise_lag"] = ["invgamma"]
            
            # compute log likelihood between obs_data and simulation_manual_MetSim_object
            manual_logL = logLikelihoodDynesty(guess_manual, obs_data, flags_dict_manual, fixed_values_manual)
            # run the simulation with the same parameters and same proecess as in run_simulation
            var_names_manual = list(flags_dict_manual.keys())
            simulation_manual_MetSim_object = runSimulationDynesty(guess_manual, obs_data, var_names_manual, fixed_values_manual)
            if best_noise_lum!=0 and best_noise_lag!=0:
                print(f"{json_name} real LogL = {manual_logL:.1f}")
                # Plot the data with residuals and the best fit
                plotSimVsObsResiduals(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL={manual_logL:.1f}')
                plotObsVsHeight(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL={manual_logL:.1f}')

            else:
                print(f"{json_name} initial guess LogL ~ {manual_logL:.1f}")
                # Plot the data with residuals and the best fit
                plotSimVsObsResiduals(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL$\\approx${manual_logL:.1f}')
                plotObsVsHeight(obs_data, simulation_manual_MetSim_object, json_plots_folder, json_name, color_sim='slategray', label_sim=f'LogL$\\approx${manual_logL:.1f}')

        except Exception as e:
            print(f"Error encountered loading json file {const_json_file}: {e}")



def valueRange(values):
    """ Find the lowest and the highest value.

    Arguments:
        values: [ndarray] The values.

    Return:
        [ndarray] The two values, NaN if there are no values, so that nothing is plotted between them.
    """

    if not len(values):
        return np.array([np.nan, np.nan])

    return np.array([np.min(values), np.max(values)])



def lagReferenceHeight(obs_data):
    """ Find the height at which the observed lag is zero.

    Arguments:
        obs_data: [object] Observations.

    Return:
        [float] The height_ref of the observations if they have it, and otherwise the height of the highest
            point of the lag, or of the light curve if there is no lag (m).
    """

    height_ref = getattr(obs_data, 'height_ref', None)
    if height_ref is not None:
        return height_ref

    height_lag = getattr(obs_data, 'height_lag', None)
    if (height_lag is None) or (len(height_lag) == 0):
        return np.max(obs_data.height_lum)

    return np.nanmax(height_lag)



def luminosityToMagnitude(luminosity, P_0m):
    """ Convert the luminosity to the absolute magnitude.

    Arguments:
        luminosity: [ndarray] Luminosity (W).
        P_0m: [float] Power of a zero-magnitude meteor (W).

    Return:
        [ndarray] Absolute magnitude, NaN where the luminosity is not positive.
    """

    luminosity = np.asarray(luminosity, dtype=np.float64)
    magnitude = np.full(luminosity.shape, np.nan)
    positive = luminosity > 0
    magnitude[positive] = -2.5*np.log10(luminosity[positive]/P_0m)

    return magnitude



def plotUSGLightCurve(obs_data, luminosity_sim=None, height_sim=None, bands_lum=None, noise=None, \
    output_folder='', file_name='', color_sim='black', label_sim='Best Fit'):
    """ Plot the observed USG light curve and the simulated one in time, and their residuals.

    Arguments:
        obs_data: [object] Observations loaded from a USG input file.

    Keyword arguments:
        luminosity_sim: [ndarray] Simulated luminosity at the observed times (W). None by default, which only
            plots the observations.
        height_sim: [ndarray] Simulated height at the observed times (m), shown above the plots. None by
            default.
        bands_lum: [dict] Quantiles of the simulated luminosity (W), see posteriorBandsVsHeightParallel. None
            by default.
        noise: [tuple of float] Constant (W) and relative noise of the simulation. None by default, which only
            shows the noise floor.
        output_folder: [str] Path to the output folder. Empty string by default.
        file_name: [str] Name of the plot. Empty string by default.
        color_sim: [str] Color of the simulation. 'black' by default.
        label_sim: [str] Label of the simulation. 'Best Fit' by default.
    """

    time = np.asarray(obs_data.time_lum)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    (ax_lum, ax_mag), (ax_lum_res, ax_mag_res) = axes

    # Convert the luminosity bands to magnitudes too
    if bands_lum is not None:
        for q_low, q_high, alpha in (("p025", "p975", 0.2), ("p16", "p84", 0.35)):
            ax_lum.fill_between(time, bands_lum[q_low], bands_lum[q_high], color='gray', alpha=alpha, \
                linewidth=0)
            ax_mag.fill_between(time, luminosityToMagnitude(bands_lum[q_low], obs_data.P_0m), \
                luminosityToMagnitude(bands_lum[q_high], obs_data.P_0m), color='gray', alpha=alpha, \
                linewidth=0)

    # Plot the observed light curve
    fitted = np.asarray(obs_data.lum_fitted)
    for points, color, label in ((fitted, 'tab:blue', str(obs_data.stations_lum[0])), \
        (~fitted, 'darkgray', "Not above the noise")):

        ax_lum.plot(time[points], obs_data.luminosity[points], '.', markersize=3, color=color, label=label)
        ax_mag.plot(time[points], obs_data.absolute_magnitudes[points], '.', markersize=3, color=color)

    # Show the noise floor and the upper limit for the light around the fireball
    ax_mag.axhline(luminosityToMagnitude(obs_data.noise_floor, obs_data.P_0m), color='gray', \
        linestyle='--', linewidth=1, label="Noise floor")
    ax_mag.axhline(luminosityToMagnitude(obs_data.lum_upper_limit, obs_data.P_0m), color='gray', \
        linestyle=':', linewidth=1, label="Upper limit")
    ax_mag.legend(loc='lower center', fontsize=8)

    # Keep the magnitudes in the range of the observations
    mag_min, mag_max = np.nanmin(obs_data.absolute_magnitudes), np.nanmax(obs_data.absolute_magnitudes)
    ax_mag.set_ylim(mag_max + 1, mag_min - 1)

    # Plot the simulated light curve and the residuals
    if luminosity_sim is not None:
        magnitude_sim = luminosityToMagnitude(luminosity_sim, obs_data.P_0m)
        ax_lum.plot(time, luminosity_sim, color=color_sim, label=label_sim)
        ax_mag.plot(time, magnitude_sim, color=color_sim)
        ax_lum_res.plot(time, obs_data.luminosity - luminosity_sim, '.', markersize=3, color=color_sim)
        ax_mag_res.plot(time[fitted], (obs_data.absolute_magnitudes - magnitude_sim)[fitted], '.', \
            markersize=3, color=color_sim)

    # Show the noise, which can also depend on the simulated luminosity
    noise_lum, noise_lum_rel = noise if noise is not None else (obs_data.noise_floor, 0.0)
    noise_lum = np.full(len(time), float(noise_lum))
    if luminosity_sim is not None:
        noise_lum = np.hypot(noise_lum, noise_lum_rel*luminosity_sim)
    ax_lum_res.fill_between(time, -noise_lum, noise_lum, color='gray', alpha=0.2, linewidth=0)
    ax_mag_res.set_ylim(2, -2)

    ax_lum.set_ylabel("Luminosity (W)")
    ax_mag.set_ylabel("Absolute magnitude")
    ax_lum_res.set_ylabel("Obs. - sim. (W)")
    ax_mag_res.set_ylabel("Obs. - sim. (mag)")

    for ax in axes.flat:
        ax.grid(True, linestyle='--', color='lightgray')
    for ax in (ax_lum_res, ax_mag_res):
        ax.axhline(0, color='gray', linewidth=0.8)
        ax.set_xlabel("Time from the peak (s)")
    ax_lum.legend()

    # Move the exponent away from the heights above the plot
    ax_lum.yaxis.get_offset_text().set_x(-0.12)

    # Show the simulated heights at the time ticks
    if (height_sim is not None) and np.any(np.isfinite(height_sim)):
        simulated = np.isfinite(height_sim)
        for ax in (ax_lum, ax_mag):
            ax_ht = ax.twiny()
            ticks = [tick for tick in ax.get_xticks() if (tick >= time[simulated][0]) \
                and (tick <= time[simulated][-1])]
            ax_ht.set_xlim(ax.get_xlim())
            ax_ht.set_xticks(ticks)
            ax_ht.set_xticklabels(["{:.1f}".format(np.interp(tick, time[simulated], \
                height_sim[simulated])/1000) for tick in ticks])
            ax_ht.set_xlabel("Simulated height (km)")

    plt.tight_layout()
    fig.savefig(os.path.join(output_folder, "{:s}_USG_light_curve.png".format(file_name)), dpi=300)
    plt.close(fig)



def noiseOfSimulation(sim_data, obs_data):
    """ Get the noise of the light curve with which a simulation was made.

    Arguments:
        sim_data: [SimulationResults object] The simulation.
        obs_data: [object] Observations loaded from a USG input file.

    Return:
        noise_lum, noise_lum_rel: [tuple of float] Constant (W) and relative noise.
    """

    return getattr(sim_data.const, 'noise_lum', obs_data.noise_floor), \
        getattr(sim_data.const, 'noise_lum_rel', 0.0)



def plotLuminosityNoise(ax, obs_data, sim_data=None):
    """ Show 1 and 2 sigma of the noise of the light curve around the zero line of the residuals.

    Arguments:
        ax: [Axes object] Plot of the residuals of the luminosity (W) against the height (km).
        obs_data: [object] Observations.

    Keyword arguments:
        sim_data: [SimulationResults object] Simulation, with the relative noise in its constants if it is
            fitted. None by default.
    """

    const = getattr(sim_data, 'const', None)
    noise_lum_rel = getattr(const, 'noise_lum_rel', 0.0)

    if noise_lum_rel > 0:

        # The noise follows the brightness
        order = np.argsort(obs_data.height_lum)
        height = obs_data.height_lum[order]/1000
        noise_lum = np.hypot(getattr(const, 'noise_lum', obs_data.noise_lum), \
            noise_lum_rel*obs_data.luminosity[order])

    else:
        height = valueRange(obs_data.height_lum)/1000
        noise_lum = np.full(2, float(obs_data.noise_lum))

    ax.fill_betweenx(height, -noise_lum, noise_lum, color='darkgray', alpha=0.2)
    ax.fill_betweenx(height, -2*noise_lum, 2*noise_lum, color='lightgray', alpha=0.2)



def plotUSGSimulation(obs_data, sim_data, output_folder, file_name, color_sim='black', label_sim='Best Fit'):
    """ Plot the USG light curve and a simulation, if it reaches the peak height.

    Arguments:
        obs_data: [object] Observations loaded from a USG input file.
        sim_data: [SimulationResults object] The simulation.
        output_folder: [str] Path to the output folder.
        file_name: [str] Name of the plot.

    Keyword arguments:
        color_sim: [str] Color of the simulation. 'black' by default.
        label_sim: [str] Label of the simulation. 'Best Fit' by default.
    """

    luminosity_sim, height_sim = simulatedLuminosityUSG(sim_data, obs_data)

    if luminosity_sim is None:
        print("The simulation {:s} does not reach the height of the peak, so it is not plotted".format( \
            label_sim))
        return

    plotUSGLightCurve(obs_data, luminosity_sim, height_sim=height_sim, \
        noise=noiseOfSimulation(sim_data, obs_data), output_folder=output_folder, \
        file_name=file_name, color_sim=color_sim, label_sim=label_sim)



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
    # check if np.unique(obs_data.stations_lag) and np.unique(obs_data.stations_lum) are the same
    # print('testing unique stations plot',np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum))
    if not np.array_equal(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum)):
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
            # print a horizontal along the x axis at the height_lag[0] darkgray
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
    

    ax1.fill_betweenx(valueRange(obs_data.height_lum)/1000, -obs_data.noise_mag, obs_data.noise_mag, color='darkgray', alpha=0.2)
    ax1.fill_betweenx(valueRange(obs_data.height_lum)/1000, -obs_data.noise_mag*2, obs_data.noise_mag*2, color='lightgray', alpha=0.2)
    ax1.plot([0, 0], valueRange(obs_data.height_lum)/1000,color='lightgray')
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
    # check if np.unique(obs_data.stations_lag) and np.unique(obs_data.stations_lum) are the same
    if not np.array_equal(np.unique(obs_data.stations_lag), np.unique(obs_data.stations_lum)):
        if len(stations_lag) != 0:
            # print a horizontal along the x axis at the height_lag[0] darkgray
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

    plotLuminosityNoise(ax5, obs_data, sim_data)
    ax5.plot([0, 0], valueRange(obs_data.height_lum)/1000,color='lightgray')
    ax5.set_xlabel('Res.Lum [J/s]')
    # ax5.tick_params(axis='x', rotation=45)
    ax5.tick_params(labelleft=False)  # Hide y-axis tick labels
    ax5.grid(True, linestyle='--', color='lightgray')

    ### VELOCITY PLOT ###

    # Plot 2 and 6: Vertically stacked, sharing the x-axis (Time) with height ratios
    gs_col2 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[:, 2], hspace=0, height_ratios=[3, 1])
    ax2 = fig.add_subplot(gs_col2[0, 0])
    ax6 = fig.add_subplot(gs_col2[1, 0], sharex=ax2)

    # for each station in obs_data_plot
    for station in np.unique(obs_data.stations_lag):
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
    ax2.legend()
    ax2.tick_params(labelbottom=False)  # Hide x-axis tick labels
    ax2.grid(True, linestyle='--', color='lightgray')
    # save the x-axis limits
    xlim_vel = ax2.get_xlim()
    # fix the x-axis limits to xlim_vel
    ax2.set_xlim(xlim_vel)
    # save the y-axis limits
    ylim_vel = ax2.get_ylim()
    # fix the y-axis limits to ylim_vel
    ax2.set_ylim(ylim_vel)

    
    # pick the earliest "second" time across stations (fallback to first time)
    second_times = []
    for station in np.unique(obs_data.stations_lag):
        station_time = obs_data.time_lag[np.where(obs_data.stations_lag == station)]
        if station_time.size >= 2:
            second_times.append(np.sort(station_time)[1])
        elif station_time.size == 1:
            second_times.append(station_time[0])

    if len(second_times) == 0:
        second_time = valueRange(obs_data.time_lag)[0]
    else:
        second_time = np.nanmin(second_times)

    # Plot 6: Res.Vel vs. Time
    ax6.fill_between([second_time, valueRange(obs_data.time_lag)[1]], -obs_data.noise_vel/1000, obs_data.noise_vel/1000, color='darkgray', alpha=0.2)
    ax6.fill_between([second_time, valueRange(obs_data.time_lag)[1]], -obs_data.noise_vel*2/1000, obs_data.noise_vel*2/1000, color='lightgray', alpha=0.2)
    ax6.plot([second_time, valueRange(obs_data.time_lag)[1]], [0, 0], color='lightgray')
    ax6.set_xlabel('Time [s]')
    ax6.set_ylabel('Res.Vel [km/s]')
    ax6.grid(True, linestyle='--', color='lightgray')

    ### LAG PLOT ###

    # Plot 3 and 7: Vertically stacked, sharing the x-axis (Time) with height ratios
    gs_col3 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_main[:, 3], hspace=0, height_ratios=[3, 1])
    ax3 = fig.add_subplot(gs_col3[0, 0])
    ax7 = fig.add_subplot(gs_col3[1, 0], sharex=ax3)

    # for each station in obs_data_plot
    for station in np.unique(obs_data.stations_lag):
        # Assign a unique color if not already used
        if station not in station_colors:
            station_colors[station] = cmap(len(station_colors) % 10)  # Use modulo to cycle colors
        # plot the height vs. absolute_magnitudes
        ax3.plot(obs_data.time_lag[np.where(obs_data.stations_lag == station)], \
                 obs_data.lag[np.where(obs_data.stations_lag == station)], 'x:', \
                 color=station_colors[station], label=station)
    ax3.set_ylabel('Lag [m]')
    ax3.tick_params(labelbottom=False)  # Hide x-axis tick labels
    ax3.grid(True, linestyle='--', color='lightgray')
    # save the x-axis limits
    xlim_lag = ax3.get_xlim()
    # fix the x-axis limits to xlim_lag
    ax3.set_xlim(xlim_lag)
    # save the y-axis limits
    ylim_lag = ax3.get_ylim()
    # fix the y-axis limits to ylim_lag
    ax3.set_ylim(ylim_lag)

    # Plot 7: Res.Vel vs. Time
    ax7.fill_between(valueRange(obs_data.time_lag), -obs_data.noise_lag, obs_data.noise_lag, color='darkgray', alpha=0.2)
    ax7.fill_between(valueRange(obs_data.time_lag), -obs_data.noise_lag*2, obs_data.noise_lag*2, color='lightgray', alpha=0.2)
    ax7.plot(valueRange(obs_data.time_lag), [0, 0], color='lightgray')
    ax7.set_xlabel('Time [s]')
    ax7.set_ylabel('Res.Lag [m]')
    ax7.grid(True, linestyle='--', color='lightgray')

    # Adjust the overall layout to prevent overlap
    plt.subplots_adjust(wspace=0.4, hspace=0.4)

    # make the suptitle
    # fig.suptitle(file_name)

    # check if 'const' in the object obs_data.keys()
    if hasattr(obs_data, 'const'):

        # Interpolate only up to the first rise or the end of the leading fragment
        n_descent = leadingFragmentDescent(obs_data)

        ax0.plot(obs_data.abs_magnitude, obs_data.leading_frag_height_arr/1000, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)
        # inerpoate the abs_magnitude_arr to the leading_frag_height_arr
        no_noise_mag = np.interp(obs_data.height_lum, 
                                        np.flip(obs_data.leading_frag_height_arr[:n_descent]), 
                                        np.flip(obs_data.abs_magnitude[:n_descent]))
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
                                        np.flip(obs_data.leading_frag_height_arr[:n_descent]), 
                                        np.flip(obs_data.luminosity_arr[:n_descent]))

        # make the difference between the no_noise_intensity and the obs_data.luminosity_arr
        diff_lum = obs_data.luminosity - no_noise_lum
        ax5.plot(diff_lum, obs_data.height_lum/1000, '.', markersize=3, color='black', label='No Noise')


        # find the obs_data.leading_frag_height_arr index is close to np.max(obs_data.height_lum) wihouth nan
        index = np.argmin(np.abs(obs_data.leading_frag_height_arr[~np.isnan(obs_data.leading_frag_height_arr)]-lagReferenceHeight(obs_data)))
        # plot velocity_arr vs leading_frag_time_arr
        ax2.plot(obs_data.time_arr-obs_data.time_arr[index], \
                 obs_data.leading_frag_vel_arr/1000, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)
        ax2.legend()

        # inerpoate the velocity_arr to the leading_frag_time_arr
        no_noise_vel = np.interp(obs_data.height_lag,
                                    np.flip(obs_data.leading_frag_height_arr[:n_descent]),
                                    np.flip(obs_data.leading_frag_vel_arr[:n_descent]))
        
        # make the difference between the no_noise_vel and the obs_data.velocities
        diff_vel = obs_data.velocities - no_noise_vel
        ax6.plot(obs_data.time_lag, diff_vel/1000, '.', markersize=3, color='black', label='No Noise')

        # plot lag_arr vs leading_frag_time_arr without nan values
        lag_no_noise = (obs_data.leading_frag_length_arr-obs_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(obs_data.time_arr-obs_data.time_arr[index]))
        lag_no_noise -= lag_no_noise[index]
        # plot lag_arr vs leading_frag_time_arr
        ax3.plot(obs_data.time_arr-obs_data.time_arr[index], \
                 lag_no_noise, '--', color='black', linewidth=0.5, label='No Noise', zorder=2)

        # inerpoate the lag_arr to the leading_frag_time_arr
        no_noise_lag = np.interp(obs_data.height_lag,
                                    np.flip(obs_data.leading_frag_height_arr[:n_descent]),
                                    np.flip(lag_no_noise[:n_descent]))
        
        # make the difference between the no_noise_lag and the obs_data.lag
        diff_lag = obs_data.lag - no_noise_lag 
        ax7.plot(obs_data.time_lag, diff_lag, '.', markersize=3, color='black', label='No Noise')
        
    #     fig.suptitle(f"Simulated Test case {file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing
    # else:
    #     fig.suptitle(f"{file_name}", fontsize=16, fontweight='bold')

    # Check if sim_data was provided
    if sim_data is not None:
        
        # # Plot simulated data
        # ax0.plot(sim_data.abs_magnitude, sim_data.leading_frag_height_arr/1000,'--', color=color_sim, label='wmpl')
        # ax4.plot(sim_data.luminosity_arr, sim_data.leading_frag_height_arr/1000,'--', color=color_sim, label='wmpl')

        # Keep the light curves of the cameras before the luminosity is replaced
        cameraLightCurves(sim_data, obs_data)

        # integration time step in self.const.dt for luminosity integration and abs_magnitude_integration check if any sim_data.stations_lum does not have '1T' or '2T' in the name as CAMO narrowfield do not have smearing because it follows the meteor
        if ((1/obs_data.fps_lum) > sim_data.const.dt): # and (not any('1T' in station for station in obs_data.stations_lum) or not any('2T' in station for station in obs_data.stations_lum)):
            sim_data.luminosity_arr, sim_data.abs_magnitude = integrateLuminosity(sim_data.time_arr,sim_data.time_arr,sim_data.luminosity_arr,sim_data.const.dt,obs_data.fps_lum,obs_data.P_0m)

        # Plot simulated data
        ax0.plot(sim_data.abs_magnitude, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)
        ax0.legend()
        
        # Interpolate only up to the first rise or the end of the leading fragment
        n_descent = leadingFragmentDescent(sim_data)

        # inerpoate the abs_magnitude_arr to the leading_frag_height_arr
        sim_mag = np.interp(obs_data.height_lum, 
                                        np.flip(sim_data.leading_frag_height_arr[:n_descent]), 
                                        np.flip(sim_data.abs_magnitude[:n_descent]))

        # inerpoate the luminosity_arr to the leading_frag_height_arr
        sim_lum = np.interp(obs_data.height_lum, 
                                        np.flip(sim_data.leading_frag_height_arr[:n_descent]), 
                                        np.flip(sim_data.luminosity_arr[:n_descent]))

        sim_lum, sim_mag = applyCameraExposures(sim_lum, sim_mag, sim_data, obs_data)
        
        # make the difference between the no_noise_mag and the obs_data.abs_magnitude
        sim_diff_mag = sim_mag - obs_data.absolute_magnitudes
        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lum):
            # plot the height vs. absolute_magnitudes
            ax1.plot(sim_diff_mag[np.where(obs_data.stations_lum == station)], \
                    obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, '.', \
                    color=station_colors[station], label=station)

        ax4.plot(sim_data.luminosity_arr, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim) 

        # make the difference between the no_noise_intensity and the obs_data.luminosity_arr
        sim_diff_lum = obs_data.luminosity - sim_lum
        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lum):
            # plot the height vs. absolute_magnitudes
            ax5.plot(sim_diff_lum[np.where(obs_data.stations_lum == station)], \
                    obs_data.height_lum[np.where(obs_data.stations_lum == station)]/1000, '.', \
                    color=station_colors[station], label=station)

        # find the obs_data.leading_frag_height_arr index is close to np.max(obs_data.height_lum) wihouth nan
        index = np.argmin(np.abs(sim_data.leading_frag_height_arr[~np.isnan(sim_data.leading_frag_height_arr)]-lagReferenceHeight(obs_data)))
        # plot velocity_arr vs leading_frag_time_arr
        ax2.plot(sim_data.time_arr-sim_data.time_arr[index], sim_data.leading_frag_vel_arr/1000, color=color_sim, label=label_sim)
        ax2.legend()

        # inerpoate the velocity_arr to the leading_frag_time_arr
        sim_vel = np.interp(obs_data.height_lag,
                                    np.flip(sim_data.leading_frag_height_arr[:n_descent]),
                                    np.flip(sim_data.leading_frag_vel_arr[:n_descent]))
        
        # make the difference between the no_noise_vel and the obs_data.velocities
        sim_diff_vel = obs_data.velocities - sim_vel

        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lag):
            time_plot= obs_data.time_lag[np.where(obs_data.stations_lag == station)]
            vel_plot = sim_diff_vel[np.where(obs_data.stations_lag == station)]/1000
            # plot the height vs. absolute_magnitudes
            ax6.plot(time_plot[1:], \
                    vel_plot[1:], '.', \
                        color=station_colors[station], label=station)

        # Find the simulated lengths at the observed times and the time at which the simulation passes the
        #   first point
        len_sim, time_offset = simulatedLengthsDynesty(sim_data, obs_data)

        # plot lag_arr vs leading_frag_time_arr without nan values
        sim_lag = (sim_data.leading_frag_length_arr-sim_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(sim_data.time_arr-sim_data.time_arr[index]))
        
        # Zero the lag at the first point, and shift it by the time offset
        sim_lag -= sim_lag[index] + obs_data.v_init*time_offset
        # plot lag_arr vs leading_frag_time_arr
        ax3.plot(sim_data.time_arr-sim_data.time_arr[index] + time_offset, sim_lag, color=color_sim, \
            label=label_sim)

        # Compute the lag residuals as in the likelihood, from the lengths at the observed times
        sim_diff_lag = obs_data.length - len_sim
        
        # for each station in obs_data_plot
        for station in np.unique(obs_data.stations_lag):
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



def _init_worker(obs_data, variables, flags_dict, fixed_values, align_height):
    # set once per process to avoid re-pickling per task
    _GLOBALS['obs_data'] = obs_data
    _GLOBALS['variables'] = variables
    _GLOBALS['flags_dict'] = flags_dict
    _GLOBALS['fixed_values'] = fixed_values
    _GLOBALS['align_height'] = align_height



def _apply_log_flags_to_sample(sample, variables, flags_dict):
    s = np.array(sample, dtype=float).copy()
    for i, var in enumerate(variables):
        flags = flags_dict.get(var, [])
        if isinstance(flags, (list, tuple)) and ('log' in flags):
            s[i] = 10.0**s[i]
    return s



def _compute_sim_lag(sim, obs_data):
    """
    Compute lag exactly as in your snippet:
        index = argmin |h - lagReferenceHeight(obs_data)|
        lag = (L - L[index]) - obs_data.v_init*(t - t[index])
        lag -= lag[index]
    Uses the closest *valid* height index (maps back to full array index).
    """
    h = np.asarray(sim.leading_frag_height_arr)
    t = np.asarray(sim.time_arr)
    L = np.asarray(sim.leading_frag_length_arr)

    ref_h = lagReferenceHeight(obs_data)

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

    # Shift the lag by the time offset at which the simulation passes the first point, as in the likelihood
    if getattr(obs_data, 'length', None) is not None:
        _, time_offset = simulatedLengthsDynesty(sim, obs_data)
        lag = lag - v0*time_offset

    return lag



def _worker_simulate_and_interp(sample_equal_row):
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

        pars = _apply_log_flags_to_sample(sample_equal_row, variables, flags_dict)
        sim  = runSimulationDynesty(pars, obs_data, variables, fixed_values)

        const_saved = sim.const  # save original const

        usg_input = getattr(obs_data, 'usg_input', False)

        # The motion of the USG fireballs is not measured
        if usg_input:
            sim_lag = np.full(len(sim.leading_frag_height_arr), np.nan)

        else:

            # NEW: integrate per your condition
            _maybe_integrate_luminosity(sim, obs_data)

            # build lag exactly per your definition
            sim_lag = _compute_sim_lag(sim, obs_data)


        # Take the simulation up to the first rise of the leading fragment, as in the likelihood
        n_descent = leadingFragmentDescent(sim)
        if n_descent < 4:
            return None
        h = np.flip(np.asarray(sim.leading_frag_height_arr)[:n_descent])
        lum = np.flip(np.asarray(sim.luminosity_arr)[:n_descent])
        mag = np.flip(np.asarray(sim.abs_magnitude)[:n_descent])
        vel = np.flip(np.asarray(sim.leading_frag_vel_arr)[:n_descent])
        lag = np.flip(np.asarray(sim_lag)[:n_descent])

        hl = np.asarray(obs_data.height_lum)
        hv = np.asarray(obs_data.height_lag)

        lum_hl = np.interp(hl, h, lum, left=np.nan, right=np.nan)
        mag_hl = np.interp(hl, h, mag, left=np.nan, right=np.nan)
        vel_hv = np.interp(hv, h, vel, left=np.nan, right=np.nan)
        lag_hv = np.interp(hv, h, lag, left=np.nan, right=np.nan)

        # Compare the USG light curves in time
        if usg_input:
            lum_hl, _ = simulatedLuminosityUSG(sim, obs_data)
            if lum_hl is None:
                return None
            mag_hl = luminosityToMagnitude(lum_hl, obs_data.P_0m)
            vel_hv = np.full(len(hv), np.nan)

        # mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]

        # check if erosion_height_change is in variables
        if 'erosion_height_change' in variables:
            mass_at_erosion_change = const_saved.mass_at_erosion_change
            erosion_height_change = const_saved.erosion_height_change
            h_raw = np.asarray(sim.leading_frag_height_arr)
            mass = np.asarray(sim.mass_total_active_arr)

            min_len = min(h_raw.size, mass.size)
            h_raw = h_raw[:min_len]
            mass = mass[:min_len]

            # if mass_before is None use the old method with aligned height/mass arrays
            if mass_at_erosion_change is None:
                idx = np.nanargmin(np.abs(h_raw - erosion_height_change))
                mass_at_erosion_change = mass[idx]
            # compute rho_mass_weighted
            erosion_rho_change = const_saved.erosion_rho_change
            rho_mass_weighted = const_saved.rho*(abs(const_saved.m_init-mass_at_erosion_change)/const_saved.m_init) + erosion_rho_change*(mass_at_erosion_change/const_saved.m_init)
            rho_volume_weighted = const_saved.m_init/((abs(const_saved.m_init-mass_at_erosion_change)/const_saved.rho) + (mass_at_erosion_change/erosion_rho_change))
            # print(f"rho_mass_weighted: {rho_mass_weighted} rho_volume_weighted: {rho_volume_weighted} and rho: {const_saved.rho}")
            erosion_dyn_press_change = sim.leading_frag_dyn_press_arr[np.nanargmin(np.abs(h_raw - erosion_height_change))]
        else:
            rho_mass_weighted = const_saved.rho
            rho_volume_weighted = const_saved.rho
            erosion_dyn_press_change = None

        const_backup = {
        "rho_mass_weighted": rho_mass_weighted,
        "rho_volume_weighted": rho_volume_weighted,
        "erosion_beg_vel": const_saved.erosion_beg_vel if hasattr(const_saved, 'erosion_beg_vel') else None,
        "erosion_beg_mas": const_saved.erosion_beg_mas if hasattr(const_saved, 'erosion_beg_mas') else None,
        "erosion_beg_dyn_press": const_saved.erosion_beg_dyn_press if hasattr(const_saved, 'erosion_beg_dyn_press') else None,
        "mass_at_erosion_change": const_saved.mass_at_erosion_change if hasattr(const_saved, 'mass_at_erosion_change') else None,
        "dyn_press_at_erosion_change": erosion_dyn_press_change,
        "energy_per_cs_before_erosion": const_saved.energy_per_cs_before_erosion if hasattr(const_saved, 'energy_per_cs_before_erosion') else None,
        "energy_per_mass_before_erosion": const_saved.energy_per_mass_before_erosion if hasattr(const_saved, 'energy_per_mass_before_erosion') else None,
        "main_mass_exhaustion_ht": const_saved.main_mass_exhaustion_ht if hasattr(const_saved, 'main_mass_exhaustion_ht') else None,
        "main_bottom_ht": const_saved.main_bottom_ht if hasattr(const_saved, 'main_bottom_ht') else None,
        "final_mass": float(sim.frag_main.m),
        "final_speed": float(sim.frag_main.v)
        }

        return lum_hl, mag_hl, vel_hv, lag_hv, const_backup
    except Exception:
        return None



def _quantiles_from_samples(arr_2d, qs):
    """arr_2d shape (S,H). Returns dict of quantiles along axis=0 ignoring NaNs."""
    out = {}
    for name, q in qs.items():
        out[name] = np.nanquantile(arr_2d, q, axis=0, method='linear')
    return out



def weightedHistogram(x_valid, w_valid, smooth):
    """ Compute the weighted histogram of samples, smoothed as dynesty does, to find their mode.

    Arguments:
        x_valid: [ndarray] Finite sample values.
        w_valid: [ndarray] Weights of the samples (not necessarily normalized).
        smooth: [float or int] Number of bins (int), or the smoothing fraction which gives round(10/smooth)
            bins smoothed with a Gaussian kernel (float).

    Return:
        (centers, hist):
            - centers: [ndarray] Bin centers.
            - hist: [ndarray] Weighted histogram, smoothed for a float smooth.
    """

    lo, hi = np.min(x_valid), np.max(x_valid)
    if isinstance(smooth, int):
        hist, edges = np.histogram(x_valid, bins=smooth, weights=w_valid, range=(lo, hi))
    else:
        nbins = int(round(10./smooth))
        hist, edges = np.histogram(x_valid, bins=nbins, weights=w_valid, range=(lo, hi))
        hist = norm_kde(hist, 10.0)
    centers = 0.5*(edges[1:] + edges[:-1])
    return centers, hist



def cameraLightCurves(sim_data, obs_data):
    """ Integrate the simulated luminosity over the exposure of every camera, if the cameras are different.

    The light curves are kept in the simulation, as its luminosity is later replaced by the one integrated
    over the exposure of the main camera.

    Arguments:
        sim_data: [SimulationResults object] Simulation.
        obs_data: [ObservationData object] Observations.

    Return:
        [dict] Luminosity (W) for every frame rate, empty if all cameras have the same one.
    """

    fps_lum_points = getattr(obs_data, 'fps_lum_points', None)
    if fps_lum_points is None:
        return {}

    if not hasattr(sim_data, 'luminosity_cameras'):
        sim_data.luminosity_cameras = {}
        for fps in np.unique(fps_lum_points):
            luminosity = np.array(sim_data.luminosity_arr)
            if 1/fps > sim_data.const.dt:
                luminosity, _ = integrateLuminosity(sim_data.time_arr, sim_data.time_arr, luminosity, \
                    sim_data.const.dt, fps, obs_data.P_0m)
            sim_data.luminosity_cameras[fps] = luminosity

    return sim_data.luminosity_cameras



def applyCameraExposures(sim_lum, sim_mag, sim_data, obs_data):
    """ Take the simulated light curve with the exposure of the camera of every observed point.

    Arguments:
        sim_lum: [ndarray] Simulated luminosity at the observed points (W), for the main camera.
        sim_mag: [ndarray] Simulated magnitude at the observed points, for the main camera.
        sim_data: [SimulationResults object] Simulation.
        obs_data: [ObservationData object] Observations.

    Return:
        sim_lum, sim_mag: [tuple of ndarrays] Luminosity and magnitude, not changed if all cameras have the
            same frame rate.
    """

    n_descent = leadingFragmentDescent(sim_data)
    ht_descent = np.flip(sim_data.leading_frag_height_arr[:n_descent])

    sim_lum, sim_mag = np.array(sim_lum), np.array(sim_mag)
    for fps, luminosity in cameraLightCurves(sim_data, obs_data).items():
        mask = obs_data.fps_lum_points == fps
        sim_lum[mask] = np.interp(obs_data.height_lum[mask], ht_descent, np.flip(luminosity[:n_descent]))
        sim_mag[mask] = np.interp(obs_data.height_lum[mask], ht_descent, \
            np.flip(-2.5*np.log10(luminosity[:n_descent]/obs_data.P_0m)))

    return sim_lum, sim_mag



def _maybe_integrate_luminosity(sim, obs_data):
    """
    If (1/fps_lum) > sim.const.dt, integrate luminosity over fps window and
    recompute abs magnitude using obs_data.P_0m.
    """
    # Keep the light curves of the cameras before the luminosity is replaced
    cameraLightCurves(sim, obs_data)

    # Pull dt safely
    dt = None
    if hasattr(sim, 'const') and hasattr(sim.const, 'dt'):
        dt = sim.const.dt
    elif hasattr(sim, 'dt'):
        dt = sim.dt

    fps = getattr(obs_data, 'fps_lum', None)
    P0m = getattr(obs_data, 'P_0m', None)

    if dt is None or fps is None or P0m is None:
        return  # nothing we can do

    try:
        if fps > 0 and (1.0/float(fps)) > float(dt):
            L_new, mag_new = integrateLuminosity(
                np.asarray(sim.time_arr),
                np.asarray(sim.time_arr),            # same as your call
                np.asarray(sim.luminosity_arr),
                float(dt), float(fps), float(P0m)
            )
            sim.luminosity_arr = np.asarray(L_new)
            sim.abs_magnitude  = np.asarray(mag_new)
    except Exception:
        # be silent and keep raw arrays if integration fails for any reason
        pass



def parameterSamples(name, samples, variables, const):
    """ Take the values of a parameter in all samples, also if the parameter was not sampled.

    Arguments:
        name: [str] Name of the parameter.
        samples: [ndarray] Linear values of the samples, one row per sample.
        variables: [list of str] Names of the sampled parameters, in the order of the columns.
        const: [Constants object] Constants of a simulation of the run, with the values which were not sampled.

    Return:
        [ndarray] Value of the parameter in every sample.
    """

    if name in variables:
        return samples[:, variables.index(name)].astype(float)

    return np.full(len(samples), float(getattr(const, name)))



def describeFinalMass(const_backups):
    """ Describe the mass of the main fragment at the end of the simulations of the samples.

    Arguments:
        const_backups: [list of dict] Values of the simulations of the samples, which have equal weights. A
            simulation which failed is None.

    Return:
        [str] Median and the 95% range of the final mass, and the median speed at the end. It is empty if the
            main fragment ablates to less than a gram, or if the masses were not saved by the version of the
            code which made the run.
    """

    final_values = [(const['final_mass'], const['final_speed']) for const in const_backups \
        if const and ('final_speed' in const)]
    if len(final_values) == 0:
        return ""

    final_masses, final_speeds = np.array(final_values).T
    mass_low95, mass_median, mass_high95 = _quantile(final_masses, [0.025, 0.5, 0.975])
    if mass_median < FINAL_MASS_REPORTED_MIN:
        return ""

    final_speed = np.median(final_speeds)
    text = "Final mass of the main fragment: {:.3g} 95CI ({:.3g} - {:.3g}) kg at {:.1f} km/s".format( \
        mass_median, mass_low95, mass_high95, final_speed/1000)

    # Do not let the mass at an early end of the simulation look like the one of a meteorite
    if final_speed > ABLATION_END_VELOCITY:
        text += ", where the simulation ends before the ablation stops. It is not the mass of a meteorite."

    return text



def _plot_distrib_weighted(rho_mass_weighted_list, weights, output_folder="", file_name="name",var_name="var", label="var", colors='black'):
    if not DYNESTY_FOUND:
        return np.nan, np.nan, np.nan
        
    print("Creating distribution plot...")
    var_corrected_lo, var_corrected_median, var_corrected_hi = _quantile(rho_mass_weighted_list, [0.025, 0.5, 0.975], weights=weights)
    # Create figure tau
    fig = plt.figure(figsize=(8, 6))
    ax_dist = fig.add_subplot(111)

    smooth = 0.02
    lo, hi = np.min(rho_mass_weighted_list), np.max(rho_mass_weighted_list)
    nbins = int(round(10./smooth))
    hist, edges = np.histogram(rho_mass_weighted_list, bins=nbins, weights=weights, range=(lo, hi))
    hist = norm_kde(hist, 10.0)
    bin_centers = 0.5*(edges[:-1] + edges[1:])

    ax_dist.fill_between(bin_centers, hist, color=colors, alpha=0.6)

    # Percentile lines
    ax_dist.axvline(var_corrected_median, color=colors, linestyle='--', linewidth=1.5)
    ax_dist.axvline(var_corrected_lo, color=colors, linestyle='--', linewidth=1.5)
    ax_dist.axvline(var_corrected_hi, color=colors, linestyle='--', linewidth=1.5)

    # Title and formatting
    plus = var_corrected_hi - var_corrected_median
    minus = var_corrected_median - var_corrected_lo
    fmt = lambda v: f"{v:.4g}" if np.isfinite(v) else "---"
    title = rf"Tot N. Runs {len(rho_mass_weighted_list)} — {label} = {fmt(var_corrected_median)}$^{{+{fmt(plus)}}}_{{-{fmt(minus)}}}$"
    ax_dist.set_title(title, fontsize=20)
    # ax_dist.tick_params(axis='x', labelbottom=False)
    ax_dist.tick_params(axis='y', left=False, labelleft=False)
    ax_dist.set_ylabel("")
    ax_dist.set_xlabel(f'{label}', fontsize=20)
    ax_dist.spines['left'].set_visible(False)
    ax_dist.spines['right'].set_visible(False)
    ax_dist.spines['top'].set_visible(False)
    # x axis from 0 to tau_corrected*2
    # ax_dist.set_xlim(0, var_corrected_hi+var_corrected_median)
    plt.savefig(os.path.join(output_folder, f"{file_name}_{var_name}_distribution.png"), bbox_inches='tight')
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

    if not DYNESTY_FOUND:
        print("Dynesty package not found. Install dynesty to use the Dynesty functions.")
        return None

    rng = np.random.default_rng(seed)
    variables = list(flags_dict.keys())

    # weights -> equal-weight resampling
    logwt = np.asarray(dynesty_results.logwt)
    w = np.exp(logwt - np.max(logwt))
    w /= np.sum(w)
    samples_eq = dynesty.utils.resample_equal(dynesty_results.samples, w)
    if nsamples is not None and nsamples < samples_eq.shape[0]:
        idx_keep = rng.choice(samples_eq.shape[0], size=nsamples, replace=False)
        samples_eq = samples_eq[idx_keep]

    H_l = len(obs_data.height_lum)
    H_v = len(obs_data.height_lag)
    S = samples_eq.shape[0]

    lum_samples = np.full((S, H_l), np.nan)
    mag_samples = np.full((S, H_l), np.nan)
    vel_samples = np.full((S, H_v), np.nan)
    lag_samples = np.full((S, H_v), np.nan)
    const_backups = [None]*S  # to store const backups if needed

    align_height = lagReferenceHeight(obs_data)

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
            initializer=_init_worker,
            initargs=(obs_data, variables, flags_dict, fixed_values, align_height),
        ) as ex:
            # submit and keep a map to their sample index
            future_to_idx = {
                ex.submit(_worker_simulate_and_interp, samples_eq[sidx]): sidx
                for sidx in range(S)
            }

            done = 0
            for fut in as_completed(future_to_idx):
                sidx = future_to_idx[fut]
                res = fut.result()
                if res is not None:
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
        _init_worker(obs_data, variables, flags_dict, fixed_values, align_height)
        done = 0
        for sidx in range(S):
            res = _worker_simulate_and_interp(samples_eq[sidx])
            if res is not None:
                lum_hl, mag_hl, vel_hl, lag_hl, const_backup = res
                lum_samples[sidx] = lum_hl
                mag_samples[sidx] = mag_hl
                vel_samples[sidx] = vel_hl
                lag_samples[sidx] = lag_hl
                const_backups[sidx] = const_backup
            done += 1
            print(f"[{file_name}] {done}/{S} simulations done", flush=True)

    # Quantile bands
    qs = {
        "p16": 0.158655, "p50": 0.5, "p84": 0.841345,
        "p025": 0.025, "p975": 0.975,
        "p00015": 0.00135, "p99985": 0.99865
    }
    bands_lum = _quantiles_from_samples(lum_samples, qs)
    bands_mag = _quantiles_from_samples(mag_samples, qs)
    bands_vel = _quantiles_from_samples(vel_samples, qs)
    bands_lag = _quantiles_from_samples(lag_samples, qs)

    # Best-guess curve (re-use your existing code)
    best_idx  = int(np.argmax(dynesty_results.logl))
    best_pars = _apply_log_flags_to_sample(dynesty_results.samples[best_idx], variables, flags_dict)
    sim_best  = runSimulationDynesty(best_pars, obs_data, variables, fixed_values)
    usg_input = getattr(obs_data, 'usg_input', False)
    if usg_input:
        best_lag_full = np.full(len(sim_best.leading_frag_height_arr), np.nan)
    else:
        _maybe_integrate_luminosity(sim_best, obs_data)
        best_lag_full = _compute_sim_lag(sim_best, obs_data)


    # Take the best simulation up to the first rise of the leading fragment, as in the likelihood
    n_descent = leadingFragmentDescent(sim_best)
    hb = np.flip(sim_best.leading_frag_height_arr[:n_descent])
    hl = np.asarray(obs_data.height_lum)
    hv = np.asarray(obs_data.height_lag)

    best_lum = np.interp(hl, hb, np.flip(np.asarray(sim_best.luminosity_arr)[:n_descent]), \
        left=np.nan, right=np.nan)
    best_mag = np.interp(hl, hb, np.flip(np.asarray(sim_best.abs_magnitude)[:n_descent]), \
        left=np.nan, right=np.nan)
    best_vel = np.interp(hv, hb, np.flip(np.asarray(sim_best.leading_frag_vel_arr)[:n_descent]), \
        left=np.nan, right=np.nan)
    best_lag = np.interp(hv, hb, np.flip(np.asarray(best_lag_full)[:n_descent]), \
        left=np.nan, right=np.nan)

    # (Optional) call your previous plotting routine here to draw bands + obs + best.
    # You can keep the exact plotting code you already have, just swap in the arrays
    # from lum_samples/mag_samples/... and bands_* dicts.

    # ---- PLOT & SAVE ----
    if usg_input:
        best_lum, best_ht = simulatedLuminosityUSG(sim_best, obs_data)
        best_mag = luminosityToMagnitude(best_lum, obs_data.P_0m)
        plotUSGLightCurve(obs_data, best_lum, height_sim=best_ht, bands_lum=bands_lum, \
            noise=noiseOfSimulation(sim_best, obs_data), \
            output_folder=output_folder, file_name="{:s}_posterior_bands".format(file_name), \
            color_sim=color_best, label_sim=label_best)
    else:
        _plot_bands_obs_best(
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
    
    # Compute the quantiles without weights, as the samples are already resampled to equal weights
    rho_mass_weighted_list = np.array(rho_mass_weighted_list)
    rho_low95_real, rho_median_real, rho_high95_real = _quantile(rho_mass_weighted_list, \
        [0.025, 0.5, 0.975])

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



def _plot_bands_obs_best(
    obs_data,
    hl, hv,                                  # heights (m) used for interpolation
    bands_lum, bands_mag, bands_vel, bands_lag,
    best_lum, best_mag, best_vel, best_lag,
    output_folder='', file_name='', color_best='black', label_best='Best Fit'):
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    heights_km_lum = np.asarray(hl)/1000.0
    heights_km_lag = np.asarray(hv)/1000.0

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

    # --- VELOCITY (km/s) ---
    shade(ax_vel, bands_vel["p00015"]/1000.0, bands_vel["p99985"]/1000.0,
                 bands_vel["p025"]/1000.0,   bands_vel["p975"]/1000.0,
                 bands_vel["p16"]/1000.0,    bands_vel["p84"]/1000.0, heights_km_lag)
    for st in np.unique(getattr(obs_data, 'stations_lag', [])):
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

    # --- LAG (m) ---
    shade(ax_lag, bands_lag["p00015"], bands_lag["p99985"],
                 bands_lag["p025"],   bands_lag["p975"],
                 bands_lag["p16"],    bands_lag["p84"], heights_km_lag)

    for st in np.unique(getattr(obs_data, 'stations_lag', [])):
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

    # Define plotting grid pairs (main, residual) with shared y-axis
    axes = []
    for i in range(4):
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

    plotLuminosityNoise(ax_lum_res, obs_data, sim_data)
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

    ax_mag_res.fill_betweenx(valueRange(obs_data.height_lum)/1000, -obs_data.noise_mag, obs_data.noise_mag, color='darkgray', alpha=0.2)
    ax_mag_res.fill_betweenx(valueRange(obs_data.height_lum)/1000, -2*obs_data.noise_mag, 2*obs_data.noise_mag, color='lightgray', alpha=0.2)
    ax_mag_res.plot([0, 0], ax_mag.get_ylim(), color='lightgray')
    ax_mag_res.set_xlabel("Res. Mag")
    ax_mag_res.grid(True, linestyle='--', color='lightgray')
    ax_mag_res.tick_params(labelleft=False)

    # VELOCITY
    for station in np.unique(obs_data.stations_lag):
        mask = obs_data.stations_lag == station
        color = getColor(station)
        height_plot = obs_data.height_lag[mask]/1000
        vel_plot = obs_data.velocities[mask]/1000
        ax_vel.plot(vel_plot[1:], height_plot[1:], 'x--', color=color)
    ax_vel.set_xlabel("Velocity [km/s]")
    ax_vel.grid(True, linestyle='--', color='lightgray')

    ax_vel_res.fill_betweenx(valueRange(obs_data.height_lag)/1000, -obs_data.noise_vel/1000, obs_data.noise_vel/1000, color='darkgray', alpha=0.2)
    ax_vel_res.fill_betweenx(valueRange(obs_data.height_lag)/1000, -2*obs_data.noise_vel/1000, 2*obs_data.noise_vel/1000, color='lightgray', alpha=0.2)
    ax_vel_res.plot([0, 0], ax_vel.get_ylim(), color='lightgray')
    ax_vel_res.set_xlabel("Res. Vel")
    ax_vel_res.grid(True, linestyle='--', color='lightgray')
    ax_vel_res.tick_params(labelleft=False)

    # LAG
    for station in np.unique(obs_data.stations_lag):
        mask = obs_data.stations_lag == station
        color = getColor(station)
        # obs_data.lag[mask] = (obs_data.length[mask]) - ((24610)*(obs_data.time_lag[mask]))
        h, = ax_lag.plot(obs_data.lag[mask], obs_data.height_lag[mask]/1000, 'x--', color=color, label=station)
        station_handles.append(h); station_labels.append(str(station))
    ax_lag.set_xlabel("Lag [m]")
    ax_lag.grid(True, linestyle='--', color='lightgray')

    ax_lag_res.fill_betweenx(valueRange(obs_data.height_lag)/1000, -obs_data.noise_lag, obs_data.noise_lag, color='darkgray', alpha=0.2)
    ax_lag_res.fill_betweenx(valueRange(obs_data.height_lag)/1000, -2*obs_data.noise_lag, 2*obs_data.noise_lag, color='lightgray', alpha=0.2)
    ax_lag_res.plot([0, 0], ax_lag.get_ylim(), color='lightgray')
    ax_lag_res.set_xlabel("Res. Lag")
    ax_lag_res.grid(True, linestyle='--', color='lightgray')
    ax_lag_res.tick_params(labelleft=False)

    ### FIX AXIS LIMITS BEFORE PLOTTING SIM DATA ###
    for ax_main, ax_res in axes:
        xlim = ax_main.get_xlim()
        ylim = ax_main.get_ylim()
        ax_main.set_xlim(xlim)
        ax_main.set_ylim(ylim)
        ax_res.set_ylim(ylim)
    
    # # only for lag plot use the same y limits as mag plot
    # ax_lag.set_ylim(ax_mag.get_ylim())
    # ax_lag_res.set_ylim(ax_mag.get_ylim())
    # # for the max value of the x axis of the lag plot is 100 and keep the min value the same
    # ax_lag.set_xlim(ax_lag.get_xlim()[0], 100)


    #### SIMULATED DATA (Interpolated) ####
    if sim_data is not None:
        # # Integrate luminosity/magnitude if needed
        # if (1/obs_data.fps_lum) > sim_data.const.dt:
        #     sim_data.luminosity_arr, sim_data.abs_magnitude = integrateLuminosity(
        #         sim_data.time_arr, sim_data.time_arr, sim_data.luminosity_arr,
        #         sim_data.const.dt, obs_data.fps_lum, obs_data.P_0m
        #     )

        # SMOOTH PLOTTING using time-based sampling
        ax_lum.plot(sim_data.luminosity_arr, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)
        ax_mag.plot(sim_data.abs_magnitude, sim_data.leading_frag_height_arr/1000, color=color_sim)
        ax_vel.plot(sim_data.leading_frag_vel_arr/1000, sim_data.leading_frag_height_arr/1000, color=color_sim)

        index = np.argmin(np.abs(sim_data.leading_frag_height_arr[~np.isnan(sim_data.leading_frag_height_arr)]-lagReferenceHeight(obs_data)))
        # plot lag_arr vs leading_frag_time_arr without nan values
        sim_lag = (sim_data.leading_frag_length_arr-sim_data.leading_frag_length_arr[index])\
              - ((obs_data.v_init)*(sim_data.time_arr-sim_data.time_arr[index]))
            #   - ((24710)*(sim_data.time_arr-sim_data.time_arr[index]))        
        sim_lag -= sim_lag[index]

        # Shift the simulated lag by the time offset at which the simulation passes the first point
        len_sim, time_offset = simulatedLengthsDynesty(sim_data, obs_data)
        sim_lag -= obs_data.v_init*time_offset

        best_line, = ax_lag.plot(sim_lag, sim_data.leading_frag_height_arr/1000, color=color_sim, label=label_sim)
        
        # Interpolate only up to the first rise or the end of the leading fragment
        n_descent = leadingFragmentDescent(sim_data)

        # RESIDUALS (interpolated at obs heights)
        sim_lum = np.interp(obs_data.height_lum, np.flip(sim_data.leading_frag_height_arr[:n_descent]), np.flip(sim_data.luminosity_arr[:n_descent]))
        sim_mag = np.interp(obs_data.height_lum, np.flip(sim_data.leading_frag_height_arr[:n_descent]), np.flip(sim_data.abs_magnitude[:n_descent]))
        sim_lum, sim_mag = applyCameraExposures(sim_lum, sim_mag, sim_data, obs_data)
        lum_res = obs_data.luminosity - sim_lum
        mag_res = sim_mag - obs_data.absolute_magnitudes
        vel_res = (obs_data.velocities - np.interp(obs_data.height_lag, np.flip(sim_data.leading_frag_height_arr[:n_descent]), np.flip(sim_data.leading_frag_vel_arr[:n_descent])))/1000
        lag_res = obs_data.length - len_sim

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
        for station in np.unique(obs_data.stations_lag):
            mask = np.where(obs_data.stations_lag == station)
            height_plot = obs_data.height_lag[mask]/1000
            vel_plot = vel_res[mask]
            ax_vel_res.plot(vel_plot[1:], height_plot[1:], '.', color=station_colors[station])

        # LAG residuals (station-based)
        for station in np.unique(obs_data.stations_lag):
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



def plotWake(obs_data, sim_data, output_folder, file_name, max_plots=32, color_sim='tab:red', \
    label_sim='simulated'):
    """ Plot the measured wake profiles and the simulated ones.

    Arguments:
        obs_data: [object] Observations with the wake profiles and the relative error of the wake.
        sim_data: [SimulationResults object] Simulation with the wakes of all profiles. None to plot the
            measured profiles without a simulation, with the point spread function of the camera.
        output_folder: [str] Path to the output folder.
        file_name: [str] Beginning of the name of the plot.

    Keyword arguments:
        max_plots: [int] Largest number of plotted profiles, 32 by default. If there are more, the fitted ones
            are taken first, and both kinds evenly in height.
        color_sim: [str] Color of the simulated curve. 'tab:red' by default.
        label_sim: [str] Label of the simulated curve in the title. 'simulated' by default.
    """

    # Take the fitted profiles and fill the plot up with the others
    profiles = obs_data.wake_profiles
    fits_wake = 'wake' in getattr(obs_data, 'fit_data', ('wake', ))
    is_fitted = [profile.fitted and fits_wake for profile in profiles]
    matched = matchWakes(profiles, sim_data) if sim_data is not None else None
    chosen = []
    for fitted in (True, False):
        indices = [i for i in range(len(profiles)) if is_fitted[i] == fitted]
        n_plots = min(max_plots - len(chosen), len(indices))
        chosen += [indices[i] for i in np.linspace(0, len(indices) - 1, n_plots).astype(int)]
    chosen = sorted(chosen)

    # Use about twice as many columns as rows
    n_columns = min(int(np.ceil(np.sqrt(2*len(chosen)))), len(chosen))
    n_rows = int(np.ceil(len(chosen)/n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(2.8*n_columns, 2.4*n_rows), sharex=True, \
        squeeze=False, constrained_layout=True)

    for ax, index in zip(axes.ravel(), chosen):

        profile = profiles[index]
        peak = np.max(profile.smoothIntensity())

        if sim_data is None:

            # Show what the leading fragment would look like without a wake, as bright as the measured peak
            #   if both are smoothed
            single = copy.copy(profile)
            single.intensity = pointSpread(profile.length, *profile.psf)
            simulated = peak*single.intensity/np.max(single.smoothIntensity())
            background, error, peak = 0.0, profile.noise_floor, np.max(simulated)

        else:

            sim_length, sim_luminosity = profile.simulatedProfile(matched[index])
            _, (shift, scale, background) = profile.logLikelihood(sim_length, sim_luminosity, \
                obs_data.noise_wake, return_fit=True)

            # Take the simulated profile where the camera measured it
            simulated = np.zeros(len(profile.length))
            if (sim_length is not None) and (np.max(sim_luminosity) > 0):
                simulated = scale*np.interp(profile.length - shift, sim_length, \
                    sim_luminosity/np.max(sim_luminosity), left=0, right=0)

            error = np.hypot(profile.noise_floor, obs_data.noise_wake*simulated)

        # Plot everything relative to the peak, without the background
        ax.fill_between(profile.length, (simulated - error)/peak, (simulated + error)/peak, color='0.85', \
            linewidth=0)
        ax.scatter(profile.length, (profile.intensity - background)/peak, s=2, color='k')
        ax.plot(profile.length, simulated/peak, color='tab:blue' if sim_data is None else color_sim, \
            linewidth=1)

        ax.set_title("{:.2f} km, site {:s}, frame {:d}{:s}".format(profile.height/1000, profile.site_id, \
            profile.frame_n, "" if is_fitted[index] else ", not fitted"), fontsize=8, \
            color='k' if is_fitted[index] else '0.5')
        ax.tick_params(labelsize=7)

    # Remove the empty plots, and label the axis of the plots above them
    for i in range(len(chosen), n_rows*n_columns):
        axes.ravel()[i].axis('off')
        axes.ravel()[i - n_columns].tick_params(labelbottom=True)

    fig.supxlabel("Distance from the leading fragment (m)", fontsize=9)
    fig.supylabel("Relative brightness", fontsize=9)
    color_name = color_sim.replace('tab:', '')
    title = "Wake: measured (black), {:s} ({:s}) and the noise (gray)".format(label_sim, color_name)
    if sim_data is None:
        title = "Wake: measured (black), a leading fragment without a wake (blue) and the noise of the " \
            "background (gray)"
    if len(chosen) < len(profiles):
        title += ", {:d} of {:d} frames".format(len(chosen), len(profiles))
    fig.suptitle(title, fontsize=9)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    fig.savefig(os.path.join(output_folder, file_name + '_wake.png'), dpi=200)
    plt.close(fig)



def plotWakeOverview(obs_data, sim_data, output_folder, file_name, max_plots=10, color_sim='tab:red', \
    label_sim='Simulated'):
    """ Plot the measured and simulated wake profiles stacked by height, in the style of the MetSim wake
        overview plot.

    Arguments:
        obs_data: [object] Observations with the wake profiles and the relative error of the wake.
        sim_data: [SimulationResults object] Simulation with the wakes of all profiles.
        output_folder: [str] Path to the output folder.
        file_name: [str] Beginning of the name of the plot.

    Keyword arguments:
        max_plots: [int] Largest number of stacked heights. 10 by default.
        color_sim: [str] Color of the simulated curve. 'tab:red' by default.
        label_sim: [str] Label of the simulated curve in the legend. 'Simulated' by default.
    """

    profiles = obs_data.wake_profiles
    if not profiles:
        return

    # Use the fitted profiles when available, otherwise take evenly spaced heights
    fits_wake = 'wake' in getattr(obs_data, 'fit_data', ('wake', ))
    fitted_indices = [i for i, profile in enumerate(profiles) if profile.fitted and fits_wake]
    pool = fitted_indices if fitted_indices else list(range(len(profiles)))
    n_plots = min(max_plots, len(pool))
    chosen = [pool[i] for i in np.linspace(0, len(pool) - 1, n_plots).astype(int)]

    matched = matchWakes(profiles, sim_data)

    fig, axes = plt.subplots(figsize=(8, max(6.0, 0.9*len(chosen))), nrows=len(chosen), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, index in zip(axes, chosen):

        profile = profiles[index]
        peak = np.max(profile.smoothIntensity())

        sim_length, sim_luminosity = profile.simulatedProfile(matched[index])
        _, (shift, scale, background) = profile.logLikelihood(sim_length, sim_luminosity, \
            obs_data.noise_wake, return_fit=True)

        simulated = np.zeros(len(profile.length))
        if (sim_length is not None) and (np.max(sim_luminosity) > 0):
            simulated = scale*np.interp(profile.length - shift, sim_length, \
                sim_luminosity/np.max(sim_luminosity), left=0, right=0)

        error = np.hypot(profile.noise_floor, obs_data.noise_wake*simulated)

        # Plot relative brightness with the leading fragment on the left, matching MetSim plotWakeOverview
        ax.fill_between(profile.length, (simulated - error)/peak, (simulated + error)/peak, color='0.85', \
            linewidth=0)
        ax.plot(profile.length, (profile.intensity - background)/peak, color='black', linestyle='--', \
            linewidth=1.0, alpha=0.8)
        ax.plot(profile.length, simulated/peak, color=color_sim, linestyle='solid', linewidth=1.3)

        ax.set_yticks([])
        ax.text(0.98, 0.85, "{:.2f} km, site {:s}, frame {:d}".format(profile.height/1000, profile.site_id, \
            profile.frame_n), transform=ax.transAxes, fontsize=8, ha='right', va='top')

    axes[-1].set_xlabel("Distance from the leading fragment (m)", fontsize=11)
    axes[-1].set_xlim(-WAKE_LENGTH_BEHIND, WAKE_LENGTH_FRONT)
    axes[-1].invert_xaxis()

    handles = [
        Line2D([0], [0], color='black', linestyle='--', linewidth=1.0, label="Measured"),
        Line2D([0], [0], color=color_sim, linestyle='solid', linewidth=1.3, label=label_sim),
        Patch(facecolor='0.85', edgecolor='none', label="Noise (1 sigma)")
    ]
    fig.legend(handles=handles, loc='upper center', ncol=len(handles), fontsize=9, frameon=False)
    fig.subplots_adjust(hspace=0, top=0.95)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    fig.savefig(os.path.join(output_folder, file_name + '_wake_overview.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)



def plotPredictedWake(obs_data, guess, variables, fixed_values, output_folder, file_name, log_file_path="", \
    color_sim='tab:red', label_sim='Best Fit'):
    """ Plot the wake which the fit of the other data predicts, and print how well it agrees with the
        measured one.

    Arguments:
        obs_data: [object] Observations with the wake profiles, which were not fitted.
        guess: [list/ndarray] Linear values of the sampled parameters.
        variables: [list] Names of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.
        output_folder: [str] Path to the output folder.
        file_name: [str] Beginning of the name of the plot.

    Keyword arguments:
        log_file_path: [str] Path to the log file, to which the agreement is added. Empty string by default.
        color_sim: [str] Color of the simulated curve. 'tab:red' by default.
        label_sim: [str] Label of the simulated curve. 'Best Fit' by default.

    Return:
        noise_wake: [float] Relative error of the wake for which the simulation is the most likely.
    """

    # Simulate the wake as if it was fitted, with fractions of grains and a short time step
    obs_wake = copy.copy(obs_data)
    obs_wake.fit_data = tuple(obs_data.fit_data) + ('wake', )
    obs_wake.dt = min(obs_data.dt, WAKE_MAX_DT)
    fixed_values = dict(fixed_values, dt=min(fixed_values.get('dt', WAKE_MAX_DT), WAKE_MAX_DT))
    simulation_results = runSimulationDynesty(guess, obs_wake, variables, fixed_values, compute_wake=True, \
        all_wakes=True)

    # Use all measured profiles, and mark them as not fitted in the plot
    profiles = [copy.copy(profile) for profile in obs_data.wake_profiles]
    for profile in profiles:
        profile.fitted = True
    obs_wake.noise_wake = noise_wake = bestWakeNoise(simulation_results, profiles)

    for profile in profiles:
        profile.fitted = False
    obs_wake.wake_profiles = profiles
    plotWake(obs_wake, simulation_results, output_folder, file_name, color_sim=color_sim, \
        label_sim=label_sim)
    plotWakeOverview(obs_wake, simulation_results, output_folder, file_name, color_sim=color_sim, \
        label_sim=label_sim)

    solution_name = label_sim.lower() if label_sim else "best fit"
    message = "The {:s} without the wake predicts the wake with a relative error of {:.0f}%".format( \
        solution_name, 100*noise_wake)
    print(message)
    if log_file_path:
        with open(log_file_path, 'a') as f:
            f.write("\n" + message + "\n")

    return noise_wake



def plotSolutionWake(obs_data, values, variables, fixed_values, output_folder, file_name, sim_data=None, \
    color_sim='tab:red', label_sim='Best Fit', log_file_path=""):
    """ Plot the wake grid and stacked overview for a posterior solution, whether the wake was fitted or only
        loaded for comparison.

    Arguments:
        obs_data: [object] Observations.
        values: [list/ndarray] Linear values of the sampled parameters.
        variables: [list] Names of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.
        output_folder: [str] Path to the output folder.
        file_name: [str] Beginning of the names of the plots.

    Keyword arguments:
        sim_data: [SimulationResults object] Simulation with all wakes already computed. None by default.
        color_sim: [str] Color of the simulated curve. 'tab:red' by default.
        label_sim: [str] Label of the simulated curve. 'Best Fit' by default.
        log_file_path: [str] Path to the log file for predicted wake messages. Empty string by default.
    """

    if 'wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA):

        obs_wake = copy.copy(obs_data)
        obs_wake.noise_wake = resolveTiedValues(dict(fixed_values, \
            **dict(zip(variables, values))))['noise_wake']

        if sim_data is None:
            sim_data = runSimulationDynesty(values, obs_wake, variables, fixed_values, compute_wake=True, \
                all_wakes=True)

        plotWake(obs_wake, sim_data, output_folder, file_name, color_sim=color_sim, label_sim=label_sim)
        plotWakeOverview(obs_wake, sim_data, output_folder, file_name, color_sim=color_sim, \
            label_sim=label_sim)

    elif getattr(obs_data, 'wake_profiles', None):
        plotPredictedWake(obs_data, values, variables, fixed_values, output_folder, file_name, \
            log_file_path=log_file_path, color_sim=color_sim, label_sim=label_sim)



def plotSimulatedLuminousEfficiency(obs_data, sim_data, output_folder, file_name):
    """ Plot the luminous efficiency of the simulation against height, over the heights at which the meteor
        was observed.

    Arguments:
        obs_data: [object] Observations.
        sim_data: [SimulationResults object] Simulation.
        output_folder: [str] Path to the folder where the plot is saved.
        file_name: [str] Beginning of the name of the plot file.
    """

    # Take the heights of the bright part of the simulation if the measured heights are not exact
    if getattr(obs_data, 'usg_input', False):
        bright = sim_data.luminosity_arr > 0.01*np.nanmax(sim_data.luminosity_arr)
        heights = sim_data.leading_frag_height_arr[bright]
    else:
        heights = obs_data.height_lum if len(obs_data.height_lum) else obs_data.height_lag

    fig, ax = plt.subplots(figsize=(6, 6))

    plotLuminousEfficiency(ax, sim_data, np.nanmin(heights)/1000 - 1, np.nanmax(heights)/1000 + 1)
    ax.set_xlim(left=0)
    ax.grid(alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(output_folder, file_name + '_lum_eff.png'), dpi=150)
    plt.close(fig)



def plotSummarySample(obs_data, values, variables, fixed_values, output_folder, file_name, name, color):
    """ Simulate the mode, the mean or the median of the parameters, plot it and save it as a MetSim file.

    Arguments:
        obs_data: [object] Observations.
        values: [ndarray] Values of the sampled parameters.
        variables: [list] Names of the sampled parameters.
        fixed_values: [dict] Values of the fixed parameters.
        output_folder: [str] Path to the output folder. The files are saved in its folder fit_plots.
        file_name: [str] Beginning of the names of the files.
        name: [str] Name of the values, e.g. 'mean'.
        color: [str] Color of the simulation.
    """

    plots_folder = os.path.join(output_folder, 'fit_plots')
    label = name.capitalize()
    fits_wake = 'wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA)

    simulation_results = runSimulationDynesty(values, obs_data, variables, fixed_values, \
        compute_wake=fits_wake, all_wakes=fits_wake)

    if getattr(obs_data, 'usg_input', False):
        plotUSGSimulation(obs_data, simulation_results, plots_folder, "{:s}_{:s}".format(file_name, name), \
            color_sim=color, label_sim=label)

    else:
        plotSimVsObsResiduals(obs_data, simulation_results, plots_folder, \
            "{:s}_{:s}".format(file_name, name), color, label)
        plotObsVsHeight(obs_data, simulation_results, plots_folder, \
            "{:s}_{:s}_height".format(file_name, name), color_sim=color, label_sim=label)

    if fits_wake or getattr(obs_data, 'wake_profiles', None):
        plotSolutionWake(obs_data, values, variables, fixed_values, plots_folder, \
            "{:s}_{:s}".format(file_name, name), sim_data=(simulation_results if fits_wake else None), \
            color_sim=color, label_sim=label)

    constructConstants(values, obs_data, variables, fixed_values, dir_path=plots_folder, \
        file_name="{:s}_sim_fit_dynesty_{:s}.json".format(file_name, name))



def plotDynestyResults(dynesty_run_results, obs_data, flags_dict, fixed_values, output_folder='', file_name='', log_file='', cores=None, save_backup=False, finish_run=False, \
    n_band_samples=None):
    """ Plot the dynesty results (trace plots, corner plots) and save them.
    
    Arguments:
        dynesty_run_results: [object] Result object from dynesty sampling.
        obs_data: [object] Object containing the observational data.
        flags_dict: [dict] Dictionary of flags for parameters.
        fixed_values: [dict] Dictionary of fixed parameter values.

    Keyword arguments:
        output_folder: [str] Path to save plots. '' by default.
        file_name: [str] Base name for output files. '' by default.
        log_file: [str] Path to log file. '' by default.
        cores: [int] Number of cores (unused in this function but kept for signature compatibility). None by default.
        save_backup: [bool] Flag to save backup json files. False by default.
        n_band_samples: [int] Largest number of samples which are simulated again for the uncertainty bands
            and the density weighted by the mass. They are drawn in proportion to their weights. None by
            default, which uses all samples. The table of the parameters always uses all of them.

    Return:
        None

    """

    if not DYNESTY_FOUND:
        print("Dynesty package not found. Install dynesty to use the Dynesty functions.")
        return

    # Dynesty gives the rejected samples a log likelihood of -1e300 instead of -inf
    if not np.any(np.asarray(dynesty_run_results.logl) > -1e299):
        print("None of the samples could be simulated yet, so there are no results to plot")
        return

    if log_file == '':
        log_file = os.path.join(output_folder, f"log_{file_name}.txt")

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

    # The samples of nautilus have no live points, so there is no plot of the run
    is_nautilus = isinstance(dynesty_run_results, RestoredDynestyResults) \
        and (dynesty_run_results.get('sampler') == 'nautilus')

    # Only connect the samples of the same live point in the trace plot if the live points are known
    has_live_points = 'samples_id' in dynesty_run_results.keys()

    if not is_nautilus:
        try:
            fig, axes = dyplot.runplot(dynesty_run_results, label_kwargs={'fontsize': 15})

            # Save the figure
            plt.savefig(os.path.join(output_folder, "{:s}_dynesty_runplot.png".format(file_name)), \
                bbox_inches='tight', pad_inches=0.1, dpi=300)
            plt.close(fig)

        except Exception as e:
            print("\nError generating dynesty runplot: {}\nSkipping dynesty runplot generation, only " \
                "possible when .dynesty is correctly read.\n".format(e))

    variables = list(flags_dict.keys())

    # logwt = dynesty_run_results.logwt

    # # Subtract the maximum logwt for numerical stability
    # logwt_shifted = logwt - np.max(logwt)
    # weights = np.exp(logwt_shifted)

    weights = dynesty_run_results.importance_weights()

    # Normalize so that sum(weights) = 1
    weights /= np.sum(weights)

    samples_equal = dynesty_run_results.samples.copy() 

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
        'disruption_mass_index': r"$s$",
        'disruption_mass_min_ratio': r"$m_{min}/m_{disr}$",
        'disruption_mass_max_ratio': r"$m_{max}/m_{disr}$",
        'disruption_mass_grain_ratio': r"$m_{gr}/m_{disr}$",
        'height': r"$h$ [km]",
        'peak_height': r"$h_{peak}$ [km]",
        'mass_percent': r"$m_{percent}$ [\%]", 
        'number': r"$N$",
        'sigma': r"$\sigma$ [kg/MJ]",
        'erosion_coeff': r"$\eta$ [kg/MJ]",
        'grain_mass_min': r"$m_{l}$ [kg]",
        'grain_mass_max': r"$m_{u}$ [kg]",
        'mass_index': r"$s$",
        'shape_change_coeff': r"$\mu$",
        'noise_lag': r"$\sigma_{lag}$ [m]",
        'noise_lum': r"$\sigma_{lum}$ [W]",
        'noise_lum_rel': r"$\sigma_{rel}$",
        'noise_wake': r"$\sigma_{wake}$",
        'mag_offset': r"$\Delta_{mag}$ [mag]",
        'gamma': r"$\Gamma$",
        'rho_grain': r"$\rho_{g}$ [kg/m$^3$]"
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
        'disruption_mass_index': r"$s$",
        'disruption_mass_min_ratio': r"$m_{min}/m_{disr}$",
        'disruption_mass_max_ratio': r"$m_{max}/m_{disr}$",
        'disruption_mass_grain_ratio': r"$m_{gr}/m_{disr}$",
        'height': r"$h$ [m]",
        'peak_height': r"$h_{peak}$ [m]",
        'mass_percent': r"$m_{percent}$ [%]",
        'number': r"$N$",
        'sigma': r"$\sigma$ [kg/J]",
        'erosion_coeff': r"$\eta$ [kg/J]",
        'grain_mass_min': r"$m_{l}$ [kg]",
        'grain_mass_max': r"$m_{u}$ [kg]",
        'mass_index': r"$s$",
        'shape_change_coeff': r"$\mu$",
        'noise_lag': r"$\sigma_{lag}$ [m]",
        'noise_lum': r"$\sigma_{lum}$ [W]",
        'noise_lum_rel': r"$\sigma_{rel}$",
        'noise_wake': r"$\sigma_{wake}$",
        'mag_offset': r"$\Delta_{mag}$ [mag]",
        'gamma': r"$\Gamma$",
        'rho_grain': r"$\rho_{g}$ [kg/m$^3$]"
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
    constjson_bestfit.__dict__['dens_co'] = obs_data.dens_co
    constjson_bestfit.__dict__['dt'] = obs_data.dt
    constjson_bestfit.__dict__['h_kill'] = obs_data.h_kill
    constjson_bestfit.__dict__['v_kill'] = obs_data.v_kill

    # change Constants that have the same variable names and the one fixed
    for variable in variables:
        if variable in constjson_bestfit.__dict__.keys():
            constjson_bestfit.__dict__[variable] = best_guess[variables.index(variable)]

    # do the same for the fixed values, which can be tied to a sampled parameter
    best_fit_values = resolveTiedValues(dict(zip(variables, best_guess), **fixed_values))
    for variable in fixed_values.keys():
        if variable in constjson_bestfit.__dict__.keys():
            constjson_bestfit.__dict__[variable] = best_fit_values[variable]
            print(f"Fixed value for {variable}: {fixed_values[variable]}")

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
    best_guess_logL = logLikelihoodDynesty(dynesty_run_results.samples[sim_num], obs_data, flags_dict, fixed_values)
    print('logL:', best_guess_logL, ' dynesty logL:', dynesty_run_results.logl[sim_num])

    real_logL = None
    diff_logL = None
    if hasattr(obs_data, 'const'):
        
        # copy the variables list
        variables_real = copy.deepcopy(variables)
        flags_dict_real = copy.deepcopy(flags_dict)
        fixed_values_real = copy.deepcopy(fixed_values)
        # check in variables there is noise_lag or noise_lum and if so remove it from the list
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

        # The simulated observations have no error in the calibration and no relative noise
        for variable in ('mag_offset', 'noise_lum_rel'):
            if (variable in variables_real) and (variable not in obs_data.const):
                variables_real.remove(variable)
                del flags_dict_real[variable]
                fixed_values_real[variable] = 0.0

        # feed variables in the obs_data.const of obs_data as guess_var
        guess_real = [obs_data.const[variable] for variable in variables_real if variable in obs_data.const]

        # remove the 'log' from the flags_dict_copy
        for variable in variables_real:
            if 'log' in flags_dict_real[variable]:
                flags_dict_real[variable] = [flag for flag in flags_dict_real[variable] if flag != 'log']

        real_logL = logLikelihoodDynesty(guess_real, obs_data, flags_dict_real, fixed_values_real)
        diff_logL = best_guess_logL - real_logL
        # use logLikelihoodDynesty to compute the logL
        print('REAL logL:', real_logL)
        print('DIFF logL:', diff_logL)

    ### PLOT best fit ###

    # create a folder to save the fit plots
    if not os.path.exists(output_folder +os.sep+ 'fit_plots'):
        os.makedirs(output_folder +os.sep+ 'fit_plots')

    best_guess_obj_plot = runSimulationDynesty(best_guess, obs_data, variables, fixed_values)

    usg_input = getattr(obs_data, 'usg_input', False)

    # Find the time at which the best fit passes the height of the first lag point
    if not usg_input:
        _, best_guess_time_offset = simulatedLengthsDynesty(best_guess_obj_plot, obs_data)
        print("Best fit lag time offset t0: {:+.2f} ms".format(1000*best_guess_time_offset))

    # Take the initial mass and density of the samples, which can also be fixed
    m_init_samples = parameterSamples('m_init', samples_equal, variables, best_guess_obj_plot.const)
    rho_samples = parameterSamples('rho', samples_equal, variables, best_guess_obj_plot.const)

    # Compute the luminous efficiency of the samples with the initial speed relative to the ground
    if usg_input:
        v_init_ground = obs_data.v_init
        radiated_energy = trapezoid(obs_data.luminosity, x=obs_data.time_lum)
    else:

        # Take the initial speed of the manual fit if there is no speed at the first point
        v_init_ground = obs_data.velocities[0] if len(obs_data.velocities) else np.nan
        if not np.isfinite(v_init_ground):
            v_init_ground = obs_data.v_init
        v_init_ground = v_init_ground - getattr(obs_data, 'v_rotation', 0.0)

        # Skip the points without a magnitude, where the noise made the light negative
        magnitudes = np.array(obs_data.absolute_magnitudes)
        has_magnitude = np.isfinite(magnitudes)
        radiated_energy = calcRadiatedEnergy(np.array(obs_data.time_lum)[has_magnitude], \
            magnitudes[has_magnitude], P_0m=obs_data.P_0m)

    # Correct the observed energy for the error of the magnitudes
    if hasattr(best_guess_obj_plot.const, 'mag_offset'):
        mag_offset_samples = parameterSamples('mag_offset', samples_equal, variables, \
            best_guess_obj_plot.const)
        radiated_energy = radiated_energy*10**(0.4*mag_offset_samples)

    tau = radiated_energy*2/(m_init_samples*v_init_ground**2)*100

    # calculate the weights calculate the weighted median and the 95 CI for tau
    # tau_low95, tau_median, tau_high95 = _quantile(tau, [0.025, 0.5, 0.975],  weights=weights)
    tau_median, tau_low95, tau_high95 = _plot_distrib_weighted(
        tau,
        weights=weights,
        output_folder=output_folder,
        file_name=file_name,
        var_name='tau',
        label='$\\tau$ [%]',
        colors='olive')
    print(f"Tau: {tau_median:.4f} 95CI ({tau_low95:.4f} - {tau_high95:.4f}) %")

    # Average the density over the mass if the erosion change is sampled, or fixed and reached
    if ('erosion_height_change' in variables) or \
        (best_guess_obj_plot.const.mass_at_erosion_change is not None):

        erosion_height_change = best_guess_obj_plot.const.erosion_height_change
        m_init = best_guess_obj_plot.const.m_init

        heights = np.array(best_guess_obj_plot.leading_frag_height_arr, dtype=np.float64)[:-1]
        mass_best = np.array(best_guess_obj_plot.mass_total_active_arr, dtype=np.float64)[:-1]

        # mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]
        mass_before = best_guess_obj_plot.const.mass_at_erosion_change
        # if mass_before is None use the old method
        if mass_before is None:
            mass_before = mass_best[np.argmin(np.abs(heights - erosion_height_change))]
        
        # Weigh the densities before and after the change with the mass lost in each part
        rho_change_samples = parameterSamples('erosion_rho_change', samples_equal, variables, \
            best_guess_obj_plot.const)
        rho_total_arr = rho_samples*(abs(m_init - mass_before)/m_init) \
            + rho_change_samples*(mass_before/m_init)
    else:
        rho_total_arr = rho_samples

    rho_median_approx, rho_low95_approx, rho_high95_approx = _plot_distrib_weighted(
        rho_total_arr,
        weights=weights,
        output_folder=output_folder,
        file_name=file_name,
        var_name='rho_mass_weighted',
        label='$\\rho$ [kg/m$^3$]')
    # rho_low95_approx, rho_median_approx, rho_high95_approx = _quantile(rho_total_arr, [0.025, 0.5, 0.975], weights=weights)
    print(f"Approx. mass weighted $\\rho$ : {rho_median_approx:.2f} 95CI ({rho_low95_approx:.2f} - {rho_high95_approx:.2f}) kg/m^3")

    if usg_input:

        # Compare the points above the noise, as the others have no useful magnitude
        best_guess_lum, best_guess_ht = simulatedLuminosityUSG(best_guess_obj_plot, obs_data)
        above_noise = (obs_data.luminosity > obs_data.lum_upper_limit) & obs_data.lum_fitted \
            & (best_guess_lum > 0)
        if np.any(above_noise):
            obs_data.noise_mag = np.std(luminosityToMagnitude(best_guess_lum[above_noise], obs_data.P_0m) \
                - obs_data.absolute_magnitudes[above_noise])

    else:

        # Interpolate only up to the first rise or the end of the leading fragment
        n_descent = leadingFragmentDescent(best_guess_obj_plot)

        # inerpoate the abs_magnitude_arr to the leading_frag_height_arr
        sim_mag = np.interp(obs_data.height_lum, 
                                        np.flip(best_guess_obj_plot.leading_frag_height_arr[:n_descent]), 
                                        np.flip(best_guess_obj_plot.abs_magnitude[:n_descent]))
        
        # make the difference between the no_noise_mag and the obs_data.abs_magnitude
        sim_diff_mag = sim_mag - obs_data.absolute_magnitudes

        obs_data.noise_mag = np.std(sim_diff_mag)

    lum_eff_val = tau_median
    # fid the fixed_values that have the lum_eff
    for key in fixed_values.keys():
        # exact name is lum_eff
        if 'lum_eff' == key:    
            print(f"Fixed value for {key}: {fixed_values[key]}")
            lum_eff_val = fixed_values[key]
            break


    # try:
    #     # find the index of m_init in variables
    #     tau_real = (calcRadiatedEnergy(np.array(obs_data.time_lum), np.array(obs_data.absolute_magnitudes), P_0m=obs_data.P_0m))/(simpson(np.array(best_guess_obj_plot.luminosity_arr[index_up:index_down]),x=np.array(best_guess_obj_plot.time_arr[index_up:index_down]))/lum_eff_val)*100
    #     print(f"first height obs: {np.max(obs_data.height_lum):.2f} m, last height obs: {obs_data.height_lum[-1]:.2f} m, first height sim: {best_guess_obj_plot.leading_frag_height_arr[index_up]:.2f} m, last height sim: {best_guess_obj_plot.leading_frag_height_arr[index_down]:.2f} m")
    #     print(f"total radiated energy:", calcRadiatedEnergy(np.array(obs_data.time_lum), np.array(obs_data.absolute_magnitudes), P_0m=obs_data.P_0m), "J and total simulated radiated energy:",simpson(np.array(best_guess_obj_plot.luminosity_arr[index_up:index_down]),x=np.array(best_guess_obj_plot.time_arr[index_up:index_down]))/lum_eff_val,"J")
    #     print(f"Tau real best fit: {tau_real:.4f} %")
    # except Exception as e:
    #     print("Error calculating tau real:", e)
    #     tau_real = None

    # Plot the data with residuals and the best fit
    if usg_input:
        plotUSGSimulation(obs_data, best_guess_obj_plot, os.path.join(output_folder, 'fit_plots'), \
            file_name + '_best_fit')
    else:
        plotSimVsObsResiduals(obs_data, best_guess_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_best_fit")
        plotObsVsHeight(obs_data, best_guess_obj_plot, output_folder +os.sep+ 'fit_plots', file_name + "_best_fit")
    # plotObsVsHeight(obs_data, None, output_folder , file_name + "_data_only")

    # Plot the luminous efficiency of the best fit, simulated with the light of every fragmentation entry
    best_guess_entries = runSimulationDynesty(best_guess, obs_data, variables, \
        dict(fixed_values, fragmentation_show_individual_lcs=True))
    plotSimulatedLuminousEfficiency(obs_data, best_guess_entries, os.path.join(output_folder, 'fit_plots'), \
        file_name + '_best_fit')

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
        samples = results.samples               # shape (nsamps, ndim)
        weights = results.importance_weights()  # shape (nsamps,)

        # normalize weights
        w = weights.copy()
        w /= np.sum(w)

        # find the single sample index with highest weight
        mode_idx = np.nanargmax(w)   # index of peak-weight sample
        mode_raw = samples[mode_idx] # array shape (ndim,)

        rows = []
        rows_sml = []
        for i, (var, lab) in enumerate(zip(variables, labels_plot)):
            x = samples[:, i].astype(float)
            # mask out NaNs
            mask = ~np.isnan(x)
            x_valid = x[mask]
            w_valid = w[mask]
            if x_valid.size == 0:
                rows.append((var, lab, *([np.nan]*5)))
                rows_sml.append((var, lab, *([np.nan]*5)))
                continue
            # renormalize
            w_valid /= np.sum(w_valid)

            # weighted quantiles
            low95, med, high95 = _quantile(x_valid,
                                        [0.025, 0.5, 0.975],
                                        weights=w_valid)
            # weighted mean
            mean_raw = np.sum(x_valid*w_valid)
            # simple mode from max-weight sample
            mode_value = mode_raw[i]

            # mode via corner logic
            centers, hist = weightedHistogram(x_valid, w_valid, smooth)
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
            
            def log_transf(v):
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
                log_transf(low95),
                log_transf(mode_value),
                log_transf(mode_Ndim),
                log_transf(mean_raw),
                log_transf(med),
                log_transf(high95),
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

    # Plot the wake of the best fit, or compare with the measured wake if it was given but not fitted
    if 'wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA):
        obs_data.noise_wake = resolveTiedValues(dict(fixed_values, \
            **dict(zip(variables, best_guess))))['noise_wake']

    if ('wake' in getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA)) \
        or getattr(obs_data, 'wake_profiles', None):

        plotSolutionWake(obs_data, best_guess, variables, fixed_values, \
            os.path.join(output_folder, 'fit_plots'), file_name + '_best_fit', color_sim='tab:red', \
            label_sim='Best Fit', log_file_path=log_file)

    ### PLOTS and json files of the mode, the mean and the median ###

    for summary_name, summary_values, summary_color in [('mode', approx_modes_all, 'red'), \
        ('mean', all_samples_mean, 'blue'), ('median', all_samples_median, 'cornflowerblue')]:

        try:
            plotSummarySample(obs_data, summary_values, variables, fixed_values, output_folder, file_name, \
                summary_name, summary_color)

        # The parameters may not be possible together, as none of them is a sample
        except Exception as e:
            print("The {:s} of the parameters could not be plotted: {}".format(summary_name, e))

    ### PLOT JSON DATA VS OBS ###

    # Take the noise of the best sample, with the parameters sampled in the logarithm as linear values
    best_sample = _apply_log_flags_to_sample(dynesty_run_results.samples[sim_num], variables, flags_dict)
    best_noise = {}
    for noise_name in ('noise_lum', 'noise_lag', 'noise_lum_rel'):
        if noise_name in variables:
            best_noise[noise_name] = best_sample[variables.index(noise_name)]
        else:
            best_noise[noise_name] = fixed_values.get(noise_name, getattr(obs_data, noise_name, 0.0))

    print('Correct the LogL with the best noise values for the json files (if any):')
    plotJSONDataVsObs(obs_data, output_folder, best_noise_lum=best_noise['noise_lum'], \
        best_noise_lag=best_noise['noise_lag'], best_noise_lum_rel=best_noise['noise_lum_rel'])

    ### PLOT posterior bands vs height and save to backup ###

    if save_backup:
        
        # check if there is a _posterior_backup.pkl.gz file in the output_folder
        backup_file_check = os.path.join(output_folder, f"{file_name}_posterior_backup.pkl.gz")
        # if exists load it, unless finish_run is True then it has to run again just to overwrite any 
        if os.path.exists(backup_file_check) and finish_run == False:
            print(f"Loading existing backup file: {backup_file_check}")
             # to load the backup file later
            with gzip.open(backup_file_check, "rb") as f:
                backup_small = pickle.load(f)

            bands_lum = backup_small['bands']['lum']
            bands_mag = backup_small['bands']['mag']
            bands_vel = backup_small['bands']['vel']
            bands_lag = backup_small['bands']['lag']

            best_lum = backup_small['best_guess']['luminosity']
            best_mag = backup_small['best_guess']['abs_magnitude']
            best_vel = backup_small['best_guess']['velocity']
            best_lag = backup_small['best_guess']['lag']

            hl = np.asarray(obs_data.height_lum)
            hv = np.asarray(obs_data.height_lag)

            if usg_input:
                plotUSGLightCurve(obs_data, best_lum, height_sim=best_guess_ht, bands_lum=bands_lum, \
                    noise=noiseOfSimulation(best_guess_obj_plot, obs_data), \
                    output_folder=output_folder, file_name="{:s}_posterior_bands".format(file_name))
            else:
                _plot_bands_obs_best(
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
                nsamples=n_band_samples,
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
                    "logzerr": np.asarray(dynesty_run_results.logzerr, dtype=np.float64).tolist() if dynesty_run_results.logzerr is not None else None,
                    "niter": dynesty_run_results.niter,
                    "ncall": dynesty_run_results.ncall,
                    "eff": dynesty_run_results.eff,
                    "summary": dynesty_run_results.summary(),
                    "sampler": 'nautilus' if is_nautilus else 'dynesty',
                    "variables": variables,
                    "flags_dict": flags_dict,
                    "fixed_values": fixed_values,
                    "median": np.asarray(posterior_median, dtype=np.float32).tolist(),
                    "mean": np.asarray(posterior_mean, dtype=np.float32).tolist(),
                    "approx_modes": np.asarray(approx_modes, dtype=np.float32).tolist(),
                    "95_CI_lower": np.asarray(lower_95, dtype=np.float32).tolist(),
                    "95_CI_upper": np.asarray(upper_95, dtype=np.float32).tolist(),
                    "rho_array": backup_data["rho_array"],
                    "rho_mass_weighted_estimate": {k: float(v) for k, v in backup_data["rho_mass_weighted_estimate"].items()},
                    "const_backups": backup_data["const_backups"],
                    "ground_frame": not getattr(obs_data, 'legacy_inertial_frame', False)
                },

                "best_guess": {
                    k: np.asarray(v, dtype=np.float32)
                    for k, v in backup_data["best_guess"].items()
                },

                "bands": {
                    k: {q: v.astype(np.float32) for q, v in backup_data["bands"][k].items()}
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
        rho_total_arr = backup_small['dynesty']['rho_array']

        # The samples of the bands are already resampled to equal weights
        _plot_distrib_weighted(
            rho_total_arr,
            weights=None,
            output_folder=output_folder,
            file_name=file_name,
            var_name='rho_mass_weighted',
            label='$\\rho$ [kg/m$^3$]'
        )
        print(
            f"Real mass weighted $\\rho$ : {rho_median_real:.2f} 95CI ({rho_lo_real:.2f} - {rho_hi_real:.2f}) kg/m^3"
        )

        final_mass_description = describeFinalMass(backup_small['dynesty']['const_backups'])
        if final_mass_description:
            print(final_mass_description)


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

        # Convert to array safely
        truths = np.array([truth_values_plot.get(variable, np.nan) for variable in variables])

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
            coverage_val = r"\ding{51}" if coverage_mask[i] else r"\ding{55}"  # Use checkmark/x for coverage
            latex_str += (f"    {label} & {lower_95[i]:.4g} & {truths[i]:.4g} & {best_guess_table[i]:.4g} & {approx_modes[i]:.4g} "
                        f"& {posterior_mean[i]:.4g} & {posterior_median[i]:.4g} & {upper_95[i]:.4g} "
                        f"& {abs_error[i]:.4g} & {rel_error[i]:.4g}\\% & {coverage_val} \\\\\n") #\hline\n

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
        file_name_caption = file_name.replace('_', r'\_')
    else:
        file_name_caption = file_name

    if hasattr(obs_data, 'const'):
        latex_str += f"Posterior summary statistics for {file_name_caption} test case. The Best Fit is the simulation with the highest likelihood. Absolute and relative errors are calculated based on the Best Fit. The Cover column indicates whether the true value lies within the 95\\% CI."
    else:
        latex_str += f"Posterior summary statistics for {file_name_caption} meteor. The Best Fit is the simulation with the highest likelihood."
    latex_str += r"""}
    \label{tab:posterior_summary}
    \end{table}"""


    # Save to a .tex file
    with open(output_folder+os.sep+file_name+"_results_table.tex", "w") as f:
        f.write(latex_str)
        f.close()

    # add to the log_file
    with open(log_file, "a") as f:
        f.write('\n'+summary_str)
        # f.write("H info.gain: "+str(np.round(dynesty_run_results.information[-1],3))+'\n')
        f.write("niter i.e number of samples in the results\n" if is_nautilus \
            else "niter i.e number of metsim simulated events\n")
        f.write("ncall i.e. number of likelihood evaluations\n")
        f.write("eff(%) i.e. (n_eff/ncall)*100, where n_eff is the number of effective samples\n" \
            if is_nautilus else "eff(%) i.e. (niter/ncall)*100 eff. of the logL call \n")
        f.write("logz i.e. final estimated evidence\n")
        # f.write("H info.gain i.e. big H very small peak posterior, low H broad posterior distribution no need for a lot of live points\n")
        f.write(f"\nTau: {tau_median:.2f} 95CI ({tau_low95:.2f} - {tau_high95:.2f}) %\n")
        f.write(f"Approx. mass weighted $\\rho$ : {rho_median_approx:.2f} 95CI ({rho_low95_approx:.2f} - {rho_high95_approx:.2f}) kg/m^3\n")
        if save_backup:
            f.write(f"Real mass weighted $\\rho$ : {rho_median_real:.2f} 95CI ({rho_lo_real:.2f} - {rho_hi_real:.2f}) kg/m^3\n")
            if final_mass_description:
                f.write(final_mass_description + "\n")
        f.write("Fitted data: {:s}\n".format(", ".join(getattr(obs_data, 'fit_data', DEFAULT_FIT_DATA))))
        f.write("\nBest fit Noise:\n")
        f.write("{:<8}|{:>12}|{:>12}|{:>12}|{:>12}|\n".format(
            "Noise:", "Abs.Mag [-]", "Lum [W]", "Vel [km/s]", "Lag [m]"))
        f.write("{:<8}|{:>12.2f}|{:>12.2f}|{:>12.2f}|{:>12.2f}|\n".format(
            "Value:", obs_data.noise_mag, obs_data.noise_lum, obs_data.noise_vel/1000, obs_data.noise_lag))
        f.write("\nBest fit:\n")
        for i in range(len(best_guess)):
            f.write(variables[i]+':\t'+str(best_guess[i])+'\n')
        f.write('\nBest fit logL: '+str(best_guess_logL)+'\n') # dynesty_run_results.logl[sim_num])+'\n')
        if not usg_input:
            f.write("Best fit lag time offset t0: {:+.2f} ms ({:s})\n".format(1000*best_guess_time_offset, \
                "fitted" if getattr(obs_data, 'fit_lag_time_offset', True) else "fixed"))
        if diff_logL is not None:
            f.write('REAL logL: '+str(real_logL)+'\n')
            f.write('Diff logL (Best fit - REAL): '+str(diff_logL)+'\n')
            f.write('Rel.Error % diff logL: '+str(abs(diff_logL/real_logL)*100)+'%\n')
            f.write('\nCoverage mask per dimension: '+str(coverage_mask)+'\n')
            f.write('Fraction of dimensions covered: '+str(coverage_mask.mean())+'\n')


    # Print LaTeX code for quick copy-pasting
    print(latex_str)

    # Warn if the simulations do not follow the light curve
    if usg_input and ('noise_lum_rel' in variables):
        noise_lum_rel = _quantile(samples_equal[:, variables.index('noise_lum_rel')], [0.5], \
            weights=weights)[0]
        if noise_lum_rel > USG_MAX_NOISE_LUM_REL:
            noise_warning = "WARNING: The simulations typically differ from the light curve by {:.0f}%, so " \
                "do not use the mass and the uncertainties. Start from a manual fit which follows all " \
                "flares, or fit more parameters.".format(100*noise_lum_rel)
            print(noise_warning)
            with open(log_file, "a") as f:
                f.write("\n" + noise_warning + "\n")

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
        mask = ~np.isnan(x)
        x_valid = x[mask]
        w_valid = w[mask]

        if x_valid.size == 0:
            ax.axis('off')
            continue

        # Compute histogram
        centers, hist = weightedHistogram(x_valid, w_valid, smooth)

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
            truth_plot = [truth_values_plot.get(variable) for variable in variables]
            fig, axes = dyplot.traceplot(dynesty_run_results, truths=truth_plot, labels=labels_plot,
                                        label_kwargs={"fontsize": 15},  # Reduce axis label size
                                        title_kwargs={"fontsize": 15},  # Reduce title font size
                                        title_fmt='.2e',  # Scientific notation for titles
                                        truth_color='black', show_titles=True,
                                        trace_cmap='viridis', connect=has_live_points,
                                        connect_highlight=range(5))
            # # make a super title
            # fig.suptitle(f"Simulated Test case {file_name}", fontsize=16, fontweight='bold')  # Adjust y for better spacing

        else:

            fig, axes = dyplot.traceplot(dynesty_run_results, labels=labels_plot,
                                        label_kwargs={"fontsize": 15},  # Reduce axis label size
                                        title_kwargs={"fontsize": 15},  # Reduce title font size
                                        title_fmt='.2e',  # Scientific notation for titles
                                        show_titles=True,
                                        trace_cmap='viridis', connect=has_live_points,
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
    def weighted_corr(x, y, w):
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
                weigh_corr = weighted_corr(x, y, weights)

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
            corr_mat[i, j] = weighted_corr(samples[i], samples[j], weights)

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
