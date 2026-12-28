""" Simulate a meteor which was fitted on the Earth with MetSim as it would look on another planet.

The meteoroid keeps its fitted properties, and the heights at which it erodes and fragments are moved to where
the same physical condition is reached on the planet. The encounter is hypothetical, as the orbit first has to
precess until it crosses the plane of the planet at the planet.

The simulated meteor can also be shown to a camera in orbit or on the ground, to see if it would be detected.

References:
    Vovk M., Brown P.G., Vida D. (2026), From Earth Meteors to Mars: Predicting Where to See the First
        Martian Meteors, arXiv:2608.16558
"""

from __future__ import print_function, division, absolute_import

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from wmpl.Dynesty.Likelihood import integrateLuminosity
from wmpl.MetSim.GUI import SimulationResults, copyConstants, loadConstants, saveConstants
from wmpl.MetSim.MetSimErosion import Constants, loadedConstantsRelativeToGround, runSimulation, \
    usesAtmDensityTable, zenithAngleAtSimulationBegin
from wmpl.Utils.AtmosphereDensity import atmDensPoly, atmDensTable, loadPlanetAtmosphere
from wmpl.Utils.CalibrateLuxLC import atmosphericExtinction
from wmpl.Utils.Math import expSegmentIntegral
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.PlanetEncounter import PLANETS, planetEntrySpeed


# Height at which the simulation on the planet starts (m)
H_INIT = 180000.0

# Height at which the zenith angle is the same as on the Earth (m)
ZENITH_ANGLE_HT = 100000.0

# Highest speed at which the ablation is stopped on the planet (m/s)
V_KILL_MAX = 3000.0

# Conditions by which the heights are moved: description, unit and the factor to this unit
CONDITIONS = {
    'dynamic_pressure': ("dynamic pressure", "kPa", 1e-3),
    'density': ("air density", "kg/m^3", 1.0),
    'energy': ("energy received per cross-section", "MJ/m^2", 1e-6)}

# Relative difference at which a condition counts as reached
CONDITION_TOLERANCE = 1e-6

# Height (m) and frame rate of the default camera, METEORCAM on the LightShip-1 orbiter
CAMERA_HT = 5720000.0
CAMERA_FPS = 15.0

# Constants with results of the fit or measurements on the Earth, which are reset for the planet
CONST_RESET = ('len_kill', 'wake_heights', 'atm_density_info', 'v_rotation', 'disruption_height', \
    'erosion_beg_vel', 'erosion_beg_mass', 'erosion_beg_dyn_press', 'mass_at_erosion_change', \
    'energy_per_cs_before_erosion', 'energy_per_mass_before_erosion', 'main_mass_exhaustion_ht', \
    'electron_density_meas_ht', 'electron_density_meas_q')



class HeightEvent(object):
    def __init__(self, label, height, field=None, entry=None):
        """ Container for an event at a given height, the start or the change of the erosion or a
            fragmentation entry, and for the height to which it is moved on the planet.

        Arguments:
            label: [str] Description of the event.
            height: [float] Height on the Earth (m).

        Keyword arguments:
            field: [str] Name of the height in the constants. None by default, for a fragmentation entry.
            entry: [FragmentationEntry object] Fragmentation entry. None by default.
        """

        self.label = label
        self.height = height
        self.field = field
        self.entry = entry

        # Name of the fragments to which the event happens, None for the main fragment, and if it only happens
        #   on the way up
        self.parent = getattr(entry, 'parent', None)
        self.upward_only = getattr(entry, 'upward_only', False)

        # Condition at the event on the Earth, and if it was falling to this value, None if the event did not
        #   happen on the Earth
        self.value = None
        self.falling = False

        # Height on the planet (m), None if the event does not happen there, and the reason
        self.height_planet = None
        self.reason = "only on the way up, not moved" if self.upward_only else "not active on the Earth"



def orderedEvents(const):
    """ List the events of a simulation in the order in which their heights can be moved to the planet, as the
        motion of a fragment depends on all events before.

    Arguments:
        const: [Constants object] Constants of the fit on the Earth.

    Return:
        [list] Groups of events which happen to the same fragment at the same height, first of the main
            fragment and then of the fragments which it makes, each from the top down.
    """

    events = []

    # The erosion can only change once it has started
    if const.erosion_on:
        events.append(HeightEvent("Erosion start", const.erosion_height_start, field='erosion_height_start'))
        events.append(HeightEvent("Erosion change", min(const.erosion_height_change, \
            const.erosion_height_start), field='erosion_height_change'))

    if const.fragmentation_on:
        for entry in const.fragmentation_entries:
            label = entry.frag_type
            if entry.mass_percent is not None:
                label += " {:.3g} %".format(entry.mass_percent)
            if entry.parent is not None:
                label += " of {:s}".format(entry.parent)

            events.append(HeightEvent(label, entry.height, entry=entry))

    # Take the events of the main fragment first, and then of the fragments made by the events already taken
    groups = []
    names, names_done = [None], []
    while names:

        generation = [event for event in events if event.parent in names]
        keys = [(-event.height, str(event.parent), event.upward_only) for event in generation]
        for key in sorted(set(keys)):
            groups.append([event for event, event_key in zip(generation, keys) if event_key == key])

        names_done += names
        names = set([getattr(event.entry, 'name', None) for event in generation]) - set(names_done)

    # Add the events of fragments which are never made
    return groups + [[event] for event in events if event.parent not in names_done]



def planetConstants(const, planet, atm_table, v_init, zenith_angle=None, P_0m=None):
    """ Make the constants of the meteoroid on a planet, without the erosion and the fragmentation, whose
        heights are set by moveHeights().

    Arguments:
        const: [Constants object] Constants of the fit on the Earth.
        planet: [str] Name of the planet, a key of PLANETS.
        atm_table: [tuple] Heights (m) and log10 of the densities (kg/m^3), see loadPlanetAtmosphere().
        v_init: [float] Speed at the beginning of the simulation, at the height H_INIT (m/s).

    Keyword arguments:
        zenith_angle: [float] Zenith angle at a height of 100 km (radians). None by default, for the angle
            which the meteor has on the Earth at this height.
        P_0m: [float] Power of a zero-magnitude meteor (W). None by default, for the one of the fit.

    Return:
        const_planet: [Constants object] Constants on the planet.
    """

    const_planet = copyConstants(const)

    # Remove the results of the fit and the settings which belong to the Earth
    const_default = Constants()
    for name in CONST_RESET:
        setattr(const_planet, name, getattr(const_default, name, 0.0))

    # Set the planet and its atmosphere
    gm_planet, radius = PLANETS[planet][2:]
    const_planet.planet = planet
    const_planet.r_earth = 1000*radius
    const_planet.g0 = 1000*gm_planet/radius**2
    const_planet.atm_density_model = 'table'
    const_planet.atm_table_ht, const_planet.atm_table_log10_rho = atm_table

    # Simulate the meteor down to the bottom of the density profile
    const_planet.h_init = H_INIT
    const_planet.h_kill = atm_table[0][0]
    const_planet.v_kill = min(const.v_kill, V_KILL_MAX)

    # Take the zenith angle from the Earth
    if zenith_angle is None:
        zenith_angle = zenithAngleAtSimulationBegin(ZENITH_ANGLE_HT, const.h_init, const.zenith_angle, \
            const.r_earth)
        if np.isnan(zenith_angle):
            raise ValueError("The meteor did not come down to 100 km on the Earth, so its zenith angle on " \
                "the planet has to be given")

    const_planet.v_init = v_init
    const_planet.zenith_angle = float(zenithAngleAtSimulationBegin(H_INIT, ZENITH_ANGLE_HT, zenith_angle, \
        const_planet.r_earth))

    if P_0m is not None:
        const_planet.P_0m = P_0m

    # Put the heights below the end of the simulation, where they are never reached
    const_planet.fragmentation_file_name = "metsim_fragmentation_{:s}.txt".format(planet)
    removeEvents(const_planet)

    return const_planet



def removeEvents(const):
    """ Remove the erosion and the fragmentation at given heights from the constants.

    Arguments:
        const: [Constants object] Constants, changed in place.

    Return:
        None
    """

    # Put the heights of the erosion where the simulation has ended
    const.erosion_height_start = const.h_kill
    const.erosion_height_change = const.h_kill
    const.fragmentation_entries = []



def applyEvent(const, event, height):
    """ Add an event to the constants at the given height.

    Arguments:
        const: [Constants object] Constants, changed in place.
        event: [HeightEvent object] The event.
        height: [float] Height at which it happens (m).

    Return:
        None
    """

    if event.entry is None:
        setattr(const, event.field, height)

    else:
        entry = event.entry.copyInputs()
        entry.height = height
        const.fragmentation_entries.append(entry)



def pathWithCondition(start, steps, const, condition):
    """ Compute the condition along the path of a fragment.

    Arguments:
        start: [ndarray] First row of the path, with the time (s), length (m), height (m), speed (m/s) and the
            energy received before (J/m^2), if the condition is the energy.
        steps: [ndarray] The time, length, height and speed after every time step.
        const: [Constants object] Constants of the simulation.
        condition: [str] Condition to compute, a key of CONDITIONS.

    Return:
        [ndarray] Path on the way down, whose rows are the time, length, height, speed and the condition.
    """

    path = np.vstack([start[:4], steps[steps[:, 0] > start[0]]])
    _, length, height, vel = path.T

    if usesAtmDensityTable(const):
        values = atmDensTable(height, const.atm_table_ht, const.atm_table_log10_rho)
    else:
        values = atmDensPoly(height, const.dens_co)

    if condition == 'dynamic_pressure':
        values = values*vel**2

    # Add up the energy along the path
    elif condition == 'energy':
        dist = np.diff(length)
        energy = 0.5*expSegmentIntegral(values[:-1], np.diff(np.log(values))/dist, dist) \
            *(vel[:-1]**2 + vel[1:]**2)/2
        values = start[4] + np.append(0.0, np.cumsum(energy))

    return np.c_[path, values][:np.argmin(height) + 1]



def fragmentPaths(const, condition):
    """ Simulate the motion of the main fragment and of the fragments with a name.

    Arguments:
        const: [Constants object] Constants of the simulation.
        condition: [str] Condition to compute along the paths, a key of CONDITIONS.

    Return:
        paths: [dict] Paths from pathWithCondition() of the fragments of every name, None for the main one.
    """

    const = copyConstants(const)
    const.fragmentation_show_individual_lcs = True

    # Turn all grains to dust which vanishes at once, as they do not change the motion of the fragments
    const.erosion_grain_distribution = 'powerlaw'
    const.disruption_mass_grain_ratio = 1.0
    for item in [const] + const.fragmentation_entries:
        for name in ('erosion_mass_min', 'erosion_mass_max', 'grain_mass_min', 'grain_mass_max'):
            if getattr(item, name, None) is not None:
                setattr(item, name, const.m_kill)

    # Take the time, length, height and speed of the main fragment while it exists
    results = np.array(runSimulation(const)[1], dtype=np.float64)
    steps = results[results[:, 19] > 0][:, [0, 18, 17, 19]]
    paths = {None: pathWithCondition([0.0, 0.0, const.h_init, const.v_init, 0.0], steps, const, condition)}

    # Take the first fragments of every name
    for entry in const.fragmentation_entries:
        if (entry.name is None) or (entry.name in paths) or (not len(entry.main_motion_time_data)):
            continue

        # Start at the point where the parent was at the entry, or where it was last if nothing is left of it
        start = rowAtHeight(paths[entry.parent], entry.height)[0]
        if start is None:
            start = paths[entry.parent][-1]

        steps = np.c_[entry.main_motion_time_data, entry.main_length_data, entry.main_frag_height_data, \
            entry.main_vel_data]
        paths[entry.name] = pathWithCondition(start, steps, const, condition)

    return paths



def rowBetween(path, i, fraction):
    """ Interpolate a path between two of its rows, exponentially in the condition as in the density.

    Arguments:
        path: [ndarray] Path of a fragment, see fragmentPaths().
        i: [int] Index of the second row.
        fraction: [float] Fraction of the way from the first row to the second one.

    Return:
        [ndarray] Interpolated row.
    """

    row = path[i - 1] + fraction*(path[i] - path[i - 1])
    log_values = np.log(np.maximum(path[i - 1:i + 1, 4], 1e-300))
    row[4] = np.exp(log_values[0] + fraction*(log_values[1] - log_values[0]))

    return row



def rowAtHeight(path, height):
    """ Interpolate a path to a height.

    Arguments:
        path: [ndarray] Path of a fragment, see fragmentPaths().
        height: [float] Height (m).

    Return:
        (row, falling):
            - row: [ndarray] Row of the path at the height, or the first one if the path starts below it. None
                if the fragment does not come down to the height.
            - falling: [bool] True if the condition was higher before.
    """

    if height >= path[0, 2]:
        return path[0], False

    below = np.nonzero(path[:, 2] <= height)[0]
    if not len(below):
        return None, False

    i = below[0]
    row = rowBetween(path, i, (height - path[i - 1, 2])/(path[i, 2] - path[i - 1, 2]))

    return row, np.max(path[:i, 4]) > row[4]*(1 + CONDITION_TOLERANCE)



def rowAtCondition(path, value, falling):
    """ Find where a condition is reached for the first time on the way down.

    Arguments:
        path: [ndarray] Path of a fragment, see fragmentPaths().
        value: [float] Value of the condition.
        falling: [bool] Find where the condition falls to the value after it was higher, instead of where it
            rises to it.

    Return:
        [ndarray] Row of the path at which the condition is reached, None if it never is.
    """

    # Skip the part of the path before the condition is higher
    first = 0
    if falling:
        higher = np.nonzero(path[:, 4] > value*(1 + CONDITION_TOLERANCE))[0]
        if not len(higher):
            return None
        first = higher[0]
        reached = path[first:, 4] <= value*(1 + CONDITION_TOLERANCE)

    else:
        reached = path[:, 4] >= value*(1 - CONDITION_TOLERANCE)

    if not np.any(reached):
        return None

    i = first + np.argmax(reached)
    if i == 0:
        return path[0]

    # Interpolate between the two rows, the condition of which is not the same
    log_before, log_after = np.log(np.maximum(path[i - 1:i + 1, 4], 1e-300))

    return rowBetween(path, i, np.clip((np.log(value) - log_before)/(log_after - log_before), 0.0, 1.0))



def moveHeights(const, const_planet, condition='dynamic_pressure'):
    """ Move the heights at which the meteoroid erodes and fragments to where the same condition is reached
        for the first time on the planet, on the path of the fragment to which the event happens. An event
        does not happen on the planet if its condition is not reached there, or if it did not happen on the
        Earth. If the condition was higher before the event on the Earth, e.g. below the peak of the dynamic
        pressure, it also has to fall to the value on the planet.

    Arguments:
        const: [Constants object] Constants of the fit on the Earth.
        const_planet: [Constants object] Constants on the planet from planetConstants(), changed in place.

    Keyword arguments:
        condition: [str] Condition which has to be the same, a key of CONDITIONS. The dynamic pressure by
            default.

    Return:
        events: [list] HeightEvent objects with the heights on the planet, in the order of orderedEvents().
    """

    # Start on both planets without any events, and add them one after another
    const_earth = copyConstants(const)
    removeEvents(const_earth)
    paths_earth, paths_planet = fragmentPaths(const_earth, condition), fragmentPaths(const_planet, condition)

    erosion_started = False
    groups = orderedEvents(const)
    for events in groups:

        parent = events[0].parent
        if (parent not in paths_earth) or events[0].upward_only:
            continue

        row, falling = rowAtHeight(paths_earth[parent], events[0].height)
        if row is None:
            continue

        # Find where the fragment reaches the condition on the planet, if it is made there
        row_planet, reason = None, "no fragments {:s} are made".format(str(parent))
        if parent in paths_planet:

            row_planet = rowAtCondition(paths_planet[parent], row[4], falling)

            # Describe why the condition is not reached
            values = CONDITIONS[condition][2]*paths_planet[parent][:, 4]
            reason = "not reached, at most {:.4g}".format(np.max(values))
            if falling and (np.max(values) > CONDITIONS[condition][2]*row[4]):
                reason = "not reached, falls only to {:.4g}".format(values[-1])

        for event in events:

            event.value, event.falling = row[4], falling
            applyEvent(const_earth, event, event.height)

            # The erosion can only change if it has started
            if (event.field == 'erosion_height_change') and (not erosion_started):
                event.reason = "the erosion does not start"
                continue

            event.reason = reason
            if row_planet is not None:
                event.height_planet, event.reason = row_planet[2], ""
                applyEvent(const_planet, event, event.height_planet)
                erosion_started = erosion_started or (event.field == 'erosion_height_start')

        # Simulate the motion with these events
        paths_earth = fragmentPaths(const_earth, condition)
        if row_planet is not None:
            paths_planet = fragmentPaths(const_planet, condition)

    return [event for events in groups for event in events]



def peakOfLightCurve(sr):
    """ Find the peak of a simulated light curve.

    Arguments:
        sr: [SimulationResults object] Results of the simulation.

    Return:
        (mag, ht):
            - mag: [float] Absolute magnitude at the peak.
            - ht: [float] Height of the leading fragment at the peak (m).
    """

    i = np.argmin(sr.abs_magnitude)

    return sr.abs_magnitude[i], sr.leading_frag_height_arr[i]



def simulateOnPlanet(const, planet, atm_table, v_init, condition='dynamic_pressure', zenith_angle=None, \
    P_0m=None):
    """ Simulate a meteor fitted on the Earth also on another planet.

    Arguments:
        const: [Constants object] Constants of the fit on the Earth.
        planet: [str] Name of the planet, a key of PLANETS.
        atm_table: [tuple] Heights (m) and log10 of the densities (kg/m^3), see loadPlanetAtmosphere().
        v_init: [float] Speed at the beginning of the simulation on the planet, at the height H_INIT (m/s).

    Keyword arguments:
        condition: [str] Condition which has to be the same at the erosion and the fragmentation, a key of
            CONDITIONS. The dynamic pressure by default.
        zenith_angle: [float] Zenith angle on the planet at a height of 100 km (radians). None by default, for
            the one on the Earth.
        P_0m: [float] Power of a zero-magnitude meteor on the planet (W). None by default, for the one of the
            fit.

    Return:
        (sr_earth, sr_planet, events):
            - sr_earth: [SimulationResults object] Simulation on the Earth.
            - sr_planet: [SimulationResults object] Simulation on the planet, with its constants in const.
            - events: [list] HeightEvent objects, see moveHeights().
    """

    const = copyConstants(const)
    const.dens_co = np.array(const.dens_co)

    const_planet = planetConstants(const, planet, atm_table, v_init, zenith_angle=zenith_angle, P_0m=P_0m)
    events = moveHeights(const, const_planet, condition=condition)

    # Simulate the light curves, which start and end without light
    with np.errstate(divide='ignore'):
        sr_earth = SimulationResults(const, *runSimulation(const))
        sr_planet = SimulationResults(const_planet, *runSimulation(const_planet))

    return sr_earth, sr_planet, events



def eventLines(events, condition, planet):
    """ Describe the heights on the Earth and on the planet in a table.

    Arguments:
        events: [list] HeightEvent objects from moveHeights().
        condition: [str] Condition by which they were moved, a key of CONDITIONS.
        planet: [str] Name of the planet.

    Return:
        [str] Lines of the table.
    """

    description, unit, factor = CONDITIONS[condition]

    lines = ["Heights moved to where the {:s} is the same:".format(description), \
        "{:<20s}{:>12s}{:>12s}{:>13s}".format("", "Earth (km)", unit, "{:s} (km)".format( \
        planet.capitalize()))]

    for event in events:

        # Write the condition only for the events which happened on the Earth
        value = "" if (event.value is None) else "{:.4g}".format(factor*event.value)
        height = "-" if (event.height_planet is None) else "{:.3f}".format(event.height_planet/1000)

        notes = [event.reason] if event.reason else []
        if event.falling:
            notes.append("on the falling side")

        lines.append("{:<20s}{:>12.3f}{:>12s}{:>13s}  {:s}".format(event.label, event.height/1000, value, \
            height, ", ".join(notes)).rstrip())


    return "\n".join(lines)



def plotLightCurves(sr_earth, sr_planet, events, file_path, mag_range=6.0):
    """ Plot the light curves on the Earth and on the planet against the height.

    Arguments:
        sr_earth: [SimulationResults object] Simulation on the Earth.
        sr_planet: [SimulationResults object] Simulation on the planet.
        events: [list] HeightEvent objects from moveHeights().
        file_path: [str] Path to the image file.

    Keyword arguments:
        mag_range: [float] Magnitudes shown below the fainter peak. 6 by default.

    Return:
        None
    """

    fig, axes = plt.subplots(ncols=2, sharex=True, sharey=True, figsize=(8, 5))

    # Mark the heights of the events which happen
    heights_events = [[event.height for event in events if event.value is not None], \
        [event.height_planet for event in events if event.height_planet is not None]]

    peaks = [peakOfLightCurve(sr) for sr in (sr_earth, sr_planet)]
    mag_faintest = max([mag for mag, _ in peaks]) + mag_range
    names = ["Earth", "{:s} (hypothetical)".format(sr_planet.const.planet.capitalize())]

    heights_shown = []
    for ax, sr, name, heights, (mag, ht), color in zip(axes, (sr_earth, sr_planet), names, heights_events, \
        peaks, ('tab:blue', 'tab:red')):

        # Take the steps with some light in the order of the heights
        lit = np.isfinite(sr.abs_magnitude) & (sr.leading_frag_height_arr > 0)
        mag_arr, ht_arr = sr.abs_magnitude[lit], sr.leading_frag_height_arr[lit]/1000
        heights_shown += list(ht_arr[mag_arr < mag_faintest])

        ax.plot(mag_arr, ht_arr, color=color)
        ax.plot(mag, ht/1000, marker='*', color='k', markersize=10, linestyle='none', \
            label="Peak, {:.1f} mag at {:.1f} km".format(mag, ht/1000))

        # Mark the heights on the light curve
        if len(heights):
            order = np.argsort(ht_arr)
            ax.plot(np.interp(np.array(heights)/1000, ht_arr[order], mag_arr[order]), \
                np.array(heights)/1000, marker='o', color='k', markersize=4, markerfacecolor='w', \
                linestyle='none', label="Erosion or fragmentation")

        ax.set_title("{:s}, {:.1f} km/s".format(name, sr.const.v_init/1000))
        ax.set_xlabel("Absolute magnitude")
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', fontsize='small')

    axes[0].set_ylabel("Height (km)")
    axes[0].set_xlim(mag_faintest, min([mag for mag, _ in peaks]) - 1)
    axes[0].set_ylim(min(heights_shown) - 3, max(heights_shown) + 15)

    fig.tight_layout()
    fig.savefig(file_path, dpi=200)
    plt.close(fig)



def apparentMagnitudes(sr, camera_ht, camera_dist=0.0, extinction=0.0):
    """ Compute the apparent magnitudes of a simulated meteor for a camera above a spherical planet.

    Arguments:
        sr: [SimulationResults object] Results of the simulation.
        camera_ht: [float] Height of the camera (m).

    Keyword arguments:
        camera_dist: [float] Distance along the ground between the camera and the brightest point of the
            meteor, to the side of its path (m). 0 by default.
        extinction: [float] Extinction for a camera below the meteor (magnitudes per air mass). 0 by default.

    Return:
        (mag, cam_range):
            - mag: [ndarray] Apparent magnitude at every time step, inf without light and below the horizon.
            - cam_range: [ndarray] Range between the camera and the brightest fragment (m).
    """

    radius, zenith_angle = sr.const.r_earth, sr.const.zenith_angle
    length, peak = sr.brightest_length_arr, np.argmin(sr.abs_magnitude)
    r_meteor, r_camera = radius + sr.brightest_height_arr, radius + camera_ht

    if extinction and (r_camera >= r_meteor[peak]):
        raise ValueError("The extinction can only be given for a camera below the meteor")

    # Compute the angle which the meteor and the camera make at the centre of the planet
    path_angle = np.arctan2(length*np.sin(zenith_angle), \
        radius + sr.const.h_init - length*np.cos(zenith_angle))
    cos_angle = np.cos(path_angle - path_angle[peak])*np.cos(camera_dist/radius)

    cam_range = np.sqrt(r_camera**2 + r_meteor**2 - 2*r_camera*r_meteor*cos_angle)

    # Find when the meteor shines and is not hidden by the planet
    horizon_angle = np.arccos(radius/r_camera) + np.arccos(np.minimum(radius/r_meteor, 1.0))
    seen = (sr.luminosity_arr > 0) & (np.arccos(np.clip(cos_angle, -1.0, 1.0)) < horizon_angle)

    mag = np.full(len(length), np.inf)
    mag[seen] = sr.abs_magnitude[seen] + 5*np.log10(cam_range[seen]/100000.0)

    if extinction:
        elevation = np.arcsin(np.clip((r_meteor*cos_angle - r_camera)[seen]/cam_range[seen], 0.0, 1.0))
        mag[seen] += atmosphericExtinction(np.degrees(elevation), camera_ht, k=extinction)

    return mag, cam_range



def frameMagnitudes(time_arr, mag, dt, fps, n_starts=100):
    """ Average the light of a meteor over the frames of a camera without gaps between them. The first frame
        can start at any time, so the frames are computed for evenly spaced starts.

    Arguments:
        time_arr: [ndarray] Time at the end of every step of the simulation (s).
        mag: [ndarray] Apparent magnitude at every step.
        dt: [float] Time step of the simulation (s).
        fps: [float] Frames per second.

    Keyword arguments:
        n_starts: [int] Number of the starts of the first frame. 100 by default.

    Return:
        (frame_ends, frame_mag):
            - frame_ends: [ndarray] Times at the end of the frames (s), with a row for every start.
            - frame_mag: [ndarray] Apparent magnitudes of the frames, inf without light.
    """

    # Add a frame without light before the simulation, so that the first frames are averaged in full
    time_beg = time_arr[0] - dt
    time_dark, mag_dark = np.append(time_beg, time_arr), np.append(np.inf, mag)

    n_frames = int(np.ceil((time_arr[-1] - time_beg)*fps)) + 1
    frame_ends = time_beg + (np.arange(n_frames) + np.arange(n_starts)[:, np.newaxis]/n_starts)/fps

    with np.errstate(divide='ignore'):
        frame_mag = integrateLuminosity(time_dark, frame_ends.ravel(), 10**(-0.4*mag_dark), 1.0/fps, fps, \
            1.0)[1]

    # Take no light in the frames after the end of the simulation
    frame_mag[np.isnan(frame_mag)] = np.inf

    return frame_ends, frame_mag.reshape(frame_ends.shape)



def detectInFrames(frame_mag, limiting_mag, min_frames):
    """ Count the frames in which a meteor is seen, and find the limiting magnitude which it needs.

    Arguments:
        frame_mag: [ndarray] Apparent magnitudes of the frames, with a row for every start of the first frame.
        limiting_mag: [float] Apparent limiting magnitude for moving objects.
        min_frames: [int] Number of consecutive frames needed for a detection.

    Return:
        (n_seen, mag_needed):
            - n_seen: [ndarray] Largest number of consecutive frames up to the limit, for every start.
            - mag_needed: [ndarray] Limiting magnitude at which the meteor is just detected, for every start.
    """

    n_seen, n_row = np.zeros((2, len(frame_mag)), dtype=int)
    for mag in frame_mag.T:
        n_row = (n_row + 1)*(mag <= limiting_mag)
        n_seen = np.maximum(n_seen, n_row)

    # Take the faintest of the consecutive frames where they are the brightest
    mag_needed = np.full(len(frame_mag), np.inf)
    for i in range(frame_mag.shape[1] - min_frames + 1):
        mag_needed = np.minimum(mag_needed, np.max(frame_mag[:, i:i + min_frames], axis=1))

    return n_seen, mag_needed



def detectionLines(mag, cam_range, frame_mag, limiting_mag, min_frames):
    """ Describe if and how well a camera detects a meteor.

    Arguments:
        mag: [ndarray] Apparent magnitudes from apparentMagnitudes().
        cam_range: [ndarray] Ranges from apparentMagnitudes() (m).
        frame_mag: [ndarray] Magnitudes of the frames from frameMagnitudes().
        limiting_mag: [float] Apparent limiting magnitude for moving objects.
        min_frames: [int] Number of consecutive frames needed for a detection.

    Return:
        [str] Lines of the description.
    """

    peak = np.argmin(mag)
    if np.isinf(mag[peak]):
        return "Not detected, the meteor is below the horizon of the camera"

    n_seen, mag_needed = detectInFrames(frame_mag, limiting_mag, min_frames)
    detected = 100*np.mean(n_seen >= min_frames)
    answer = {0: "no", 100: "yes"}.get(detected, "in {:.0f} % of the cases".format(detected))

    # Compare the limit with the one which is enough for every start of the first frame
    margin = limiting_mag - np.max(mag_needed)
    comparison = "which is {:.2f} mag {:s} than the limit".format(abs(margin), \
        "brighter" if (margin >= 0) else "fainter")
    if np.isinf(margin):
        comparison = "as the light is too short"

    return "\n".join([ \
        "Peak apparent magnitude: {:.2f} at a range of {:.1f} km".format(mag[peak], cam_range[peak]/1000), \
        "Brightest frame: {:.2f} to {:.2f} mag, depending on when the frames start".format( \
            *np.sort(np.min(frame_mag, axis=1))[[0, -1]]), \
        "Consecutive frames brighter than the limiting magnitude {:.2f}: {:d} to {:d}".format( \
            limiting_mag, np.min(n_seen), np.max(n_seen)), \
        "Detected in at least {:d} frames: {:s}".format(min_frames, answer), \
        "Limiting magnitude needed to always detect it: {:.2f}, {:s}".format(np.max(mag_needed), \
            comparison)])



def plotDetection(time_arr, mag, frame_mid, frame_mag, limiting_mag, title, file_path):
    """ Plot the apparent magnitude of a meteor, the frames of the camera and its limiting magnitude.

    Arguments:
        time_arr: [ndarray] Time at every step of the simulation (s).
        mag: [ndarray] Apparent magnitudes from apparentMagnitudes().
        frame_mid: [ndarray] Times at the middle of the frames (s).
        frame_mag: [ndarray] Magnitudes of the frames.
        limiting_mag: [float] Apparent limiting magnitude for moving objects.
        title: [str] Title of the plot.
        file_path: [str] Path to the image file.

    Return:
        None
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    # Show the time from the peak
    peak = np.argmin(mag)
    time_peak = time_arr[peak]
    ax.plot(time_arr - time_peak, mag, color='tab:red', label="Simulation, peak {:.1f} mag".format(mag[peak]))

    # Fill the frames which are bright enough
    seen = frame_mag <= limiting_mag
    for mask, color, label in ((seen, 'k', "Frame above the limit"), (~seen, 'w', "Frame below the limit")):
        ax.plot(frame_mid[mask] - time_peak, frame_mag[mask], marker='o', color='k', markersize=4, \
            markerfacecolor=color, linestyle='none', label=label)

    ax.axhline(limiting_mag, color='k', linestyle='--', linewidth=1, \
        label="Limiting magnitude {:.1f}".format(limiting_mag))

    # Show the light curve down to below the limit
    mag_faintest = max(limiting_mag, mag[peak]) + 1.5
    shown = time_arr[mag < mag_faintest] - time_peak
    margin = 0.05*(shown[-1] - shown[0]) + 0.05
    ax.set_xlim(shown[0] - margin, shown[-1] + margin)
    ax.set_ylim(mag_faintest, min(limiting_mag, mag[peak]) - 1)

    ax.set_title(title)
    ax.set_xlabel("Time from the peak (s)")
    ax.set_ylabel("Apparent magnitude")
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize='small')

    fig.tight_layout()
    fig.savefig(file_path, dpi=200)
    plt.close(fig)



def printEntrySpeed(planet, a, e, incl):
    """ Compute the entry speed at the height at which the simulation starts, and print its range.

    Arguments:
        planet: [str] Name of the planet, a key of PLANETS.
        a: [float] Semi-major axis of the meteoroid (AU).
        e: [float] Eccentricity.
        incl: [float] Inclination (radians).

    Return:
        [float] Speed on a circular orbit of the planet, or the middle of the range if the orbit of the
            meteoroid does not cross it (m/s).
    """

    v_mean, v_min, v_max = planetEntrySpeed(a, e, incl, planet=planet, ht=H_INIT/1000)
    if np.isnan(v_min):
        raise ValueError("The orbit with a = {:.3f} AU and e = {:.3f} does not reach the orbit of " \
            "{:s}".format(a, e, planet.capitalize()))

    if np.isnan(v_mean):
        v_mean = (v_min + v_max)/2

    print("Orbit: a = {:.3f} AU, e = {:.3f}, i = {:.2f} deg".format(a, e, np.degrees(incl)))
    print("Entry speed at {:s}: {:.2f} km/s ({:.2f} to {:.2f} km/s along its orbit)".format( \
        planet.capitalize(), v_mean, v_min, v_max))

    return 1000*v_mean



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Simulate a meteor which was fitted on the Earth with MetSim as it would look on another planet.")

    arg_parser.add_argument('fit_path', metavar='FIT_JSON', type=str, \
        help='Path to the JSON file with the MetSim fit.')

    arg_parser.add_argument('--atmosphere', metavar='ATM_CSV', type=str, required=True, \
        help='Path to a text file with the density profile of the planet: the height (km) and the density (kg/m^3) in the first two columns, from the ground to at least 180 km.')

    arg_parser.add_argument('--planet', metavar='PLANET', type=str, choices=sorted(PLANETS), default='mars', \
        help='Planet: venus, earth or mars. Mars by default.')

    arg_parser.add_argument('--trajectory', metavar='TRAJ_PICKLE', type=str, \
        help='Path to the trajectory pickle file, from which the orbit is taken.')

    arg_parser.add_argument('--orbit', metavar=('A', 'E', 'INCL'), type=float, nargs=3, \
        help='Semi-major axis (AU), eccentricity and inclination (deg) of the orbit, instead of the ones of the trajectory.')

    arg_parser.add_argument('--speed', metavar='SPEED', type=float, \
        help='Speed at 180 km above the planet (km/s), instead of the one computed from the orbit.')

    arg_parser.add_argument('--condition', metavar='CONDITION', type=str, choices=sorted(CONDITIONS), \
        default='dynamic_pressure', \
        help='Condition which has to be the same at the erosion and the fragmentation: dynamic_pressure, density or energy (received per cross-section). dynamic_pressure by default.')

    arg_parser.add_argument('--zenith', metavar='ZENITH_ANGLE', type=float, \
        help='Zenith angle on the planet at a height of 100 km (deg). The one on the Earth by default.')

    arg_parser.add_argument('--p0m', metavar='POWER', type=float, \
        help='Power of a zero-magnitude meteor on the planet (W), which depends on the camera. The one of the fit by default.')

    arg_parser.add_argument('--limiting_mag', metavar='MAG', type=float, \
        help='Apparent limiting magnitude of a camera for moving objects. If given, the script computes if the camera would detect the meteor on the planet, with the options below.')

    arg_parser.add_argument('--camera_ht', metavar='HEIGHT', type=float, default=CAMERA_HT/1000, \
        help='Height of the camera above the surface (km), 0 for a camera on the ground. {:.0f} km by default, the orbit of METEORCAM on LightShip-1.'.format(CAMERA_HT/1000))

    arg_parser.add_argument('--camera_dist', metavar='DISTANCE', type=float, default=0.0, \
        help='Distance along the ground between the camera and the brightest point of the meteor, to the side of its path (km). 0 by default.')

    arg_parser.add_argument('--fps', metavar='FPS', type=float, default=CAMERA_FPS, \
        help='Frames per second of the camera. {:.0f} by default.'.format(CAMERA_FPS))

    arg_parser.add_argument('--min_frames', metavar='FRAMES', type=int, default=4, \
        help='Number of consecutive frames in which the meteor has to be brighter than the limit. 4 by default.')

    arg_parser.add_argument('--extinction', metavar='EXTINCTION', type=float, default=0.0, \
        help='Extinction in the atmosphere of the planet for a camera on the ground (magnitudes per air mass). 0 by default.')

    arg_parser.add_argument('--output_dir', metavar='OUTPUT_DIR', type=str, \
        help='Folder for the results. The folder of the fit by default.')

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    if (cml_args.speed is None) and (cml_args.orbit is None) and (cml_args.trajectory is None):
        arg_parser.error("give the trajectory, the orbit or the speed on the planet")

    if (cml_args.camera_ht < 0) or (cml_args.fps <= 0) or (cml_args.min_frames < 1):
        arg_parser.error("the height of the camera cannot be negative, and the frame rate and the number " \
            "of frames have to be positive")

    ############################

    planet_name = cml_args.planet.capitalize()

    # Load the fit, and convert it to the ground if it was saved with the rotation of the Earth
    const, const_json = loadConstants(cml_args.fit_path)
    if cml_args.trajectory is not None:
        traj = loadPickle(*os.path.split(os.path.abspath(cml_args.trajectory)))
        const = loadedConstantsRelativeToGround(const, const_json, traj)

    # Take the orbit of the trajectory if none is given
    orbit = cml_args.orbit
    if (orbit is None) and (cml_args.speed is None):
        if traj.orbit.a is None:
            arg_parser.error("the trajectory has no orbit, so give the orbit or the speed on the planet")
        orbit = [traj.orbit.a, traj.orbit.e, np.degrees(traj.orbit.i)]

    print()
    print("The encounter with {:s} is hypothetical: the orbit first has to precess until it crosses the " \
        "plane of the planet at the planet.".format(planet_name))
    print()

    try:
        atm_table = loadPlanetAtmosphere(cml_args.atmosphere, ht_top=H_INIT)

        if cml_args.speed is not None:
            v_init = 1000*cml_args.speed
            print("Entry speed at {:s}: {:.2f} km/s (given)".format(planet_name, cml_args.speed))
        else:
            v_init = printEntrySpeed(cml_args.planet, orbit[0], orbit[1], np.radians(orbit[2]))

        sr_earth, sr_planet, events = simulateOnPlanet(const, cml_args.planet, atm_table, v_init, \
            condition=cml_args.condition, P_0m=cml_args.p0m, \
            zenith_angle=(None if cml_args.zenith is None else np.radians(cml_args.zenith)))

        if cml_args.limiting_mag is not None:
            mag_arr, range_arr = apparentMagnitudes(sr_planet, 1000*cml_args.camera_ht, \
                camera_dist=1000*cml_args.camera_dist, extinction=cml_args.extinction)

    except ValueError as e:
        arg_parser.error(str(e))

    print()
    print(eventLines(events, cml_args.condition, cml_args.planet))
    print()

    for name, sr in [("Earth", sr_earth), (planet_name, sr_planet)]:
        mag, ht = peakOfLightCurve(sr)
        print("{:s}: {:.2f} km/s, peak magnitude {:.2f} at {:.2f} km (zero-magnitude power {:.0f} W)" \
            "".format(name, sr.const.v_init/1000, mag, ht/1000, sr.const.P_0m))

    # Report the fragments which reach the ground
    at_ground = sr_planet.leading_frag_height_arr < sr_planet.const.h_kill
    if np.any(at_ground):
        print("Fragments reach the bottom of the density profile at {:.2f} km with up to {:.1f} km/s" \
            "".format(sr_planet.const.h_kill/1000, np.max(sr_planet.leading_frag_vel_arr[at_ground])/1000))

    # Save the simulation and the plot
    output_dir = cml_args.output_dir
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(cml_args.fit_path))

    base_name = "{:s}_{:s}".format(os.path.splitext(os.path.basename(cml_args.fit_path))[0], cml_args.planet)
    saveConstants(sr_planet.const, output_dir, base_name + ".json")
    plotLightCurves(sr_earth, sr_planet, events, os.path.join(output_dir, base_name + ".png"))
    file_names = [base_name + ".json", base_name + ".png"]

    # Check if the camera detects the meteor
    if cml_args.limiting_mag is not None:

        frame_ends, frame_mag = frameMagnitudes(sr_planet.time_arr, mag_arr, sr_planet.const.dt, cml_args.fps)

        camera = "Camera {:.0f} km above {:s}, {:.0f} km to the side, {:g} fps".format(cml_args.camera_ht, \
            planet_name, cml_args.camera_dist, cml_args.fps)
        print()
        print(camera)
        print(detectionLines(mag_arr, range_arr, frame_mag, cml_args.limiting_mag, cml_args.min_frames))

        # Plot the frames for one start, if the meteor is above the horizon
        if np.any(np.isfinite(mag_arr)):
            file_names.append(base_name + "_detection.png")
            plotDetection(sr_planet.time_arr, mag_arr, frame_ends[0] - 0.5/cml_args.fps, frame_mag[0], \
                cml_args.limiting_mag, camera, os.path.join(output_dir, file_names[-1]))

    print()
    print("Saved to {:s}: {:s}".format(output_dir, ", ".join(file_names)))
