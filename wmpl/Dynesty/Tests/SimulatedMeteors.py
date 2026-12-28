""" Simulated meteors observed with noise, shared by the tests of the quick fit and of the fit window. """

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Dynesty.FitProblem import makeFitProblem
from wmpl.MetSim.GUI import FragmentationEntry, SimulationResults
from wmpl.MetSim.MetSimErosion import Constants, runSimulation
from wmpl.MetSim.VisiblePoints import VisiblePoints


# Noise of the simulated observations, and their frame rate
MAG_NOISE = 0.1
LENGTH_NOISE = 20.0
FPS = 25.0

# Meteoroid without erosion, which is simulated in a few milliseconds
FAINT = dict(v_init=30000.0, zenith_angle=np.radians(40.0), m_init=2e-5, rho=1000.0, sigma=0.02e-6, \
    erosion_on=False, disruption_on=False, h_init=120000.0, h_kill=60000.0)

# Fireball with a weak and a strong flare, whose dust is released at once
FIREBALL = dict(FAINT, v_init=18000.0, m_init=5.0, rho=3300.0, sigma=0.008e-6, gamma=1.0, h_kill=25000.0, \
    v_kill=3000.0, dt=0.01, fragmentation_on=True, fragmentation_entries=[ \
        FragmentationEntry("D", 57000.0, None, 1.0, None, None, None, 1e-7, 1e-6, 2.0), \
        FragmentationEntry("D", 47000.0, None, 5.0, None, None, None, 1e-7, 1e-6, 2.0)])

# Values of the manual fit of the faint meteor
FAINT_START = dict(m_init=3e-5, v_init=30300.0)



def makeConstants(values):
    """ Make the constants of a simulated meteor.

    Arguments:
        values: [dict] Values of the constants.

    Return:
        const: [Constants object] Constants with the default polynomial of the atmosphere density.
    """

    const = Constants()
    const.atm_density_model = 'polynomial'
    const.v_rotation = 0.0
    for name, value in copy.deepcopy(values).items():
        setattr(const, name, value)

    return const



def observeMeteor(const, faintest_magnitude):
    """ Simulate a meteor and observe it with noise from two stations.

    Arguments:
        const: [Constants object] Constants of the meteor.
        faintest_magnitude: [float] Faintest absolute magnitude which is observed.

    Return:
        light_curves, lengths, height_ref: [tuple] The points as lists of VisiblePoints objects, and the
            height at which the lengths are zero (m).
    """

    rng = np.random.default_rng(1)

    simulation = SimulationResults(const, *runSimulation(const))
    time_arr = simulation.time_arr

    visible = simulation.abs_magnitude < faintest_magnitude
    time_beg, time_end = np.min(time_arr[visible]), np.max(time_arr[visible])
    height_ref, length_ref = [np.interp(time_beg, time_arr, values_arr) for values_arr in \
        (simulation.leading_frag_height_arr, simulation.leading_frag_length_arr)]

    light_curves, lengths = [], []
    for number, station_id in enumerate(('XX0001', 'XX0002')):

        time_data = np.arange(time_beg + (number + 0.5)/(3*FPS), time_end, 1/FPS)
        height_data = np.interp(time_data, time_arr, simulation.leading_frag_height_arr)

        # Average the light over every frame
        luminosity = np.array([np.mean(simulation.luminosity_arr[np.abs(time_arr - time) < 0.5/FPS]) \
            for time in time_data])
        abs_mag_data = -2.5*np.log10(luminosity/const.P_0m) + rng.normal(0, MAG_NOISE, len(time_data))

        len_data = np.interp(time_data, time_arr, simulation.leading_frag_length_arr) - length_ref \
            + rng.normal(0, LENGTH_NOISE, len(time_data))

        light_curves.append(VisiblePoints(station_id, 'trajectory', time_data - time_beg, height_data, \
            abs_mag_data=abs_mag_data, number=number))
        lengths.append(VisiblePoints(station_id, 'trajectory', time_data - time_beg, height_data, \
            len_data=len_data, number=number))

    return light_curves, lengths, height_ref



def simulatedProblem(values, start, fit_params, faintest_magnitude=5.0, **kwargs):
    """ Make the problem of a simulated meteor with a manual fit which is not right.

    Arguments:
        values: [dict] True values of the constants.
        start: [dict] Constants which are different in the manual fit.
        fit_params: [list of str] Fitted parameters.

    Keyword arguments:
        faintest_magnitude: [float] Faintest absolute magnitude which is observed. 5 by default.
        **kwargs: Other options of makeFitProblem.

    Return:
        [FitProblem object] The problem.
    """

    light_curves, lengths, height_ref = observeMeteor(makeConstants(values), faintest_magnitude)

    return makeFitProblem(makeConstants(dict(values, **start)), light_curves, lengths, height_ref, \
        fit_params=fit_params, **kwargs)



def faintProblem(start=FAINT_START, **kwargs):
    """ Make the problem of the mass and the speed of the faint meteor.

    Keyword arguments:
        start: [dict] Constants which are different in the manual fit. FAINT_START by default.
        **kwargs: Other options of makeFitProblem.

    Return:
        [FitProblem object] The problem.
    """

    return simulatedProblem(FAINT, start, ['m_init', 'v_init'], **kwargs)
