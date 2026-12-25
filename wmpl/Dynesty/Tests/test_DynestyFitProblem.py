""" Tests that the problem of a fit made from the MetSim GUI starts with the simulation shown in the GUI, and
    that the GUI shows the simulation of the fit after its values were applied.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFitProblem.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import pickle
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import pytest
from scipy.stats import norm

from wmpl.Utils.Tests.OptionalModules import missingModuleReason

# The GUI needs PyQt5
PYQT5_MISSING = missingModuleReason('PyQt5.QtWidgets')
if PYQT5_MISSING is not None:
    pytest.skip(PYQT5_MISSING, allow_module_level=True)

from wmpl.Dynesty.FitPriors import FitPriorsError
from wmpl.Dynesty.FitProblem import checkSameSimulation, loadFitProblem, makeFitProblem, saveFitProblem
from wmpl.Dynesty.Likelihood import lagResiduals, leadingFragmentDescent
from wmpl.Dynesty.Priors import priorDynesty
from wmpl.MetSim.GUI import FragmentationEntry, copyConstants
from wmpl.MetSim.MetSimErosion import Constants, constantsToInertial, usesAtmDensityTable
from wmpl.MetSim.Tests.ExampleGUI import qtApp, openGUI, saveModel
from wmpl.MetSim.Tests.test_GUIHistory import MODEL_VALUES, checkSameSimulation as assertSameSimulation, \
    entryInputs
from wmpl.MetSim.VisiblePoints import VisiblePoints


# Meteoroid with erosion and fragmentation, whose simulation covers all observed points
FRAGMENTED = dict(MODEL_VALUES, m_init=2.3456789e-5, zenith_angle=0.4956789, P_0m=1234.5)

# Meteoroid without erosion and fragmentation. The parameters are the same after the erosion change, and the
#   kill speed and the time step are different from the ones of the nested sampling
SINGLE_BODY = dict(FRAGMENTED, m_init=MODEL_VALUES['m_init'], erosion_on=False, disruption_on=False, \
    fragmentation_on=False, fragmentation_entries=[], fragmentation_show_individual_lcs=False, \
    erosion_rho_change=MODEL_VALUES['rho'], erosion_coeff_change=MODEL_VALUES['erosion_coeff'], \
    disruption_erosion_coeff=MODEL_VALUES['erosion_coeff'], v_kill=5432.1, dt=0.004)

# Earth grazer with its lowest point at about 95 km, which is fragmented on the way down and on the way up
GRAZER = dict(SINGLE_BODY, \
    zenith_angle=np.arcsin((Constants().r_earth + 95e3)/(Constants().r_earth + 130e3)), m_init=2.0, \
    len_kill=1e6, v_kill=3000.0, dt=0.01, fragmentation_on=True, fragmentation_entries=[ \
        FragmentationEntry("EF", 97654.321, 1, 34.56789, 0.0234567e-6, 1.12345, 0.0345678e-6, 1.23456e-7, \
            1.23456e-6, 2.12345), \
        FragmentationEntry("M", 98765.4321, None, None, 0.0345678e-6, None, 0.0234567e-6, 1.23456e-7, \
            1.23456e-6, 2.12345, upward_only=True)])

# Manual fits with every part of the simulation
MANUAL_FITS = {
    'single body': SINGLE_BODY,
    'erosion': dict(SINGLE_BODY, erosion_on=True),
    'erosion change': dict(SINGLE_BODY, erosion_on=True, erosion_rho_change=2345.678, \
        erosion_sigma_change=0.0123456e-6, erosion_coeff_change=0.2345678e-6, erosion_grain_fractions=True),
    'disruption': dict(SINGLE_BODY, disruption_on=True, compressive_strength=5432.1),
    'fragmentation': FRAGMENTED,
    'legacy polynomial': dict(FRAGMENTED, atm_density_model='polynomial'),
    'grazer': GRAZER
    }



def runManualFit(dir_path, model_values):
    """ Open the example event with a manual fit in the GUI and simulate it.

    Arguments:
        dir_path: [str] Folder for the files of the GUI.
        model_values: [dict] Values of the constants.

    Return:
        gui: [MetSimGUI object] The GUI.
    """

    gui = openGUI(dir_path, saveModel(dir_path, model_values))
    gui.runSimulationGUI()

    return gui



def problemOfTheGUI(gui, **kwargs):
    """ Make the problem from the manual fit and the points shown in the GUI.

    Arguments:
        gui: [MetSimGUI object] The GUI.

    Keyword arguments:
        **kwargs: Options of makeFitProblem.

    Return:
        [FitProblem object] The problem.
    """

    light_curves, lengths = gui.fitPoints()

    return makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele, **kwargs)



def changedValues(problem, change=0.003):
    """ Change all fitted values of a problem.

    Arguments:
        problem: [FitProblem object] The problem.

    Keyword arguments:
        change: [float] Largest relative change. 0.003 by default.

    Return:
        [dict] The values, without the noise.
    """

    rng = np.random.default_rng(1)

    return {name: value*(1.0 + change*rng.uniform(-1, 1)) for name, value in problem.start_values.items() \
        if not name.startswith('noise')}



@pytest.mark.parametrize('name', list(MANUAL_FITS))
def testStartIsTheSimulationOfTheGUI(qtApp, tmp_path, name):
    """ Check that the simulation at the start values is exactly the one shown in the GUI. """

    gui = runManualFit(str(tmp_path), MANUAL_FITS[name])
    problem = problemOfTheGUI(gui)
    start = problem.simulate()

    assertSameSimulation(start, gui.simulation_results)
    assert checkSameSimulation(problem, gui.simulation_results) == []

    # Check that the case includes what it tests
    const = gui.simulation_results.const
    heights = start.leading_frag_height_arr[np.isfinite(start.leading_frag_height_arr)]
    assert const.v_rotation != 0
    assert (const.v_init, const.zenith_angle) == (gui.const.v_init, gui.const.zenith_angle)
    assert usesAtmDensityTable(const) == (name != 'legacy polynomial')
    assert (const.disruption_height is not None) == (name == 'disruption')
    assert (const.mass_at_erosion_change is not None) == (const.erosion_on or (name == 'grazer'))
    assert (heights[-1] > np.min(heights) + 1000) == (name == 'grazer')
    assert np.all([entry.time is not None for entry in const.fragmentation_entries])



def testDifferentConstantsAreNamed(qtApp, tmp_path):
    """ Check that the constants which were changed in the GUI after the problem was made are named, and that
        the arrays are named if the constants are the same.
    """

    gui = runManualFit(str(tmp_path), FRAGMENTED)
    problem = problemOfTheGUI(gui)

    for name, value in (('dt', 0.005), ('v_kill', 12345.0), ('P_0m', 1000.0), ('shape_change_coeff', 0.5)):

        const = copyConstants(gui.const)
        setattr(const, name, value)
        gui.simulateConstants(const)
        assert checkSameSimulation(problem, gui.simulation_results) == [name]

        const = copyConstants(gui.const)
        setattr(const, name, FRAGMENTED.get(name, getattr(problem.simulate().const, name)))
        gui.simulateConstants(const)
        assert checkSameSimulation(problem, gui.simulation_results) == []

    const = copyConstants(gui.const)
    const.fragmentation_entries[0].mass_percent += 1e-6
    gui.simulateConstants(const)
    assert checkSameSimulation(problem, gui.simulation_results) == ['fragmentation_entries']

    # The smallest change of a single value is found
    gui.simulateConstants(problem.fittedConstants({}, gui.const))
    gui.simulation_results.luminosity_arr[40] *= 1 + 1e-15
    assert checkSameSimulation(problem, gui.simulation_results) == ['luminosity_arr']



@pytest.mark.parametrize('name', list(MANUAL_FITS))
def testAppliedFitIsTheSimulationOfTheFit(qtApp, tmp_path, name):
    """ Check that the GUI shows exactly the simulation of the fit after its values were applied. """

    gui = runManualFit(str(tmp_path), MANUAL_FITS[name])
    problem = problemOfTheGUI(gui)

    # Fit all parameters, also the ones which are not fitted by default
    fit_params = ['zenith_angle', 'gamma', 'rho_grain'] + [param for param in problem.start_values \
        if not param.startswith('noise')]
    problem = problemOfTheGUI(gui, fit_params=fit_params)
    values = changedValues(problem)
    fit = problem.simulate(values)

    const = problem.fittedConstants(values, gui.const)
    gui.simulateConstants(const)
    assertSameSimulation(gui.simulation_results, fit)
    assert entryInputs(gui.simulation_results.const) == entryInputs(fit.const)
    assert [(entry.time, entry.mass, entry.final_mass) for entry in \
        gui.simulation_results.const.fragmentation_entries] == [(entry.time, entry.mass, entry.final_mass) \
        for entry in fit.const.fragmentation_entries]

    # Both values of the motion are changed to the ground
    fit_inertial = constantsToInertial(copyConstants(const))
    assert np.isclose(fit_inertial.v_init, values['v_init'], rtol=1e-14)
    assert np.isclose(fit_inertial.zenith_angle, values['zenith_angle'], rtol=1e-12)
    assert abs(const.v_init - values['v_init']) > 10
    assert abs(const.zenith_angle - values['zenith_angle']) > 1e-5

    # The fit is different from the manual fit, which is restored with the start values
    assert not np.array_equal(fit.luminosity_arr, problem.simulate().luminosity_arr)
    gui.simulateConstants(problem.fittedConstants(problem.start_values, gui.const))
    assertSameSimulation(gui.simulation_results, problem.simulate())



def testEqualParametersAreAppliedTogether(qtApp, tmp_path):
    """ Check that the parameters which are equal in the manual fit follow the fitted ones in the simulation
        of the fit and in the applied constants, and that the order of the fragmentation entries follows
        their heights.
    """

    entries = [FragmentationEntry("D", height, None, mass_percent, None, None, None, 1e-11, 1e-10, 2.0) \
        for height, mass_percent in ((104000.0, 5.0), (106000.0, 7.0), (104000.0, 9.0))]
    gui = runManualFit(str(tmp_path), dict(MANUAL_FITS['erosion'], fragmentation_on=True, \
        fragmentation_entries=entries))

    # The entries are numbered from the top
    problem = problemOfTheGUI(gui, fit_params=['rho', 'sigma', 'erosion_coeff', 'height_D0', 'height_D1'], \
        ranges={'height_D0': (100000.0, 108000.0)})
    assert problem.start_values['height_D0'] == 106000.0
    assert problem.fixed_values['height_D2'] == 'height_D1'

    # Move the first entry below the others
    values = {'rho': 1300.0, 'sigma': 0.02e-6, 'erosion_coeff': 0.15e-6, 'height_D0': 103000.0, \
        'height_D1': 104500.0}
    const = problem.fittedConstants(values, gui.const)
    assert (const.erosion_rho_change, const.erosion_sigma_change, const.erosion_coeff_change, \
        const.disruption_erosion_coeff) == (1300.0, 0.02e-6, 0.15e-6, 0.15e-6)
    assert [(entry.height, entry.mass_percent) for entry in const.fragmentation_entries] == \
        [(104500.0, 5.0), (104500.0, 9.0), (103000.0, 7.0)]

    fit = problem.simulate(values)
    assert entryInputs(fit.const) == entryInputs(const)
    gui.simulateConstants(const)
    assertSameSimulation(gui.simulation_results, fit)

    # The parameters which are not given are the ones of the manual fit, and the equal ones follow them
    const = problem.fittedConstants({'rho': 1400.0}, gui.const)
    assert (const.rho, const.erosion_rho_change, const.sigma) == (1400.0, 1400.0, Constants().sigma)
    gui.simulateConstants(const)
    assertSameSimulation(gui.simulation_results, problem.simulate({'rho': 1400.0}))

    # A fitted value can also be different from the one it was equal to
    gui.const.erosion_coeff_change = 0.3e-6
    problem = problemOfTheGUI(gui, fit_params=['erosion_rho_change'])
    const = problem.fittedConstants({'erosion_rho_change': 2000.0}, gui.const)
    gui.simulateConstants(const)
    assert (gui.simulation_results.const.rho, gui.simulation_results.const.erosion_rho_change) == \
        (1400.0, 2000.0)

    with pytest.raises(ValueError, match='height_D3'):
        problem.fittedConstants({'height_D3': 100000.0}, gui.const)



def testAppliedFitDoesNotDependOnTheGUI(qtApp, tmp_path):
    """ Check that the simulation of a fit is the same if the constants of the GUI were changed since the
        problem was made, e.g. by another result, and that only the settings of the wake and the plots and the
        entries which are turned off are taken from the GUI.
    """

    # Use grains which are not denser than the meteoroid after a small change, and two entries which are close
    gui = runManualFit(str(tmp_path), dict(FRAGMENTED, rho=2990.0, rho_grain=3000.0, erosion_rho_change=2990.0))
    problem = problemOfTheGUI(gui, fit_params=['rho', 'height_D0', 'height_D1', 'mass_percent_D0'])
    assert problem.start_values['height_D0'] - problem.start_values['height_D1'] < 0.1

    # Apply a first result, which exchanges the entries and raises the density of the grains
    first = {'rho': 3500.0, 'height_D0': 103200.0, 'height_D1': 103500.0, 'mass_percent_D0': 20.0}
    gui.simulateConstants(problem.fittedConstants(first, gui.const))
    assert gui.const.rho_grain == 3500.0
    assertSameSimulation(gui.simulation_results, problem.simulate(first))

    # Change the settings in the GUI
    gui.const.P_0m, gui.const.dt, gui.const.v_init = 900.0, 0.007, 60000.0
    gui.const.fit_lag_time_offset = not problem.obs.fit_lag_time_offset
    gui.const.wake_psf, gui.const.wake_extension = [4.0, 30.0], 321.0
    gui.const.fragmentation_show_individual_lcs = False
    const_gui = copyConstants(gui.const)

    for values in ({}, {'mass_percent_D0': 30.0}):

        const = problem.fittedConstants(values, gui.const)
        fit = problem.simulate(values)
        gui.simulateConstants(const)
        assertSameSimulation(gui.simulation_results, fit)
        assert entryInputs(const) == entryInputs(fit.const)
        assert (const.rho_grain, const.P_0m, const.dt) == (3000.0, 1234.5, MODEL_VALUES['dt'])
        assert const.fit_lag_time_offset == problem.obs.fit_lag_time_offset
        assert (const.wake_psf, const.wake_extension) == ([4.0, 30.0], 321.0)
        assert not const.fragmentation_show_individual_lcs
        assert not any([hasattr(const, name) for name in ('noise_lum', 'noise_lag', 'noise_lum_rel')])

        # The result does not share any data
        const.wake_psf.append(1.0)
        const.atm_table_ht[0] += 1.0
        assert len(gui.const.wake_psf) == 2
        assertSameSimulation(problem.simulate(values), fit)
        gui.simulateConstants(const_gui)

    # Keep the entries which are turned off
    gui.const.fragmentation_on = False
    const = problemOfTheGUI(gui).fittedConstants({}, gui.const)
    assert not const.fragmentation_on
    assert entryInputs(const) == entryInputs(gui.const)
    assert len(const.fragmentation_entries) == 4



def testObservationsAreTheShownPoints(qtApp, tmp_path):
    """ Check that the points are taken as they are shown in the GUI, without choosing stations, aligning the
        clocks or removing faint points, and that the lag is compared as in the GUI.
    """

    gui = runManualFit(str(tmp_path), FRAGMENTED)
    light_curves, lengths = gui.visiblePoints()
    obs = problemOfTheGUI(gui).obs

    assert set(obs.stations_lum) == set([points.station_id for points in light_curves])
    assert set(obs.stations_lag) == set([points.station_id for points in lengths])
    assert len(set(obs.stations_lag)) == 4

    for points in light_curves:
        used = obs.stations_lum == points.station_id
        assert np.array_equal(np.sort(obs.absolute_magnitudes[used]), np.sort(points.abs_mag_data))
        assert np.array_equal(np.sort(obs.time_lum[used]), np.sort(points.time_data))
        assert np.allclose(obs.luminosity[used], 1234.5*10**(-0.4*obs.absolute_magnitudes[used]), rtol=1e-12)

    for points in lengths:
        used = obs.stations_lag == points.station_id
        assert np.array_equal(obs.time_lag[used], points.time_data)
        assert np.array_equal(obs.length[used], points.len_data)
        assert np.array_equal(obs.height_lag[used], points.height_data)

    # Without the time offset the lengths begin at the height of the state vector, also if the first points
    #   are left out
    gui.const.fit_lag_time_offset = False
    problem, problem_low = problemOfTheGUI(gui), problemOfTheGUI(gui, height_window=(0.0, 105000.0))
    residuals = lagResiduals(problem.simulate(), problem.obs)
    assert np.array_equal(lagResiduals(problem_low.simulate(), problem_low.obs), \
        residuals[problem.obs.height_lag <= 105000.0])

    # The simulation passes this height at the same time as in the GUI
    gui.const.fit_lag_time_offset = True
    problem = problemOfTheGUI(gui)
    _, n_len, _ = gui.fitRMS()[1]
    rms_len = np.sqrt(np.mean(lagResiduals(problem.simulate(), problem.obs)**2))
    assert len(problem.obs.length) == n_len
    assert np.isclose(rms_len, gui.fitRMS()[1][0], rtol=1e-3)

    # Leave out a station and the points outside of a range of heights
    gui.fit_stations_off = set([('lum',) + light_curves[0].key()])
    height_window = (98000.0, 105000.0)
    obs = problemOfTheGUI(gui, height_window=height_window).obs
    assert set(obs.stations_lum) == set([points.station_id for points in light_curves[1:]])
    for heights in (obs.height_lum, obs.height_lag):
        assert (np.min(heights) >= height_window[0]) and (np.max(heights) <= height_window[1])
    assert len(obs.height_lag) == np.sum([np.sum((points.height_data >= height_window[0]) \
        & (points.height_data <= height_window[1])) for points in lengths])



def testPointsOfSeveralFiles(qtApp, tmp_path):
    """ Check that a station in two files is taken as two, that faint points and points without a time are
        kept, and that points without a magnitude are skipped.
    """

    gui = runManualFit(str(tmp_path), SINGLE_BODY)
    light_curves, lengths = gui.fitPoints()
    points = light_curves[0]
    n_points = len(points.time_data)

    # Add the same station from a light curve file with another clock, and with a point fainter than usual
    abs_mag_data = points.abs_mag_data + 0.5
    abs_mag_data[:2] = np.nan, 9.5
    light_curves = [points, VisiblePoints(points.station_id, 'light curve', points.time_data + 100.0, \
        points.height_data, abs_mag_data=abs_mag_data)]

    problem = makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele)
    stations, n_station_points = np.unique(problem.obs.stations_lum, return_counts=True)
    assert list(n_station_points) == [n_points - 1, n_points]
    assert all([name.startswith(points.station_id + ' (') for name in stations])
    assert np.max(problem.obs.absolute_magnitudes) == 9.5

    # The clock of the file is not used
    log_likelihood = problem.logLikelihood()
    assert np.isfinite(log_likelihood)
    noise = {'noise_lum': problem.obs.noise_lum}
    light_curves[1].time_data = light_curves[1].time_data - 50.0
    assert np.isclose(makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele).logLikelihood( \
        noise), log_likelihood, rtol=1e-6)

    # The light is not averaged over the frames if there are no times
    light_curves[1].time_data = np.full(n_points, np.nan)
    problem = makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele)
    assert np.count_nonzero(np.isnan(problem.obs.fps_lum_points)) == n_points - 1
    assert np.isnan(dict(problem.obs.frame_rates)[light_curves[1].key()])
    assert np.isfinite(problem.logLikelihood(noise))

    # The noise is computed from the points with times
    noise_with_file, noise_of_station = [makeFitProblem(gui.const, points_list, lengths, gui.traj.rbeg_ele, \
        rel_noise=False).obs.noise_lum for points_list in (light_curves, light_curves[:1])]
    assert noise_with_file == noise_of_station



def testFittedData(qtApp, tmp_path):
    """ Check that one of the data can be fitted alone, also if there are no points of the other one, and that
        USG light curves and data without points are an error.
    """

    gui = runManualFit(str(tmp_path), SINGLE_BODY)
    light_curves, lengths = gui.fitPoints()

    only_lum = problemOfTheGUI(gui, fit_data=('lum', ))
    only_lag = problemOfTheGUI(gui, fit_data=('lag', ))
    both = problemOfTheGUI(gui)
    assert ('noise_lag' not in only_lum.start_values) and ('noise_lum' not in only_lag.start_values)
    assert np.isclose(only_lum.logLikelihood() + only_lag.logLikelihood(), both.logLikelihood(), rtol=1e-12)

    no_lum = makeFitProblem(gui.const, [], lengths, gui.traj.rbeg_ele)
    no_lag = makeFitProblem(gui.const, light_curves, [], gui.traj.rbeg_ele)
    assert no_lum.logLikelihood() == only_lag.logLikelihood()
    assert no_lag.logLikelihood() == only_lum.logLikelihood()
    for problem in (no_lum, no_lag):
        assert checkSameSimulation(problem, gui.simulation_results) == []

    for points, fit_data, message in ((([], []), None, "no points to fit: lum, lag"), \
        (([], lengths), ('lum', 'lag'), "no points to fit: lum"), \
        ((light_curves, lengths), ('lag', 'wake'), "no points to fit: wake")):

        with pytest.raises(FitPriorsError, match=message):
            makeFitProblem(gui.const, points[0], points[1], gui.traj.rbeg_ele, fit_data=fit_data)

    # The lengths of a USG light curve are not measured
    usg_points = [VisiblePoints('USG', 'trajectory', points.time_data, points.height_data) for points \
        in lengths]
    for points, kwargs in ((usg_points, {}), ([], {'usg_input': True})):
        with pytest.raises(FitPriorsError, match="not supported yet"):
            makeFitProblem(gui.const, light_curves, points, gui.traj.rbeg_ele, **kwargs)



def testChosenRanges(qtApp, tmp_path):
    """ Check that the ranges are given in the frame and the units of the constants, and that a range which
        does not include the manual fit is an error.
    """

    gui = runManualFit(str(tmp_path), MANUAL_FITS['erosion'])
    const, v_rotation = gui.const, gui.const.v_rotation
    fit_params = ['v_init', 'zenith_angle', 'rho', 'erosion_height_start', 'erosion_mass_index']
    ranges = {'v_init': (66000.0, 68000.0), 'zenith_angle': (const.zenith_angle - 0.02, \
        const.zenith_angle + 0.01), 'rho': (1000.0, 3000.0), 'erosion_height_start': (110000.0, 115000.0), \
        'sigma': (1.0, 2.0)}

    problem = problemOfTheGUI(gui, fit_params=fit_params, ranges=ranges)
    bounds = dict(zip(problem.flags_dict, problem.bounds))
    assert np.allclose(bounds['v_init'], [66000.0 + v_rotation, 68000.0 + v_rotation], rtol=1e-12)
    assert np.allclose(bounds['rho'], np.log10(ranges['rho']))
    assert bounds['erosion_height_start'] == ranges['erosion_height_start']
    assert ('log' in problem.flags_dict['rho']) and ('norm' not in problem.flags_dict['v_init'])

    # The range which is not chosen is the usual one
    assert np.allclose(bounds['erosion_mass_index'], [const.erosion_mass_index - 0.5, \
        const.erosion_mass_index + 0.5])

    # A zenith angle at the edge of the range is converted to the one which was chosen
    for zenith_angle, expected in zip(bounds['zenith_angle'], ranges['zenith_angle']):
        assert np.isclose(problem.fittedConstants({'zenith_angle': zenith_angle}, const).zenith_angle, \
            expected, rtol=1e-12)
        assert abs(zenith_angle - expected) > 1e-4

    # The second density is fixed if it is lower than the first one, also if both ranges are given
    gui.const.erosion_rho_change = 1000.0
    problem = problemOfTheGUI(gui, fit_params=fit_params, ranges=dict(ranges, \
        erosion_rho_change=(500.0, 1500.0)))
    assert ('rho' in problem.start_values) and ('erosion_rho_change' not in problem.start_values)
    assert problem.fixed_values['erosion_rho_change'] == 1000.0

    for name, limits, message in (('rho', (2000.0, 3000.0), "does not include"), \
        ('rho', (3000.0, 1000.0), "is empty"), ('density', (1.0, 2.0), "no parameters density")):

        with pytest.raises(FitPriorsError, match=message):
            problemOfTheGUI(gui, fit_params=fit_params, ranges={name: limits})



def testChosenKindsOfPriors(qtApp, tmp_path):
    """ Check that the kind of the prior can be chosen, that the values of a normal one are given relative to
        the ground, and that the priors have the same distribution in the sampler.
    """

    gui = runManualFit(str(tmp_path), MANUAL_FITS['erosion'])
    const, v_rotation = gui.const, gui.const.v_rotation
    ranges = {'v_init': (const.v_init + 100.0, 300.0, 'norm'), 'zenith_angle': (const.zenith_angle, 0.02, \
        'norm'), 'rho': (1000.0, 3000.0, 'uniform'), 'erosion_height_start': (110000.0, 115000.0, 'log'), \
        'erosion_mass_index': (const.erosion_mass_index, 0.1, 'norm'), 'sigma': (const.sigma/2, \
        2*const.sigma)}

    problem = problemOfTheGUI(gui, fit_params=list(ranges), ranges=ranges)
    bounds = dict(zip(problem.flags_dict, problem.bounds))
    assert {name: problem.flags_dict[name] for name in ranges} == {'v_init': ['norm'], \
        'zenith_angle': ['norm'], 'rho': [], 'erosion_height_start': ['log'], \
        'erosion_mass_index': ['norm'], 'sigma': ['log']}
    assert bounds['rho'] == (1000.0, 3000.0)
    assert np.allclose(bounds['erosion_height_start'], np.log10((110000.0, 115000.0)), rtol=1e-12)
    assert bounds['erosion_mass_index'] == (0.1, const.erosion_mass_index)

    # The normal priors of the speed and the zenith angle are converted
    assert np.allclose(bounds['v_init'], (300.0, const.v_init + 100.0 + v_rotation), rtol=1e-12)
    sigma, mean = bounds['zenith_angle']
    for sign in (-1, 1):
        assert np.isclose(problem.fittedConstants({'zenith_angle': mean + sign*sigma}, const).zenith_angle, \
            const.zenith_angle + sign*0.02, rtol=1e-5)

    # Transform the median and one sigma of the samples
    names = list(problem.flags_dict)
    for quantile, sign in ((0.5, 0), (norm.cdf(1.0), 1)):
        params = priorDynesty(np.full(len(names), quantile), problem.bounds, problem.flags_dict)
        for name in ('v_init', 'erosion_mass_index'):
            assert np.isclose(params[names.index(name)], bounds[name][1] + sign*bounds[name][0], rtol=1e-9)

    for name, prior, message in (('rho', (const.rho, 2*const.rho, 'norm'), "sigma of rho"), \
        ('rho', (const.rho, 0.0, 'norm'), "sigma of rho"), \
        ('rho', (1.5*const.rho, 0.1*const.rho, 'norm'), "does not include its value"), \
        ('rho', (0.0, 3000.0, 'log'), "begin above zero"), \
        ('rho', (1000.0, 3000.0, 'normal'), "unknown kind")):

        with pytest.raises(FitPriorsError, match=message):
            problemOfTheGUI(gui, fit_params=['rho'], ranges={name: prior})



def testRelativeNoiseOfBrightFireballs(qtApp, tmp_path):
    """ Check that a relative noise is fitted if the light curve covers many magnitudes, or if it is chosen,
        and that it begins with a small constant noise.
    """

    gui = runManualFit(str(tmp_path), SINGLE_BODY)
    light_curves, lengths = gui.fitPoints()
    points = (light_curves, lengths, gui.traj.rbeg_ele)

    # Use a light curve of less than 4 magnitudes
    magnitudes = light_curves[0].abs_mag_data
    light_curves[:] = [VisiblePoints('01T', 'trajectory', light_curves[0].time_data, \
        light_curves[0].height_data, abs_mag_data=5.0 + np.linspace(0, 3.9, len(magnitudes)))]
    assert 'noise_lum_rel' not in makeFitProblem(gui.const, *points).start_values
    assert 'noise_lum_rel' in makeFitProblem(gui.const, *points, rel_noise=True).start_values

    # Use one of 6 magnitudes with a large scatter, where the constant noise is only used for the faint points
    light_curves[0].abs_mag_data = 2.0 + 6.0*np.random.default_rng(1).permutation(np.linspace(0, 1, \
        len(magnitudes)))
    problem = makeFitProblem(gui.const, *points)
    luminosity_min = np.min(problem.obs.luminosity)
    assert problem.start_values['noise_lum'] == luminosity_min
    assert makeFitProblem(gui.const, *points, rel_noise=False).start_values['noise_lum'] > 10*luminosity_min

    # The noise of a sample is not kept in the observations
    assert np.isfinite(problem.logLikelihood({'noise_lum': 5*luminosity_min}))
    assert problem.residuals({'noise_lum': 5*luminosity_min}) is not None
    assert problem.obs.noise_lum == luminosity_min
    assert problem.logLikelihood({'noise_lum_rel': 0.5}) != problem.logLikelihood()
    assert 'noise_lum_rel' not in makeFitProblem(gui.const, *points, rel_noise=False).start_values

    # The start values are inside of the bounds
    for bound, (name, value) in zip(problem.bounds, problem.start_values.items()):
        if 'norm' not in problem.flags_dict[name]:
            assert bound[0] <= (np.log10(value) if 'log' in problem.flags_dict[name] else value) <= bound[1]



def testLightIsAveragedOverTheFrames(qtApp, tmp_path):
    """ Check that the simulated light is averaged over the frame around the time at which the simulation
        passes the height of the point, and that the frame is moved by the pick position.
    """

    gui = runManualFit(str(tmp_path), MANUAL_FITS['erosion change'])
    light_curves, lengths = gui.fitPoints()

    for pick_position in (0.0, 0.5, 1.0):

        problem = makeFitProblem(gui.const, light_curves, lengths, gui.traj.rbeg_ele, \
            pick_position=pick_position, fit_data=('lum', ), rel_noise=False)
        sr, obs = problem.simulate(), problem.obs
        n_descent = leadingFragmentDescent(sr)

        # Average the light of every frame on a fine grid, with the same light during a time step
        expected = []
        for height, fps in zip(obs.height_lum, obs.fps_lum_points):
            time_mid = np.interp(-height, -sr.leading_frag_height_arr[:n_descent], sr.time_arr[:n_descent]) \
                + (pick_position - 0.5)/fps
            times = time_mid + (np.arange(2000) + 0.5)/2000/fps - 0.5/fps
            expected.append(np.mean(np.append(sr.luminosity_arr, 0.0)[np.searchsorted(sr.time_arr, times)]))

        residuals = problem.residuals()*problem.start_values['noise_lum']
        assert np.allclose(obs.luminosity - residuals, expected, rtol=0, \
            atol=0.001*np.max(sr.luminosity_arr))



def testFrameRatesOfTheStations(qtApp, tmp_path):
    """ Check that the simulated light is averaged over the given exposure and not over the time between the
        points if only every second frame was measured, and that the frame rate does not depend on the range of
        heights.
    """

    gui = runManualFit(str(tmp_path), MANUAL_FITS['erosion change'])
    light_curves, lengths = gui.fitPoints()

    def _problem(points, points_lag, **kwargs):
        return makeFitProblem(gui.const, points, points_lag, gui.traj.rbeg_ele, fit_data=('lum', ), \
            rel_noise=False, **kwargs)


    def _simulatedLuminosity(problem):
        return problem.obs.luminosity - problem.residuals()*problem.start_values['noise_lum']


    problem = _problem(light_curves, lengths)
    frame_rates = dict(problem.obs.frame_rates)
    assert all([20 < frame_rates[points.key()] < 120 for points in light_curves])

    # Take every second frame of the light curves, and no lengths
    points_sparse = [VisiblePoints(points.station_id, points.source, points.time_data[::2], \
        points.height_data[::2], abs_mag_data=points.abs_mag_data[::2], number=points.number) \
        for points in light_curves]
    problem_given = _problem(points_sparse, [], frame_rates={points.key(): frame_rates[points.key()] \
        for points in light_curves})
    problem_computed = _problem(points_sparse, [])

    kept = np.isin(problem.obs.height_lum, problem_given.obs.height_lum)
    luminosity = _simulatedLuminosity(problem)[kept]
    assert np.allclose(_simulatedLuminosity(problem_given), luminosity, rtol=1e-10)
    assert np.max(np.abs(_simulatedLuminosity(problem_computed)/luminosity - 1.0)) > 0.02
    for points in light_curves:
        assert np.isclose(dict(problem_computed.obs.frame_rates)[points.key()], \
            frame_rates[points.key()]/2, rtol=0.05)

    # Leave only the highest point
    height = np.max(problem.obs.height_lum)
    problem_window = _problem(light_curves, lengths, height_window=(height - 1.0, height + 1.0))
    assert len(problem_window.obs.luminosity) == 1
    assert problem_window.obs.frame_rates == problem.obs.frame_rates
    assert np.isclose(_simulatedLuminosity(problem_window)[0], _simulatedLuminosity(problem)[0], rtol=1e-12)

    for key, fps in ((('trajectory', 'XX0001', 0), 25.0), (light_curves[0].key(), 0.0)):
        with pytest.raises(ValueError, match='frame rate'):
            _problem(light_curves, lengths, frame_rates={key: fps})



def testSavedProblemIsTheSame(qtApp, tmp_path):
    """ Check that a problem is plain data, which gives the same likelihood after it was saved and loaded in a
        process without the packages of the nested sampling.
    """

    gui = runManualFit(str(tmp_path), FRAGMENTED)
    problem = problemOfTheGUI(gui)
    log_likelihood = problem.logLikelihood()
    assert np.isfinite(log_likelihood)

    # No object of the GUI is in the problem
    problem_bytes = pickle.dumps(problem)
    assert (b'MetSim.GUI' not in problem_bytes) and (b'PyQt5' not in problem_bytes)
    assert pickle.loads(problem_bytes).logLikelihood() == log_likelihood

    file_path = str(tmp_path/'problem.json')
    saveFitProblem(problem, file_path)
    loaded = loadFitProblem(file_path)
    assert (loaded.bounds, loaded.flags_dict, loaded.fixed_values, loaded.start_values) == \
        (problem.bounds, problem.flags_dict, problem.fixed_values, problem.start_values)
    assert checkSameSimulation(loaded, gui.simulation_results) == []
    for name, value in vars(problem.obs).items():
        loaded_value = getattr(loaded.obs, name)
        if name == 'frame_rates':
            assert loaded_value == value
            continue

        assert type(loaded_value) in (type(value), float), name
        assert np.array_equal(loaded_value, value, equal_nan=(np.asarray(value).dtype.kind == 'f')), name

    code = "import sys; sys.modules['dynesty'] = None; sys.modules['nautilus'] = None; " \
        "from wmpl.Dynesty.FitProblem import loadFitProblem; " \
        "print(repr(float(loadFitProblem({!r}).logLikelihood())))".format(file_path)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    output = subprocess.run([sys.executable, '-c', code], cwd=root, stdout=subprocess.PIPE, \
        universal_newlines=True, check=True).stdout
    assert float(output.split()[-1]) == log_likelihood
