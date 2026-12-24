""" Tests that logLikelihoodDynesty() rejects the simulations which do not cover the observations or fail, and
    compares the observations with the simulation only up to the first rise or the end of the leading
    fragment, that the uncertainty bands of the plots do the same, that the default kill velocity is below
    the slowest observed velocity, that the prior files are read with spaces around their parts, that the
    fragments take the linear values of the log priors, and that the marginal mode of the results is computed
    from the finite samples only.

The simulations are stand-ins, so the tests run without MetSim or dynesty.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyMetSim.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import pathlib
import tempfile
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
import wmpl.Dynesty.Likelihood as Likelihood
import wmpl.Dynesty.Plots as Plots



def makeObs(**overrides):
    """ Make a stand-in for ObservationData with the attributes logLikelihoodDynesty() reads.

    Keyword arguments:
        overrides: [dict] Attributes to replace.

    Return:
        [SimpleNamespace] The observations.
    """

    obs = SimpleNamespace(
        height_lum=np.array([98000.0, 90000.0, 82000.0, 75000.0, 70000.0]),
        time_lum=np.array([0.1, 1.0, 2.0, 3.0, 4.0]),
        luminosity=np.array([100.0, 90.0, 80.0, 70.0, 60.0]),
        fps_lum=30.0,
        P_0m=840.0,
        height_lag=np.array([98000.0, 90000.0, 82000.0]),
        lag=np.array([0.0, 1.0, 2.0]),
        v_init=16000.0,
        noise_lum=1.0,
        noise_lag=1.0,
    )

    for key, value in overrides.items():
        setattr(obs, key, value)

    return obs



def makeSim(height_max=100000.0, height_min=80000.0, n=5, dt=1.0):
    """ Make a stand-in for SimulationResults, a straight descent sampled every time step.

    Keyword arguments:
        height_max: [float] First height (m). 100 km by default.
        height_min: [float] Last height (m). 80 km by default.
        n: [int] Number of samples. 5 by default.
        dt: [float] Time step (s). 1 s by default.

    Return:
        [SimpleNamespace] The simulation.
    """

    time = np.arange(n)*dt

    return SimpleNamespace(
        leading_frag_height_arr=np.linspace(height_max, height_min, n),
        time_arr=time,
        leading_frag_length_arr=time*1000.0,
        luminosity_arr=np.linspace(50.0, 150.0, n),
        const=SimpleNamespace(dt=dt),
    )



def testSimulationEndingAboveTheObservationsIsRejected():
    """ Check that a simulation which ends at 80 km, above observations down to 70 km, is rejected. """

    with patch.object(Likelihood, 'runSimulationDynesty', return_value=makeSim(height_min=80000.0)):
        assert DynestyMetSim.logLikelihoodDynesty([1.0], makeObs(), {'v_init': []}, {}) == -np.inf



def testIntegratedLuminosityOutsideTheSimulationIsRejected():
    """ Check that a simulation whose luminosity, integrated over the frames, does not cover an observed frame
        is rejected.
    """

    # Frames of 1/30 s, longer than the time step, so the luminosity is integrated, and the last frame is
    #   after the end of the simulation
    sim = makeSim(n=500, dt=0.01)
    obs = makeObs(height_lum=np.array([98000.0, 95000.0, 92000.0, 90000.0]), \
        time_lum=np.array([0.5, 1.5, 2.5, 100.0]), luminosity=np.array([100.0, 90.0, 80.0, 70.0]))

    with patch.object(Likelihood, 'runSimulationDynesty', return_value=sim), warnings.catch_warnings():

        # The mean of the empty frame warns
        warnings.simplefilter('ignore', category=RuntimeWarning)

        assert DynestyMetSim.logLikelihoodDynesty([1.0], obs, {'v_init': []}, {}) == -np.inf



def testFailedSimulationIsRejected():
    """ Check that a ZeroDivisionError in the simulation rejects the draw, instead of a nominal simulation
        being scored in its place.
    """

    with patch.object(Likelihood, 'runSimulationDynesty', side_effect=ZeroDivisionError('division')):
        assert DynestyMetSim.logLikelihoodDynesty([1.0], makeObs(), {'v_init': []}, {}) == -np.inf

    with patch.object(Likelihood, 'constructConstants', return_value=SimpleNamespace()), \
            patch.object(Likelihood, 'runSimulation', side_effect=ZeroDivisionError('division')):
        with pytest.raises(ZeroDivisionError):
            DynestyMetSim.runSimulationDynesty([1.0], object(), ['v_init'], {})



def makeRisingSim():
    """ Make a stand-in for SimulationResults in which the leading fragment descends from 100 to 69 km at
        1 km/s and ends, and the fragment behind it takes the lead at 74 km.

    Return:
        [SimpleNamespace] The simulation.
    """

    sim = makeSim(height_max=100000.0, height_min=69000.0, n=32)

    # Add the fragment which takes the lead higher up
    sim.leading_frag_height_arr = np.append(sim.leading_frag_height_arr, [74000.0, 73000.0, 72000.0])
    sim.time_arr = np.append(sim.time_arr, [32.0, 33.0, 34.0])
    sim.leading_frag_length_arr = np.append(sim.leading_frag_length_arr, [26000.0, 27000.0, 28000.0])
    sim.leading_frag_vel_arr = np.zeros(35) + 1000.0
    sim.luminosity_arr = np.linspace(50.0, 150.0, 35)

    return sim



def testRiseOfTheLeadingFragmentIsLeftOut():
    """ Check that a simulation whose leading fragment ends below the observations, after which a fragment
        behind it takes the lead higher up, is compared with the observations up to the end of the leading
        fragment.
    """

    sim = makeRisingSim()

    # Observe the leading fragment down to 70 km
    height_lag = np.array([98000.0, 90000.0, 82000.0, 75000.0, 70000.0])
    obs = makeObs(height_lag=height_lag, time_lag=(98000.0 - height_lag)/1000.0, \
        length=98000.0 - height_lag, stations_lag=np.array(['A']*5), fit_lag_time_offset=False)

    # The lengths are those of the leading fragment
    len_sim, _ = DynestyMetSim.simulatedLengthsDynesty(sim, obs)
    assert np.allclose(len_sim, obs.length)

    with patch.object(Likelihood, 'runSimulationDynesty', return_value=sim):
        assert np.isfinite(DynestyMetSim.logLikelihoodDynesty([1.0], obs, {'v_init': []}, {}))



def testFirstRiseOfTheLeadingFragmentIsFound():
    """ Check that the simulation is taken up to the first rise of the leading fragment, or whole if the
        leading fragment only descends.
    """

    assert DynestyMetSim.leadingFragmentDescent(makeRisingSim()) == 32

    sim = makeSim()
    assert DynestyMetSim.leadingFragmentDescent(sim) == len(sim.leading_frag_height_arr)



def testBandsLeaveOutTheRiseOfTheLeadingFragment():
    """ Check that the simulations of the uncertainty bands are taken up to the first rise of the leading
        fragment, so that the faint fragment which takes the lead higher up does not change them.
    """

    sim = makeRisingSim()
    sim.abs_magnitude = np.zeros(35)
    sim.const.rho = 3500.0

    # Make the leading fragment equally bright and the fragment behind it dark
    sim.luminosity_arr = np.zeros(35) + 100.0
    sim.luminosity_arr[32:] = 0.0

    # Observe between the simulated heights
    height = np.array([98500.0, 74500.0, 73500.0, 72500.0, 70500.0])
    obs = makeObs(height_lum=height, height_lag=height)

    Plots._init_worker(obs, ['v_init'], {'v_init': []}, {}, height[0])
    with patch.object(Plots, 'runSimulationDynesty', return_value=sim):
        lum, _, vel, _, _ = Plots._worker_simulate_and_interp([1000.0])

    assert np.allclose(lum, 100.0)
    assert np.allclose(vel, 1000.0)



def testEndOfTheLeadingFragmentIsLeftOut():
    """ Check that a simulation in which no fragment flies for some steps after the leading fragment ends,
        so that there is no leading fragment and its height is NaN, is compared with the observations up to
        the end of the leading fragment.
    """

    sim = makeRisingSim()

    # No fragment flies after the leading fragment ends
    sim.leading_frag_height_arr[32:] = np.nan
    sim.leading_frag_length_arr[32:] = np.nan
    sim.leading_frag_vel_arr[32:] = np.nan

    assert DynestyMetSim.leadingFragmentDescent(sim) == 32

    # Observe the leading fragment down to 70 km
    height_lag = np.array([98000.0, 90000.0, 82000.0, 75000.0, 70000.0])
    obs = makeObs(height_lag=height_lag, time_lag=(98000.0 - height_lag)/1000.0, \
        length=98000.0 - height_lag, stations_lag=np.array(['A']*5), fit_lag_time_offset=False)

    # The lengths are those of the leading fragment
    len_sim, _ = DynestyMetSim.simulatedLengthsDynesty(sim, obs)
    assert np.allclose(len_sim, obs.length)

    with patch.object(Likelihood, 'runSimulationDynesty', return_value=sim):
        assert np.isfinite(DynestyMetSim.logLikelihoodDynesty([1.0], obs, {'v_init': []}, {}))



def testKillVelocityIsBelowTheSlowestVelocity():
    """ Check that the default kill velocity is below the slowest velocity of a fireball which slows down by
        more than 10 km/s, is not lowered by a few noisy velocities, and is 5 km/s below the slowest velocity
        of a meteor which slows down less.
    """

    # Fireball which slows down from 13.9 to 3.0 km/s
    time_data = np.arange(20)*0.5
    velocities = np.linspace(13900.0, 3000.0, 20)
    v_kill = DynestyMetSim.defaultKillVelocity(velocities, time_data, 13900.0)
    assert 0 < v_kill < 3000.0

    # A few noisy velocities do not change it
    velocities_noisy = np.copy(velocities)
    velocities_noisy[[5, 12]] = [-10000.0, 500.0]
    assert DynestyMetSim.defaultKillVelocity(velocities_noisy, time_data, 13900.0) == v_kill

    # Meteor which slows down from 30 to 27 km/s
    assert DynestyMetSim.defaultKillVelocity(np.array([30000.0, 29000.0, 27000.0]), np.arange(3)*0.1, \
        30000.0) == 22000.0



def testPriorFileWithSpacesIsRead(tmp_path):
    """ Check that the prior files are read when there are spaces around the parts of a line, as in the
        examples of the README.
    """

    obs = makeObs(m_init=1e-5, zenith_angle=0.5, \
        absolute_magnitudes=np.array([2.0, 1.0, 0.0, 1.0, 2.0]))

    # Write the prior file of the README, with a space before every part
    prior_path = tmp_path/'spaces.prior'
    prior_path.write_text("""v_init, 500, nan, norm
zenith_angle, nan, fix
m_init, nan, nan
rho, 10, 4000
sigma, 0.001/1e6, 0.05/1e6
erosion_height_start, nan, nan
erosion_coeff, 0.0, 1e-6, log
erosion_mass_index, 1, 3
erosion_mass_min, 5e-12, 1e-9, log
erosion_mass_max, 1e-10, 1e-7, log
noise_lag, 10, nan, invgamma
noise_lum, 5, nan, invgamma
P_0m, 840, fix
fps, 20, fix
""")

    # The zenith angle is fixed to the observed one
    _, flags_dict, fixed_values = DynestyMetSim.loadPriorsAndGenerateBounds(obs, str(prior_path))
    assert fixed_values['zenith_angle'] == 0.5
    assert 'zenith_angle' not in flags_dict

    # The camera settings are fixed
    _, _, fps, P_0m = DynestyMetSim.readSimParams(str(prior_path))
    assert fps == 20
    assert P_0m == 840

    # The fragments of an extra prior file are fixed
    extraprior_path = tmp_path/'spaces.extraprior'
    extraprior_path.write_text("""- F
height, 96000, fix
number, 3, fix
mass_percent, 10, fix
sigma, 1e-8, fix
""")

    _, _, fixed_values = DynestyMetSim.appendExtraPriorsToBounds(obs, [], {}, {}, str(extraprior_path))
    assert fixed_values['height_F0'] == 96000



def testShapeChangeIsReadFromThePriorFile(tmp_path):
    """ The shape change coefficient is sampled from 0 to 2/3 or fixed to 2/3 when the prior file gives no
        values, and is neither without a prior file.
    """

    obs = makeObs(zenith_angle=0.7, m_init=1e-5)
    lines = ["rho,100,4000", "sigma,1e-9,5e-8", "erosion_coeff,1e-12,2e-6,log", \
        "erosion_height_start,nan,fix"]
    prior_path = tmp_path/'meteor.prior'

    # Sampled over its default bounds
    prior_path.write_text("\n".join(lines + ["shape_change_coeff,nan,nan"]) + "\n")
    bounds, flags, fixed = DynestyMetSim.loadPriorsAndGenerateBounds(obs, str(prior_path))
    assert np.allclose(bounds[list(flags).index('shape_change_coeff')], (0.0, 2/3.0))
    assert 'shape_change_coeff' not in fixed

    # Fixed to MetSim's value
    prior_path.write_text("\n".join(lines + ["shape_change_coeff,nan,fix"]) + "\n")
    _, flags, fixed = DynestyMetSim.loadPriorsAndGenerateBounds(obs, str(prior_path))
    assert fixed['shape_change_coeff'] == 2/3.0
    assert 'shape_change_coeff' not in flags

    # Neither without a prior file
    _, flags, fixed = DynestyMetSim.loadPriorsAndGenerateBounds(obs)
    assert ('shape_change_coeff' not in flags) and ('shape_change_coeff' not in fixed)



def testOldSyntheticDataHaveTheShapeKept(tmp_path):
    """ Check that synthetic data saved without the shape change coefficient are loaded with MetSim's value, and
        that a saved value is kept.
    """

    for saved_const, shape_change_coeff in [({'rho': 1000.0}, 2/3.0), \
        ({'rho': 1000.0, 'shape_change_coeff': 0.0}, 0.0)]:

        json_path = tmp_path/'meteor_with_noise.json'
        json_path.write_text(json.dumps({'time_lag': [0.0, 0.1], 'const': saved_const}))

        # Load only the file, without the rest of the observations
        obs = DynestyMetSim.ObservationData.__new__(DynestyMetSim.ObservationData)
        obs.file_name = str(json_path)
        obs.loadJSONData(True)

        assert obs.const['shape_change_coeff'] == shape_change_coeff
        assert obs.const['rho'] == 1000.0



def testExtraPriorsUseTheLinearValuesOfTheLogPriors(tmp_path):
    """ Check that the log priors of the main prior file give positive grain masses and erosion coefficients of
        the fragments, both if they are fixed and if they take the range of the main prior.
    """

    obs = makeObs(m_init=1e-5, zenith_angle=0.5, \
        absolute_magnitudes=np.array([2.0, 1.0, 0.0, 1.0, 2.0]))

    # Bounds of the main prior, as log10 for the log parameters
    flags_dict = {'sigma': [], 'erosion_coeff': ['log'], 'erosion_mass_min': ['log'], \
        'erosion_mass_max': ['log']}
    bounds = [(1e-9, 5e-8), (-12.0, -6.0), (-11.0, -9.0), (-10.0, -7.0)]

    # The dust release has no grain masses, and the eroding fragment no erosion coefficient
    extraprior_path = tmp_path/'log.extraprior'
    extraprior_path.write_text("""- D
height,90000,fix
mass_percent,10,100
- EF
height,85000,fix
grain_mass_min,nan,nan,log
grain_mass_max,nan,fix
""")

    bounds, flags_dict, fixed_values = DynestyMetSim.appendExtraPriorsToBounds(obs, bounds, flags_dict, {}, \
        str(extraprior_path))

    # The fixed values are in the middle of the log bounds
    assert np.isclose(fixed_values['grain_mass_min_D0'], 1e-10)
    assert np.isclose(fixed_values['grain_mass_max_D0'], 10**(-8.5))
    assert np.isclose(fixed_values['grain_mass_max_EF0'], 10**(-8.5))
    assert np.isclose(fixed_values['erosion_coeff_EF0'], 1e-9)

    # The range of the main prior is taken as it is
    assert np.allclose(bounds[list(flags_dict).index('grain_mass_min_EF0')], (-11.0, -9.0))

    # The bounds of the main prior do not change
    assert bounds[1] == (-12.0, -6.0)



def testLuminosityOfTheFramesTakesPartsOfSteps():
    """ Check that the light of every frame is the mean over the part of every step which is in the frame, also
        for frames which begin before the simulation or end after it, and NaN for frames outside of it.
    """

    # Steps of different lengths, and frames of two cameras across and beyond them
    rng = np.random.default_rng(2)
    dt = 0.001
    t = np.cumsum(rng.uniform(0.5*dt, 1.5*dt, 2000))
    lum = rng.uniform(1.0, 100.0, t.size)
    t_frames = np.linspace(-0.1, t[-1] + 0.1, 400)
    fps = np.where(np.arange(t_frames.size)%2, 25.0, 80.0)

    new_lum, _ = DynestyMetSim.integrateLuminosity(t, t_frames, lum, dt, fps, 840.0)

    # The same means from the energy radiated until the end of every step
    edges = np.append(t[0] - dt, t)
    energy = np.append(0, np.cumsum(lum*np.diff(edges)))
    beg = np.maximum(t_frames - 1/fps, edges[0])
    with np.errstate(divide='ignore', invalid='ignore'):
        ref = (np.interp(t_frames, edges, energy) - np.interp(beg, edges, energy))/(t_frames - beg)
    ref[(t_frames <= edges[0]) | (beg >= edges[-1])] = np.nan

    assert np.array_equal(np.isnan(new_lum), np.isnan(ref))
    assert np.allclose(new_lum, ref, rtol=1e-9, atol=1e-9, equal_nan=True)



def testRunsKeepTheirEngine(tmp_path):
    """ Check that the engine of a run is read from its marker, that a run is not resumed with the other
        engine, and that the observations select the engine and the time step.
    """

    dynesty_file = tmp_path/'event.dynesty'
    marker_file = tmp_path/'event.dynesty.ground_frame'
    dynesty_file.write_text("")
    marker_text = "MetSim simulated relative to the ground\nFitted data: lum,lag\n"

    for run_engine, line in [(False, ""), (True, DynestyMetSim.ALPHABETA_LINE + "\n")]:

        marker_file.write_text(marker_text + line)
        assert DynestyMetSim.readRunEngine(str(dynesty_file)) == run_engine

        with pytest.raises(ValueError, match="alphabeta"):
            DynestyMetSim.dynestyMainRun(str(dynesty_file), makeObs(alphabeta=(not run_engine)), \
                [(1e4, 2e4)], {'v_init': []}, {})

        # The marker is not changed
        assert marker_file.read_text() == marker_text + line

    # The observations select the engine of the simulations
    with patch.object(Likelihood, 'runSimulationAlphaBeta', return_value='alphabeta'), \
        patch.object(Likelihood, 'runSimulation', return_value='metsim'):

        assert Likelihood.simulateConstants(None, makeObs(alphabeta=True)) == 'alphabeta'
        assert Likelihood.simulateConstants(None, makeObs(alphabeta=False)) == 'metsim'
        assert Likelihood.simulateConstants(None, makeObs()) == 'metsim'

    # The time step of the engine is the spacing of its results
    sim = SimpleNamespace(time_arr=np.array([0.001, 0.002, 0.003]), const=SimpleNamespace(dt=0.005))
    assert np.isclose(Likelihood.simulationTimeStep(sim, makeObs(alphabeta=True)), 0.001)
    assert Likelihood.simulationTimeStep(sim, makeObs()) == 0.005



def testShapeChangeRangeOfTheAlphaBetaEngine():
    """ Check that the shape change coefficient has to be between 0 and 2/3 with the alpha-beta engine. """

    check = DynestyMetSim.checkShapeChangeCoeff

    # Not given, fixed or sampled in the range
    for value in (0.0, 0.3, 2/3.0, 0.6667):
        check([], {}, {'shape_change_coeff': value})
    check([], {}, {})
    check([(0.0, 2/3.0)], {'shape_change_coeff': []}, {})

    # Outside of it
    with pytest.raises(ValueError, match="between"):
        check([(0.0, 0.9)], {'shape_change_coeff': []}, {})
    with pytest.raises(ValueError, match="between"):
        check([], {}, {'shape_change_coeff': -0.1})



def testWeightedHistogramMode():
    """ Check that the weighted histogram of normal samples peaks at their mean. """

    x = np.random.default_rng(0).normal(loc=5.0, scale=1.0, size=5000)
    w = np.full(x.size, 1.0/x.size)

    centers, hist = DynestyMetSim.weightedHistogram(x, w, smooth=0.02)

    assert abs(centers[np.argmax(hist)] - 5.0) < 0.5



if __name__ == "__main__":

    testSimulationEndingAboveTheObservationsIsRejected()
    testIntegratedLuminosityOutsideTheSimulationIsRejected()
    testFailedSimulationIsRejected()
    testRiseOfTheLeadingFragmentIsLeftOut()
    testFirstRiseOfTheLeadingFragmentIsFound()
    testKillVelocityIsBelowTheSlowestVelocity()
    testPriorFileWithSpacesIsRead(pathlib.Path(tempfile.mkdtemp()))
    testShapeChangeIsReadFromThePriorFile(pathlib.Path(tempfile.mkdtemp()))
    testOldSyntheticDataHaveTheShapeKept(pathlib.Path(tempfile.mkdtemp()))
    testLuminosityOfTheFramesTakesPartsOfSteps()
    testRunsKeepTheirEngine(pathlib.Path(tempfile.mkdtemp()))
    testShapeChangeRangeOfTheAlphaBetaEngine()
    testWeightedHistogramMode()

    print('All tests passed.')
