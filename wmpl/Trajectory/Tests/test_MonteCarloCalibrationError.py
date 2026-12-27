""" Tests of the error of the astrometric calibration of the stations in the Monte Carlo uncertainties.

A calibration error moves all points of a station together, by an offset and by a change along the track, so
the residuals do not show it. If the error of a station is known, every Monte Carlo run is also solved with a
random draw of it on top of the noise of the points, and the uncertainties are taken from these solutions. The
solution itself does not change, and without a known error nothing changes.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MonteCarloCalibrationError.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import copy
import io
from types import SimpleNamespace

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.CorrelateIngest import plateparScalars
from wmpl.Trajectory.Tests.SyntheticTrajectory import DragMeteor, STATIONS, correlatorObservation, \
    observeMeteor
from wmpl.Trajectory.Trajectory import Trajectory, _MCTrajSolve, calcCovMatrices, \
    calibrationErrorFromArcsec, calibrationErrorRuns, checkMCTrajectories, trajNoiseGenerator
from wmpl.Utils.Math import angleBetweenVectors, vectNorm


# Error of the calibration of the tests, the offset and its change to the ends of the track (arcsec)
CALIB_ERROR = (60.0, 20.0)

ARCSEC = np.radians(1/3600)



def _observe(calib_error=CALIB_ERROR, stations=2, noise=20.0, **kwargs):
    """ Observe a synthetic meteor from the first stations of SyntheticTrajectory.

    Keyword arguments:
        calib_error: [tuple] Error of the calibration of all stations (arcsec), or None if it is not known.
            CALIB_ERROR by default.
        stations: [int] Number of stations. 2 by default.
        noise: [float] Noise of the points (arcsec). 20 by default.
        kwargs: Passed to the Trajectory object.

    Return:
        traj: [Trajectory object] Trajectory object with the observations, not yet solved.
    """

    meteor = DragMeteor(25000.0, 120.0, 45.0, 0.01, 0.03, 1.5, 3.0, duration=4.0)
    traj = observeMeteor(meteor, noise=noise, fps=15.0, stations=STATIONS[:stations], **kwargs)

    for obs in traj.observations:
        if calib_error is not None:
            obs.calib_error = calibrationErrorFromArcsec(*calib_error)

    return traj



def _solve(traj, seed=1):
    """ Solve a trajectory with the given seed of the Monte Carlo noise and without printing.

    Arguments:
        traj: [Trajectory object] Trajectory object with the observations.

    Keyword arguments:
        seed: [int] Seed of the noise. 1 by default.

    Return:
        [Trajectory object] Solved trajectory.
    """

    np.random.seed(seed)
    with contextlib.redirect_stdout(io.StringIO()):
        return traj.run()



def _directions(obs):
    """ Compute the unit vectors of the lines of sight of a station (east, north, up), one row per point. """

    return np.column_stack([np.cos(obs.elev_data)*np.sin(obs.azim_data), \
        np.cos(obs.elev_data)*np.cos(obs.azim_data), np.sin(obs.elev_data)])



def testCalibrationErrorFromArcsec():
    """ Check the conversion of the given error, and that an unusable one is taken as not known. """

    assert np.allclose(calibrationErrorFromArcsec(30.0, 6.0), (30*ARCSEC, 6*ARCSEC))
    assert np.allclose(calibrationErrorFromArcsec('30.0'), (30*ARCSEC, 0.0))

    for values in ((None, None), (None, 6.0), ('null', 6.0), (np.nan, 6.0), (30.0, np.inf), (-1.0, 6.0), \
        (0.0, 0.0)):
        assert calibrationErrorFromArcsec(*values) is None



def testShiftOfTheLinesOfSight():
    """ Check that the offset moves all lines of sight by the same angle, that the tilt moves the ends of the
        track in opposite directions, both across and along the track, and that the coordinates follow the
        moved directions.
    """

    obs = _observe().observations[0]
    before = _directions(obs)
    normal = vectNorm(np.cross(before[0], before[-1]))
    angles = np.array([angleBetweenVectors(before[0], direction) for direction in before])

    # The errors in the rows are the offset and the tilt, in the columns across and along the track
    for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):

        errors = np.zeros((2, 2))
        errors[i, j] = 100*ARCSEC
        moved = copy.deepcopy(obs)
        moved.shiftDirections(moved.calibrationShift(errors))
        shift = (_directions(moved) - before)/ARCSEC

        # Take the direction of the shift from the normal of the track and the motion of the meteor
        across = np.dot(shift, normal)
        along = np.sum(shift*np.cross(normal, before), axis=1)
        shift_wanted, shift_other = (across, along) if (j == 0) else (along, across)

        # The direction across the track may have either sign
        shift_wanted = shift_wanted*np.sign(shift_wanted[-1])
        expected = np.full(len(before), 100.0) if (i == 0) else -100.0 + 200*angles/angles[-1]
        assert np.allclose(shift_wanted, expected, atol=0.5)
        assert np.max(np.abs(shift_other)) < 0.5

        # Check the coordinates against observations made from the moved azimuths and elevations
        traj = Trajectory(obs.jdt_ref, meastype=2, verbose=False, meteor_refraction=False)
        traj.infillTrajectory(moved.meas1, moved.meas2, obs.time_data, obs.lat, obs.lon, obs.ele)
        assert np.allclose(traj.observations[0].meas_eci_los, moved.meas_eci_los, atol=1e-12)
        assert np.allclose(traj.observations[0].meas_eci, moved.meas_eci, atol=1e-12)



def testShiftOfPointsWithoutATrack():
    """ Check that points at the same place get the offset only. """

    obs = _observe().observations[0]
    obs.azim_data, obs.elev_data = np.full(5, 1.0), np.full(5, 0.7)
    shifts = obs.calibrationShift(np.array([[30.0, 40.0], [100.0, 100.0]])*ARCSEC)

    assert np.allclose(np.linalg.norm(shifts, axis=1), 50*ARCSEC)



def testDrawnErrorsHaveTheGivenSize():
    """ Check that every run and station gets its own errors of the given size, that they do not change the
        noise of the points, and that nothing is drawn without a known error.
    """

    traj = _solve(_observe(noise=30.0))
    traj.observations[1].calib_error = calibrationErrorFromArcsec(10.0, 40.0)

    def _draw(traj, runs=200):
        np.random.seed(3)
        generator = trajNoiseGenerator(traj, 1.0)
        return [next(generator)[1] for _ in range(runs)]

    errors = np.array([traj_mc.mc_calib_errors for traj_mc in _draw(traj)])/ARCSEC
    assert np.allclose(np.std(errors, axis=0), [[[60.0]*2, [20.0]*2], [[10.0]*2, [40.0]*2]], rtol=0.2)
    assert np.max(np.abs(np.corrcoef(errors.reshape(200, 8).T) - np.eye(8))) < 0.3

    # Another state of the global generator gives other errors
    np.random.seed(4)
    _, traj_mc, _ = next(trajNoiseGenerator(traj, 1.0))
    assert not np.allclose(np.array(traj_mc.mc_calib_errors)/ARCSEC, errors[0])

    # The run keeps the given errors for the report
    assert traj_mc.observations[1].calib_error == traj.observations[1].calib_error

    # The error of one station is not known
    noise_known = [traj_mc.observations[0].azim_data for traj_mc in _draw(traj, runs=3)]
    traj.observations[0].calib_error = None
    traj_mc = _draw(traj, runs=1)[0]
    assert (traj_mc.mc_calib_errors[0] is None) and (traj_mc.mc_calib_errors[1] is not None)

    # The errors of no station are known, as in the pickles from before they were read
    for obs in traj.observations:
        del obs.calib_error
    runs = _draw(traj, runs=3)
    assert not any([hasattr(traj_mc, 'mc_calib_errors') for traj_mc in runs])
    for azim, traj_mc in zip(noise_known, runs):
        assert np.array_equal(azim, traj_mc.observations[0].azim_data)

    traj.infillWithObs(traj.observations[0])
    assert traj.observations[-1].calib_error is None



@pytest.mark.parametrize('drag_fit_timing', [True, False])
def testUncertaintiesHaveTheCalibrationError(drag_fit_timing):
    """ Check that a known error of the calibration makes the uncertainties as large as the scatter of the
        solutions of observations with such errors, without changing the solution.
    """

    kwargs = dict(monte_carlo=True, mc_runs=30, mc_cores=1, geometric_uncert=True, noise=5.0, \
        drag_fit_timing=drag_fit_timing)
    traj_without = _solve(_observe(calib_error=None, **kwargs))
    traj_with = _solve(_observe(**kwargs))

    # The solution is the same
    assert traj_with.v_init == traj_without.v_init
    assert np.array_equal(traj_with.radiant_eci_mini, traj_without.radiant_eci_mini)
    assert np.array_equal(traj_with.state_vect_mini, traj_without.state_vect_mini)
    assert traj_with.orbit.ra_g == traj_without.orbit.ra_g

    # Solve the observations with the errors directly
    rng = np.random.default_rng(1)
    solutions = []
    for _ in range(20):
        traj = _observe(noise=0.0, drag_fit_timing=drag_fit_timing)
        for obs in traj.observations:
            errors = np.array(CALIB_ERROR)[:, None]*ARCSEC*rng.standard_normal((2, 2))
            obs.shiftDirections(obs.calibrationShift(errors))
        solutions.append(_solve(traj))

    # Compare the spreads of the radiant and of the height of the beginning
    un_with, un_without = traj_with.uncertainties, traj_without.uncertainties
    radiant_std = np.linalg.norm(np.std([traj.radiant_eci_mini for traj in solutions], axis=0))
    assert 0.65 < np.linalg.norm(un_with.radiant_eci_mini)/radiant_std < 1.55
    assert np.linalg.norm(un_without.radiant_eci_mini) < 0.3*radiant_std

    ht_std = np.std([traj.rbeg_ele for traj in solutions])
    assert 0.65 < un_with.rbeg_ele/ht_std < 1.55
    assert un_without.rbeg_ele < 0.3*ht_std

    # The velocity takes the tilt along the track
    v_init_std = np.std([traj.v_init for traj in solutions])
    assert np.hypot(v_init_std, un_without.v_init) < 1.6*un_with.v_init
    assert un_with.v_init > 1.5*un_without.v_init

    # The covariance matrix has the error as well
    assert np.trace(traj_with.state_vect_cov[:3, :3]) > 5*np.trace(traj_without.state_vect_cov[:3, :3])



def testRunsAreKeptByTheirNoiseOnly():
    """ Check that a run with the errors of the calibration is solved only if its noise passes the check of
        the timing residuals, and that its own residuals may then be larger than the nominal ones.
    """

    traj = _solve(_observe(calib_error=(600.0, 200.0), stations=3))

    np.random.seed(2)
    generator = trajNoiseGenerator(traj, 1.0)
    runs = []
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(30):
            runs.append(_MCTrajSolve(next(generator)))

    passed = [run for run in runs if run.timing_res <= traj.timing_res]
    assert 0 < len(passed) < len(runs)
    for run in runs:
        assert hasattr(run, 'calib_run') == any([run is good for good in passed])

    # Check that the larger residuals of the runs with the errors do not reject them
    calib_res = [run.calib_run.timing_res for run in passed]
    assert max(calib_res) > 1.5*traj.timing_res
    kept = checkMCTrajectories(runs, timing_res=traj.timing_res)
    assert len(kept) == len(passed)
    calib_runs = [run.calib_run for run in kept]
    if len(calib_runs) > 1:
        assert calibrationErrorRuns(kept + [traj], traj) == calib_runs + [traj]

    # All runs are solved with the errors for the geometric uncertainties
    np.random.seed(2)
    generator = trajNoiseGenerator(traj, 1.0, geometric_uncert=True)
    with contextlib.redirect_stdout(io.StringIO()):
        assert all([hasattr(_MCTrajSolve(next(generator)), 'calib_run') for _ in range(5)])



def _fakeRun(ra_g=1.0, timing_res=1.0, los_mini_status=True, bound=False, **kwargs):
    """ Make a stand-in for a solved run with what the selection of the runs reads. """

    orbit = SimpleNamespace(ra_g=ra_g, dec_g=ra_g, isBound=lambda: bound)

    return SimpleNamespace(orbit=orbit, timing_res=timing_res, los_mini_status=los_mini_status, **kwargs)



def testChoiceOfTheRunsWithTheCalibrationError():
    """ Check that the runs with the errors of the calibration replace the ones without them, whatever their
        timing residuals, except the failed ones, and that they are not left on the runs.
    """

    traj = _fakeRun()
    good = [_fakeRun(timing_res=100.0), _fakeRun(timing_res=0.1)]
    runs = [_fakeRun(calib_run=good[0]), _fakeRun(calib_run=_fakeRun(los_mini_status=False)), \
        _fakeRun(calib_run=_fakeRun(ra_g=None)), _fakeRun(calib_run=good[1])]

    chosen = calibrationErrorRuns(runs + [traj], traj)
    assert [id(run) for run in chosen] == [id(run) for run in good + [traj]]
    assert not any([hasattr(run, 'calib_run') for run in runs])

    # Without these runs, or with too few of them, the given list is kept
    assert calibrationErrorRuns(runs, traj) is runs
    runs[0].calib_run = good[0]
    assert calibrationErrorRuns(runs, traj) is runs
    assert not hasattr(runs[0], 'calib_run')



def testBoundFractionHasTheCalibrationError():
    """ Check that the runs below the escape velocity are counted with the errors of the calibration. """

    counts = {'runs': 0, 'bound': 0, 'bound_no_pre_atm': 0}
    runs = [_fakeRun(calib_run=_fakeRun(bound=True)), _fakeRun(calib_run=_fakeRun(bound=True)), \
        _fakeRun(bound=True, calib_run=_fakeRun()), _fakeRun(bound=True)]
    checkMCTrajectories(runs, counts=counts)

    assert counts == {'runs': 4, 'bound': 3, 'bound_no_pre_atm': 3}



def testCovarianceWeightsAreWithoutTheCalibrationError():
    """ Check that the covariance weighs a run by the timing residuals of its noise, so a run with a larger
        error of the calibration has the same weight.
    """

    rng = np.random.default_rng(1)
    runs = [SimpleNamespace(state_vect_mini=rng.normal(0, 1, 3), radiant_eci_mini=rng.normal(0, 1, 3), \
        v_init=1.0, timing_res=1.0, orbit=SimpleNamespace(last_perihelion=None)) for _ in range(20)]
    _, cov_equal = calcCovMatrices(runs, nominal_bound=True)

    for i, run in enumerate(runs):
        run.timing_res = 1.0 + i
    _, cov_weighted = calcCovMatrices(runs, nominal_bound=True)
    assert not np.allclose(cov_weighted, cov_equal)

    for run in runs:
        run.mc_timing_res = 1.0
    _, cov_noise = calcCovMatrices(runs, nominal_bound=True)
    assert np.allclose(cov_noise, cov_equal)



def testTheCorrelatorTakesTheErrorOfThePlatepar():
    """ Check that the correlator takes the error which RMS writes into the recalibrated platepar of the FF
        file, also through the entries of the platepar kept in the database of the observations.
    """

    platepar = {'calib_error_offset_arcsec': 28.5, 'calib_error_tilt_arcsec': 4.6, \
        'calib_star_rms_arcsec': 60.0, 'star_list': [[1, 2]]}
    obs, _, _ = correlatorObservation(**plateparScalars(platepar))
    assert np.allclose(obs.calib_error, (28.5*ARCSEC, 4.6*ARCSEC))

    obs, _, _ = correlatorObservation()
    assert obs.calib_error is None



def testReportGivesTheCalibrationErrors(tmp_path):
    """ Check that the report gives the error of every station used in the uncertainties, and has nothing
        about it if no error is known or no uncertainties were computed.
    """

    traj = _solve(_observe(calib_error=(30.0, 6.0), stations=3, monte_carlo=True, mc_runs=3, mc_cores=1, \
        geometric_uncert=True))
    traj.observations[1].calib_error = None

    def _report(uncertainties):
        with contextlib.redirect_stdout(io.StringIO()):
            return traj.saveReport(str(tmp_path), 'report.txt', uncertainties=uncertainties, verbose=False, \
                save_results=False)

    title = "Astrometric calibration errors in the uncertainties"
    report = _report(traj.uncertainties)
    assert title in report
    assert "A: offset 30.0 arcsec, change to the ends of the track 6.0 arcsec\n" in report
    assert "B: not known\n" in report
    assert title not in _report(None)

    for obs in traj.observations:
        obs.calib_error = None
    assert title not in _report(traj.uncertainties)




if __name__ == "__main__":

    # Print the uncertainties of a two-station and a three-station meteor with and without the errors
    for stations in (2, 3):
        for calib_error in (None, CALIB_ERROR):

            traj = _solve(_observe(calib_error=calib_error, stations=stations, monte_carlo=True, mc_runs=20))
            radiant_std = 3600*np.degrees(np.linalg.norm(traj.uncertainties.radiant_eci_mini))
            print("{:d} stations, error {!s:>12}: radiant {:6.1f} arcsec, velocity {:5.1f} m/s".format( \
                stations, calib_error, radiant_std, traj.uncertainties.v_init))
