""" Tests that the Julian dates of the observed points follow their corrected times, and that each time in the
    trajectory report is given for its own epoch.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_ReportEpochs.py -v
"""

from __future__ import print_function, division, absolute_import

import contextlib
import io
import json
import pickle

import numpy as np
import pytest

from wmpl.Trajectory.Trajectory import ObservedPoints, trajNoiseGenerator
from wmpl.Trajectory.Tests.SyntheticTrajectory import observeStraightMeteor, straightMeteorPoints, \
    STRAIGHT_JDT_REF
from wmpl.Utils.Math import angleBetweenSphericalCoords, angleBetweenVectors
from wmpl.Utils.TrajConversions import jd2Date, jd2DynamicalTimeJD


# The station whose clock is behind, and by how much (s), so the reference Julian date is taken from its first
#   point and is earlier than the beginning of the meteor
CLOCK_STATION = 'B'
CLOCK_OFFSET = -2.0



def solveWithClockOffset(drag_fit_timing, calc_orbit=True):
    """ Solve the straight synthetic meteor with the clock of one station behind.

    Arguments:
        drag_fit_timing: [bool] Use the drag-coupled solver.

    Keyword arguments:
        calc_orbit: [bool] Compute the orbit. True by default.

    Return:
        traj: [Trajectory object] Solved trajectory.
    """

    traj, _, _ = observeStraightMeteor(noise=1e-6, clock_offsets={CLOCK_STATION: CLOCK_OFFSET}, \
        drag_fit_timing=drag_fit_timing, max_toffset=5.0, calc_orbit=calc_orbit)
    traj.run()

    return traj



@pytest.mark.parametrize('drag_fit_timing', [False, True])
def testJDDataIsTheCorrectedTimeOfEachPoint(drag_fit_timing):
    """ After the timing fit, the Julian date of each point is the time of the point given by the clock of its
        station and the fitted time offset of that station.
    """

    traj = solveWithClockOffset(drag_fit_timing)
    times = straightMeteorPoints()[0]

    for obs, time_diff in zip(traj.observations, traj.time_diffs_final):

        # The time of the point by the clock of the station, corrected by the fitted time offset
        clock_offset = CLOCK_OFFSET if obs.station_id == CLOCK_STATION else 0.0
        jd_expected = STRAIGHT_JDT_REF + (times[:len(obs.JD_data)] + clock_offset + time_diff)/86400.0

        assert np.max(np.abs(obs.JD_data - jd_expected))*86400 < 1e-4

        # The Julian dates follow the times relative to the reference Julian date of the trajectory
        assert np.max(np.abs(obs.JD_data - (traj.jdt_ref + obs.time_data/86400.0)))*86400 < 1e-4



def testReportGivesEachTimeForItsEpoch():
    """ The time under the reference Julian date is that Julian date, the reference point is given with its own
        Julian date and its time from the reference Julian date, and JD dynamic is the TT of the reference
        point.
    """

    traj = solveWithClockOffset(True)
    report = traj.saveReport(None, None, verbose=False, save_results=False)
    lines = report.splitlines()

    # The reference point is later than the reference Julian date, as the clock of one station is behind
    assert 86400*(traj.orbit.jd_ref - traj.jdt_ref) > 1.0

    # The reference Julian date and its time
    i = [j for j, line in enumerate(lines) if line.startswith("Reference JD:")][0]
    assert float(lines[i].split()[2]) == pytest.approx(traj.jdt_ref, abs=1e-11)
    assert lines[i + 1] == "Time: " + str(jd2Date(traj.jdt_ref, dt_obj=True)) + " UTC"

    # The epoch of the reference point
    i = [j for j, line in enumerate(lines) if line.startswith("Reference point on the trajectory")][0]
    time_line = lines[i + 1]
    assert time_line.startswith("  Time: " + str(jd2Date(traj.orbit.jd_ref, dt_obj=True)) + " UTC (JD ")
    assert float(time_line.split("(JD ")[1].split(",")[0]) == pytest.approx(traj.orbit.jd_ref, abs=1e-11)
    t_ref = float(time_line.split("t = ")[1].split(" s")[0])
    assert t_ref == pytest.approx(86400*(traj.orbit.jd_ref - traj.jdt_ref), abs=1e-6)

    # JD dynamic is the TT of the reference point
    assert traj.orbit.jd_dyn == pytest.approx(jd2DynamicalTimeJD(traj.orbit.jd_ref), abs=1e-11)
    line = [line for line in lines if "JD dynamic" in line][0]
    assert float(line.split("=")[1].split()[0]) == pytest.approx(traj.orbit.jd_dyn, abs=1e-11)



def testReportWithoutOrbit():
    """ The report of a trajectory solved without the orbit gives the reference Julian date and its time. """

    traj = solveWithClockOffset(True, calc_orbit=False)
    report = traj.saveReport(None, None, verbose=False, save_results=False)

    assert "Time: " + str(jd2Date(traj.jdt_ref, dt_obj=True)) + " UTC" in report
    assert "Reference point on the trajectory" not in report



def testPickledObservationsKeepTheJulianDates():
    """ The pickle of the observations stores their Julian dates for older versions of WMPL, and after it is
        loaded the Julian dates follow the times again.
    """

    traj = solveWithClockOffset(True, calc_orbit=False)
    obs = traj.observations[1]

    # The pickled state has the Julian dates
    state = obs.__getstate__()
    assert np.array_equal(state['JD_data'], obs.JD_data)

    # The loaded observations follow a shift of the times
    obs_loaded = pickle.loads(pickle.dumps(obs))
    obs_loaded.time_data = obs_loaded.time_data + 1.0
    assert np.allclose(obs_loaded.JD_data, obs.JD_data + 1.0/86400.0, rtol=0, atol=1e-9)



def testMonteCarloInputsWithoutNoiseAreTheMeasurements():
    """ A Monte Carlo sample without noise has the measured azimuths and elevations, also when the timing fit
        moved the Julian dates of the points after their lines of sight were converted to ECI.
    """

    traj = solveWithClockOffset(False, calc_orbit=False)

    _, traj_mc, _ = next(trajNoiseGenerator(traj, 0.0))

    # The directions agree to the rounding of the conversions, while the Julian dates of the points of the
    #   station with the clock behind moved by about 20 ms, which turns its directions by about 0.3 arcsec
    for obs, obs_mc in zip(traj.observations, traj_mc.observations):
        ang_diff = np.hypot((obs_mc.azim_data - obs.azim_data)*np.cos(obs.elev_data), \
            obs_mc.elev_data - obs.elev_data)
        assert np.max(ang_diff) < 1e-12



def testOldPicklesKeepTheirJulianDates():
    """ Observations pickled by older versions of WMPL, whose jdt_ref was not moved with their times, load
        with the Julian dates they were saved with, which are also the epoch of their ECI vectors.
    """

    traj = solveWithClockOffset(True, calc_orbit=False)
    obs = traj.observations[1]

    # Make the state an older version saved after moving the times by 5 s but not jdt_ref
    state = obs.__getstate__()
    jd_saved = np.copy(state['JD_data'])
    state['time_data'] = state['time_data'] - 5.0
    del state['eci_jd']

    obs_loaded = ObservedPoints.__new__(ObservedPoints)
    obs_loaded.__setstate__(state)

    assert np.max(np.abs(obs_loaded.JD_data - jd_saved))*86400 < 1e-4
    assert np.array_equal(obs_loaded.eci_jd, jd_saved)



def testModelDirectionsAreAtTheEpochOfTheECIGeometry():
    """ The angle between the measured and the modelled direction of each point is the angle between the line
        of sight and the direction to the modelled point in ECI coordinates, also when the times of a station
        were moved after its ECI geometry was computed, as the second pass of the timing fit does.
    """

    traj = solveWithClockOffset(False, calc_orbit=False)

    # Move the times of one station by 20 ms, which turns the sky by about 0.3 arcsec
    obs_moved = [obs for obs in traj.observations if obs.station_id == CLOCK_STATION][0]
    obs_moved.time_data = obs_moved.time_data + 0.02

    traj.calcECIEqAltAz(traj.state_vect_mini, traj.radiant_eci_mini, traj.observations)

    for obs in traj.observations:
        ang_model = angleBetweenSphericalCoords(obs.elev_data, obs.azim_data, obs.model_elev, obs.model_azim)
        ang_eci = np.array([angleBetweenVectors(meas, model - stat) for meas, model, stat \
            in zip(obs.meas_eci_los, obs.model_eci, obs.stat_eci_los)])
        assert np.max(np.abs(ang_model - ang_eci)) < 1e-9



def testMonteCarloRunKeepsTheTimeOrigins():
    """ After a Monte Carlo run of the legacy solver the observations take their times from the reference Julian
        date of the run.
    """

    traj = solveWithClockOffset(False, calc_orbit=False)

    _, traj_mc, obs_orig = next(trajNoiseGenerator(traj, 1.0))
    traj_mc.run(_mc_run=True, _orig_obs=obs_orig)

    for obs in traj_mc.observations:
        assert abs(obs.jdt_ref - traj_mc.jdt_ref)*86400 < 1e-6



def testJsonHasTheJulianDates():
    """ The JSON export of the trajectory has the Julian dates of the observed points. """

    traj, _, _ = observeStraightMeteor(noise=1e-6, calc_orbit=False)

    with contextlib.redirect_stdout(io.StringIO()):
        traj_json = json.loads(traj.toJson())

    for obs, obs_json in zip(traj.observations, traj_json['observations']):
        obs_dict = obs_json["ObservedPoints." + obs.station_id]
        assert np.allclose(obs_dict['JD_data'], obs.JD_data, rtol=0, atol=1e-9)



def testMonteCarloRunKeepsTheAbsoluteTimes():
    """ A Monte Carlo run of the legacy solver gives the points the same Julian dates as the nominal solution,
        also when the earliest time of the nominal solution is not zero and the run moves the time origin.
    """

    traj = solveWithClockOffset(False, calc_orbit=False)
    jd_nominal = [np.copy(obs.JD_data) for obs in traj.observations]

    # Move the time origin 50 ms earlier, keeping the Julian dates of the points
    for obs in traj.observations:
        obs.time_data = obs.time_data + 0.05
        obs.jdt_ref = obs.jdt_ref - 0.05/86400.0
    traj.jdt_ref = traj.jdt_ref - 0.05/86400.0

    _, traj_mc, obs_orig = next(trajNoiseGenerator(traj, 0.1))
    traj_mc.run(_mc_run=True, _orig_obs=obs_orig)

    for obs, jd in zip(traj_mc.observations, jd_nominal):
        assert abs(np.median(obs.JD_data - jd[:len(obs.JD_data)]))*86400 < 1e-3
