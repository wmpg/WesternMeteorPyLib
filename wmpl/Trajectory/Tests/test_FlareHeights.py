""" Tests of the times, heights, speeds and dynamic pressures of the flares flagged in ECSV files
    (FlareHeights), and of their report. The events have no noise and a known truth, and are solved with the
    real solver.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FlareHeights.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import sys

import numpy as np

from wmpl.Trajectory.FlareHeights import flareHeights, flareReport, loadFlares, processFlares, projectPoints
from wmpl.Trajectory.Tests.SyntheticEvent import DIRECTION, FPS, FRAGMENT_START, SPEED, flaggedEvent, \
    flagFrames, mainPoint, monteCarloRuns, solveMain, writeEvent
from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.DragFit import DragFit
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import latLonAlt2ECEF


# Frame of the flare
FLARE = FRAGMENT_START + 5



def stationObservations(traj, station_id):
    """ Get the observations of a station of a solved trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        station_id: [str] Station ID.

    Return:
        [ObservedPoints object] The observations.
    """

    return next(obs for obs in traj.observations if str(obs.station_id) == station_id)



def testTheFlaresOfAFileAreLoaded(tmp_path):
    """ Check that the points flagged as flares are loaded with their positions in time, also the ones not
        used in the trajectory, and that the observations the trajectory is solved from keep all points.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FLARE, FLARE + 2], unused=[FLARE])

    flare_meteors, input_meteors = loadFlares(paths)

    assert [str(meteor.station_id) for meteor in flare_meteors] == ['XX0002']
    assert list(flare_meteors[0].flare_rows) == [FLARE, FLARE + 2]
    assert list(flare_meteors[0].ignore_list) == [1, 0]
    assert np.allclose(np.diff(flare_meteors[0].time_data), 2/FPS, atol=1e-5)

    assert len(input_meteors) == 3
    assert len(set(len(meteor.time_data) for meteor in input_meteors)) == 1



def testAFlareUsedInTheTrajectoryIsProjectedOnItsPointOfTheSolution(tmp_path):
    """ Check that a flare point used in the trajectory is projected where the solver put the same pick,
        which needs the nutation and the time every R.A./Dec. was computed at, as for the solver.
    """

    paths, traj = flaggedEvent(tmp_path, [FLARE])
    flare = flareHeights(traj, paths)[0]

    assert flare['used']

    obs = stationObservations(traj, flare['station_id'])
    k = np.argmin(np.abs(obs.JD_data - flare['jd']))

    assert abs(obs.JD_data[k] - flare['jd'])*86400 < 1e-6
    assert np.linalg.norm(np.array(obs.model_eci[k]) - flare['eci']) < 0.01
    assert abs(flare['ht'] - obs.model_ht[k]) < 0.01



def testAFlareNotUsedInTheTrajectoryTakesThePointOfTheTrajectoryAtItsTime(tmp_path):
    """ Check that a flare point not used in the trajectory, clicked where the meteor was 1 s later (as in a
        saturated flare, in which it cannot be seen), lies on the trajectory where the meteor was at its time
        and not where its line of sight crosses it, also in the Monte Carlo runs, while a flare used in the
        trajectory is projected on it.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START, FLARE], unused=[FRAGMENT_START], \
        clicked={FRAGMENT_START: mainPoint(FRAGMENT_START + int(FPS))})

    traj = solveMain(paths, tmp_path)
    reference = stationObservations(traj, 'XX0001')

    unused, used = flareHeights(traj, paths)
    assert (not unused['used']) and used['used']

    assert abs(used['ht'] - reference.model_ht[FLARE]) < 20.0

    # Compare the point with the one of another station at the same time, without clock errors
    assert abs(reference.JD_data[FRAGMENT_START] - unused['jd'])*86400 < 1e-6

    point = np.array(latLonAlt2ECEF(reference.model_lat[FRAGMENT_START], \
        reference.model_lon[FRAGMENT_START], reference.model_ht[FRAGMENT_START]))
    unused_point = np.array(latLonAlt2ECEF(unused['lat'], unused['lon'], unused['ht']))
    assert np.linalg.norm(unused_point - point) < 5.0

    # Its line of sight passes kilometres away
    projected = projectPoints(traj, *loadFlares(paths))
    assert min(abs(flare['ht'] - unused['ht']) for flare in projected.values() if not flare['used']) > 1000.0

    # In the runs it follows the trajectory at the time offset each run gives its station
    runs = monteCarloRuns(traj)
    index = [obs.station_id for obs in traj.observations].index('XX0002')
    offsets = 0.01*np.arange(len(runs))
    for run, offset in zip(runs, offsets):
        run.time_diffs_final = np.zeros(len(traj.observations))
        run.time_diffs_final[index] = offset

    unused = flareHeights(traj, paths, mc_trajs=runs)[0]

    assert unused['ht_std_mc'] > 0.3*abs(unused['ht_rate'])*np.std(offsets)



def testTheTimeOffsetsOfTheSolutionAreNotAddedTwice(tmp_path):
    """ Check that the solution with the original picks, which the solver adds to its Monte Carlo runs with
        the time offsets it estimated already applied to its times, does not have them added again: with a
        clock 40 ms late, that run would move the flare by 40 ms.
    """

    paths = writeEvent(tmp_path, clocks={'XX0002': 0.040})
    flagFrames(paths, 'XX0002', flares=[FLARE])
    traj = solveMain(paths, tmp_path, estimate_timing_vel=True)

    assert np.max(np.abs(traj.time_diffs_final)) > 0.03

    flares = flareHeights(traj, paths, mc_trajs=monteCarloRuns(traj) + [traj])

    assert len(flares) == 1
    assert flares[0]['t_std_mc'] < 1e-3



def testTheFrameDurationComesFromTheFrameNumbers(tmp_path):
    """ Check that a camera picked every second frame gets the duration of one frame from the frame numbers,
        not the time between its points, that without the frame numbers it gets the time between them, and
        that frames left without a point, e.g. in a saturated flare, do not change it.
    """

    # A flagged frame which is kept with every step
    flare = 2*(FLARE//2)

    paths, traj = flaggedEvent(tmp_path/"numbers", [flare], step=2)
    assert abs(flareHeights(traj, paths)[0]['frame_dt'] - 1/FPS) < 1e-4

    paths, traj = flaggedEvent(tmp_path/"none", [flare], step=2, frame_numbers=False)
    assert abs(flareHeights(traj, paths)[0]['frame_dt'] - 2/FPS) < 1e-4

    paths, traj = flaggedEvent(tmp_path/"gap", [flare], unpicked=[flare + 2, flare + 3, flare + 5])
    assert abs(flareHeights(traj, paths)[0]['frame_dt'] - 1/FPS) < 1e-4



def testAFlareGetsTheSpeedRelativeToTheGroundAndTheDynamicPressure(tmp_path):
    """ Check that a flare of a meteor moving at a constant speed relative to the ground gets that speed, not
        the inertial one, and the dynamic pressure of the air density at its height, which have no
        uncertainties without the Monte Carlo runs.
    """

    paths, traj = flaggedEvent(tmp_path, [FLARE])
    flare = flareHeights(traj, paths)[0]

    assert abs(flare['v'] - SPEED) < 20.0

    rho = getAtmDensity_vect(np.array([flare['lat']]), np.array([flare['lon']]), np.array([flare['ht']]), \
        traj.jdt_ref)[0]
    assert abs(flare['p']/(rho*SPEED**2) - 1) < 0.005

    assert (flare['v_std'] is None) and (flare['v_std_mc'] is None) and (flare['p_std'] is None)

    report = flareReport([flare])
    assert ", v = {:.3f} km/s, p = {:.1f} kPa".format(flare['v']/1000, flare['p']/1000) in report
    assert "dynamic pressures p = rho*v^2" in report
    assert "+/-" not in report.split("Flare points:")[1]



def testTheRunsGiveTheUncertaintiesOfTheSpeedAndThePressure(tmp_path):
    """ Check that the speed of a flare scatters in the Monte Carlo runs as much as the uncertainty of the
        drag fit, which the runs alone do not change, that the dynamic pressure follows it, and that the
        report gives both with their uncertainties.
    """

    paths, traj = flaggedEvent(tmp_path, [FLARE])

    np.random.seed(0)
    flare = flareHeights(traj, paths, mc_trajs=monteCarloRuns(traj, n=200))[0]

    speed_std = DragFit(traj).motionStdAtTime(flare['t_rel'])[0][0]
    assert np.isfinite(speed_std) and (speed_std > 0)
    assert 0.8 < flare['v_std_mc']/speed_std < 1.2

    # The frame adds to it, and the pressure scatters at least twice as much in relative terms
    assert flare['v_std'] >= flare['v_std_mc']
    assert flare['p_std_mc']/flare['p'] > 0.8*2*flare['v_std_mc']/flare['v']
    assert flare['p_std_mc'] < flare['p_std'] < 0.2*flare['p']

    # The report gives them for the flare, and for every point in the table of the points
    speed_str = "{:.3f} +/- {:.3f}".format(flare['v']/1000, flare['v_std']/1000)
    pressure_str = "{:.1f} +/- {:.1f}".format(flare['p']/1000, flare['p_std']/1000)
    report = flareReport([flare])
    points = report.split("Flare points:")[1]

    assert ", v = {:s} km/s, p = {:s} kPa".format(speed_str, pressure_str) in report
    assert ("v (km/s)" in points) and ("p (kPa)" in points)
    assert (speed_str in points) and (pressure_str in points)



def testWithoutTheDragFitTheFlaresHaveNoPressure(tmp_path, monkeypatch, capsys):
    """ Check that the flares are still given when the drag model cannot be fitted, without their speeds and
        pressures, that one not used in the trajectory is then placed between the points of the trajectory,
        and that one after the last of them is left out.
    """

    paths = writeEvent(tmp_path)
    after = len(loadFlares(paths)[1][0].time_data) - 1

    # Leave the last frames of all stations out of the trajectory
    for name in ('XX0001', 'XX0002', 'XX0003'):
        flagFrames(paths, name, unused=[after - 1, after])
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START, FLARE, after], unused=[FLARE])

    traj = solveMain(paths, tmp_path)


    def failingFit(traj):
        """ Stand in for a drag fit which fails. """

        raise ValueError("no fit")


    monkeypatch.setattr(sys.modules['wmpl.Trajectory.FragmentTrajectories'], 'DragFit', failingFit)

    flares = flareHeights(traj, paths)
    out = capsys.readouterr().out

    assert [flare['used'] for flare in flares] == [True, False]
    assert all((flare['v'] is None) and (flare['p'] is None) for flare in flares)
    assert "kPa" not in flareReport(flares)
    assert abs(flares[1]['ht'] - stationObservations(traj, 'XX0001').model_ht[FLARE]) < 5.0

    assert "could not be modelled: no fit" in out
    assert "is skipped, as the motion of the main fragment is not known there" in out



def testAFlareAfterTheLastPointFollowsTheDragFit(tmp_path):
    """ Check that a flare not used in the trajectory after the last point which was is placed where the drag
        fit takes the main fragment.
    """

    paths = writeEvent(tmp_path)
    last = len(loadFlares(paths)[1][0].time_data) - 1

    # Leave the last 10 frames of all stations out of the trajectory
    for name in ('XX0001', 'XX0002', 'XX0003'):
        flagFrames(paths, name, unused=range(last - 9, last + 1))
    flagFrames(paths, 'XX0002', flares=[last])

    traj = solveMain(paths, tmp_path)
    flare = flareHeights(traj, paths)[0]

    # Compare it with the truth from the last point used, along the path
    obs = stationObservations(traj, 'XX0002')
    used_point = np.array(latLonAlt2ECEF(obs.model_lat[last - 10], obs.model_lon[last - 10], \
        obs.model_ht[last - 10]))
    flare_point = np.array(latLonAlt2ECEF(flare['lat'], flare['lon'], flare['ht']))

    assert not flare['used']
    assert np.linalg.norm(flare_point - used_point - DIRECTION*SPEED*10/FPS) < 50.0



def testTheFlaresAreKeptWithTheResults(tmp_path):
    """ Check that the report of the flares is added to the saved one and that they are kept in the saved
        solution, and that nothing is added without flares.
    """

    paths = writeEvent(tmp_path)
    traj = solveMain(paths, tmp_path, save_results=True)
    report_path = os.path.join(traj.output_dir, traj.file_name + '_report.txt')

    with open(report_path) as f:
        report = f.read()

    assert processFlares(traj, paths) == []
    with open(report_path) as f:
        assert f.read() == report

    flagFrames(paths, 'XX0002', flares=[FLARE])
    flares = processFlares(traj, paths)
    assert len(flares) == 1

    with open(report_path) as f:
        assert f.read() == report + flareReport(flares, ref_stations=[])

    saved = loadPickle(traj.output_dir, traj.file_name + '_trajectory.pickle')
    assert [flare['ht'] for flare in saved.flares] == [flares[0]['ht']]
