""" Tests of the times, heights, speeds and dynamic pressures of the flares flagged in ECSV files
    (FlareHeights), and of their report. The events have no noise and a known truth, and are solved with the
    real solver.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_FlareHeights.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import pickle
import sys

import numpy as np

from wmpl.Trajectory.FlareHeights import flareHeights, flareReport, processFlares, timeReferenceStr
from wmpl.Trajectory.FragmentTrajectories import mainDragFit
from wmpl.Trajectory.Tests.SyntheticEvent import DIRECTION, FPS, FRAGMENT_START, N_FRAMES, SPEED, \
    flaggedEvent, flagFrames, mainPoint, monteCarloRuns, solveMain, solveMainWithRuns, writeEvent
from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.Pickling import loadPickle
from wmpl.Utils.TrajConversions import ecef2LatLonAlt, latLonAlt2ECEF


# Frame of the flare
FLARE = FRAGMENT_START + 5

# Noise of the picks, the one of every point and their drift along the path (rad), and correlation time of the
#   drift (s)
PICK_NOISE = ({'XX0002': (1e-3, 2e-3)}, 0.4)



def stationObservations(traj, station_id):
    """ Get the observations of a station of a solved trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        station_id: [str] Station ID.

    Return:
        [ObservedPoints object] The observations.
    """

    return next(obs for obs in traj.observations if str(obs.station_id) == station_id)



def testAFlareUsedInTheTrajectoryIsWhereTheSolverPutIt(tmp_path):
    """ Check that a flare point used in the trajectory is the point of the solver of the same pick. """

    paths, traj = flaggedEvent(tmp_path, [FLARE])
    flare = flareHeights(traj, paths)[0]

    obs = stationObservations(traj, flare['station_id'])

    assert flare['used'] and (flare['row'] == FLARE)
    assert flare['jd'] == obs.JD_data[FLARE]
    assert abs(flare['ht'] - obs.model_ht[FLARE]) < 0.01



def testAFlareNotUsedInTheTrajectoryTakesThePointOfTheTrajectoryAtItsTime(tmp_path):
    """ Check that a flare point not used in the trajectory, clicked where the meteor was 1 s later (as in a
        saturated flare, in which it cannot be seen), lies on the trajectory where the meteor was at its time
        and not where its line of sight crosses it, also in the Monte Carlo runs.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START, FLARE], unused=[FRAGMENT_START], \
        clicked={FRAGMENT_START: mainPoint(FRAGMENT_START + int(FPS))})

    traj = solveMain(paths, tmp_path)
    reference = stationObservations(traj, 'XX0001')

    unused, used = flareHeights(traj, paths)
    assert (not unused['used']) and used['used']

    # Compare the point with the one of another station at the same time, without clock errors
    assert abs(reference.JD_data[FRAGMENT_START] - unused['jd'])*86400 < 1e-6

    point = np.array(latLonAlt2ECEF(reference.model_lat[FRAGMENT_START], \
        reference.model_lon[FRAGMENT_START], reference.model_ht[FRAGMENT_START]))
    unused_point = np.array(latLonAlt2ECEF(unused['lat'], unused['lon'], unused['ht']))
    assert np.linalg.norm(unused_point - point) < 5.0

    # Its line of sight passes kilometres away
    assert abs(stationObservations(traj, 'XX0002').model_ht[FRAGMENT_START] - unused['ht']) > 1000.0

    # In the runs it follows the trajectory at the time offset each run gives its station
    runs = monteCarloRuns(traj)
    offsets = 0.01*np.arange(len(runs))
    for run, offset in zip(runs, offsets):
        stationObservations(run, 'XX0002').JD_data += offset/86400

    unused = flareHeights(traj, paths, mc_trajs=runs)[0]
    descent = (reference.model_ht[FRAGMENT_START] - reference.model_ht[FRAGMENT_START + 1])*FPS

    assert np.isclose(unused['t_std'], np.hypot(np.std(offsets), 1/FPS/np.sqrt(12)), rtol=0.01)
    assert 0.7*descent*unused['t_std'] < unused['ht_std'] < 1.05*descent*unused['t_std']



def testAPickRejectedByTheSolverIsNotUsed(tmp_path):
    """ Check that a flare point which the solver rejects, as it is 1 km off the path, is reported as not used
        although its file does not say so, and takes the point of the trajectory at its time.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FLARE], \
        clicked={FLARE: mainPoint(FLARE) + np.array([0.0, 0.0, 1000.0])})

    traj = solveMain(paths, tmp_path)
    flare = flareHeights(traj, paths)[0]

    assert stationObservations(traj, 'XX0002').ignore_list[FLARE] == 1
    assert not flare['used']
    assert abs(flare['ht'] - stationObservations(traj, 'XX0001').model_ht[FLARE]) < 5.0



def testTheHeightOfAFlareHasTheNoiseOfThePicks(tmp_path, monkeypatch):
    """ Check that the uncertainty of the height of a flare used in the trajectory has that of the picks of
        its station along the path, and that a flare which is only a time does not have it.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START, FLARE], unused=[FRAGMENT_START])
    traj = solveMain(paths, tmp_path)

    # Take the solution itself as all of the runs, so that only the noise of the picks and the frame are left
    monkeypatch.setattr('wmpl.Trajectory.FlareHeights.pickNoise', lambda drag_fit: PICK_NOISE)
    unused, used = flareHeights(traj, paths, mc_trajs=[traj]*2)

    # Compute the noise along the path, and the descent of the meteor for a metre along it
    obs = stationObservations(traj, 'XX0002')
    from_station = obs.model_eci[FLARE] - obs.stat_eci_los[FLARE]
    dist = np.linalg.norm(from_station)
    sin_angle = np.linalg.norm(np.cross(from_station/dist, vectNorm(traj.radiant_eci_mini)))
    descent = (obs.model_ht[FLARE] - obs.model_ht[FLARE + 1])/np.linalg.norm(mainPoint(FLARE + 1) \
        - mainPoint(FLARE))
    noise_std = descent*np.hypot(*PICK_NOISE[0]['XX0002'])*dist/sin_angle
    frame_std = descent*SPEED/FPS/np.sqrt(12)

    assert np.isclose(used['ht_std'], np.hypot(noise_std, frame_std), rtol=0.03)
    assert np.isclose(unused['ht_std'], frame_std, rtol=0.03)
    assert noise_std > 0.5*frame_std



def testTheDescentDuringAFrameIsTheOneAtTheFlare(tmp_path):
    """ Check that a flare after the last points used in the trajectory of a meteor which slows down to a
        half gets the height it descends during a frame there, not the one along the whole trajectory.
    """

    paths = writeEvent(tmp_path, lag=20.0)
    for name in ('XX0001', 'XX0002', 'XX0003'):
        flagFrames(paths, name, unused=range(N_FRAMES - 10, N_FRAMES))
    flagFrames(paths, 'XX0002', flares=[N_FRAMES - 2])

    # Take the solution itself as all of the runs, so that only the frame is left
    traj = solveMain(paths, tmp_path)
    flare = flareHeights(traj, paths, mc_trajs=[traj]*2)[0]

    hts = [ecef2LatLonAlt(*mainPoint(frame, lag=20.0))[2] for frame in (0, N_FRAMES - 3, N_FRAMES - 1)]
    assert hts[1] - hts[2] < 0.7*2*(hts[0] - hts[2])/(N_FRAMES - 1)
    assert np.isclose(flare['ht_std'], (hts[1] - hts[2])/2/np.sqrt(12), rtol=0.15)



def testTheRunsAreLoadedFromTheSavedResults(tmp_path, monkeypatch):
    """ Check that the flares take the Monte Carlo runs from the saved results, and that the solution does not
        have them, as they would be in every file it is saved to.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FLARE])
    traj, runs = solveMainWithRuns(paths, tmp_path, monkeypatch)

    assert len(runs) >= 3
    assert len(pickle.dumps(traj, protocol=2)) < 1.5*len(pickle.dumps(runs[0], protocol=2))

    assert processFlares(traj, paths)[0]['ht_std'] is not None



def testTheTimeOffsetsOfTheRunsAreNotAddedTwice(tmp_path, monkeypatch):
    """ Check that a flare is at the same time in all Monte Carlo runs of an event with a clock 40 ms late, as
        both methods of the solver apply the time offsets of a run to its times.
    """

    paths = writeEvent(tmp_path, clocks={'XX0002': 0.040})
    flagFrames(paths, 'XX0002', flares=[FLARE])

    for drag_fit_timing in (False, True):

        traj, runs = solveMainWithRuns(paths, tmp_path, monkeypatch, estimate_timing_vel=True, \
            drag_fit_timing=drag_fit_timing)

        assert (traj.drag_timing_fit is not None) == drag_fit_timing
        assert any(np.max(np.abs(run.time_diffs_final)) > 0.03 for run in runs)

        flares = flareHeights(traj, paths, mc_trajs=runs)

        assert len(flares) == 1
        assert flares[0]['t_std'] < np.hypot(1/FPS/np.sqrt(12), 1e-3)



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

    assert (flare['t_std'] is None) and (flare['v_std'] is None) and (flare['p_std'] is None)



def testTheUncertaintiesOfTheSpeedAndThePressure(tmp_path):
    """ Check that the uncertainty of the speed of a flare of a meteor at a constant speed is the one of the
        drag fit, and that the one of the pressure adds the change of the air density with the height.
    """

    paths, traj = flaggedEvent(tmp_path, [FLARE])
    flare = flareHeights(traj, paths, mc_trajs=monteCarloRuns(traj))[0]

    v_std = mainDragFit(traj).motionStdAtTime(flare['t_rel'])[0][0]
    assert v_std > 0
    assert np.isclose(flare['v_std'], v_std, rtol=0.05)

    # The density changes by a factor e every 5 to 8 km at these heights
    height_part = np.sqrt((flare['p_std']/flare['p'])**2 - (2*v_std/flare['v'])**2)
    assert 5000.0 < flare['ht_std']/height_part < 8000.0



def testWithoutTheDragFitTheFlaresAreNotReported(tmp_path, monkeypatch, capsys):
    """ Check that no flares are given when the motion of the main fragment cannot be modelled, with why. """

    paths, traj = flaggedEvent(tmp_path, [FLARE])


    def failingFit(traj, **kwargs):
        """ Stand in for a drag fit which fails. """

        raise ValueError("no fit")


    monkeypatch.setattr(sys.modules['wmpl.Trajectory.FragmentTrajectories'], 'DragFit', failingFit)

    assert flareHeights(traj, paths) == []
    assert "could not be modelled: no fit" in capsys.readouterr().out



def testAFlareAfterTheLastPointFollowsTheDragFit(tmp_path):
    """ Check that a flare not used in the trajectory after the last point which was is placed where the drag
        fit takes the main fragment.
    """

    paths = writeEvent(tmp_path)
    last = N_FRAMES - 1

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
        assert f.read() == report + flareReport(flares, clock_str=timeReferenceStr(traj))

    saved = loadPickle(traj.output_dir, traj.file_name + '_trajectory.pickle')
    assert [flare['ht'] for flare in saved.flares] == [flares[0]['ht']]
