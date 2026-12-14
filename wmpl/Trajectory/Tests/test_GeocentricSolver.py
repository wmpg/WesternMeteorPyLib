""" Tests of the solver of trajectories of objects bound to the Earth on synthetic re-entries: the recovered
    orbit, the report, and the coverage of the uncertainties.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricSolver.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import glob
import os
import subprocess
import sys

import numpy as np

from wmpl.Trajectory.GeocentricForces import GM_EARTH, AtmosphereProfile
from wmpl.Trajectory.GeocentricTrajectory import LONG_TRACK_DURATION, GeocentricMeasurements, \
    GeocentricTrajectory, captureCriteria, geocentricElements, stateQuantities
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import geo2Cartesian, jd2LST


# Number of synthetic re-entries of the coverage test
COVERAGE_EVENTS = 8



def solveReentry(reentry, seed, **kwargs):
    """ Observe a synthetic re-entry, solve the straight line and then the geocentric trajectory, with the
        true air density profile.

    Arguments:
        reentry: [GeocentricReentry] The object.
        seed: [int] Seed of the random numbers of the observations.
        kwargs: Passed to GeocentricTrajectory.

    Return:
        (geo_traj, truth, clock_offsets): The solved GeocentricTrajectory, the true elements at the entry
            interface, and the true clock offsets of the stations (s).
    """

    traj, _, clock_offsets = observeReentry(reentry, 3, seed)
    traj.run()

    geo_traj = GeocentricTrajectory(traj, atmosphere=reentry.atmosphere, verbose=False, **kwargs).run()

    return geo_traj, geocentricElements(reentry.pos_entry, reentry.vel_entry), clock_offsets



def testSolverRecoversTheOrbitOfADecayingObject(tmp_path):
    """ The solver recovers the speed at the entry interface within 4 formal sigma and the clock offsets of
        the stations within 10 ms, finds the previous apogee of a decaying object, classifies it, and writes
        a report and a pickle from which the report can be made again.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    geo_traj, truth, clock_offsets = solveReentry(reentry, 2, mc_runs=4, drag_models=['constant'])

    entry = geo_traj.nominal['entry']
    assert abs(entry['speed'] - truth['speed']) < 4*geo_traj.formal_sigma['entry']['speed']
    assert abs(entry['perigee_ht'] - truth['perigee_ht']) < 4*geo_traj.formal_sigma['entry']['perigee_ht']

    # The state at the first observed point is on the true path
    first = geo_traj.nominal['first']
    t_first = reentry.t_vis_beg + (first['jd'] - reentry.jdVisibleBeg())*86400.0
    pos_true, vel_true = reentry.stateAtEntryTime(t_first)
    assert np.linalg.norm(first['pos'] - pos_true[0]) < 0.5
    assert abs(first['speed'] - np.linalg.norm(vel_true[0])) < 4*geo_traj.formal_sigma['first']['speed']

    # A short extrapolation, so the object is routed by the Monte Carlo runs at the entry interface
    assert geo_traj.routing['geocentric']
    assert geo_traj.routing['reason'] == "bound at the entry interface"

    # The previous apogee is one revolution of a low orbit back
    apogee = geo_traj.nominal['apogee']
    assert apogee is not None
    assert abs(apogee['ht'] - truth['apogee_ht']) < 20.0
    # A low orbit bound to the Earth meets the capture criterion, well within one Hill radius
    assert geo_traj.capture['met']
    assert geo_traj.capture['energy_entry'] < 0
    assert geo_traj.capture['apogee_hill'] < 0.01
    assert geo_traj.unbound_fraction == 0.0

    report_path, pickle_path = geo_traj.saveReport(str(tmp_path), "test")
    text = open(report_path).read()
    for label in ["Mean motion", "Perigee height", "State vector (ECEF)", "State vector (ECI J2000)", \
        "At the previous apogee", "Flight path angle (ground)", "Drag model", "Geocentric Keplerian energy", \
        "Hill radii", "Flag: possible temporarily captured object (Granvik et al. 2012)", \
        "Solution: geocentric (bound at the entry interface)", "At the first observed point", \
        "MC runs unbound: 0% at the first observed point, 0% at the entry interface", "Extrapolation:"]:
        assert label in text

    # The pickle loads back and gives the same report
    loaded = loadPickle(*os.path.split(pickle_path))
    assert loaded.reportText() == text

    values = loaded.reportDict()
    assert values['entry']['bound']
    assert len(values['entry']['pos_ecef']) == 3
    assert values['mc_runs'] == 4

    # The total offset added to the times of a station undoes its clock error, relative to the first station
    stations = values['stations']
    for stat in stations:
        expected = -(clock_offsets[stat['station_id']] - clock_offsets[stations[0]['station_id']])
        assert abs(stat['offset'] - stations[0]['offset'] - expected) < 0.01



def testStationsIgnoredByTheStraightLineAreUsed():
    """ The geocentric measurements include the stations which the straight-line solver ignored, unless
        asked not to.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, stations, _ = observeReentry(reentry, 3, 2)
    traj.observations[0].ignore_station = True

    used = GeocentricMeasurements(traj, include_ignored=True)
    skipped = GeocentricMeasurements(traj)

    assert len(used.stations) == len(stations)
    assert len(skipped.stations) == len(stations) - 1

    # By default they are used on a track longer than LONG_TRACK_DURATION, as this one
    geo_traj = GeocentricTrajectory(traj, verbose=False)
    assert len(geo_traj.makeMeasurements([]).stations) == len(stations)



def testStationsIgnoredByTheStraightLineAreLeftOutOfAShortTrack():
    """ On a track shorter than LONG_TRACK_DURATION, the stations the straight-line solver ignored are left
        out by default, as a straight line describes such a track well.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 60.0, 10.8, 0.05)
    traj, stations, _ = observeReentry(reentry, 4, 3)
    traj.observations[0].ignore_station = True

    measurements = GeocentricTrajectory(traj, verbose=False).makeMeasurements([])
    assert np.diff(measurements.timeRange())[0] < LONG_TRACK_DURATION
    assert len(measurements.stations) == len(stations) - 1



def testUncertaintiesCoverTheTrueValues():
    """ Over several synthetic re-entries with different noise, the errors of the speed and the perigee height
        at the entry interface are of the size of the formal uncertainties, and the Monte Carlo spread agrees
        with them.
    """

    reentry = GeocentricReentry(-20.0, 60.0, 30.0, 10.0, 7.8, 0.002)
    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)

    z_scores = []
    mc_ratios = []
    for seed in range(COVERAGE_EVENTS):

        # Without the change of the density shape in the Monte Carlo runs, which the formal uncertainties do
        #   not have
        mc_runs = 12 if seed < 2 else 0
        geo_traj, _, _ = solveReentry(reentry, 100 + seed, mc_runs=mc_runs, cores=4, \
            drag_models=['constant'], find_apogee=False, density_shape_mc=False)

        entry = geo_traj.nominal['entry']
        for key in ['speed', 'perigee_ht']:
            z_scores.append((entry[key] - truth[key])/geo_traj.formal_sigma['entry'][key])

        if mc_runs:
            mc_ratios.append(geo_traj.mc_sigma['entry']['speed']/geo_traj.formal_sigma['entry']['speed'])

    z_scores = np.array(z_scores)

    # A standard normal has 95% within 2 sigma, and the RMS is 1
    assert np.mean(np.abs(z_scores) < 2.5) >= 0.8
    assert 0.4 < np.sqrt(np.mean(z_scores**2)) < 2.0

    for ratio in mc_ratios:
        assert 0.4 < ratio < 2.5



def testDensityAlongTheTrackImprovesTheSpeed():
    """ With a true air density which changes along the track, the solver which models the change recovers
        the speed at the entry interface better than with one profile for the whole track.
    """

    # A strong change of the density along the track, 0.5 dex per 1000 km at all heights
    base = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    atmosphere = base.trackAtmosphere()
    atmosphere.gradient = np.full_like(atmosphere.gradient, 5e-4)
    atmosphere.gradient_list = [5e-4]*len(atmosphere.gradient_list)

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005, atmosphere=atmosphere)
    flat = AtmosphereProfile(*reentry.groundPoint(0.5*(reentry.t_vis_beg + reentry.t_vis_end)))

    traj, _, _ = observeReentry(reentry, 3, 2)
    traj.run()
    truth = geocentricElements(reentry.pos_entry, reentry.vel_entry)

    errors = {}
    for name, atm in [('along_track', atmosphere), ('flat', flat)]:
        geo_traj = GeocentricTrajectory(copy.deepcopy(traj), mc_runs=0, find_apogee=False, atmosphere=atm, \
            drag_models=['constant'], verbose=False).run()
        errors[name] = abs(geo_traj.nominal['entry']['speed'] - truth['speed'])

    assert errors['along_track'] < 0.5*errors['flat']
    assert errors['along_track'] < 0.002



def testFlightPathAngleIsMeasuredFromTheLocalHorizontal():
    """ A velocity along the local geodetic horizontal has a flight path angle of zero, also away from the
        equator, where the radial direction is not the local vertical.
    """

    jd = 2460600.25
    lat, lon = np.radians(45.0), np.radians(30.0)
    pos = np.array(geo2Cartesian(lat, lon, 122000.0, jd))/1000.0

    # Northward along the local horizontal, in the inertial frame of date
    lst = np.radians(jd2LST(jd, np.degrees(lon))[0])
    north = np.array([-np.sin(lat)*np.cos(lst), -np.sin(lat)*np.sin(lst), np.cos(lat)])
    quantities = stateQuantities(pos, 7.5*north, jd)

    assert abs(quantities['entry_angle']) < 1e-3



def testCaptureCriterionOfGranvik():
    """ The capture criterion of Granvik et al. (2012) is met by a bound orbit within three Hill radii, and
        not by an unbound one or by a bound one whose apogee is beyond three Hill radii.
    """

    jd = 2460600.25
    pos = np.array([6500.0, 0.0, 0.0])
    v_esc = np.sqrt(2*GM_EARTH/6500.0)

    def _quantities(speed):
        return stateQuantities(pos, np.array([0.0, speed, 0.0]), jd)

    # Bound, apogee well inside the Hill sphere
    low = captureCriteria(_quantities(0.95*v_esc), None)
    assert low['met'] and low['within_1_hill'] and (low['energy_entry'] < 0)

    # Bound, but the apogee is beyond three Hill radii
    far = captureCriteria(_quantities(0.99999*v_esc), None)
    assert far['apogee_hill'] > 3
    assert not far['met']

    # Unbound
    unbound = captureCriteria(_quantities(1.01*v_esc), None)
    assert (unbound['energy_entry'] > 0) and (unbound['apogee_distance'] is None) and (not unbound['met'])



def testCommandLinePickleLoadsInAnotherScript(tmp_path):
    """ The pickle which the command line writes loads in another script and makes the same report as the
        one written next to it.
    """

    reentry = GeocentricReentry(10.0, 20.0, 80.0, 3.0, 7.6, 0.005)
    traj, _, _ = observeReentry(reentry, 3, 2)
    traj.run()
    savePickle(traj, str(tmp_path), "test_trajectory.pickle")

    subprocess.run([sys.executable, "-m", "wmpl.Trajectory.GeocentricTrajectory", \
        os.path.join(str(tmp_path), "test_trajectory.pickle"), "--mcruns", "0", "--dragmodels", "constant", \
        "--noapogee", "-o", str(tmp_path)], check=True, stdout=subprocess.DEVNULL)

    pickle_paths = glob.glob(os.path.join(str(tmp_path), "*_geocentric_trajectory.pickle"))
    report_paths = glob.glob(os.path.join(str(tmp_path), "*_geocentric_report.txt"))
    assert (len(pickle_paths) == 1) and (len(report_paths) == 1)

    loaded = loadPickle(*os.path.split(pickle_paths[0]))
    assert type(loaded).__module__ == "wmpl.Trajectory.GeocentricTrajectory"
    assert loaded.reportText() == open(report_paths[0]).read()
