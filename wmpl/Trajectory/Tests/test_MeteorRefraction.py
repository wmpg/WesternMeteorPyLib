""" Tests of the correction of the lines of sight for the refraction of a meteor at its distance.

The astrometry of a star-calibrated camera removes the refraction of a star from every pick, by a
refraction model as RMS does or because a plate fitted to the stars absorbs it, but the light of a meteor
crosses only the air below it and is bent less, so its lines of sight come out too low: about 30 m at 15 deg
elevation and 70 m at 10 deg. meteor_refraction raises them to the meteor's refraction, at the distances of
the first line of the least squares line-of-sight fit.

The tests check the fraction of a star's refraction against RMS's for targets high above the horizon and
against an exact ray trace, and that the solver recovers a noise-free meteor whose lines of sight had a star's
refraction removed. The correction is on by default, also in the correlator, and must be applied once to
every station, also when the observations are rebuilt after the timing fit or a saved trajectory is solved
again, with the scale the ECSV file gives (CroatianMeteorNetwork/RMS#1239).

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MeteorRefraction.py -v
"""

from __future__ import print_function, division, absolute_import

from collections import OrderedDict

import numpy as np
import pytest
import scipy.integrate

import matplotlib
matplotlib.use('Agg')

from wmpl.Formats.EvUWO import solveTrajectoryEv
from wmpl.Formats.Pickle import dumpAsEvFiles, solveTrajectoryPickle
from wmpl.Trajectory.CorrelateEngine import TrajectoryConstraints, TrajectoryCorrelator
from wmpl.Trajectory.Trajectory import Trajectory, meteorRefraction
from wmpl.Trajectory.Tests.SyntheticTrajectory import STRAIGHT_JDT_REF, STRAIGHT_STATIONS, stationAzimAlt, \
    straightMeteorPoints
from wmpl.Utils.Math import angleBetweenVectors
from wmpl.Utils.Pickling import savePickle
from wmpl.Utils.Tests.OptionalModules import requires_astropy
from wmpl.Utils.TrajConversions import altAz2RADec_vect, geo2Cartesian


# A station far from the meteor, which sees it at 3-16 deg elevation
FAR_STATION = ('D', -45.40, 171.00, 300.0)



def testFractionOfAStarRefraction():
    """ Seen at 80 deg from sea level, a target gets the fraction of a star's refraction which RMS's
        refractionTargetFraction gives in the same ISA atmosphere: 0.92 at 100 km, 0.72 at 30 km and 0.38 at
        10 km. A star is not corrected.
    """

    # Bennett's formula of the star's refraction, at 80 deg the apparent elevation is the true one to 0.002%
    elev = np.radians(80.0)
    star = np.radians(1.0/np.tan(np.radians(80.0 + 7.31/(80.0 + 4.4)))/60)

    for height, fraction in ((100e3, 0.92), (30e3, 0.72), (10e3, 0.38)):
        correction = meteorRefraction(np.array([elev]), np.array([height/np.sin(elev)]), 0.0)[0]
        assert abs(1 - correction/star - fraction) < 0.01

    assert meteorRefraction(np.radians([10.0]), np.array([np.inf]), 0.0)[0] == 0.0



def _isaRefractivity(ht):
    """ Refractivity of the ISA atmosphere relative to sea level, as the air density (troposphere, isothermal
        above 11 km).

    Arguments:
        ht: [float] Height above sea level (m).

    Return:
        [float] Refractivity relative to sea level.
    """

    if ht < 11e3:
        return (1 - 2.25577e-5*ht)**4.25588

    return (1 - 2.25577e-5*11e3)**4.25588*np.exp(-(ht - 11e3)/6341.62)



def _rayTrace(elev_app, ht, ele):
    """ Trace a ray exactly through the ISA atmosphere over a spherical Earth, by the invariant n r cos(elev)
        of a spherically layered medium (Bouguer).

    Arguments:
        elev_app: [float] Elevation the light arrives from at the station (radians).
        ht: [float] Height of the point on the ray (m).
        ele: [float] Height of the station above sea level (m).

    Return:
        (elev, dist, star):
            - elev: [float] Elevation of the straight line to the point at height ht (radians).
            - dist: [float] Distance to that point (m).
            - star: [float] Refraction of a star at elev_app (radians).
    """

    r_earth = 6371e3
    n_sea = 2.7775e-4
    r0 = r_earth + ele
    invariant = (1 + n_sea*_isaRefractivity(ele))*r0*np.cos(elev_app)

    # Polar angle swept by the ray up to a radius
    def sweep(r_top):
        integrand = lambda r: invariant/(r*np.sqrt(((1 + n_sea*_isaRefractivity(r - r_earth))*r)**2 \
            - invariant**2))
        points = [r_earth + 11e3] if (r0 < r_earth + 11e3 < r_top) else None
        return scipy.integrate.quad(integrand, r0, r_top, points=points, limit=500, epsabs=1e-14, \
            epsrel=1e-12)[0]

    # Take the straight line to the point at height ht
    angle = sweep(r_earth + ht)
    dx, dy = (r_earth + ht)*np.sin(angle), (r_earth + ht)*np.cos(angle) - r0

    # Take the direction of the ray above the air, in the frame of the station
    r_top = r_earth + 300e3
    star = elev_app - (np.arccos(invariant/r_top) - sweep(r_top))

    return np.arctan2(dy, dx), np.hypot(dx, dy), star



@pytest.mark.parametrize("elev_deg, max_error, min_size", [(5.0, 4.0, 200.0), (10.0, 0.5, 60.0), \
    (20.0, 0.05, 15.0), (45.0, 0.01, 3.0)])
def testFractionAgreesWithARayTrace(elev_deg, max_error, min_size):
    """ The fraction of a star's refraction is integrated to first order, along the straight line of sight.
        Against an exact ray trace through the same ISA atmosphere, the correction leaves a meteor at 100 km
        within 3.2 m at 5 deg elevation, 0.34 m at 10 deg, 0.03 m at 20 deg and 0.001 m at 45 deg, where it
        is 219, 67, 18 and 3.2 m.
    """

    ele = 300.0
    elev_app = np.radians(elev_deg)
    elev_true, dist, star = _rayTrace(elev_app, 100e3, ele)

    # The fraction of the star's refraction which the meteor gets
    fraction = (elev_app - elev_true)/star

    # Take the fraction meteorRefraction gives, from the elevation which had Bennett's refraction removed
    bennett = np.radians(1.0/np.tan(np.radians(elev_deg + 7.31/(elev_deg + 4.4)))/60)
    correction = meteorRefraction(np.array([elev_app - bennett]), np.array([dist]), ele, scale=1.0)[0]
    fraction_pr = 1 - correction/bennett

    # Compare the meteor's position at its distance, and check the size of the correction
    assert abs(fraction_pr - fraction)*star*dist < max_error
    assert (1 - fraction)*star*dist > min_size



def _solve(meteor_refraction, clock_offsets, scales=None):
    """ Solve a noise-free straight meteor whose elevations had a star's refraction removed.

    Arguments:
        meteor_refraction: [bool] Correct for the refraction of the meteor.
        clock_offsets: [dict] Seconds by which the clock of the station is ahead, per station ID.

    Keyword arguments:
        scales: [dict] Scale of Bennett's formula which the file of a station gives
            (ObservedPoints.refraction_scale), per station ID. A star's refraction is removed with it, or with
            the one of the air density at the station's height if it is not given. None by default.

    Return:
        (traj, points, radiant_eci, elevations):
            - traj: [Trajectory object] Solved trajectory.
            - points: [ndarray] True ECI points of the meteor (m).
            - radiant_eci: [ndarray] True radiant unit vector in ECI.
            - elevations: [dict] True elevations per station ID (radians).
    """

    times, points, _, radiant_eci = straightMeteorPoints()
    traj = Trajectory(STRAIGHT_JDT_REF, meastype=2, max_toffset=1.0, gravity_correction=False, \
        monte_carlo=False, show_plots=False, save_results=False, verbose=False, air_rotation=False, \
        meteor_refraction=meteor_refraction)

    elevations = {}
    jds = STRAIGHT_JDT_REF + times/86400.0
    for station_id, lat, lon, ele in STRAIGHT_STATIONS + [FAR_STATION]:

        azim, elev = stationAzimAlt(points, jds, lat, lon, ele)
        stations = np.array([geo2Cartesian(np.radians(lat), np.radians(lon), ele, jd) for jd in jds])
        dist = np.linalg.norm(points - stations, axis=1)

        # Take a star's refraction out of the meteor's with the scale the file gives, giving the elevations
        #   which the correction raises back
        scale = (scales or {}).get(station_id)
        measured = np.copy(elev)
        for _ in range(5):
            measured = elev - meteorRefraction(measured, dist, ele, scale=scale)

        traj.infillTrajectory(azim, measured, times + clock_offsets.get(station_id, 0.0), np.radians(lat), \
            np.radians(lon), ele, station_id=station_id)
        traj.observations[-1].refraction_scale = scale
        elevations[station_id] = elev

    traj.run()

    return traj, points, radiant_eci, elevations



@pytest.mark.parametrize("clock_offsets", [{}, {'B': 0.03}])
def testMeteorIsRecovered(clock_offsets):
    """ Without the correction the true points were up to 8.3 m off the line and the radiant 17.5 arcsec,
        and station D got a spurious 3 ms clock offset. With it the meteor is recovered, and the elevations
        are the true ones: corrected once, also after the observations are rebuilt with B's clock offset (a
        second correction would leave D 277 arcsec high).
    """

    traj, points, radiant_eci, elevations = _solve(False, clock_offsets)
    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) > 5.0

    traj, points, radiant_eci, elevations = _solve(True, clock_offsets)
    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    assert np.degrees(angleBetweenVectors(traj.radiant_eci_mini, radiant_eci))*3600 < 0.2
    for obs in traj.observations:
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



@pytest.mark.parametrize("legacy", [False, True])
def testFixedEpochRaDecKeepTheNormalizedEpoch(legacy):
    """ R.A./Dec. given at a fixed epoch (no radec_jd) are encoded at the trajectory's reference time, which
        moves to the first point when the times are normalized. The corrected measurements must be encoded at
        that time too, or the rebuilt observations after the timing fit are rotated by the Earth's rotation
        over the shift (4.5 arcsec for 0.3 s here). With them, the meteor is recovered, also for observations
        saved before radec_jd existed.
    """

    times, points, _, radiant_eci = straightMeteorPoints()
    shift = 0.3
    jdt_ref = STRAIGHT_JDT_REF - shift/86400.0
    traj = Trajectory(jdt_ref, meastype=1, max_toffset=1.0, gravity_correction=False, monte_carlo=False, \
        show_plots=False, save_results=False, verbose=False, air_rotation=False, meteor_refraction=True)

    jds = STRAIGHT_JDT_REF + times/86400.0
    for station_id, lat, lon, ele in STRAIGHT_STATIONS + [FAR_STATION]:

        azim, elev = stationAzimAlt(points, jds, lat, lon, ele)
        stations = np.array([geo2Cartesian(np.radians(lat), np.radians(lon), ele, jd) for jd in jds])
        dist = np.linalg.norm(points - stations, axis=1)

        # Take a star's refraction out of the meteor's
        measured = np.copy(elev)
        for _ in range(5):
            measured = elev - meteorRefraction(measured, dist, ele)

        # Give the R.A./Dec. at the fixed epoch of the trajectory, with the times starting after it
        ra, dec = altAz2RADec_vect(azim, measured, jdt_ref, np.radians(lat), np.radians(lon))
        traj.infillTrajectory(ra, dec, times + shift, np.radians(lat), np.radians(lon), ele, \
            station_id=station_id)

        # Remove the epochs, as observations saved by an older version of WMPL did not have them
        if legacy:
            del traj.observations[-1].radec_jd

    traj.run()

    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.5
    assert np.degrees(angleBetweenVectors(traj.radiant_eci_mini, radiant_eci))*3600 < 0.5



def testCorrectionTakesTheScaleOfTheFile():
    """ A station whose file gives another scale of Bennett's formula is corrected with it, and the others
        with the scale of their height. The meteor is recovered and the elevations are the true ones.
    """

    traj, points, radiant_eci, elevations = _solve(True, {}, scales={'A': 0.80})
    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    for obs in traj.observations:
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



def testSavedTrajectoryIsNotCorrectedAgain():
    """ A saved trajectory solved again with the correction, as solveTrajectoryPickle does, keeps the
        measurements it already corrected: the elevations stay the true ones and the meteor is recovered.
    """

    traj_saved, points, radiant_eci, elevations = _solve(True, {})

    # Rebuild the trajectory from the saved observations
    traj = Trajectory(STRAIGHT_JDT_REF, meastype=2, max_toffset=1.0, gravity_correction=False, \
        monte_carlo=False, show_plots=False, save_results=False, verbose=False, air_rotation=False, \
        meteor_refraction=True)
    for obs in traj_saved.observations:
        traj.infillWithObs(obs, meastype=2)

    traj.run()

    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    for obs in traj.observations:
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



def _resolvePickle(traj_saved, tmp_path, name, remove_state=False):
    """ Save a solved trajectory as a pickle and solve it again with the pickle tool, by default with the
        correction.

    Arguments:
        traj_saved: [Trajectory object] Solved trajectory to save.
        tmp_path: [Path] Directory to save the pickle into.
        name: [str] Name of the pickle file.

    Keyword arguments:
        remove_state: [bool] Remove the per-observation state of the correction, as in a pickle of an older
            version of WMPL. False by default.

    Return:
        [Trajectory object] Trajectory solved again from the pickle.
    """

    # Remove the state, as an older version of WMPL did not have it
    if remove_state:
        for obs in traj_saved.observations:
            del obs.meteor_refraction_applied

    savePickle(traj_saved, str(tmp_path), name)

    return solveTrajectoryPickle(str(tmp_path), name, monte_carlo=False, show_plots=False, \
        save_results=False, verbose=False, gravity_correction=False, air_rotation=False)



@pytest.mark.parametrize("corrected_before, remove_state", [(True, False), (False, False), (False, True)])
def testPickleSolvedAgainIsCorrectedOnce(tmp_path, corrected_before, remove_state):
    """ The pickle tool corrects by default. A pickle solved with the correction is not corrected again, and
        one solved without it or saved by an older version of WMPL without the per-observation state is
        corrected. Either way the meteor is recovered and the elevations are the true ones.
    """

    traj_saved, points, radiant_eci, elevations = _solve(corrected_before, {})
    traj = _resolvePickle(traj_saved, tmp_path, 'saved.pickle', remove_state=remove_state)

    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    assert np.degrees(angleBetweenVectors(traj.radiant_eci_mini, radiant_eci))*3600 < 0.2
    for obs in traj.observations:
        assert obs.meteor_refraction_applied
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



@pytest.mark.parametrize("scales", [None, {FAR_STATION[0]: 0.80}])
def testEvFilesOfACorrectedTrajectoryAreCorrectedOnce(tmp_path, scales):
    """ The ev files dumped from a corrected trajectory hold the elevations which the solver, correcting them
        with the scale of the station's height as for every ev file, turns into the corrected ones, also if
        the file of the station gave another scale. Solving them again corrects them once, to the same
        elevations, and recovers the meteor.
    """

    traj_saved, points, radiant_eci, _ = _solve(True, {}, scales=scales)
    savePickle(traj_saved, str(tmp_path), 'saved.pickle')
    dumpAsEvFiles(str(tmp_path), 'saved.pickle')

    paths = sorted(str(path) for path in tmp_path.iterdir() if path.name.startswith('ev_'))
    traj = solveTrajectoryEv(paths, max_toffset=1.0, gravity_correction=False, air_rotation=False, \
        monte_carlo=False, show_plots=False, save_results=False, verbose=False)

    # The ev files keep the times to the millisecond and the angles to 1e-5 deg
    assert np.degrees(angleBetweenVectors(traj.radiant_eci_mini, radiant_eci))*3600 < 1.0
    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 2.0

    # The elevations are corrected as they were before they were dumped, to the distances of a line fitted
    #   to the rounded measurements
    for obs, obs_saved in zip(traj.observations, traj_saved.observations):
        assert np.max(np.abs(obs.elev_data - obs_saved.elev_data)) < np.radians(0.5/3600)



def testStationAddedLaterIsCorrected():
    """ A station added to a solved trajectory, as the correlator adds new observations, is corrected when
        the trajectory is solved again, and the stations corrected before are not corrected again.
    """

    times, points, _, radiant_eci = straightMeteorPoints()
    traj = Trajectory(STRAIGHT_JDT_REF, meastype=2, max_toffset=1.0, gravity_correction=False, \
        monte_carlo=False, show_plots=False, save_results=False, verbose=False, air_rotation=False, \
        meteor_refraction=True)

    elevations = {}
    jds = STRAIGHT_JDT_REF + times/86400.0
    for station_id, lat, lon, ele in STRAIGHT_STATIONS + [FAR_STATION]:

        # Solve without the far station first
        if station_id == FAR_STATION[0]:
            traj.run()

        azim, elev = stationAzimAlt(points, jds, lat, lon, ele)
        stations = np.array([geo2Cartesian(np.radians(lat), np.radians(lon), ele, jd) for jd in jds])
        dist = np.linalg.norm(points - stations, axis=1)

        # Take a star's refraction out of the meteor's
        measured = np.copy(elev)
        for _ in range(5):
            measured = elev - meteorRefraction(measured, dist, ele)

        traj.infillTrajectory(azim, measured, times, np.radians(lat), np.radians(lon), ele, \
            station_id=station_id)
        elevations[station_id] = elev

    traj.run()

    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    for obs in traj.observations:
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



def testTrajectorySavedBeforeTheOptionCorrects():
    """ A trajectory saved before the option existed, without the attribute, corrects as the default does. """

    traj = Trajectory(STRAIGHT_JDT_REF)
    del traj.meteor_refraction

    assert traj.lineOfSightMethod()[1]['refraction'] == traj.correctMeteorRefraction



def testReportSaysWhenCorrected(tmp_path):
    """ The report says the measurements were raised only if they were. """

    traj, _, _, _ = _solve(False, {})
    report = traj.saveReport(str(tmp_path), 'none', verbose=False, save_results=False)
    assert "Measurements raised" not in report

    traj, _, _, _ = _solve(True, {})
    report = traj.saveReport(str(tmp_path), 'all', verbose=False, save_results=False)
    assert "Measurements raised" in report



def testCorrelatorCorrects():
    """ The trajectories of the GMN correlator are corrected too, by the default of the solver. """

    tc = TrajectoryCorrelator(None, TrajectoryConstraints(), 0.4)
    traj = tc.initTrajectory(STRAIGHT_JDT_REF, 10)

    assert traj.meteor_refraction is True



@requires_astropy
def testECSVHeaderIsRead(tmp_path):
    """ The ECSV reader keeps the scale of Bennett's formula with which RMS removed the refraction of a star
        (CroatianMeteorNetwork/RMS#1239), takes a YAML null as not given, gives None for a file which does not
        say it, and saveECSV writes it back.
    """

    from astropy.table import QTable
    from wmpl.Formats.ECSV import loadECSVs, saveECSV

    meta = {'obs_latitude': 45.0, 'obs_longitude': 15.0, 'obs_elevation': 300.0, 'camera_id': 'XX0001'}
    header = dict(meta, refraction_corrected=True, refraction_target='star', refraction_model='bennett', \
        refraction_scale=0.96)
    header_null = dict(meta, refraction_corrected=False, refraction_scale=None)

    paths = []
    for name, file_meta in (('with.ecsv', header), ('without.ecsv', meta), ('null.ecsv', header_null)):

        # Write the header one key per line, as RMS writes it
        data = QTable(meta=OrderedDict(file_meta))
        data['datetime'] = ["2026-01-31T23:25:00.{:06d}".format(40000*i) for i in range(5)]
        data['azimuth'] = np.linspace(100.0, 110.0, 5)
        data['altitude'] = np.linspace(30.0, 25.0, 5)
        data['x_image'] = np.linspace(300.0, 500.0, 5)
        data['y_image'] = np.linspace(200.0, 300.0, 5)
        data.write(str(tmp_path/name), format='ascii.ecsv', delimiter=',')
        paths.append(str(tmp_path/name))

    _, meteors = loadECSVs(paths, no_prepare=True)
    assert [meteor.refraction_scale for meteor in meteors] == [0.96, None, None]

    # Keep the scale when the observations are saved again
    for meteor in meteors:
        meteor.x_data = np.linspace(300.0, 500.0, 5)
        meteor.y_data = np.linspace(200.0, 300.0, 5)
    out_dir = tmp_path/'saved'
    out_dir.mkdir()
    saveECSV(str(out_dir), meteors)
    saved_paths = sorted(str(path) for path in out_dir.iterdir())
    _, saved = loadECSVs(saved_paths, no_prepare=True)
    assert sorted(str(meteor.refraction_scale) for meteor in saved) == ['0.96', 'None', 'None']

    # Read the saved flag with astropy as a YAML boolean
    flags = [QTable.read(path, format='ascii.ecsv').meta.get('refraction_corrected') for path in saved_paths]
    assert [flag for flag in flags if flag is not None] == [True]
