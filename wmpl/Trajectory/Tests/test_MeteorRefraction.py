""" Tests of the correction of the lines of sight for the refraction of a meteor at its distance.

RMS removes the refraction of a star from every pick, but the light of a meteor crosses only the air below it
and is bent less, so its lines of sight come out too low: about 30 m at 15 deg elevation and 70 m at 10 deg.
meteor_refraction raises them to the meteor's refraction, at the distances of the first line of the least
squares line-of-sight fit.

The tests check the fraction of a star's refraction against RMS's for targets high above the horizon, and that
the solver recovers a noise-free meteor whose lines of sight had a star's refraction removed. The correction
must be applied once, also when the observations are rebuilt after the timing fit, and follow what the ECSV
file of each station says was removed (CroatianMeteorNetwork/RMS#1239), which the reader keeps.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_MeteorRefraction.py -v
"""

from __future__ import print_function, division, absolute_import

from collections import OrderedDict

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Trajectory import Trajectory, meteorRefraction
from wmpl.Trajectory.Tests.SyntheticTrajectory import STRAIGHT_JDT_REF, STRAIGHT_STATIONS, stationAzimAlt, \
    straightMeteorPoints
from wmpl.Utils.Math import angleBetweenVectors
from wmpl.Utils.TrajConversions import geo2Cartesian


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



def _solve(meteor_refraction, clock_offsets, refraction=None):
    """ Solve a noise-free straight meteor whose elevations had a star's refraction removed.

    Arguments:
        meteor_refraction: [bool] Correct for the refraction of the meteor.
        clock_offsets: [dict] Seconds by which the clock of the station is ahead, per station ID.

    Keyword arguments:
        refraction: [dict] What the file of a station says was removed (ObservedPoints.refraction), per
            station ID: its scale if a star's refraction, or nothing. None by default, for a star's at the
            air density of every station's height.

    Return:
        (traj, points, radiant_eci, elevations): solved trajectory, true ECI points, true radiant, and the true
            elevations per station ID.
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

        # Take a star's refraction out of the meteor's, as the file says: the elevations which the correction
        #   raises back
        info = (refraction or {}).get(station_id)
        measured = np.copy(elev)
        if (info is None) or info['corrected']:
            for _ in range(5):
                measured = elev - meteorRefraction(measured, dist, ele, scale=(info or {}).get('scale'))

        traj.infillTrajectory(azim, measured, times + clock_offsets.get(station_id, 0.0), np.radians(lat), \
            np.radians(lon), ele, station_id=station_id)
        traj.observations[-1].refraction = info
        elevations[station_id] = elev

    traj.run()

    return traj, points, radiant_eci, elevations



@pytest.mark.parametrize("clock_offsets", [{}, {'B': 0.03}])
def testMeteorIsRecovered(clock_offsets):
    """ Without the correction the true points were up to 8.3 m off the line and the radiant 17.5 arcsec,
        and station D got a spurious 3 ms clock offset. With it the meteor is recovered, and the elevations are
        the true ones: corrected once, also after the observations are rebuilt with B's clock offset (a second
        correction would leave D 277 arcsec high).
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



def testCorrectionFollowsTheFile():
    """ A station whose file says a star's refraction was removed with another scale is corrected with it, and
        one whose file says none was is left as it is: the meteor is recovered and the elevations are the true
        ones. Correcting D as well would leave it up to 277 arcsec high.
    """

    STAR = {'corrected': True, 'target': 'star', 'model': 'bennett'}
    refraction = {'A': dict(STAR, scale=0.80), 'D': {'corrected': False, 'target': None, 'model': None, \
        'scale': None}}

    traj, points, radiant_eci, elevations = _solve(True, {}, refraction=refraction)
    miss = np.linalg.norm(np.cross(points - traj.state_vect_mini, traj.radiant_eci_mini), axis=1)
    assert np.max(miss) < 0.1
    for obs in traj.observations:
        assert np.max(np.abs(obs.elev_data - elevations[obs.station_id])) < np.radians(1.0/3600)



def testECSVHeaderIsRead(tmp_path):
    """ The ECSV reader keeps what the file says was removed (CroatianMeteorNetwork/RMS#1239), and None for a
        file which does not say it. """

    QTable = pytest.importorskip("astropy.table").QTable
    from wmpl.Formats.ECSV import loadECSVs

    meta = {'obs_latitude': 45.0, 'obs_longitude': 15.0, 'obs_elevation': 300.0, 'camera_id': 'XX0001'}
    header = dict(meta, refraction_corrected=True, refraction_target='star', refraction_model='bennett', \
        refraction_scale=0.96)

    paths = []
    for name, file_meta in (('with.ecsv', header), ('without.ecsv', meta)):
        data = QTable(meta=OrderedDict(file_meta))  # written one key per line, as RMS writes it
        data['datetime'] = ["2026-01-31T23:25:00.{:06d}".format(40000*i) for i in range(5)]
        data['azimuth'] = np.linspace(100.0, 110.0, 5)
        data['altitude'] = np.linspace(30.0, 25.0, 5)
        data['x_image'] = np.linspace(300.0, 500.0, 5)
        data['y_image'] = np.linspace(200.0, 300.0, 5)
        data.write(str(tmp_path/name), format='ascii.ecsv', delimiter=',')
        paths.append(str(tmp_path/name))

    _, meteors = loadECSVs(paths, no_prepare=True)
    assert meteors[0].refraction == {'corrected': True, 'target': 'star', 'model': 'bennett', 'scale': 0.96}
    assert meteors[1].refraction is None
