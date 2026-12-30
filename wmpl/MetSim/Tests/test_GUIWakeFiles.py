""" Tests of the loading of the mirfit wake files.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIWakeFiles.py -v
"""

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np

from wmpl.MetSim.GUI import loadWakeFile, wakeFrameTime
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.TrajConversions import cartesian2Geo, eci2RaDec, geo2Cartesian, raDec2AltAz


# Reference time, and the coordinates of the site (radians, m) and of the beginning of the meteor
JD_REF = 2459000.75
SITE = (np.radians(43.19), np.radians(-81.31), 324.0)
BEGINNING = (np.radians(43.6), np.radians(-81.1), 100000.0)

# Speed of the meteor (m/s)
SPEED = 20000.0



def makeTrajectory():
    """ Make a trajectory of a meteor which flies along a straight line, observed from one site.

    Return:
        (traj, meteorPosition, direction):
            - traj: [object] Trajectory with the attributes used to load the wake.
            - meteorPosition: [function] ECI coordinates of the meteor (m) at a time (s).
            - direction: [function] Azimuth and elevation (radians) of ECI coordinates at a time.
    """

    # Point the radiant 40 deg from the zenith
    beginning = np.array(geo2Cartesian(*BEGINNING, JD_REF))
    side = vectNorm(np.cross(beginning, [0.0, 0.0, 1.0]))
    radiant = np.cos(np.radians(40.0))*vectNorm(beginning) + np.sin(np.radians(40.0))*side

    def meteorPosition(time):
        return beginning - SPEED*time*radiant

    def direction(position, time):

        # The site moves with the rotation of the Earth
        jd = JD_REF + time/86400
        ra, dec = eci2RaDec(position - np.array(geo2Cartesian(*SITE, jd)))

        return raDec2AltAz(ra, dec, jd, SITE[0], SITE[1])

    # Observe the meteor every 0.04 s
    time_data = np.arange(0, 0.8, 0.04)
    azim_data, elev_data = np.array([direction(meteorPosition(time), time) for time in time_data]).T

    obs = SimpleNamespace(station_id='1', lat=SITE[0], lon=SITE[1], ele=SITE[2], time_data=time_data, \
        azim_data=azim_data, elev_data=elev_data)
    traj = SimpleNamespace(observations=[obs], jdt_ref=JD_REF, state_vect_mini=beginning, \
        radiant_eci_mini=radiant)

    return traj, meteorPosition, direction



def testFrameTime():
    """ Check that the time of a frame between two points of the trajectory is found. """

    traj, meteorPosition, direction = makeTrajectory()

    for time in (0.0, 0.05, 0.31, 0.75):
        azim, elev = direction(meteorPosition(time), time)
        assert np.isclose(wakeFrameTime(traj.observations[0], azim, elev), time, atol=0.001)



def testFrameTimeOutsideThePoints():
    """ Check that the time is also found before the first point, after the last one, in a gap between the
        points and next to a repeated point.
    """

    traj, meteorPosition, direction = makeTrajectory()
    obs = traj.observations[0]

    # Leave a gap of 0.4 s, and repeat a point
    used = np.r_[np.arange(5), 4, np.arange(14, 20)]
    for name in ('time_data', 'azim_data', 'elev_data'):
        setattr(obs, name, getattr(obs, name)[used])

    for time in (-0.1, -0.02, 0.17, 0.3, 0.5, 0.8, 0.96):
        azim, elev = direction(meteorPosition(time), time)
        assert np.isclose(wakeFrameTime(obs, azim, elev), time, atol=0.01)



def testHeightsAtTheTimeOfTheFrame(tmp_path):
    """ Check that the heights and the lengths of the wake are computed at the time of the frame. With the
        reference time of the trajectory, the rotation of the Earth would move them by tens of meters.
    """

    traj, meteorPosition, direction = makeTrajectory()

    time = 0.71
    leading = meteorPosition(time)
    n_points = np.arange(-5, 21)
    positions = [leading + 10.0*n*traj.radiant_eci_mini for n in n_points]

    # Write the wake every 10 m from 50 m in front of the leading fragment to 200 m behind it
    file_path = tmp_path/'wid_01_071.txt'
    with open(str(file_path), 'w') as f:
        f.write("# n    th       phi      R          H       L'      L      B     A  r    b     c\n")
        for n, position in zip(n_points, positions):
            azim, elev = direction(position, time)
            f.write("{:d} {:.7f} {:.7f} 0 0 0 0 100 10 0 1 1\n".format(-n, 90 - np.degrees(elev), \
                90 - np.degrees(azim)))

    container = loadWakeFile(traj, str(file_path))
    heights = [cartesian2Geo(JD_REF + time/86400, *position)[2] for position in positions]

    assert np.allclose([point.ht for point in container.points], heights, atol=2.0)
    assert np.allclose([point.leading_frag_length for point in container.points], -10.0*n_points, atol=0.5)

    # The wake is the same if the site is called as in a trajectory with other cameras
    traj.observations[0].station_id = "01T'-Mirfit"
    renamed = loadWakeFile(traj, str(file_path))
    assert [point.ht for point in renamed.points] == [point.ht for point in container.points]

    # A file of a site which is not in the trajectory is not used
    traj.observations[0].station_id = '02T'
    assert loadWakeFile(traj, str(file_path)) is None
