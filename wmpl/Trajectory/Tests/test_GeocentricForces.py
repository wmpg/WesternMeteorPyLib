""" Tests of the forces on objects near the Earth and of their propagation with REBOUND in the Earth-centred
    frame.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricForces.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest
import scipy.integrate

from wmpl.Rebound.GeocentricRebound import GeocentricPropagator
from wmpl.Trajectory.GeocentricForces import GM_EARTH, J2_EARTH, R_EQ_EARTH, AtmosphereProfile, \
    geodeticHeight, geodeticHeightScalar, perturbingAccelerationScalar, totalAcceleration
from wmpl.Trajectory.GeocentricTrajectory import geocentricElements
from wmpl.Utils.TrajConversions import cartesian2Geo, geo2Cartesian


# Julian date of the tests
JD_TEST = 2460600.25



@pytest.fixture(scope="module")
def atmosphere():
    """ Air density profile of the tests.

    Return:
        [AtmosphereProfile] The profile.
    """

    return AtmosphereProfile(np.radians(45.0), np.radians(15.0), JD_TEST)



def reentryState(speed=7.6, gamma=1.0):
    """ State of an object at the entry interface above the equator.

    Keyword arguments:
        speed: [float] Inertial speed (km/s). 7.6 by default.
        gamma: [float] Angle below the horizontal (deg). 1 by default.

    Return:
        (pos, vel): [ndarray] Position (km) and velocity (km/s).
    """

    gamma = np.radians(gamma)
    pos = np.array([R_EQ_EARTH + 122.0, 0.0, 0.0])
    vel = speed*np.array([-np.sin(gamma), np.cos(gamma)*np.cos(0.5), np.cos(gamma)*np.sin(0.5)])

    return pos, vel



def testGeodeticHeightMatchesTheWMPLConversion():
    """ The height above the ellipsoid agrees with the one of the WMPL conversions, without the geoid. """

    for lat, ht in [(0.0, 100.0), (45.0, 80.0), (-60.0, 400.0), (89.0, 120.0)]:
        pos = np.array(geo2Cartesian(np.radians(lat), np.radians(30.0), 1000.0*ht, JD_TEST))/1000.0
        ht_wmpl = cartesian2Geo(JD_TEST, *(1000.0*pos))[2]/1000.0

        # The WMPL conversions give the height above the geoid, which is within 0.11 km of the ellipsoid
        assert abs(geodeticHeight(pos) - ht_wmpl) < 0.15
        assert abs(geodeticHeightScalar(*pos) - geodeticHeight(pos)) < 1e-9



def testScalarAccelerationMatchesTheVectorOne(atmosphere):
    """ The fast scalar acceleration equals the vector one without the central term. """

    pos, vel = reentryState()
    for ht in [122.0, 90.0, 60.0]:
        pos_ht = pos*(R_EQ_EARTH + ht)/np.linalg.norm(pos)
        expected = totalAcceleration(pos_ht, vel, beta=50.0, atmosphere=atmosphere) \
            + GM_EARTH*pos_ht/np.linalg.norm(pos_ht)**3
        scalar = perturbingAccelerationScalar(*pos_ht, *vel, beta=50.0, atmosphere=atmosphere)

        assert np.allclose(scalar, expected, rtol=1e-9, atol=1e-15)



def testReboundAgreesWithAnIndependentIntegration(atmosphere):
    """ The REBOUND propagation of a re-entry with drag agrees with an independent DOP853 integration of the
        same forces to better than 1 m over 5 minutes.
    """

    pos, vel = reentryState()
    times = np.linspace(-60.0, 240.0, 301)

    prop_pos, _ = GeocentricPropagator(atmosphere=atmosphere, beta=100.0).statesAtTimes(pos, vel, 0.0, times)

    def _derivative(t, y):
        return np.concatenate([y[3:], totalAcceleration(y[:3], y[3:], beta=100.0, atmosphere=atmosphere)])

    forward = scipy.integrate.solve_ivp(_derivative, (0.0, 240.0), np.concatenate([pos, vel]), \
        method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    backward = scipy.integrate.solve_ivp(_derivative, (0.0, -60.0), np.concatenate([pos, vel]), \
        method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)

    ref_pos = np.array([backward.sol(t)[:3] if t < 0 else forward.sol(t)[:3] for t in times])

    assert np.max(np.linalg.norm(prop_pos - ref_pos, axis=1)) < 1e-3



def testEnergyAndAngularMomentumAreConservedWithoutDrag():
    """ Without drag and oblateness the energy and the angular momentum of an orbit are conserved, and with J2
        the angular momentum about the axis of the Earth is.
    """

    pos = np.array([7000.0, 0.0, 0.0])
    vel = np.array([0.0, 6.0, 4.0])
    times = np.linspace(0.0, 6000.0, 7)

    prop = GeocentricPropagator()
    prop.additionalAcceleration = lambda t, p, v: (0.0, 0.0, 0.0)
    prop_pos, prop_vel = prop.statesAtTimes(pos, vel, 0.0, times, step=1000.0)

    energy = 0.5*np.sum(prop_vel**2, axis=1) - GM_EARTH/np.linalg.norm(prop_pos, axis=1)
    ang_mom = np.cross(prop_pos, prop_vel)
    assert np.max(np.abs(energy - energy[0])) < 1e-9*abs(energy[0])
    assert np.max(np.linalg.norm(ang_mom - ang_mom[0], axis=1)) < 1e-9*np.linalg.norm(ang_mom[0])

    prop_pos, prop_vel = GeocentricPropagator(j4=False).statesAtTimes(pos, vel, 0.0, times, step=1000.0)
    h_z = np.cross(prop_pos, prop_vel)[:, 2]
    assert np.max(np.abs(h_z - h_z[0])) < 1e-9*abs(h_z[0])



def testJ2PrecessionOfTheNodeMatchesTheAnalyticRate():
    """ The node of a low orbit drifts at the secular rate of the J2 term, within 2%. """

    a, e, incl = 7000.0, 0.001, np.radians(50.0)
    pos = np.array([a*(1 - e), 0.0, 0.0])
    v_peri = np.sqrt(GM_EARTH*(1 + e)/(a*(1 - e)))
    vel = v_peri*np.array([0.0, np.cos(incl), np.sin(incl)])

    duration = 86400.0
    prop_pos, prop_vel = GeocentricPropagator(j4=False).statesAtTimes(pos, vel, 0.0, \
        np.array([0.0, duration]), step=3600.0)
    node_drift = geocentricElements(prop_pos[1], prop_vel[1])['node'] \
        - geocentricElements(prop_pos[0], prop_vel[0])['node']
    node_drift = (node_drift + 180.0)%360.0 - 180.0

    n_motion = np.sqrt(GM_EARTH/a**3)
    p = a*(1 - e**2)
    expected = np.degrees(-1.5*n_motion*J2_EARTH*(R_EQ_EARTH/p)**2*np.cos(incl)*duration)

    assert abs(node_drift - expected) < 0.02*abs(expected)



def testHeightCrossingIsFoundBackward(atmosphere):
    """ Propagating backward from below the entry interface finds the crossing of 122 km. """

    pos, vel = reentryState()
    prop = GeocentricPropagator(atmosphere=atmosphere, beta=100.0)
    t_cross, pos_low, vel_low = prop.heightCrossing(pos, vel, 0.0, 100.0, 600.0)

    crossing = prop.heightCrossing(pos_low, vel_low, t_cross, 122.0, t_cross - 600.0)

    assert crossing is not None
    assert abs(geodeticHeight(crossing[1]) - 122.0) < 1e-6
    assert abs(crossing[0]) < 0.05



def testElementsOfACircularOrbit():
    """ The elements of a circular orbit have the expected radius, period and heights. """

    radius = R_EQ_EARTH + 400.0
    pos = np.array([radius, 0.0, 0.0])
    vel = np.array([0.0, 1.0, 0.0])*np.sqrt(GM_EARTH/radius)

    elem = geocentricElements(pos, vel)

    assert abs(elem['a'] - radius) < 1e-6
    assert elem['e'] < 1e-9
    assert abs(elem['i']) < 1e-9
    assert abs(elem['period'] - 2*np.pi*np.sqrt(radius**3/GM_EARTH)/60.0) < 1e-9
    assert abs(elem['perigee_ht'] - 400.0) < 1e-6
    assert abs(elem['apogee_ht'] - 400.0) < 1e-6
