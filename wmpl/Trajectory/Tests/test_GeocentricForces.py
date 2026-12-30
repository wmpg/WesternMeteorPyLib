""" Tests of the forces on objects near the Earth and of their propagation with REBOUND in the Earth-centred
    frame.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricForces.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import os
import signal
import sys
import time

import numpy as np
import pytest
import scipy.integrate

from wmpl.Rebound.GeocentricRebound import MIN_STEP, BallisticCoeffModel, GeocentricPropagator, compiledForce
from wmpl.Trajectory.GeocentricForces import GM_EARTH, J2_EARTH, R_EQ_EARTH, AtmosphereProfile, \
    dragAcceleration, dragAccelerationScalar, totalAcceleration
from wmpl.Trajectory.GeocentricTrajectory import geocentricElements
from wmpl.Utils.Math import rotationMatrixZ
from wmpl.Utils.Tests.OptionalModules import requires_rebound
from wmpl.Utils.TrajConversions import geodeticHeight, jd2LST, latLon2UnitECEF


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



def testScalarDragMatchesTheVectorOne(atmosphere):
    """ The fast scalar drag acceleration equals the vector one. """

    pos, vel = reentryState()
    for ht in [122.0, 90.0, 60.0]:
        pos_ht = pos*(R_EQ_EARTH + ht)/np.linalg.norm(pos)
        expected = dragAcceleration(pos_ht, vel, 50.0, atmosphere)
        scalar = dragAccelerationScalar(*pos_ht, *vel, 50.0, atmosphere)

        assert np.allclose(scalar, expected, rtol=1e-9, atol=1e-15)



@requires_rebound
def testReboundAgreesWithAnIndependentIntegration(atmosphere):
    """ The REBOUND propagation of a re-entry with drag agrees with an independent DOP853 integration of the
        same forces to better than 1 m over 5 minutes.
    """

    pos, vel = reentryState()
    times = np.linspace(-60.0, 240.0, 301)

    prop = GeocentricPropagator(atmosphere=atmosphere, ballistic_coeff=0.005)
    prop_pos, _ = prop.statesAtTimes(pos, vel, 0.0, times)

    def _derivative(t, y):
        return np.concatenate([y[3:], totalAcceleration(y[:3], y[3:], ballistic_coeff=0.005, \
            atmosphere=atmosphere)])

    forward = scipy.integrate.solve_ivp(_derivative, (0.0, 240.0), np.concatenate([pos, vel]), \
        method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)
    backward = scipy.integrate.solve_ivp(_derivative, (0.0, -60.0), np.concatenate([pos, vel]), \
        method='DOP853', rtol=1e-12, atol=1e-12, dense_output=True)

    ref_pos = np.array([backward.sol(t)[:3] if t < 0 else forward.sol(t)[:3] for t in times])

    assert np.max(np.linalg.norm(prop_pos - ref_pos, axis=1)) < 1e-3



@requires_rebound
def testEnergyAndAngularMomentumAreConservedWithoutDrag():
    """ Without drag and oblateness the energy and the angular momentum of an orbit are conserved, and with J2
        the angular momentum about the axis of the Earth is.
    """

    pos = np.array([7000.0, 0.0, 0.0])
    vel = np.array([0.0, 6.0, 4.0])
    times = np.linspace(0.0, 6000.0, 7)

    prop = GeocentricPropagator(harmonics=False)
    prop_pos, prop_vel = prop.statesAtTimes(pos, vel, 0.0, times, step=1000.0)

    energy = 0.5*np.sum(prop_vel**2, axis=1) - GM_EARTH/np.linalg.norm(prop_pos, axis=1)
    ang_mom = np.cross(prop_pos, prop_vel)
    assert np.max(np.abs(energy - energy[0])) < 1e-9*abs(energy[0])
    assert np.max(np.linalg.norm(ang_mom - ang_mom[0], axis=1)) < 1e-9*np.linalg.norm(ang_mom[0])

    prop_pos, prop_vel = GeocentricPropagator(j4=False).statesAtTimes(pos, vel, 0.0, times, step=1000.0)
    h_z = np.cross(prop_pos, prop_vel)[:, 2]
    assert np.max(np.abs(h_z - h_z[0])) < 1e-9*abs(h_z[0])



@requires_rebound
@pytest.mark.skipif(sys.platform == 'win32', reason="SIGINT cannot be sent to the own process on Windows")
def testCtrlCRaisesKeyboardInterruptAfterAPropagation():
    """ REBOUND installs its own SIGINT handler during an integration, so check that CTRL-C still raises
        KeyboardInterrupt after a propagation.
    """

    GeocentricPropagator(harmonics=False).statesAtTimes(np.array([7000.0, 0.0, 0.0]), \
        np.array([0.0, 6.0, 4.0]), 0.0, np.linspace(0.0, 600.0, 3), step=100.0)

    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(2.0)



@requires_rebound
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



@requires_rebound
def testHeightCrossingIsFoundBackward(atmosphere):
    """ Propagating backward from below the entry interface finds the crossing of 122 km. """

    pos, vel = reentryState()
    prop = GeocentricPropagator(atmosphere=atmosphere, ballistic_coeff=0.005)
    t_cross, pos_low, vel_low = prop.heightCrossing(pos, vel, 0.0, 100.0, 600.0)

    crossing = prop.heightCrossing(pos_low, vel_low, t_cross, 122.0, t_cross - 600.0)

    assert crossing is not None
    assert abs(geodeticHeight(crossing[1]) - 122.0) < 1e-6
    assert abs(crossing[0]) < 0.05



@requires_rebound
def testMinimumStepOfIAS15():
    """ Both versions of REBOUND limit the step of a stiff propagation. """

    pos, vel = reentryState()
    sim, _extras = GeocentricPropagator().buildSimulation(pos, vel, 0.0)
    integrator = sim.ri_ias15 if hasattr(sim, 'ri_ias15') else sim.integrator
    assert integrator.min_dt == MIN_STEP



@requires_rebound
def testSteepReturnToTheAtmosphere(atmosphere):
    """ Stop a steep backward path just below the entry interface before the drag grows large. """

    prop = GeocentricPropagator(atmosphere=atmosphere, ballistic_coeff=0.001)
    pos = np.array([R_EQ_EARTH + 122.4, 0.0, 0.0])
    vel = np.array([10.0, 3.0, 0.0])

    def _stop(t, pos, vel):
        if geodeticHeight(pos) < 122.0:
            return 'atmosphere'

    # A full orbital step would take the object down to about 60 km
    times, positions, _, reason = prop.propagateBackward(pos, vel, 0.0, -10.0, _stop)
    assert reason == 'atmosphere'
    assert 119.0 < geodeticHeight(positions[-1]) < 122.0
    assert len(times) == 2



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



@pytest.fixture(scope="module")
def trackAtmosphere():
    """ Air density profile which changes along a track from (40, 10) to (44, 18) deg.

    Return:
        [AtmosphereProfile] The profile.
    """

    track = ((np.radians(40.0), np.radians(10.0), JD_TEST), (np.radians(44.0), np.radians(18.0), \
        JD_TEST + 100.0/86400))

    return AtmosphereProfile(np.radians(42.0), np.radians(14.0), JD_TEST + 50.0/86400, track=track)



def testAlongTrackDistanceOfTheGroundPoints(trackAtmosphere):
    """ The distance along the track is zero at its middle, grows towards its end, and the scalar and vector
        versions agree, also for an ECI position at another time.
    """

    atm = trackAtmosphere

    def _eci(lat, lon, dt):
        pos_ecef = 6371.0*latLon2UnitECEF(np.radians(lat), np.radians(lon))
        _, gst = jd2LST(atm.jd + dt/86400.0, 0)
        return rotationMatrixZ(np.radians(gst)).T.dot(pos_ecef)

    for dt in [0.0, 300.0]:
        dist_mid = atm.alongTrackScalar(*_eci(42.0, 14.0, dt), dt)
        dist_end = atm.alongTrackScalar(*_eci(44.0, 18.0, dt), dt)
        dist_beg = atm.alongTrackScalar(*_eci(40.0, 10.0, dt), dt)

        assert abs(dist_mid) < 10.0
        assert 300.0 < dist_end < 450.0
        assert -450.0 < dist_beg < -300.0

        pos = np.array([_eci(40.0, 10.0, dt), _eci(44.0, 18.0, dt)])
        assert np.allclose(atm.alongTrack(pos, dt), [dist_beg, dist_end], atol=1e-6)



@requires_rebound
def testFlatAtmosphereAlongTheTrackGivesTheSamePath(trackAtmosphere):
    """ With no change of the density along the track, the profile with a track gives the same density and
        the same propagated path as the profile without one.
    """

    flat = AtmosphereProfile(np.radians(42.0), np.radians(14.0), trackAtmosphere.jd)
    zero = copy.deepcopy(trackAtmosphere)
    zero.gradient = np.zeros_like(zero.gradient)
    zero.gradient_list = [0.0]*len(zero.gradient_list)

    for ht in [60.0, 90.0, 121.0]:
        assert zero.densityScalar(ht, 500.0) == flat.densityScalar(ht)
        assert np.isclose(zero.density(ht, 500.0), flat.density(ht), rtol=1e-12)

    pos, vel = reentryState()
    times = np.linspace(0.0, 200.0, 21)
    pos_flat, _ = GeocentricPropagator(atmosphere=flat, ballistic_coeff=0.005).statesAtTimes(pos, vel, 0.0, \
        times)
    pos_zero, _ = GeocentricPropagator(atmosphere=zero, ballistic_coeff=0.005).statesAtTimes(pos, vel, 0.0, \
        times)

    assert np.max(np.linalg.norm(pos_flat - pos_zero, axis=1)) < 1e-9



def testDensityChangesAlongTheTrack(trackAtmosphere):
    """ The density at a height changes along the track by the tabulated gradient of its logarithm, and the
        scalar and vector versions agree.
    """

    atm = trackAtmosphere
    for ht in [70.0, 100.0]:
        for dist in [-400.0, 0.0, 400.0]:
            scalar = atm.densityScalar(ht, dist)
            vector = atm.density(ht, dist)
            expected = atm.densityScalar(ht)*10**(np.interp(1000.0*ht, atm.table_ht, atm.gradient)*dist)
            assert np.isclose(scalar, vector, rtol=1e-9)
            assert np.isclose(scalar, expected, rtol=1e-9)



def testDensityVersionsAgreeBeyondTheTable(trackAtmosphere):
    """ The scalar and vector densities agree also above the top of the table, where the log density and
        its change along the track are extrapolated.
    """

    low = AtmosphereProfile(np.radians(42.0), np.radians(14.0), trackAtmosphere.jd, ht_max=100.0, \
        track=((np.radians(40.0), np.radians(10.0), JD_TEST), (np.radians(44.0), np.radians(18.0), \
        JD_TEST + 100.0/86400)))

    for ht in [95.0, 122.0, 200.0]:
        for dist in [-1000.0, 1000.0]:
            assert np.isclose(low.densityScalar(ht, dist), low.density(ht, dist), rtol=1e-9)



@requires_rebound
@pytest.mark.parametrize('atm_name', ['trackAtmosphere', 'nodeAtmosphere'])
def testCompiledDragForceMatchesThePythonOne(atm_name, request):
    """ The compiled drag force gives the same path as the force in Python, to better than a micrometre, on a
        descending track with strong drag, for the four models of the ballistic coefficient, with the density
        changing linearly along the track or between profiles along it.
    """

    if compiledForce() is None:
        pytest.skip("The compiled drag force is not available")

    trackAtmosphere = request.getfixturevalue(atm_name)

    # Enter at 5 deg below the horizontal, eastward
    up = np.array(trackAtmosphere.e1)
    pos = up*(R_EQ_EARTH + 122.0)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    gamma = np.radians(5.0)
    vel = 7.6*(np.cos(gamma)*east - np.sin(gamma)*up)
    times = np.linspace(-30.0, 150.0, 181)

    models = [0.005, BallisticCoeffModel('switch', np.log10(0.005), log_coeff_2=np.log10(0.015), \
        t_switch=40.0, width=0.5), BallisticCoeffModel('linear', np.log10(0.005), slope=0.4, t_ref=0.0, \
        duration=150.0), BallisticCoeffModel('ramp', np.log10(0.005), slope=0.4, t_ref=0.0, duration=150.0)]

    for model in models:
        paths = []
        for compiled in [True, False]:
            prop = GeocentricPropagator(atmosphere=trackAtmosphere, ballistic_coeff=model, jd_ref=JD_TEST, \
                compiled=compiled)
            paths.append(prop.statesAtTimes(pos, vel, 0.0, times))

        # The drag slows the object well below orbital speed
        assert np.linalg.norm(paths[0][1][-1]) < 3.0
        assert np.max(np.linalg.norm(paths[0][0] - paths[1][0], axis=1)) < 1e-9
        assert np.max(np.linalg.norm(paths[0][1] - paths[1][1], axis=1)) < 1e-9



@requires_rebound
def testZeroBallisticCoefficientGivesTheGravityOnlyPath(atmosphere):
    """ A ballistic coefficient of zero with an air density profile gives the same path as no drag. """

    pos, vel = reentryState()
    times = np.linspace(0.0, 120.0, 13)

    zero, _ = GeocentricPropagator(atmosphere=atmosphere, ballistic_coeff=0.0).statesAtTimes(pos, vel, 0.0, \
        times)
    none, _ = GeocentricPropagator().statesAtTimes(pos, vel, 0.0, times)

    assert np.max(np.linalg.norm(zero - none, axis=1)) < 1e-9



@requires_rebound
def testCompiledSlotsOfLiveSimulationsAreKept(trackAtmosphere):
    """ The slot of the parameters of a simulation which is still used is not given to other simulations,
        however many are built after it, and it is freed when the simulation is no longer used.
    """

    module = compiledForce()
    if module is None:
        pytest.skip("The compiled drag force is not available")

    pos, vel = reentryState()
    prop = GeocentricPropagator(atmosphere=trackAtmosphere, ballistic_coeff=0.005, jd_ref=JD_TEST)
    sim, extras = prop.buildSimulation(pos, vel, 0.0)
    kept = extras[3].slot

    # Build and drop many more simulations than there are slots
    for _ in range(300):
        other = GeocentricPropagator(atmosphere=trackAtmosphere, ballistic_coeff=0.05, jd_ref=JD_TEST)
        _, other_extras = other.buildSimulation(pos, vel, 0.0)
        assert other_extras[3].slot != kept
        del other_extras

    # The kept simulation still integrates with its own drag, as a new one with the same parameters
    sim.integrate(30.0, exact_finish_time=1)
    fresh, _ = prop.statesAtTimes(pos, vel, 0.0, np.array([30.0]))
    assert np.linalg.norm(np.array(sim.particles[1].xyz) - fresh[0]) < 1e-6
@pytest.fixture(scope="module")
def nodeAtmosphere():
    """ Air density profile tabulated at four points along a track from (30, 0) to (45, 30) deg, over about
        3000 km.

    Return:
        [AtmosphereProfile] The profile.
    """

    points = [(30.0, 0.0), (35.0, 10.0), (40.0, 20.0), (45.0, 30.0)]
    track = [(np.radians(lat), np.radians(lon), JD_TEST + 100.0*i/86400) \
        for i, (lat, lon) in enumerate(points)]

    return AtmosphereProfile(np.radians(37.5), np.radians(15.0), JD_TEST + 150.0/86400, track=track)



def testDensityBetweenProfilesAlongTheTrack(nodeAtmosphere):
    """ With profiles at points along the track, the density at each point is the one of its MSIS profile,
        it is interpolated in log between them, constant beyond the first and the last, and the scalar and
        vector versions agree.
    """

    atm = nodeAtmosphere
    assert len(atm.node_s) == 4
    assert np.all(np.diff(atm.node_s) > 500.0)

    for ht in [60.0, 90.0, 121.0, 250.0]:

        # At the points along the track
        for k, dist in enumerate(atm.node_s):
            table = 10**np.interp(1000.0*ht, atm.table_ht, atm.node_log10_rho[k])
            if ht < 200.0:
                assert np.isclose(atm.densityScalar(ht, dist), table, rtol=1e-9)

        # Halfway between two points, and beyond the ends
        mid = 0.5*(atm.node_s[1] + atm.node_s[2])
        expected = np.sqrt(atm.densityScalar(ht, atm.node_s[1])*atm.densityScalar(ht, atm.node_s[2]))
        assert np.isclose(atm.densityScalar(ht, mid), expected, rtol=1e-9)
        assert atm.densityScalar(ht, atm.node_s[0] - 500.0) == atm.densityScalar(ht, atm.node_s[0])
        assert atm.densityScalar(ht, atm.node_s[-1] + 500.0) == atm.densityScalar(ht, atm.node_s[-1])

        for dist in [atm.node_s[0] - 100.0, mid, 123.0, atm.node_s[-1] + 100.0]:
            assert np.isclose(atm.densityScalar(ht, dist), atm.density(ht, dist), rtol=1e-9)



def testShapeErrorChangesTheScaleHeight(nodeAtmosphere, trackAtmosphere):
    """ An error of the shape of the density profile leaves the density at the reference height unchanged
        and changes it by the given factor per 20 km of height, everywhere along the track.
    """

    for atm in [nodeAtmosphere, trackAtmosphere]:
        changed = atm.withShapeError(0.15, 90.0)
        for dist in [-300.0, 0.0, 300.0]:
            assert np.isclose(changed.densityScalar(90.0, dist), atm.densityScalar(90.0, dist), rtol=1e-9)
            assert np.isclose(changed.densityScalar(110.0, dist)/atm.densityScalar(110.0, dist), \
                np.exp(0.15), rtol=1e-9)
            assert np.isclose(changed.density(70.0, dist)/atm.density(70.0, dist), np.exp(-0.15), rtol=1e-9)

        # The original profile is not changed
        assert atm.withShapeError(0.0, 90.0).densityScalar(100.0) == atm.densityScalar(100.0)
