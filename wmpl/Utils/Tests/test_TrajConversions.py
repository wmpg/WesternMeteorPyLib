""" Tests of the declination and the ecliptic latitude at the poles in wmpl.Utils.TrajConversions.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_TrajConversions.py -v

or standalone (no pytest required):
    python -m wmpl.Utils.Tests.test_TrajConversions
"""

from __future__ import print_function, division, absolute_import

import datetime

import numpy as np

from wmpl.Utils.Earth import calcTrueObliquity
from wmpl.Utils.TrajConversions import AU, EARTH, J2000_JD, altAz2RADec, cartesian2Geo, date2JD, \
    ecef2LatLonAlt, eci2Synodic, eciToEcef, ecliptic2RaDec, ecliptic2RectangularCoord, \
    equatorialCoordPrecession, geo2Cartesian, geodeticHeight, geodeticHeightScalar, jd2Date, \
    jd2DynamicalTimeJD, jd2DynamicalTimeJDArray, jd2LST, latLon2UnitECEF, raDec2AltAz, raDec2ECI, \
    raDec2Ecliptic, rectangular2EclipticCoord


# Julian date of 2021-02-28
JD = 2459274.41



def _unitVector(ra, dec):
    """ Compute the unit vector of a direction given in equatorial coordinates.

    Arguments:
        ra: [float or ndarray] Right ascension (radians).
        dec: [float or ndarray] Declination (radians).

    Return:
        [ndarray] Unit vector, the first axis are the x, y, z components.
    """

    return np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])



def _separationArcsec(ra1, dec1, ra2, dec2):
    """ Compute the angle between two directions from the chord between their unit vectors. An arccos
        of the dot product cannot resolve less than about 3 mas.

    Arguments:
        ra1: [float or ndarray] Right ascension of the first direction (radians).
        dec1: [float or ndarray] Declination of the first direction (radians).
        ra2: [float or ndarray] Right ascension of the second direction (radians).
        dec2: [float or ndarray] Declination of the second direction (radians).

    Return:
        [float or ndarray] Angle between the directions (arcsec).
    """

    # Compute the chord between the unit vectors
    chord = np.linalg.norm(_unitVector(ra1, dec1) - _unitVector(ra2, dec2), axis=0)

    return np.degrees(2*np.arcsin(chord/2))*3600



def testPrecessionKeepsTheNorthPole():
    """ Check that the precession keeps the celestial poles in their own hemisphere. """

    jd = J2000_JD.days

    # Without precession the poles stay where they are
    assert np.isclose(equatorialCoordPrecession(jd, jd, 0.0, np.pi/2)[1], np.pi/2, atol=1e-12)
    assert np.isclose(equatorialCoordPrecession(jd, jd, 0.0, -np.pi/2)[1], -np.pi/2, atol=1e-12)

    # 21 years of precession move the pole by about 0.12 deg, not to the other hemisphere
    dec = equatorialCoordPrecession(jd, JD, 0.0, np.pi/2)[1]
    assert np.isclose(np.degrees(dec), 89.883, atol=0.001)



def testEclipticPolesKeepTheirSign():
    """ Check that the ecliptic and the celestial poles keep their sign in the ecliptic conversions. """

    eps = calcTrueObliquity(JD)

    # The north ecliptic pole is at RA = 18 h, Dec = 90 deg - eps, the south one at 6 h, eps - 90 deg
    assert np.isclose(raDec2Ecliptic(JD, 1.5*np.pi, np.pi/2 - eps)[1], np.pi/2, atol=1e-7)
    assert np.isclose(raDec2Ecliptic(JD, 0.5*np.pi, eps - np.pi/2)[1], -np.pi/2, atol=1e-7)

    # The north celestial pole is at L = 90 deg, B = 90 deg - eps, the south one at 270 deg, eps - 90 deg
    assert np.isclose(ecliptic2RaDec(JD, np.pi/2, np.pi/2 - eps)[1], np.pi/2, atol=1e-7)
    assert np.isclose(ecliptic2RaDec(JD, 1.5*np.pi, eps - np.pi/2)[1], -np.pi/2, atol=1e-7)

    # Check the north ecliptic pole in an array
    lat = raDec2Ecliptic(JD, np.array([1.5*np.pi, 0.3]), np.array([np.pi/2 - eps, 0.2]))[1]
    assert np.isclose(lat[0], np.pi/2, atol=1e-7)



def testConversionsInvertEachOtherAndStayFinite():
    """ Check that the conversions invert each other and give no NaNs, also next to the poles. """

    # Generate random directions uniformly distributed on the sky
    rng = np.random.default_rng(3)
    n = 20000
    ra = rng.uniform(0, 2*np.pi, n)
    dec = np.arcsin(rng.uniform(-1, 1, n))

    # Add points right at and next to the poles, where rounding can push an arcsine past +/-1
    ra = np.concatenate([ra, rng.uniform(0, 2*np.pi, 200)])
    dec = np.concatenate([dec, np.pi/2 - np.abs(rng.normal(0, 1e-9, 100)), \
        -np.pi/2 + np.abs(rng.normal(0, 1e-9, 100))])

    # Convert to ecliptic coordinates
    L, B = raDec2Ecliptic(JD, ra, dec)
    assert np.all(np.isfinite(L)) and np.all(np.isfinite(B))
    assert np.all(np.abs(B) <= np.pi/2)

    # Convert back to equatorial coordinates
    ra2, dec2 = ecliptic2RaDec(JD, L, B)
    assert np.all(np.isfinite(dec2))

    # Compare the directions (an arcsine next to a pole only resolves about 3 mas, so those points get
    #   a looser bound)
    sep = _separationArcsec(ra, dec, ra2, dec2)
    assert np.all(sep[:n] < 1e-6)
    assert np.all(sep[n:] < 1e-2)

    # Check that precessing forward and back returns the same direction
    for k in range(0, n, 97):
        ra_p, dec_p = equatorialCoordPrecession(J2000_JD.days, JD, ra[k], dec[k])
        ra_b, dec_b = equatorialCoordPrecession(JD, J2000_JD.days, ra_p, dec_p)
        assert _separationArcsec(ra[k], dec[k], ra_b, dec_b) < 1e-6



def testAltAz2RADecBeyondZenithAndAtZenith():
    """ Check that altAz2RADec keeps the right quadrant for elevations past zenith and stays finite at
        zenith and nadir.
    """

    lon = np.radians(175.0)

    for lat_deg in [-41.0, 0.0, 52.0]:
        lat = np.radians(lat_deg)

        # Elevations past 90 deg must match the reflected direction at (az + pi, pi - el)
        for az_deg in [0.0, 37.0, 135.0, 260.0]:
            az = np.radians(az_deg)
            for el_deg in [91.0, 100.0, 125.0]:
                el = np.radians(el_deg)
                ra_over, dec_over = altAz2RADec(az, el, JD, lat, lon)
                ra_ref, dec_ref = altAz2RADec((az + np.pi)%(2*np.pi), np.pi - el, JD, lat, lon)
                assert _separationArcsec(ra_over, dec_over, ra_ref, dec_ref) < 1e-6

        # Zenith and nadir must stay finite and point at (LST, lat) and (LST + pi, -lat)
        lst = np.radians(jd2LST(JD, np.degrees(lon))[0])
        ra_zen, dec_zen = altAz2RADec(np.radians(40.0), np.pi/2, JD, lat, lon)
        ra_nad, dec_nad = altAz2RADec(np.radians(40.0), -np.pi/2, JD, lat, lon)
        assert np.isfinite(ra_zen) and np.isfinite(dec_zen)
        assert np.isfinite(ra_nad) and np.isfinite(dec_nad)
        assert _separationArcsec(ra_zen, dec_zen, lst, lat) < 1e-6
        assert _separationArcsec(ra_nad, dec_nad, (lst + np.pi)%(2*np.pi), -lat) < 1e-6



def testRaDec2AltAzPolesAndRoundTrip():
    """ Check that raDec2AltAz handles the celestial poles and near-zenith directions without wrapping or
        NaNs and inverts altAz2RADec across the sky.
    """

    lon = np.radians(10.0)

    for lat_deg in [-45.0, 0.0, 45.0]:
        lat = np.radians(lat_deg)
        lst = np.radians(jd2LST(JD, np.degrees(lon))[0])

        # Exact north and south celestial poles must give elevation equal to +/-lat and due N/S azimuth
        az_np, el_np = raDec2AltAz(0.3, np.pi/2, JD, lat, lon)
        az_sp, el_sp = raDec2AltAz(0.3, -np.pi/2, JD, lat, lon)
        assert np.isfinite(az_np) and np.isclose(el_np, lat, atol=1e-12)
        assert np.isfinite(az_sp) and np.isclose(el_sp, -lat, atol=1e-12)
        assert np.isclose(np.cos(az_np), 1.0, atol=1e-12)
        assert np.isclose(np.cos(az_sp), -1.0, atol=1e-12)

        # Exact local zenith must not wrap past +1 into -pi/2
        az_z, el_z = raDec2AltAz(lst, lat, JD, lat, lon)
        assert np.isfinite(az_z) and np.isclose(el_z, np.pi/2, atol=1e-7)

        # Round-trip altAz -> RADec -> altAz -> RADec across all quadrants
        for az_deg in [15.0, 110.0, 210.0, 325.0]:
            for el_deg in [-30.0, 0.0, 25.0, 80.0]:
                ra1, dec1 = altAz2RADec(np.radians(az_deg), np.radians(el_deg), JD, lat, lon)
                az2, el2 = raDec2AltAz(ra1, dec1, JD, lat, lon)
                ra2, dec2 = altAz2RADec(az2, el2, JD, lat, lon)
                assert _separationArcsec(ra1, dec1, ra2, dec2) < 1e-6



def testCalcSpatialResidualAscendingEarthgrazer():
    """ Check that calcSpatialResidual resolves horizontal and vertical offsets into a right-handed frame
        when an ascending Earthgrazer has a negative local radiant elevation.
    """

    from wmpl.Trajectory.Trajectory import calcSpatialResidual

    lat = np.radians(-41.0)
    lon = np.radians(175.0)
    state_vect = np.array(geo2Cartesian(lat, lon, 95000.0, JD))

    # Test ascending (el < 0), level, descending (el > 0), and vertical (el = 90 deg) radiants
    for az_deg, el_deg in [(37.0, -5.0), (220.0, -25.0), (110.0, 0.0), (37.0, 25.0), (0.0, 90.0)]:
        azx = np.radians(az_deg)
        elx = np.radians(el_deg)
        ra_x, dec_x = altAz2RADec(azx, elx, JD, lat, lon)
        hx_eci = np.array(raDec2ECI(ra_x, dec_x))

        # Construct the true right-handed (x, y, z) basis via cross product
        azy = (azx - np.pi/2.0)%(2*np.pi)
        ra_y, dec_y = altAz2RADec(azy, 0.0, JD, lat, lon)
        hy_eci = np.array(raDec2ECI(ra_y, dec_y))
        vz_eci = np.cross(hx_eci, hy_eci)

        # Place a line of sight orthogonal to both hx_eci and the offset so CPA sits at +50 m H, +120 m V
        h_true = 50.0
        v_true = 120.0
        obs_cpa = state_vect + h_true*hy_eci + v_true*vz_eci
        los_dir = -v_true*hy_eci + h_true*vz_eci
        los_dir = los_dir/np.linalg.norm(los_dir)
        stat = obs_cpa - 100000.0*los_dir
        meas = los_dir

        hres, vres = calcSpatialResidual(JD, JD, state_vect, hx_eci, stat, meas, gravity=False)

        assert np.isclose(np.hypot(hres, vres), np.hypot(h_true, v_true), atol=1e-6)
        assert np.isclose(hres, h_true, atol=1e-6)
        assert np.isclose(vres, v_true, atol=1e-6)



def testGeodeticHeightMatchesTheWMPLConversion():
    """ The height above the ellipsoid agrees with the one of the WMPL conversions, without the geoid. """

    jd = 2460600.25
    for lat, ht in [(0.0, 100.0), (45.0, 80.0), (-60.0, 400.0), (89.0, 120.0)]:
        pos = np.array(geo2Cartesian(np.radians(lat), np.radians(30.0), 1000.0*ht, jd))/1000.0
        ht_wmpl = cartesian2Geo(jd, *(1000.0*pos))[2]/1000.0

        # The WMPL conversions give the height above the geoid, which is within 0.11 km of the ellipsoid
        assert abs(geodeticHeight(pos) - ht_wmpl) < 0.15
        assert abs(geodeticHeightScalar(*pos) - geodeticHeight(pos)) < 1e-9



def testEciToEcefKeepsTheGroundPointAndRemovesTheRotation():
    """ A point on the ground converted to ECI and back to the Earth-fixed frame has its latitude and
        longitude, and the velocity of the ground has no velocity relative to the Earth.
    """

    jd = 2460600.25
    lat, lon = np.radians(45.0), np.radians(-81.0)
    pos = np.array(geo2Cartesian(lat, lon, 300.0, jd))

    # The ground moves with the rotation of the Earth in the inertial frame
    vel = EARTH.ROTATION_RATE*np.array([-pos[1], pos[0], 0.0])

    pos_ecef, vel_ecef = eciToEcef(jd, pos, vel)
    lat_e, lon_e, _ = ecef2LatLonAlt(*pos_ecef)

    assert abs(np.degrees(lat_e - lat)) < 1e-6
    assert abs(np.degrees(lon_e - lon)) < 1e-6
    assert np.linalg.norm(vel_ecef) < 1e-9*np.linalg.norm(pos)



def testUnitECEFPointsToTheGroundPoint():
    """ The Earth-fixed unit vector of a ground point has its latitude and longitude. """

    for lat, lon in [(0.0, 0.0), (45.0, -81.0), (-60.0, 170.0)]:
        unit = latLon2UnitECEF(np.radians(lat), np.radians(lon))
        lat_e, lon_e, _ = ecef2LatLonAlt(*(6371000.0*unit))

        assert abs(np.linalg.norm(unit) - 1) < 1e-12
        assert abs(np.degrees(lon_e) - lon) < 1e-9
        assert abs(np.degrees(lat_e) - lat) < 0.2



def testDynamicalTimeOfAnArrayMatchesEachDate():
    """ The dynamical time of a series of dates is the one of each date, also across the leap second at the
        start of 2017.
    """

    for jd_arr in [np.linspace(2460600.0, 2460900.0, 50), np.linspace(2457753.5, 2457755.5, 50)]:
        expected = np.array([jd2DynamicalTimeJD(jd) for jd in jd_arr])
        assert np.allclose(jd2DynamicalTimeJDArray(jd_arr), expected, rtol=0.0, atol=1e-9)



def testSynodicFrameFollowsTheBody():
    """ In the frame which rotates with a body on a circular orbit, the body is at (1, 0) at all times, a
        point a quarter of its orbit ahead of it is at (0, 1), and the centre is at the origin.
    """

    angles = np.radians([0.0, 40.0, 130.0, 250.0])
    body_pos = 384400.0*np.array([np.cos(angles), np.sin(angles), np.zeros_like(angles)]).T
    body_vel = np.array([-np.sin(angles), np.cos(angles), np.zeros_like(angles)]).T

    x, y = eci2Synodic(body_pos, body_pos, body_vel)
    assert np.allclose(x, 1.0) and np.allclose(y, 0.0)

    ahead = 384400.0*np.array([np.cos(angles + np.pi/2), np.sin(angles + np.pi/2), np.zeros_like(angles)]).T
    x, y = eci2Synodic(ahead, body_pos, body_vel)
    assert np.allclose(x, 0.0, atol=1e-12) and np.allclose(y, 1.0)

    x, y = eci2Synodic(np.zeros((4, 3)), body_pos, body_vel)
    assert np.allclose(x, 0.0) and np.allclose(y, 0.0)

    # Integer arrays and single positions are taken too
    x, y = eci2Synodic([0, 2, 0], [1, 0, 0], [0, 1, 0])
    assert np.allclose(x, 0.0) and np.allclose(y, 2.0)



def testDatesOutsideTheRangeOfDatetime():
    """ The dates before the year 1 and after 9999 are also correct, and not all in the year 1. """

    # The Julian date 0 is noon on November 24 of the year -4713 (4714 BC) in the Gregorian calendar
    assert jd2Date(0.0) == (-4713, 11, 24, 12, 0, 0, 0.0)
    assert date2JD(-4713, 11, 24, 12, 0, 0) == 0.0

    # The year 0 is a leap year, and the day after its end is the first one of the datetime library
    assert date2JD(1, 1, 1, 0, 0, 0) - date2JD(0, 1, 1, 0, 0, 0) == 366
    assert jd2Date(date2JD(1, 1, 1, 0, 0, 0) - 1.0)[:3] == (0, 12, 31)
    assert jd2Date(date2JD(9999, 12, 31, 0, 0, 0) + 1.0)[:3] == (10000, 1, 1)

    # The dates follow each other without gaps, also over the borders of the range
    for start in (-1000000.25, date2JD(1, 1, 1, 0, 0, 0) - 200.25, date2JD(9999, 12, 31, 0, 0, 0) - 200.25):
        for jd in start + np.arange(400):
            date = jd2Date(jd)
            assert np.isclose(date2JD(*date[:6], millisecond=date[6]), jd, rtol=0, atol=1e-8)

    # The correction of the time is applied once
    assert jd2Date(0.0, UT_corr=-3.0)[:4] == (-4713, 11, 24, 9)
    assert date2JD(-4713, 11, 24, 9, 0, 0, UT_corr=-3.0) == 0.0



def testDatesWhichCannotBeRepresented():
    """ The datetime objects do not have the year 0, and a missing date is still the start of the year 1. """

    assert jd2Date(0.0, dt_obj=True) == datetime.datetime(1, 1, 1)
    assert jd2Date(np.nan) == (1, 1, 1, 0, 0, 0, 0.0)
    assert jd2Date(np.inf) == (1, 1, 1, 0, 0, 0, 0.0)



def testEclipticCoordinatesOfAnArrayMatchEachPosition():
    """ Several positions at once give the same coordinates as one by one, and the inverse returns them. """

    x, y, z = np.random.default_rng(1).normal(size=(3, 50))*AU

    L, B, r_au = rectangular2EclipticCoord(x, y, z)

    for k in range(len(x)):
        assert np.allclose(rectangular2EclipticCoord(x[k], y[k], z[k]), (L[k], B[k], r_au[k]), \
            rtol=1e-14, atol=0)

    assert np.allclose(np.array(ecliptic2RectangularCoord(L, B, r_au))*AU, (x, y, z), rtol=1e-12, atol=1e-3)



if __name__ == "__main__":

    # Run all tests
    test_list = [testPrecessionKeepsTheNorthPole, testEclipticPolesKeepTheirSign, \
        testConversionsInvertEachOtherAndStayFinite, testAltAz2RADecBeyondZenithAndAtZenith, \
        testRaDec2AltAzPolesAndRoundTrip, testCalcSpatialResidualAscendingEarthgrazer, \
        testGeodeticHeightMatchesTheWMPLConversion, testUnitECEFPointsToTheGroundPoint, \
        testEciToEcefKeepsTheGroundPointAndRemovesTheRotation, testDynamicalTimeOfAnArrayMatchesEachDate, \
        testSynodicFrameFollowsTheBody, testDatesOutsideTheRangeOfDatetime, \
        testDatesWhichCannotBeRepresented, testEclipticCoordinatesOfAnArrayMatchEachPosition]

    for test in test_list:
        test()
        print("PASS {:s}".format(test.__name__))
