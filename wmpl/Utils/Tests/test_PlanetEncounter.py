""" Tests of the entry speeds at the planets.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_PlanetEncounter.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Trajectory.Orbit import calcOrbitalElements
from wmpl.Utils.PlanetEncounter import PLANETS, encounterSpeedAtDistance, planetEntrySpeed
from wmpl.Utils.TrajConversions import AU, date2JD



def escapeSpeedSquared(planet, ht):
    """ Compute the square of the escape speed.

    Arguments:
        planet: [str] Name of the planet.
        ht: [float] Height above the surface (km).

    Return:
        [float] Square of the escape speed (km^2/s^2).
    """

    _, _, gm_planet, radius = PLANETS[planet]

    return 2.0*gm_planet/(radius + ht)



def testSpeedAtTheEarthFollowsFromTheOrbit():
    """ Compute orbits from geocentric radiants and speeds, and check that they give the same speeds. """

    generator = np.random.default_rng(3)
    ht = 100.0

    for month in range(1, 13):

        # Do not use the days near the perihelion and the aphelion, where the direction of the Earth changes
        jd = date2JD(2024, month, 20, 6, 0, 0)
        v_g = generator.uniform(8.0, 45.0)
        ra_g, dec_g = generator.uniform(0, 2*np.pi), np.arcsin(generator.uniform(-1, 1))

        # Put the meteor into the centre of the Earth, as the gravity of the Earth is not in the orbit
        orbit = calcOrbitalElements(jd, ra_g, dec_g, 1000*v_g, np.zeros(3))
        r, (a, e, incl) = np.linalg.norm(orbit[0])/AU, orbit[8:11]

        # The Earth moves away from the Sun from January to July
        speeds = [encounterSpeedAtDistance(a, e, incl, r, 'earth', outbound, month < 7) \
            for outbound in (True, False)]

        print("{:2d}: v_g = {:.3f} km/s, a = {:.2f} AU, e = {:.3f}, i = {:.1f} deg, speeds {:.3f} and " \
            "{:.3f} km/s".format(month, v_g, a, e, np.degrees(incl), *speeds))

        assert np.min(np.abs(np.array(speeds) - v_g)) < 0.03

        # Check that the speed is inside of the range along the orbit of the Earth
        _, v_min, v_max = planetEntrySpeed(a, e, incl, planet='earth', ht=ht)
        v_entry = np.sqrt(v_g**2 + escapeSpeedSquared('earth', ht))

        assert v_min - 0.03 < v_entry < v_max + 0.03



def testCircularOrbitGivesTheTisserandSpeed():
    """ Check the speed from the Tisserand parameter against the difference of the velocity vectors. """

    a_mars, _, _, _ = PLANETS['mars']

    for a, e, incl in ((1.58, 0.366, 23.5), (2.726, 0.661, 0.6), (2.04, 0.518, 28.07), (17.8, 0.967, 162.0)):

        # Compute the vectors on a circular orbit in units of the speed of the planet
        v_trans = np.sqrt(a/a_mars*(1 - e**2))
        v_rad = np.sqrt(2.0 - a_mars/a - v_trans**2)
        dv = np.array([v_rad, v_trans*np.cos(np.radians(incl)) - 1.0, v_trans*np.sin(np.radians(incl))])

        v_mean, v_min, v_max = planetEntrySpeed(a, e, np.radians(incl))
        v_vectors = np.sqrt(24.1291**2*np.sum(dv**2) + escapeSpeedSquared('mars', 100.0))

        assert v_mean == pytest.approx(v_vectors, abs=0.01)
        assert v_min < v_mean < v_max



def testOrbitsWhichDoNotReachThePlanet():
    """ Check orbits which are always inside or outside of the orbit of Mars, or cross only a part of it. """

    # Orbits inside, and in the main belt
    assert np.all(np.isnan(planetEntrySpeed(1.0, 0.2, 0.1)))
    assert np.all(np.isnan(planetEntrySpeed(2.7, 0.1, 0.1)))

    # An aphelion at 1.45 AU is reached by Mars near its perihelion, but not on a circular orbit
    v_mean, v_min, v_max = planetEntrySpeed(1.2, 0.25/1.2, 0.1)

    assert np.isnan(v_mean)
    assert 5.0 < v_min < v_max < 12.0



def testHyperbolicOrbit():
    """ Check that a hyperbolic orbit is faster than the parabolic one with the same perihelion. """

    v_mean, v_min, v_max = planetEntrySpeed(-5.0, 1.2, 0.5)
    v_parabolic, _, _ = planetEntrySpeed(1e6, 1.0 - 1e-6, 0.5)

    assert v_parabolic < v_mean < v_max
    assert v_min > 0



if __name__ == "__main__":

    testSpeedAtTheEarthFollowsFromTheOrbit()
    testCircularOrbitGivesTheTisserandSpeed()
    testOrbitsWhichDoNotReachThePlanet()
    testHyperbolicOrbit()

    print("All tests passed")
