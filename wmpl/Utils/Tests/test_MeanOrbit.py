""" Tests of the mean orbit of a meteoroid stream. """

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

from wmpl.Utils.MeanOrbit import kepler2vectorial, meanOrbitVectorLSQ



def _orbits(n_orbits):
    """ Orbits scattered around q = 0.95 AU, e = 0.7, i = 30 deg, node = 80 deg, peri = 150 deg. """

    rng = np.random.default_rng(1)
    mean = [0.95, 0.7, np.radians(30), np.radians(80), np.radians(150)]
    sigma = [0.01, 0.03, np.radians(2), np.radians(1), np.radians(3)]

    return rng.normal(mean, sigma, (n_orbits, 5))



@pytest.mark.parametrize('n_orbits', [1, 2, 3, 6, 7, 50])
def testMeanOrbitOfAnyNumberOfOrbits(n_orbits):
    """ The mean orbit always has five elements. With one or two orbits, which were counted as three and six,
        vectors and their errors were returned instead. """

    orbits = _orbits(n_orbits)
    mean_orb = meanOrbitVectorLSQ(orbits)

    assert np.shape(mean_orb) == (5, )
    assert np.all(mean_orb >= np.min(orbits, axis=0) - 0.05)
    assert np.all(mean_orb <= np.max(orbits, axis=0) + 0.05)

    # The mean of one orbit is the orbit
    if n_orbits == 1:
        assert np.allclose(mean_orb, orbits[0], atol=1e-9)



def testMeanOrbitIsTheClosestConsistentOrbit():
    """ No orbit close to the solution has a smaller sum of squared differences of the vectors h and e. """

    orbits = _orbits(12)
    h, ev, energy = kepler2vectorial(orbits)

    def cost(orbit):
        h_mean, ev_mean, energy_mean = kepler2vectorial(np.array([orbit]))
        return np.sum((h - h_mean)**2) + np.sum((ev - ev_mean)**2) + np.sum((energy - energy_mean)**2)

    mean_orb = np.array(meanOrbitVectorLSQ(orbits))
    best = cost(mean_orb)

    for k in range(5):
        for step in (-1e-3, 1e-3):
            changed = mean_orb.copy()
            changed[k] += step
            assert cost(changed) > best
