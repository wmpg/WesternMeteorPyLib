""" Tests of the table of meteorites with orbits. """

from __future__ import print_function, division, absolute_import

import io

import numpy as np

from wmpl.Config import config
from wmpl.Utils.SolarLongitude import jd2SolLonSteyaert
from wmpl.Utils.TrajConversions import date2JD


# Largest angle between the Earth and the plane of the orbit at the time of the fall (deg)
MAX_PLANE_OFFSET = 0.03



def testEarthIsOnTheOrbitalPlaneAtTheFall():
    """ The meteoroid hits the Earth at a node of its orbit, so the node is the solar longitude of the fall or
        its opposite. It is not if the elements are swapped, if they are not heliocentric or not in J2000, or
        if the date is wrong.
    """

    with io.open(config.meteorites_orbit_file, encoding='utf-8') as f:
        rows = [line.split(';') for line in f if not line.startswith('#')]

    offsets = {}
    for row in rows:

        name, date, time, incl, node = row[1], row[4], row[5], row[12], row[16]

        # Skip the falls without a complete orbit or without the time
        if '???' in (time, incl, node):
            continue

        # Compute the solar longitude of the fall
        jd = date2JD(*[int(x) for x in date.split('-') + (time.split(':') + ['0'])[:3]])
        sol_lon = np.degrees(jd2SolLonSteyaert(jd))

        # Compute the angle to the closest node
        node_diff = (float(node) - sol_lon + 90)%180 - 90

        # Compute the angle between the Earth and the plane of the orbit
        offsets[name] = abs(node_diff)*np.sin(np.radians(float(incl)))

    assert offsets
    assert {name: offset for name, offset in offsets.items() if offset > MAX_PLANE_OFFSET} == {}
