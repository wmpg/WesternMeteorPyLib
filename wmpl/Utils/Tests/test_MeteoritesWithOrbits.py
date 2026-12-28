""" Tests of the table of meteorites with orbits. """

from __future__ import print_function, division, absolute_import

import io

import numpy as np

from wmpl.Config import config
from wmpl.Utils.Earth import VSOP87, calcEarthEclipticCoordVSOP
from wmpl.Utils.SolarLongitude import jd2SolLonSteyaert
from wmpl.Utils.TrajConversions import date2JD


# Largest angle between the Earth and the plane of the orbit at the time of the fall (deg)
MAX_PLANE_OFFSET = 0.03

# Largest distance that the Earth can be inside the perihelion or outside the aphelion (AU)
MAX_RANGE_OFFSET = 0.02

# Largest difference between the distances of the node and of the Earth from the Sun (AU)
MAX_NODE_DIST_OFFSET = 0.04



def loadMeteoriteRows():
    """ Load the rows of the table of meteorites with orbits.

    Return:
        [list] Rows of the table, each a list of strings.
    """

    with io.open(config.meteorites_orbit_file, encoding='utf-8') as f:
        return [line.split(';') for line in f if not line.startswith('#')]



def fallTime2JD(date, time):
    """ Convert the time of a fall to Julian date.

    Arguments:
        date: [str] Date (UTC) as YYYY-MM-DD.
        time: [str] Time (UTC) as HH:MM or HH:MM:SS. If it is not known, noon is taken.

    Return:
        [float] Julian date.
    """

    if '???' in time:
        time = '12:00'

    return date2JD(*[int(x) for x in date.split('-') + (time.split(':') + ['0'])[:3]])



def testEarthIsOnTheOrbitalPlaneAtTheFall():
    """ The meteoroid hits the Earth at a node of its orbit, so the node is the solar longitude of the fall or
        its opposite. It is not if the elements are swapped, if they are not heliocentric or not in J2000, or
        if the date is wrong.
    """

    offsets = {}
    for row in loadMeteoriteRows():

        name, date, time, incl, node = row[1], row[4], row[5], row[12], row[16]

        # Skip the falls without a complete orbit or without the time
        if '???' in (time, incl, node):
            continue

        # Compute the solar longitude of the fall
        sol_lon = np.degrees(jd2SolLonSteyaert(fallTime2JD(date, time)))

        # Compute the angle to the closest node
        node_diff = (float(node) - sol_lon + 90)%180 - 90

        # Compute the angle between the Earth and the plane of the orbit
        offsets[name] = abs(node_diff)*np.sin(np.radians(float(incl)))

    assert offsets
    assert {name: offset for name, offset in offsets.items() if offset > MAX_PLANE_OFFSET} == {}



def testOrbitReachesTheEarthAtTheFall():
    """ The meteoroid hits the Earth at a node of its orbit, so the node is as far from the Sun as the Earth.
        It is not if a, e or the argument of perihelion are wrong. When the angles are not known, the Earth
        still has to be between the perihelion and the aphelion.
    """

    vsop_data = VSOP87(config.vsop_file)

    range_offsets = {}
    node_offsets = {}
    for row in loadMeteoriteRows():

        name, date, time, peri, node = row[1], row[4], row[5], row[14], row[16]
        a, e = float(row[8]), float(row[10])

        # Compute the distance of the Earth from the Sun
        jd = fallTime2JD(date, time)
        _, _, earth_dist = calcEarthEclipticCoordVSOP(jd, vsop_data)

        # Compute how far the Earth is from the range of distances of the orbit
        range_offsets[name] = max(a*(1 - e) - earth_dist, earth_dist - a*(1 + e), 0.0)

        # Skip the falls without the angles
        if '???' in (peri, node):
            continue

        # The fall is at the descending node if the node is the solar longitude
        sol_lon = np.degrees(jd2SolLonSteyaert(jd))
        descending = abs((float(node) - sol_lon + 180)%360 - 180) < 90

        # Compute the distance of the node of the fall from the Sun
        true_anomaly = np.radians((180 if descending else 0) - float(peri))
        node_dist = a*(1 - e**2)/(1 + e*np.cos(true_anomaly))

        node_offsets[name] = abs(node_dist - earth_dist)

    assert node_offsets
    assert {name: offset for name, offset in range_offsets.items() if offset > MAX_RANGE_OFFSET} == {}
    assert {name: offset for name, offset in node_offsets.items() if offset > MAX_NODE_DIST_OFFSET} == {}
