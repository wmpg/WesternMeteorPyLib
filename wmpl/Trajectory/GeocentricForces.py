""" Forces on a body moving close to the Earth: the gravity of the Earth with its oblateness (J2, J4) and the
    drag of the rotating atmosphere. Used to propagate the trajectories of objects bound to the Earth
    (re-entering satellites and debris, captured natural objects).

The frame is the Earth-centred inertial frame of date which WMPL uses for the observations (z axis along the
Earth's rotation axis, see wmpl.Utils.TrajConversions.geo2Cartesian), and the units are km, km/s and s.
"""

from __future__ import print_function, division, absolute_import

import bisect
import math

import numpy as np

from wmpl.Utils.AtmosphereDensity import atmDensTable, getAtmDensityTable
from wmpl.Utils.Physics import EARTH_ROTATION_RATE
from wmpl.Utils.TrajConversions import geodeticHeight, geodeticHeightScalar


# Gravitational parameter of the Earth, WGS84 (km^3/s^2)
GM_EARTH = 398600.4418

# Equatorial radius of the WGS84 ellipsoid (km)
R_EQ_EARTH = 6378.137

# Zonal harmonics of the Earth's gravity field (EGM96, unnormalised)
J2_EARTH = 1.08262668e-3
J4_EARTH = -1.62042999e-6

# Rotation rate of the Earth (rad/s)
OMEGA_EARTH = EARTH_ROTATION_RATE

# Height above which the air density is taken as zero (km)
DRAG_TOP_HT = 1000.0



def gravityAcceleration(pos, j4=True):
    """ Compute the acceleration by the gravity of the Earth, with its J2 and optionally J4 zonal terms.

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km), shape (3,) or (N, 3).

    Keyword arguments:
        j4: [bool] Include the J4 term. True by default.

    Return:
        [ndarray] Accelerations (km/s^2), same shape as pos.
    """

    pos = np.asarray(pos, dtype=float)
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r2 = x**2 + y**2 + z**2
    r = np.sqrt(r2)
    zr2 = z**2/r2

    # Central term
    acc = -GM_EARTH*pos/(r**3)[..., None]

    # J2 term
    f2 = 1.5*J2_EARTH*GM_EARTH*R_EQ_EARTH**2/r**5
    acc_j2 = np.stack([f2*x*(5*zr2 - 1), f2*y*(5*zr2 - 1), f2*z*(5*zr2 - 3)], axis=-1)
    acc = acc + acc_j2

    # J4 term
    if j4:
        f4 = 0.625*J4_EARTH*GM_EARTH*R_EQ_EARTH**4/r**7
        c_xy = 3 - 42*zr2 + 63*zr2**2
        c_z = 15 - 70*zr2 + 63*zr2**2
        acc = acc + np.stack([f4*x*c_xy, f4*y*c_xy, f4*z*c_z], axis=-1)

    return acc



class AtmosphereProfile(object):
    def __init__(self, lat, lon, jd, ht_min=0.0, ht_max=200.0):
        """ Air density of the MSIS model tabulated with height at one location and time, used for the drag
            along a trajectory. The variation of the density along the track at a given height is neglected.

        Arguments:
            lat: [float] Latitude of the location (rad).
            lon: [float] Longitude of the location (rad).
            jd: [float] Julian date.

        Keyword arguments:
            ht_min: [float] Bottom of the table (km). 0 by default.
            ht_max: [float] Top of the table (km), extrapolated exponentially above. 200 by default.
        """

        self.table_ht, self.table_log10_rho = getAtmDensityTable(lat, lon, 1000.0*ht_min, 1000.0*ht_max, jd)



    def density(self, ht):
        """ Compute the air density.

        Arguments:
            ht: [float or ndarray] Height above the ellipsoid (km).

        Return:
            [float or ndarray] Air density (kg/m^3), zero above DRAG_TOP_HT.
        """

        rho = atmDensTable(1000.0*np.asarray(ht, dtype=float), self.table_ht, self.table_log10_rho)

        return np.where(np.asarray(ht) > DRAG_TOP_HT, 0.0, rho)



    def densityScalar(self, ht):
        """ Compute the air density at one height, faster than density() for a single value.

        Arguments:
            ht: [float] Height above the ellipsoid (km).

        Return:
            [float] Air density (kg/m^3), zero above DRAG_TOP_HT.
        """

        if ht > DRAG_TOP_HT:
            return 0.0

        ht_m = 1000.0*ht
        i = min(max(bisect.bisect_right(self.table_ht, ht_m) - 1, 0), len(self.table_ht) - 2)
        frac = (ht_m - self.table_ht[i])/(self.table_ht[i + 1] - self.table_ht[i])

        return 10**(self.table_log10_rho[i] + frac*(self.table_log10_rho[i + 1] - self.table_log10_rho[i]))



def dragAcceleration(pos, vel, ballistic_coeff, atmosphere):
    """ Compute the acceleration by the drag of the air, which rotates with the Earth, from the drag equation
        dv/dt = -K*rho*v^2 with the ballistic coefficient K = C_d*A/(2*m) (as in wmpl.Utils.Physics and
        Docs/DragFit.md).

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km), shape (3,) or (N, 3).
        vel: [ndarray] Inertial velocities (km/s), same shape.
        ballistic_coeff: [float or ndarray] Ballistic coefficient K (m^2/kg).
        atmosphere: [AtmosphereProfile] Air density profile.

    Return:
        [ndarray] Accelerations (km/s^2), same shape as pos.
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    # Velocity relative to the air, which moves with the ground
    v_air = OMEGA_EARTH*np.stack([-pos[..., 1], pos[..., 0], np.zeros_like(pos[..., 0])], axis=-1)
    v_rel = vel - v_air
    v_rel_mag = np.linalg.norm(v_rel, axis=-1)

    rho = atmosphere.density(geodeticHeight(pos))

    # The density is in kg/m^3, the ballistic coefficient in m^2/kg and the speed in km/s, so the factor 1000
    #   converts the acceleration from m/s^2 per (km/s)^2 to km/s^2
    factor = -1000.0*rho*np.asarray(ballistic_coeff, dtype=float)

    return (factor*v_rel_mag)[..., None]*v_rel



def totalAcceleration(pos, vel, ballistic_coeff=None, atmosphere=None, j4=True):
    """ Compute the acceleration by the gravity of the Earth and the drag of the air.

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocities (km/s).

    Keyword arguments:
        ballistic_coeff: [float] Ballistic coefficient K (m^2/kg). None by default, which means no drag.
        atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
        j4: [bool] Include the J4 term of the gravity. True by default.

    Return:
        [ndarray] Accelerations (km/s^2).
    """

    acc = gravityAcceleration(pos, j4=j4)

    if (ballistic_coeff is not None) and (atmosphere is not None):
        acc = acc + dragAcceleration(pos, vel, ballistic_coeff, atmosphere)

    return acc



def dragAccelerationScalar(x, y, z, vx, vy, vz, ballistic_coeff, atmosphere):
    """ Compute the acceleration by the drag of the rotating air on one body, in plain floats for speed. It
        gives the same result as dragAcceleration().

    Arguments:
        x, y, z: [float] Position relative to the centre of the Earth (km).
        vx, vy, vz: [float] Inertial velocity (km/s).
        ballistic_coeff: [float] Ballistic coefficient K (m^2/kg).
        atmosphere: [AtmosphereProfile] Air density profile.

    Return:
        (ax, ay, az): [float] Acceleration (km/s^2).
    """

    rho = atmosphere.densityScalar(geodeticHeightScalar(x, y, z))
    if rho <= 0.0:
        return 0.0, 0.0, 0.0

    # Velocity relative to the air, which rotates with the ground
    vrx = vx + OMEGA_EARTH*y
    vry = vy - OMEGA_EARTH*x
    vrz = vz
    factor = -1000.0*rho*ballistic_coeff*math.sqrt(vrx*vrx + vry*vry + vrz*vrz)

    return factor*vrx, factor*vry, factor*vrz
