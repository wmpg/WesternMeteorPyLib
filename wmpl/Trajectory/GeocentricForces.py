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


# Gravitational parameter of the Earth, WGS84 (km^3/s^2)
GM_EARTH = 398600.4418

# Equatorial and polar radii of the WGS84 ellipsoid (km)
R_EQ_EARTH = 6378.137
R_POL_EARTH = 6356.752314245

# Zonal harmonics of the Earth's gravity field (EGM96, unnormalised)
J2_EARTH = 1.08262668e-3
J4_EARTH = -1.62042999e-6

# Rotation rate of the Earth (rad/s)
OMEGA_EARTH = EARTH_ROTATION_RATE

# Height above which the air density is taken as zero (km)
DRAG_TOP_HT = 1000.0

# Squared eccentricity of the WGS84 ellipsoid
E2_EARTH = 1.0 - (R_POL_EARTH/R_EQ_EARTH)**2



def geodeticHeight(pos):
    """ Compute the height above the WGS84 ellipsoid of positions in the Earth-centred frame. The height does
        not depend on the rotation of the Earth about its axis, so the inertial frame of date can be used
        directly.

    Arguments:
        pos: [ndarray] Positions (km), shape (3,) or (N, 3).

    Return:
        [float or ndarray] Heights above the ellipsoid (km).
    """

    pos = np.asarray(pos, dtype=float)
    p = np.hypot(pos[..., 0], pos[..., 1])
    z = pos[..., 2]

    # Bowring's method, accurate to well below a metre for heights up to the Moon
    ep2 = (R_EQ_EARTH**2 - R_POL_EARTH**2)/R_POL_EARTH**2
    theta = np.arctan2(z*R_EQ_EARTH, p*R_POL_EARTH)
    lat = np.arctan2(z + ep2*R_POL_EARTH*np.sin(theta)**3, p - E2_EARTH*R_EQ_EARTH*np.cos(theta)**3)

    sin_lat = np.sin(lat)
    n_rad = R_EQ_EARTH/np.sqrt(1.0 - E2_EARTH*sin_lat**2)

    # Use the polar form near the poles, where cos(lat) is close to zero
    cos_lat = np.cos(lat)
    near_pole = np.abs(cos_lat) < 1e-6

    return np.where(near_pole, np.abs(z) - R_POL_EARTH, p/np.where(near_pole, 1.0, cos_lat) - n_rad)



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



def dragAcceleration(pos, vel, beta, atmosphere):
    """ Compute the acceleration by the drag of the air, which rotates with the Earth.

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km), shape (3,) or (N, 3).
        vel: [ndarray] Inertial velocities (km/s), same shape.
        beta: [float or ndarray] Ballistic coefficient m/(C_d A) (kg/m^2).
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

    # The density is in kg/m^3, the ballistic coefficient in kg/m^2 and the speed in km/s, so the factor 1000
    #   converts the acceleration from m/s^2 per (km/s)^2 to km/s^2
    factor = -0.5*1000.0*rho/np.asarray(beta, dtype=float)

    return (factor*v_rel_mag)[..., None]*v_rel



def totalAcceleration(pos, vel, beta=None, atmosphere=None, j4=True):
    """ Compute the acceleration by the gravity of the Earth and the drag of the air.

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocities (km/s).

    Keyword arguments:
        beta: [float] Ballistic coefficient (kg/m^2). None by default, which means no drag.
        atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
        j4: [bool] Include the J4 term of the gravity. True by default.

    Return:
        [ndarray] Accelerations (km/s^2).
    """

    acc = gravityAcceleration(pos, j4=j4)

    if (beta is not None) and (atmosphere is not None):
        acc = acc + dragAcceleration(pos, vel, beta, atmosphere)

    return acc



def geodeticHeightScalar(x, y, z):
    """ Compute the height above the WGS84 ellipsoid of one position, faster than geodeticHeight() for a
        single position.

    Arguments:
        x: [float] X coordinate (km).
        y: [float] Y coordinate (km).
        z: [float] Z coordinate (km).

    Return:
        [float] Height above the ellipsoid (km).
    """

    p = math.hypot(x, y)
    ep2 = (R_EQ_EARTH**2 - R_POL_EARTH**2)/R_POL_EARTH**2
    theta = math.atan2(z*R_EQ_EARTH, p*R_POL_EARTH)
    lat = math.atan2(z + ep2*R_POL_EARTH*math.sin(theta)**3, p - E2_EARTH*R_EQ_EARTH*math.cos(theta)**3)

    cos_lat = math.cos(lat)
    if abs(cos_lat) < 1e-6:
        return abs(z) - R_POL_EARTH

    return p/cos_lat - R_EQ_EARTH/math.sqrt(1.0 - E2_EARTH*math.sin(lat)**2)



def perturbingAccelerationScalar(x, y, z, vx, vy, vz, beta=None, atmosphere=None, j4=True):
    """ Compute the acceleration by the oblateness of the Earth (J2, optionally J4) and the drag of the air on
        one body, without the central gravity, in plain floats for speed. It gives the same result as
        totalAcceleration() minus the central term.

    Arguments:
        x, y, z: [float] Position relative to the centre of the Earth (km).
        vx, vy, vz: [float] Inertial velocity (km/s).

    Keyword arguments:
        beta: [float] Ballistic coefficient (kg/m^2). None by default, which means no drag.
        atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
        j4: [bool] Include the J4 term of the gravity. True by default.

    Return:
        (ax, ay, az): [float] Acceleration (km/s^2).
    """

    r2 = x*x + y*y + z*z
    r = math.sqrt(r2)
    zr2 = z*z/r2

    # J2 term
    f2 = 1.5*J2_EARTH*GM_EARTH*R_EQ_EARTH**2/(r2*r2*r)
    ax = f2*x*(5*zr2 - 1)
    ay = f2*y*(5*zr2 - 1)
    az = f2*z*(5*zr2 - 3)

    # J4 term
    if j4:
        f4 = 0.625*J4_EARTH*GM_EARTH*R_EQ_EARTH**4/(r2*r2*r2*r)
        c_xy = 3 - 42*zr2 + 63*zr2*zr2
        c_z = 15 - 70*zr2 + 63*zr2*zr2
        ax += f4*x*c_xy
        ay += f4*y*c_xy
        az += f4*z*c_z

    # Drag against the air, which rotates with the ground
    if (beta is not None) and (atmosphere is not None):
        rho = atmosphere.densityScalar(geodeticHeightScalar(x, y, z))
        if rho > 0.0:
            vrx = vx + OMEGA_EARTH*y
            vry = vy - OMEGA_EARTH*x
            vrz = vz
            factor = -0.5*1000.0*rho/beta*math.sqrt(vrx*vrx + vry*vry + vrz*vrz)
            ax += factor*vrx
            ay += factor*vry
            az += factor*vrz

    return ax, ay, az
