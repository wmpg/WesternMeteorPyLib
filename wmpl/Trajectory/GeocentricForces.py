""" Forces on a body moving close to the Earth: the gravity of the Earth with its oblateness (J2, J4) and the
    drag of the rotating atmosphere. Used to propagate the trajectories of objects bound to the Earth
    (re-entering satellites and debris, captured natural objects).

The frame is the Earth-centred inertial frame of date which WMPL uses for the observations (z axis along the
Earth's rotation axis, see wmpl.Utils.TrajConversions.geo2Cartesian), and the units are km, km/s and s.
"""

from __future__ import print_function, division, absolute_import

import bisect
import copy
import math

import numpy as np

from wmpl.Utils.AtmosphereDensity import atmDensTable, getAtmDensityTable
from wmpl.Utils.Physics import EARTH_ROTATION_RATE
from wmpl.Utils.TrajConversions import EARTH, geodeticHeight, geodeticHeightScalar, jd2LST, latLon2UnitECEF


# Gravitational parameter of the Earth, WGS84 (km^3/s^2)
GM_EARTH = EARTH.GM/1e9

# Equatorial radius of the WGS84 ellipsoid (km)
R_EQ_EARTH = 6378.137

# Zonal harmonics of the Earth's gravity field (EGM96, unnormalised)
J2_EARTH = 1.08262668e-3
J4_EARTH = -1.62042999e-6

# Rotation rate of the Earth (rad/s)
OMEGA_EARTH = EARTH_ROTATION_RATE

# Height above which the air density is taken as zero (km)
DRAG_TOP_HT = 1000.0

# Mean radius of the Earth, for distances along the ground track (km)
R_MEAN_EARTH = 6371.0

# Largest distance from the middle of the track to which the change of the density along it is extrapolated
#   (km)
MAX_ALONG_TRACK = 3000.0

# Height scale of a change of the shape of the density profile (km)
SHAPE_ERROR_SCALE = 20.0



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
    def __init__(self, lat, lon, jd, ht_min=0.0, ht_max=200.0, track=None):
        """ Air density of the MSIS model tabulated with height at the middle of a track, used for the drag
            along the trajectory. Optionally the logarithm of the density also changes linearly with the
            distance along the ground track, from MSIS tables at the first and last observed points:
            log10 rho(h, s) = log10 rho_mid(h) + g(h)*s, where s is the signed distance along the track from
            its middle. With more ground points along the track, MSIS tables are made at all of them and the
            logarithm of the density is interpolated linearly with the distance between them, and kept
            constant beyond the first and the last one.

        Arguments:
            lat: [float] Latitude of the middle of the track (rad).
            lon: [float] Longitude of the middle of the track (rad).
            jd: [float] Julian date of the middle of the track.

        Keyword arguments:
            ht_min: [float] Bottom of the tables (km). 0 by default.
            ht_max: [float] Top of the tables (km), extrapolated exponentially above. 200 by default.
            track: [list] [(lat_beg, lon_beg, jd_beg), ..., (lat_end, lon_end, jd_end)], the ground points
                (rad) and Julian dates of the first and last observed points, and optionally of points between
                them in the order along the track. None by default, in which case the density only depends on
                the height.
        """

        self.jd = jd

        table_ht, table_log10_rho = getAtmDensityTable(lat, lon, 1000.0*ht_min, 1000.0*ht_max, jd)
        self.table_ht = np.asarray(table_ht, dtype=float)
        self.table_log10_rho = np.asarray(table_log10_rho, dtype=float)

        # Plain lists for the fast scalar lookup
        self.ht_list = [float(x) for x in self.table_ht]
        self.log10_rho_list = [float(x) for x in self.table_log10_rho]

        self.gradient = None
        self.gradient_list = None
        self.node_s = None
        self.node_log10_rho = None
        self.node_lists = None
        if track is not None:
            self.setTrack(lat, lon, track, ht_min, ht_max)



    def setTrack(self, lat, lon, track, ht_min, ht_max):
        """ Tabulate the change of the log density along the track, and the plane of the track in the
            Earth-fixed frame.

        Arguments:
            lat: [float] Latitude of the middle of the track (rad).
            lon: [float] Longitude of the middle of the track (rad).
            track: [list] Ground points (rad) and Julian dates of the first and last observed points, and
                optionally of points between them, see __init__.
            ht_min: [float] Bottom of the tables (km).
            ht_max: [float] Top of the tables (km).
        """

        (lat_beg, lon_beg, _), (lat_end, lon_end, _) = track[0], track[-1]

        # Two orthonormal vectors in the plane of the track through the centre of the Earth, from the
        #   Earth-fixed directions of the first and last ground points
        u_beg = latLon2UnitECEF(lat_beg, lon_beg)
        u_end = latLon2UnitECEF(lat_end, lon_end)
        u_mid = latLon2UnitECEF(lat, lon)
        e2 = u_end - np.dot(u_end, u_beg)*u_beg
        if np.linalg.norm(e2) < 1e-9:
            raise ValueError("The first and last ground points of the track are the same")

        e2 /= np.linalg.norm(e2)
        self.e1 = tuple(float(x) for x in u_beg)
        self.e2 = tuple(float(x) for x in e2)

        # Distances along the track (km) of the ground points from the middle
        self.s_mid = R_MEAN_EARTH*math.atan2(np.dot(u_mid, e2), np.dot(u_mid, u_beg))
        dists = []
        tables = []
        for lat_pt, lon_pt, jd_pt in track:
            u_pt = latLon2UnitECEF(lat_pt, lon_pt)
            dists.append(R_MEAN_EARTH*math.atan2(np.dot(u_pt, e2), np.dot(u_pt, u_beg)) - self.s_mid)

            ht_pt, log10_rho_pt = getAtmDensityTable(lat_pt, lon_pt, 1000.0*ht_min, 1000.0*ht_max, jd_pt)
            if not np.allclose(ht_pt, self.table_ht):
                raise ValueError("The density tables along the track have different heights")

            tables.append(np.asarray(log10_rho_pt, dtype=float))

        # Sidereal angle at the Julian date of the profile, from which the Earth-fixed frame turns
        self.gst = math.radians(jd2LST(self.jd, 0)[1])

        # With the first and last points only, a linear change through the profile at the middle
        if len(track) == 2:
            self.gradient = (tables[1] - tables[0])/(dists[1] - dists[0])
            self.gradient_list = [float(x) for x in self.gradient]
            return

        # With more points, interpolate between the profiles at all of them
        order = np.argsort(dists)
        self.node_s = [float(dists[k]) for k in order]
        if np.any(np.diff(self.node_s) <= 0):
            raise ValueError("The ground points of the track are not separate along it")

        self.node_log10_rho = np.array([tables[k] for k in order])
        self.node_lists = [[float(x) for x in table] for table in self.node_log10_rho]



    def hasTrack(self):
        """ Whether the density changes along the track. """

        return (self.gradient is not None) or (self.node_s is not None)



    def withShapeError(self, change, ht_ref, scale=SHAPE_ERROR_SCALE):
        """ Make a copy of the profile with an error of its shape, as of the scale height: the density is
            multiplied by exp(change*(h - ht_ref)/scale), at all points along the track.

        Arguments:
            change: [float] Relative change of the density per scale of height, e.g. 0.15.
            ht_ref: [float] Height at which the density is not changed (km).

        Keyword arguments:
            scale: [float] Height scale of the change (km). SHAPE_ERROR_SCALE by default.

        Return:
            [AtmosphereProfile] The changed copy.
        """

        new = copy.copy(self)

        # Change of log10 of the density at the heights of the tables
        shift = change*(self.table_ht/1000.0 - ht_ref)/scale/np.log(10)

        new.table_log10_rho = self.table_log10_rho + shift
        new.log10_rho_list = [float(x) for x in new.table_log10_rho]

        if self.node_log10_rho is not None:
            new.node_log10_rho = self.node_log10_rho + shift[None, :]
            new.node_lists = [[float(x) for x in table] for table in new.node_log10_rho]

        return new



    def alongTrackScalar(self, x, y, z, dt):
        """ Distance along the track from its middle of one position, in plain floats for speed.

        Arguments:
            x, y, z: [float] Position in the ECI frame of date (km).
            dt: [float] Time of the position since the Julian date of the profile (s).

        Return:
            [float] Signed distance along the ground track (km), limited to MAX_ALONG_TRACK, or 0 without a
                track.
        """

        if not self.hasTrack():
            return 0.0

        # Rotate to the Earth-fixed frame
        theta = self.gst + OMEGA_EARTH*dt
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        xe = cos_t*x + sin_t*y
        ye = -sin_t*x + cos_t*y

        e1, e2 = self.e1, self.e2
        dist = R_MEAN_EARTH*math.atan2(xe*e2[0] + ye*e2[1] + z*e2[2], xe*e1[0] + ye*e1[1] + z*e1[2]) \
            - self.s_mid

        return min(max(dist, -MAX_ALONG_TRACK), MAX_ALONG_TRACK)



    def alongTrack(self, pos, dt):
        """ Distance along the track from its middle of positions.

        Arguments:
            pos: [ndarray] Positions in the ECI frame of date (km), shape (3,) or (N, 3).
            dt: [float or ndarray] Times of the positions since the Julian date of the profile (s).

        Return:
            [float or ndarray] Signed distances along the ground track (km), or 0 without a track.
        """

        pos = np.asarray(pos, dtype=float)
        if not self.hasTrack():
            return np.zeros(pos.shape[:-1])

        theta = self.gst + OMEGA_EARTH*np.asarray(dt, dtype=float)
        xe = np.cos(theta)*pos[..., 0] + np.sin(theta)*pos[..., 1]
        ye = -np.sin(theta)*pos[..., 0] + np.cos(theta)*pos[..., 1]
        ze = pos[..., 2]

        e1, e2 = self.e1, self.e2
        dist = R_MEAN_EARTH*np.arctan2(xe*e2[0] + ye*e2[1] + ze*e2[2], xe*e1[0] + ye*e1[1] + ze*e1[2]) \
            - self.s_mid

        return np.clip(dist, -MAX_ALONG_TRACK, MAX_ALONG_TRACK)



    def densityAtPosition(self, x, y, z, dt):
        """ Air density at one position, with the height, the distance along the track and the density in one
            call, for the drag in Python.

        Arguments:
            x, y, z: [float] Position in the ECI frame of date (km).
            dt: [float] Time of the position since the Julian date of the profile (s).

        Return:
            [float] Air density (kg/m^3), zero above DRAG_TOP_HT.
        """

        ht = geodeticHeightScalar(x, y, z)
        if ht > DRAG_TOP_HT:
            return 0.0

        dist = 0.0
        if self.hasTrack():
            dist = self.alongTrackScalar(x, y, z, dt)

        return self.densityScalar(ht, dist)



    def density(self, ht, dist=0.0):
        """ Compute the air density.

        Arguments:
            ht: [float or ndarray] Height above the ellipsoid (km).

        Keyword arguments:
            dist: [float or ndarray] Distance along the track from its middle (km). 0 by default.

        Return:
            [float or ndarray] Air density (kg/m^3), zero above DRAG_TOP_HT.
        """

        ht_m = 1000.0*np.asarray(ht, dtype=float)

        # Between the profiles along the track
        if self.node_s is not None:
            return np.where(np.asarray(ht) > DRAG_TOP_HT, 0.0, 10**self.nodeLogDensity(ht_m, dist))

        rho = atmDensTable(ht_m, self.table_ht, self.table_log10_rho)

        # Change of the log density along the track, extrapolated linearly in height beyond the table, as in
        #   densityScalar()
        if self.gradient is not None:
            i = np.clip(np.searchsorted(self.table_ht, ht_m, side='right') - 1, 0, len(self.table_ht) - 2)
            frac = (ht_m - self.table_ht[i])/(self.table_ht[i + 1] - self.table_ht[i])
            gradient = self.gradient[i] + frac*(self.gradient[i + 1] - self.gradient[i])
            rho = rho*10**(gradient*np.asarray(dist, dtype=float))

        return np.where(np.asarray(ht) > DRAG_TOP_HT, 0.0, rho)



    def nodeLogDensity(self, ht_m, dist):
        """ Log10 of the density interpolated between the profiles along the track.

        Arguments:
            ht_m: [ndarray] Heights above the ellipsoid (m).
            dist: [float or ndarray] Distances along the track from its middle (km).

        Return:
            [ndarray] Log10 of the density (kg/m^3).
        """

        ht_m, dist = np.broadcast_arrays(np.asarray(ht_m, dtype=float), np.asarray(dist, dtype=float))

        # Height interpolation, extrapolated linearly beyond the table
        i = np.clip(np.searchsorted(self.table_ht, ht_m, side='right') - 1, 0, len(self.table_ht) - 2)
        frac = (ht_m - self.table_ht[i])/(self.table_ht[i + 1] - self.table_ht[i])

        # Interpolation along the track, constant beyond the first and the last profile
        node_s = np.asarray(self.node_s)
        k = np.clip(np.searchsorted(node_s, dist, side='right') - 1, 0, len(node_s) - 2)
        w = np.clip((dist - node_s[k])/(node_s[k + 1] - node_s[k]), 0.0, 1.0)

        tables = self.node_log10_rho
        log_0 = tables[k, i] + frac*(tables[k, i + 1] - tables[k, i])
        log_1 = tables[k + 1, i] + frac*(tables[k + 1, i + 1] - tables[k + 1, i])

        return log_0 + w*(log_1 - log_0)



    def densityScalar(self, ht, dist=0.0):
        """ Compute the air density at one height, faster than density() for a single value.

        Arguments:
            ht: [float] Height above the ellipsoid (km).

        Keyword arguments:
            dist: [float] Distance along the track from its middle (km). 0 by default.

        Return:
            [float] Air density (kg/m^3), zero above DRAG_TOP_HT.
        """

        if ht > DRAG_TOP_HT:
            return 0.0

        heights = self.ht_list
        log10_rho = self.log10_rho_list

        ht_m = 1000.0*ht
        i = min(max(bisect.bisect_right(heights, ht_m) - 1, 0), len(heights) - 2)
        frac = (ht_m - heights[i])/(heights[i + 1] - heights[i])

        # Between the profiles along the track, constant beyond the first and the last one
        if self.node_lists is not None:
            node_s = self.node_s
            k = min(max(bisect.bisect_right(node_s, dist) - 1, 0), len(node_s) - 2)
            w = min(max((dist - node_s[k])/(node_s[k + 1] - node_s[k]), 0.0), 1.0)
            table_0, table_1 = self.node_lists[k], self.node_lists[k + 1]
            log_0 = table_0[i] + frac*(table_0[i + 1] - table_0[i])
            log_1 = table_1[i] + frac*(table_1[i + 1] - table_1[i])

            return 10**(log_0 + w*(log_1 - log_0))

        log_rho = log10_rho[i] + frac*(log10_rho[i + 1] - log10_rho[i])

        # The same index serves the change along the track
        if self.gradient_list is not None:
            gradient = self.gradient_list
            log_rho += (gradient[i] + frac*(gradient[i + 1] - gradient[i]))*dist

        return 10**log_rho



def dragAcceleration(pos, vel, ballistic_coeff, atmosphere, dt=0.0):
    """ Compute the acceleration by the drag of the air, which rotates with the Earth, from the drag equation
        dv/dt = -K*rho*v^2 with the ballistic coefficient K = C_d*A/(2*m) (as in wmpl.Utils.Physics and
        Docs/DragFit.md).

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km), shape (3,) or (N, 3).
        vel: [ndarray] Inertial velocities (km/s), same shape.
        ballistic_coeff: [float or ndarray] Ballistic coefficient K (m^2/kg).
        atmosphere: [AtmosphereProfile] Air density profile.

    Keyword arguments:
        dt: [float or ndarray] Time of the positions since the Julian date of the profile (s), for the change
            of the density along the track. 0 by default.

    Return:
        [ndarray] Accelerations (km/s^2), same shape as pos.
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    # Velocity relative to the air, which moves with the ground
    v_air = OMEGA_EARTH*np.stack([-pos[..., 1], pos[..., 0], np.zeros_like(pos[..., 0])], axis=-1)
    v_rel = vel - v_air
    v_rel_mag = np.linalg.norm(v_rel, axis=-1)

    rho = atmosphere.density(geodeticHeight(pos), atmosphere.alongTrack(pos, dt))

    # The density is in kg/m^3, the ballistic coefficient in m^2/kg and the speed in km/s, so the factor 1000
    #   converts the acceleration from m/s^2 per (km/s)^2 to km/s^2
    factor = -1000.0*rho*np.asarray(ballistic_coeff, dtype=float)

    return (factor*v_rel_mag)[..., None]*v_rel



def totalAcceleration(pos, vel, ballistic_coeff=None, atmosphere=None, j4=True, dt=0.0):
    """ Compute the acceleration by the gravity of the Earth and the drag of the air.

    Arguments:
        pos: [ndarray] Positions relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocities (km/s).

    Keyword arguments:
        ballistic_coeff: [float] Ballistic coefficient K (m^2/kg). None by default, which means no drag.
        atmosphere: [AtmosphereProfile] Air density profile. None by default, which means no drag.
        j4: [bool] Include the J4 term of the gravity. True by default.
        dt: [float or ndarray] Time of the positions since the Julian date of the profile (s), for the change
            of the density along the track. 0 by default.

    Return:
        [ndarray] Accelerations (km/s^2).
    """

    acc = gravityAcceleration(pos, j4=j4)

    if (ballistic_coeff is not None) and (atmosphere is not None):
        acc = acc + dragAcceleration(pos, vel, ballistic_coeff, atmosphere, dt=dt)

    return acc



def dragAccelerationScalar(x, y, z, vx, vy, vz, ballistic_coeff, atmosphere, dt=0.0):
    """ Compute the acceleration by the drag of the rotating air on one body, in plain floats for speed. It
        gives the same result as dragAcceleration().

    Arguments:
        x, y, z: [float] Position relative to the centre of the Earth (km).
        vx, vy, vz: [float] Inertial velocity (km/s).
        ballistic_coeff: [float] Ballistic coefficient K (m^2/kg).
        atmosphere: [AtmosphereProfile] Air density profile.

    Keyword arguments:
        dt: [float] Time of the position since the Julian date of the profile (s), for the change of the
            density along the track. 0 by default.

    Return:
        (ax, ay, az): [float] Acceleration (km/s^2).
    """

    rho = atmosphere.densityAtPosition(x, y, z, dt)
    if rho <= 0.0:
        return 0.0, 0.0, 0.0

    # Velocity relative to the air, which rotates with the ground
    vrx = vx + OMEGA_EARTH*y
    vry = vy - OMEGA_EARTH*x
    vrz = vz
    factor = -1000.0*rho*ballistic_coeff*math.sqrt(vrx*vrx + vry*vry + vrz*vrz)

    return factor*vrx, factor*vry, factor*vrz
