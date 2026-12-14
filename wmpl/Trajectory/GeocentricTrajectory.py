""" Trajectories of objects bound to the Earth (re-entering satellites and debris, captured natural objects):
    a fit of a path propagated under the gravity of the Earth and the drag of the air to the lines of sight of
    the stations, and the orbit around the Earth before the atmosphere.

The fit starts from the straight-line solution of the normal solver and has three drag models: a constant
ballistic coefficient K, two values with a change at a fitted time, and K changing along the track. The model
with the lowest Bayesian information criterion is used. The orbit is reported at the entry interface (122 km)
and at the previous apogee, in km and min, with formal and Monte Carlo uncertainties.

Solve an object by hand with:
    python -m wmpl.Trajectory.GeocentricTrajectory <trajectory pickle, or ECSV files>
"""

from __future__ import print_function, division, absolute_import

import argparse
import copy
import multiprocessing
import os
import time

import numpy as np
import scipy.optimize
import scipy.stats

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.GenericFunctions import solveTrajectoryGeneric
from wmpl.Rebound.GeocentricRebound import GM_SUN, BallisticCoeffModel, GeocentricPropagator, moonPositions, \
    thirdBodyPositions
from wmpl.Rebound.REBOUND import HILL_RADII_AU
from wmpl.Trajectory.GeocentricForces import GM_EARTH, OMEGA_EARTH, AtmosphereProfile
from wmpl.Utils.Math import hermiteInterpolate, rotationMatrixZ
from wmpl.Utils.OSTools import mkdirP
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import cartesian2Geo, eciDateToJ2000, eciToEcef, geodeticHeight, jd2Date, \
    jd2LST


# Height of the entry interface, at which the speed and the orbit before the atmosphere are reported (km)
ENTRY_INTERFACE_HT = 122.0

# Scale of the residuals of the robust fit, in units of the noise of a station
ROBUST_SCALE = 3.0

# Range of the fitted ballistic coefficient K of the drag equation dv/dt = -K*rho*v^2 (m^2/kg)
K_MIN = 5e-6
K_MAX = 0.5

# Ballistic coefficients tried for the starting value of the fit (m^2/kg)
K_SCAN = K_MAX*10**(-np.arange(0.0, 4.01, 0.5))

# Width of the prior which ties the two ballistic coefficients together (dex), which only matters when the
#   measurements do not constrain one of them
K_PRIOR_DEX = 1.0

# Width of the smooth change between the two ballistic coefficients, as a fraction of the observed time, and
#   the smallest width (s). The change takes about four widths, so it is close to a step, as at a
#   fragmentation
SWITCH_WIDTH_FRAC = 0.005
SWITCH_WIDTH_MIN = 0.05

# Starting times of the change between the two ballistic coefficients, as fractions of the observed time
SWITCH_STARTS = [0.25, 0.5, 0.75]

# Starting ratios of the second ballistic coefficient to the first one, which differ from 1 so the time of the
#   change moves the path from the start
SWITCH_COEFF_RATIOS = [3.0, 1.0/3]

# The second best start of the two coefficients is also fitted if its cost is below this factor times the best
SWITCH_SCORE_CLOSE = 1.1

# Two fits with a constant ballistic coefficient end at the same state if their positions (km), velocities
#   (km/s) and log10 of the coefficients differ by less than these
SAME_STATE_POS = 0.01
SAME_STATE_VEL = 1e-5
SAME_STATE_LOG_COEFF = 0.01

# Largest change of the ballistic coefficient over the observed time of an ablating object (dex)
MAX_ABLATION_DEX = 2.0

# Largest timing offset of a station (s)
MAX_OFFSET = 1.0

# Number of propagated paths kept by a fit, more than the parameters other than the timing offsets, so the
#   path of the unchanged parameters is still kept when the finite differences reach the timing offsets
GRID_CACHE_SIZE = 16

# Largest number of evaluations of a fit
MAX_EVALUATIONS = 500

# Relative step of the finite differences of the fit, large enough that the change of the path is well above
#   the precision of the propagation with strong drag
FIT_DIFF_STEP = 1e-5

# Tolerance of the change of the parameters which ends the fit, relative to the norm of all parameters, which
#   the position in km dominates, so it has to be small for the ballistic coefficient to converge
FIT_XTOL = 1e-12

# Fractions of the observed time of the early parts of the track, fitted one after the other from the
#   straight-line state, which give a second starting state for a long curved track
EARLY_TRACK_FRACS = [0.25, 0.5]

# Largest change of the position (km) and of the velocity (km/s) of a fit from its starting state, which
#   keeps a fit from a poor start from running away
MAX_POS_CHANGE = 1000.0
MAX_VEL_CHANGE = 5.0

# Number of Monte Carlo runs
MC_RUNS = 100

# Longest time to propagate back to the previous apogee, in osculating periods at the entry interface
APOGEE_SEARCH_PERIODS = 1.2

# Longest time to propagate back to the previous apogee (days), beyond which it is not searched for, as for an
#   orbit close to the escape velocity
APOGEE_SEARCH_MAX_DAYS = 10.0

# Shortest step (s) and number of steps per period of the propagation back to the previous apogee
APOGEE_SEARCH_STEP = 10.0
APOGEE_SEARCH_POINTS = 500

# A station is rejected if its RMS residual is more than this factor times the median of the other stations,
#   and above this residual (arcsec)
STATION_REJECT_FACTOR = 3.0
STATION_REJECT_MIN_RMS = 60.0

# Astronomical unit (km)
AU_KM = 149597870.7

# Hill radius of the Earth (km), a*(m_Earth/(3*M_Sun))^(1/3) with a = 1 AU, about 0.01 AU
HILL_RADIUS_EARTH = AU_KM*(GM_EARTH/(3*GM_SUN))**(1.0/3)

# Text of the flag of an object which meets the temporary capture criterion
CAPTURE_FLAG = "possible temporarily captured object (Granvik et al. 2012)"

# Mean radius of the Moon (km)
MOON_RADIUS = 1737.4

# Hill radius of the Moon relative to the Earth (km), the one of the close encounters of wmpl.Rebound.REBOUND
LUNAR_HILL_RADIUS = HILL_RADII_AU['Luna']*AU_KM

# A close encounter with the Moon is a passage within this many of its Hill radii, as in wmpl.Rebound.REBOUND
ENCOUNTER_N_HILL = 3.0

# Longest time to propagate back to search for close encounters (days). Temporarily captured objects stay
#   bound to the Earth for about 9 months on average (Granvik et al. 2012), and the chaos of repeated lunar
#   encounters makes the path uncertain long before a year
ENCOUNTER_DAYS = 365.0

# Distance of the Moon at its perigee (km). An orbit whose apogee stays this far minus ENCOUNTER_N_HILL lunar
#   Hill radii from the Moon cannot pass it closely, and is searched over one revolution only
MOON_PERIGEE_DISTANCE = 356400.0

# Time over which the closest approach is found again with a fine step, around the closest point of the
#   backward path (number of the stored steps on each side), and the number of the fine steps
ENCOUNTER_REFINE_STEPS = 2
ENCOUNTER_REFINE_POINTS = 400

# Step of the stored backward path, against which the Monte Carlo paths are compared (days)
ENCOUNTER_TRACK_STEP = 0.25

# A Monte Carlo path stays coherent with the nominal one while it is closer to it than this (km)
COHERENCE_LIMIT = LUNAR_HILL_RADIUS

# Names of the drag models
DRAG_MODEL_NAMES = {'constant': "constant K", 'two_values': "two K values", \
    'along_track': "K changing along the track"}

# Labels of the ballistic coefficients of each drag model
COEFF_LABELS = {'constant': ["K"], 'two_values': ["K before the change", "K after the change"], \
    'along_track': ["K at the beginning", "K at the end"]}

# Quantities with formal uncertainties at the entry interface
FORMAL_KEYS = ['speed', 'speed_ground', 'entry_angle', 'entry_angle_ground', 'a', 'e', 'i', 'node', 'peri', \
    'true_anomaly', 'perigee_ht', 'apogee_ht', 'period', 'mean_motion']

# Quantities with Monte Carlo uncertainties
REPORT_KEYS = FORMAL_KEYS + ['lat', 'lon', 'ht']

# Quantities which are angles in degrees, wrapped at 360
ANGLE_KEYS = ['node', 'peri', 'true_anomaly', 'lon']

# Lines of the report: key, label, unit, format
REPORT_LINES = [
    ('speed', "Speed (inertial)", "km/s", "{:.4f}"),
    ('speed_ground', "Speed (relative to ground)", "km/s", "{:.4f}"),
    ('entry_angle', "Flight path angle (inertial)", "deg", "{:.4f}"),
    ('entry_angle_ground', "Flight path angle (ground)", "deg", "{:.4f}"),
    ('a', "Semi-major axis a", "km", "{:.2f}"),
    ('e', "Eccentricity e", "", "{:.6f}"),
    ('i', "Inclination i", "deg", "{:.4f}"),
    ('node', "Ascending node", "deg", "{:.4f}"),
    ('peri', "Argument of perigee", "deg", "{:.4f}"),
    ('true_anomaly', "True anomaly", "deg", "{:.4f}"),
    ('perigee_ht', "Perigee height", "km", "{:.2f}"),
    ('apogee_ht', "Apogee height", "km", "{:.2f}"),
    ('period', "Period", "min", "{:.3f}"),
    ('mean_motion', "Mean motion", "rev/day", "{:.5f}"),
    ]



def geocentricElements(pos, vel):
    """ Compute the osculating orbital elements around the Earth of a state, with distances in km.

    Arguments:
        pos: [ndarray] Position relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocity (km/s).

    Return:
        [dict] Semi-major axis 'a' (km, negative for an unbound orbit), eccentricity 'e', inclination 'i',
            longitude of the ascending node 'node', argument of perigee 'peri' and true anomaly 'true_anomaly'
            (deg, in the equatorial frame of date), perigee and apogee heights above the ellipsoid
            'perigee_ht' and 'apogee_ht' (km, the apogee is None for an unbound orbit), period 'period' (min)
            and mean motion 'mean_motion' (rev/day), both None for an unbound orbit, and the speed 'speed'
            (km/s).
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    r = np.linalg.norm(pos)
    v = np.linalg.norm(vel)
    h_vec = np.cross(pos, vel)
    h = np.linalg.norm(h_vec)
    node_vec = np.cross([0.0, 0.0, 1.0], h_vec)
    e_vec = np.cross(vel, h_vec)/GM_EARTH - pos/r
    e = np.linalg.norm(e_vec)

    energy = v**2/2 - GM_EARTH/r
    a = -GM_EARTH/(2*energy)

    incl = np.degrees(np.arccos(h_vec[2]/h))

    node = np.degrees(np.arctan2(node_vec[1], node_vec[0]))%360

    # Angles from the node, with the direction of motion given by the angular momentum
    peri = np.degrees(np.arctan2(np.dot(np.cross(node_vec, e_vec), h_vec)/h, np.dot(node_vec, e_vec)))%360
    true_anomaly = np.degrees(np.arctan2(np.dot(np.cross(e_vec, pos), h_vec)/h, np.dot(e_vec, pos)))%360

    # Heights of the perigee and apogee points above the ellipsoid
    p = h**2/GM_EARTH
    e_dir = e_vec/e if e > 0 else pos/r
    perigee_ht = float(geodeticHeight(e_dir*p/(1 + e)))
    apogee_ht = None
    period = None
    mean_motion = None
    if e < 1:
        apogee_ht = float(geodeticHeight(-e_dir*p/(1 - e)))
        period = 2*np.pi*np.sqrt(a**3/GM_EARTH)/60.0
        mean_motion = 1440.0/period

    return {'a': a, 'e': e, 'i': incl, 'node': node, 'peri': peri, 'true_anomaly': true_anomaly, \
        'perigee_ht': perigee_ht, 'apogee_ht': apogee_ht, 'period': period, 'mean_motion': mean_motion, \
        'speed': v}



class GeocentricMeasurements(object):
    def __init__(self, traj, include_ignored=False, exclude_stations=None):
        """ Measurements of the stations taken from a Trajectory object, in the units of the geocentric fit.

        Arguments:
            traj: [Trajectory object] Trajectory with the observations infilled. The times are taken from the
                Julian dates of the points, so a trajectory solved or not can be given.

        Keyword arguments:
            include_ignored: [bool] Also use the stations and points the straight-line solver ignored, which
                may only be off its straight line. False by default.
            exclude_stations: [list] IDs of stations not to use. None by default.
        """

        self.jd_ref = None
        self.stations = []

        if exclude_stations is None:
            exclude_stations = []

        # Timing offsets the straight-line solver already added to the times of each station
        time_diffs = getattr(traj, 'time_diffs_final', None)
        if (time_diffs is None) or (len(time_diffs) != len(traj.observations)):
            time_diffs = np.zeros(len(traj.observations))
        straight_offsets = {id(obs): float(t_diff) for obs, t_diff in zip(traj.observations, time_diffs)}

        observations = [obs for obs in traj.observations if (include_ignored or (not obs.ignore_station)) \
            and (str(obs.station_id) not in exclude_stations)]

        def _used(obs):
            if include_ignored:
                return np.ones(len(obs.JD_data), dtype=bool)
            return obs.ignore_list == 0

        self.jd_ref = min([np.min(obs.JD_data[_used(obs)]) for obs in observations if np.any(_used(obs))])

        for obs in observations:

            used = _used(obs)
            if np.count_nonzero(used) < 2:
                continue

            self.stations.append({'station_id': str(obs.station_id), \
                'times': (obs.JD_data[used] - self.jd_ref)*86400.0, \
                'stat_pos': obs.stat_eci_los[used]/1000.0, \
                'meas_dir': obs.meas_eci_los[used], \
                'lat': float(obs.lat), 'lon': float(obs.lon), 'ele': float(obs.ele), \
                'straight_offset': straight_offsets[id(obs)]})



    def subset(self, t_max):
        """ Make a copy with only the measurements up to the given time.

        Arguments:
            t_max: [float] Latest time to keep (s from jd_ref).

        Return:
            [GeocentricMeasurements] The copy, without the stations with fewer than 3 points before t_max.
        """

        sub = copy.copy(self)
        sub.stations = []
        for stat in self.stations:
            keep = stat['times'] <= t_max
            if np.count_nonzero(keep) < 3:
                continue

            new_stat = dict(stat)
            for key in ['times', 'stat_pos', 'meas_dir']:
                new_stat[key] = stat[key][keep]

            sub.stations.append(new_stat)

        return sub



    def withDirections(self, directions):
        """ Make a copy with other measured directions, e.g. resampled ones of a Monte Carlo run.

        Arguments:
            directions: [list] Unit direction vectors of each station, shape (N, 3), in the same order and
                frame as the measured ones.

        Return:
            [GeocentricMeasurements] The copy.
        """

        new = copy.copy(self)
        new.stations = []
        for stat, dirs in zip(self.stations, directions):
            new_stat = dict(stat)
            new_stat['meas_dir'] = dirs
            new.stations.append(new_stat)

        return new



    def timeRange(self):
        """ Earliest and latest time of the measurements.

        Return:
            (t_min, t_max): [float] Times from jd_ref (s).
        """

        all_times = np.concatenate([stat['times'] for stat in self.stations])

        return np.min(all_times), np.max(all_times)



class GeocentricFit(object):
    def __init__(self, measurements, atmosphere, n_coeff=1, ablation=False, fit_offsets=True, j4=True):
        """ Fit of a path propagated under the gravity of the Earth and the drag of the air to the measured
            lines of sight.

        Arguments:
            measurements: [GeocentricMeasurements] Measurements of the stations.
            atmosphere: [AtmosphereProfile] Air density profile.

        Keyword arguments:
            n_coeff: [int] Number of values of the ballistic coefficient, 1 for a constant one, or 2 for one
                which changes smoothly at a fitted time, as after a fragmentation. 1 by default.
            ablation: [bool] With one value, let the logarithm of the ballistic coefficient change linearly
                over the observed time, as for an object which loses mass. It is constant before the observed
                part. False by default.
            fit_offsets: [bool] Fit the timing offsets of the stations other than the first one. True by
                default.
            j4: [bool] Include the J4 term of the gravity. True by default.
        """

        self.measurements = measurements
        self.atmosphere = atmosphere
        if ablation and (n_coeff != 1):
            raise ValueError("The ablation is only fitted with one ballistic coefficient")

        self.n_coeff = n_coeff
        self.ablation = ablation
        self.fit_offsets = fit_offsets
        self.j4 = j4

        self.t_min, self.t_max = measurements.timeRange()
        self.t_ref = self.t_min
        self.switch_width = max(SWITCH_WIDTH_MIN, SWITCH_WIDTH_FRAC*(self.t_max - self.t_min))

        # Number of parameters of the ballistic coefficient, one value (and its change by ablation) or two
        #   values and the time of the change
        if n_coeff == 1:
            self.n_coeff_params = 2 if ablation else 1
        else:
            self.n_coeff_params = 3

        # Noise of each station (rad), updated from the residuals
        self.station_sigma = np.full(len(measurements.stations), np.radians(1.0/3600))

        self.params = None
        self.result = None
        self.grid_cache = {}
        self.n_evaluations = 0
        self.runtime = None
        self.success = False



    def unpack(self, params):
        """ Split the parameters of the fit.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            (pos, vel, coeffs, offsets): State at t_ref (km, km/s), ballistic coefficients K (m^2/kg) and
                timing offsets of the stations (s), the first one being 0. With ablation, the ballistic
                coefficients are the ones at the beginning and at the end of the observed part.
        """

        pos = params[0:3]
        vel = params[3:6]
        coeffs = 10**params[6:6 + self.n_coeff]
        if self.ablation:
            coeffs = np.array([10**params[6], 10**(params[6] + params[7])])

        offsets = np.zeros(len(self.measurements.stations))
        if self.fit_offsets:
            offsets[1:] = params[6 + self.n_coeff_params:]

        return pos, vel, coeffs, offsets



    def switchTime(self, params):
        """ Time of the change between the two ballistic coefficients (s), or None for a constant one. """

        if self.n_coeff == 1:
            return None

        return params[8]



    def propagator(self, params, third_bodies=False):
        """ Make the propagator with the ballistic coefficient given by the parameters.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Keyword arguments:
            third_bodies: [bool] Include the tides of the Moon and the Sun, for long propagations. False by
                default.

        Return:
            [GeocentricPropagator] The propagator.
        """

        if self.ablation:

            # Change the logarithm of the coefficient linearly over the observed time only
            ballistic_coeff = BallisticCoeffModel('linear', params[6], slope=params[7], t_ref=self.t_ref, \
                duration=self.t_max - self.t_min)

        elif self.n_coeff == 1:
            ballistic_coeff = BallisticCoeffModel('constant', params[6])

        else:

            # Change the logarithm of the coefficient smoothly, so the fit can move the time of the change
            ballistic_coeff = BallisticCoeffModel('switch', params[6], log_coeff_2=params[7], \
                t_switch=params[8], width=self.switch_width)

        return GeocentricPropagator(atmosphere=self.atmosphere, ballistic_coeff=ballistic_coeff, \
            j4=self.j4, third_bodies=third_bodies, jd_ref=self.measurements.jd_ref)



    def modelGrid(self, params):
        """ Propagate the path of the parameters over the observed time, widened by the largest timing offset,
            and keep it for the parameters which differ only in the timing offsets. The changes of the timing
            offsets in the finite differences of the fit are then a shift of the times along the same
            propagated path.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            (grid_t, grid_pos, grid_vel): [ndarray] Times (s), positions (km) and velocities (km/s) of the
                path.
        """

        key = np.asarray(params[:6 + self.n_coeff_params], dtype=np.float64).tobytes()
        if key in self.grid_cache:
            return self.grid_cache[key]

        pos, vel, _, _ = self.unpack(params)
        grid = self.propagator(params).stateGrid(pos, vel, self.t_ref, self.t_min - MAX_OFFSET, \
            self.t_max + MAX_OFFSET)

        # Keep only the latest paths
        if len(self.grid_cache) >= GRID_CACHE_SIZE:
            self.grid_cache.pop(next(iter(self.grid_cache)))

        self.grid_cache[key] = grid

        return grid



    def modelPositions(self, params, times):
        """ Positions of the path of the parameters at the given times.

        Arguments:
            params: [ndarray] Parameters of the fit.
            times: [ndarray] Times within the observed time widened by MAX_OFFSET (s).

        Return:
            [ndarray] Positions (km), shape (N, 3).
        """

        grid_t, grid_pos, grid_vel = self.modelGrid(params)

        return hermiteInterpolate(grid_t, grid_pos, grid_vel, times)[0]



    def __getstate__(self):
        """ Leave the kept paths out of a pickle. """

        state = dict(self.__dict__)
        state['grid_cache'] = {}

        return state



    def losResiduals(self, params, weighted=True):
        """ Compute the residuals of the lines of sight: the component of the direction to the model position
            perpendicular to the measured direction, for every point.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Keyword arguments:
            weighted: [bool] Divide by the noise of the station. True by default.

        Return:
            [ndarray] Residuals (rad, or in units of the noise), three per point.
        """

        self.n_evaluations += 1

        _, _, _, offsets = self.unpack(params)

        # A station whose clock is ahead measured the object at an earlier time
        true_times = [stat['times'] - off for stat, off in zip(self.measurements.stations, offsets)]
        model_pos = self.modelPositions(params, np.concatenate(true_times))

        res_list = []
        i = 0
        for stat, off, sigma in zip(self.measurements.stations, offsets, self.station_sigma):

            n = len(stat['times'])

            # Rotate the station and the measured directions, which were computed from the local horizontal
            #   coordinates at the recorded time, back to the true time of the measurements
            rot = rotationMatrixZ(-OMEGA_EARTH*off)
            stat_pos = stat['stat_pos'].dot(rot)
            meas = stat['meas_dir'].dot(rot)

            model_dir = model_pos[i:i + n] - stat_pos
            model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
            perp = model_dir - np.sum(model_dir*meas, axis=1)[:, None]*meas

            res_list.append((perp/sigma if weighted else perp).ravel())
            i += n

        return np.concatenate(res_list)



    def modelDirections(self, params):
        """ Compute the directions from the stations to the model positions, in the frame of the measured
            directions at the recorded times.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [list] Unit direction vectors of each station, shape (N, 3).
        """

        _, _, _, offsets = self.unpack(params)

        true_times = [stat['times'] - off for stat, off in zip(self.measurements.stations, offsets)]
        model_pos = self.modelPositions(params, np.concatenate(true_times))

        directions = []
        i = 0
        for stat, off in zip(self.measurements.stations, offsets):

            n = len(stat['times'])

            # The direction at the true time, rotated forward to the recorded time as the measured ones are
            rot = rotationMatrixZ(-OMEGA_EARTH*off)
            model_dir = model_pos[i:i + n] - stat['stat_pos'].dot(rot)
            model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
            directions.append(model_dir.dot(rot.T))
            i += n

        return directions



    def residuals(self, params):
        """ Compute the weighted residuals of the fit: those of the lines of sight, and for two ballistic
            coefficients the prior which ties them together.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] Residuals in units of their noise.
        """

        res = self.losResiduals(params)

        if self.n_coeff == 2:
            res = np.append(res, (params[6] - params[7])/K_PRIOR_DEX)

        return res



    def stationResidualsRMS(self, params):
        """ Compute the angular RMS residual of every station.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] RMS residuals (rad).
        """

        res = self.losResiduals(params, weighted=False)

        rms = []
        i = 0
        for stat in self.measurements.stations:
            n = 3*len(stat['times'])
            rms.append(np.sqrt(np.sum(res[i:i + n]**2)/len(stat['times'])))
            i += n

        return np.array(rms)



    def bic(self, params=None):
        """ Compute the Bayesian information criterion of the fit, with a Gaussian noise of the lines of sight
            whose variance is unknown and different for each station. Of several models fitted to the same
            measurements, the one with the lowest value is preferred.

        Keyword arguments:
            params: [ndarray] Parameters of the fit. None by default, in which case the fitted ones are used.

        Return:
            [float] The criterion.
        """

        if params is None:
            params = self.params

        res = self.losResiduals(params, weighted=False)

        # Each line of sight has two independent components perpendicular to it
        bic = 0.0
        n_total = 0
        i = 0
        for stat in self.measurements.stations:
            n = 2*len(stat['times'])
            rss = np.sum(res[i:i + 3*len(stat['times'])]**2)
            bic += n*np.log(rss/n)
            n_total += n
            i += 3*len(stat['times'])

        # The fitted parameters and the noise of each station
        n_params = len(params) + len(self.measurements.stations)

        return bic + n_params*np.log(n_total)



    def bounds(self, params):
        """ Bounds of the parameters: the state within MAX_POS_CHANGE and MAX_VEL_CHANGE of its starting
            value, the ballistic coefficients, the time of the change and the offsets.

        Arguments:
            params: [ndarray] Starting parameters.

        Return:
            (lower, upper): [ndarray] Lower and upper bounds.
        """

        n_params = 6 + self.n_coeff_params + (len(self.measurements.stations) - 1 if self.fit_offsets else 0)
        lower = np.full(n_params, -np.inf)
        upper = np.full(n_params, np.inf)

        lower[0:3] = params[0:3] - MAX_POS_CHANGE
        upper[0:3] = params[0:3] + MAX_POS_CHANGE
        lower[3:6] = params[3:6] - MAX_VEL_CHANGE
        upper[3:6] = params[3:6] + MAX_VEL_CHANGE

        lower[6:6 + self.n_coeff] = np.log10(K_MIN)
        upper[6:6 + self.n_coeff] = np.log10(K_MAX)

        if self.ablation:
            lower[7] = -MAX_ABLATION_DEX
            upper[7] = MAX_ABLATION_DEX

        if self.n_coeff == 2:
            margin = 0.1*(self.t_max - self.t_min)
            lower[8] = self.t_min + margin
            upper[8] = self.t_max - margin

        lower[6 + self.n_coeff_params:] = -MAX_OFFSET
        upper[6 + self.n_coeff_params:] = MAX_OFFSET

        return lower, upper



    def solve(self, params, loss):
        """ Run the least squares fit from the given parameters.

        Arguments:
            params: [ndarray] Starting parameters.
            loss: [str] Loss function of scipy.optimize.least_squares, 'linear' or 'huber'.

        Return:
            [OptimizeResult] The result.
        """

        lower, upper = self.bounds(params)
        params = np.clip(params, lower + 1e-9, upper - 1e-9)

        # Scale of the parameters for the trust region
        if self.n_coeff == 2:
            coeff_scale = [0.3, 0.3, 1.0]
        else:
            coeff_scale = [0.3]*self.n_coeff_params

        x_scale = np.array([1.0]*3 + [0.01]*3 + coeff_scale + [0.05]*(len(params) - 6 - self.n_coeff_params))

        return scipy.optimize.least_squares(self.residuals, params, x_scale=x_scale, loss=loss, \
            f_scale=ROBUST_SCALE, diff_step=FIT_DIFF_STEP, xtol=FIT_XTOL, max_nfev=MAX_EVALUATIONS, \
            bounds=(lower, upper))



    def updateNoise(self, params):
        """ Take the RMS residual of each station as its noise. """

        self.station_sigma = np.maximum(self.stationResidualsRMS(params), np.radians(1.0/3600))



    def fit(self, pos, vel, ballistic_coeff=None, offsets=None, single=None, start_params=None):
        """ Fit the path, starting from the given state.

        Arguments:
            pos: [ndarray] Initial position at t_ref (km).
            vel: [ndarray] Initial velocity at t_ref (km/s).

        Keyword arguments:
            ballistic_coeff: [float] Initial ballistic coefficient K (m^2/kg). None by default, in which case
                the one of K_SCAN which fits best with the initial state is taken.
            offsets: [ndarray] Initial timing offsets of the stations (s). None by default, which means zero.
            single: [GeocentricFit] With two ballistic coefficients or with ablation, a finished fit with a
                constant one to start from, instead of fitting it here. None by default.
            start_params: [ndarray] With two ballistic coefficients or with ablation, parameters of the model
                with a constant one to start from instead of those of the single fit, which still gives the
                noise of the stations. None by default.

        Return:
            self
        """

        t_start = time.time()

        if offsets is None:
            offsets = np.zeros(len(self.measurements.stations))

        # With two ballistic coefficients or with ablation, start from the fit with a constant one
        if (self.n_coeff == 2) or self.ablation:
            if single is None:
                single = GeocentricFit(self.measurements, self.atmosphere, n_coeff=1, \
                    fit_offsets=self.fit_offsets, j4=self.j4).fit(pos, vel, ballistic_coeff=ballistic_coeff, \
                    offsets=offsets)
                self.n_evaluations += single.n_evaluations

            self.station_sigma = single.station_sigma.copy()

            if start_params is None:
                start_params = single.params

            if self.ablation:
                self.fitAblation(start_params)
            else:
                self.fitTwoCoefficients(start_params)

        else:
            self.fitOneCoefficient(pos, vel, ballistic_coeff, offsets)

        self.runtime = time.time() - t_start

        return self



    def fitOneCoefficient(self, pos, vel, ballistic_coeff, offsets):
        """ Fit with a constant ballistic coefficient: a least squares fit with equal weights from the
            starting state, then a robust fit with the noise of each station taken from the residuals.

        Arguments:
            pos: [ndarray] Initial position at t_ref (km).
            vel: [ndarray] Initial velocity at t_ref (km/s).
            ballistic_coeff: [float] Initial ballistic coefficient K (m^2/kg), or None to scan K_SCAN.
            offsets: [ndarray] Initial timing offsets of the stations (s).
        """

        def _params(coeff_start):
            params = list(pos) + list(vel) + [np.log10(coeff_start)]
            if self.fit_offsets:
                params += list(offsets[1:])
            return np.array(params, dtype=float)

        # Take the ballistic coefficient which fits best with the initial state
        if ballistic_coeff is None:
            costs = [np.sum(self.residuals(_params(coeff_scan))**2) for coeff_scan in K_SCAN]
            ballistic_coeff = K_SCAN[int(np.argmin(costs))]

        result = self.solve(_params(ballistic_coeff), 'linear')

        self.updateNoise(result.x)
        result = self.solve(result.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.result = result
        self.success = result.success



    def fitAblation(self, single_params):
        """ Fit with a ballistic coefficient which changes by ablation, starting from the fit with a constant
            one.

        Arguments:
            single_params: [ndarray] Parameters of the fit with a constant ballistic coefficient.
        """

        params = np.concatenate([single_params[:7], [0.0], single_params[7:]])
        result = self.solve(params, 'huber')

        self.updateNoise(result.x)
        result = self.solve(result.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.result = result
        self.success = result.success



    def fitTwoCoefficients(self, single_params):
        """ Fit with two ballistic coefficients, starting from the fit with one. The starting times of the
            change and ratios of the two coefficients are scored by the robust cost of their residuals, and
            only the best one is fitted, or the best two if their costs are close, keeping the better fit.

        Arguments:
            single_params: [ndarray] Parameters of the fit with one ballistic coefficient.
        """

        # Score the starting points with one evaluation each
        starts = []
        for frac in SWITCH_STARTS:
            for ratio in SWITCH_COEFF_RATIOS:

                t_switch = self.t_min + frac*(self.t_max - self.t_min)
                params = np.concatenate([single_params[:7], [single_params[6] + np.log10(ratio), t_switch], \
                    single_params[7:]])
                lower, upper = self.bounds(params)
                params = np.clip(params, lower + 1e-9, upper - 1e-9)
                starts.append((robustCost(self.residuals(params), ROBUST_SCALE), params))

        starts.sort(key=lambda start: start[0])
        chosen = [starts[0]]
        if starts[1][0] < SWITCH_SCORE_CLOSE*starts[0][0]:
            chosen.append(starts[1])

        best = None
        for _, params in chosen:
            result = self.solve(params, 'huber')
            if (best is None) or (result.cost < best.cost):
                best = result

        # Refit the best one with the noise from its residuals
        self.updateNoise(best.x)
        result = self.solve(best.x, 'huber')

        self.updateNoise(result.x)
        self.params = result.x
        self.result = result
        self.success = result.success



    def refit(self, params, station_sigma):
        """ Fit again from the given parameters with the given noise of the stations, e.g. a Monte Carlo run
            from the nominal solution.

        Arguments:
            params: [ndarray] Starting parameters, of the same model.
            station_sigma: [ndarray] Noise of each station (rad).

        Return:
            self
        """

        t_start = time.time()

        self.station_sigma = np.array(station_sigma, dtype=float)
        result = self.solve(params, 'huber')

        self.params = result.x
        self.result = result
        self.success = result.success
        self.runtime = time.time() - t_start

        return self



    def covariance(self):
        """ Formal covariance of the fitted parameters from the Jacobian of the weighted residuals, scaled by
            the reduced chi-square, as each line of sight has two independent components of the noise.

        Return:
            [ndarray] Covariance matrix, in the units of the parameters, or None if it cannot be inverted.
        """

        jac = self.result.jac

        try:
            cov = np.linalg.inv(jac.T.dot(jac))
        except np.linalg.LinAlgError:
            return None

        # Each point has two independent residual components
        n_points = sum([len(stat['times']) for stat in self.measurements.stations])
        dof = max(2*n_points - len(self.params), 1)
        chi2_red = np.sum(self.losResiduals(self.params)**2)/dof

        return cov*chi2_red



    def stateAt(self, t):
        """ State of the fitted path at the given time.

        Arguments:
            t: [float] Time from the reference Julian date of the measurements (s).

        Return:
            (pos, vel): [ndarray] Position (km) and velocity (km/s).
        """

        pos, vel, _, _ = self.unpack(self.params)
        pos_t, vel_t = self.propagator(self.params).statesAtTimes(pos, vel, self.t_ref, np.array([t]))

        return pos_t[0], vel_t[0]



    def entryState(self, height=ENTRY_INTERFACE_HT, t_limit=3600.0):
        """ Propagate the fitted path backward to the entry interface, with the ballistic coefficient fitted
            at the beginning of the observed part.

        Keyword arguments:
            height: [float] Height of the entry interface (km). ENTRY_INTERFACE_HT by default.
            t_limit: [float] Longest time to propagate backward (s). 3600 by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) at the entry interface, or None if the
                path does not reach that height.
        """

        pos, vel, _, _ = self.unpack(self.params)

        return self.propagator(self.params).heightCrossing(pos, vel, self.t_ref, height, self.t_ref - t_limit)



def stateQuantities(pos, vel, jd):
    """ Compute the quantities reported for a state: the osculating elements, the speeds and entry angles in
        the inertial frame and relative to the ground, and the location.

    Arguments:
        pos: [ndarray] Position relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocity (km/s).
        jd: [float] Julian date of the state.

    Return:
        [dict] The elements of geocentricElements(), 'speed_ground' (km/s), 'entry_angle' and
            'entry_angle_ground' (deg below the local horizontal), 'lat' and 'lon' (deg), 'ht' (km above the
            ellipsoid), 'bound' (bool), the Julian date 'jd' and the state 'pos' and 'vel' (km, km/s, ECI of
            date).
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    out = geocentricElements(pos, vel)

    # Velocity relative to the ground, which rotates with the Earth
    vel_ground = vel - OMEGA_EARTH*np.array([-pos[1], pos[0], 0.0])
    out['speed_ground'] = float(np.linalg.norm(vel_ground))

    lat, lon, _ = cartesian2Geo(jd, *(1000.0*pos))

    # The local vertical is the normal of the ellipsoid, turned to the inertial frame by the local sidereal
    #   time
    lst = np.radians(jd2LST(jd, np.degrees(lon))[0])
    up = np.array([np.cos(lat)*np.cos(lst), np.cos(lat)*np.sin(lst), np.sin(lat)])

    # Angles below the local horizontal
    out['entry_angle'] = float(np.degrees(np.arcsin(-np.dot(up, vel)/np.linalg.norm(vel))))
    out['entry_angle_ground'] = float(np.degrees(np.arcsin(-np.dot(up, vel_ground)/out['speed_ground'])))
    out['lat'] = float(np.degrees(lat))
    out['lon'] = float(np.degrees(lon))
    out['ht'] = float(geodeticHeight(pos))

    out['bound'] = bool(out['e'] < 1)
    out['jd'] = jd
    out['pos'] = pos
    out['vel'] = vel

    return out



def previousApogee(fit, t_entry, pos_entry, vel_entry, period):
    """ Propagate the fitted path from the entry interface back to the previous apogee, with the tides of the
        Moon and the Sun and the drag of the air.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).
        period: [float] Osculating period at the entry interface (min).

    Return:
        (t, pos, vel): Time (s), position (km) and velocity (km/s) at the previous apogee, or None if it is
            not found within APOGEE_SEARCH_PERIODS periods or APOGEE_SEARCH_MAX_DAYS.
    """

    period_s = 60.0*period
    step = max(APOGEE_SEARCH_STEP, period_s/APOGEE_SEARCH_POINTS)

    search_time = min(APOGEE_SEARCH_PERIODS*period_s, 86400.0*APOGEE_SEARCH_MAX_DAYS)

    return fit.propagator(fit.params, third_bodies=True).apsisCrossing(pos_entry, vel_entry, t_entry, \
        t_entry - search_time, step=step)



def solutionQuantities(fit, find_apogee=True):
    """ Compute the reported quantities of a fit: at the entry interface, at the previous apogee, and the
        ballistic coefficient.

    Arguments:
        fit: [GeocentricFit] The fit.

    Keyword arguments:
        find_apogee: [bool] Propagate back to the previous apogee. True by default.

    Return:
        [dict] 'entry' and 'apogee' (None if unbound or not found) from stateQuantities(), the ballistic
            coefficients 'coeffs' (m^2/kg), the time of their change 't_switch' (s, or None), or None if the
            fitted path does not reach the entry interface.
    """

    jd_ref = fit.measurements.jd_ref

    entry = fit.entryState()
    if entry is None:
        return None

    t_entry, pos_entry, vel_entry = entry
    out = {'entry': stateQuantities(pos_entry, vel_entry, jd_ref + t_entry/86400.0), 'apogee': None, \
        'coeffs': [float(k) for k in fit.unpack(fit.params)[2]], 't_switch': fit.switchTime(fit.params)}

    if find_apogee and out['entry']['bound']:
        apogee = previousApogee(fit, t_entry, pos_entry, vel_entry, out['entry']['period'])
        if apogee is not None:
            out['apogee'] = stateQuantities(apogee[1], apogee[2], jd_ref + apogee[0]/86400.0)

    return out



def resampleDirections(directions, station_sigma, rng):
    """ Add Gaussian noise to unit direction vectors, in the two directions perpendicular to each one.

    Arguments:
        directions: [list] Unit direction vectors of each station, shape (N, 3).
        station_sigma: [ndarray] RMS angular noise of each station (rad), split equally between the two
            perpendicular directions.
        rng: [Generator] Random number generator.

    Return:
        [list] The noisy unit direction vectors.
    """

    noisy = []
    for dirs, sigma in zip(directions, station_sigma):

        # Two unit vectors perpendicular to each direction
        ref = np.where(np.abs(dirs[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
        perp_1 = np.cross(dirs, ref)
        perp_1 /= np.linalg.norm(perp_1, axis=1)[:, None]
        perp_2 = np.cross(dirs, perp_1)

        scale = sigma/np.sqrt(2)
        new = dirs + rng.normal(0.0, scale, (len(dirs), 1))*perp_1 \
            + rng.normal(0.0, scale, (len(dirs), 1))*perp_2
        noisy.append(new/np.linalg.norm(new, axis=1)[:, None])

    return noisy



def monteCarloRun(args):
    """ One Monte Carlo run: resample the measured directions around the fitted path with the noise of each
        station, fit again from the nominal solution, and compute the reported quantities.

    Arguments:
        args: [tuple] The measurements, the air density profile, the number of ballistic coefficients, the
            ablation flag, the nominal parameters, the noise of each station (rad), the seed of the random
            numbers, whether to find the previous apogee, and the days to search for close encounters with
            the nominal backward path (or None not to search).

    Return:
        [dict] Quantities from solutionQuantities() and the closest approach to the Moon 'encounter' without
            its path, or None if the run failed.
    """

    measurements, atmosphere, n_coeff, ablation, params, station_sigma, seed, find_apogee, encounter = args

    rng = np.random.default_rng(seed)

    nominal = GeocentricFit(measurements, atmosphere, n_coeff=n_coeff, ablation=ablation)
    directions = resampleDirections(nominal.modelDirections(params), station_sigma, rng)

    try:
        fit = GeocentricFit(measurements.withDirections(directions), atmosphere, n_coeff=n_coeff, \
            ablation=ablation).refit(params, station_sigma)

        # A run whose fit did not converge is not used
        if not fit.success:
            return None

        quantities = solutionQuantities(fit, find_apogee=find_apogee)

        # The closest approach to the Moon, compared with the nominal backward path
        if (quantities is not None) and (encounter is not None):
            encounter_days, nominal_track = encounter
            run_encounter = entryEncounter(fit, quantities['entry'], encounter_days, \
                nominal_track=nominal_track)
            del run_encounter['track']
            quantities['encounter'] = run_encounter

        return quantities

    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None



def wrapAngleDiff(diff):
    """ Wrap differences of angles to -180..180 deg. """

    return (np.asarray(diff) + 180.0)%360.0 - 180.0



def sameFittedState(params_1, params_2):
    """ Whether two fits with a constant ballistic coefficient ended at the same state.

    Arguments:
        params_1: [ndarray] Parameters of the first fit.
        params_2: [ndarray] Parameters of the second fit.

    Return:
        [bool] True if the positions, velocities and log10 of the coefficients differ by less than
            SAME_STATE_POS, SAME_STATE_VEL and SAME_STATE_LOG_COEFF.
    """

    return (np.linalg.norm(params_1[0:3] - params_2[0:3]) < SAME_STATE_POS) \
        and (np.linalg.norm(params_1[3:6] - params_2[3:6]) < SAME_STATE_VEL) \
        and (abs(params_1[6] - params_2[6]) < SAME_STATE_LOG_COEFF)



def robustCost(residuals, scale):
    """ The Huber cost of residuals, as scipy.optimize.least_squares minimises it with the 'huber' loss.

    Arguments:
        residuals: [ndarray] Weighted residuals.
        scale: [float] Scale of the residuals above which the loss grows linearly.

    Return:
        [float] The cost.
    """

    z = (np.asarray(residuals)/scale)**2
    rho = np.where(z <= 1, z, 2*np.sqrt(z) - 1)

    return 0.5*scale**2*np.sum(rho)



def moonEncounter(fit, t_entry, pos_entry, vel_entry, encounter_days=ENCOUNTER_DAYS, nominal_track=None):
    """ Find the closest approach to the Moon of the path before the atmosphere, propagated backward from the
        entry interface with the tides of the Moon and the Sun and the drag of the air. The propagation stops
        when the object leaves three Hill radii of the Earth, re-enters the atmosphere, reaches the surface
        of the Moon (a possible lunar origin), or after encounter_days. An orbit whose apogee cannot come
        within ENCOUNTER_N_HILL lunar Hill radii of the Moon is propagated over one revolution only.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).

    Keyword arguments:
        encounter_days: [float] Longest time to propagate back (days). ENCOUNTER_DAYS by default.
        nominal_track: [tuple] Days before entry and positions (km) of the nominal backward path, for the
            time over which this path stays coherent with it. None by default.

    Return:
        [dict] The closest approach: distance from the centre of the Moon 'min_distance' (km), in lunar radii
            'min_lunar_radii' and lunar Hill radii 'min_lunar_hill', its Julian date 'jd' and the days before
            the entry 'days_before_entry', the speed relative to the Moon 'rel_speed' (km/s), whether it is a
            close encounter 'close' (within ENCOUNTER_N_HILL lunar Hill radii) and whether the path
            intersects the Moon 'intersects'. Also the days propagated 'span_days', the reason of the stop
            'end_reason' ('left_hill', 'atmosphere', 'moon', 'limit' or 'one_revolution'), the stored path
            'track'
            (days before entry, positions) and, with a nominal track, the days over which this path stays
            within COHERENCE_LIMIT of it 'coherent_days'.
    """

    jd_ref = fit.measurements.jd_ref

    # An orbit whose apogee stays far below the Moon is followed over one revolution
    elem = geocentricElements(pos_entry, vel_entry)
    span = encounter_days*86400.0
    one_revolution = False
    if (elem['e'] < 1) and (elem['a']*(1 + elem['e']) < MOON_PERIGEE_DISTANCE \
        - ENCOUNTER_N_HILL*LUNAR_HILL_RADIUS):
        span = min(span, 60.0*elem['period'])
        one_revolution = True

    prop = fit.propagator(fit.params, third_bodies=True)

    def _stop(t, pos, vel):

        if np.linalg.norm(pos) > 3*HILL_RADIUS_EARTH:
            return 'left_hill'

        if (t < t_entry - 60.0) and (float(geodeticHeight(pos)) < ENTRY_INTERFACE_HT):
            return 'atmosphere'

        # A path back to the surface of the Moon, where the point mass of the Moon is no longer valid
        if np.linalg.norm(pos - prop.moonAt(t)) < MOON_RADIUS:
            return 'moon'

        return None

    times, positions, velocities, reason = prop.propagateBackward(pos_entry, vel_entry, t_entry, \
        t_entry - span, _stop)
    if (reason == 'limit') and one_revolution:
        reason = 'one_revolution'

    # The closest point of the stored path
    moon = moonPositions(jd_ref + times/86400.0)
    dist = np.linalg.norm(positions - moon, axis=1)
    i = int(np.argmin(dist))

    # Find it again with a fine step, propagating from the stored state before it
    i_beg = min(i + ENCOUNTER_REFINE_STEPS, len(times) - 1)
    i_end = max(i - ENCOUNTER_REFINE_STEPS, 0)
    out = {'min_distance': float(dist[i]), 'jd': jd_ref + times[i]/86400.0, 'rel_speed': None}
    if i_beg > i_end:
        fine_t = np.linspace(times[i_beg], times[i_end], ENCOUNTER_REFINE_POINTS)
        grid = prop.stateGrid(positions[i_beg], velocities[i_beg], times[i_beg], times[i_beg], times[i_end], \
            step=(times[i_end] - times[i_beg])/ENCOUNTER_REFINE_POINTS)
        fine_pos, fine_vel = hermiteInterpolate(grid[0], grid[1], grid[2], fine_t)
        fine_moon, _ = thirdBodyPositions(jd_ref + fine_t/86400.0)
        fine_dist = np.linalg.norm(fine_pos - fine_moon, axis=1)
        k = int(np.argmin(fine_dist))
        if fine_dist[k] < out['min_distance']:
            out['min_distance'] = float(fine_dist[k])
            out['jd'] = jd_ref + fine_t[k]/86400.0

        # Velocity of the Moon by differences of its positions one second apart
        k_vel = fine_vel[k]
    else:
        k_vel = velocities[i]

    moon_before, _ = thirdBodyPositions([out['jd'] - 1.0/86400.0])
    moon_after, _ = thirdBodyPositions([out['jd'] + 1.0/86400.0])
    moon_vel = (moon_after[0] - moon_before[0])/2.0
    out['rel_speed'] = float(np.linalg.norm(k_vel - moon_vel))

    out['days_before_entry'] = float(t_entry/86400.0 + jd_ref - out['jd'])
    out['min_lunar_radii'] = out['min_distance']/MOON_RADIUS
    out['min_lunar_hill'] = out['min_distance']/LUNAR_HILL_RADIUS
    out['close'] = bool(out['min_lunar_hill'] < ENCOUNTER_N_HILL)
    out['intersects'] = bool(out['min_distance'] < MOON_RADIUS)
    out['span_days'] = float((t_entry - times[-1])/86400.0)
    out['end_reason'] = reason

    # The path at regular times before the entry
    days_before = (t_entry - times)/86400.0
    track_days = np.arange(0.0, days_before[-1], ENCOUNTER_TRACK_STEP)
    track_pos = np.array([np.interp(track_days, days_before, positions[:, k]) for k in range(3)]).T
    out['track'] = (track_days, track_pos)

    # How long the path stays close to the nominal one
    out['coherent_days'] = None
    if nominal_track is not None:
        n = min(len(track_days), len(nominal_track[0]))
        out['coherent_days'] = 0.0
        if n > 0:
            separation = np.linalg.norm(track_pos[:n] - nominal_track[1][:n], axis=1)
            diverged = np.where(separation > COHERENCE_LIMIT)[0]
            out['coherent_days'] = float(track_days[diverged[0] if len(diverged) else n - 1])

    return out



def entryEncounter(fit, entry, encounter_days, nominal_track=None):
    """ The closest approach to the Moon from the quantities at the entry interface.

    Arguments:
        fit: [GeocentricFit] The fit.
        entry: [dict] Quantities at the entry interface, from stateQuantities().
        encounter_days: [float] Longest time to propagate back (days).

    Keyword arguments:
        nominal_track: [tuple] The nominal backward path, see moonEncounter(). None by default.

    Return:
        [dict] The result of moonEncounter().
    """

    t_entry = (entry['jd'] - fit.measurements.jd_ref)*86400.0

    return moonEncounter(fit, t_entry, entry['pos'], entry['vel'], encounter_days=encounter_days, \
        nominal_track=nominal_track)



def encounterStatistics(runs):
    """ The close encounters of the Monte Carlo runs.

    Arguments:
        runs: [list] Results of moonEncounter() of the runs.

    Return:
        [dict] The fractions of the runs with a close encounter 'close_fraction' and which intersect the Moon
            'intersects_fraction', the 16th, 50th and 84th percentiles of the closest distance 'min_distance'
            (km), and the median and 16th percentile of the days over which the runs stay coherent with the
            nominal path 'coherent_days', or None without runs.
    """

    if not runs:
        return None

    dist = np.array([run['min_distance'] for run in runs])
    coherent = np.array([run['coherent_days'] for run in runs if run['coherent_days'] is not None])

    return {'n_runs': len(runs), \
        'close_fraction': float(np.mean([run['close'] for run in runs])), \
        'intersects_fraction': float(np.mean([run['intersects'] for run in runs])), \
        'min_distance': [float(x) for x in np.percentile(dist, [16, 50, 84])], \
        'coherent_days': [float(np.median(coherent)), float(np.percentile(coherent, 16))] \
            if len(coherent) else None}



def keplerianEnergy(pos, vel):
    """ Geocentric Keplerian energy per unit mass of a state.

    Arguments:
        pos: [ndarray] Position relative to the centre of the Earth (km).
        vel: [ndarray] Inertial velocity (km/s).

    Return:
        [float] Energy (km^2/s^2), negative if bound to the Earth.
    """

    return float(0.5*np.dot(vel, vel) - GM_EARTH/np.linalg.norm(pos))



def captureCriteria(entry, apogee):
    """ The quantities of the criterion of a temporary capture by the Earth of Granvik et al. (2012), after
        Kary & Dones (1996): a negative geocentric Keplerian energy while within three Hill radii of the
        Earth. The criterion is evaluated at the entry interface and at the previous apogee. Whether the
        object completed a revolution after a capture from a heliocentric orbit (a temporarily captured
        orbiter rather than a flyby, Granvik et al. 2012; Shober et al. 2019) needs a backward integration of
        the capture, which is not done here, so the criterion is also met by an object which has long
        orbited the Earth.

    Arguments:
        entry: [dict] Quantities at the entry interface, from stateQuantities().
        apogee: [dict] Quantities at the previous apogee, or None.

    Return:
        [dict] The geocentric Keplerian energy at the entry interface 'energy_entry' and at the previous
            apogee 'energy_apogee' (km^2/s^2, None without it), the distance of the previous apogee from the
            centre of the Earth 'apogee_distance' (km, the osculating one at the entry interface without it,
            None if unbound) and in Hill radii 'apogee_hill', whether it is within one and three Hill radii
            'within_1_hill' and 'within_3_hill', and whether the criterion is met 'met'.
    """

    out = {'energy_entry': keplerianEnergy(entry['pos'], entry['vel']), 'energy_apogee': None, \
        'apogee_distance': None, 'apogee_hill': None, 'within_1_hill': None, 'within_3_hill': None, \
        'met': False}

    if apogee is not None:
        out['energy_apogee'] = keplerianEnergy(apogee['pos'], apogee['vel'])
        out['apogee_distance'] = float(np.linalg.norm(apogee['pos']))

    elif entry['e'] < 1:
        out['apogee_distance'] = float(entry['a']*(1 + entry['e']))

    if out['apogee_distance'] is not None:
        out['apogee_hill'] = out['apogee_distance']/HILL_RADIUS_EARTH
        out['within_1_hill'] = bool(out['apogee_hill'] < 1)
        out['within_3_hill'] = bool(out['apogee_hill'] < 3)

    # Bound at both epochs, and the whole orbit back to the previous apogee within three Hill radii
    energies = [out['energy_entry']] + ([out['energy_apogee']] if out['energy_apogee'] is not None else [])
    out['met'] = bool(all([energy < 0 for energy in energies]) and out['within_3_hill'])

    return out



class GeocentricTrajectory(object):
    def __init__(self, traj, mc_runs=MC_RUNS, cores=1, find_apogee=True, atmosphere=None, \
        exclude_stations=None, drag_models=None, density_along_track=True, find_encounters=True, \
        encounter_days=ENCOUNTER_DAYS, verbose=True):
        """ Solver of the trajectory of an object bound to the Earth: a path propagated under the gravity of
            the Earth and the drag of the air is fitted to the lines of sight, starting from the straight-line
            solution, with the drag model chosen by the Bayesian information criterion. The orbit is given at
            the entry interface (122 km) and at the previous apogee, with the formal and the Monte Carlo
            uncertainties.

        Arguments:
            traj: [Trajectory object] Solved straight-line trajectory of the object.

        Keyword arguments:
            mc_runs: [int] Number of Monte Carlo runs, 0 for none. MC_RUNS by default.
            cores: [int] Number of processes of the Monte Carlo runs. 1 by default.
            find_apogee: [bool] Propagate back to the previous apogee. True by default.
            atmosphere: [AtmosphereProfile] Air density profile. None by default, in which case the one at the
                middle of the observed part is used.
            exclude_stations: [list] IDs of stations not to use. None by default.
            drag_models: [list] Drag models to fit, of 'constant', 'two_values' and 'along_track'. None by
                default, in which case all are fitted.
            density_along_track: [bool] Let the air density change along the track, between the MSIS profiles
                at the first and the last observed points. True by default.
            find_encounters: [bool] Search for close encounters with the Moon before the entry. True by
                default.
            encounter_days: [float] Longest time to propagate back for the close encounters (days).
                ENCOUNTER_DAYS by default.
            verbose: [bool] Print the progress. True by default.
        """

        self.traj = traj
        self.mc_runs = mc_runs
        self.cores = cores
        self.find_apogee = find_apogee
        self.verbose = verbose
        self.exclude_stations = list(exclude_stations) if exclude_stations is not None else []
        self.drag_models = list(drag_models) if drag_models is not None else list(DRAG_MODEL_NAMES)
        self.density_along_track = density_along_track

        self.measurements = None
        self.atmosphere = atmosphere
        self.rejected_stations = []
        self.models = {}
        self.model = None
        self.fit = None
        self.nominal = None
        self.formal_sigma = {}
        self.mc_results = []
        self.mc_sigma = {}
        self.unbound_fraction = None
        self.capture = None
        self.find_encounters = find_encounters
        self.encounter_days = encounter_days
        self.encounter = None
        self.encounter_mc = None



    def log(self, text):
        """ Print the progress if verbose. """

        if self.verbose:
            print(text)



    def initialState(self):
        """ State of the straight-line solution at the reference time of the measurements.

        Return:
            (pos, vel): [ndarray] Position (km) and velocity (km/s).
        """

        traj = self.traj
        vel = -traj.v_init*traj.radiant_eci_mini/1000.0
        pos = traj.state_vect_mini/1000.0

        return pos, vel



    def atmosphereProfile(self, pos, vel):
        """ Air density profile at the middle of the observed part, with its change along the track between
            the first and the last observed points, on the straight-line solution.

        Arguments:
            pos: [ndarray] Initial position at the reference time (km).
            vel: [ndarray] Initial velocity (km/s).

        Return:
            [AtmosphereProfile] The profile.
        """

        def _groundPoint(t):
            jd = self.measurements.jd_ref + t/86400.0
            lat, lon, _ = cartesian2Geo(jd, *(1000.0*(pos + vel*t)))
            return lat, lon, jd

        t_min, t_max = self.measurements.timeRange()
        lat, lon, jd_mid = _groundPoint(0.5*(t_min + t_max))

        track = None
        if self.density_along_track:
            track = (_groundPoint(t_min), _groundPoint(t_max))

        return AtmosphereProfile(lat, lon, jd_mid, track=track)



    def fitModels(self, pos, vel):
        """ Fit all drag models from the straight-line state and from a fit of the early part of the track,
            and choose the one with the lowest Bayesian information criterion.

        Arguments:
            pos: [ndarray] Initial position at the reference time (km).
            vel: [ndarray] Initial velocity (km/s).
        """

        starts = [(pos, vel, None, None)]

        # Also start from fits to growing early parts of the track, where the drag is the weakest and the path
        #   the closest to the straight line. The models with a changing ballistic coefficient start from it
        #   directly, as a constant one fitted to the whole track can be far off for a fragmenting object
        t_min, t_max = self.measurements.timeRange()
        early_pos, early_vel, early_fit = pos, vel, None
        for frac in EARLY_TRACK_FRACS:

            early = self.measurements.subset(t_min + frac*(t_max - t_min))
            if len(early.stations) < 2:
                continue

            try:
                coeff = 10**early_fit.params[6] if early_fit is not None else None
                early_fit = GeocentricFit(early, self.atmosphere).fit(early_pos, early_vel, \
                    ballistic_coeff=coeff)
                early_pos, early_vel = early_fit.params[0:3], early_fit.params[3:6]
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                self.log("The fit of the early part of the track failed")
                early_fit = None
                break

        if early_fit is not None:
            n_offsets = len(self.measurements.stations) - 1
            early_params = np.concatenate([early_fit.params[:7], np.zeros(n_offsets)])
            starts.append((early_fit.params[0:3], early_fit.params[3:6], 10**early_fit.params[6], \
                early_params))

        first_single = None
        for i, (pos_start, vel_start, coeff_start, start_params) in enumerate(starts):

            single = GeocentricFit(self.measurements, self.atmosphere).fit(pos_start, vel_start, \
                ballistic_coeff=coeff_start)

            # If the fit with a constant coefficient ends where the one from the first start did, the other
            #   models would too, so they are not fitted again
            same_state = (first_single is not None) and sameFittedState(first_single.params, single.params)
            if first_single is None:
                first_single = single

            fits = {'constant': single}
            if same_state:
                self.log("  start {:d}: the same state as the first start, the other models are not fitted " \
                    "again".format(i + 1))

            elif 'two_values' in self.drag_models:
                fits['two_values'] = GeocentricFit(self.measurements, self.atmosphere, \
                    n_coeff=2).fit(pos_start, vel_start, single=single, start_params=start_params)
            if ('along_track' in self.drag_models) and (not same_state):
                fits['along_track'] = GeocentricFit(self.measurements, self.atmosphere, \
                    ablation=True).fit(pos_start, vel_start, single=single, start_params=start_params)

            # The constant model is always fitted, as the others start from it
            if 'constant' not in self.drag_models:
                del fits['constant']

            # Keep the best converged fit of each model over the starting states
            for name, fit in fits.items():

                if not fit.success:
                    self.log("  start {:d}, {:s}: the fit did not converge".format(i + 1, \
                        DRAG_MODEL_NAMES[name]))
                    continue

                bic = fit.bic()
                self.log("  start {:d}, {:s}: BIC = {:.1f}, runtime {:.1f} s".format(i + 1, \
                    DRAG_MODEL_NAMES[name], bic, fit.runtime))
                if (name not in self.models) or (bic < self.models[name][1]):
                    self.models[name] = (fit, bic)

        if not self.models:
            raise ValueError("No fit of the drag models converged")

        self.model = min(self.models, key=lambda name: self.models[name][1])
        self.fit = self.models[self.model][0]



    def badStations(self):
        """ Find the stations whose RMS residual is more than STATION_REJECT_FACTOR times the median of the
            other stations and above STATION_REJECT_MIN_RMS, if at least two stations remain.

        Return:
            [list] IDs of the stations to reject.
        """

        rms = np.degrees(self.fit.stationResidualsRMS(self.fit.params))*3600
        if len(rms) < 3:
            return []

        bad = []
        for i, stat in enumerate(self.measurements.stations):
            others = np.median(np.delete(rms, i))
            if (rms[i] > STATION_REJECT_FACTOR*others) and (rms[i] > STATION_REJECT_MIN_RMS):
                bad.append(stat['station_id'])

        if len(rms) - len(bad) < 2:
            return []

        return bad



    def formalUncertainties(self):
        """ Propagate the formal covariance of the fitted parameters to the quantities at the entry interface,
            with derivatives by finite differences.
        """

        cov = self.fit.covariance()
        if cov is None:
            return

        n_params = 6 + self.fit.n_coeff_params
        steps = np.array([1e-3]*3 + [1e-6]*3 + [1e-3]*self.fit.n_coeff + [1e-2]*(self.fit.n_coeff_params \
            - self.fit.n_coeff))
        if self.fit.ablation:
            steps[7] = 1e-3

        def _quantities(params):
            fit = copy.copy(self.fit)
            fit.params = params
            entry = fit.entryState()
            if entry is None:
                return None
            q = stateQuantities(entry[1], entry[2], self.measurements.jd_ref + entry[0]/86400.0)
            return np.array([q[key] if q[key] is not None else np.nan for key in FORMAL_KEYS], dtype=float)

        base = _quantities(self.fit.params)
        if base is None:
            return

        jac = np.zeros((len(FORMAL_KEYS), n_params))
        for k in range(n_params):
            params = self.fit.params.copy()
            params[k] += steps[k]
            shifted = _quantities(params)
            if shifted is None:
                return
            diff = shifted - base
            for j, key in enumerate(FORMAL_KEYS):
                if key in ANGLE_KEYS:
                    diff[j] = wrapAngleDiff(diff[j])
            jac[:, k] = diff/steps[k]

        cov_q = jac.dot(cov[:n_params, :n_params]).dot(jac.T)
        self.formal_sigma = {key: float(np.sqrt(max(cov_q[j, j], 0.0))) for j, key in enumerate(FORMAL_KEYS)}



    def monteCarlo(self):
        """ Run the Monte Carlo runs and compute the spread of the quantities. """

        if self.mc_runs <= 0:
            return

        encounter = None
        if self.encounter is not None:
            encounter = (self.encounter_days, self.encounter['track'])

        args = [(self.measurements, self.atmosphere, self.fit.n_coeff, self.fit.ablation, self.fit.params, \
            self.fit.station_sigma, seed, self.find_apogee, encounter) for seed in range(self.mc_runs)]

        if self.cores > 1:
            with multiprocessing.get_context('spawn').Pool(self.cores) as pool:
                results = pool.map(monteCarloRun, args, chunksize=1)
        else:
            results = [monteCarloRun(arg) for arg in args]

        self.mc_results = [res for res in results if res is not None]
        self.log("Monte Carlo: {:d} of {:d} runs succeeded".format(len(self.mc_results), self.mc_runs))

        if self.encounter is not None:
            self.encounter_mc = encounterStatistics([res['encounter'] for res in self.mc_results \
                if 'encounter' in res])
        if not self.mc_results:
            return

        self.unbound_fraction = float(np.mean([not res['entry']['bound'] for res in self.mc_results]))

        # Standard deviations, circular for the angles
        for epoch in ['entry', 'apogee']:
            self.mc_sigma[epoch] = {}
            runs = [res[epoch] for res in self.mc_results if res[epoch] is not None]
            if len(runs) < 2:
                continue

            for key in REPORT_KEYS:
                values = np.array([run[key] for run in runs if run[key] is not None], dtype=float)
                if len(values) < 2:
                    continue
                if key in ANGLE_KEYS:
                    self.mc_sigma[epoch][key] = float(np.degrees(scipy.stats.circstd(np.radians(values))))
                else:
                    self.mc_sigma[epoch][key] = float(np.std(values))

        # Spread of the logarithm of the ballistic coefficients
        log_coeffs = np.log10(np.array([res['coeffs'] for res in self.mc_results]))
        self.mc_sigma['log_coeffs'] = [float(x) for x in np.std(log_coeffs, axis=0)]



    def run(self):
        """ Solve the trajectory and compute the orbit and its uncertainties.

        Return:
            self
        """

        t_start = time.time()

        # All stations are used, as the straight-line solver may reject those which only see the curvature
        self.measurements = GeocentricMeasurements(self.traj, include_ignored=True, \
            exclude_stations=self.exclude_stations)
        pos, vel = self.initialState()
        if self.atmosphere is None:
            self.atmosphere = self.atmosphereProfile(pos, vel)

        self.log("Fitting the drag models...")
        self.fitModels(pos, vel)

        # Reject the stations whose residuals are far larger than those of the others, and fit again
        bad = self.badStations()
        if bad:
            self.log("Rejected stations: " + ", ".join(bad))
            self.rejected_stations = bad
            self.measurements = GeocentricMeasurements(self.traj, include_ignored=True, \
                exclude_stations=self.exclude_stations + bad)
            self.models = {}
            self.fitModels(pos, vel)
        self.log("Chosen drag model: {:s}".format(DRAG_MODEL_NAMES[self.model]))

        self.nominal = solutionQuantities(self.fit, find_apogee=self.find_apogee)
        if self.nominal is None:
            raise ValueError("The fitted path does not reach the entry interface")

        self.formalUncertainties()

        # The closest approach to the Moon before the entry
        if self.find_encounters:
            self.log("Searching for close encounters with the Moon...")
            self.encounter = entryEncounter(self.fit, self.nominal['entry'], self.encounter_days)

        self.log("Monte Carlo runs...")
        self.monteCarlo()

        # The criterion of a temporary capture, also as the fraction of the Monte Carlo runs which meet it
        self.capture = captureCriteria(self.nominal['entry'], self.nominal['apogee'])
        self.capture['mc_fraction'] = None
        if self.mc_results:
            self.capture['mc_fraction'] = float(np.mean([captureCriteria(res['entry'], res['apogee'])['met'] \
                for res in self.mc_results]))

        self.runtime = time.time() - t_start
        self.log("Done in {:.1f} s".format(self.runtime))

        return self



    def stationTable(self):
        """ The fitted noise and timing offset of each station.

        Return:
            [list] Dictionaries with the station ID, location (deg, m), number of points, RMS residual
                (arcsec) and timing offset (s), the one added to the input times of the station in total, by
                the straight-line solver and by this fit.
        """

        rms = self.fit.stationResidualsRMS(self.fit.params)
        offsets = self.fit.unpack(self.fit.params)[3]

        table = []
        for stat, res, off in zip(self.measurements.stations, rms, offsets):
            table.append({'station_id': stat['station_id'], 'lat': float(np.degrees(stat['lat'])), \
                'lon': float(np.degrees(stat['lon'])), 'ele': stat['ele'], 'n_points': len(stat['times']), \
                'rms': float(np.degrees(res)*3600), 'offset': stat['straight_offset'] - float(off)})

        return table



    def observedTimeRange(self):
        """ Earliest and latest true time of the measurements, with the fitted timing offsets of the stations
            removed.

        Return:
            (t_min, t_max): [float] Times from the reference Julian date of the measurements (s).
        """

        offsets = self.fit.unpack(self.fit.params)[3]
        times = np.concatenate([stat['times'] - off for stat, off in zip(self.measurements.stations, \
            offsets)])

        return np.min(times), np.max(times)



    def observedPart(self):
        """ Beginning and end of the observed part on the fitted path.

        Return:
            (beg, end): [dict] Quantities from stateQuantities() at the earliest and latest measurement.
        """

        jd_ref = self.measurements.jd_ref
        t_min, t_max = self.observedTimeRange()

        states = []
        for t in [t_min, t_max]:
            pos, vel = self.fit.stateAt(t)
            states.append(stateQuantities(pos, vel, jd_ref + t/86400.0))

        return states[0], states[1]



    def reportDict(self):
        """ All reported values in a dictionary.

        Return:
            [dict] The values, with the ECI state vectors in J2000 and the Earth-fixed ones.
        """

        def _state(quantities):
            if quantities is None:
                return None
            out = {key: (float(value) if isinstance(value, (float, np.floating)) else value) \
                for key, value in quantities.items() if key not in ['pos', 'vel']}
            out['utc'] = str(jd2Date(quantities['jd'], dt_obj=True))
            out['pos_eci_j2000'] = [float(x) for x in eciDateToJ2000(quantities['jd'], quantities['pos'])]
            out['vel_eci_j2000'] = [float(x) for x in eciDateToJ2000(quantities['jd'], quantities['vel'])]
            pos_ecef, vel_ecef = eciToEcef(quantities['jd'], quantities['pos'], quantities['vel'])
            out['pos_ecef'] = [float(x) for x in pos_ecef]
            out['vel_ecef'] = [float(x) for x in vel_ecef]
            return out

        beg, end = self.observedPart()

        return {
            'capture': self.capture,
            'encounter': {key: value for key, value in self.encounter.items() if key != 'track'} \
                if self.encounter is not None else None,
            'encounter_mc': self.encounter_mc,
            'flag': CAPTURE_FLAG if self.capture['met'] else None,
            'drag_model': self.model,
            'bic': {name: float(bic) for name, (_, bic) in self.models.items()},
            'coeffs': self.nominal['coeffs'],
            't_switch': self.nominal['t_switch'],
            'entry': _state(self.nominal['entry']),
            'apogee': _state(self.nominal['apogee']),
            'formal_sigma_entry': self.formal_sigma,
            'mc_sigma': self.mc_sigma,
            'mc_runs': len(self.mc_results),
            'unbound_fraction': self.unbound_fraction,
            'observed_beg': _state(beg),
            'observed_end': _state(end),
            'duration': float(np.diff(self.observedTimeRange())[0]),
            'stations': self.stationTable(),
            'rejected_stations': self.rejected_stations,
            'excluded_stations': self.exclude_stations,
            }



    def reportText(self):
        """ The report in plain text, with distances in km and times in min.

        Return:
            [str] The report.
        """

        rep = self.reportDict()

        lines = []
        lines.append("Geocentric trajectory of an object bound to the Earth")
        lines.append("=====================================================")
        lines.append("")
        lines.append("Flag: {:s}".format(rep['flag'] if rep['flag'] is not None else "none"))
        if rep['unbound_fraction'] is not None:
            lines.append("Heliocentric solution possible: {:.0f}% of MC runs unbound".format( \
                100*rep['unbound_fraction']))
        lines.append("")

        # Drag model and ballistic coefficient
        lines.append("Drag model: {:s} (dv/dt = -K*rho*v^2)".format(DRAG_MODEL_NAMES[rep['drag_model']]))
        lines.append("    BIC: " + ", ".join(["{:s} {:.1f}".format(DRAG_MODEL_NAMES[name], bic) \
            for name, bic in rep['bic'].items()]))
        sigmas = rep['mc_sigma'].get('log_coeffs')
        for i, coeff in enumerate(rep['coeffs']):
            label = COEFF_LABELS[rep['drag_model']][i]
            sigma_text = ""
            if sigmas is not None:
                sigma_text = " (+/- {:.3f} dex)".format(sigmas[i])
            lines.append("    {:s} = {:.3e} m^2/kg{:s}".format(label, coeff, sigma_text))
        if rep['t_switch'] is not None:
            lines.append("    Change of K at {:.2f} s after the first point".format(rep['t_switch']))
        lines.append("")

        # Observed part
        lines.append("Observed part: {:.2f} s".format(rep['duration']))
        for label, state in [("Begin", rep['observed_beg']), ("End  ", rep['observed_end'])]:
            lines.append(("    {:s}: {:s} UTC, lat {:+.4f} deg, lon {:+.4f} deg, ht {:.2f} km, " \
                + "speed {:.3f} km/s").format(label, state['utc'], state['lat'], state['lon'], state['ht'], \
                state['speed']))
        lines.append("")

        # Orbit at the entry interface and at the previous apogee
        for epoch, title in [('entry', "At the entry interface ({:.0f} km)".format(ENTRY_INTERFACE_HT)), \
            ('apogee', "At the previous apogee")]:

            state = rep[epoch]
            lines.append(title)
            if state is None:
                lines.append("    Not available")
                lines.append("")
                continue

            mc = rep['mc_sigma'].get(epoch, {})
            formal = rep['formal_sigma_entry'] if epoch == 'entry' else {}

            lines.append("    Time: {:s} UTC, lat {:+.4f} deg, lon {:+.4f} deg, ht {:.2f} km".format( \
                state['utc'], state['lat'], state['lon'], state['ht']))
            for key, label, unit, fmt in REPORT_LINES:
                if state.get(key) is None:
                    continue
                text = "    {:<28s} = {:s} {:s}".format(label, fmt.format(state[key]), unit)
                if key in mc:
                    text += "  +/- " + fmt.format(mc[key]) + " (MC)"
                if key in formal:
                    text += "  +/- " + fmt.format(formal[key]) + " (formal)"
                lines.append(text)

            lines.append("    State vector (ECI J2000): x, y, z = {:.3f}, {:.3f}, {:.3f} km".format( \
                *state['pos_eci_j2000']))
            lines.append("                              vx, vy, vz = {:.5f}, {:.5f}, {:.5f} km/s".format( \
                *state['vel_eci_j2000']))
            lines.append("    State vector (ECEF):      x, y, z = {:.3f}, {:.3f}, {:.3f} km".format( \
                *state['pos_ecef']))
            lines.append("                              vx, vy, vz = {:.5f}, {:.5f}, {:.5f} km/s".format( \
                *state['vel_ecef']))
            lines.append("")

        # Temporary capture criterion of Granvik et al. (2012)
        capture = rep['capture']
        lines.append("Capture by the Earth (criterion of Granvik et al. 2012: E < 0 within 3 Hill radii)")
        energy_text = "    Geocentric Keplerian energy E = {:.4f} km^2/s^2 at the entry interface".format( \
            capture['energy_entry'])
        if capture['energy_apogee'] is not None:
            energy_text += ", {:.4f} km^2/s^2 at the previous apogee".format(capture['energy_apogee'])
        lines.append(energy_text)
        if capture['apogee_distance'] is not None:
            lines.append("    Apogee distance = {:.0f} km = {:.4f} Earth Hill radii (R_H = {:.0f} km)" \
                .format(capture['apogee_distance'], capture['apogee_hill'], HILL_RADIUS_EARTH))
            lines.append("    Within 1 R_H: {:s}, within 3 R_H: {:s}".format( \
                "yes" if capture['within_1_hill'] else "no", "yes" if capture['within_3_hill'] else "no"))
        lines.append("    Criterion met: {:s}".format("yes" if capture['met'] else "no"))
        if capture['mc_fraction'] is not None:
            lines.append("    MC runs which meet the criterion: {:.0f}%".format(100*capture['mc_fraction']))
        lines.append("    The criterion is also met by an object which has long orbited the Earth. Whether " \
            + "it was captured from a heliocentric orbit needs a backward integration of the capture " \
            + "(Granvik et al. 2012; Shober et al. 2019), not done here.")
        lines.append("")

        # Close encounters with the Moon
        if rep['encounter'] is not None:
            lines += self.encounterLines(rep['encounter'], rep['encounter_mc'])
            lines.append("")

        # Uncertainties
        lines.append("Monte Carlo runs: {:d}".format(rep['mc_runs']))
        lines.append("The uncertainties are those of the measurement noise, the air density model is not " \
            + "varied")
        lines.append("")

        # Stations
        if rep['rejected_stations']:
            lines.append("Rejected stations (large residuals): " + ", ".join(rep['rejected_stations']))
        if rep['excluded_stations']:
            lines.append("Excluded stations: " + ", ".join(rep['excluded_stations']))
        lines.append("Stations (the offset is added to the input times of the station):")
        lines.append("    ID        Lat (deg)  Lon (deg)  Ele (m)  Points  RMS (arcsec)  Offset (s)")
        for stat in rep['stations']:
            lines.append("    {:8s} {:+10.5f} {:+10.5f} {:8.1f} {:7d} {:13.1f} {:+11.3f}".format( \
                stat['station_id'], stat['lat'], stat['lon'], stat['ele'], stat['n_points'], stat['rms'], \
                stat['offset']))

        return "\n".join(lines) + "\n"



    def encounterLines(self, encounter, encounter_mc):
        """ The block of the report on the close encounters with the Moon, with a one-line tag.

        Arguments:
            encounter: [dict] The nominal closest approach, from moonEncounter().
            encounter_mc: [dict] The statistics of the Monte Carlo runs, from encounterStatistics(), or None.

        Return:
            [list] Lines of the report.
        """

        end_reasons = {'left_hill': "until the object left 3 Earth Hill radii", \
            'atmosphere': "until the path re-entered the atmosphere", \
            'moon': "to the surface of the Moon (a possible lunar origin)", 'limit': "to the time limit", \
            'one_revolution': "over one revolution, as the apogee is far below the Moon"}

        mc_close = ""
        mc_intersects = ""
        if encounter_mc is not None:
            mc_close = " (MC {:.0f}%)".format(100*encounter_mc['close_fraction'])
            mc_intersects = " (MC {:.0f}%)".format(100*encounter_mc['intersects_fraction'])

        lines = []
        lines.append(("Close encounters with the Moon (< {:.0f} Hill radii), propagated back {:.2f} " \
            + "days {:s}").format(ENCOUNTER_N_HILL, encounter['span_days'], \
            end_reasons[encounter['end_reason']]))

        # One line to find the objects by
        if encounter['close']:
            lines.append("CLOSE ENCOUNTER: Moon, {:.3f} lunar Hill radii, {:.2f} days before entry{:s}" \
                .format(encounter['min_lunar_hill'], encounter['days_before_entry'], mc_close))
        else:
            lines.append("CLOSE ENCOUNTER: none, closest approach to the Moon {:.2f} lunar Hill radii{:s}" \
                .format(encounter['min_lunar_hill'], mc_close))

        mc_intersects_any = (encounter_mc is not None) and (encounter_mc['intersects_fraction'] > 0)
        if encounter['intersects'] or mc_intersects_any:
            lines.append("INTERSECTS THE MOON: {:s}, {:.3f} lunar radii{:s}".format( \
                "yes" if encounter['intersects'] else "no", encounter['min_lunar_radii'], mc_intersects))

        lines.append(("    Closest approach to the Moon: {:.0f} km = {:.2f} lunar radii = {:.3f} lunar " \
            + "Hill radii (R_H = {:.0f} km)").format(encounter['min_distance'], \
            encounter['min_lunar_radii'], encounter['min_lunar_hill'], LUNAR_HILL_RADIUS))
        lines.append("    At {:s} UTC, {:.3f} days before entry, speed relative to the Moon {:.3f} km/s" \
            .format(jd2Date(encounter['jd'], dt_obj=True).strftime("%Y-%m-%d %H:%M:%S"), \
            encounter['days_before_entry'], \
            encounter['rel_speed']))

        if encounter_mc is not None:
            lines.append("    MC: closest approach {:.0f} km (16-84%: {:.0f} - {:.0f} km), {:d} runs" \
                .format(encounter_mc['min_distance'][1], encounter_mc['min_distance'][0], \
                encounter_mc['min_distance'][2], encounter_mc['n_runs']))
            if encounter_mc['coherent_days'] is not None:
                lines.append(("    MC: the runs stay within 1 lunar Hill radius of the nominal path for " \
                    + "{:.2f} days before entry (median, 16th percentile {:.2f} days)").format( \
                    *encounter_mc['coherent_days']))

        return lines



    def saveReport(self, dir_path, file_prefix):
        """ Write the report as text, and this object as a pickle, from which the report can be made again.

        Arguments:
            dir_path: [str] Output directory.
            file_prefix: [str] Beginning of the file names, e.g. the time of the event as YYYYMMDD_hhmmss.

        Return:
            (report_path, pickle_path): [str] Paths of the written files.
        """

        mkdirP(dir_path)

        report_path = os.path.join(dir_path, file_prefix + "_geocentric_report.txt")
        with open(report_path, 'w') as f:
            f.write(self.reportText())

        pickle_name = file_prefix + "_geocentric_trajectory.pickle"
        savePickle(self, dir_path, pickle_name)

        return report_path, os.path.join(dir_path, pickle_name)



def loadStraightLineSolution(paths):
    """ Load the straight-line solution of an object from a trajectory pickle, or solve it from ECSV files.

    Arguments:
        paths: [list] One trajectory pickle, or two or more ECSV files.

    Return:
        [Trajectory object] The solved straight-line trajectory.
    """

    if (len(paths) == 1) and paths[0].endswith('.pickle'):
        dir_path, file_name = os.path.split(os.path.abspath(paths[0]))
        return loadPickle(dir_path, file_name)

    if all([path.lower().endswith('.ecsv') for path in paths]) and (len(paths) >= 2):
        jdt_ref, meteor_list = loadECSVs(paths)
        return solveTrajectoryGeneric(jdt_ref, meteor_list, os.path.dirname(os.path.abspath(paths[0])), \
            monte_carlo=False, show_plots=False, save_results=False, verbose=False)

    raise ValueError("Give one trajectory pickle, or two or more ECSV files")



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Solve the trajectory of an object bound to the Earth (a re-entering satellite, debris or a captured natural object) with a path propagated under the gravity of the Earth and the drag of the air, starting from the straight-line solution, and compute its orbit before the atmosphere. A text report YYYYMMDD_hhmmss_geocentric_report.txt and the solution YYYYMMDD_hhmmss_geocentric_trajectory.pickle are written; the outputs of the straight-line solver are not changed.")

    arg_parser.add_argument('input_paths', nargs='+', metavar='INPUT_PATH', type=str, \
        help="One trajectory pickle of the straight-line solution, or two or more ECSV files.")

    arg_parser.add_argument('-o', '--output', metavar='OUTPUT_DIR', type=str, \
        help="Output directory of the geocentric report and pickle. The directory of the first input by default.")

    arg_parser.add_argument('-r', '--mcruns', metavar='MC_RUNS', type=int, default=MC_RUNS, \
        help="Number of Monte Carlo runs. {:d} by default.".format(MC_RUNS))

    arg_parser.add_argument('-c', '--cores', metavar='CORES', type=int, default=1, \
        help="Number of processes of the Monte Carlo runs. 1 by default.")

    arg_parser.add_argument('--noapogee', action='store_true', \
        help="Do not propagate back to the previous apogee.")

    arg_parser.add_argument('--encounterdays', metavar='DAYS', type=float, default=ENCOUNTER_DAYS, \
        help="Longest time to propagate back to search for close encounters with the Moon (days). The search also stops when the object leaves 3 Earth Hill radii. {:.0f} days by default.".format(ENCOUNTER_DAYS))

    arg_parser.add_argument('--noencounters', action='store_true', \
        help="Do not search for close encounters with the Moon.")

    arg_parser.add_argument('-x', '--exclude', metavar='STATION_ID', type=str, nargs='+', \
        help="IDs of stations not to use.")

    arg_parser.add_argument('-d', '--dragmodels', metavar='MODEL', type=str, nargs='+', \
        choices=list(DRAG_MODEL_NAMES), \
        help="Drag models to fit: constant, two_values, along_track. All by default, the one with the lowest BIC is used.")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ############################


    # Use the classes of the imported module rather than of __main__, so the saved pickle loads in other
    #   scripts
    import wmpl.Trajectory.GeocentricTrajectory as geocentric

    # Load or solve the straight-line solution
    traj = geocentric.loadStraightLineSolution(cml_args.input_paths)

    # Solve the geocentric trajectory
    geo_traj = geocentric.GeocentricTrajectory(traj, mc_runs=cml_args.mcruns, cores=cml_args.cores, \
        find_apogee=(not cml_args.noapogee), exclude_stations=cml_args.exclude, \
        drag_models=cml_args.dragmodels, find_encounters=(not cml_args.noencounters), \
        encounter_days=cml_args.encounterdays).run()

    # Write the report next to the input
    output_dir = cml_args.output
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(cml_args.input_paths[0]))

    file_prefix = jd2Date(geo_traj.measurements.jd_ref, dt_obj=True).strftime("%Y%m%d_%H%M%S")
    report_path, pickle_path = geo_traj.saveReport(output_dir, file_prefix)

    print(geo_traj.reportText())
    print("Report written to:", report_path)
    print("Pickle written to:", pickle_path)
