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
from wmpl.Rebound.GeocentricRebound import GM_SUN, BallisticCoeffModel, GeocentricPropagator, \
    thirdBodyPositions, thirdBodyPositionsFast
from wmpl.Rebound.REBOUND import HILL_RADII_AU
from wmpl.Trajectory.GeocentricForces import GM_EARTH, OMEGA_EARTH, R_MEAN_EARTH, AtmosphereProfile
from wmpl.Utils.Math import hermiteInterpolate, rotationMatrixZ
from wmpl.Utils.OSTools import mkdirP
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import cartesian2Geo, eciDateToJ2000, eciToEcef, geodeticHeight, jd2Date, \
    jd2LST


# Height of the entry interface, at which the speed and the orbit before the atmosphere are reported (km)
ENTRY_INTERFACE_HT = 122.0

# Longest time to propagate back from the observed part to the entry interface (s), more than a revolution, as
#   a decaying satellite can stay below the entry interface for one
ENTRY_SEARCH_TIME = 3*3600.0

# Scale of the residuals of the robust fit, in units of the noise of a station
ROBUST_SCALE = 3.0

# Range of the fitted ballistic coefficient K of the drag equation dv/dt = -K*rho*v^2 (m^2/kg). The upper
#   limit is above the K of the small meteoroids which decelerate the most, so it does not limit the fit
K_MIN = 5e-6
K_MAX = 20.0

# Ballistic coefficients tried for the starting value of the fit (m^2/kg)
K_SCAN = 10**np.arange(np.log10(K_MAX), np.log10(K_MIN), -0.5)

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

# Standard deviation of the prior of the timing offset of a station from the times given to the fit (s),
#   which already include the offsets of the straight-line solver
CLOCK_SIGMA = 0.1

# Observed duration (s) above which the stations and points the straight-line solver ignored are also used,
#   as on a long track a station may look bad on a straight line only because it sees the curvature of the
#   path. On a shorter track the straight line is good and the ignored points are left out
LONG_TRACK_DURATION = 10.0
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

# Largest speed of a fitted state at the first observed point (km/s), above which the fit is taken as failed,
#   and the lowest and highest height of that state (km)
MAX_FIT_SPEED = 20.0
MIN_FIT_HT = 10.0
MAX_FIT_HT = 500.0

# Largest speed at the entry interface (km/s), above which the propagation back from the observed part has
#   diverged, as when a large ballistic coefficient is extrapolated through the air
MAX_ENTRY_SPEED = 25.0

# Ground length of the observed track (km) above which the air density is tabulated at points along it every
#   DENSITY_NODE_SPACING km, instead of a linear change between the first and the last point
DENSITY_NODE_TRACK_LENGTH = 1000.0
DENSITY_NODE_SPACING = 200.0

# Number of Monte Carlo runs
MC_RUNS = 100

# Standard deviation of the change of the air density per 20 km of height (a change of the scale height)
#   drawn in each Monte Carlo run, the uncertainty of the shape of the MSIS profile
DENSITY_SHAPE_SIGMA = 0.15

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

# Reasons of the stop of the path back from the entry, in the report
BACKWARD_END_REASONS = {'left_hill': "when the object left 3 Earth Hill radii", \
    'atmosphere': "when the path re-entered the atmosphere", \
    'moon': "at the surface of the Moon", 'limit': "at the time limit", \
    'one_revolution': "after one revolution, as the apogee is far below the Moon"}

# Text of the flag of an object which meets the temporary capture criterion, and was unbound or beyond three
#   Hill radii of the Earth on its path back from the entry, and of one which stayed bound for the whole path
CAPTURE_FLAG = "possible temporarily captured object (Granvik et al. 2012)"
BOUND_FLAG = "bound for the whole backward span ({:.2f} days)"

# Fraction of the Monte Carlo runs bound at the entry interface from which the object is taken as bound
ROUTING_BOUND_FRACTION = 0.5

# Largest relative difference between the average speeds of the stations on the fitted path and on the
#   straight-line solution, for a track short enough to be straight. A larger one means that the fit moved to
#   another geometry, as for two stations which see the track from almost the same plane
STRAIGHT_SPEED_TOLERANCE = 0.1

# The orbit at the entry interface and at the previous apogee is flagged as uncertain if the path is
#   extrapolated from the first observed point over more than this length (km), if the drag took off more
#   than this speed on the way (km/s), or if the Monte Carlo spread of the speed at the entry interface is
#   larger than this (km/s). In the review of the solver, the orbits extrapolated over 1,400 km or less with
#   less than 60 m/s taken off by the drag were right (synthetic re-entries, Progress MS-31), and those
#   extrapolated over 1,400-7,000 km of shallow grazing path through the air were often wrong by hundreds of
#   m/s, even with the true air density
EXTRAPOLATION_MAX_LENGTH = 1000.0
EXTRAPOLATION_MAX_DRAG_DV = 0.1
EXTRAPOLATION_MAX_SPEED_SIGMA = 0.05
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
    'along_track': "K changing along the track", 'along_track_linear': "K changing linearly along the track"}

# Labels of the ballistic coefficients of each drag model
COEFF_LABELS = {'constant': ["K"], 'two_values': ["K before the change", "K after the change"], \
    'along_track': ["K at the beginning", "K at the end"], \
    'along_track_linear': ["K at the beginning", "K at the end"]}

# Shapes of the change of K along the track: its logarithm or K itself changes linearly with time
ABLATION_SHAPES = {'along_track': 'log', 'along_track_linear': 'linear'}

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



def stationClockSigma(clock_sigma, station_id):
    """ Standard deviation of the prior of the timing offset of a station.

    Arguments:
        clock_sigma: [float or dict] One value for all stations, a dictionary by station ID (CLOCK_SIGMA for
            the missing ones), or None for no prior.
        station_id: [str] ID of the station.

    Return:
        [float] The standard deviation (s), infinite for no prior.
    """

    # Stations missing from a dictionary take the default
    if isinstance(clock_sigma, dict):
        clock_sigma = clock_sigma.get(station_id, CLOCK_SIGMA)

    if clock_sigma is None:
        return np.inf

    return float(clock_sigma)



class GeocentricMeasurements(object):
    def __init__(self, traj, include_ignored=False, exclude_stations=None, clock_sigma=CLOCK_SIGMA):
        """ Measurements of the stations taken from a Trajectory object, in the units of the geocentric fit.

        Arguments:
            traj: [Trajectory object] Trajectory with the observations infilled. The times are taken from the
                Julian dates of the points, so a trajectory solved or not can be given.

        Keyword arguments:
            include_ignored: [bool] Also use the stations and points the straight-line solver ignored, which
                may only be off its straight line. False by default.
            exclude_stations: [list] IDs of stations not to use. None by default.
            clock_sigma: [float or dict] Standard deviation of the prior of the timing offset of each station
                from its given times (s), one value for all stations or a dictionary by station ID. None
                means no prior. CLOCK_SIGMA by default.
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
                'straight_offset': straight_offsets[id(obs)], \
                'clock_sigma': stationClockSigma(clock_sigma, str(obs.station_id))})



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
    def __init__(self, measurements, atmosphere, n_coeff=1, ablation=False, fit_offsets=True, j4=True, \
        ablation_shape='log'):
        """ Fit of a path propagated under the gravity of the Earth and the drag of the air to the measured
            lines of sight.

        Arguments:
            measurements: [GeocentricMeasurements] Measurements of the stations.
            atmosphere: [AtmosphereProfile] Air density profile.

        Keyword arguments:
            n_coeff: [int] Number of values of the ballistic coefficient, 1 for a constant one, or 2 for one
                which changes smoothly at a fitted time, as after a fragmentation. 1 by default.
            ablation: [bool] With one value, let the ballistic coefficient change over the observed time, as
                for an object which loses mass, in the shape given by ablation_shape. It is constant before
                the observed part. False by default.
            fit_offsets: [bool] Fit the timing offsets of the stations other than the first one, with the
                prior of the clock of each station. True by default.
            j4: [bool] Include the J4 term of the gravity. True by default.
            ablation_shape: [str] With ablation, 'log' for the logarithm of the ballistic coefficient changing
                linearly over the observed time, or 'linear' for the coefficient itself. The parameters are
                the same, the values at the beginning and at the end. 'log' by default.
        """

        self.measurements = measurements
        self.atmosphere = atmosphere
        if ablation and (n_coeff != 1):
            raise ValueError("The ablation is only fitted with one ballistic coefficient")

        self.n_coeff = n_coeff
        self.ablation = ablation
        self.ablation_shape = ablation_shape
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

        # Noise of each station (rad) along and across the apparent motion of the object, updated from the
        #   residuals. Along the motion it also contains the noise of the timing
        self.station_sigma = np.full((len(measurements.stations), 2), np.radians(1.0/3600))

        # Standard deviation of the prior of the timing offset of each station relative to the first one (s)
        clock_sigma = np.array([stat.get('clock_sigma', np.inf) for stat in measurements.stations])
        self.offset_sigma = np.sqrt(clock_sigma**2 + clock_sigma[0]**2)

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

            # Change the logarithm of the coefficient, or the coefficient itself, linearly over the observed
            #   time only
            model = 'ramp' if self.ablation_shape == 'linear' else 'linear'
            ballistic_coeff = BallisticCoeffModel(model, params[6], slope=params[7], t_ref=self.t_ref, \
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



    def modelStates(self, params, times):
        """ Positions and velocities of the path of the parameters at the given times.

        Arguments:
            params: [ndarray] Parameters of the fit.
            times: [ndarray] Times within the observed time widened by MAX_OFFSET (s), from jd_ref.

        Return:
            (positions, velocities): [ndarray] Positions (km) and velocities (km/s), shape (N, 3).
        """

        grid_t, grid_pos, grid_vel = self.modelGrid(params)

        return hermiteInterpolate(grid_t, grid_pos, grid_vel, times)



    def __getstate__(self):
        """ Leave the kept paths out of a pickle. """

        state = dict(self.__dict__)
        state['grid_cache'] = {}

        return state



    def losResiduals(self, params, weighted=True):
        """ Compute the residuals of the lines of sight: the component of the direction to the model position
            perpendicular to the measured direction, split into the parts along and across the apparent
            motion of the object, for every point.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Keyword arguments:
            weighted: [bool] Divide by the noise of the station. True by default.

        Return:
            [ndarray] Residuals (rad, or in units of the noise), along and across the motion for each point.
        """

        self.n_evaluations += 1

        _, _, _, offsets = self.unpack(params)

        # A station whose clock is ahead measured the object at an earlier time
        true_times = [stat['times'] - off for stat, off in zip(self.measurements.stations, offsets)]
        model_pos, model_vel = self.modelStates(params, np.concatenate(true_times))

        res_list = []
        i = 0
        for stat, off, sigma in zip(self.measurements.stations, offsets, self.station_sigma):

            n = len(stat['times'])

            # Rotate the station and the measured directions, which were computed from the local horizontal
            #   coordinates at the recorded time, back to the true time of the measurements
            rot = rotationMatrixZ(-OMEGA_EARTH*off)
            stat_pos = stat['stat_pos'].dot(rot)
            meas = stat['meas_dir'].dot(rot)

            res = losComponents(model_pos[i:i + n], model_vel[i:i + n], stat_pos, meas)
            if weighted:
                res = res/sigma

            res_list.append(res.ravel())
            i += n

        return np.concatenate(res_list)



    def modelDirections(self, params):
        """ Compute the directions from the stations to the model positions, and the directions of the
            apparent motion, in the frame of the measured directions at the recorded times.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            (directions, along): [list] Unit direction vectors to the model positions, and unit vectors
                perpendicular to them along the apparent motion, of each station, shape (N, 3).
        """

        _, _, _, offsets = self.unpack(params)

        true_times = [stat['times'] - off for stat, off in zip(self.measurements.stations, offsets)]
        model_pos, model_vel = self.modelStates(params, np.concatenate(true_times))

        directions = []
        along_list = []
        i = 0
        for stat, off in zip(self.measurements.stations, offsets):

            n = len(stat['times'])

            # The direction at the true time, rotated forward to the recorded time as the measured ones are
            rot = rotationMatrixZ(-OMEGA_EARTH*off)
            stat_pos = stat['stat_pos'].dot(rot)
            model_dir = model_pos[i:i + n] - stat_pos
            model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
            along = apparentMotion(model_vel[i:i + n], stat_pos, model_dir)
            directions.append(model_dir.dot(rot.T))
            along_list.append(along.dot(rot.T))
            i += n

        return directions, along_list



    def residuals(self, params):
        """ Compute the weighted residuals of the fit: those of the lines of sight, the prior of the timing
            offsets, and for two ballistic coefficients the prior which ties them together.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] Residuals in units of their noise.
        """

        res = self.losResiduals(params)

        if self.fit_offsets:
            offsets = self.unpack(params)[3]
            res = np.append(res, offsets[1:]/self.offset_sigma[1:])

        if self.n_coeff == 2:
            res = np.append(res, (params[6] - params[7])/K_PRIOR_DEX)

        return res



    def stationResiduals(self, params):
        """ Compute the RMS residuals of every station along and across the apparent motion.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] RMS residuals (rad), shape (N, 2).
        """

        res = self.losResiduals(params, weighted=False)

        rms = []
        i = 0
        for stat in self.measurements.stations:
            n = len(stat['times'])
            comp = res[i:i + 2*n].reshape(n, 2)
            rms.append(np.sqrt(np.mean(comp**2, axis=0)))
            i += 2*n

        return np.array(rms)



    def stationResidualsRMS(self, params):
        """ Compute the angular RMS residual of every station.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Return:
            [ndarray] RMS residuals (rad).
        """

        return np.sqrt(np.sum(self.stationResiduals(params)**2, axis=1))



    def bic(self, params=None):
        """ Compute the Bayesian information criterion of the fit, with a Gaussian noise of the lines of sight
            whose variance is unknown and different for each station and for the parts along and across the
            apparent motion. Of several models fitted to the same measurements, the one with the lowest value
            is preferred.

        Keyword arguments:
            params: [ndarray] Parameters of the fit. None by default, in which case the fitted ones are used.

        Return:
            [float] The criterion.
        """

        if params is None:
            params = self.params

        res = self.losResiduals(params, weighted=False)

        bic = 0.0
        n_total = 0
        i = 0
        for stat in self.measurements.stations:
            n = len(stat['times'])
            comp = res[i:i + 2*n].reshape(n, 2)
            for k in range(2):
                bic += n*np.log(np.sum(comp[:, k]**2)/n)
            n_total += 2*n
            i += 2*n

        # The fitted parameters and the two noises of each station
        n_params = len(params) + 2*len(self.measurements.stations)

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
        """ Take the RMS residuals of each station along and across the motion as its noise. """

        self.station_sigma = np.maximum(self.stationResiduals(params), np.radians(1.0/3600))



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
            station_sigma: [ndarray] Noise of each station along and across the motion (rad), shape (N, 2).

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



    def unphysical(self, params=None):
        """ Check whether the fitted state is outside the physical bounds, as a diverged fit.

        Keyword arguments:
            params: [ndarray] Parameters of the fit. None by default, in which case the fitted ones are used.

        Return:
            [str] The reason why the state is not physical, or None if it is.
        """

        if params is None:
            params = self.params

        if (params is None) or (not np.all(np.isfinite(params))):
            return "the fitted parameters are not finite"

        pos, vel, _, _ = self.unpack(params)

        speed = np.linalg.norm(vel)
        if speed > MAX_FIT_SPEED:
            return "the fitted speed {:.1f} km/s is above {:.0f} km/s".format(speed, MAX_FIT_SPEED)

        height = float(geodeticHeight(pos))
        if (height < MIN_FIT_HT) or (height > MAX_FIT_HT):
            return "the fitted height {:.1f} km is outside {:.0f}-{:.0f} km".format(height, MIN_FIT_HT, \
                MAX_FIT_HT)

        return None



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



    def entryState(self, height=ENTRY_INTERFACE_HT, t_limit=ENTRY_SEARCH_TIME):
        """ Propagate the fitted path backward to the entry interface, with the ballistic coefficient fitted
            at the beginning of the observed part.

        Keyword arguments:
            height: [float] Height of the entry interface (km). ENTRY_INTERFACE_HT by default.
            t_limit: [float] Longest time to propagate backward (s). ENTRY_SEARCH_TIME by default.

        Return:
            (t, pos, vel): Time (s), position (km) and velocity (km/s) at the entry interface, or None if the
                path does not reach that height.
        """

        pos, vel, _, _ = self.unpack(self.params)

        return self.propagator(self.params).heightCrossing(pos, vel, self.t_ref, height, self.t_ref - t_limit)



def apparentMotion(model_vel, stat_pos, directions):
    """ Unit vectors of the apparent motion of the object seen from a station, perpendicular to the
        directions to it: the part of its velocity relative to the station across the line of sight.

    Arguments:
        model_vel: [ndarray] Inertial velocities of the object (km/s), shape (N, 3).
        stat_pos: [ndarray] Positions of the station in the inertial frame (km), shape (N, 3).
        directions: [ndarray] Unit directions from the station to the object, shape (N, 3).

    Return:
        [ndarray] Unit vectors, shape (N, 3).
    """

    # The station moves with the rotating Earth
    stat_vel = OMEGA_EARTH*np.column_stack([-stat_pos[:, 1], stat_pos[:, 0], np.zeros(len(stat_pos))])
    v_rel = model_vel - stat_vel

    along = v_rel - np.sum(v_rel*directions, axis=1)[:, None]*directions
    norm = np.linalg.norm(along, axis=1)

    # An object moving straight at the station has no direction of motion, take any perpendicular one
    flat = norm < 1e-12
    if np.any(flat):
        ref = np.where(np.abs(directions[flat, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), \
            np.array([[1.0, 0.0, 0.0]]))
        along[flat] = np.cross(directions[flat], ref)
        norm[flat] = np.linalg.norm(along[flat], axis=1)

    return along/norm[:, None]



def losComponents(model_pos, model_vel, stat_pos, meas_dir):
    """ Residuals of the lines of sight of a station: the component of the direction to the model position
        perpendicular to the measured direction, along and across the apparent motion of the object. The
        part along the motion also takes up the error of the timing, so it has a noise of its own.

    Arguments:
        model_pos: [ndarray] Model positions (km), shape (N, 3).
        model_vel: [ndarray] Model inertial velocities (km/s), shape (N, 3).
        stat_pos: [ndarray] Positions of the station (km), shape (N, 3).
        meas_dir: [ndarray] Measured unit directions, shape (N, 3).

    Return:
        [ndarray] Residuals along and across the motion (rad), shape (N, 2).
    """

    model_dir = model_pos - stat_pos
    model_dir /= np.linalg.norm(model_dir, axis=1)[:, None]
    perp = model_dir - np.sum(model_dir*meas_dir, axis=1)[:, None]*meas_dir

    along = apparentMotion(model_vel, stat_pos, meas_dir)
    across = np.cross(meas_dir, along)

    return np.column_stack([np.sum(perp*along, axis=1), np.sum(perp*across, axis=1)])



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



def extrapolationQuantities(fit, t_entry, pos_entry, vel_entry, t_first, pos_first, vel_first):
    """ Length and duration of the extrapolation of the fitted path from the first observed point back to
        the entry interface, and the speed the drag took off on the way.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).
        t_first: [float] Time of the first observed point (s).
        pos_first: [ndarray] Position at the first observed point (km).
        vel_first: [ndarray] Velocity at the first observed point (km/s).

    Return:
        [dict] Duration 'duration' (s) and length 'length' (km) of the path between the entry interface and
            the first observed point, and 'drag_dv' (km/s), the speed at the entry interface minus the one
            the first observed point has there without the drag.
    """

    pos, vel, _, _ = fit.unpack(fit.params)

    # Path length from the states along the extrapolated part
    n_points = int(min(max(np.ceil(t_first - t_entry), 10), 2000))
    times = np.linspace(t_entry, t_first, n_points + 1)
    path_pos, _ = fit.propagator(fit.params).statesAtTimes(pos, vel, fit.t_ref, times)
    length = float(np.sum(np.linalg.norm(np.diff(path_pos, axis=0), axis=1)))

    # Speed at the entry interface on the conic of the first observed point, without the drag
    r_first, r_entry = np.linalg.norm(pos_first), np.linalg.norm(pos_entry)
    speed_nodrag = np.sqrt(max(np.dot(vel_first, vel_first) + 2*GM_EARTH*(1.0/r_entry - 1.0/r_first), 0.0))

    return {'duration': float(t_first - t_entry), 'length': length, \
        'drag_dv': float(np.linalg.norm(vel_entry) - speed_nodrag)}



def solutionQuantities(fit, find_apogee=True, t_first=None):
    """ Compute the reported quantities of a fit: at the first observed point, at the entry interface, at the
        previous apogee, and the ballistic coefficient.

    Arguments:
        fit: [GeocentricFit] The fit.

    Keyword arguments:
        find_apogee: [bool] Propagate back to the previous apogee. True by default.
        t_first: [float] Time of the first observed point (s from the reference Julian date of the
            measurements). None by default, in which case the time of the fitted state is used.

    Return:
        [dict] 'first', 'entry' and 'apogee' from stateQuantities() (the entry and the apogee are None if
            the fitted path does not reach the entry interface, its propagation diverged, or the orbit is
            unbound), 'extrapolation' from extrapolationQuantities() (None if the entry interface is not
            reached),
            'entry_status' ('ok', 'not reached' or 'diverged'), the ballistic coefficients 'coeffs'
            (m^2/kg) and the time of their change 't_switch' (s, or None).
    """

    jd_ref = fit.measurements.jd_ref
    if t_first is None:
        t_first = fit.t_ref

    pos_first, vel_first = fit.stateAt(t_first)
    out = {'first': stateQuantities(pos_first, vel_first, jd_ref + t_first/86400.0), 'entry': None, \
        'apogee': None, 'extrapolation': None, 'entry_status': 'not reached', \
        'coeffs': [float(k) for k in fit.unpack(fit.params)[2]], 't_switch': fit.switchTime(fit.params)}

    entry = fit.entryState()
    if entry is None:
        return out

    t_entry, pos_entry, vel_entry = entry
    if np.all(np.isfinite(pos_entry)) and np.all(np.isfinite(vel_entry)):
        out['extrapolation'] = extrapolationQuantities(fit, t_entry, pos_entry, vel_entry, t_first, \
            pos_first, vel_first)

    # A propagation back through the air with a large ballistic coefficient can run away
    if (out['extrapolation'] is None) or (np.linalg.norm(vel_entry) > MAX_ENTRY_SPEED):
        out['entry_status'] = 'diverged'
        return out

    out['entry_status'] = 'ok'
    out['entry'] = stateQuantities(pos_entry, vel_entry, jd_ref + t_entry/86400.0)

    if find_apogee and out['entry']['bound']:
        apogee = previousApogee(fit, t_entry, pos_entry, vel_entry, out['entry']['period'])
        if apogee is not None:
            out['apogee'] = stateQuantities(apogee[1], apogee[2], jd_ref + apogee[0]/86400.0)

    return out



def resampleDirections(directions, along_dirs, station_sigma, rng):
    """ Add Gaussian noise to unit direction vectors, along and across the apparent motion of the object.

    Arguments:
        directions: [list] Unit direction vectors of each station, shape (N, 3).
        along_dirs: [list] Unit vectors perpendicular to the directions along the apparent motion, of each
            station, shape (N, 3).
        station_sigma: [ndarray] Noise of each station along and across the motion (rad), shape (N, 2).
        rng: [Generator] Random number generator.

    Return:
        [list] The noisy unit direction vectors.
    """

    noisy = []
    for dirs, along, sigma in zip(directions, along_dirs, station_sigma):

        across = np.cross(dirs, along)
        new = dirs + rng.normal(0.0, sigma[0], (len(dirs), 1))*along \
            + rng.normal(0.0, sigma[1], (len(dirs), 1))*across
        noisy.append(new/np.linalg.norm(new, axis=1)[:, None])

    return noisy



def monteCarloRun(args):
    """ One Monte Carlo run: resample the measured directions around the fitted path with the noise of each
        station, change the shape of the air density profile, fit again from the nominal solution, and
        compute the reported quantities. With a ballistic coefficient which changes along the track, every
        other run changes it in the other shape (log-linear or linear), as the shape is not known.

    Arguments:
        args: [tuple] The measurements, the air density profile, the number of ballistic coefficients, the
            ablation flag and the shape of the change of the ballistic coefficient, whether the timing
            offsets are fitted, the nominal parameters, the noise of each station (rad), the seed of the
            random numbers, whether to find the previous apogee, the time of the first observed point (s),
            the height to which the density change is referred (km), and the days to search for close
            encounters with the nominal backward path (or None not to search).

    Return:
        [dict] Quantities from solutionQuantities() and the closest approach to the Moon 'encounter' without
            its path, or None if the run failed.
    """

    measurements, atmosphere, n_coeff, ablation, ablation_shape, fit_offsets, params, station_sigma, seed, \
        find_apogee, t_first, shape_ref_ht, encounter = args

    rng = np.random.default_rng(seed)

    nominal = GeocentricFit(measurements, atmosphere, n_coeff=n_coeff, ablation=ablation, \
        fit_offsets=fit_offsets, ablation_shape=ablation_shape)
    directions, along_dirs = nominal.modelDirections(params)

    # The shape of the change of the ballistic coefficient along the track is not known, so every other run
    #   takes the other one, with the same values at the beginning and the end
    if seed%2 == 1:
        ablation_shape = 'linear' if ablation_shape == 'log' else 'log'

    directions = resampleDirections(directions, along_dirs, station_sigma, rng)

    # A random error of the scale height of the air density, which the ballistic coefficient cannot absorb
    if shape_ref_ht is not None:
        atmosphere = atmosphere.withShapeError(rng.normal(0.0, DENSITY_SHAPE_SIGMA), shape_ref_ht)

    try:
        fit = GeocentricFit(measurements.withDirections(directions), atmosphere, n_coeff=n_coeff, \
            ablation=ablation, fit_offsets=fit_offsets, ablation_shape=ablation_shape).refit(params, \
            station_sigma)

        # A run whose fit did not converge or left the physical bounds is not used
        if (not fit.success) or (fit.unphysical() is not None):
            return None

        quantities = solutionQuantities(fit, find_apogee=find_apogee, t_first=t_first)

        # The closest approach to the Moon, compared with the nominal backward path
        if (encounter is not None) and (quantities['entry'] is not None):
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
            'end_reason' ('left_hill', 'atmosphere', 'moon', 'limit' or 'one_revolution'), the largest
            geocentric Keplerian energy on the path 'max_energy' (km^2/s^2), whether the object was unbound
            or beyond three Hill radii of the Earth earlier 'earlier_unbound' and the days before the entry
            when it last was 'earlier_unbound_days' (None if it was not), the stored path 'track' (days
            before entry, positions) and, with a nominal track, the days over which this path stays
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

    # Whether the object was unbound or beyond three Hill radii of the Earth before, the criterion of a
    #   capture of Granvik et al. (2012)
    max_energy, earlier_days = earlierUnbound(times, positions, velocities, reason, t_entry)

    # The closest point of the stored path
    moon, _ = thirdBodyPositionsFast(jd_ref + times/86400.0)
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
    out['max_energy'] = max_energy
    out['earlier_unbound'] = earlier_days is not None
    out['earlier_unbound_days'] = earlier_days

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



def earlierUnbound(times, positions, velocities, end_reason, t_entry):
    """ Find whether the path propagated back from the entry interface was unbound from the Earth (a positive
        geocentric Keplerian energy) or left three Hill radii of the Earth. Only the points above the entry
        interface count, as the drag propagated backward in time through the air adds energy, as when the
        backward path re-enters the atmosphere at an earlier perigee.

    Arguments:
        times: [ndarray] Decreasing times of the path (s).
        positions: [ndarray] Positions (km), shape (N, 3).
        velocities: [ndarray] Velocities (km/s), shape (N, 3).
        end_reason: [str] Why the backward propagation stopped, 'left_hill' when it left three Hill radii.
        t_entry: [float] Time of the entry interface (s).

    Return:
        (max_energy, earlier_days):
            - max_energy: [float] The largest energy on the path above the entry interface (km^2/s^2).
            - earlier_days: [float] The days before the entry at which the object was last unbound or beyond
                three Hill radii, or None if it was not.
    """

    energies = 0.5*np.sum(velocities**2, axis=1) - GM_EARTH/np.linalg.norm(positions, axis=1)
    above = np.atleast_1d(geodeticHeight(positions)) >= ENTRY_INTERFACE_HT
    above[0] = True

    max_energy = float(np.max(energies[above]))

    earlier = np.where((energies > 0) & above)[0]
    if len(earlier):
        return max_energy, float((t_entry - times[earlier[0]])/86400.0)

    if end_reason == 'left_hill':
        return max_energy, float((t_entry - times[-1])/86400.0)

    return max_energy, None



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



def backwardCapture(capture, encounter, encounter_runs):
    """ Decide the flag of a temporary capture from the path propagated back from the entry interface: an
        object bound within three Hill radii of the Earth at the entry (the criterion of Granvik et al.
        2012) is flagged as a possible temporarily captured object only if the backward path shows that it
        was unbound or beyond three Hill radii earlier, in the nominal solution and in at least half of the
        Monte Carlo runs. If it stayed bound for the whole backward span in both, this is said instead. If
        they disagree, as the backward path is chaotic after close encounters, only the numbers are given.

    Arguments:
        capture: [dict] The criterion at the entry interface, from captureCriteria().
        encounter: [dict] The nominal backward path, from moonEncounter(), or None if not searched.
        encounter_runs: [list] The backward paths of the Monte Carlo runs.

    Return:
        [dict] The days propagated back 'span_days' and the reason of the stop 'end_reason', whether the
            object was unbound or beyond three Hill radii earlier 'earlier_unbound' and the days before the
            entry 'earlier_unbound_days', the fraction of the Monte Carlo runs which show it 'mc_fraction'
            (None without runs), and the flag 'flag' (None if there is none), or None without a backward
            path.
    """

    if encounter is None:
        return None

    out = {'span_days': encounter['span_days'], 'end_reason': encounter['end_reason'], \
        'earlier_unbound': encounter['earlier_unbound'], \
        'earlier_unbound_days': encounter['earlier_unbound_days'], 'mc_fraction': None, 'flag': None}

    runs = [run for run in encounter_runs if 'earlier_unbound' in run]
    fraction = 1.0 if encounter['earlier_unbound'] else 0.0
    if runs:
        out['mc_fraction'] = float(np.mean([run['earlier_unbound'] for run in runs]))
        fraction = out['mc_fraction']

    if not capture['met']:
        return out

    if encounter['earlier_unbound'] and (fraction >= 0.5):
        out['flag'] = CAPTURE_FLAG

    elif (not encounter['earlier_unbound']) and (fraction < 0.5):
        out['flag'] = BOUND_FLAG.format(encounter['span_days'])

    return out



def extrapolationUncertain(nominal, mc_sigma):
    """ Whether the orbit at the entry interface is uncertain because of its extrapolation from the observed
        part, by the limits EXTRAPOLATION_MAX_LENGTH, EXTRAPOLATION_MAX_DRAG_DV and
        EXTRAPOLATION_MAX_SPEED_SIGMA.

    Arguments:
        nominal: [dict] Quantities of the nominal solution, from solutionQuantities().
        mc_sigma: [dict] Monte Carlo standard deviations by epoch.

    Return:
        [list] The reasons why it is uncertain, empty if it is not.
    """

    reasons = []

    if nominal['entry_status'] == 'diverged':
        reasons.append("the propagation back to the entry interface diverged")

    extrap = nominal['extrapolation']
    if extrap is not None:

        if extrap['length'] > EXTRAPOLATION_MAX_LENGTH:
            reasons.append("extrapolated over {:.0f} km".format(extrap['length']))

        if abs(extrap['drag_dv']) > EXTRAPOLATION_MAX_DRAG_DV:
            reasons.append("the drag before the first observed point took off {:.0f} m/s".format( \
                1000*extrap['drag_dv']))

    speed_sigma = mc_sigma.get('entry', {}).get('speed')
    if (speed_sigma is not None) and (speed_sigma > EXTRAPOLATION_MAX_SPEED_SIGMA):
        reasons.append("Monte Carlo spread of the speed {:.0f} m/s".format(1000*speed_sigma))

    return reasons



def routingDecision(geo_traj):
    """ Decide whether an object goes to the geocentric pipeline or to the normal (heliocentric) one, from
        the geocentric solution. The object is unbound if it is unbound at the first observed point, as the
        drag before it only took energy away. If it is bound there, the Monte Carlo runs at the entry
        interface decide (the nominal solution if there are none), unless the path was extrapolated over a
        long grazing part through the air, where the orbit before the atmosphere is uncertain and the
        object is taken as bound. A fit of a short track which departs from the straight-line solution is
        not trusted and goes to the normal pipeline.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.

    Return:
        [dict] 'geocentric' (bool, True for the geocentric pipeline), 'reason' (str), 'flag' (str or None,
            the other solution which the Monte Carlo runs allow), 'bound_first' (bool), 'energy_first'
            (km^2/s^2), 'bound_fraction_first' and 'bound_fraction_entry' (fractions of the Monte Carlo runs
            bound at the first observed point and at the entry interface, None without them).
    """

    nominal = geo_traj.nominal
    first = nominal['first']

    out = {'geocentric': False, 'reason': "", 'flag': None, 'bound_first': bool(first['bound']), \
        'energy_first': keplerianEnergy(first['pos'], first['vel']), 'bound_fraction_first': None, \
        'bound_fraction_entry': None}

    if geo_traj.unbound_fraction_first is not None:
        out['bound_fraction_first'] = 1.0 - geo_traj.unbound_fraction_first

    if geo_traj.unbound_fraction is not None:
        out['bound_fraction_entry'] = 1.0 - geo_traj.unbound_fraction

    # A fit which moved far from the straight-line solution of a short track is not trusted
    check = geo_traj.straight_check
    if (check is not None) and (not check['consistent']):
        out['reason'] = "the fit departs from the straight-line solution (average speed {:.2f} against " \
            "{:.2f} km/s)".format(check['v_avg_fit'], check['v_avg_straight'])
        return out

    # Unbound at the first observed point, so also before the atmosphere
    if not first['bound']:
        out['reason'] = "unbound at the first observed point"
        if out['bound_fraction_first']:
            out['flag'] = "geocentric solution possible: {:.0f}% of MC runs bound at the first observed " \
                "point".format(100*out['bound_fraction_first'])
        return out

    # Bound at the first observed point, with a long extrapolation to the entry interface, as for a
    #   decaying satellite on a grazing path
    extrap = nominal['extrapolation']
    if (nominal['entry_status'] == 'not reached') or ((extrap is not None) \
        and (extrap['length'] > EXTRAPOLATION_MAX_LENGTH)):
        out['geocentric'] = True
        out['reason'] = "bound at the first observed point, the orbit before the atmosphere is uncertain " \
            "(long extrapolation)"
        return out

    # Otherwise the Monte Carlo runs at the entry interface decide, or the nominal solution without them
    bound_fraction = out['bound_fraction_entry']
    if bound_fraction is None:
        bound_fraction = 1.0 if (nominal['entry'] is not None) and nominal['entry']['bound'] else 0.0

    out['geocentric'] = bool(bound_fraction >= ROUTING_BOUND_FRACTION)
    if out['geocentric']:
        out['reason'] = "bound at the entry interface"
        if bound_fraction < 1:
            out['flag'] = "heliocentric solution possible: {:.0f}% of MC runs unbound".format(100*(1 \
                - bound_fraction))

    else:
        out['reason'] = "bound at the first observed point but unbound at the entry interface"
        if nominal['entry_status'] == 'diverged':
            out['reason'] = "bound at the first observed point, the propagation back to the entry " \
                "interface diverged"
        if bound_fraction > 0:
            out['flag'] = "geocentric solution possible: {:.0f}% of MC runs bound".format(100*bound_fraction)

    return out



class GeocentricTrajectory(object):
    def __init__(self, traj, mc_runs=MC_RUNS, cores=1, find_apogee=True, atmosphere=None, \
        exclude_stations=None, drag_models=None, density_along_track=True, clock_sigma=CLOCK_SIGMA, \
        fit_offsets=True, include_ignored=None, density_shape_mc=True, find_encounters=True, \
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
            clock_sigma: [float or dict] Standard deviation of the prior of the timing offset of each station
                from the times of the straight-line solution (s), one value or a dictionary by station ID.
                None means no prior. CLOCK_SIGMA by default.
            fit_offsets: [bool] Fit the timing offsets of the stations. True by default.
            include_ignored: [bool] Also use the stations and points the straight-line solver ignored. None by
                default, in which case they are used for tracks longer than LONG_TRACK_DURATION.
            density_shape_mc: [bool] Change the shape of the air density profile in each Monte Carlo run.
                True by default.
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
        self.clock_sigma = clock_sigma
        self.fit_offsets = fit_offsets
        self.include_ignored = include_ignored
        self.density_shape_mc = density_shape_mc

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
        self.unbound_fraction_first = None
        self.fallback_reason = None
        self.capture = None
        self.straight_check = None
        self.routing = None
        self.find_encounters = find_encounters
        self.encounter_days = encounter_days
        self.encounter = None
        self.encounter_mc = None



    def log(self, text):
        """ Print the progress if verbose. """

        if self.verbose:
            print(text)



    def makeMeasurements(self, exclude_stations):
        """ Take the measurements from the trajectory. The stations and points the straight-line solver
            ignored are added on a long track, as set by include_ignored.

        Arguments:
            exclude_stations: [list] IDs of stations not to use.

        Return:
            [GeocentricMeasurements] The measurements.
        """

        include_ignored = self.include_ignored
        if include_ignored is None:
            used = GeocentricMeasurements(self.traj, include_ignored=False, \
                exclude_stations=exclude_stations, clock_sigma=self.clock_sigma)
            include_ignored = (len(used.stations) < 2) or (np.diff(used.timeRange())[0] > LONG_TRACK_DURATION)
            if not include_ignored:
                return used

        return GeocentricMeasurements(self.traj, include_ignored=include_ignored, \
            exclude_stations=exclude_stations, clock_sigma=self.clock_sigma)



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
            the first and the last observed points, on the straight-line solution. On a track longer than
            DENSITY_NODE_TRACK_LENGTH, the density is tabulated at points every DENSITY_NODE_SPACING along it.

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

            # Ground points of the observed part, and their distances along the ground
            times = np.linspace(t_min, t_max, 101)
            points = [_groundPoint(t) for t in times]
            units = np.array([[np.cos(pt[0])*np.cos(pt[1]), np.cos(pt[0])*np.sin(pt[1]), np.sin(pt[0])] \
                for pt in points])
            dist = np.concatenate([[0.0], np.cumsum(R_MEAN_EARTH*np.arccos(np.clip(np.sum(units[1:] \
                *units[:-1], axis=1), -1.0, 1.0)))])

            track = [points[0], points[-1]]
            if dist[-1] > DENSITY_NODE_TRACK_LENGTH:
                n_nodes = int(np.ceil(dist[-1]/DENSITY_NODE_SPACING)) + 1
                track = [points[int(np.argmin(np.abs(dist - d)))] for d in np.linspace(0.0, dist[-1], \
                    n_nodes)]
                self.log("Air density tabulated at {:d} points along the {:.0f} km track".format(n_nodes, \
                    dist[-1]))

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
                early_fit = GeocentricFit(early, self.atmosphere, fit_offsets=self.fit_offsets).fit( \
                    early_pos, early_vel, ballistic_coeff=coeff)
                early_pos, early_vel = early_fit.params[0:3], early_fit.params[3:6]
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                self.log("The fit of the early part of the track failed")
                early_fit = None
                break

        if early_fit is not None:
            n_offsets = len(self.measurements.stations) - 1 if self.fit_offsets else 0
            early_params = np.concatenate([early_fit.params[:7], np.zeros(n_offsets)])
            starts.append((early_fit.params[0:3], early_fit.params[3:6], 10**early_fit.params[6], \
                early_params))

        first_single = None
        for i, (pos_start, vel_start, coeff_start, start_params) in enumerate(starts):

            single = GeocentricFit(self.measurements, self.atmosphere, fit_offsets=self.fit_offsets).fit( \
                pos_start, vel_start, ballistic_coeff=coeff_start)

            # If the fit with a constant coefficient ends where the one from the first start did, and the
            #   other models start from the same state as there, they would end there too, so they are not
            #   fitted again. With their own starting parameters, as from the early part of the track, they
            #   are fitted
            same_state = (first_single is not None) and sameFittedState(first_single.params, single.params) \
                and ((start_params is None) or sameFittedState(first_single.params, start_params))
            if first_single is None:
                first_single = single

            fits = {'constant': single}
            if same_state:
                self.log("  start {:d}: the same state as the first start, the other models are not fitted " \
                    "again".format(i + 1))

            elif 'two_values' in self.drag_models:
                fits['two_values'] = GeocentricFit(self.measurements, self.atmosphere, n_coeff=2, \
                    fit_offsets=self.fit_offsets).fit(pos_start, vel_start, single=single, \
                    start_params=start_params)
            for name in ['along_track', 'along_track_linear']:
                if (name in self.drag_models) and (not same_state):
                    fits[name] = GeocentricFit(self.measurements, self.atmosphere, ablation=True, \
                        ablation_shape=ABLATION_SHAPES[name], fit_offsets=self.fit_offsets).fit(pos_start, \
                        vel_start, single=single, start_params=start_params)

            # The constant model is always fitted, as the others start from it
            if 'constant' not in self.drag_models:
                del fits['constant']

            # Keep the best converged fit of each model over the starting states
            for name, fit in fits.items():

                if not fit.success:
                    self.log("  start {:d}, {:s}: the fit did not converge".format(i + 1, \
                        DRAG_MODEL_NAMES[name]))
                    continue

                reason = fit.unphysical()
                if reason is not None:
                    self.log("  start {:d}, {:s}: rejected, {:s}".format(i + 1, DRAG_MODEL_NAMES[name], \
                        reason))
                    continue

                bic = fit.bic()
                self.log("  start {:d}, {:s}: BIC = {:.1f}, runtime {:.1f} s".format(i + 1, \
                    DRAG_MODEL_NAMES[name], bic, fit.runtime))
                if (name not in self.models) or (bic < self.models[name][1]):
                    self.models[name] = (fit, bic)

        if not self.models:
            raise ValueError("No fit of the drag models converged within the physical bounds")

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

        # The stations which carry the beginning or the end of the track are kept, as without them the path
        #   would be extrapolated over the part they saw
        kept = [stat for stat in self.measurements.stations if stat['station_id'] not in bad]
        t_min, t_max = self.measurements.timeRange()
        kept_min = min([np.min(stat['times']) for stat in kept])
        kept_max = max([np.max(stat['times']) for stat in kept])
        if (kept_min > t_min + (t_max - t_min)/3) or (kept_max < t_max - (t_max - t_min)/3):
            self.log("The stations with large residuals carry the beginning or the end of the track and " \
                "are kept: " + ", ".join(bad))
            return []

        return bad



    def formalUncertainties(self):
        """ Propagate the formal covariance of the fitted parameters to the quantities at the first observed
            point and at the entry interface, with derivatives by finite differences.
        """

        self.formal_sigma = {}

        cov = self.fit.covariance()
        if cov is None:
            return

        n_params = 6 + self.fit.n_coeff_params
        steps = np.array([1e-3]*3 + [1e-6]*3 + [1e-3]*self.fit.n_coeff + [1e-2]*(self.fit.n_coeff_params \
            - self.fit.n_coeff))
        if self.fit.ablation:
            steps[7] = 1e-3

        t_first = self.observedTimeRange()[0]
        jd_ref = self.measurements.jd_ref

        def _quantities(params, epoch):
            fit = copy.copy(self.fit)
            fit.params = params
            if epoch == 'first':
                pos, vel = fit.stateAt(t_first)
                q = stateQuantities(pos, vel, jd_ref + t_first/86400.0)
            else:
                entry = fit.entryState()
                if entry is None:
                    return None
                q = stateQuantities(entry[1], entry[2], jd_ref + entry[0]/86400.0)
            return np.array([q[key] if q[key] is not None else np.nan for key in FORMAL_KEYS], dtype=float)

        for epoch in ['first', 'entry']:

            if (epoch == 'entry') and (self.nominal['entry'] is None):
                continue

            base = _quantities(self.fit.params, epoch)
            if base is None:
                continue

            jac = np.zeros((len(FORMAL_KEYS), n_params))
            for k in range(n_params):
                params = self.fit.params.copy()
                params[k] += steps[k]
                shifted = _quantities(params, epoch)
                if shifted is None:
                    jac = None
                    break
                diff = shifted - base
                for j, key in enumerate(FORMAL_KEYS):
                    if key in ANGLE_KEYS:
                        diff[j] = wrapAngleDiff(diff[j])
                jac[:, k] = diff/steps[k]

            if jac is None:
                continue

            cov_q = jac.dot(cov[:n_params, :n_params]).dot(jac.T)
            self.formal_sigma[epoch] = {key: float(np.sqrt(max(cov_q[j, j], 0.0))) \
                for j, key in enumerate(FORMAL_KEYS)}



    def shapeReferenceHeight(self):
        """ Height of the middle of the observed part (km), to which the changes of the shape of the air
            density profile in the Monte Carlo runs are referred, as the ballistic coefficient takes up a
            change of the density there.
        """

        beg, end = self.observedPart()

        return 0.5*(beg['ht'] + end['ht'])



    def monteCarlo(self):
        """ Run the Monte Carlo runs and compute the spread of the quantities. """

        if self.mc_runs <= 0:
            return

        t_first = self.observedTimeRange()[0]
        shape_ref_ht = self.shapeReferenceHeight() if self.density_shape_mc else None

        encounter = None
        if self.encounter is not None:
            encounter = (self.encounter_days, self.encounter['track'])

        args = [(self.measurements, self.atmosphere, self.fit.n_coeff, self.fit.ablation, \
            self.fit.ablation_shape, self.fit.fit_offsets, self.fit.params, self.fit.station_sigma, seed, \
            self.find_apogee, t_first, shape_ref_ht, encounter) for seed in range(self.mc_runs)]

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

        self.unbound_fraction_first = float(np.mean([not res['first']['bound'] for res in self.mc_results]))

        # Runs whose path does not reach the entry interface or diverged on the way count as unbound there,
        #   as the propagation back through the air only adds energy
        self.unbound_fraction = float(np.mean([(res['entry'] is None) or (not res['entry']['bound']) \
            for res in self.mc_results]))

        # Standard deviations, circular for the angles
        for epoch in ['first', 'entry', 'apogee']:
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

        self.measurements = self.makeMeasurements(self.exclude_stations)
        pos, vel = self.initialState()
        if self.atmosphere is None:
            self.atmosphere = self.atmosphereProfile(pos, vel)

        self.log("Fitting the drag models...")
        self.fitModels(pos, vel)

        # Reject the stations whose residuals are far larger than those of the others, and fit again. If the
        #   new fit fails, the one with all stations is kept
        bad = self.badStations()
        if bad:
            self.log("Rejected stations: " + ", ".join(bad))
            kept = (self.measurements, self.models, self.model, self.fit)
            self.measurements = self.makeMeasurements(self.exclude_stations + bad)
            self.models = {}
            try:
                self.fitModels(pos, vel)
                self.rejected_stations = bad
            except ValueError as e:
                self.log("The fit without the rejected stations failed, all are kept: {:s}".format(str(e)))
                self.fallback_reason = str(e)
                self.measurements, self.models, self.model, self.fit = kept

        self.log("Chosen drag model: {:s}".format(DRAG_MODEL_NAMES[self.model]))

        self.nominal = solutionQuantities(self.fit, find_apogee=self.find_apogee, \
            t_first=self.observedTimeRange()[0])
        if self.nominal['entry_status'] != 'ok':
            self.log("The fitted path does not give the state at the entry interface: {:s}".format( \
                self.nominal['entry_status']))

        self.formalUncertainties()

        # The closest approach to the Moon before the entry
        if self.find_encounters and (self.nominal['entry'] is not None):
            self.log("Searching for close encounters with the Moon...")
            self.encounter = entryEncounter(self.fit, self.nominal['entry'], self.encounter_days)

        self.log("Monte Carlo runs...")
        self.monteCarlo()

        # The criterion of a temporary capture, also as the fraction of the Monte Carlo runs which meet it
        self.capture = None
        if self.nominal['entry'] is not None:
            self.capture = captureCriteria(self.nominal['entry'], self.nominal['apogee'])
            self.capture['mc_fraction'] = None
            mc_entry = [res for res in self.mc_results if res['entry'] is not None]
            if mc_entry:
                self.capture['mc_fraction'] = float(np.mean([captureCriteria(res['entry'], \
                    res['apogee'])['met'] for res in mc_entry]))

            # Whether the object was unbound or beyond three Hill radii on the path back from the entry
            self.capture['backward'] = backwardCapture(self.capture, self.encounter, \
                [res['encounter'] for res in self.mc_results if 'encounter' in res])

        self.straight_check = self.straightLineConsistency()
        self.routing = routingDecision(self)

        self.runtime = time.time() - t_start
        self.log("Done in {:.1f} s".format(self.runtime))

        return self



    def straightLineConsistency(self):
        """ Compare the average speed of the stations on the fitted path with the one of the straight-line
            solution (Trajectory.v_avg, the mean over the stations of the distance between their first and
            last point divided by the time), for a track shorter than LONG_TRACK_DURATION which a straight
            line describes well.

        Return:
            [dict] 'v_avg_fit' and 'v_avg_straight' (km/s), 'rel_diff' and 'consistent' (bool), or None if
                the straight-line solution has no average speed or the track is long.
        """

        v_avg_straight = getattr(self.traj, 'v_avg', None)
        if (v_avg_straight is None) or (not np.isfinite(v_avg_straight)) or (v_avg_straight <= 0):
            return None

        t_min, t_max = self.measurements.timeRange()
        if t_max - t_min > LONG_TRACK_DURATION:
            return None

        offsets = self.fit.unpack(self.fit.params)[3]

        speeds = []
        for stat, off in zip(self.measurements.stations, offsets):
            times = np.array([stat['times'][0], stat['times'][-1]]) - off
            if times[1] <= times[0]:
                continue
            pos, _ = self.fit.modelStates(self.fit.params, times)
            speeds.append(np.linalg.norm(pos[1] - pos[0])/(times[1] - times[0]))

        if not speeds:
            return None

        v_avg_fit = float(np.mean(speeds))
        v_avg_straight = float(v_avg_straight)/1000.0
        rel_diff = (v_avg_fit - v_avg_straight)/v_avg_straight

        return {'v_avg_fit': v_avg_fit, 'v_avg_straight': v_avg_straight, 'rel_diff': float(rel_diff), \
            'consistent': bool(abs(rel_diff) <= STRAIGHT_SPEED_TOLERANCE)}



    def stationTable(self):
        """ The fitted noise and timing offset of each station.

        Return:
            [list] Dictionaries with the station ID, location (deg, m), number of points, RMS residual
                (arcsec) in total and along and across the motion, and timing offset (s), the one added to the
                input times of the station in total, by the straight-line solver and by this fit.
        """

        rms = self.fit.stationResiduals(self.fit.params)
        offsets = self.fit.unpack(self.fit.params)[3]

        table = []
        for stat, res, off in zip(self.measurements.stations, rms, offsets):
            table.append({'station_id': stat['station_id'], 'lat': float(np.degrees(stat['lat'])), \
                'lon': float(np.degrees(stat['lon'])), 'ele': stat['ele'], 'n_points': len(stat['times']), \
                'rms': float(np.degrees(np.sqrt(np.sum(res**2)))*3600), \
                'rms_along': float(np.degrees(res[0])*3600), 'rms_across': float(np.degrees(res[1])*3600), \
                'offset': stat['straight_offset'] - float(off)})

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
        capture_flag = None
        if (self.capture is not None) and (self.capture.get('backward') is not None):
            capture_flag = self.capture['backward']['flag']

        return {
            'routing': self.routing,
            'straight_check': self.straight_check,
            'capture': self.capture,
            'encounter': {key: value for key, value in self.encounter.items() if key != 'track'} \
                if self.encounter is not None else None,
            'encounter_mc': self.encounter_mc,
            'flag': capture_flag,
            'drag_model': self.model,
            'bic': {name: float(bic) for name, (_, bic) in self.models.items()},
            'coeffs': self.nominal['coeffs'],
            't_switch': self.nominal['t_switch'],
            'first': _state(self.nominal['first']),
            'entry': _state(self.nominal['entry']),
            'apogee': _state(self.nominal['apogee']),
            'entry_status': self.nominal['entry_status'],
            'extrapolation': self.nominal['extrapolation'],
            'extrapolation_uncertain': extrapolationUncertain(self.nominal, self.mc_sigma),
            'formal_sigma': self.formal_sigma,
            'mc_sigma': self.mc_sigma,
            'mc_runs': len(self.mc_results),
            'unbound_fraction': self.unbound_fraction,
            'unbound_fraction_first': self.unbound_fraction_first,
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

        # Which pipeline the object belongs to
        routing = rep['routing']
        lines.append("Solution: {:s} ({:s})".format("geocentric" if routing['geocentric'] else \
            "heliocentric, for the normal pipeline", routing['reason']))
        if routing['flag'] is not None:
            lines.append("Flag: {:s}".format(routing['flag']))
        if rep['flag'] is not None:
            lines.append("Flag: {:s}".format(rep['flag']))
        if rep['unbound_fraction_first'] is not None:
            lines.append("MC runs unbound: {:.0f}% at the first observed point".format( \
                100*rep['unbound_fraction_first']) + ("" if rep['unbound_fraction'] is None \
                else ", {:.0f}% at the entry interface".format(100*rep['unbound_fraction'])))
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
                sigma_text = " (+/- {:.1f}%)".format(100*(10**sigmas[i] - 1))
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

        # The state at the first observed point is the main result, the orbit at the entry interface and at
        #   the previous apogee are extrapolated from it
        extrap = rep['extrapolation']
        uncertain = rep['extrapolation_uncertain']
        for epoch, title in [('first', "At the first observed point (the measured state, the main result)"), \
            ('entry', "At the entry interface ({:.0f} km), extrapolated back from the first observed " \
                "point".format(ENTRY_INTERFACE_HT)), ('apogee', "At the previous apogee, extrapolated back")]:

            state = rep[epoch]
            lines.append(title)

            if epoch == 'entry':
                if extrap is not None:
                    lines.append(("    Extrapolation: {:.1f} s, {:.0f} km of path, the drag took off " \
                        + "{:.0f} m/s on the way").format(extrap['duration'], extrap['length'], \
                        1000*extrap['drag_dv']))
                if uncertain:
                    lines.append("    UNCERTAIN: " + "; ".join(uncertain))

            if (epoch == 'apogee') and uncertain and (state is not None):
                lines.append("    UNCERTAIN, as the orbit at the entry interface")

            if state is None:
                if epoch == 'entry':
                    lines.append("    Not available: the fitted path {:s}".format("does not reach it" \
                        if rep['entry_status'] == 'not reached' else "diverged on the way back"))
                else:
                    lines.append("    Not available")
                lines.append("")
                continue

            mc = rep['mc_sigma'].get(epoch, {})
            formal = rep['formal_sigma'].get(epoch, {})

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
        if capture is not None:
            lines.append("Capture by the Earth (criterion of Granvik et al. 2012: E < 0 within 3 Hill radii)")
            energy_text = "    Geocentric Keplerian energy E = {:.4f} km^2/s^2 at the entry " \
                "interface".format(capture['energy_entry'])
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
                lines.append("    MC runs which meet the criterion: {:.0f}%".format( \
                    100*capture['mc_fraction']))

            # The path back from the entry, which tells a capture from an object which has long orbited the
            #   Earth
            backward = capture.get('backward')
            if backward is None:
                lines.append("    The path back from the entry was not propagated, so a capture cannot be " \
                    + "told from an object which has long orbited the Earth")
            else:
                lines.append("    Path back from the entry: {:.2f} days, stopped {:s}".format( \
                    backward['span_days'], BACKWARD_END_REASONS[backward['end_reason']]))
                text = "    Unbound or beyond 3 R_H earlier: {:s}".format( \
                    "yes" if backward['earlier_unbound'] else "no")
                if backward['earlier_unbound_days'] is not None:
                    text += ", {:.2f} days before the entry".format(backward['earlier_unbound_days'])
                if backward['mc_fraction'] is not None:
                    text += " (MC {:.0f}%)".format(100*backward['mc_fraction'])
                lines.append(text)
                if capture['met'] and (backward['flag'] is None):
                    lines.append("    The nominal path and the Monte Carlo runs disagree, so no flag is " \
                        + "given")
            lines.append("")

        # Close encounters with the Moon
        if rep['encounter'] is not None:
            lines += self.encounterLines(rep['encounter'], rep['encounter_mc'])
            lines.append("")

        # Uncertainties
        lines.append("Monte Carlo runs: {:d}".format(rep['mc_runs']))
        if self.density_shape_mc:
            lines.append(("The uncertainties include the measurement noise and an error of the shape of " \
                + "the air density profile ({:.0f}% per 20 km of height)").format(100*DENSITY_SHAPE_SIGMA))
        else:
            lines.append("The uncertainties are those of the measurement noise, the air density model is " \
                + "not varied")
        lines.append("")

        # Stations
        if rep['rejected_stations']:
            lines.append("Rejected stations (large residuals): " + ", ".join(rep['rejected_stations']))
        if rep['excluded_stations']:
            lines.append("Excluded stations: " + ", ".join(rep['excluded_stations']))
        lines.append("Stations (the offset is added to the input times of the station, the residuals are " \
            + "along and across the motion):")
        lines.append("    ID        Lat (deg)  Lon (deg)  Ele (m)  Points  RMS along, across (arcsec)  " \
            + "Offset (s)")
        for stat in rep['stations']:
            lines.append("    {:8s} {:+10.5f} {:+10.5f} {:8.1f} {:7d} {:12.1f} {:13.1f} {:+13.3f}".format( \
                stat['station_id'], stat['lat'], stat['lon'], stat['ele'], stat['n_points'], \
                stat['rms_along'], stat['rms_across'], stat['offset']))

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

    arg_parser.add_argument('--clocksigma', metavar='CLOCK_SIGMA', type=float, default=CLOCK_SIGMA, \
        help="Standard deviation of the prior of the timing offset of each station from the times of the straight-line solution (s). {:.1f} by default.".format(CLOCK_SIGMA))

    arg_parser.add_argument('--holdclocks', action='store_true', \
        help="Do not fit the timing offsets of the stations, keep the times of the straight-line solution.")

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
        drag_models=cml_args.dragmodels, clock_sigma=cml_args.clocksigma, \
        fit_offsets=(not cml_args.holdclocks), find_encounters=(not cml_args.noencounters), \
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
