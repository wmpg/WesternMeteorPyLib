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
import collections
import contextlib
import copy
import datetime
import io
import multiprocessing
import os
import sys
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
from wmpl.Trajectory.Trajectory import measurementTypeText, reportFooter
from wmpl.Utils.Math import boundaryDistance, circularInterval, hermiteInterpolate, percentileSigma, \
    rotationMatrixZ
from wmpl.Utils.Misc import spreadText, valueFormat
from wmpl.Utils.OSTools import mkdirP
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.PlotMap import GroundMap
from wmpl.Utils.Plotting import stationColors
from wmpl.Utils.TrajConversions import cartesian2Geo, eciDateToJ2000, eciJ2000ToDate, eciToEcef, \
    geodeticHeight, jd2Date, jd2LST, raDec2AltAz_vect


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

# Step before the first measurement (s), exactly representable when extending the grid by whole steps
GRID_EXTENSION = 1.0/32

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

# Number of the Monte Carlo runs of the density model, which are only reported
MC_RUNS_DENSITY = 30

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
BACKWARD_END_REASONS = {'left_hill': "when the object went beyond 10 Earth Hill radii", \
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

# Time to propagate back to search for close encounters if one was found by then (days)
ENCOUNTER_DAYS = 365.0

# Without a close encounter by ENCOUNTER_DAYS, the search goes on to this many times that, as lunar ejecta
#   reach the Earth up to two years after the launch
ENCOUNTER_SPAN_FACTOR = 2.0

# The search for close encounters stops beyond this many Hill radii of the Earth, from where the object does
#   not come back within the span. An excursion beyond three Hill radii which comes back is followed
ENCOUNTER_FAR_HILL = 10.0

# A close encounter within this many lunar Hill radii which is more recent than the arrival from beyond three
#   Hill radii of the Earth makes the object a possible lunar ejecta rather than a capture
ENCOUNTER_PRIORITY_N_HILL = 1.0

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

# Number of points of a step of a path back at which its distance from the Moon is checked
MOON_CROSSING_POINTS = 50

# Number of points of the observed part among which the lowest one is found
LOWEST_POINT_SAMPLES = 200

# Lowest height of the previous perigee passage which the object can have come out of (km)
SURVIVAL_MIN_HT = 80.0

# Longest time to propagate back for the previous perigee, in osculating periods at the entry interface
SURVIVAL_SEARCH_PERIODS = 1.5

# Fraction of the Monte Carlo runs which must agree with the nominal outcome of the survival test for it to be
#   taken as the outcome, and the fraction of the runs bound at the entry interface of a viable candidate
SURVIVAL_AGREEMENT = 0.5
VIABLE_BOUND_FRACTION = 0.9

# Upper limits of the apogee heights of orbits in low Earth orbit (LEO), medium Earth orbit (MEO), and of the
#   geostationary transfer and Molniya orbits (HEO/GTO, apogees of 35,800-40,000 km) (km)
LEO_APOGEE_HT = 2000.0
MEO_APOGEE_HT = 30000.0
GTO_APOGEE_HT = 50000.0

# Mean distance of the Moon (km), between orbits inside and beyond the orbit of the Moon
MOON_DISTANCE = 384400.0

# An apogee closer to the Earth than this cannot come within ENCOUNTER_N_HILL lunar Hill radii of the Moon
#   (km)
MOON_REACH = MOON_PERIGEE_DISTANCE - ENCOUNTER_N_HILL*LUNAR_HILL_RADIUS

# A speed below the escape speed by more than this fraction is larger than the systematic errors of the speeds
#   of the GMN meteors, which are a few percent
LARGE_SPEED_DEFICIT = 0.06

# A bound object is poorly constrained if fewer than this fraction of the Monte Carlo runs are bound at the
#   entry interface, or if the spread of the speed there is larger than this (km/s)
CONSTRAINED_BOUND_FRACTION = 0.95
CONSTRAINED_SPEED_SIGMA = 0.15

# A flag applies if at least this fraction of the Monte Carlo runs meet its criterion, and does not apply if
#   at most this one does, otherwise it is undetermined. The runs sample the uncertainty of the solution, so a
#   flag which 90% of them meet holds at about the 1.3 sigma level of a Gaussian, and with 30 runs each limit
#   allows 3 runs on the other side, the tail of the spread
FLAG_APPLIES_FRACTION = 0.9
FLAG_NOT_FRACTION = 0.1

# Classes of the interpretation of an object, for scripts
INTERPRETATION_CLASSES = ['heliocentric', 'artificial_reentry', 'artificial_deorbit', 'artificial_meo', \
    'natural_capture', 'lunar_ejecta', 'inconsistent', 'undetermined']

# The classes of the artificial objects, whose state at the entry interface is the fitted one (K held at its
#   value at the first observed point), while the one of the other objects is the lower bound of the speed
ARTIFICIAL_CLASSES = ['artificial_reentry', 'artificial_deorbit', 'artificial_meo']

# Limits of the data and of the fit which the diagnosis of an undetermined object reports: the smallest
#   convergence angle (deg), the shortest track (s), the fewest points, the largest residual across the motion
#   (arcsec), the largest fraction of the points of one station, the difference of the BIC below which two
#   drag models are not told apart (Kass & Raftery 1995), the largest spread of log10 K (dex), and the largest
#   spread of a clock offset (s)
DIAGNOSIS_MIN_CONV_ANGLE = 15.0
DIAGNOSIS_SHORT_TRACK = 1.0
DIAGNOSIS_FEW_POINTS = 40
DIAGNOSIS_LARGE_RESIDUAL = 120.0
DIAGNOSIS_DOMINANT_FRACTION = 0.6
DIAGNOSIS_BIC_AMBIGUOUS = 6.0
DIAGNOSIS_LOG_K_SIGMA = 0.3
DIAGNOSIS_CLOCK_SIGMA = 0.01

# The extrapolation to the entry interface is said to spread the speed if the Monte Carlo spread there is
#   larger than this factor times the one at the first observed point
DIAGNOSIS_SPREAD_FACTOR = 3.0

# Names and titles of the flags of the report, in their order there
FLAG_TITLES = [
    ('viable_candidate', "VIABLE NATURAL GEOCENTRIC CANDIDATE"),
    ('artificial_reentry', "artificial re-entry (LEO/MEO/HEO/GTO)"),
    ('controlled_deorbit', "possible controlled deorbit"),
    ('artificial_meo', "artificial MEO/GTO-like orbit, previous perigee in the atmosphere"),
    ('natural_capture', "possible natural capture"),
    ('temporary_capture', "possible temporarily captured object (Granvik et al. 2012)"),
    ('lunar_ejecta', "possible lunar ejecta"),
    ('close_lunar_encounter', "close lunar encounter (< 3 lunar Hill radii)"),
    ('intersects_moon', "backward path intersects the Moon"),
    ('inconsistent', "physically inconsistent bound orbit"),
    ('previous_perigee_failed', "did not survive the previous perigee passage"),
    ('bound_backward', "bound for the whole backward span"),
    ('heliocentric', "heliocentric meteor (normal pipeline)"),
    ('heliocentric_possible', "heliocentric solution possible"),
    ('geocentric_possible', "geocentric solution possible"),
    ('extrapolation_uncertain', "extrapolation to 122 km uncertain"),
    ('poorly_constrained', "poorly constrained bound orbit"),
    ('straight_line_departure', "fit departs from the straight-line solution"),
    ('stations_rejected', "stations rejected"),
    ('drag_at_limit', "ballistic coefficient at the limit of its range"),
    ]

# Names of the drag models
DRAG_MODEL_NAMES = {'constant': "constant K", 'two_values': "two K values", \
    'along_track': "K changing along the track", 'along_track_linear': "K changing linearly along the track"}

# Labels of the ballistic coefficients of each drag model
COEFF_LABELS = {'constant': ["K"], 'two_values': ["K before the change", "K after the change"], \
    'along_track': ["K at the beginning", "K at the end"], \
    'along_track_linear': ["K at the beginning", "K at the end"]}

# Shapes of the change of K along the track: its logarithm or K itself changes linearly with time
ABLATION_SHAPES = {'along_track': 'log', 'along_track_linear': 'linear'}

# Quantities with formal uncertainties at the first observed point and at the entry interface
FORMAL_KEYS = ['speed', 'speed_ground', 'entry_angle', 'entry_angle_ground', 'a', 'e', 'i', 'node', 'peri', \
    'true_anomaly', 'perigee_ht', 'apogee_ht', 'period', 'mean_motion', 'energy', 'ra', 'dec', 'azim', \
    'elev', 'ra_ground', 'dec_ground', 'azim_ground', 'elev_ground', 'lat', 'lon', 'ht', 'ht_msl']

# Quantities with Monte Carlo uncertainties
REPORT_KEYS = FORMAL_KEYS

# Quantities which are angles in degrees, wrapped at 360
ANGLE_KEYS = ['node', 'peri', 'true_anomaly', 'lon', 'ra', 'azim', 'ra_ground', 'azim_ground']

# Osculating elements of the covariance matrix of the orbit in the report
COVARIANCE_ELEMENTS = ['a', 'e', 'i', 'node', 'peri', 'true_anomaly']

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

# Lines of the orbit block of the report: key, label, unit, format of the value and of its uncertainty
ORBIT_LINES = [
    ('a', "a     ", "km", "{:>12.3f}", "{:.3f}"),
    ('e', "e     ", "", "{:>12.6f}", "{:.6f}"),
    ('i', "i     ", "deg", "{:>12.5f}", "{:.5f}"),
    ('node', "node  ", "deg", "{:>12.5f}", "{:.5f}"),
    ('peri', "peri  ", "deg", "{:>12.5f}", "{:.5f}"),
    ('true_anomaly', "f     ", "deg", "{:>12.5f}", "{:.5f}"),
    ('perigee_ht', "Hp    ", "km (perigee height)", "{:>12.3f}", "{:.3f}"),
    ('apogee_ht', "Ha    ", "km (apogee height)", "{:>12.3f}", "{:.3f}"),
    ('period', "P     ", "min", "{:>12.4f}", "{:.4f}"),
    ('mean_motion', "n     ", "rev/day", "{:>12.6f}", "{:.6f}"),
    ('energy', "E     ", "km^2/s^2 (geocentric Keplerian energy)", "{:>12.5f}", "{:.5f}"),
    ]

# Lines of the radiant block of the report: key, label, unit, format of the value and of its uncertainty
RADIANT_LINES = [
    ('ra', "R.A.      ", "deg", "{:>10.5f}", "{:.5f}"),
    ('dec', "Dec       ", "deg", "{:>+10.5f}", "{:.5f}"),
    ('azim', "Azimuth   ", "deg", "{:>10.5f}", "{:.5f}"),
    ('elev', "Elevation ", "deg", "{:>+10.5f}", "{:.5f}"),
    ('speed', "Speed     ", "km/s", "{:>10.5f}", "{:.5f}"),
    ('entry_angle', "Entry ang.", "deg (below the horizontal)", "{:>10.5f}", "{:.5f}"),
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



    def modelGrid(self, params, times=None):
        """ Propagate the path over the observed time and the requested times. Keep the path for the small
            changes of the timing offsets in the finite differences of the fit.

        Arguments:
            params: [ndarray] Parameters of the fit.

        Keyword arguments:
            times: [ndarray] Times corrected for the station offsets (s). None for the full range of
                allowed offsets, by default.

        Return:
            (grid_t, grid_pos, grid_vel): [ndarray] Times (s), positions (km) and velocities (km/s) of the
                path.
        """

        # Backward integration with a large trial drag can diverge before the first observation
        before = MAX_OFFSET
        if times is not None:
            before = GRID_EXTENSION*max(1, np.ceil((self.t_min - np.min(times))/GRID_EXTENSION))

        # Keep the forward grid fixed so a change of one clock cannot move the other stations' points
        t_min = self.t_min - before
        t_max = self.t_max + MAX_OFFSET

        # Use the same interpolation grid for the same request regardless of earlier clock offsets
        key = np.asarray(params[:6 + self.n_coeff_params], dtype=np.float64).tobytes()
        if key in self.grid_cache:
            grid = self.grid_cache[key]
            if (grid[0][0] == t_min) and (grid[0][-1] == t_max):
                return grid

        pos, vel, _, _ = self.unpack(params)
        grid = self.propagator(params).stateGrid(pos, vel, self.t_ref, t_min, t_max, \
            back_step=GRID_EXTENSION)

        # Keep only the latest paths
        if (key not in self.grid_cache) and (len(self.grid_cache) >= GRID_CACHE_SIZE):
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

        grid_t, grid_pos, grid_vel = self.modelGrid(params, times)

        return hermiteInterpolate(grid_t, grid_pos, grid_vel, times)



    def __getstate__(self):
        """ Leave the kept paths out of a pickle. """

        state = dict(self.__dict__)
        state['grid_cache'] = {}

        return state



    def __setstate__(self, state):
        """ Load a pickle without kept paths, also one of an older version of the solver, which kept none.

        Arguments:
            state: [dict] The attributes of the pickle.
        """

        self.__dict__.update(state)
        self.grid_cache = {}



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
            'entry_angle_ground' (deg below the local horizontal), the apparent radiant (the direction the
            object comes from) in the inertial frame 'ra', 'dec', 'azim' and 'elev' and relative to the ground
            'ra_ground', 'dec_ground', 'azim_ground' and 'elev_ground' (deg, equatorial of date, azimuth +E of
            due N), the geocentric Keplerian energy 'energy' (km^2/s^2), the distances of the perigee and the
            apogee from the centre of the Earth 'perigee_dist' and 'apogee_dist' (km, None if unbound), 'lat'
            and 'lon' (deg), 'ht' (km above the ellipsoid) and 'ht_msl' (km above the mean sea level),
            'bound' (bool), the Julian date 'jd' and the state 'pos' and 'vel' (km, km/s, ECI of date).
    """

    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)

    out = geocentricElements(pos, vel)

    # Velocity relative to the ground, which rotates with the Earth
    vel_ground = vel - OMEGA_EARTH*np.array([-pos[1], pos[0], 0.0])
    out['speed_ground'] = float(np.linalg.norm(vel_ground))

    lat, lon, ht_msl = cartesian2Geo(jd, *(1000.0*pos))

    # The local vertical is the normal of the ellipsoid, turned to the inertial frame by the local sidereal
    #   time
    lst = np.radians(jd2LST(jd, np.degrees(lon))[0])
    up = np.array([np.cos(lat)*np.cos(lst), np.cos(lat)*np.sin(lst), np.sin(lat)])
    east = np.array([-np.sin(lst), np.cos(lst), 0.0])
    north = np.cross(up, east)

    # Angles below the local horizontal
    out['entry_angle'] = float(np.degrees(np.arcsin(-np.dot(up, vel)/np.linalg.norm(vel))))
    out['entry_angle_ground'] = float(np.degrees(np.arcsin(-np.dot(up, vel_ground)/out['speed_ground'])))

    # The apparent radiants, the directions from which the object comes
    for suffix, vel_vect in [('', vel), ('_ground', vel_ground)]:
        rad = -vel_vect/np.linalg.norm(vel_vect)
        out['ra' + suffix] = float(np.degrees(np.arctan2(rad[1], rad[0]))%360)
        out['dec' + suffix] = float(np.degrees(np.arcsin(np.clip(rad[2], -1.0, 1.0))))
        out['azim' + suffix] = float(np.degrees(np.arctan2(np.dot(rad, east), np.dot(rad, north)))%360)
        out['elev' + suffix] = float(np.degrees(np.arcsin(np.clip(np.dot(rad, up), -1.0, 1.0))))

    out['energy'] = float(0.5*np.dot(vel, vel) - GM_EARTH/np.linalg.norm(pos))
    out['perigee_dist'] = float(out['a']*(1 - out['e']))
    out['apogee_dist'] = float(out['a']*(1 + out['e'])) if out['e'] < 1 else None
    out['lat'] = float(np.degrees(lat))
    out['lon'] = float(np.degrees(lon))
    out['ht'] = float(geodeticHeight(pos))
    out['ht_msl'] = float(ht_msl/1000.0)

    out['bound'] = bool(out['e'] < 1)
    out['jd'] = jd
    out['pos'] = pos
    out['vel'] = vel

    return out



def previousApogee(fit, t_entry, pos_entry, vel_entry, period, drag=True):
    """ Propagate the fitted path from the entry interface back to the previous apogee, with the tides of the
        Moon and the Sun and the drag of the air.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).
        period: [float] Osculating period at the entry interface (min).

    Keyword arguments:
        drag: [bool] With the drag of the fit (K held at its value at the first observed point), or without
            the drag, as for the lower bound of the speed at the entry interface (see lowerBoundEntry()). True
            by default.

    Return:
        (t, pos, vel): Time (s), position (km) and velocity (km/s) at the previous apogee, or None if it is
            not found within APOGEE_SEARCH_PERIODS periods or APOGEE_SEARCH_MAX_DAYS.
    """

    period_s = 60.0*period
    step = max(APOGEE_SEARCH_STEP, period_s/APOGEE_SEARCH_POINTS)

    search_time = min(APOGEE_SEARCH_PERIODS*period_s, 86400.0*APOGEE_SEARCH_MAX_DAYS)

    prop = fit.propagator(fit.params, third_bodies=True) if drag else encounterPropagator(fit)

    return prop.apsisCrossing(pos_entry, vel_entry, t_entry, t_entry - search_time, step=step)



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



def solutionQuantities(fit, find_apogee=True, t_first=None, t_last=None):
    """ Compute the reported quantities of a fit: at the first observed point, at the entry interface, at the
        previous apogee, and the ballistic coefficient.

    Arguments:
        fit: [GeocentricFit] The fit.

    Keyword arguments:
        find_apogee: [bool] Propagate back to the previous apogee. True by default.
        t_first: [float] Time of the first observed point (s from the reference Julian date of the
            measurements). None by default, in which case the time of the fitted state is used.
        t_last: [float] Time of the last observed point (s). None by default, in which case the last and the
            lowest points are not computed.

    Return:
        [dict] 'first', 'entry' and 'apogee' from stateQuantities() (the entry and the apogee are None if
            the fitted path does not reach the entry interface, its propagation diverged, or the orbit is
            unbound), the fitted state at the entry interface 'entry_upper' (the upper bound of its speed, the
            same as 'entry'), the lower bound from lowerBoundEntry() 'entry_lower' (None without the entry),
            the previous apogees from each bound 'apogee_upper' and 'apogee_lower', 'last' and 'lowest', the
            last and the lowest observed points (None without t_last), 'extrapolation' from
            extrapolationQuantities() (None if the entry interface is not reached),
            'entry_status' ('ok', 'not reached' or 'diverged'), the ballistic coefficients 'coeffs'
            (m^2/kg), the time of their change 't_switch' (s, or None) and the fitted timing offsets of the
            stations 'offsets' (s).
    """

    jd_ref = fit.measurements.jd_ref
    if t_first is None:
        t_first = fit.t_ref

    pos_first, vel_first = fit.stateAt(t_first)
    out = {'first': stateQuantities(pos_first, vel_first, jd_ref + t_first/86400.0), 'entry': None, \
        'entry_upper': None, 'entry_lower': None, 'apogee': None, 'apogee_upper': None, \
        'apogee_lower': None, 'last': None, 'lowest': None, 'extrapolation': None, \
        'entry_status': 'not reached', 'coeffs': [float(k) for k in fit.unpack(fit.params)[2]], \
        't_switch': fit.switchTime(fit.params), \
        'offsets': [float(x) for x in fit.unpack(fit.params)[3]]}

    # The last and the lowest points of the observed part
    if t_last is not None:
        pos, vel, _, _ = fit.unpack(fit.params)
        times = np.linspace(t_first, t_last, LOWEST_POINT_SAMPLES)
        path_pos, path_vel = fit.propagator(fit.params).statesAtTimes(pos, vel, fit.t_ref, times)
        i_low = int(np.argmin(geodeticHeight(path_pos)))
        out['last'] = stateQuantities(path_pos[-1], path_vel[-1], jd_ref + t_last/86400.0)
        out['lowest'] = stateQuantities(path_pos[i_low], path_vel[i_low], jd_ref + times[i_low]/86400.0)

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
    out['entry_upper'] = out['entry']

    # The lower bound of the speed at the entry interface, without the drag above the first observed point
    lower = lowerBoundEntry(fit, t_first, pos_first, vel_first)
    if lower is not None:
        out['entry_lower'] = stateQuantities(lower[1], lower[2], jd_ref + lower[0]/86400.0)

    # The previous apogee from each bound, as the state of a natural meteoroid is reported from the lower one
    if find_apogee:
        out['apogee_upper'] = entryApogee(fit, out['entry_upper'], jd_ref)
        out['apogee_lower'] = entryApogee(fit, out['entry_lower'], jd_ref, drag=False)
        out['apogee'] = out['apogee_upper']

    return out



def entryApogee(fit, entry, jd_ref, drag=True):
    """ The previous apogee of a state at the entry interface, see previousApogee().

    Arguments:
        fit: [GeocentricFit] The fit.
        entry: [dict] The state at the entry interface, from stateQuantities(), or None.
        jd_ref: [float] The reference Julian date of the measurements.

    Keyword arguments:
        drag: [bool] With the drag of the fit, see previousApogee(). True by default.

    Return:
        [dict] The quantities at the previous apogee from stateQuantities(), or None if the state is None or
            unbound or the apogee is not found.
    """

    if (entry is None) or (not entry['bound']):
        return None

    t_entry = (entry['jd'] - jd_ref)*86400.0
    apogee = previousApogee(fit, t_entry, entry['pos'], entry['vel'], entry['period'], drag=drag)
    if apogee is None:
        return None

    return stateQuantities(apogee[1], apogee[2], jd_ref + apogee[0]/86400.0)



def observedTimes(measurements, offsets):
    """ Earliest and latest true time of the measurements, with the fitted timing offsets of the stations
        removed.

    Arguments:
        measurements: [GeocentricMeasurements] The measurements.
        offsets: [list] The fitted timing offsets of the stations (s).

    Return:
        (t_min, t_max): [float] Times from the reference Julian date of the measurements (s).
    """

    times = np.concatenate([stat['times'] - off for stat, off in zip(measurements.stations, offsets)])

    return float(np.min(times)), float(np.max(times))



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
            random numbers, whether to find the previous apogee (if the run survived its previous perigee
            passage), the time of the first observed point of the nominal solution, at which the states of
            the runs are compared (s), the height to which the density change is referred (km), the days to
            search for close encounters with the nominal backward path or None without one (or None not to
            search), and whether to do the survival test of the previous perigee passage. The last observed
            point of each run is at its own time, with its own timing offsets.

    Return:
        [dict] Quantities from solutionQuantities(), the closest approach to the Moon 'encounter' without
            its path, and the survival test 'survival', or None if the run failed.
    """

    measurements, atmosphere, n_coeff, ablation, ablation_shape, fit_offsets, params, station_sigma, seed, \
        find_apogee, t_first, shape_ref_ht, encounter, survival = args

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

        # The last and the lowest observed points up to the last measurement, with the timing offsets of the
        #   run
        _, t_last = observedTimes(measurements, fit.unpack(fit.params)[3])
        quantities = solutionQuantities(fit, find_apogee=False, t_first=t_first, t_last=t_last)
        quantities['seed'] = seed

        # The survival test of the previous perigee passage
        if survival and (quantities['entry'] is not None):
            quantities['survival'] = backwardSurvival(fit, quantities)

        # A run which did not survive its previous perigee passage is not propagated further back, as the
        #   nominal one, whatever the nominal one did
        run_survival = quantities.get('survival')
        propagated_back = (run_survival is None) or survivalAllows(run_survival)

        # The previous apogee from each bound
        if find_apogee and propagated_back:
            jd_ref = measurements.jd_ref
            quantities['apogee_upper'] = entryApogee(fit, quantities['entry_upper'], jd_ref)
            quantities['apogee_lower'] = entryApogee(fit, quantities['entry_lower'], jd_ref, drag=False)
            quantities['apogee'] = quantities['apogee_upper']

        # The close encounters with the Moon, compared with the nominal backward path if there is one
        if (encounter is not None) and (quantities['entry'] is not None) and propagated_back:
            encounter_days, nominal_track = encounter
            run_encounter = backwardEncounter(fit, quantities, encounter_days, nominal_track=nominal_track)
            if run_encounter is not None:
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



def encounterPropagator(fit):
    """ The propagator of the search for close encounters with the Moon: the gravity of the Earth and the
        tides of the Moon and the Sun, without the drag. Above the entry interface the drag changes the speed
        of a meteoroid by a few m/s at most, and an earlier perigee passage through the upper air is taken as
        an error of the path, which in truth passed above it (the survival test, with the drag, decides
        whether the previous passage could be survived).

    Arguments:
        fit: [GeocentricFit] The fit.

    Return:
        [GeocentricPropagator] The propagator.
    """

    return GeocentricPropagator(j4=fit.j4, third_bodies=True, jd_ref=fit.measurements.jd_ref)



def insideMoon(prop, jd_ref, t, pos):
    """ Whether a position is inside the Moon: by the table of the tides, and near its surface by the
        ephemeris, as the table is interpolated.

    Arguments:
        prop: [GeocentricPropagator] The propagator, with the table of the tides.
        jd_ref: [float] Julian date of the time 0.
        t: [float] Time (s).
        pos: [ndarray] Position (km).

    Return:
        [bool] True if inside.
    """

    dist = np.linalg.norm(pos - prop.moonAt(t))
    if dist > 1.01*MOON_RADIUS:
        return False

    moon, _ = thirdBodyPositions([jd_ref + t/86400.0], frame_jd=jd_ref)

    return bool(np.linalg.norm(pos - moon[0]) < MOON_RADIUS)



def crossesMoon(prop, jd_ref, previous, t, pos, vel):
    """ Whether a path reaches the surface of the Moon at a stored state or on the step to it from the
        previous stored state. A grazing path can cross the surface between two states outside it, so the
        step is interpolated from the positions and the velocities at its ends (see hermiteInterpolate()) when
        it is long enough to reach the Moon, and its closest point to the Moon is checked (see insideMoon()).

    Arguments:
        prop: [GeocentricPropagator] The propagator, with the table of the tides.
        jd_ref: [float] Julian date of the time 0.
        previous: [tuple] Time (s), position (km) and velocity (km/s) of the previous stored state, or None.
        t: [float] Time of the state (s).
        pos: [ndarray] Position (km).
        vel: [ndarray] Velocity (km/s).

    Return:
        [bool] True if the path reaches the surface of the Moon.
    """

    if insideMoon(prop, jd_ref, t, pos):
        return True

    if previous is None:
        return False

    # A step too short to reach the Moon from its ends, with the motion of the Moon over it
    t_prev, pos_prev, vel_prev = previous
    moon_prev, moon_now = prop.moonAt(t_prev), prop.moonAt(t)
    reach = np.linalg.norm(pos - pos_prev) + np.linalg.norm(moon_now - moon_prev) + MOON_RADIUS
    if min(np.linalg.norm(pos - moon_now), np.linalg.norm(pos_prev - moon_prev)) > reach:
        return False

    # The closest point of the interpolated step to the Moon
    times = np.linspace(t_prev, t, MOON_CROSSING_POINTS)[1:-1]
    fine_pos, _ = hermiteInterpolate(np.array([t_prev, t]), np.array([pos_prev, pos]), \
        np.array([vel_prev, vel]), times)
    moon = np.array([prop.moonAt(time) for time in times])
    k = int(np.argmin(np.linalg.norm(fine_pos - moon, axis=1)))

    return insideMoon(prop, jd_ref, times[k], fine_pos[k])



def refineApproach(prop, jd_ref, times, positions, velocities, i):
    """ Find the closest approach to the Moon around a stored point of a backward path again, with a fine
        step, propagating from the stored state before it.

    Arguments:
        prop: [GeocentricPropagator] The propagator of the path.
        jd_ref: [float] Julian date of the time 0.
        times: [ndarray] Decreasing times of the path (s).
        positions: [ndarray] Positions (km), shape (N, 3).
        velocities: [ndarray] Velocities (km/s), shape (N, 3).
        i: [int] Index of the closest stored point.

    Return:
        (distance, jd, rel_speed, pos): The distance from the centre of the Moon (km), the Julian date, the
            speed relative to the Moon (km/s) and the position of the object (km, ECI of the date of the
            approach).
    """

    moon, _ = thirdBodyPositionsFast(jd_ref + times[i:i + 1]/86400.0, frame_jd=jd_ref)
    distance = float(np.linalg.norm(positions[i] - moon[0]))
    jd = jd_ref + times[i]/86400.0
    pos, vel = positions[i], velocities[i]

    i_beg = min(i + ENCOUNTER_REFINE_STEPS, len(times) - 1)
    i_end = max(i - ENCOUNTER_REFINE_STEPS, 0)
    if i_beg > i_end:
        fine_t = np.linspace(times[i_beg], times[i_end], ENCOUNTER_REFINE_POINTS)
        grid = prop.stateGrid(positions[i_beg], velocities[i_beg], times[i_beg], times[i_beg], times[i_end], \
            step=(times[i_end] - times[i_beg])/ENCOUNTER_REFINE_POINTS)
        fine_pos, fine_vel = hermiteInterpolate(grid[0], grid[1], grid[2], fine_t)
        fine_moon, _ = thirdBodyPositions(jd_ref + fine_t/86400.0, frame_jd=jd_ref)
        fine_dist = np.linalg.norm(fine_pos - fine_moon, axis=1)
        k = int(np.argmin(fine_dist))
        if fine_dist[k] < distance:
            distance = float(fine_dist[k])
            jd = jd_ref + fine_t[k]/86400.0
            pos, vel = fine_pos[k], fine_vel[k]

    # Velocity of the Moon by differences of its positions one second apart
    moon_before, _ = thirdBodyPositions([jd - 1.0/86400.0], frame_jd=jd_ref)
    moon_after, _ = thirdBodyPositions([jd + 1.0/86400.0], frame_jd=jd_ref)
    moon_vel = (moon_after[0] - moon_before[0])/2.0

    # The position in the frame of date of the approach, from the fixed axes of the propagation
    pos = eciJ2000ToDate(jd, eciDateToJ2000(jd_ref, pos))

    return distance, jd, float(np.linalg.norm(vel - moon_vel)), [float(x) for x in pos]



def moonEncounter(fit, t_entry, pos_entry, vel_entry, encounter_days=ENCOUNTER_DAYS, nominal_track=None):
    """ Find the close encounters with the Moon of the path before the atmosphere, propagated backward from
        the entry interface with the tides of the Moon and the Sun (see encounterPropagator()). The last close
        encounter before the entry, the most recent one, is the one reported, as the path before it is the
        least certain; without one, the closest approach. The propagation goes on through earlier perigee
        passages which stay above SURVIVAL_MIN_HT and through excursions beyond three Hill radii of the Earth
        which return, and stops when the path goes lower in the air, beyond ENCOUNTER_FAR_HILL Hill radii of
        the Earth, at the surface of the Moon (a possible lunar origin), after encounter_days if a close
        encounter was found by then, and otherwise after ENCOUNTER_SPAN_FACTOR times encounter_days. An orbit
        whose apogee cannot come within ENCOUNTER_N_HILL lunar Hill radii of the Moon is propagated over one
        revolution only.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).

    Keyword arguments:
        encounter_days: [float] Time to propagate back if a close encounter is found by then (days).
            ENCOUNTER_DAYS by default.
        nominal_track: [tuple] Days before entry and positions (km) of the nominal backward path, for the
            time over which this path stays coherent with it. None by default.

    Return:
        [dict] The reported approach: the distance from the centre of the Moon 'min_distance' (km), in lunar
            radii 'min_lunar_radii' and lunar Hill radii 'min_lunar_hill', its Julian date 'jd' and the days
            before the entry 'days_before_entry', the speed relative to the Moon 'rel_speed' (km/s), the
            position of the object then 'position' (km, ECI of date, a list), whether it is a close encounter
            'close' (within ENCOUNTER_N_HILL lunar Hill radii), and the number of the
            close encounters 'n_close'. The closest approach of the whole path 'closest_lunar_hill' and
            'closest_days_before_entry', and whether the path intersects the Moon 'intersects'. Also the days
            propagated 'span_days', the reason of the stop 'end_reason' ('left_hill', 'atmosphere', 'moon',
            'limit' or 'one_revolution'), the passages through the upper air which the path went through
            'passages' (days before the entry, lowest height in km), the largest geocentric Keplerian energy
            on the path 'max_energy' (km^2/s^2), whether the object was unbound or beyond three Hill radii of
            the Earth earlier 'earlier_unbound' and the days before the entry when it last was
            'earlier_unbound_days' (None if it was not), the stored path 'track' (days before entry,
            positions) and, with a nominal track, the days over which this path stays within
            COHERENCE_LIMIT of it 'coherent_days'.
    """

    jd_ref = fit.measurements.jd_ref

    # An orbit whose apogee stays far below the Moon is followed over one revolution
    elem = geocentricElements(pos_entry, vel_entry)
    span = ENCOUNTER_SPAN_FACTOR*encounter_days*86400.0
    one_revolution = False
    if (elem['e'] < 1) and (elem['a']*(1 + elem['e']) < MOON_REACH):
        span = min(span, 60.0*elem['period'])
        one_revolution = True

    prop = encounterPropagator(fit)
    close_limit = ENCOUNTER_N_HILL*LUNAR_HILL_RADIUS

    # The local minima of the distance to the Moon within the close encounter limit, the last two distances,
    #   and the passages through the upper air
    state = {'last': [], 'minima': [], 'passage': None, 'passages': [], 'previous': None}

    def _stop(t, pos, vel):

        if np.linalg.norm(pos) > ENCOUNTER_FAR_HILL*HILL_RADIUS_EARTH:
            return 'left_hill'

        # A path back to the surface of the Moon, where the point mass of the Moon is no longer valid, also
        #   between the stored states
        dist = np.linalg.norm(pos - prop.moonAt(t))
        previous = state['previous']
        state['previous'] = (t, np.array(pos, dtype=float), np.array(vel, dtype=float))
        if crossesMoon(prop, jd_ref, previous, t, pos, vel):
            return 'moon'

        last = state['last']
        if (len(last) == 2) and (last[1][1] < last[0][1]) and (last[1][1] < dist) \
            and (last[1][1] < close_limit):
            state['minima'].append(last[1])
        state['last'] = last[-1:] + [(t, dist)]

        # A passage through the upper air is followed, one lower than the survival height ends the path
        if t < t_entry - 60.0:
            ht = float(geodeticHeight(pos))
            if ht < SURVIVAL_MIN_HT:
                return 'atmosphere'

            if ht < ENTRY_INTERFACE_HT:
                if (state['passage'] is None) or (ht < state['passage'][1]):
                    state['passage'] = (t, ht)

            elif state['passage'] is not None:
                state['passages'].append(state['passage'])
                state['passage'] = None

        # The span is extended only if no close encounter was found within it
        if (t < t_entry - encounter_days*86400.0) and any([t_min >= t_entry - encounter_days*86400.0 \
            for t_min, _ in state['minima']]):
            return 'limit'

        return None

    times, positions, velocities, reason = prop.propagateBackward(pos_entry, vel_entry, t_entry, \
        t_entry - span, _stop)
    if (reason == 'limit') and one_revolution:
        reason = 'one_revolution'

    # The distances from the Moon along the stored path
    moon, _ = thirdBodyPositionsFast(jd_ref + times/86400.0, frame_jd=jd_ref)
    dist = np.linalg.norm(positions - moon, axis=1)

    # Whether the object was unbound or beyond three Hill radii of the Earth before, the criterion of a
    #   capture of Granvik et al. (2012)
    max_energy, earlier_days = earlierUnbound(times, positions, velocities, reason, t_entry, moon_dist=dist)

    # The closest point of the stored path, and the last close encounter
    i_closest = int(np.argmin(dist))
    closest = refineApproach(prop, jd_ref, times, positions, velocities, i_closest)

    i_report = i_closest
    if state['minima']:
        i_report = int(np.argmin(np.abs(times - state['minima'][0][0])))
    elif reason == 'moon':
        i_report = len(times) - 1

    reported = closest
    if i_report != i_closest:
        reported = refineApproach(prop, jd_ref, times, positions, velocities, i_report)

    out = {'min_distance': reported[0], 'jd': reported[1], 'rel_speed': reported[2], 'position': reported[3]}
    out['days_before_entry'] = float(t_entry/86400.0 + jd_ref - out['jd'])
    out['min_lunar_radii'] = out['min_distance']/MOON_RADIUS
    out['min_lunar_hill'] = out['min_distance']/LUNAR_HILL_RADIUS
    out['close'] = bool(out['min_lunar_hill'] < ENCOUNTER_N_HILL)
    out['n_close'] = len(state['minima']) + (1 if reason == 'moon' else 0)
    out['closest_lunar_hill'] = closest[0]/LUNAR_HILL_RADIUS
    out['closest_days_before_entry'] = float(t_entry/86400.0 + jd_ref - closest[1])
    out['intersects'] = bool((closest[0] < MOON_RADIUS) or (reason == 'moon'))
    out['span_days'] = float((t_entry - times[-1])/86400.0)
    out['end_reason'] = reason
    out['passages'] = [(float((t_entry - t)/86400.0), float(ht)) for t, ht in state['passages']]
    out['max_energy'] = max_energy
    out['earlier_unbound'] = earlier_days is not None
    out['earlier_unbound_days'] = earlier_days

    # The path at regular times before the entry, and at its end
    days_before = (t_entry - times)/86400.0
    track_days = np.append(np.arange(0.0, days_before[-1], ENCOUNTER_TRACK_STEP), days_before[-1])
    track_pos = np.array([np.interp(track_days, days_before, positions[:, k]) for k in range(3)]).T
    out['track'] = (track_days, track_pos)

    # How long the path stays close to the nominal one, compared at the regular times and at the end of their
    #   common span
    out['coherent_days'] = None
    if nominal_track is not None:
        common = min(track_days[-1], nominal_track[0][-1])
        grid = np.append(track_days[track_days < common], common)
        run_pos = np.array([np.interp(grid, track_days, track_pos[:, k]) for k in range(3)]).T
        nominal_pos = np.array([np.interp(grid, nominal_track[0], nominal_track[1][:, k]) \
            for k in range(3)]).T
        diverged = np.where(np.linalg.norm(run_pos - nominal_pos, axis=1) > COHERENCE_LIMIT)[0]
        out['coherent_days'] = float(grid[diverged[0]] if len(diverged) else common)

    return out



def earlierUnbound(times, positions, velocities, end_reason, t_entry, moon_dist=None):
    """ Find whether the path propagated back from the entry interface was unbound from the Earth (a positive
        geocentric Keplerian energy) or beyond three Hill radii of the Earth. Only the points above the entry
        interface count, as the drag propagated backward in time through the air adds energy, as when the
        backward path re-enters the atmosphere at an earlier perigee. The energy of the points within
        ENCOUNTER_N_HILL lunar Hill radii of the Moon does not count either, as the pull of the Moon there
        makes the geocentric energy of an object which passes the Moon, or leaves its surface, positive for
        a while.

    Arguments:
        times: [ndarray] Decreasing times of the path (s).
        positions: [ndarray] Positions (km), shape (N, 3).
        velocities: [ndarray] Velocities (km/s), shape (N, 3).
        end_reason: [str] Why the backward propagation stopped, 'left_hill' when it left three Hill radii.
        t_entry: [float] Time of the entry interface (s).

    Keyword arguments:
        moon_dist: [ndarray] Distances of the points from the Moon (km). None by default, in which case all
            points count.

    Return:
        (max_energy, earlier_days):
            - max_energy: [float] The largest energy on the path above the entry interface (km^2/s^2).
            - earlier_days: [float] The days before the entry at which the object was last unbound or beyond
                three Hill radii, or None if it was not.
    """

    dist = np.linalg.norm(positions, axis=1)
    energies = 0.5*np.sum(velocities**2, axis=1) - GM_EARTH/dist
    above = np.atleast_1d(geodeticHeight(positions)) >= ENTRY_INTERFACE_HT
    above[0] = True

    max_energy = float(np.max(energies[above]))

    unbound = energies > 0
    if moon_dist is not None:
        unbound &= np.asarray(moon_dist) >= ENCOUNTER_N_HILL*LUNAR_HILL_RADIUS

    earlier = np.where((unbound | (dist > 3*HILL_RADIUS_EARTH)) & above)[0]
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



def closestDistance(encounter):
    """ The closest approach to the Moon of the whole path back of a solution, of the paths of both bounds of
        the speed at the entry interface when both were searched.

    Arguments:
        encounter: [dict] The path back, from backwardEncounter().

    Return:
        [float] The distance from the centre of the Moon (km).
    """

    hills = [encounter.get('closest_lunar_hill')] + [evidence.get('closest_lunar_hill') for evidence \
        in encounter.get('by_bound', {}).values()]
    hills = [hill for hill in hills if hill is not None]
    if not hills:
        return encounter['min_distance']

    return LUNAR_HILL_RADIUS*min(hills)



def encounterStatistics(runs, n_total=None):
    """ The close encounters of the Monte Carlo runs.

    Arguments:
        runs: [list] Results of moonEncounter() of the runs which were searched.

    Keyword arguments:
        n_total: [int] The number of all runs, including those not searched (which did not survive their
            previous perigee passage), which count as without a close encounter. None by default, in which
            case it is the number of the runs searched.

    Return:
        [dict] The number of all runs 'n_runs' and of those searched 'n_searched', the fractions of all runs
            with a close encounter 'close_fraction' and which intersect the Moon 'intersects_fraction', the
            16th, 50th and 84th percentiles of the closest distance of the whole paths of the runs searched
            'min_distance' and of the distance of their last close encounter (or closest approach)
            'last_distance' (km),
            and the median and 16th percentile of the days over which the runs stay coherent with the nominal
            path 'coherent_days', or None without runs searched.
    """

    if not runs:
        return None

    if n_total is None:
        n_total = len(runs)

    # The closest approach of the whole path of each run, not of its last close encounter, and of the paths
    #   of both bounds of the speed
    dist = np.array([closestDistance(run) for run in runs])
    coherent = np.array([run['coherent_days'] for run in runs if run['coherent_days'] is not None])

    last = np.array([run['min_distance'] for run in runs])

    return {'n_runs': n_total, 'n_searched': len(runs), \
        'last_distance': [float(x) for x in np.percentile(last, [16, 50, 84])], \
        'close_fraction': float(np.sum([run['close'] for run in runs])/n_total), \
        'intersects_fraction': float(np.sum([run['intersects'] for run in runs])/n_total), \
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



def backwardCapture(capture, encounter, encounter_runs, n_runs=None):
    """ Decide the flag of a temporary capture from the path propagated back from the entry interface: an
        object bound within three Hill radii of the Earth at the entry (the criterion of Granvik et al.
        2012) is flagged as a possible temporarily captured object only if the backward path shows that it
        was unbound or beyond three Hill radii earlier, in the nominal solution and in at least half of the
        Monte Carlo runs. If it stayed bound for the whole backward span in both, this is said instead. If
        they disagree, as the backward path is chaotic after close encounters, only the numbers are given.

    Arguments:
        capture: [dict] The criterion at the entry interface, from captureCriteria().
        encounter: [dict] The nominal backward path, from moonEncounter(), or None if not searched.
        encounter_runs: [list] The backward paths of the Monte Carlo runs which were searched, with whether
            the state of the run meets the criterion at the entry interface 'capture_met' (see captureState();
            True if not given).

    Keyword arguments:
        n_runs: [int] The number of all successful runs, the runs which were not searched counting as without
            an earlier unbound path. None by default, in which case it is the number of the runs searched.

    Return:
        [dict] The days propagated back 'span_days' and the reason of the stop 'end_reason', whether the
            object was unbound or beyond three Hill radii earlier 'earlier_unbound' and the days before the
            entry 'earlier_unbound_days', the fractions of all Monte Carlo runs which support the capture
            'mc_fraction' and a bound path 'mc_fraction_bound' (None without runs), the number of the runs
            searched 'n_searched', and the flag 'flag' (None if there is none), or None without a backward
            path.
    """

    if encounter is None:
        return None

    out = {'span_days': encounter['span_days'], 'end_reason': encounter['end_reason'], \
        'earlier_unbound': encounter['earlier_unbound'], \
        'earlier_unbound_days': encounter['earlier_unbound_days'], 'mc_fraction': None, 'flag': None}

    # The support of each outcome in the runs, over all successful runs: a run supports the capture if its own
    #   path was unbound earlier and its own state meets the criterion at the entry, and a bound path if it
    #   was searched and stayed bound; a run which was not searched supports neither
    runs = [run for run in encounter_runs if 'earlier_unbound' in run]
    out['n_searched'] = len(runs)
    n_total = len(runs) if n_runs is None else max(n_runs, len(runs))
    out['mc_fraction_bound'] = None
    if n_total > 0:
        out['mc_fraction'] = float(np.sum([run['earlier_unbound'] and run.get('capture_met', True) \
            for run in runs])/n_total)
        out['mc_fraction_bound'] = float(np.sum([not run['earlier_unbound'] for run in runs])/n_total)
        captured, bound = out['mc_fraction'], out['mc_fraction_bound']

    # Without successful runs, the nominal solution decides
    else:
        captured, bound = float(encounter['earlier_unbound']), float(not encounter['earlier_unbound'])

    if not capture['met']:
        return out

    if encounter['earlier_unbound'] and (captured >= 0.5):
        out['flag'] = CAPTURE_FLAG

    elif (not encounter['earlier_unbound']) and (bound >= 0.5):
        out['flag'] = BOUND_FLAG.format(encounter['span_days'])

    return out



def previousPerigee(fit, t_entry, pos_entry, vel_entry, keep_track=False, drag=True):
    """ The survival test: propagate the fitted path back from the entry interface, with the drag and the
        tides of the Moon and the Sun, through the previous perigee passage, and find how low that passage
        went. Every bound object which enters the atmosphere has its osculating perigee inside the Earth, so
        this alone tells nothing, but a natural object must have come out of its previous perigee passage.
        The propagation stops when the path goes back into the air, at the previous perigee if it stays above
        the air, when the object leaves three Hill radii of the Earth (it arrived from outside), at the
        surface of the Moon (it came from the Moon), or after SURVIVAL_SEARCH_PERIODS periods.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_entry: [float] Time of the entry interface (s from the reference Julian date of the measurements).
        pos_entry: [ndarray] Position at the entry interface (km).
        vel_entry: [ndarray] Velocity at the entry interface (km/s).

    Keyword arguments:
        keep_track: [bool] Keep the propagated path, for the plots. False by default.
        drag: [bool] With the drag of the fit (K held at its value at the first observed point), or without
            the drag, as for the lower bound of the speed at the entry interface (see lowerBoundEntry()). True
            by default.

    Return:
        [dict] The reason of the stop 'end_reason' ('atmosphere', 'perigee', 'left_hill', 'moon' or
            'limit'), whether the object survived the previous perigee passage 'survived' (None if there was
            no passage, as for 'left_hill', 'moon' and 'limit'), the lowest height of the passage 'min_ht'
            (km, the osculating perigee height where the path goes back into the air, as the drag below the
            entry interface changes the path by little compared with the heights tested), the days before
            the entry of the passage 'days_before_entry', the change of the osculating perigee distance from
            the entry to the passage 'perigee_change' (km, from the tides and the oblateness), the farthest
            distance from the Earth 'apogee_dist' (km), the closest approach to the Moon 'moon_distance' (km)
            and in lunar Hill radii 'moon_lunar_hill', the days before the entry of it 'moon_days', whether
            it was a close encounter 'lunar_close', the days propagated 'span_days', and with keep_track the
            path 'track' (times in s, positions in km, velocities in km/s). None if the orbit at the entry is
            unbound.
    """

    jd_ref = fit.measurements.jd_ref

    elem = geocentricElements(pos_entry, vel_entry)
    if elem['e'] >= 1:
        return None

    span = min(SURVIVAL_SEARCH_PERIODS*60.0*elem['period'], ENCOUNTER_DAYS*86400.0)
    prop = fit.propagator(fit.params, third_bodies=True) if drag else encounterPropagator(fit)

    # Going back from the entry, the object rises to the previous apogee, where its radial velocity changes
    #   sign, and falls to the previous perigee, where it changes sign again
    rising = [False]
    previous = [None]

    def _stop(t, pos, vel):

        if np.linalg.norm(pos) > 3*HILL_RADIUS_EARTH:
            return 'left_hill'

        # The surface of the Moon, also between the stored states
        last, previous[0] = previous[0], (t, np.array(pos, dtype=float), np.array(vel, dtype=float))
        if crossesMoon(prop, jd_ref, last, t, pos, vel):
            return 'moon'

        radial = np.dot(pos, vel)
        if radial > 0:
            rising[0] = True

        if (t < t_entry - 60.0) and (float(geodeticHeight(pos)) < ENTRY_INTERFACE_HT):
            return 'atmosphere'

        if rising[0] and (radial < 0):
            return 'perigee'

        return None

    times, positions, velocities, reason = prop.propagateBackward(pos_entry, vel_entry, t_entry, \
        t_entry - span, _stop)

    out = {'end_reason': reason, 'survived': None, 'min_ht': None, 'days_before_entry': None, \
        'perigee_change': None, 'apogee_dist': float(np.max(np.linalg.norm(positions, axis=1))), \
        'span_days': float((t_entry - times[-1])/86400.0)}

    # The passage, from the last point above the air or the point past the perigee
    if reason in ['atmosphere', 'perigee']:

        k = len(times) - 2 if (reason == 'atmosphere') and (len(times) > 1) else len(times) - 1
        passage = geocentricElements(positions[k], velocities[k])
        out['min_ht'] = passage['perigee_ht']
        if reason == 'perigee':
            out['min_ht'] = float(np.min(geodeticHeight(positions[-3:])))

        out['survived'] = bool(out['min_ht'] >= SURVIVAL_MIN_HT)
        out['days_before_entry'] = float((t_entry - times[k])/86400.0)
        out['perigee_change'] = float(passage['a']*(1 - passage['e']) - elem['a']*(1 - elem['e']))

    # The closest approach to the Moon on the way back
    moon, _ = thirdBodyPositionsFast(jd_ref + times/86400.0, frame_jd=jd_ref)
    dist = np.linalg.norm(positions - moon, axis=1)
    i = int(np.argmin(dist))
    out['moon_distance'] = float(dist[i])
    out['moon_lunar_hill'] = float(dist[i]/LUNAR_HILL_RADIUS)
    out['moon_days'] = float((t_entry - times[i])/86400.0)
    out['lunar_close'] = bool(out['moon_lunar_hill'] < ENCOUNTER_N_HILL)

    if keep_track:
        out['track'] = (times, positions, velocities)

    return out



def entrySurvival(fit, entry, keep_track=False, drag=True):
    """ The survival test from the quantities at the entry interface, see previousPerigee().

    Arguments:
        fit: [GeocentricFit] The fit.
        entry: [dict] Quantities at the entry interface, from stateQuantities().

    Keyword arguments:
        keep_track: [bool] Keep the propagated path. False by default.
        drag: [bool] With the drag of the fit, see previousPerigee(). True by default.

    Return:
        [dict] The result of previousPerigee(), or None if the orbit at the entry is unbound.
    """

    t_entry = (entry['jd'] - fit.measurements.jd_ref)*86400.0

    return previousPerigee(fit, t_entry, entry['pos'], entry['vel'], keep_track=keep_track, drag=drag)



def lowerBoundEntry(fit, t_first, pos_first, vel_first):
    """ The state at the entry interface on the path back from the first observed point without the drag, with
        the energy of the first observed point. As the drag only took energy away, its speed is the lower
        bound of the speed at the entry interface, and the one of the fit, with K held at its value at the
        first observed point, is the upper bound. The K of an ablating meteoroid grows as it loses mass, so
        the truth is between the two.

    Arguments:
        fit: [GeocentricFit] The fit.
        t_first: [float] Time of the first observed point (s from the reference Julian date of the
            measurements).
        pos_first: [ndarray] Position at the first observed point (km).
        vel_first: [ndarray] Velocity at the first observed point (km/s).

    Return:
        (t, pos, vel): Time (s), position (km) and velocity (km/s) at the entry interface, or None if the path
            does not reach it.
    """

    return GeocentricPropagator(j4=fit.j4).heightCrossing(pos_first, vel_first, t_first, ENTRY_INTERFACE_HT, \
        t_first - ENTRY_SEARCH_TIME)



def lowerBoundUsed(solution):
    """ Whether the path back is also analysed from the lower bound of the speed at the entry interface (see
        lowerBoundEntry()): for an orbit at the entry interface whose apogee reaches the Moon, a natural
        candidate, if the state there can be used and the lower bound is bound. The orbits of the
        artificial objects, whose K does not change before the first observed point, are analysed from the
        fitted state only.

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities().

    Return:
        [bool] True if the lower bound is used.
    """

    entry, lower = entryBoundState(solution, 'upper'), entryBoundState(solution, 'lower')

    return (entry is not None) and (lower is not None) and entry['bound'] and lower['bound'] \
        and (entry['apogee_dist'] >= MOON_REACH) and entryReliable(boundView(solution, 'upper'))



def entryBoundState(solution, bound):
    """ The state at the entry interface of a solution under one bound of its speed there.

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities().
        bound: [str] 'upper', the fitted state with K held at its value at the first observed point, or
            'lower', the state without the drag above the first observed point (see lowerBoundEntry()).

    Return:
        [dict] The state from stateQuantities(), or None.
    """

    if bound == 'lower':
        return solution.get('entry_lower')

    return solution.get('entry_upper', solution['entry'])



def boundAtEntry(solution, bound):
    """ Whether a solution is bound at the entry interface under one bound of the speed there. The lower bound
        keeps the energy of the first observed point, so without its state (its path without the drag does
        not reach the entry interface, as for a low orbit, or the fitted path is not available there) the
        first observed point decides. Without the fitted state, the solution is unbound under the upper bound,
        as the propagation back through the air only adds energy.

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities().
        bound: [str] 'upper' or 'lower', see entryBoundState().

    Return:
        [bool] True if bound.
    """

    entry = entryBoundState(solution, bound)
    if entry is not None:
        return bool(entry['bound'])

    if bound == 'lower':
        return bool(solution['first']['bound'])

    return False



def boundView(solution, bound):
    """ A solution with the state at the entry interface and the previous apogee of one bound of the speed
        there as 'entry' and 'apogee', see entryBoundState().

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities().
        bound: [str] 'upper' or 'lower'.

    Return:
        [dict] A shallow copy of the solution.
    """

    view = dict(solution)
    view['entry'] = entryBoundState(solution, bound)
    view['apogee'] = solution.get('apogee_' + bound, solution.get('apogee') if bound == 'upper' else None)

    return view



def captureState(solution, encounter):
    """ The state at the entry interface and the previous apogee of a solution on which the capture criterion
        is tested (see captureCriteria()): those of the bound of the speed at the entry interface the path
        back to the Moon is from, or those of the solution without a path back.

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities() or boundView().
        encounter: [dict] The path back, from backwardEncounter(), or None.

    Return:
        (entry, apogee): [dict] The quantities of the state at the entry interface and of the previous apogee
            (or None), from stateQuantities().
    """

    bound = encounter.get('bound') if encounter is not None else None
    entry = entryBoundState(solution, bound) if bound is not None else None
    if entry is None:
        return solution['entry'], solution.get('apogee')

    return entry, solution.get('apogee_' + bound, solution.get('apogee') if bound == 'upper' else None)



def analysisBound(solution):
    """ The bound of the speed at the entry interface from which the path back of a solution is analysed: the
        upper one if it is bound there, otherwise the lower one if it is bound (an object bound only under the
        lower bound), otherwise the upper one.

    Arguments:
        solution: [dict] Quantities of a solution, from solutionQuantities().

    Return:
        [str] 'upper' or 'lower'.
    """

    upper, lower = entryBoundState(solution, 'upper'), entryBoundState(solution, 'lower')
    if (upper is not None) and (not upper['bound']) and (lower is not None) and lower['bound']:
        return 'lower'

    return 'upper'



def survivalAllows(survival):
    """ Whether the path back from the entry interface is followed further than the survival test: unless the
        object did not survive its previous perigee passage with no close lunar encounter and no tidal change
        of the perigee which could have saved it within the last revolution.

    Arguments:
        survival: [dict] The survival test, from previousPerigee().

    Return:
        [bool] True if it is followed further.
    """

    return not ((survival['survived'] is False) and (not survival['lunar_close']) \
        and (not tidalChange(survival)[0]))



def backwardSurvival(fit, solution, keep_track=False):
    """ The survival test of a solution, from the fitted state at the entry interface and, if it does not
        allow the path to be followed further (see survivalAllows()), from the lower bound of the speed there
        (see lowerBoundUsed()), as a natural object is possible if either is. An object bound only under the
        lower bound is tested from it (see analysisBound()).

    Arguments:
        fit: [GeocentricFit] The fit.
        solution: [dict] Quantities of the solution, from solutionQuantities().

    Keyword arguments:
        keep_track: [bool] Keep the propagated path. False by default.

    Return:
        [dict] The survival test from previousPerigee(), with the bound of the speed it is from 'bound'
            ('upper' or 'lower'), or None if the orbit at the entry interface is unbound.
    """

    bound = analysisBound(solution)
    survival = entrySurvival(fit, entryBoundState(solution, bound), keep_track=keep_track, \
        drag=(bound == 'upper'))
    if survival is None:
        return None

    survival['bound'] = bound
    if (bound == 'lower') or survivalAllows(survival) or (not lowerBoundUsed(solution)):
        return survival

    lower = entrySurvival(fit, solution['entry_lower'], keep_track=keep_track, drag=False)
    if (lower is not None) and survivalAllows(lower):
        lower['bound'] = 'lower'
        return lower

    return survival



def backwardEncounter(fit, solution, encounter_days, nominal_track=None):
    """ The close encounters with the Moon of a solution, from the fitted state at the entry interface and
        from the lower bound of the speed there (see lowerBoundUsed()). If either has a close encounter, the
        one whose last close encounter is the most recent is taken, otherwise the one of the fitted state. An
        object bound only under the lower bound is searched from it (see analysisBound()).

    Arguments:
        fit: [GeocentricFit] The fit.
        solution: [dict] Quantities of the solution, from solutionQuantities().
        encounter_days: [float] Time to propagate back (days), see moonEncounter().

    Keyword arguments:
        nominal_track: [tuple] The nominal backward path, see moonEncounter(). None by default.

    Return:
        [dict] The result of moonEncounter(), with the bound of the speed it is from 'bound' ('upper' or
            'lower') and the closest approach and its days before the entry from each bound 'bounds', or None
            without a bound state at the entry interface (an unbound object only passes the Moon by chance) or
            with one which cannot be used (see entryReliable()).
    """

    bound = analysisBound(solution)
    entry = entryBoundState(solution, bound)
    if (entry is None) or (not entry['bound']) or (not entryReliable(boundView(solution, bound))):
        return None

    encounters = [entryEncounter(fit, entry, encounter_days, nominal_track=nominal_track)]
    encounters[0]['bound'] = bound
    if (bound == 'upper') and lowerBoundUsed(solution):
        encounters.append(entryEncounter(fit, solution['entry_lower'], encounter_days, \
            nominal_track=nominal_track))
        encounters[1]['bound'] = 'lower'

    return chooseEncounter(encounters)



def chooseEncounter(encounters):
    """ Choose the backward path of a solution from those of the bounds of the speed at the entry interface:
        of those with a close encounter or an intersection with the Moon, the one whose last close encounter
        is the most recent, otherwise the first one.

    Arguments:
        encounters: [list] Results of moonEncounter(), with the bound of each 'bound', the fitted state
            first.

    Return:
        [dict] The chosen one, with the closest approach (lunar Hill radii), its days before the entry,
            whether it is close and the reason of the stop of each bound 'bounds', the evidence of the path
            of each bound 'by_bound', 'intersects' True if the path of either bound reaches the surface of the
            Moon, and the days before the entry when the path of each bound was last unbound 'unbound_days'
            (None if it was not).
    """

    bounds = {enc['bound']: (enc['min_lunar_hill'], enc['days_before_entry'], enc['close'], \
        enc['end_reason']) for enc in encounters}

    close = [enc for enc in encounters if enc['close'] or enc['intersects']]
    encounter = min(close, key=lambda enc: enc['days_before_entry']) if close else encounters[0]
    encounter['bounds'] = bounds

    # The evidence of the path of each bound, then a path of either bound which reaches the surface of the
    #   Moon is kept, and the last time each path was unbound
    keys = ['close', 'intersects', 'min_lunar_hill', 'days_before_entry', 'earlier_unbound', \
        'earlier_unbound_days', 'closest_lunar_hill']
    encounter['by_bound'] = {enc['bound']: {key: enc.get(key) for key in keys} for enc in encounters}
    encounter['intersects'] = any([enc['intersects'] for enc in encounters])
    encounter['unbound_days'] = {enc['bound']: enc.get('earlier_unbound_days') for enc in encounters}

    return encounter



def survivalStatistics(runs):
    """ The survival tests of the Monte Carlo runs.

    Arguments:
        runs: [list] Results of previousPerigee() of the runs.

    Return:
        [dict] The number of runs with a perigee passage 'n_runs', the fraction of them which survived it
            'survived_fraction', the 16th, 50th and 84th percentiles of the lowest height of the passage
            'min_ht' (km), the largest change of the perigee distance over the last revolution
            'perigee_change_max' (km), the fraction of all runs with a close lunar encounter on the way back
            'lunar_close_fraction' and the percentiles of the closest approach to the Moon 'moon_lunar_hill'
            (lunar Hill radii), or None without runs.
    """

    if not runs:
        return None

    passages = [run for run in runs if run['survived'] is not None]

    out = {'n_runs': len(passages), 'survived_fraction': None, 'min_ht': None, 'perigee_change_max': None, \
        'lunar_close_fraction': float(np.mean([run['lunar_close'] for run in runs])), \
        'moon_lunar_hill': [float(x) for x in np.percentile([run['moon_lunar_hill'] for run in runs], \
            [16, 50, 84])]}

    if passages:
        min_ht = np.array([run['min_ht'] for run in passages])
        out['survived_fraction'] = float(np.mean([run['survived'] for run in passages]))
        out['min_ht'] = [float(x) for x in np.percentile(min_ht, [16, 50, 84])]
        out['perigee_change_max'] = float(np.max(np.abs([run['perigee_change'] for run in passages])))

    return out



def apogeeClass(quantities):
    """ The class of an orbit by the height or the distance of its apogee.

    Arguments:
        quantities: [dict] Quantities of a state, from stateQuantities().

    Return:
        [str] 'LEO', 'MEO', 'HEO/GTO' (apogee up to GTO_APOGEE_HT), 'high Earth orbit' (apogee too far from
            the Moon for a close encounter), 'cislunar' (inside the orbit of the Moon), 'beyond the Moon'
            (within the Hill sphere of the Earth), 'beyond the Hill sphere', or 'unbound'.
    """

    if not quantities['bound']:
        return 'unbound'

    if quantities['apogee_ht'] < LEO_APOGEE_HT:
        return 'LEO'

    if quantities['apogee_ht'] < MEO_APOGEE_HT:
        return 'MEO'

    if quantities['apogee_ht'] < GTO_APOGEE_HT:
        return 'HEO/GTO'

    if quantities['apogee_dist'] < MOON_REACH:
        return 'high Earth orbit'

    if quantities['apogee_dist'] < MOON_DISTANCE:
        return 'cislunar'

    if quantities['apogee_dist'] < HILL_RADIUS_EARTH:
        return 'beyond the Moon'

    return 'beyond the Hill sphere'



def speedDeficit(quantities):
    """ How much slower than the escape speed a state is.

    Arguments:
        quantities: [dict] Quantities of a state, from stateQuantities().

    Return:
        [dict] The speed 'speed' and the escape speed at its distance 'escape' (km/s), the difference
            'below' (km/s, positive if slower than escape) and its fraction of the escape speed 'fraction'.
    """

    escape = float(np.sqrt(2*GM_EARTH/np.linalg.norm(quantities['pos'])))
    below = escape - quantities['speed']

    return {'speed': quantities['speed'], 'escape': escape, 'below': float(below), 'fraction': below/escape}



def belowEntryInterface(quantities):
    """ Whether a state, the one at the first observed point, is on a bound orbit whose apogee is below the
        entry interface, so the orbit stays in the atmosphere, as for a decaying satellite: only the drag
        model extrapolates it to the entry interface, and a natural object cannot be on it.

    Arguments:
        quantities: [dict] Quantities of a state, from stateQuantities().

    Return:
        [bool] True if the apogee is below the entry interface.
    """

    return bool(quantities['bound'] and (quantities['apogee_ht'] is not None) \
        and (quantities['apogee_ht'] < ENTRY_INTERFACE_HT))



def entryReliable(nominal):
    """ Whether the state at the entry interface can be used to interpret the object: it is reached, it was
        not extrapolated over a long grazing path through the air, longer than EXTRAPOLATION_MAX_LENGTH
        with more than EXTRAPOLATION_MAX_DRAG_DV taken off by the drag, and the orbit at the first observed
        point does not stay below the entry interface (see belowEntryInterface()). In the review of the
        solver, the four real re-entries whose orbits before the atmosphere were wrong had both of the first,
        while the one with a long but steep path (1 m/s of drag) was right.

    Arguments:
        nominal: [dict] Quantities of the nominal solution, from solutionQuantities().

    Return:
        [bool] True if it can be used.
    """

    if (nominal['entry'] is None) or belowEntryInterface(nominal['first']):
        return False

    extrap = nominal['extrapolation']

    return not ((extrap['length'] > EXTRAPOLATION_MAX_LENGTH) \
        and (abs(extrap['drag_dv']) > EXTRAPOLATION_MAX_DRAG_DV))



def tidalChange(survival):
    """ Whether the tides of the Moon and the Sun could have lifted the previous perigee above SURVIVAL_MIN_HT
        within the last revolution: the change of the perigee distance over the last revolution is at least
        the change needed. The propagation includes the tides, so this is a check of their strength, whose
        uncertainty the Monte Carlo runs give.

    Arguments:
        survival: [dict] The survival test, from previousPerigee(), with a perigee passage.

    Return:
        (possible, change, needed): [bool] Whether it is possible, and the change and the needed change (km).
    """

    change = abs(survival['perigee_change'])
    needed = SURVIVAL_MIN_HT - survival['min_ht']

    return bool(change >= needed), float(change), float(needed)



def classifySolution(solution, geocentric, artificial=True):
    """ Interpret what the object is from one solution, the nominal one or a Monte Carlo run, by the rules in
        this order:
            1. Not geocentric: a heliocentric meteor.
            2. The state at the entry interface cannot be used (see entryReliable()), so neither can the path
               back from it: an artificial re-entry if the orbit at the first observed point is LEO or MEO,
               otherwise undetermined.
            3. The path back intersects the Moon, or its last close encounter with the Moon is within
               ENCOUNTER_PRIORITY_N_HILL lunar Hill radii and more recent than any time the object was
               unbound or beyond three Hill radii of the Earth: possible lunar ejecta.
            4. The path back was unbound or beyond three Hill radii of the Earth while the object was bound
               within three Hill radii at the entry (the capture criterion of Granvik et al. 2012), or it
               arrived from beyond three Hill radii within the last revolution: possible natural capture.
            5. A close encounter with the Moon precedes the entry: possible lunar ejecta. If no previous
               perigee passage was found, as for rule 2.
            6. It survived the previous perigee passage: an artificial re-entry if the apogee is inside the
               orbit of the Moon, as a natural object cannot reach such an orbit without passing close to
               the Moon or through the air, otherwise a possible natural capture.
            7. It did not survive it: if the tides could have lifted the previous perigee within the last
               revolution, a possible natural capture with the apogee beyond the Moon, otherwise undetermined;
               without such a change an artificial object, possibly a controlled deorbit, if the orbit is
               LEO or MEO, as a natural object is never on such an orbit and a meteor would have to be
               slower than the escape speed by 9% (1 km/s) or more, several times the systematic errors of
               the speeds of meteors; otherwise a physically inconsistent bound orbit, most likely a
               heliocentric meteor whose speed is underestimated.
        Without the artificial classes (a state from the lower bound of the speed at the entry interface of
        an object unbound under the upper bound, which an artificial object would keep), the rules which give
        an artificial re-entry give undetermined, and those which give a deorbit or an MEO-like object give a
        physically inconsistent bound orbit.

    Arguments:
        solution: [dict] 'first', 'entry', 'apogee' and 'extrapolation' from solutionQuantities(), the
            survival test 'survival' (from previousPerigee(), or None) and the backward path 'encounter'
            (from moonEncounter(), or None).
        geocentric: [bool] The solution goes to the geocentric pipeline.

    Keyword arguments:
        artificial: [bool] The artificial classes are possible. True by default.

    Return:
        [dict] The class 'class' (one of INTERPRETATION_CLASSES), the class of the orbit 'orbit_class' and
            whether it is from the entry interface 'entry_reliable', and the criteria of the flags 'criteria'
            (bool by flag name).
    """

    first, entry = solution['first'], solution['entry']
    survival, encounter = solution.get('survival'), solution.get('encounter')

    reliable = entryReliable(solution)
    orbit = entry if reliable else first
    orbit_class = apogeeClass(orbit)

    # The path back from an entry interface which cannot be used tells nothing, and the one of an unbound
    #   object only passes the Moon by chance
    if (not reliable) or (not geocentric):
        survival, encounter = None, None

    intersects = ((encounter is not None) and encounter['intersects']) \
        or ((survival is not None) and (survival['end_reason'] == 'moon'))
    close = ((encounter is not None) and encounter['close']) \
        or ((survival is not None) and survival['lunar_close'])
    # The capture criterion on the state of the bound of the speed the path back is from
    capture_entry, capture_apogee = captureState(solution, encounter)
    captured = (encounter is not None) and encounter['earlier_unbound'] and (capture_entry is not None) \
        and captureCriteria(capture_entry, capture_apogee)['met']
    arrived = (survival is not None) and (survival['end_reason'] == 'left_hill')

    # The orbit of the bound of the speed the survival test is from
    survival_orbit = orbit
    if reliable and (survival is not None) and (survival.get('bound') == 'lower') \
        and (solution.get('entry_lower') is not None):
        survival_orbit = solution['entry_lower']
    passage = (survival is not None) and (survival['survived'] is not None)

    # A close encounter after the arrival from beyond three Hill radii, on the path of the survival test
    #   which ends at the arrival, or on the longer backward path, and more recent than the time the longer
    #   path of the same bound of the speed was last unbound
    unbound_days = None
    if encounter is not None:
        unbound_days = encounter.get('earlier_unbound_days')
        if (survival is not None) and ('unbound_days' in encounter):
            unbound_days = encounter['unbound_days'].get(survival.get('bound', 'upper'), unbound_days)
    recent = (survival is not None) and (survival['moon_lunar_hill'] < ENCOUNTER_PRIORITY_N_HILL) \
        and ((unbound_days is None) or (survival['moon_days'] < unbound_days))
    if (encounter is not None) and encounter['close'] \
        and (encounter['min_lunar_hill'] < ENCOUNTER_PRIORITY_N_HILL):
        recent = recent or (encounter['earlier_unbound_days'] is None) \
            or (encounter['days_before_entry'] < encounter['earlier_unbound_days'])

    if not geocentric:
        cls = 'heliocentric'

    elif not reliable:
        cls = 'artificial_reentry' if orbit_class in ['LEO', 'MEO'] else 'undetermined'

    elif intersects or recent:
        cls = 'lunar_ejecta'

    elif captured or arrived:
        cls = 'natural_capture'

    elif close:
        cls = 'lunar_ejecta'

    elif not passage:
        cls = 'artificial_reentry' if orbit_class in ['LEO', 'MEO'] else 'undetermined'

    elif survival['survived']:
        cls = 'artificial_reentry' if survival_orbit['apogee_dist'] < MOON_DISTANCE else 'natural_capture'

    elif tidalChange(survival)[0]:
        cls = 'natural_capture' if survival_orbit['apogee_dist'] >= MOON_DISTANCE else 'undetermined'

    elif apogeeClass(survival_orbit) == 'LEO':
        cls = 'artificial_deorbit'

    elif apogeeClass(survival_orbit) == 'MEO':
        cls = 'artificial_meo'

    else:
        cls = 'inconsistent'

    # Without the artificial classes, an artificial object would be unbound
    if not artificial:
        cls = {'artificial_reentry': 'undetermined', 'artificial_deorbit': 'inconsistent', \
            'artificial_meo': 'inconsistent'}.get(cls, cls)

    extrap = solution['extrapolation']
    criteria = {
        'viable_candidate': (cls in ['natural_capture', 'lunar_ejecta']) and (entry is not None) \
            and entry['bound'],
        'artificial_reentry': cls in ['artificial_reentry', 'artificial_deorbit', 'artificial_meo'],
        'controlled_deorbit': cls == 'artificial_deorbit',
        'artificial_meo': cls == 'artificial_meo',
        'natural_capture': cls == 'natural_capture',
        'temporary_capture': bool(captured),
        'lunar_ejecta': cls == 'lunar_ejecta',
        'close_lunar_encounter': bool(close),
        'intersects_moon': bool(intersects),
        'inconsistent': cls == 'inconsistent',
        'previous_perigee_failed': passage and (not survival['survived']),
        'bound_backward': (encounter is not None) and (not encounter['earlier_unbound']),
        'heliocentric': cls == 'heliocentric',
        'extrapolation_uncertain': (entry is None) or (extrap is None) \
            or (extrap['length'] > EXTRAPOLATION_MAX_LENGTH) \
            or (abs(extrap['drag_dv']) > EXTRAPOLATION_MAX_DRAG_DV),
        'drag_at_limit': any([(k <= 1.01*K_MIN) or (k >= 0.99*K_MAX) for k in solution['coeffs']]),
        }

    return {'class': cls, 'orbit_class': orbit_class, 'entry_reliable': reliable, 'criteria': criteria}



def runGeocentric(res, bound='lower'):
    """ Whether a Monte Carlo run goes to the geocentric pipeline by the rules of routingDecision(): bound at
        the first observed point, and bound at the entry interface unless it is extrapolated over a long
        path or not reached.

    Arguments:
        res: [dict] Quantities of the run, from solutionQuantities().

    Keyword arguments:
        bound: [str] The bound of the speed at the entry interface, see entryBoundState(). 'lower' by
            default, the one of the routing.

    Return:
        [bool] True if geocentric.
    """

    if not res['first']['bound']:
        return False

    extrap = res['extrapolation']
    if (res['entry_status'] == 'not reached') or ((extrap is not None) \
        and (extrap['length'] > EXTRAPOLATION_MAX_LENGTH)) or belowEntryInterface(res['first']):
        return True

    return boundAtEntry(res, bound)



def boundDecisions(solution, geocentric_lower, geocentric_upper):
    """ Classify a solution, the nominal one or a Monte Carlo run, under each bound of the speed at the entry
        interface (see entryBoundState()). If both route it the same way, the class is the one of
        classifySolution() with the state the path back was analysed from (see analysisBound()): the fitted
        state, whose path back is also analysed from the lower bound (see lowerBoundUsed()), or the lower
        bound if the fitted state is unbound. If it is bound only under the lower bound, the class under the
        lower bound is from that bound and its path back, and the class under the upper bound is a
        heliocentric meteor, unless the class under the lower bound is a physically inconsistent bound orbit,
        which says the same: most likely a heliocentric meteor whose speed is underestimated. An artificial
        object keeps its K above the first observed point, so it would be unbound, and the artificial classes
        are not possible under the lower bound (see classifySolution()).

    Arguments:
        solution: [dict] Quantities of the solution, with the survival test 'survival' and the path back
            'encounter', see classifySolution().
        geocentric_lower: [bool] The solution goes to the geocentric pipeline under the lower bound.
        geocentric_upper: [bool] The same under the upper bound.

    Return:
        (lower, upper, split):
            - lower: [dict] The classification under the lower bound, from classifySolution().
            - upper: [dict] The classification under the upper bound.
            - split: [bool] The two bounds route the solution differently.
    """

    # Routed the same way, the class is from the bound the path back was analysed from, without the
    #   artificial classes if the fitted state is unbound
    bound = analysisBound(solution)
    if geocentric_lower == geocentric_upper:
        cls = classifySolution(boundView(solution, bound), geocentric_upper, artificial=(bound == 'upper'))
        return cls, cls, False

    # The path back of an object bound only under the lower bound is from that bound, not from the upper one
    upper_view = boundView(solution, 'upper')
    if bound == 'lower':
        upper_view['survival'], upper_view['encounter'] = None, None

    # The class under the lower bound from the evidence of the path of the lower bound, if it was searched
    lower_view = boundView(solution, 'lower')
    encounter = solution.get('encounter')
    if (encounter is not None) and ('lower' in encounter.get('by_bound', {})):
        lower_view['encounter'] = dict(encounter, bound='lower', **encounter['by_bound']['lower'])

    upper = classifySolution(upper_view, geocentric_upper)
    lower = classifySolution(lower_view, geocentric_lower, artificial=False)
    if lower['class'] == 'inconsistent':
        upper = lower

    return lower, upper, True



def boundState(fraction_lower, fraction_upper):
    """ The state of a flag decided under both bounds of the speed at the entry interface, from the
        fractions of the solutions which meet its criterion under each (see flagState()): undetermined if
        the two decisions differ.

    Arguments:
        fraction_lower: [float] The fraction under the lower bound.
        fraction_upper: [float] The fraction under the upper bound.

    Return:
        (state, differ): [str] The state, and [bool] whether the decisions of the two bounds differ.
    """

    state_lower, state_upper = flagState(fraction_lower), flagState(fraction_upper)
    if state_lower == state_upper:
        return state_lower, False

    return 'undetermined', True



def flagState(fraction):
    """ The state of a flag from the fraction of the solutions which meet its criterion: 'applies' at or
        above FLAG_APPLIES_FRACTION, 'does not apply' at or below FLAG_NOT_FRACTION, otherwise
        'undetermined'.
    """

    if fraction >= FLAG_APPLIES_FRACTION:
        return 'applies'

    if fraction <= FLAG_NOT_FRACTION:
        return 'does not apply'

    return 'undetermined'



def dataLimitations(geo_traj):
    """ The limitations of the measurements of an object: the number of stations, the convergence angle, the
        duration of the track, the number of points, the residuals and a station which dominates.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.

    Return:
        [dict] The values 'n_stations', 'conv_angle' (deg, None if unknown), 'duration' (s), 'n_points',
            'rms_across' (arcsec), 'dominant_fraction' (the largest fraction of the points of one station),
            and 'limits', a list of (name, text, remedy) of the limitations which apply.
    """

    stations = geo_traj.measurements.stations
    n_points = [len(stat['times']) for stat in stations]
    t_min, t_max = geo_traj.observedTimeRange()
    res = np.degrees(geo_traj.fit.stationResiduals(geo_traj.fit.params))*3600

    conv_angle = None
    best = getattr(geo_traj.traj, 'best_conv_inter', None)
    if best is not None:
        conv_angle = float(np.degrees(best.conv_angle))

    out = {'n_stations': len(stations), 'conv_angle': conv_angle, 'duration': float(t_max - t_min), \
        'n_points': int(sum(n_points)), 'rms_across': float(np.sqrt(np.mean(res[:, 1]**2))), \
        'dominant_fraction': float(max(n_points)/sum(n_points)), 'limits': []}

    if out['n_stations'] <= 2:
        out['limits'].append(('two_stations', "only {:d} stations".format(out['n_stations']), \
            "a third station"))
    if (conv_angle is not None) and (conv_angle < DIAGNOSIS_MIN_CONV_ANGLE):
        out['limits'].append(('convergence', "convergence angle {:.1f} deg".format(conv_angle), \
            "a station with a wider convergence angle"))
    if out['duration'] < DIAGNOSIS_SHORT_TRACK:
        out['limits'].append(('short_track', "track of {:.2f} s".format(out['duration']), \
            "a longer track (an earlier start)"))
    if out['n_points'] < DIAGNOSIS_FEW_POINTS:
        out['limits'].append(('few_points', "{:d} points".format(out['n_points']), "more points per station"))
    if out['rms_across'] > DIAGNOSIS_LARGE_RESIDUAL:
        out['limits'].append(('residuals', "residuals of {:.0f} arcsec across the motion".format( \
            out['rms_across']), "a better astrometric calibration"))
    if (out['n_stations'] > 2) and (out['dominant_fraction'] > DIAGNOSIS_DOMINANT_FRACTION):
        out['limits'].append(('dominant_station', "one station has {:.0f}% of the points".format( \
            100*out['dominant_fraction']), "more points from the other stations"))

    return out



def uncertaintyDiagnosis(geo_traj, nom, runs, class_fractions):
    """ Why the class of an object, or its flags, are not decided: which classes the Monte Carlo runs split
        between, which quantities drive the split (ranked by the fraction of the runs which change their
        class and are on the other side of the boundary of the quantity, with how far the nominal value is
        from the boundary in units of its Monte Carlo spread), the trade-offs of the fit and the limitations
        of the data behind it, and what would resolve it.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.
        nom: [dict] The classification of the nominal solution, from classifySolution().
        runs: [list] The classifications of the Monte Carlo runs.
        class_fractions: [dict] The fractions of the runs of each class.

    Return:
        [dict] 'split' (the classes with their fractions, the largest first), 'drivers' (a list of dicts with
            'name', 'z', 'sigma', 'across', 'moved' and 'text', ranked), 'limitations' (from
            dataLimitations()), 'resolve' (list of str), 'primary' (the name of the first driver, or None)
            and 'text', the reason in a few lines.
    """

    nominal = geo_traj.nominal
    results = geo_traj.mc_results
    split = sorted([(name, frac) for name, frac in class_fractions.items() if frac > 0], key=lambda x: -x[1])
    changed = [run['class'] != nom['class'] for run in runs]
    drivers = []

    def _driver(name, nominal_value, values, boundary, fmt):
        z, sigma, sides = boundaryDistance(nominal_value, values, boundary)
        if z is None:
            return

        # The runs which change their class and are on the other side of this boundary
        moved = float(np.mean([bool(side) and flip for side, flip in zip(sides, changed)]))
        across = float(np.mean([bool(side) for side in sides]))
        drivers.append({'name': name, 'z': z, 'sigma': sigma, 'across': across, 'moved': moved, \
            'text': fmt.format(nominal_value, sigma, boundary, z) + ", {:.0f}% of the runs change class " \
            "across it".format(100*moved)})

    # The energy at the first observed point, which decides whether a run is bound there
    _driver('energy_first', nominal['first']['energy'], [res['first']['energy'] for res in results], 0.0, \
        "geocentric energy at the first observed point {:.3f} +/- {:.3f} km^2/s^2 against {:.0f} ({:.1f} " \
        "sigma)")

    # The speed at the entry interface against the escape speed, which separates bound and unbound
    entry = nominal['entry']
    if entry is not None:
        _driver('speed_escape', entry['speed'], [res['entry']['speed'] if res['entry'] is not None else None \
            for res in results], speedDeficit(entry)['escape'], "speed at {:.0f} km {{:.3f}} +/- {{:.3f}} " \
            "km/s against the escape speed of {{:.3f}} km/s ({{:.1f}} sigma)".format(ENTRY_INTERFACE_HT))

    # The apogee against the limit of the MEO orbits and against the orbit of the Moon
    epoch = 'entry' if nom['entry_reliable'] else 'first'
    orbit = nominal[epoch]
    if (orbit is not None) and (orbit['apogee_ht'] is not None):
        apogees = [res[epoch]['apogee_ht'] if res.get(epoch) is not None else None for res in results]
        _driver('apogee_meo', orbit['apogee_ht'], apogees, MEO_APOGEE_HT, "apogee {:,.0f} +/- {:,.0f} km " \
            "against the MEO limit of {:,.0f} km ({:.1f} sigma)")
        distances = [res[epoch]['apogee_dist'] if res.get(epoch) is not None else None for res in results]
        _driver('apogee_moon', orbit['apogee_dist'], distances, MOON_DISTANCE, "apogee distance {:,.0f} " \
            "+/- {:,.0f} km against the orbit of the Moon at {:,.0f} km ({:.1f} sigma)")

    # The previous perigee passage against the survival height
    survival = geo_traj.survival
    if (survival is not None) and (survival['min_ht'] is not None):
        min_hts = [res['survival']['min_ht'] if res.get('survival') is not None else None for res in results]
        _driver('survival', survival['min_ht'], min_hts, SURVIVAL_MIN_HT, "previous perigee {:,.0f} +/- " \
            "{:,.0f} km against {:.0f} km ({:.1f} sigma)")

    # The closest approach to the Moon against the close encounters
    distances = []
    for res in results:
        if res.get('encounter') is not None:
            distances.append(res['encounter']['min_lunar_hill'])
        elif res.get('survival') is not None:
            distances.append(res['survival']['moon_lunar_hill'])
        else:
            distances.append(None)
    lunar = None
    if geo_traj.encounter is not None:
        lunar = geo_traj.encounter['min_lunar_hill']
    elif survival is not None:
        lunar = survival['moon_lunar_hill']
    _driver('lunar', lunar, distances, ENCOUNTER_N_HILL, "closest approach to the Moon {:.2f} +/- {:.2f} " \
        "lunar Hill radii against {:.0f} ({:.1f} sigma)")

    # The extrapolation to the entry interface, which decides whether the state there is used
    reliable_runs = [entryReliable(res) for res in results]
    if 0 < np.mean(reliable_runs) < 1:
        extrap = nominal['extrapolation']
        extrap_text = "none"
        if extrap is not None:
            extrap_text = "{:,.0f} km, {:.0f} m/s of drag".format(extrap['length'], 1000*extrap['drag_dv'])
        moved = float(np.mean([(reliable != nom['entry_reliable']) and flip for reliable, flip \
            in zip(reliable_runs, changed)]))
        text = "the extrapolation to {:.0f} km ({:s}) is a long grazing path in {:.0f}% of the runs, " \
            "{:.0f}% of the runs change class with it".format(ENTRY_INTERFACE_HT, extrap_text, \
            100*(1 - np.mean(reliable_runs)), 100*moved)
        drivers.append({'name': 'extrapolation', 'z': 0.0, 'sigma': None, \
            'across': float(1 - np.mean(reliable_runs)), 'moved': moved, 'text': text})

    # The drivers which move the decision of the most runs first
    drivers = [driver for driver in drivers if driver['moved'] > 0]
    drivers = sorted(drivers, key=lambda d: (-d['moved'], d['z']))

    # The trade-offs of the fit which spread the speed: the drag model and K, and the clocks
    tradeoffs = []
    bics = sorted([bic for _, bic in geo_traj.models.values()])
    if len(bics) > 1 and (bics[1] - bics[0] < DIAGNOSIS_BIC_AMBIGUOUS):
        tradeoffs.append("drag models within {:.1f} of BIC".format(bics[1] - bics[0]))
    log_k_sigma = geo_traj.mc_sigma.get('log_coeffs')
    if log_k_sigma and (log_k_sigma[0] > DIAGNOSIS_LOG_K_SIGMA):
        tradeoffs.append("K spread {:.2f} dex".format(log_k_sigma[0]))
    offset_sigma = geo_traj.mc_sigma.get('offsets')
    if offset_sigma and (max(offset_sigma) > DIAGNOSIS_CLOCK_SIGMA):
        tradeoffs.append("clock offsets spread {:.0f} ms ({:.1f} km along the track)".format( \
            1000*max(offset_sigma), max(offset_sigma)*nominal['first']['speed']))

    mc_speed = geo_traj.mc_sigma.get('entry', {}).get('speed')

    # The extrapolation from the first observed point to the entry interface, with K held
    mc_first = geo_traj.mc_sigma.get('first', {}).get('speed')
    if (mc_speed is not None) and (mc_first is not None) \
        and (mc_speed > DIAGNOSIS_SPREAD_FACTOR*mc_first):
        tradeoffs.append("the extrapolation to {:.0f} km takes the spread of the speed from {:.0f} m/s at " \
            "the first observed point to {:.0f} m/s".format(ENTRY_INTERFACE_HT, 1000*mc_first, 1000*mc_speed))

    limitations = dataLimitations(geo_traj)

    # What would decide it
    resolve = [remedy for _, _, remedy in limitations['limits']]
    if drivers and (drivers[0]['name'] == 'speed_escape'):
        margin = abs(entry['speed'] - speedDeficit(entry)['escape'])
        resolve.insert(0, "a speed at {:.0f} km known to {:.0f} m/s (2 sigma from escape)".format( \
            ENTRY_INTERFACE_HT, 1000*margin/2.0))
    if any(['K spread' in t or 'drag models' in t for t in tradeoffs]):
        resolve.append("the deceleration better constrained (a longer track or photometry)")
    if any(['clock' in t for t in tradeoffs]):
        resolve.append("better timing")
    if any(['extrapolation' in t for t in tradeoffs]):
        resolve.append("an earlier first point (a higher start of the track)")

    text = "MC runs split: " + ", ".join(["{:s} {:.0f}%".format(name, 100*frac) for name, frac in split])
    if drivers:
        text += "; driven by " + "; then ".join([d['text'] for d in drivers[:2]])
    if tradeoffs:
        text += "; fit trade-offs: " + ", ".join(tradeoffs)
    if limitations['limits']:
        text += "; data: " + ", ".join([t for _, t, _ in limitations['limits']])
    else:
        text += "; data: {:d} stations, {:.2f} s, {:d} points".format(limitations['n_stations'], \
            limitations['duration'], limitations['n_points'])
    if resolve:
        text += "; would be decided by " + ", or ".join(resolve[:2])

    return {'split': split, 'drivers': drivers, 'tradeoffs': tradeoffs, 'limitations': limitations, \
        'resolve': resolve, 'primary': drivers[0]['name'] if drivers else None, 'text': text}



def interpretSolution(geo_traj):
    """ Interpret what the object most likely is, from the nominal solution and the Monte Carlo runs, with
        the rules of classifySolution(), and set all flags of the report. Each flag is decided on the
        fraction of the solutions which meet its criterion: of the Monte Carlo runs, or the nominal one
        without runs (see flagState()), under each bound of the speed at the entry interface (see
        boundDecisions()). A class or a flag which the two bounds decide differently is undetermined. The
        flags which say that another solution is possible apply when at least FLAG_NOT_FRACTION of the runs
        allow it, and those which describe the fit apply or not.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.

    Return:
        (interpretation, flags):
            - interpretation: [dict] The class 'class' of the nominal solution, its label 'label', the
                fraction of the Monte Carlo runs of the same class 'class_fraction' (None without runs), the
                fractions of all classes 'class_fractions', the same under the upper bound of the speed at
                the entry interface 'class_fraction_upper' and 'class_fractions_upper', why the two bounds
                decide the class differently 'bounds' (or None), the lines of the interpretation 'lines' and
                as one text 'text', and the values the rules used 'values'.
            - flags: [dict] By flag name in the order of FLAG_TITLES: 'title', 'state' ('applies',
                'undetermined' or 'does not apply'), 'applies' (bool), 'mc_fraction' and 'mc_fraction_upper'
                (the fractions of the runs which meet the criterion under the lower and the upper bound of the
                speed at the entry interface, None without runs), 'bounds' (why the two bounds decide
                differently, or None), 'summary' (the criterion with the measured values and their
                uncertainties) and 'values'.
    """

    routing = geo_traj.routing
    nominal = geo_traj.nominal
    first, entry = nominal['first'], nominal['entry']
    survival, survival_mc = geo_traj.survival, geo_traj.survival_mc
    encounter, encounter_mc = geo_traj.encounter, geo_traj.encounter_mc
    backward = geo_traj.capture.get('backward') if geo_traj.capture is not None else None
    mc_sigma = geo_traj.mc_sigma

    # The nominal solution and the runs, classified under each bound of the speed at the entry interface
    nominal_solution = dict(nominal)
    nominal_solution['survival'] = survival
    nominal_solution['encounter'] = encounter
    nom, nom_upper, _ = boundDecisions(nominal_solution, routing['geocentric'], \
        routing.get('geocentric_upper', routing['geocentric']))
    decisions = [boundDecisions(res, runGeocentric(res, 'lower'), runGeocentric(res, 'upper')) \
        for res in geo_traj.mc_results]
    runs = [lower for lower, _, _ in decisions]
    runs_upper = [upper for _, upper, _ in decisions]

    cls = nom['class']
    class_fractions, class_fractions_upper = None, None
    class_fraction, class_fraction_upper = None, None
    if runs:
        class_fractions = {name: float(np.mean([run['class'] == name for run in runs])) \
            for name in INTERPRETATION_CLASSES}
        class_fractions_upper = {name: float(np.mean([run['class'] == name for run in runs_upper])) \
            for name in INTERPRETATION_CLASSES}
        class_fraction = class_fractions[cls]
        class_fraction_upper = class_fractions_upper[cls]

    # The runs which the two bounds of the speed classify differently, bound only under the lower bound
    bounds_split = float(np.mean([lower['class'] != upper['class'] for lower, upper, _ in decisions])) \
        if decisions else None

    reliable = nom['entry_reliable']
    orbit = entry if reliable else first
    epoch = 'entry' if reliable else 'first'
    deficit = speedDeficit(entry) if entry is not None else None

    # The values and their spreads, for the explanations
    apogee_sigma = mc_sigma.get(epoch, {}).get('apogee_ht')
    speed_sigma = mc_sigma.get('entry', {}).get('speed')
    min_ht_sigma = percentileSigma(survival_mc['min_ht']) if survival_mc is not None else None
    lunar_hill, lunar_sigma, lunar_days = None, None, None
    if encounter is not None:
        lunar_hill, lunar_days = encounter['min_lunar_hill'], encounter['days_before_entry']
        if encounter_mc is not None:
            lunar_sigma = percentileSigma(encounter_mc.get('last_distance', \
                encounter_mc['min_distance']))/LUNAR_HILL_RADIUS
    elif survival is not None:
        lunar_hill, lunar_days = survival['moon_lunar_hill'], survival['moon_days']
        if survival_mc is not None:
            lunar_sigma = percentileSigma(survival_mc['moon_lunar_hill'])

    bound_fraction = routing['bound_fraction_entry']
    bound_fraction_upper = routing.get('bound_fraction_entry_upper')
    bound_text = "" if bound_fraction is None else "{:.0f}% of the MC runs bound at {:.0f} km".format( \
        100*bound_fraction, ENTRY_INTERFACE_HT)
    if (bound_fraction is not None) and (bound_fraction_upper is not None):
        bound_text += " ({:.0f}% under the upper speed bound)".format(100*bound_fraction_upper)

    apogee_text = "unbound"
    if orbit['apogee_ht'] is not None:
        apogee_text = "apogee {:s} km ({:s}{:s})".format(spreadText(orbit['apogee_ht'], apogee_sigma, \
            "{:,.0f}"), nom['orbit_class'], "" if reliable else ", at the first observed point")

    moon_text = "no lunar data"
    if lunar_hill is not None:
        moon_text = "closest approach to the Moon {:s} lunar Hill radii {:.2f} days before the entry " \
            "(criterion < {:.0f})".format(spreadText(lunar_hill, lunar_sigma, "{:.2f}"), lunar_days, \
            ENCOUNTER_N_HILL)
        if not reliable:
            moon_text += ", not used as the state at {:.0f} km cannot be".format(ENTRY_INTERFACE_HT)

    survival_text = "no survival test"
    tidal = None
    if (survival is not None) and (survival['min_ht'] is not None):
        depth = spreadText(abs(survival['min_ht']), min_ht_sigma, "{:,.0f}")
        survival_text = "previous perigee passage {:s} km {:s} {:.2f} days before the entry (criterion: " \
            "the passage stays above {:.0f} km)".format(depth, "inside the Earth" if survival['min_ht'] < 0 \
            else "high", survival['days_before_entry'], SURVIVAL_MIN_HT)
        if not survival['survived']:
            tidal = tidalChange(survival)
    elif survival is not None:
        survival_text = "no previous perigee passage: the path back {:s} {:.2f} days before the " \
            "entry".format( \
            {'left_hill': "left 3 Earth Hill radii", 'moon': "reached the surface of the Moon"}.get( \
            survival['end_reason'], "found none"), survival['span_days'])

    # The survival test from an unusable state at the entry interface is reported but not used
    if (not reliable) and (survival is not None):
        survival_text += ", not used as the state at {:.0f} km cannot be".format(ENTRY_INTERFACE_HT)

    deficit_text = ""
    if deficit is not None:
        deficit_text = "speed at {:.0f} km {:s} km/s, {:.3f} km/s ({:.1f}%) {:s} escape".format( \
            ENTRY_INTERFACE_HT, spreadText(deficit['speed'], speed_sigma, "{:.3f}"), abs(deficit['below']), \
            100*abs(deficit['fraction']), "below" if deficit['below'] >= 0 else "above")

    # The label of the nominal class
    if cls == 'heliocentric':
        label = "heliocentric meteor ({:s})".format(routing['reason'])
    elif cls == 'lunar_ejecta':
        label = "possible lunar ejecta"
    elif cls == 'natural_capture':
        label = "possible natural capture"
    elif cls == 'artificial_reentry':
        label = "artificial re-entry ({:s})".format(nom['orbit_class'])
    elif cls == 'artificial_deorbit':
        label = "artificial, possibly a controlled deorbit"
    elif cls == 'artificial_meo':
        where = "{:,.0f} km inside the Earth".format(-survival['min_ht']) if survival['min_ht'] < 0 \
            else "at {:,.0f} km".format(survival['min_ht'])
        label = ("artificial object with an MEO/GTO-like orbit; previous perigee in the atmosphere " \
            "(possible deorbit, breakup or measurement problem): previous perigee {:s}, apogee {:,.0f} km, " \
            "{:.1f}% ({:.3f} km/s) below escape").format(where, orbit['apogee_ht'], 100*deficit['fraction'], \
            deficit['below'])
    elif cls == 'inconsistent':
        where = "{:,.0f} km inside the Earth".format(-survival['min_ht']) if survival['min_ht'] < 0 \
            else "at {:,.0f} km, below {:.0f} km".format(survival['min_ht'], SURVIVAL_MIN_HT)
        label = ("physically inconsistent bound orbit: the previous perigee was {:s}, and no lunar or " \
            "solar perturbation could change the orbit within the last revolution; most likely a " \
            "heliocentric meteor whose speed is underestimated by {:.1f}% ({:.3f} km/s below " \
            "escape)").format(where, 100*deficit['fraction'], deficit['below'])
    else:
        label = "undetermined bound object"

    # A class which the two bounds of the speed at the entry interface decide differently is not decided
    bounds_text = None
    if nom['class'] != nom_upper['class']:
        bounds_text = "bound under the lower speed bound, unbound under the upper bound"
        label = "undetermined bound object: {:s} under the lower bound of the speed at {:.0f} km, {:s} " \
            "under the upper bound ({:s})".format(label, ENTRY_INTERFACE_HT, "a heliocentric meteor" \
            if nom_upper['class'] == 'heliocentric' else nom_upper['class'], bounds_text)
        cls = 'undetermined'

    # A class of a geocentric object which fewer than half of the Monte Carlo runs share is not decided
    elif (cls != 'heliocentric') and (class_fraction is not None) and (class_fraction < SURVIVAL_AGREEMENT):
        label = "undetermined bound object: the nominal solution is a {:s}, but only {:.0f}% of the MC " \
            "runs are".format(label, 100*class_fraction)
        cls = 'undetermined'

    # Nor one which the runs share under the lower bound but not under the upper bound
    elif (cls != 'heliocentric') and (class_fraction_upper is not None) \
        and (class_fraction_upper < SURVIVAL_AGREEMENT):
        bounds_text = "bound under the lower speed bound, unbound under the upper bound in {:.0f}% of the " \
            "MC runs".format(100*bounds_split)
        label = "undetermined bound object: the nominal solution is a {:s}, {:.0f}% of the MC runs under " \
            "the lower bound of the speed at {:.0f} km, but only {:.0f}% under the upper bound " \
            "({:s})".format(label, 100*class_fraction, ENTRY_INTERFACE_HT, 100*class_fraction_upper, \
            bounds_text)
        cls = 'undetermined'

    # The deciding numbers in a few words, for the flags which do not apply
    short_survival = "no survival test"
    if (survival is not None) and (survival['min_ht'] is not None):
        short_survival = "previous perigee {:s}".format("{:,.0f} km inside the " \
            "Earth".format(-survival['min_ht']) \
            if survival['min_ht'] < 0 else "at {:,.0f} km".format(survival['min_ht']))
    elif survival is not None:
        short_survival = "no previous perigee ({:s})".format(survival['end_reason'])
    short_apogee = apogee_text.split(" (")[0] + ("" if orbit['apogee_dist'] is None else ", {:s} the orbit " \
        "of the Moon".format("inside" if orbit['apogee_dist'] < MOON_DISTANCE else "beyond"))
    short_moon = "no lunar data" if lunar_hill is None else "closest {:.2f} lunar Hill " \
        "radii".format(lunar_hill)
    short_class = "class {:s}".format(cls)

    ### The flags ###

    criteria_mc, criteria_upper = {}, {}
    for name in [name for name, _ in FLAG_TITLES]:
        if name in nom['criteria']:
            criteria_mc[name] = float(np.mean([run['criteria'][name] for run in runs])) if runs else None
            criteria_upper[name] = float(np.mean([run['criteria'][name] for run in runs_upper])) if runs \
                else None

    flags = collections.OrderedDict()
    for name, title in FLAG_TITLES:

        fraction, fraction_upper = criteria_mc.get(name), criteria_upper.get(name)
        bounds = None
        if name in nom['criteria']:

            # Decided under each bound of the speed at the entry interface, undetermined if they differ
            if fraction is None:
                decide, decide_upper = float(nom['criteria'][name]), float(nom_upper['criteria'][name])
            else:
                decide, decide_upper = fraction, fraction_upper
            state, differ = boundState(decide, decide_upper)
            if differ:
                bounds = "{:s} under the lower speed bound ({:s}), {:s} under the upper bound ({:s}): " \
                    "bound under the lower speed bound, unbound under the upper bound{:s}".format( \
                    flagState(decide), "nominal" if fraction is None else "{:.0f}% of the MC runs".format( \
                    100*decide), flagState(decide_upper), "nominal" if fraction is None \
                    else "{:.0f}%".format(100*decide_upper), "" if bounds_split is None \
                    else " in {:.0f}% of the MC runs".format(100*bounds_split))
        else:
            state = 'does not apply'

        flags[name] = {'title': title, 'state': state, 'applies': False, 'mc_fraction': fraction, \
            'mc_fraction_upper': fraction_upper, 'bounds': bounds, 'summary': "", 'short': "", 'values': {}}

    def _set(name, summary, short, **values):
        flags[name]['summary'] = summary
        flags[name]['short'] = short
        flags[name]['values'] = values

    def _setState(name, applies, fraction):
        flags[name]['mc_fraction'] = fraction
        flags[name]['state'] = 'applies' if applies else 'does not apply'

    previous_ht = survival['min_ht'] if survival is not None else None
    extrap = nominal['extrapolation']
    uncertain = extrapolationUncertain(nominal, mc_sigma)

    text = "natural capture or lunar ejecta, bound at {:.0f} km: {:s}; {:s}; {:s}".format( \
        ENTRY_INTERFACE_HT, bound_text or "nominal only", apogee_text, survival_text)
    short = "{:s}; {:s}".format(short_class, short_survival if cls == 'inconsistent' else short_apogee)
    _set('viable_candidate', text, short, bound_fraction=bound_fraction, apogee_ht=orbit['apogee_ht'])

    text = "{:s}; {:s} (LEO/MEO, or survived with the apogee inside the orbit of the Moon at {:,.0f} " \
        "km)".format(apogee_text, survival_text, MOON_DISTANCE)
    _set('artificial_reentry', text, "{:s}; {:s}".format(short_class, short_apogee), \
        apogee_class=nom['orbit_class'], apogee_ht=orbit['apogee_ht'])

    text = "{:s}; {:s} (criterion: did not survive, LEO apogee below {:,.0f} km)".format(survival_text, \
        apogee_text, LEO_APOGEE_HT)
    _set('controlled_deorbit', text, "{:s}; {:s}".format(short_survival, short_apogee), \
        apogee_ht=orbit['apogee_ht'])

    text = "{:s}; {:s} (criterion: did not survive, MEO apogee between {:,.0f} and {:,.0f} km)".format( \
        survival_text, apogee_text, LEO_APOGEE_HT, MEO_APOGEE_HT)
    _set('artificial_meo', text, "{:s}; {:s}".format(short_survival, short_apogee), \
        apogee_ht=orbit['apogee_ht'])

    text = "{:s}; {:s} (criterion: survived or arrived from beyond 3 Earth Hill radii, apogee beyond the " \
        "Moon at {:,.0f} km)".format(survival_text, apogee_text, MOON_DISTANCE)
    _set('natural_capture', text, "{:s}; {:s}".format(short_survival, short_apogee), \
        apogee_ht=orbit['apogee_ht'])

    text = "unbound or beyond 3 Earth Hill radii on the path back, while bound within 3 Hill radii at the " \
        "entry"
    if (backward is not None) and (backward['earlier_unbound_days'] is not None):
        text += ", {:.2f} days before the entry".format(backward['earlier_unbound_days'])
    short = "path back not propagated" if encounter is None else "bound on the path back"
    _set('temporary_capture', text, short, backward_flag=backward['flag'] if backward is not None else None)

    text = "{:s}; path back to the surface of the Moon or a close encounter".format(moon_text)
    _set('lunar_ejecta', text, short_moon, lunar_hill=lunar_hill)
    _set('close_lunar_encounter', moon_text, short_moon, lunar_hill=lunar_hill, days=lunar_days)
    text = "{:s} (criterion: within {:.0f} km of the centre of the Moon)".format(moon_text, MOON_RADIUS)
    _set('intersects_moon', text, short_moon, lunar_hill=lunar_hill)

    text = "{:s}; {:s}; {:s}".format(survival_text, moon_text, deficit_text \
        or "no state at the entry interface")
    _set('inconsistent', text, "{:s}; {:s}".format(short_class, short_survival), \
        previous_perigee_ht=previous_ht, speed_deficit=deficit['below'] if deficit is not None else None, \
        speed_deficit_fraction=deficit['fraction'] if deficit is not None else None, lunar_hill=lunar_hill)
    _set('previous_perigee_failed', survival_text, short_survival, previous_perigee_ht=previous_ht)

    text = "bound on the whole path back"
    if encounter is not None:
        text += " ({:.2f} days)".format(encounter['span_days'])
    short = "path back not propagated" if encounter is None else "unbound earlier on the path back"
    _set('bound_backward', text, short, span_days=encounter['span_days'] if encounter is not None else None)

    text = "{:s}; speed at the first observed point {:s} km/s, energy {:+.3f} km^2/s^2".format( \
        routing['reason'], spreadText(first['speed'], mc_sigma.get('first', {}).get('speed'), "{:.3f}"), \
        first['energy'])
    short = "routed geocentric" + ("" if bound_text == "" else ", " + bound_text)
    _set('heliocentric', text, short, energy_first=first['energy'])

    extrap_text = "no path"
    if extrap is not None:
        extrap_text = "{:,.0f} km, {:.0f} m/s of drag".format(extrap['length'], 1000*extrap['drag_dv'])
    text = "{:s} (criteria: longer than {:.0f} km, more than {:.0f} m/s of drag, MC spread of the speed " \
        "above {:.0f} m/s)".format("; ".join(uncertain) or "extrapolated over " + extrap_text, \
        EXTRAPOLATION_MAX_LENGTH, 1000*EXTRAPOLATION_MAX_DRAG_DV, 1000*EXTRAPOLATION_MAX_SPEED_SIGMA)
    short = extrap_text + ("" if speed_sigma is None else ", sigma {:.0f} m/s".format(1000*speed_sigma))
    _set('extrapolation_uncertain', text, short, reasons=uncertain)

    coeffs_text = "K = {:s} m^2/kg".format(", ".join(["{:.2e}".format(k) for k in nominal['coeffs']]))
    text = "{:s} (range {:.0e} to {:.0f})".format(coeffs_text, K_MIN, K_MAX)
    _set('drag_at_limit', text, coeffs_text, coeffs=nominal['coeffs'])

    # The flags of the routing, which apply when enough runs allow the other solution, a heliocentric one
    #   under the upper bound of the speed at the entry interface
    unbound_entry = None if bound_fraction_upper is None else 1 - bound_fraction_upper
    possible = routing['geocentric'] and (unbound_entry is not None) and (unbound_entry > FLAG_NOT_FRACTION)
    _setState('heliocentric_possible', possible, unbound_entry if routing['geocentric'] else None)
    runs_text = "no MC runs" if unbound_entry is None else "{:.0f}% of the MC runs".format(100*unbound_entry)
    text = "{:s} unbound at {:.0f} km under the upper speed bound (criterion > {:.0f}%)".format(runs_text, \
        ENTRY_INTERFACE_HT, 100*FLAG_NOT_FRACTION)
    _set('heliocentric_possible', text, "{:s} unbound".format("no MC runs" if unbound_entry is None \
        else "{:.0f}%".format(100*unbound_entry)) if routing['geocentric'] else "routed heliocentric", \
        unbound_fraction_entry=unbound_entry)

    bound_any = None
    if bound_fraction is not None:
        bound_any = max(bound_fraction, routing['bound_fraction_first'] if not first['bound'] else 0.0)
    possible = (not routing['geocentric']) and (bound_any is not None) and (bound_any > FLAG_NOT_FRACTION)
    _setState('geocentric_possible', possible, None if routing['geocentric'] else bound_any)
    text = "{:s} bound (criterion > {:.0f}%)".format("no MC runs" if bound_any is None \
        else "{:.0f}% of the MC runs".format(100*bound_any), 100*FLAG_NOT_FRACTION)
    _set('geocentric_possible', text, "routed geocentric" if routing['geocentric'] else text, \
        bound_fraction=bound_any)

    # The global spread of the speed also makes the extrapolation uncertain
    if (flags['extrapolation_uncertain']['state'] != 'applies') and (speed_sigma is not None) \
        and (speed_sigma > EXTRAPOLATION_MAX_SPEED_SIGMA):
        flags['extrapolation_uncertain']['state'] = 'applies'

    # The quality of the fit
    poorly = routing['geocentric'] and (((bound_fraction is not None) and (bound_fraction \
        < CONSTRAINED_BOUND_FRACTION)) or ((speed_sigma is not None) and (speed_sigma \
        > CONSTRAINED_SPEED_SIGMA)))
    _setState('poorly_constrained', poorly, None)
    _set('poorly_constrained', "{:s}; MC sigma of the {:.0f} km speed {:s} (criteria: >= {:.0f}% bound, " \
        "sigma <= {:.0f} m/s)".format(bound_text or "no MC runs", ENTRY_INTERFACE_HT, "{:.0f} m/s".format( \
        1000*speed_sigma) if speed_sigma is not None else "unknown", 100*CONSTRAINED_BOUND_FRACTION, \
        1000*CONSTRAINED_SPEED_SIGMA), "{:s}, sigma {:s}".format("{:.0f}% bound".format(100*bound_fraction) \
        if bound_fraction is not None else "no MC runs", "{:.0f} m/s".format(1000*speed_sigma) \
        if speed_sigma is not None else "unknown"), bound_fraction=bound_fraction, speed_sigma=speed_sigma)

    check = geo_traj.straight_check
    _setState('straight_line_departure', (check is not None) and (not check['consistent']), None)
    _set('straight_line_departure', "no check (track longer than {:.0f} s)".format(LONG_TRACK_DURATION) \
        if check is None else "average speed {:.2f} against {:.2f} km/s of the straight line, {:+.1f}% " \
        "(criterion: within {:.0f}%)".format(check['v_avg_fit'], check['v_avg_straight'], \
        100*check['rel_diff'], 100*STRAIGHT_SPEED_TOLERANCE), "no check" if check is None \
        else "{:+.1f}% of the straight-line speed".format(100*check['rel_diff']), check=check)

    _setState('stations_rejected', bool(geo_traj.rejected_stations), None)
    _set('stations_rejected', ", ".join(geo_traj.rejected_stations) or "none", "none rejected", \
        stations=geo_traj.rejected_stations)

    # The decisions with the uncertainty of the density model, reported next to those of the measurements
    density = densitySensitivity(geo_traj, nom['class'], flags)

    for name in flags:
        flags[name]['applies'] = flags[name]['state'] == 'applies'
        flags[name]['reason'] = flags[name]['bounds'] or ""
        flags[name]['diagnosis'] = None
        flags[name]['density'] = density['flags'].get(name) if density is not None else None

    # Why the class or the flags are not decided
    diagnosis = None
    undetermined = [name for name in flags if flags[name]['state'] == 'undetermined']
    if runs and ((cls == 'undetermined') or undetermined):
        diagnosis = uncertaintyDiagnosis(geo_traj, nom, runs, class_fractions)
        for name in undetermined:
            flags[name]['reason'] = "; ".join([text for text in [flags[name]['bounds'], diagnosis['text']] \
                if text])
            flags[name]['diagnosis'] = diagnosis

    ### The interpretation ###

    lines = []
    text = "Most likely: {:s}".format(label)
    if class_fraction is not None:
        text += " ({:.0f}% of the MC runs)".format(100*class_fraction)
    lines.append(text + ".")

    if cls == 'heliocentric':
        lines.append(flags['heliocentric']['summary'] + ".")
        if routing['flag'] is not None:
            lines.append("Flag: {:s}.".format(routing['flag']))
    else:
        lines.append(survival_text[0].upper() + survival_text[1:] + ".")
        text = apogee_text[0].upper() + apogee_text[1:]
        for part in [deficit_text, bound_text]:
            if part:
                text += "; " + part
        lines.append(text + ".")
        text = moon_text[0].upper() + moon_text[1:]
        if tidal is not None:
            text += "; the tides changed the perigee by {:,.0f} km over the last revolution, {:,.0f} km " \
                "would be needed".format(tidal[1], max(tidal[2], 0.0))
        if (backward is not None) and (backward['flag'] is not None):
            text += "; " + backward['flag']
        lines.append(text + ".")

        if not reliable and (entry is not None):
            lines.append("The orbit at {:.0f} km is extrapolated over a long grazing path through the air, " \
                "so the class is from the first observed point.".format(ENTRY_INTERFACE_HT))
        elif (cls == 'inconsistent') and (deficit['fraction'] > LARGE_SPEED_DEFICIT):
            lines.append("A speed error this large is unusual for a meteor, an artificial object after an " \
                "engine burn is also possible.")

    if (class_fractions is not None) and (class_fraction < SURVIVAL_AGREEMENT) and (diagnosis is None):
        others = ["{:s} {:.0f}%".format(name, 100*frac) for name, frac in sorted(class_fractions.items(), \
            key=lambda x: -x[1]) if frac > 0]
        lines.append("Only {:.0f}% of the MC runs agree: {:s}.".format(100*class_fraction, ", ".join(others)))

    values = {'routing_geocentric': routing['geocentric'], 'entry_reliable': reliable, \
        'orbit_source': epoch, 'apogee_class': nom['orbit_class'], 'apogee_ht': orbit['apogee_ht'], \
        'apogee_ht_sigma': apogee_sigma, 'apogee_dist': orbit['apogee_dist'], \
        'previous_perigee_ht': survival['min_ht'] if survival is not None else None, \
        'previous_perigee_ht_sigma': min_ht_sigma, \
        'survived_fraction': survival_mc['survived_fraction'] if survival_mc is not None else None, \
        'speed_deficit': deficit, 'speed_sigma': speed_sigma, 'lunar_hill': lunar_hill, \
        'lunar_hill_sigma': lunar_sigma, 'tidal_change': tidal, 'bound_fraction_entry': bound_fraction, \
        'bound_fraction_entry_upper': bound_fraction_upper}

    # The speeds at the entry interface of the two bounds, when they decide differently
    if bounds_text is not None:
        lower, upper = entryBoundState(nominal, 'lower'), entryBoundState(nominal, 'upper')
        text = "Why: " + bounds_text
        if (lower is not None) and (upper is not None):
            text += "; the speed at {:.0f} km is {:.3f} km/s under the lower bound (no drag above the " \
                "first observed point) and {:.3f} km/s under the upper bound (K held at the first observed " \
                "point), the escape speed {:.3f} km/s".format(ENTRY_INTERFACE_HT, lower['speed'], \
                upper['speed'], speedDeficit(upper)['escape'])
        lines.append(text + ".")

    if (cls == 'undetermined') and (diagnosis is not None):
        lines.append("Why: " + diagnosis['text'] + ".")

    # The same with the uncertainty of the density model, which does not decide
    if density is not None:
        text = "With the density-model uncertainty ({:d} runs, not used for the decisions): {:.0f}% of the " \
            "runs are {:s}".format(density['n_runs'], 100*density['class_fraction'], nom['class'])

        # Compared with the runs of the measurements of the same seeds, not with all of them
        matched = density['measurements']
        if matched is not None:
            text += ", and {:.0f}% of the measurement runs of the same seeds".format( \
                100*matched['class_fraction'])
            if density['class_undetermined'] and (not matched['class_undetermined']):
                text += " (the class would be undetermined)"
            elif matched['class_undetermined'] and (not density['class_undetermined']):
                text += " (the class would be decided)"
        speed = [q for q in density['quantities'] if q['name'] == 'speed_entry']
        if speed and (speed[0]['sigma'] is not None) and (speed[0]['sigma_density'] is not None):
            text += "; the spread of the speed at {:.0f} km is {:.1f} m/s ({:.1f} m/s from the " \
                "measurements alone)".format(ENTRY_INTERFACE_HT, 1000*speed[0]['sigma_density'], \
                1000*speed[0]['sigma'])
        lines.append(text + ".")

    interpretation = {'class': cls, 'label': label, 'class_fraction': class_fraction, \
        'class_fractions': class_fractions, 'class_fraction_upper': class_fraction_upper, \
        'class_fractions_upper': class_fractions_upper, 'bounds': bounds_text, 'lines': lines, \
        'text': "\n".join(lines), 'values': values, 'diagnosis': diagnosis, 'density': density}

    return interpretation, flags



def matchedRuns(measurement_runs, density_runs):
    """ The Monte Carlo runs of the measurements and of the density model of the seeds for which both
        succeeded, so the two differ only by the error of the density shape and not by the sampling. The runs
        of an older version without seeds are all kept.

    Arguments:
        measurement_runs: [list] The runs of the measurements, from monteCarloRun().
        density_runs: [list] The runs of the density model.

    Return:
        (measurement_runs, density_runs): [list] The matched runs, in the same order of the seeds.
    """

    if any([res.get('seed') is None for res in measurement_runs + density_runs]):
        return measurement_runs, density_runs

    common = set([res['seed'] for res in measurement_runs]) & set([res['seed'] for res in density_runs])
    measurement = sorted([res for res in measurement_runs if res['seed'] in common], \
        key=lambda res: res['seed'])
    density = sorted([res for res in density_runs if res['seed'] in common], key=lambda res: res['seed'])

    return measurement, density



def densityState(fraction, applies_fraction=FLAG_APPLIES_FRACTION):
    """ The state of a flag from the fraction of the runs which meet its criterion, for a flag which applies
        at or above applies_fraction, see flagState().
    """

    if applies_fraction == FLAG_APPLIES_FRACTION:
        return flagState(fraction)

    return 'applies' if fraction > applies_fraction else 'does not apply'



def densitySensitivity(geo_traj, nom_class, flags):
    """ The decisions of the class and of the flags with the Monte Carlo runs of the density model, which
        also change the shape of the air density profile (see GeocentricTrajectory.monteCarlo()), next to the
        decisions of the runs of the measurements, which are the ones used. The two are compared on the seeds
        for which both runs succeeded (see matchedRuns()), so the difference is not from the sampling.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.
        nom_class: [str] The class of the nominal solution, from classifySolution().
        flags: [dict] The flags decided on the runs of the measurements, from interpretSolution().

    Return:
        [dict] The number of matched runs 'n_runs', the fractions of the classes 'class_fractions' (under the
            lower bound of the speed at the entry interface), the fraction of the nominal class under each
            bound 'class_fraction' and 'class_fraction_upper' and whether the class would be undetermined
            'class_undetermined', the fractions of the runs bound at the first observed point
            'bound_fraction_first' and at the entry interface under each bound 'bound_fraction_entry' and
            'bound_fraction_entry_upper', the flags 'flags' (by name: 'mc_fraction', None for the flags
            decided otherwise, 'state' and 'text'), the key quantities 'quantities' (a list of dicts with
            'name', 'label', 'unit', 'scale', 'sigma' and 'sigma_density'), and the fractions and
            'class_undetermined' of the matched runs of the measurements 'measurements' (a dict with the same
            names, or None without them). None without runs.
    """

    density = geo_traj.density_mc
    if (density is None) or (not geo_traj.mc_results_density):
        return None

    # The runs of the seeds for which both succeeded
    measurement_runs, density_runs = matchedRuns(geo_traj.mc_results, geo_traj.mc_results_density)
    if not density_runs:
        return None

    routing = geo_traj.routing
    first = geo_traj.nominal['first']

    def _decisions(results):

        stats = monteCarloStatistics(results, geo_traj.nominal, False, False)
        decisions = [boundDecisions(res, runGeocentric(res, 'lower'), runGeocentric(res, 'upper')) \
            for res in results]
        runs = [lower for lower, _, _ in decisions]
        runs_upper = [upper for _, upper, _ in decisions]

        out = {'n_runs': len(runs), 'class_fractions': {name: float(np.mean([run['class'] == name \
            for run in runs])) for name in INTERPRETATION_CLASSES}, \
            'bound_fraction_first': 1.0 - stats['unbound_fraction_first'], \
            'bound_fraction_entry': 1.0 - stats['unbound_fraction'], \
            'bound_fraction_entry_upper': 1.0 - stats['unbound_fraction_upper'], 'flags': {}, \
            'sigma': stats['sigma']}
        out['class_fraction'] = out['class_fractions'][nom_class]
        out['class_fraction_upper'] = float(np.mean([run['class'] == nom_class for run in runs_upper]))
        out['class_undetermined'] = (nom_class != 'heliocentric') and (min(out['class_fraction'], \
            out['class_fraction_upper']) < SURVIVAL_AGREEMENT)

        speed_sigma = stats['sigma'].get('entry', {}).get('speed')

        for name in flags:

            fraction, state = None, None
            if name in runs[0]['criteria']:
                fraction = float(np.mean([run['criteria'][name] for run in runs]))
                state, _ = boundState(fraction, float(np.mean([run['criteria'][name] for run in runs_upper])))

                # The global spread of the speed also makes the extrapolation uncertain
                if (name == 'extrapolation_uncertain') and (speed_sigma is not None) \
                    and (speed_sigma > EXTRAPOLATION_MAX_SPEED_SIGMA):
                    state = 'applies'

            elif (name == 'heliocentric_possible') and routing['geocentric']:
                fraction = 1.0 - out['bound_fraction_entry_upper']
                state = densityState(fraction, applies_fraction=FLAG_NOT_FRACTION)

            elif (name == 'geocentric_possible') and (not routing['geocentric']):
                fraction = max(out['bound_fraction_entry'], out['bound_fraction_first'] \
                    if not first['bound'] else 0.0)
                state = densityState(fraction, applies_fraction=FLAG_NOT_FRACTION)

            elif name == 'poorly_constrained':
                state = 'applies' if routing['geocentric'] and ((out['bound_fraction_entry'] \
                    < CONSTRAINED_BOUND_FRACTION) or ((speed_sigma is not None) \
                    and (speed_sigma > CONSTRAINED_SPEED_SIGMA))) else 'does not apply'

            if state is not None:
                out['flags'][name] = {'mc_fraction': fraction, 'state': state}

        return out

    # The decisions of the density model, compared with those of the measurements on the same seeds
    out = _decisions(density_runs)
    matched = _decisions(measurement_runs) if measurement_runs else None
    for name, flag in out['flags'].items():

        compared = flags[name]['state'] if matched is None else matched['flags'].get(name, {}).get('state')
        text = "with the density-model uncertainty: "
        if flag['mc_fraction'] is not None:
            text += "{:.0f}% of the runs, ".format(100*flag['mc_fraction'])
        if flag['state'] == compared:
            text += "the same decision"

            # The matched runs of the measurements can decide otherwise than all of them
            if compared != flags[name]['state']:
                text += " as the measurement runs of the same seeds ({:s})".format(compared)
        else:
            text += "the decision would be: {:s}".format(flag['state'])
        flag['text'] = text

    # The spreads of the key quantities with and without the density model, on the same seeds
    sigma_measurements = matched['sigma'] if matched is not None else geo_traj.mc_sigma
    out['quantities'] = []
    for name, epoch, key, label, unit, scale in [ \
        ('speed_entry', 'entry', 'speed', "speed at {:.0f} km".format(ENTRY_INTERFACE_HT), "m/s", 1000.0), \
        ('energy_first', 'first', 'energy', "energy at the first observed point", "km^2/s^2", 1.0), \
        ('energy_entry', 'entry', 'energy', "energy at {:.0f} km".format(ENTRY_INTERFACE_HT), "km^2/s^2", \
            1.0), \
        ('apogee_entry', 'entry', 'apogee_ht', "apogee at {:.0f} km".format(ENTRY_INTERFACE_HT), "km", 1.0), \
        ('apogee_previous', 'apogee', 'apogee_ht', "apogee at the previous apogee", "km", 1.0)]:

        sigma = sigma_measurements.get(epoch, {}).get(key)
        sigma_density = out['sigma'].get(epoch, {}).get(key)
        if (sigma is None) and (sigma_density is None):
            continue

        out['quantities'].append({'name': name, 'label': label, 'unit': unit, 'scale': scale, \
            'sigma': sigma, 'sigma_density': sigma_density})

    # The fractions of the runs of the measurements of the same seeds
    out['measurements'] = None
    if matched is not None:
        out['measurements'] = {key: matched[key] for key in ['class_fractions', 'class_fraction', \
            'class_fraction_upper', 'class_undetermined', 'bound_fraction_first', 'bound_fraction_entry', \
            'bound_fraction_entry_upper']}

    del out['sigma']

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
        interface decide (the nominal solution if there are none), on the lower bound of the speed there
        (no drag above the first observed point, see lowerBoundEntry()), which is nearly unbiased for
        ablating meteoroids, unless the path was extrapolated over a long grazing part through the air, where
        the orbit before the atmosphere is uncertain and the object is taken as bound. The decision under the
        upper bound (K held at the first observed point) is also given. A fit of a short track which departs
        from the straight-line solution is not trusted and goes to the normal pipeline.

    Arguments:
        geo_traj: [GeocentricTrajectory] The solved trajectory.

    Return:
        [dict] 'geocentric' (bool, True for the geocentric pipeline), 'geocentric_upper' (bool, the same
            decision under the upper bound), 'reason' (str), 'flag' (str or None, the other solution which the
            Monte Carlo runs allow), 'bound_first' (bool), 'energy_first' (km^2/s^2), 'bound_fraction_first',
            'bound_fraction_entry' and 'bound_fraction_entry_upper' (fractions of the Monte Carlo runs bound
            at the first observed point, and at the entry interface under the lower and the upper bound, None
            without them).
    """

    nominal = geo_traj.nominal
    first = nominal['first']

    out = {'geocentric': False, 'geocentric_upper': False, 'reason': "", 'flag': None, \
        'bound_first': bool(first['bound']), 'energy_first': keplerianEnergy(first['pos'], first['vel']), \
        'bound_fraction_first': None, 'bound_fraction_entry': None, 'bound_fraction_entry_upper': None}

    if geo_traj.unbound_fraction_first is not None:
        out['bound_fraction_first'] = 1.0 - geo_traj.unbound_fraction_first

    if geo_traj.unbound_fraction is not None:
        out['bound_fraction_entry'] = 1.0 - geo_traj.unbound_fraction

    if getattr(geo_traj, 'unbound_fraction_upper', None) is not None:
        out['bound_fraction_entry_upper'] = 1.0 - geo_traj.unbound_fraction_upper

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
    #   decaying satellite on a grazing path, or on an orbit which stays below the entry interface
    extrap = nominal['extrapolation']
    below = belowEntryInterface(first)
    if (nominal['entry_status'] == 'not reached') or ((extrap is not None) \
        and (extrap['length'] > EXTRAPOLATION_MAX_LENGTH)) or below:
        out['geocentric'] = out['geocentric_upper'] = True
        out['reason'] = "bound at the first observed point, the orbit before the atmosphere is uncertain " \
            "({:s})".format("the orbit there stays below the entry interface" if below \
            else "long extrapolation")
        return out

    # Otherwise the Monte Carlo runs at the entry interface decide under each bound of the speed there, or
    #   the nominal solution without them
    fractions = {}
    for bound, key in [('lower', 'bound_fraction_entry'), ('upper', 'bound_fraction_entry_upper')]:
        fractions[bound] = out[key]
        if fractions[bound] is None:
            fractions[bound] = float(boundAtEntry(nominal, bound))

    out['geocentric'] = bool(fractions['lower'] >= ROUTING_BOUND_FRACTION)
    out['geocentric_upper'] = bool(fractions['upper'] >= ROUTING_BOUND_FRACTION)
    if out['geocentric']:
        out['reason'] = "bound at the entry interface"
        if not out['geocentric_upper']:
            out['reason'] = "bound under the lower speed bound, unbound under the upper bound at the entry " \
                "interface"
            if nominal['entry_status'] == 'diverged':
                out['reason'] += " (the propagation back to it diverged)"
        if fractions['upper'] < 1:
            out['flag'] = "heliocentric solution possible: {:.0f}% of MC runs unbound under the upper " \
                "speed bound".format(100*(1 - fractions['upper']))

    else:
        out['reason'] = "bound at the first observed point but unbound at the entry interface"
        if nominal['entry_status'] == 'diverged':
            out['reason'] = "bound at the first observed point, the propagation back to the entry " \
                "interface diverged"
        if fractions['lower'] > 0:
            out['flag'] = "geocentric solution possible: {:.0f}% of MC runs bound".format( \
                100*fractions['lower'])

    return out



class GeocentricUncertainties(object):
    def __init__(self):
        """ Monte Carlo uncertainties of the reported quantities, in the form wmpl.Utils.Misc.valueFormat()
            takes them, as the MCUncertainties of the straight-line solver: the standard deviation of a
            quantity as an attribute, and its confidence interval as the attribute with '_ci' added.
        """

        self.ci = 95
        self.names = []



    def add(self, name, values, nominal, angle):
        """ Add the uncertainty of a quantity from its values in the Monte Carlo runs.

        Arguments:
            name: [str] Name of the quantity.
            values: [ndarray] Values of the runs.
            nominal: [float] The nominal value.
            angle: [bool] The quantity is an angle in degrees, wrapped at 360, whose spread and interval are
                circular.
        """

        values = np.asarray(values, dtype=float)

        # The angles by circular statistics, with the interval on one continuous arc
        if angle:
            ci = [float(np.degrees(x)) for x in circularInterval(np.radians(values), self.ci)]
            setattr(self, name, float(np.degrees(scipy.stats.circstd(np.radians(values)))))
            setattr(self, name + '_ci', ci)

        else:
            setattr(self, name, float(np.std(values)))
            setattr(self, name + '_ci', [float(x) for x in np.percentile(values, [(100 - self.ci)/2.0, \
                100 - (100 - self.ci)/2.0])])

        self.names.append(name)



    def get(self, name):
        """ This object if it has the uncertainty of the quantity, otherwise None, as valueFormat() takes it.
        """

        if name in self.names:
            return self

        return None



def monteCarloStatistics(results, nominal, encounter_searched, survival_searched):
    """ The statistics of a set of Monte Carlo runs: the spread of the reported quantities, the fractions of
        the runs unbound, and the survival tests and the close encounters of the runs.

    Arguments:
        results: [list] Quantities of the runs, from monteCarloRun().
        nominal: [dict] Quantities of the nominal solution, from solutionQuantities().
        encounter_searched: [bool] The close encounters were searched for in the runs.
        survival_searched: [bool] The survival test was done in the runs.

    Return:
        [dict] The standard deviations by epoch and of log10 K and the timing offsets 'sigma', the
            GeocentricUncertainties 'uncertainties' (None without runs), the fractions of the runs unbound at
            the first observed point 'unbound_fraction_first' and at the entry interface under the lower and
            the upper bound of the speed there 'unbound_fraction' and 'unbound_fraction_upper' (None without
            runs), 'survival_mc' from survivalStatistics() and 'encounter_mc' from encounterStatistics().
    """

    out = {'sigma': {}, 'uncertainties': None, 'unbound_fraction_first': None, 'unbound_fraction': None, \
        'unbound_fraction_upper': None, 'survival_mc': None, 'encounter_mc': None}

    if encounter_searched:
        searched = [res['encounter'] for res in results if 'encounter' in res]
        out['encounter_mc'] = encounterStatistics(searched, n_total=len(results))

    # Each run with a bound state at the entry interface has its own survival test, also when the nominal
    #   state is unbound
    if survival_searched:
        out['survival_mc'] = survivalStatistics([res['survival'] for res in results \
            if res.get('survival') is not None])

    if not results:
        return out

    out['unbound_fraction_first'] = float(np.mean([not res['first']['bound'] for res in results]))

    # Runs whose path does not reach the entry interface or diverged on the way count as unbound there under
    #   the upper bound, as the propagation back through the air only adds energy (see boundAtEntry())
    for key, bound in [('unbound_fraction', 'lower'), ('unbound_fraction_upper', 'upper')]:
        out[key] = float(np.mean([not boundAtEntry(res, bound) for res in results]))

    # Standard deviations, circular for the angles, and the 95% confidence intervals around the nominal values
    sigma = out['sigma']
    uncertainties = GeocentricUncertainties()
    for epoch in ['first', 'entry', 'apogee', 'last', 'lowest']:
        sigma[epoch] = {}
        runs = [res[epoch] for res in results if res.get(epoch) is not None]
        if (len(runs) < 2) or (nominal.get(epoch) is None):
            continue

        for key in REPORT_KEYS:
            values = np.array([run[key] for run in runs if run.get(key) is not None], dtype=float)
            if len(values) < 2:
                continue
            if key in ANGLE_KEYS:
                sigma[epoch][key] = float(np.degrees(scipy.stats.circstd(np.radians(values))))
            else:
                sigma[epoch][key] = float(np.std(values))

            nominal_value = nominal[epoch].get(key)
            if nominal_value is not None:
                uncertainties.add(epoch + '_' + key, values, nominal_value, key in ANGLE_KEYS)

        # The state vector, in the inertial frame of date
        for name, vect in [('pos', 'xyz'), ('vel', 'xyz')]:
            comps = np.array([run[name] for run in runs])
            for j, axis in enumerate(vect):
                unc_name = '{:s}_{:s}{:s}'.format(epoch, 'v' if name == 'vel' else '', axis)
                uncertainties.add(unc_name, comps[:, j], nominal[epoch][name][j], False)

    # Spread of the logarithm of the ballistic coefficients
    log_coeffs = np.log10(np.array([res['coeffs'] for res in results]))
    sigma['log_coeffs'] = [float(x) for x in np.std(log_coeffs, axis=0)]
    for i in range(log_coeffs.shape[1]):
        uncertainties.add('coeff_{:d}'.format(i), 10**log_coeffs[:, i], nominal['coeffs'][i], False)

    # The timing offsets of the stations
    offsets = np.array([res['offsets'] for res in results])
    sigma['offsets'] = [float(x) for x in np.std(offsets, axis=0)]

    out['uncertainties'] = uncertainties

    return out



class GeocentricTrajectory(object):
    def __init__(self, traj, mc_runs=MC_RUNS, cores=1, find_apogee=True, atmosphere=None, \
        exclude_stations=None, drag_models=None, density_along_track=True, clock_sigma=CLOCK_SIGMA, \
        fit_offsets=True, include_ignored=None, density_shape_mc=True, mc_runs_density=None, \
        find_encounters=True, encounter_days=ENCOUNTER_DAYS, find_survival=True, verbose=True):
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
            density_shape_mc: [bool] Also make a set of Monte Carlo runs which change the shape of the air
                density profile, the uncertainty of the density model, reported separately from the runs of
                the measurements, which decide the flags. True by default.
            mc_runs_density: [int] Number of the Monte Carlo runs of the density model. None by default, in
                which case it is MC_RUNS_DENSITY.
            find_encounters: [bool] Search for close encounters with the Moon before the entry. True by
                default.
            encounter_days: [float] Longest time to propagate back for the close encounters (days).
                ENCOUNTER_DAYS by default.
            find_survival: [bool] Do the survival test of the previous perigee passage. If the object did not
                survive it and nothing could have changed its orbit within the last revolution, the previous
                apogee and the close encounters are not searched for. True by default.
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
        self.mc_runs_density = mc_runs_density
        self.mc_results = []
        self.mc_results_density = []
        self.density_mc = None
        self.mc_sigma = {}
        self.unbound_fraction = None
        self.unbound_fraction_upper = None
        self.unbound_fraction_first = None
        self.entry_bound = 'upper'
        self.entry_systematic = None
        self.fallback_reason = None
        self.capture = None
        self.straight_check = None
        self.routing = None
        self.find_encounters = find_encounters
        self.encounter_days = encounter_days
        self.encounter = None
        self.encounter_mc = None
        self.find_survival = find_survival
        self.survival = None
        self.survival_mc = None
        self.propagated_back = True
        self.formal_cov = {}
        self.uncertainties = None
        self.interpretation = None
        self.interpretation_class = None
        self.flags = None
        self.runtime = None
        self.solved_time = None



    def __setstate__(self, state):
        """ Load a pickle, with the defaults of the attributes which an older version of the solver did not
            have, and with the quantities of the saved states which it did not compute, so its report and its
            plots can still be made. The saved values are not changed.

        Arguments:
            state: [dict] The attributes of the pickle.
        """

        self.__dict__.update(GeocentricTrajectory(None, verbose=False).__dict__)
        self.__dict__.update(state)

        # The missing quantities of each state, such as the radiant, from its saved state vector
        nominal = self.nominal if self.nominal is not None else {}
        for epoch in ['first', 'entry', 'apogee']:
            saved = nominal.get(epoch)
            if (saved is not None) and any([key not in saved for key in REPORT_KEYS]):
                nominal[epoch] = dict(stateQuantities(saved['pos'], saved['vel'], saved['jd']), **saved)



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



    def formalUncertainties(self, entry_bound='upper'):
        """ Propagate the formal covariance of the fitted parameters to the quantities at the first observed
            point and at the entry interface, with derivatives by finite differences.

        Keyword arguments:
            entry_bound: [str] The bound of the speed at the entry interface of the reported state there, see
                entryBoundState(). 'upper' by default.
        """

        self.formal_sigma = {}
        self.formal_cov = {}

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
                if entry_bound == 'lower':
                    entry = lowerBoundEntry(fit, t_first, *fit.stateAt(t_first))
                else:
                    entry = fit.entryState()
                if entry is None:
                    return None
                q = stateQuantities(entry[1], entry[2], jd_ref + entry[0]/86400.0)
            return np.array([q[key] if q[key] is not None else np.nan for key in FORMAL_KEYS] \
                + list(q['pos']) + list(q['vel']), dtype=float)

        for epoch in ['first', 'entry']:

            if (epoch == 'entry') and (self.nominal['entry'] is None):
                continue

            base = _quantities(self.fit.params, epoch)
            if base is None:
                continue

            jac = np.zeros((len(base), n_params))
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

            # The covariance matrices of the state vector and of the osculating elements
            n_keys = len(FORMAL_KEYS)
            elem_idx = [FORMAL_KEYS.index(key) for key in COVARIANCE_ELEMENTS]
            self.formal_cov[epoch] = {'state': cov_q[n_keys:, n_keys:], \
                'elements': cov_q[np.ix_(elem_idx, elem_idx)]}



    def shapeReferenceHeight(self):
        """ Height of the middle of the observed part (km), to which the changes of the shape of the air
            density profile in the Monte Carlo runs are referred, as the ballistic coefficient takes up a
            change of the density there.
        """

        beg, end = self.observedPart()

        return 0.5*(beg['ht'] + end['ht'])



    def densityRuns(self):
        """ The number of the Monte Carlo runs which also change the shape of the air density profile. """

        if (not self.density_shape_mc) or (self.mc_runs <= 0):
            return 0

        if self.mc_runs_density is None:
            return MC_RUNS_DENSITY

        return max(int(self.mc_runs_density), 0)



    def monteCarlo(self):
        """ Run the Monte Carlo runs and compute the spread of the quantities. The runs of the measurements
            resample the directions with the noise of each station and decide the flags. The runs of the
            density model also change the shape of the air density profile, the uncertainty of the density
            model, and are reported separately. They take the seeds of the measurement runs, so each differs
            from its measurement run only by the error of the density shape.
        """

        if self.mc_runs <= 0:
            return

        t_first, t_last = self.observedTimeRange()
        n_density = self.densityRuns()
        shape_ref_ht = self.shapeReferenceHeight() if n_density > 0 else None

        # Each run searches for close encounters if its own survival test allows it, also when the nominal
        #   solution did not survive
        encounter = None
        if self.find_encounters:
            encounter = (self.encounter_days, self.encounter['track'] if self.encounter is not None else None)

        args = []
        for seed, ref_ht in [(seed, None) for seed in range(self.mc_runs)] \
            + [(seed, shape_ref_ht) for seed in range(n_density)]:

            args.append((self.measurements, self.atmosphere, self.fit.n_coeff, self.fit.ablation, \
                self.fit.ablation_shape, self.fit.fit_offsets, self.fit.params, self.fit.station_sigma, \
                seed, self.find_apogee, t_first, ref_ht, encounter, self.find_survival))

        if self.cores > 1:
            with multiprocessing.get_context('spawn').Pool(self.cores) as pool:
                results = pool.map(monteCarloRun, args, chunksize=1)
        else:
            results = [monteCarloRun(arg) for arg in args]

        self.mc_results = [res for res in results[:self.mc_runs] if res is not None]
        self.mc_results_density = [res for res in results[self.mc_runs:] if res is not None]
        self.log("Monte Carlo: {:d} of {:d} runs succeeded".format(len(self.mc_results), self.mc_runs))
        if n_density > 0:
            self.log("Monte Carlo of the density model: {:d} of {:d} runs succeeded".format( \
                len(self.mc_results_density), n_density))

        self.monteCarloSpread(n_density)



    def monteCarloSpread(self, n_density):
        """ Compute the spread of the quantities and the fractions of the runs of the measurements and of the
            density model, around the nominal solution.

        Arguments:
            n_density: [int] The number of the runs of the density model requested.
        """

        stats = monteCarloStatistics(self.mc_results, self.nominal, self.find_encounters, self.find_survival)
        self.encounter_mc = stats['encounter_mc']
        self.survival_mc = stats['survival_mc']
        self.unbound_fraction_first = stats['unbound_fraction_first']
        self.unbound_fraction = stats['unbound_fraction']
        self.unbound_fraction_upper = stats['unbound_fraction_upper']
        self.mc_sigma = stats['sigma']
        self.uncertainties = stats['uncertainties']

        self.density_mc = None
        if n_density > 0:
            self.density_mc = monteCarloStatistics(self.mc_results_density, self.nominal, \
                self.find_encounters, self.find_survival)
            self.density_mc['n_runs'] = len(self.mc_results_density)
            self.density_mc['n_requested'] = n_density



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

        t_first, t_last = self.observedTimeRange()
        self.nominal = solutionQuantities(self.fit, find_apogee=False, t_first=t_first, t_last=t_last)
        if self.nominal['entry_status'] != 'ok':
            self.log("The fitted path does not give the state at the entry interface: {:s}".format( \
                self.nominal['entry_status']))

        self.formalUncertainties()

        # The survival test of the previous perigee passage. An object which did not survive it, with no
        #   close lunar encounter and no tidal change of the perigee which could have saved it within the last
        #   revolution, is not propagated further back
        entry = entryBoundState(self.nominal, analysisBound(self.nominal))
        self.survival = None
        self.propagated_back = True
        if self.find_survival and (entry is not None) and entry['bound']:
            self.log("Survival test of the previous perigee passage...")
            self.survival = backwardSurvival(self.fit, self.nominal, keep_track=True)
            if (self.survival is not None) and (not survivalAllows(self.survival)):
                self.propagated_back = False
                self.log("  the previous perigee passage went down to {:.0f} km, not propagated further " \
                    "back" \
                    .format(self.survival['min_ht']))

        # The previous apogee from each bound of the speed at the entry interface
        if self.find_apogee and self.propagated_back:
            for bound in ['upper', 'lower']:
                self.nominal['apogee_' + bound] = entryApogee(self.fit, entryBoundState(self.nominal, \
                    bound), self.measurements.jd_ref, drag=(bound == 'upper'))
            self.nominal['apogee'] = self.nominal['apogee_upper']

        # The closest approach to the Moon before the entry
        self.encounter = None
        if self.find_encounters and self.propagated_back and (entry is not None):
            self.log("Searching for close encounters with the Moon...")
            self.encounter = backwardEncounter(self.fit, self.nominal, self.encounter_days)

        self.log("Monte Carlo runs...")
        self.monteCarlo()

        self.straight_check = self.straightLineConsistency()
        self.routing = routingDecision(self)

        # The reported state at the entry interface, from the lower bound of its speed for a natural object
        self.useEntryBound(self.entryBound())

        # The criterion of a temporary capture, also as the fraction of the Monte Carlo runs which meet it, on
        #   the state of the bound of the speed the path back is from
        self.capture = None
        if self.nominal['entry'] is not None:
            self.capture = captureCriteria(*captureState(self.nominal, self.encounter))
            self.capture['mc_fraction'] = None
            mc_entry = [res for res in self.mc_results if res['entry'] is not None]
            if mc_entry:
                self.capture['mc_fraction'] = float(np.mean([captureCriteria(*captureState(res, \
                    res.get('encounter')))['met'] for res in mc_entry]))

            # Whether the object was unbound or beyond three Hill radii on the path back from the entry, in
            #   the runs whose own state also meets the criterion
            encounter_runs = []
            for res in self.mc_results:
                if res.get('encounter') is not None:
                    encounter_runs.append(dict(res['encounter'], capture_met=captureCriteria( \
                        *captureState(res, res['encounter']))['met']))
            self.capture['backward'] = backwardCapture(self.capture, self.encounter, encounter_runs, \
                n_runs=len(self.mc_results))

        # What the object most likely is, and the flags
        self.interpretation, self.flags = interpretSolution(self)
        self.interpretation_class = self.interpretation['class']
        self.log("Interpretation: " + self.interpretation['label'])

        self.runtime = time.time() - t_start
        self.solved_time = datetime.datetime.now(datetime.timezone.utc)
        self.log("Done in {:.1f} s".format(self.runtime))

        return self



    def entryBound(self):
        """ The bound of the speed at the entry interface of the reported state there. An artificial object
            keeps its K above the first observed point, so its state is the fitted one, with K held at its
            value there (the upper bound). The K of a natural meteoroid grows as it loses mass, so the fitted
            state is too fast, and the lower bound (no drag above the first observed point) is nearly
            unbiased: on 140 synthetic lunar ejecta, the upper bound was too fast by 14 m/s in the median and
            up to 112 m/s, the lower bound by 2 m/s in the median and 29 m/s at most. The object is artificial
            if the nominal solution is of one of the ARTIFICIAL_CLASSES (see boundDecisions()), whose rules
            use the fitted state.

        Return:
            [str] 'upper' or 'lower'.
        """

        if entryBoundState(self.nominal, 'lower') is None:
            return 'upper'

        solution = dict(self.nominal)
        solution['survival'] = self.survival
        solution['encounter'] = self.encounter
        lower, _, _ = boundDecisions(solution, self.routing['geocentric'], self.routing['geocentric_upper'])

        return 'upper' if lower['class'] in ARTIFICIAL_CLASSES else 'lower'



    def useEntryBound(self, bound):
        """ Report the state at the entry interface and the previous apogee from a bound of the speed there,
            in the nominal solution and in the Monte Carlo runs, with their spreads and formal uncertainties.
            From the lower bound, the difference of the upper bound from it is the systematic uncertainty of
            each quantity at the entry interface.

        Arguments:
            bound: [str] 'upper' or 'lower', see entryBound().
        """

        self.entry_bound = bound
        self.entry_systematic = None
        if bound == 'upper':
            return

        for solution in [self.nominal] + self.mc_results + self.mc_results_density:
            solution['entry'] = solution.get('entry_lower')
            solution['apogee'] = solution.get('apogee_lower')

        # The upper bound minus the lower one
        upper, lower = self.nominal['entry_upper'], self.nominal['entry_lower']
        self.entry_systematic = {}
        for key in FORMAL_KEYS:
            if (upper.get(key) is None) or (lower.get(key) is None):
                continue
            diff = upper[key] - lower[key]
            self.entry_systematic[key] = float(wrapAngleDiff(diff) if key in ANGLE_KEYS else diff)

        self.formalUncertainties(entry_bound='lower')
        if self.mc_runs > 0:
            self.monteCarloSpread(self.densityRuns())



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
                (arcsec) in total and along and across the motion, the noise of the fit along and across the
                motion (arcsec), the timing offset (s) added to the input times of the station in total, the
                one of the straight-line solver, its Monte Carlo spread (s, None without runs) and the
                standard deviation of the prior of the clock (s, infinite without one).
        """

        rms = self.fit.stationResiduals(self.fit.params)
        offsets = self.fit.unpack(self.fit.params)[3]
        offset_sigma = self.mc_sigma.get('offsets')

        table = []
        for i, (stat, res, off) in enumerate(zip(self.measurements.stations, rms, offsets)):
            table.append({'station_id': stat['station_id'], 'lat': float(np.degrees(stat['lat'])), \
                'lon': float(np.degrees(stat['lon'])), 'ele': stat['ele'], 'n_points': len(stat['times']), \
                'rms': float(np.degrees(np.sqrt(np.sum(res**2)))*3600), \
                'rms_along': float(np.degrees(res[0])*3600), 'rms_across': float(np.degrees(res[1])*3600), \
                'noise_along': float(np.degrees(self.fit.station_sigma[i][0])*3600), \
                'noise_across': float(np.degrees(self.fit.station_sigma[i][1])*3600), \
                'offset': stat['straight_offset'] - float(off), 'straight_offset': stat['straight_offset'], \
                'offset_sigma': offset_sigma[i] if offset_sigma is not None else None, \
                'clock_sigma': stat.get('clock_sigma', np.inf)})

        return table



    def observedTimeRange(self):
        """ Earliest and latest true time of the measurements, with the fitted timing offsets of the stations
            removed.

        Return:
            (t_min, t_max): [float] Times from the reference Julian date of the measurements (s).
        """

        return observedTimes(self.measurements, self.fit.unpack(self.fit.params)[3])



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



    def pointTable(self):
        """ The measured and the fitted values at every point, of the stations used in the fit and of those
            which were not used.

        Return:
            [list] For each station a dictionary with 'station_id', 'status' ('used', 'rejected', 'excluded'
                or 'ignored'), the location of the station 'lat', 'lon' (deg) and 'ele' (m), and arrays of
                the points: 'used' (bool), the times from the reference Julian date with the timing offset
                applied 'time' (s) and as Julian dates 'jd', the measured and the fitted directions
                'ra_obs', 'dec_obs', 'ra_model', 'dec_model', 'azim_obs', 'elev_obs', 'azim_model',
                'elev_model' (deg, epoch of date, in the frame of the recorded times), the fitted position
                'model_pos' (km, ECI of date), 'lat_model', 'lon_model' (deg), 'ht_model' (km, WGS84), the
                range from the station 'range' (km), the length along the fitted path from the first observed
                point 'length' (km) and the one measured 'length_obs' (km, from the residual along the
                motion), the lag of the measured length behind the speed at the first observed point 'lag'
                (km), the speed of the fitted path 'speed' (km/s) and the residuals along and across the
                motion and in total 'res_along', 'res_across', 'res' (arcsec).
        """

        jd_ref = self.measurements.jd_ref
        pos0, vel0, _, offsets = self.fit.unpack(self.fit.params)
        prop = self.fit.propagator(self.fit.params)

        used = {}
        for stat, off in zip(self.measurements.stations, offsets):
            used[stat['station_id']] = (stat, off)

        all_meas = GeocentricMeasurements(self.traj, include_ignored=True, clock_sigma=self.clock_sigma)
        dt_ref = (all_meas.jd_ref - jd_ref)*86400.0

        # The length along the fitted path from the first observed point
        t_first = self.nominal['first']['jd']
        t_first = (t_first - jd_ref)*86400.0
        speed_first = self.nominal['first']['speed']
        all_times = np.concatenate([stat['times'] + dt_ref - used.get(stat['station_id'], (None, 0.0))[1] \
            for stat in all_meas.stations])
        grid_t = np.linspace(min(np.min(all_times), t_first), max(np.max(all_times), t_first), 2000)
        grid_pos, _ = prop.statesAtTimes(pos0, vel0, self.fit.t_ref, grid_t)
        grid_len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(grid_pos, axis=0), axis=1))])
        grid_len -= np.interp(t_first, grid_t, grid_len)

        table = []
        for stat in all_meas.stations:

            sid = stat['station_id']
            times = stat['times'] + dt_ref
            if sid in used:
                status = 'used'
                fit_stat, off = used[sid]
                point_used = np.array([np.min(np.abs(fit_stat['times'] - t)) < 1e-6 for t in times])
            else:
                off = 0.0
                point_used = np.zeros(len(times), dtype=bool)
                status = 'ignored'
                if sid in self.rejected_stations:
                    status = 'rejected'
                elif sid in self.exclude_stations:
                    status = 'excluded'

            # The fitted path at the true times, and the station and the measured directions turned to them
            true_t = times - off
            model_pos, model_vel = prop.statesAtTimes(pos0, vel0, self.fit.t_ref, true_t)
            rot = rotationMatrixZ(-OMEGA_EARTH*off)
            stat_pos = stat['stat_pos'].dot(rot)
            meas = stat['meas_dir'].dot(rot)
            res = losComponents(model_pos, model_vel, stat_pos, meas)

            # The directions in the frame of the recorded times
            model_dir = model_pos - stat_pos
            ranges = np.linalg.norm(model_dir, axis=1)
            model_dir = (model_dir/ranges[:, None]).dot(rot.T)
            jd = jd_ref + true_t/86400.0
            jd_recorded = jd_ref + times/86400.0

            out = {'station_id': sid, 'status': status, 'lat': float(np.degrees(stat['lat'])), \
                'lon': float(np.degrees(stat['lon'])), 'ele': stat['ele'], 'used': point_used, \
                'time': true_t, 'jd': jd, 'model_pos': model_pos, 'range': ranges}

            # The directions are in the frame of the recorded times
            for name, dirs in [('obs', stat['meas_dir']), ('model', model_dir)]:
                ra = np.arctan2(dirs[:, 1], dirs[:, 0])%(2*np.pi)
                dec = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))
                azim, elev = raDec2AltAz_vect(ra, dec, jd_recorded, stat['lat'], stat['lon'])
                out['ra_' + name] = np.degrees(ra)
                out['dec_' + name] = np.degrees(dec)
                out['azim_' + name] = np.degrees(azim)
                out['elev_' + name] = np.degrees(elev)

            geo = [cartesian2Geo(jd_pt, *(1000.0*pos)) for jd_pt, pos in zip(jd, model_pos)]
            out['lat_model'] = np.degrees([g[0] for g in geo])
            out['lon_model'] = np.degrees([g[1] for g in geo])
            out['ht_model'] = np.atleast_1d(geodeticHeight(model_pos))

            # The measured length, from the residual along the apparent motion, which is the angle between the
            #   measured and the fitted direction seen along the path
            speed = np.linalg.norm(model_vel, axis=1)
            sin_angle = np.linalg.norm(np.cross(meas, model_vel/speed[:, None]), axis=1)
            out['length'] = np.interp(true_t, grid_t, grid_len)
            out['length_obs'] = out['length'] - res[:, 0]*ranges/np.maximum(sin_angle, 1e-3)
            out['lag'] = out['length_obs'] - speed_first*(true_t - t_first)
            out['speed'] = speed
            out['res_along'] = np.degrees(res[:, 0])*3600
            out['res_across'] = np.degrees(res[:, 1])*3600
            out['res'] = np.hypot(out['res_along'], out['res_across'])

            table.append(out)

        return table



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
            out['pos_eci'] = [float(x) for x in quantities['pos']]
            out['vel_eci'] = [float(x) for x in quantities['vel']]
            out['pos_eci_j2000'] = [float(x) for x in eciDateToJ2000(quantities['jd'], quantities['pos'])]
            out['vel_eci_j2000'] = [float(x) for x in eciDateToJ2000(quantities['jd'], quantities['vel'])]
            pos_ecef, vel_ecef = eciToEcef(quantities['jd'], quantities['pos'], quantities['vel'])
            out['pos_ecef'] = [float(x) for x in pos_ecef]
            out['vel_ecef'] = [float(x) for x in vel_ecef]
            return out

        capture_flag = None
        if (self.capture is not None) and (self.capture.get('backward') is not None):
            capture_flag = self.capture['backward']['flag']

        survival = None
        if self.survival is not None:
            survival = {key: value for key, value in self.survival.items() if key != 'track'}

        return {
            'routing': self.routing,
            'interpretation': self.interpretation,
            'flags': self.flags,
            'straight_check': self.straight_check,
            'capture': self.capture,
            'encounter': {key: value for key, value in self.encounter.items() if key != 'track'} \
                if self.encounter is not None else None,
            'encounter_mc': self.encounter_mc,
            'survival': survival,
            'survival_mc': self.survival_mc,
            'propagated_back': self.propagated_back,
            'flag': capture_flag,
            'drag_model': self.model,
            'bic': {name: float(bic) for name, (_, bic) in self.models.items()},
            'coeffs': self.nominal['coeffs'],
            't_switch': self.nominal['t_switch'],
            'first': _state(self.nominal['first']),
            'entry': _state(self.nominal['entry']),
            'entry_bound': getattr(self, 'entry_bound', 'upper'),
            'entry_systematic': getattr(self, 'entry_systematic', None),
            'entry_upper': _state(entryBoundState(self.nominal, 'upper')),
            'entry_lower': _state(self.nominal.get('entry_lower')),
            'apogee': _state(self.nominal['apogee']),
            'last': _state(self.nominal.get('last')),
            'lowest': _state(self.nominal.get('lowest')),
            'entry_status': self.nominal['entry_status'],
            'extrapolation': self.nominal['extrapolation'],
            'extrapolation_uncertain': extrapolationUncertain(self.nominal, self.mc_sigma),
            'formal_sigma': self.formal_sigma,
            'mc_sigma': self.mc_sigma,
            'mc_runs': len(self.mc_results),
            'mc_runs_requested': self.mc_runs,
            'density_mc': {key: value for key, value in self.density_mc.items() if key != 'uncertainties'} \
                if getattr(self, 'density_mc', None) is not None else None,
            'unbound_fraction': self.unbound_fraction,
            'unbound_fraction_upper': getattr(self, 'unbound_fraction_upper', None),
            'unbound_fraction_first': self.unbound_fraction_first,
            'observed_beg': _state(self.nominal['first']),
            'observed_end': _state(self.nominal.get('last')),
            'duration': float(np.diff(self.observedTimeRange())[0]),
            'stations': self.stationTable(),
            'rejected_stations': self.rejected_stations,
            'excluded_stations': self.exclude_stations,
            }



    def reportText(self):
        """ The report in plain text, in the order of the report of the straight-line solver
            (Trajectory.saveReport()), with the geocentric quantities: distances in km, times in s and min,
            and the orbit around the Earth in the equatorial frame of date.

        Return:
            [str] The report.
        """

        rep = self.reportDict()
        unc = self.uncertainties
        traj = self.traj

        def _value(value_format, value, unc_format, name):
            if value is None:
                return "None"
            return valueFormat(value_format, value, unc_format, unc.get(name) if unc is not None else None, \
                name)

        # The formal uncertainty, and the spread with the uncertainty of the density model
        density_sigma = rep['density_mc']['sigma'] if rep['density_mc'] is not None else {}

        def _formal(epoch, key, unc_format):
            text = ""
            sigma = rep['formal_sigma'].get(epoch, {}).get(key)
            if sigma is not None:
                text += " (formal +/- " + unc_format.format(sigma) + ")"
            sigma = density_sigma.get(epoch, {}).get(key)
            if sigma is not None:
                text += " (density model +/- " + unc_format.format(sigma) + ")"
            if (epoch == 'entry') and (rep['entry_systematic'] is not None) \
                and (rep['entry_systematic'].get(key) is not None):
                diff = rep['entry_systematic'][key]
                text += " (systematic " + ("+" if diff >= 0 else "-") + unc_format.format(abs(diff)).strip() \
                    + ")"
            return text

        lines = []

        ### Header, flags and interpretation ###

        title = "GEOCENTRIC TRAJECTORY SOLUTION - object bound to the Earth (v below escape)"
        lines.append(title)
        lines.append("="*len(title))
        lines.append("Not the heliocentric report of the straight-line solver: the orbit is around the " \
            "Earth, in km, s, min and rev/day, in the equatorial frame of date.")
        lines.append("")

        # The flags and the interpretation, which a solution of an older version may not have
        groups = [('applies', "Applies:"), ('undetermined', "Undetermined:"), ('does not apply', \
            "Does not apply:")]
        if rep['flags'] is not None:
            lines.append("Status flags")
            lines.append("------------")
        else:
            groups = []
        for state, header in groups:
            names = [name for name, flag in rep['flags'].items() if flag['state'] == state]
            lines.append(header + (" none" if not names else ""))
            for name in names:
                flag = rep['flags'][name]
                fraction = "" if flag['mc_fraction'] is None else ", {:.0f}% of the MC runs".format( \
                    100*flag['mc_fraction'])
                if state == 'applies':
                    lines.append("  [X] {:s}{:s}: {:s}".format(flag['title'], fraction, flag['summary']))
                elif state == 'undetermined':
                    lines.append("  [?] {:s}: undetermined{:s} ({:s})".format(flag['title'], fraction, \
                        flag['summary']))
                else:
                    lines.append("  [ ] {:s}: no ({:s}{:s})".format(flag['title'], flag['short'], fraction))

                # The decisions under the two bounds of the speed at the entry interface, when they differ
                if flag.get('bounds'):
                    lines.append("      speed bounds: " + flag['bounds'])

                # The same decision with the uncertainty of the density model
                if flag.get('density') is not None:
                    lines.append("      " + flag['density']['text'])

            # Why the undetermined ones are not decided, the drivers ranked by how close they are to the
            #   boundary of the decision
            diagnosis = (rep['interpretation'] or {}).get('diagnosis')
            if (state == 'undetermined') and names and (diagnosis is not None):
                lines += self.diagnosisLines(diagnosis)
        if rep['flags'] is not None:
            lines.append("Flags apply if >= {:.0f}% of the MC runs meet the criterion, do not apply if <= " \
                "{:.0f}%, and are undetermined in between.".format(100*FLAG_APPLIES_FRACTION, \
                100*FLAG_NOT_FRACTION))
            if rep['density_mc'] is not None:
                lines.append("The MC runs of the flags resample the measurements. The lines 'with the " \
                    "density-model uncertainty' give the decision of the runs which also change the shape " \
                    "of the air density profile, which is not used.")
            lines.append("")

        interp = rep['interpretation']
        if interp is not None:
            lines.append("Interpretation (class: {:s})".format(interp['class']))
            lines.append("--------------")
            for line in interp['lines']:
                lines.append("  " + line)
            lines.append("")

        ### Run information ###

        routing = rep['routing']
        lines.append("Solution: {:s} ({:s})".format("geocentric" if routing['geocentric'] else \
            "heliocentric, for the normal pipeline", routing['reason']))
        if routing['flag'] is not None:
            lines.append("Flag: {:s}".format(routing['flag']))
        if rep['flag'] is not None:
            lines.append("Flag: {:s}".format(rep['flag']))
        if rep['unbound_fraction_first'] is not None:
            text = "MC runs unbound: {:.0f}% at the first observed point".format( \
                100*rep['unbound_fraction_first'])
            if rep['unbound_fraction'] is not None:
                text += ", {:.0f}% at the entry interface".format(100*rep['unbound_fraction'])

            # A solution of an older version has only the fitted state there, without the lower bound
            if rep['unbound_fraction_upper'] is None:
                lines.append(text)
            else:
                text += " under the lower speed bound, {:.0f}% under the upper bound".format( \
                    100*rep['unbound_fraction_upper'])
                lines.append(text)
                lines.append("The routing is decided under the lower bound of the speed at the entry " \
                    "interface (no drag above the first observed point), and a class or a flag which the " \
                    "upper bound (K held at the first observed point) decides otherwise is undetermined.")
        lines.append("")

        lines.append(measurementTypeText(traj.meastype).rstrip("\n"))
        lines.append("")
        lines.append("Uncertainties type:")
        if rep['mc_runs'] > 0:
            lines.append(" Monte Carlo, {:d} of {:d} runs, the measurements resampled with the noise of " \
                "each station along and across the motion; the number after +/- is the 1 sigma spread " \
                "and the brackets the {:d}% confidence interval of the runs".format(rep['mc_runs'], \
                rep['mc_runs_requested'], unc.ci if unc is not None else 95))
            if rep['density_mc'] is not None:
                lines.append(" Density model: {:d} of {:d} more runs also change the shape of the air " \
                    "density profile ({:.0f}% per 20 km of height), the uncertainty of the density model; " \
                    "their spread is given as 'density model +/-' and their decisions separately, they do " \
                    "not decide the flags".format(rep['density_mc']['n_runs'], \
                    rep['density_mc']['n_requested'], 100*DENSITY_SHAPE_SIGMA))
        else:
            lines.append(" Formal only, no Monte Carlo runs")
        lines.append("")

        jd_ref = self.measurements.jd_ref
        lines.append("Reference JD: {:20.12f} (t = 0 for all relative times in this report)".format(jd_ref))
        lines.append("Time: " + str(jd2Date(jd_ref, dt_obj=True)) + " UTC")
        if any(getattr(obs, 'meteor_refraction_applied', False) for obs in traj.observations):
            lines.append("Measurements raised from a star's refraction to the meteor's at its distance")
        lines.append("")
        lines.append("")

        ### The starting solution, in place of the plane intersections ###

        # The values of a trajectory which was not solved are None
        def _km(value):
            return "None" if value is None else "{:.5f}".format(value/1000.0)

        lines.append("Starting solution (straight line of the normal solver)")
        lines.append("------------------------------------------------------")
        orbit = getattr(traj, 'orbit', None)
        lines.append(" Vinit = {:s} km/s, Vavg = {:s} km/s".format(_km(getattr(traj, 'v_init', None)), \
            _km(getattr(traj, 'v_avg', None))))
        if (orbit is not None) and (getattr(orbit, 'ra', None) is not None):
            lines.append(" Radiant (apparent in ECI, epoch of date): R.A. = {:.5f} deg, Dec = {:+.5f} " \
                "deg".format(np.degrees(orbit.ra), np.degrees(orbit.dec)))
        lines.append(" Begin ht = {:s} km, end ht = {:s} km (MSL)".format( \
            _km(getattr(traj, 'rbeg_ele', None)), _km(getattr(traj, 'rend_ele', None))))
        lines.append(" Stations used: {:d}, by the geocentric fit: {:d}".format(len([obs for obs in \
            traj.observations if not obs.ignore_station]), len(self.measurements.stations)))
        lines.append("")
        lines.append("")

        ### Least squares solution ###

        first = rep['first']
        lines.append("Least squares solution")
        lines.append("----------------------")
        n_points = int(sum([stat['n_points'] for stat in rep['stations']]))
        lines.append("Fit: a path propagated under the gravity of the Earth (J2, J4) and the drag of the " \
            "rotating air, drag model {:s}, {:d} points of {:d} stations".format( \
            DRAG_MODEL_NAMES[rep['drag_model']], n_points, len(rep['stations'])))
        lines.append("State vector at the first observed point (ECI, epoch of date):")
        for axis, j, unit, fmt, unc_fmt in [('X', 0, 'km', "{:13.4f}", "{:.4f}"), ('Y', 1, 'km', "{:13.4f}", \
            "{:.4f}"), ('Z', 2, 'km', "{:13.4f}", "{:.4f}"), ('Vx', 0, 'km/s', "{:13.6f}", "{:.6f}"), \
            ('Vy', 1, 'km/s', "{:13.6f}", "{:.6f}"), ('Vz', 2, 'km/s', "{:13.6f}", "{:.6f}")]:
            key = 'vel_eci' if axis.startswith('V') else 'pos_eci'
            name = 'first_' + ('v' if axis.startswith('V') else '') + axis[-1].lower()
            lines.append(" {:<3s}= {:s} {:s}".format(axis, _value(fmt, first[key][j], unc_fmt, name), unit))
        lines.append("State vector (ECI J2000):  x, y, z = {:.4f}, {:.4f}, {:.4f} km".format( \
            *first['pos_eci_j2000']))
        lines.append("                           vx, vy, vz = {:.6f}, {:.6f}, {:.6f} km/s".format( \
            *first['vel_eci_j2000']))
        lines.append("State vector (ECEF):       x, y, z = {:.4f}, {:.4f}, {:.4f} " \
            "km".format(*first['pos_ecef']))
        lines.append("                           vx, vy, vz = {:.6f}, {:.6f}, {:.6f} km/s".format( \
            *first['vel_ecef']))
        lines.append("")

        cov = self.formal_cov.get('first')
        if cov is not None:
            sig = np.sqrt(np.maximum(np.diag(cov['state']), 0.0))
            lines.append("Formal 1 sigma of the fit, from the residuals:")
            lines.append(" Position = {:.4f} km, velocity = {:.2f} m/s".format(np.linalg.norm(sig[:3]), \
                1000*np.linalg.norm(sig[3:])))
            lines.append("")
            lines.append("State vector covariance matrix (X, Y, Z, Vx, Vy, Vz; km, km/s, formal):")
            for row in cov['state']:
                lines.append(", ".join(["{:+.6e}".format(x) for x in row]))
            lines.append("")

        # Timing offsets of the stations
        prior = "held" if not self.fit_offsets else "fitted with a Gaussian prior per station"
        lines.append("Timing offsets (added to the input times, {:s}):".format(prior))
        for stat in rep['stations']:
            text = "{:>14s}: {:+.6f}".format(stat['station_id'], stat['offset'])
            if (stat is not rep['stations'][0]) and (stat['offset_sigma'] is not None):
                text += " +/- {:.4f}".format(stat['offset_sigma'])
            text += " s ({:s}straight line {:+.6f} s".format("reference " \
                "station, " if stat is rep['stations'][0] \
                else "", stat['straight_offset'])
            if self.fit_offsets and np.isfinite(stat['clock_sigma']):
                text += ", prior sigma {:.3f} s".format(stat['clock_sigma'])
            lines.append(text + ")")
        lines.append("")

        ### Reference point, radiant and orbit at the first observed point ###

        lines += self.epochLines(rep, 'first', "Reference point on the trajectory (the first observed " \
            "point, epoch of the state vector, radiant and orbit):", _value, _formal)

        cov = self.formal_cov.get('first')
        if cov is not None:
            lines.append("Orbit covariance matrix (formal):")
            lines.append("             a (km)   ,       e      ,    i (deg)   ,   node (deg) ,   peri " \
                "(deg) ,    f (deg)")
            for elem_name, row in zip(["a   ", "e   ", "i   ", "node", "peri", "f   "], cov['elements']):
                lines.append(", ".join([elem_name] + ["{:+.6e}".format(x) for x in row]))
            lines.append("")

        ### The entry interface, the survival test and the previous apogee ###

        extrap = rep['extrapolation']
        uncertain = rep['extrapolation_uncertain']
        title = "Entry interface ({:.0f} km), extrapolated back from the first observed point:".format( \
            ENTRY_INTERFACE_HT)
        if rep['entry'] is None:
            lines.append(title)
            lines.append("  Not available: the fitted path {:s}".format("does not reach it" \
                if rep['entry_status'] == 'not reached' else "diverged on the way back"))
            lines.append("")
        else:
            extra = []
            if extrap is not None:
                extra.append(("  Extrapolation: {:.1f} s, {:.0f} km of path, the drag took off {:.0f} m/s " \
                    "on the " \
                    + "way").format(extrap['duration'], extrap['length'], 1000*extrap['drag_dv']))
            if uncertain:
                extra.append("  UNCERTAIN: " + "; ".join(uncertain))
            deficit = speedDeficit(self.nominal['entry'])
            extra.append("  Escape speed = {:.4f} km/s, the speed is {:.4f} km/s ({:.2f}%) {:s} it".format( \
                deficit['escape'], abs(deficit['below']), 100*abs(deficit['fraction']), "below" \
                if deficit['below'] > 0 else "above"))
            lower, upper = self.nominal.get('entry_lower'), entryBoundState(self.nominal, 'upper')
            if rep['entry_bound'] == 'lower':
                extra.append("  Nominal: the lower bound of the speed, without the drag above the first " \
                    "observed point, as the K of a natural meteoroid grows as it loses mass")
                extra.append("  Upper bound, K held at the first observed point: speed {:.4f} km/s, apogee " \
                    "{:s}; its difference is given as the systematic uncertainty".format(upper['speed'], \
                    "unbound" if upper['apogee_ht'] is None else "{:,.0f} km".format(upper['apogee_ht'])))
            elif lower is not None:
                extra.append("  Lower bound, without the drag above the first observed point: speed {:.4f} " \
                    "km/s, apogee {:s}{:s}".format(lower['speed'], "unbound" if lower['apogee_ht'] is None \
                    else "{:,.0f} km".format(lower['apogee_ht']), " (also used for the path back)" \
                    if lowerBoundUsed(self.nominal) else ""))
            lines += self.epochLines(rep, 'entry', title, _value, _formal, extra=extra)

        lines += self.survivalLines(rep)

        title = "Previous apogee, extrapolated back with the drag and the tides of the Moon and the Sun:"
        if rep['apogee'] is not None:
            extra = ["  UNCERTAIN, as the orbit at the entry interface"] if uncertain else []
            lines += self.epochLines(rep, 'apogee', title, _value, _formal, extra=extra)
        else:
            lines.append(title)
            if not rep['propagated_back']:
                lines.append("  Not computed: the object did not survive its previous perigee passage and " \
                    "nothing could have changed its orbit within the last revolution")
            else:
                lines.append("  Not available")
            lines.append("")

        ### Drag model, in place of the Jacchia fit ###

        lines.append("Drag model: {:s} (dv/dt = -K*rho*v^2)".format(DRAG_MODEL_NAMES[rep['drag_model']]))
        lines.append(" BIC: " + ", ".join(["{:s} {:.1f}".format(DRAG_MODEL_NAMES[name], bic) \
            for name, bic in rep['bic'].items()]))
        for i, coeff in enumerate(rep['coeffs']):
            lines.append(" {:<20s} = {:s} m^2/kg".format(COEFF_LABELS[rep['drag_model']][i], \
                _value("{:.4e}", coeff, "{:.4e}", 'coeff_{:d}'.format(i))))
        if rep['t_switch'] is not None:
            lines.append(" Change of K at {:.2f} s after the reference JD".format(rep['t_switch']))
        lines.append(" Above the observed part K is held at its value at the first observed point")
        lines.append("")

        ### Residuals, in place of the timing residuals ###

        res = self.fit.losResiduals(self.fit.params, weighted=False).reshape(-1, 2)
        res = np.degrees(res)*3600
        lines.append("Residuals of the lines of sight (along and across the apparent motion):")
        lines.append("  RMS along  = {:.2f} arcsec (takes up the timing errors)".format(np.sqrt(np.mean( \
            res[:, 0]**2))))
        lines.append("  RMS across = {:.2f} arcsec".format(np.sqrt(np.mean(res[:, 1]**2))))
        lines.append("  RMS total  = {:.2f} arcsec, {:d} points".format(np.sqrt(np.mean(np.sum(res**2, \
            axis=1))), \
            len(res)))
        lines.append("")
        lines.append("")

        ### Begin, end and lowest points ###

        for title, epoch in [("Begin point on the trajectory:", 'first'), ("End point on the trajectory:", \
            'last'), ("Lowest point on the trajectory:", 'lowest')]:
            state = rep[epoch]
            if state is None:
                continue
            lines.append(title)
            lines.append("  Time     = {:s} UTC".format(state['utc']))
            lines.append("  Lat (+N) = {:s} deg".format(_value("{:>11.6f}", state['lat'], "{:6.4f}", \
                epoch + '_lat')))
            lines.append("  Lon (+E) = {:s} deg".format(_value("{:>11.6f}", state['lon'], "{:6.4f}", \
                epoch + '_lon')))
            lines.append("  Ht MSL   = {:s} km".format(_value("{:>11.4f}", state['ht_msl'], "{:6.4f}", \
                epoch + '_ht_msl')))
            lines.append("  Ht WGS84 = {:s} km".format(_value("{:>11.4f}", state['ht'], "{:6.4f}", \
                epoch + '_ht')))
            lines.append("  Speed    = {:s} km/s".format(_value("{:>11.5f}", state['speed'], "{:.5f}", \
                epoch + '_speed')))
            lines.append("")

        ### Capture and the Moon ###

        capture = rep['capture']
        if capture is not None:
            lines += self.captureLines(capture)

        if rep['encounter'] is not None:
            lines += self.encounterLines(rep['encounter'], rep['encounter_mc'])
            lines.append("")
        else:
            reason = ""
            entry = entryBoundState(self.nominal, analysisBound(self.nominal))
            if (entry is not None) and (not entry['bound']):
                reason = " (unbound at the entry interface)"
            elif not entryReliable(self.nominal):
                reason = " (the state at the entry interface cannot be used, see the extrapolation)"
            if not rep['propagated_back']:
                reason = " (the object did not survive its previous perigee passage; the closest approach " \
                    "of the last revolution is in the survival test)"
            lines.append("Close encounters with the Moon: not searched in the nominal solution" + reason)

            # The runs which survived their own previous perigee passage were searched
            encounter_mc = rep['encounter_mc']
            if encounter_mc is not None:
                lines.append("CLOSE ENCOUNTER: not searched in the nominal solution (MC {:.0f}%)".format( \
                    100*encounter_mc['close_fraction']))
                if encounter_mc['intersects_fraction'] > 0:
                    lines.append("INTERSECTS THE MOON: not searched in the nominal solution (MC " \
                        "{:.0f}%)".format(100*encounter_mc['intersects_fraction']))
                dist = encounter_mc['min_distance']
                lines.append("    MC: closest approach {:.0f} km (16-84%: {:.0f} - {:.0f} km), {:d} of " \
                    "{:d} runs searched".format(dist[1], dist[0], dist[2], encounter_mc.get('n_searched', \
                    encounter_mc['n_runs']), encounter_mc['n_runs']))
            lines.append("")

        ### Monte Carlo ###

        lines.append("Monte Carlo runs: {:d} of {:d} succeeded".format(rep['mc_runs'], \
            rep['mc_runs_requested']))
        if rep['mc_runs'] > 0:
            lines.append("  Unbound: {:.0f}% at the first observed point, {:.0f}% at the entry " \
                "interface".format( \
                100*rep['unbound_fraction_first'], 100*rep['unbound_fraction']))
            if rep['survival_mc'] is not None and rep['survival_mc']['survived_fraction'] is not None:
                lines.append("  Survived the previous perigee passage: {:.0f}% of {:d} runs".format( \
                    100*rep['survival_mc']['survived_fraction'], rep['survival_mc']['n_runs']))
            if (interp is not None) and (interp['class_fractions'] is not None):
                lines.append("  Classes: " + ", ".join(["{:s} {:.0f}%".format(name, 100*frac) for name, frac \
                    in interp['class_fractions'].items() if frac > 0]))
            lines += self.densityLines(rep)
            if rep['drag_model'] in ABLATION_SHAPES:
                lines.append("  Every other run changes K along the track in the other shape (log-linear " \
                    "or linear)")
        lines.append("")

        ### Stations ###

        if rep['rejected_stations']:
            lines.append("Rejected stations (large residuals): " + ", ".join(rep['rejected_stations']))
        if rep['excluded_stations']:
            lines.append("Excluded stations: " + ", ".join(rep['excluded_stations']))
        points = self.pointTable()
        lines.append("Stations")
        lines.append("--------")
        lines.append("            ID,   Status, Lon +E (deg), Lat +N (deg),  Ht (m), Points, Beg Ht (km), " \
            "End Ht (km), RMS along (asec), RMS across (asec), RMS total (asec), Noise along (asec), Noise " \
            "across (asec), Offset (s), +/- Offset (s), Prior (s)")
        stations = {stat['station_id']: stat for stat in rep['stations']}
        for pts in points:
            stat = stations.get(pts['station_id'])
            used = pts['used'] if np.any(pts['used']) else np.ones(len(pts['used']), dtype=bool)
            info = ["{:>14s}".format(pts['station_id']), "{:>8s}".format(pts['status']), \
                "{:>12.6f}".format(pts['lon']), "{:>12.6f}".format(pts['lat']), \
                "{:>7.2f}".format(pts['ele']), \
                "{:>6d}".format(int(np.count_nonzero(pts['used']))), \
                "{:>11.3f}".format(np.max(pts['ht_model'][used])), \
                "{:>11.3f}".format(np.min(pts['ht_model'][used]))]
            if stat is not None:
                info += ["{:>16.2f}".format(stat['rms_along']), "{:>17.2f}".format(stat['rms_across']), \
                    "{:>16.2f}".format(stat['rms']), "{:>18.2f}".format(stat['noise_along']), \
                    "{:>19.2f}".format(stat['noise_across']), "{:>+10.4f}".format(stat['offset']), \
                    "{:>14s}".format("None" if stat['offset_sigma'] is None else "{:.4f}".format( \
                    stat['offset_sigma'])), "{:>9s}".format("{:.3f}".format(stat['clock_sigma']) \
                    if np.isfinite(stat['clock_sigma']) and self.fit_offsets else "None")]
            else:
                info += ["{:>16s}".format("None")]*5 + ["{:>10s}".format("None"), "{:>14s}".format("None"), \
                    "{:>9s}".format("None")]
            lines.append(", ".join(info))
        lines.append("")

        ### Points ###

        lines.append("Points")
        lines.append("------")
        lines.append(" No,     Station ID,  Ignore,  Time (s),                   JD, RA obs (deg), Dec obs " \
            "(deg), RA model (deg), Dec model (deg), Azim obs (deg), Alt obs (deg), Azim model (deg), Alt " \
            "model (deg),      X (km),      Y (km),      Z (km), Latitude (deg), Longitude (deg), Height " \
            "WGS84 (km), Range (km), Length (km), Lag (km), Speed (km/s), Res along (asec), Res across " \
            "(asec), Res total (asec)")
        for pts in points:
            for i in range(len(pts['time'])):
                info = ["{:3d}".format(i), "{:>14s}".format(pts['station_id']), \
                    "{:>7d}".format(0 if pts['used'][i] else 1), "{:9.6f}".format(pts['time'][i]), \
                    "{:20.12f}".format(pts['jd'][i]), "{:12.5f}".format(pts['ra_obs'][i]), \
                    "{:+13.5f}".format(pts['dec_obs'][i]), "{:14.5f}".format(pts['ra_model'][i]), \
                    "{:+15.5f}".format(pts['dec_model'][i]), "{:14.5f}".format(pts['azim_obs'][i]), \
                    "{:13.5f}".format(pts['elev_obs'][i]), "{:16.5f}".format(pts['azim_model'][i]), \
                    "{:15.5f}".format(pts['elev_model'][i])]
                info += ["{:11.4f}".format(x) for x in pts['model_pos'][i]]
                info += ["{:14.6f}".format(pts['lat_model'][i]), "{:+15.6f}".format(pts['lon_model'][i]), \
                    "{:17.4f}".format(pts['ht_model'][i]), "{:10.4f}".format(pts['range'][i]), \
                    "{:11.4f}".format(pts['length_obs'][i]), "{:8.4f}".format(pts['lag'][i]), \
                    "{:12.5f}".format(pts['speed'][i]), "{:16.2f}".format(pts['res_along'][i]), \
                    "{:17.2f}".format(pts['res_across'][i]), "{:16.2f}".format(pts['res'][i])]
                lines.append(", ".join(info))
        lines.append("")

        ### Notes ###

        lines.append("Notes")
        lines.append("-----")
        lines.append("- This is the geocentric solution. The straight-line (heliocentric) report of the " \
            "same event is not changed.")
        lines.append("- The main result is the state at the first observed point. The entry interface and " \
            "the previous apogee are extrapolated back from it, with K held at its value there.")
        lines.append("- The orbits are osculating geocentric elements in the equatorial frame of date; the " \
            "heights of the perigee and the apogee are above the WGS84 ellipsoid, a negative perigee " \
            "height is inside the Earth.")
        lines.append("- The survival test propagates the path back from the entry interface through the " \
            "previous perigee passage, which a real object must have come out of (above {:.0f} km).".format( \
            SURVIVAL_MIN_HT))
        lines.append("- Points that were not used in the fit have '1' in the 'Ignore' column. The times " \
            "have the timing offsets applied to them.")
        lines.append("- 'Length' is the measured position along the fitted path from the first observed " \
            "point, from the residual along the motion, and 'Lag' is how far it falls behind the speed at " \
            "the first observed point.")
        lines.append("- The residuals are split along the apparent motion (which takes up the timing " \
            "errors) and across it.")
        lines.append("- Right ascensions and declinations are in the epoch of date, NOT J2000.")
        lines.append("")
        lines.append("")
        lines.append(reportFooter(getattr(self, 'solved_time', None)).rstrip("\n"))

        return "\n".join(lines) + "\n"



    def densityLines(self, rep):
        """ The lines of the report on the Monte Carlo runs of the density model, which also change the shape
            of the air density profile: the spreads of the key quantities and the fractions of the runs, next
            to those of the runs of the measurements.

        Arguments:
            rep: [dict] The values, from reportDict().

        Return:
            [list] Lines of the report.
        """

        density = rep['density_mc']
        if density is None:
            return []

        sensitivity = (rep['interpretation'] or {}).get('density')
        lines = ["  With the density-model uncertainty ({:d} of {:d} runs, the density profile shape " \
            "changes by e*(h - h_mid)/20 km, e ~ N(0, {:.2f}), not used for the decisions):".format( \
            density['n_runs'], density['n_requested'], DENSITY_SHAPE_SIGMA)]

        # Compared on the seeds for which both runs succeeded, which an older version did not save
        matched = sensitivity.get('measurements') if sensitivity is not None else None
        if matched is not None:
            lines.append("    Compared with the measurement runs of the same {:d} seeds".format( \
                sensitivity['n_runs']))
            lines.append("    Unbound: {:.0f}% at the first observed point, {:.0f}% at the entry interface " \
                "(measurements alone: {:.0f}%, {:.0f}%)".format( \
                100*(1 - sensitivity['bound_fraction_first']), \
                100*(1 - sensitivity['bound_fraction_entry']), 100*(1 - matched['bound_fraction_first']), \
                100*(1 - matched['bound_fraction_entry'])))
        elif density['unbound_fraction'] is not None:
            lines.append("    Unbound: {:.0f}% at the first observed point, {:.0f}% at the entry " \
                "interface".format(100*density['unbound_fraction_first'], 100*density['unbound_fraction']))

        if sensitivity is not None:
            for quantity in sensitivity['quantities']:
                values = ["None" if sigma is None else "{:,.4g}".format(quantity['scale']*sigma) \
                    for sigma in [quantity['sigma_density'], quantity['sigma']]]
                lines.append("    Spread of the {:s}: {:s} {:s} (measurements alone: {:s})".format( \
                    quantity['label'], values[0], quantity['unit'], values[1]))
            lines.append("    Classes: " + ", ".join(["{:s} {:.0f}%".format(name, 100*frac) for name, frac \
                in sensitivity['class_fractions'].items() if frac > 0]))

        return lines



    def diagnosisLines(self, diagnosis):
        """ The lines of the report which say why the class or the flags are undetermined.

        Arguments:
            diagnosis: [dict] The diagnosis, from uncertaintyDiagnosis().

        Return:
            [list] Lines of the report.
        """

        lines = ["  Why undetermined:"]
        lines.append("    MC runs split: " + ", ".join(["{:s} {:.0f}%".format(name, 100*frac) \
            for name, frac in diagnosis['split']]))
        for i, driver in enumerate(diagnosis['drivers'][:3]):
            lines.append("    {:d}. {:s}".format(i + 1, driver['text']))
        if diagnosis['tradeoffs']:
            lines.append("    Fit trade-offs: " + ", ".join(diagnosis['tradeoffs']))
        limits = diagnosis['limitations']
        conv_text = "unknown" if limits['conv_angle'] is None else "{:.1f} deg".format(limits['conv_angle'])
        text = "    Data: {:d} stations, convergence angle {:s}, {:.2f} s, {:d} points, {:.0f} arcsec " \
            "across".format(limits['n_stations'], conv_text, limits['duration'], limits['n_points'], \
            limits['rms_across'])
        if limits['limits']:
            text += " (limits: " + ", ".join([t for _, t, _ in limits['limits']]) + ")"
        lines.append(text)
        if diagnosis['resolve']:
            lines.append("    Would be decided by: " + "; or ".join(diagnosis['resolve']))

        return lines



    def epochLines(self, rep, epoch, title, _value, _formal, extra=None):
        """ The block of the report of one epoch: the time and the location, the apparent radiants and the
            osculating orbit, with their uncertainties.

        Arguments:
            rep: [dict] The values, from reportDict().
            epoch: [str] 'first', 'entry' or 'apogee'.
            title: [str] The title of the block.
            _value: [function] Formats a value with its Monte Carlo uncertainty.
            _formal: [function] Formats the formal uncertainty.

        Keyword arguments:
            extra: [list] Lines after the title. None by default.

        Return:
            [list] Lines of the report.
        """

        state = rep[epoch]
        lines = [title]
        if extra:
            lines += extra

        lines.append("  Time: {:s} UTC (JD {:20.12f}, t = {:.6f} s from the reference " \
            "JD)".format(state['utc'], \
            state['jd'], 86400*(state['jd'] - self.measurements.jd_ref)))
        lines.append("  Lat      = {:s} deg{:s}".format(_value("{:>11.6f}", state['lat'], "{:6.4f}", \
            epoch + '_lat'), _formal(epoch, 'lat', "{:.4f}")))
        lines.append("  Lon      = {:s} deg{:s}".format(_value("{:>11.6f}", state['lon'], "{:6.4f}", \
            epoch + '_lon'), _formal(epoch, 'lon', "{:.4f}")))
        lines.append("  Ht MSL   = {:s} km".format(_value("{:>11.4f}", state['ht_msl'], "{:6.4f}", \
            epoch + '_ht_msl')))
        lines.append("  Ht WGS84 = {:s} km{:s}".format(_value("{:>11.4f}", state['ht'], "{:6.4f}", \
            epoch + '_ht'), \
            _formal(epoch, 'ht', "{:.4f}")))
        lines.append("")

        for suffix, frame in [('', "apparent in ECI which includes Earth's rotation, epoch of date"), \
            ('_ground', "apparent ground-fixed, epoch of date")]:
            lines.append("Radiant ({:s}):".format(frame))
            for key, label, unit, fmt, unc_fmt in RADIANT_LINES:
                name = key + suffix
                lines.append("  {:s}= {:s} {:s}{:s}".format(label, _value(fmt, state[name], unc_fmt, \
                    epoch + '_' + name), unit, _formal(epoch, name, unc_fmt)))

        lines.append("Orbit (geocentric osculating elements, equatorial frame of date):")
        for key, label, unit, fmt, unc_fmt in ORBIT_LINES:
            if state.get(key) is None:
                lines.append("  {:s}= {:>12s} {:s}".format(label, "None", unit))
                continue
            lines.append("  {:s}= {:s} {:s}{:s}".format(label, _value(fmt, state[key], unc_fmt, \
                epoch + '_' + key), \
                unit, _formal(epoch, key, unc_fmt)).rstrip())
        lines.append("  Class  = {:s}".format(apogeeClass(self.nominal[epoch])))
        lines.append("")

        return lines



    def survivalLines(self, rep):
        """ The block of the report on the survival test of the previous perigee passage.

        Arguments:
            rep: [dict] The values, from reportDict().

        Return:
            [list] Lines of the report.
        """

        survival, survival_mc = rep['survival'], rep['survival_mc']
        lines = ["Previous perigee passage (survival test, the passage must stay above {:.0f} km):".format( \
            SURVIVAL_MIN_HT)]

        if survival is None:

            # Every bound state is tested, except by the older versions which did not have the test
            reason = "no bound state at the entry interface"
            entry = entryBoundState(self.nominal, analysisBound(self.nominal))
            if not self.find_survival:
                reason = "switched off"
            elif (entry is not None) and entry['bound']:
                reason = "the solution is of an older version of the solver without the test"
            lines.append("  Not done: {:s}".format(reason))
            lines.append("")
            return lines

        reasons = {'atmosphere': "when the path went back into the air", 'perigee': "past the previous " \
            "perigee", \
            'left_hill': "when the object left 3 Earth Hill radii (it arrived from outside)", \
            'moon': "at the surface of the Moon", 'limit': "at the time limit"}
        lines.append("  Propagated back {:.2f} days, stopped {:s}".format(survival['span_days'], \
            reasons[survival['end_reason']]))
        if survival.get('bound') == 'lower':
            lines.append("  From the lower bound of the speed at {:.0f} km (no drag above the first " \
                "observed point), as the fitted state did not survive".format(ENTRY_INTERFACE_HT))

        if survival['min_ht'] is not None:
            text = "  Lowest height of the passage = {:,.1f} km".format(survival['min_ht'])
            if (survival_mc is not None) and (survival_mc['min_ht'] is not None):
                text += " (MC 16-84%: {:,.1f} to {:,.1f} km)".format(survival_mc['min_ht'][0], \
                    survival_mc['min_ht'][2])
            lines.append(text)
            lines.append("  {:.2f} days before the entry, {:s}".format(survival['days_before_entry'], \
                "SURVIVED" if survival['survived'] else "DID NOT SURVIVE"))
            lines.append("  Change of the perigee distance over the last revolution (tides, oblateness) = " \
                "{:,.1f} km".format(survival['perigee_change']))

        if (survival_mc is not None) and (survival_mc['survived_fraction'] is not None):
            lines.append("  MC runs which survive: {:.0f}% of {:d}".format( \
                100*survival_mc['survived_fraction'], survival_mc['n_runs']))

        lines.append("  Farthest distance on the way back = {:,.0f} km".format(survival['apogee_dist']))
        lines.append("  Closest approach to the Moon = {:,.0f} km = {:.3f} lunar Hill radii, {:.2f} days " \
            "before the entry{:s}".format(survival['moon_distance'], survival['moon_lunar_hill'], \
            survival['moon_days'], \
            " (CLOSE)" if survival['lunar_close'] else ""))
        lines.append("")

        return lines



    def captureLines(self, capture):
        """ The block of the report on the capture criterion of Granvik et al. (2012).

        Arguments:
            capture: [dict] The criterion, from captureCriteria(), with the backward path.

        Return:
            [list] Lines of the report.
        """

        lines = ["Capture by the Earth (criterion of Granvik et al. 2012: E < 0 within 3 Hill radii)"]
        energy_text = "    Geocentric Keplerian energy E = {:.4f} km^2/s^2 at the entry interface".format( \
            capture['energy_entry'])
        if capture['energy_apogee'] is not None:
            energy_text += ", {:.4f} km^2/s^2 at the previous apogee".format(capture['energy_apogee'])
        lines.append(energy_text)
        if capture['apogee_distance'] is not None:
            lines.append("    Apogee distance = {:.0f} km = {:.4f} Earth Hill radii (R_H = {:.0f} " \
                "km)".format( \
                capture['apogee_distance'], capture['apogee_hill'], HILL_RADIUS_EARTH))
            lines.append("    Within 1 R_H: {:s}, within 3 R_H: {:s}".format( \
                "yes" if capture['within_1_hill'] else "no", "yes" if capture['within_3_hill'] else "no"))
        lines.append("    Criterion met: {:s}".format("yes" if capture['met'] else "no"))
        if capture['mc_fraction'] is not None:
            lines.append("    MC runs which meet the criterion: {:.0f}%".format(100*capture['mc_fraction']))

        # The path back from the entry, which tells a capture from an object which has long orbited the Earth
        backward = capture.get('backward')
        if backward is None:
            lines.append("    The path back from the entry was not propagated, so a capture cannot be told " \
                "from an object which has long orbited the Earth")
        else:
            lines.append("    Path back from the entry: {:.2f} days, stopped " \
                "{:s}".format(backward['span_days'], \
                BACKWARD_END_REASONS[backward['end_reason']]))
            text = "    Unbound or beyond 3 R_H earlier: {:s}".format("yes" if backward['earlier_unbound'] \
                else "no")
            if backward['earlier_unbound_days'] is not None:
                text += ", {:.2f} days before the entry".format(backward['earlier_unbound_days'])
            if backward['mc_fraction'] is not None:
                searched = "" if backward.get('n_searched') is None else ", {:d} searched".format( \
                    backward['n_searched'])
                text += " (MC {:.0f}% of all runs{:s})".format(100*backward['mc_fraction'], searched)
            lines.append(text)
            if capture['met'] and (backward['flag'] is None):
                lines.append("    The nominal path and the Monte Carlo runs disagree, so no flag is given")
        lines.append("")

        return lines



    def encounterLines(self, encounter, encounter_mc):
        """ The block of the report on the close encounters with the Moon, with a one-line tag.

        Arguments:
            encounter: [dict] The nominal closest approach, from moonEncounter().
            encounter_mc: [dict] The statistics of the Monte Carlo runs, from encounterStatistics(), or None.

        Return:
            [list] Lines of the report.
        """

        end_reasons = {'left_hill': "until the object went beyond {:.0f} Earth Hill radii".format( \
            ENCOUNTER_FAR_HILL), \
            'atmosphere': "until the path went below {:.0f} km at an earlier perigee".format( \
                SURVIVAL_MIN_HT), \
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
            lines.append("CLOSE ENCOUNTER: Moon, {:.3f} lunar Hill radii, {:.2f} days before entry (the " \
                "last one, of {:d}){:s}".format(encounter['min_lunar_hill'], encounter['days_before_entry'], \
                encounter.get('n_close', 1), mc_close))
        else:
            lines.append("CLOSE ENCOUNTER: none, closest approach to the Moon {:.2f} lunar Hill radii{:s}" \
                .format(encounter['min_lunar_hill'], mc_close))

        # The path of the bound which reaches the surface of the Moon, which need not be the reported one
        mc_intersects_any = (encounter_mc is not None) and (encounter_mc['intersects_fraction'] > 0)
        if encounter['intersects'] or mc_intersects_any:
            hit_radii, hit_bound = encounter['min_lunar_radii'], encounter.get('bound')
            if encounter.get('closest_lunar_hill') is not None:
                hit_radii = encounter['closest_lunar_hill']*LUNAR_HILL_RADIUS/MOON_RADIUS

            # The closest approach of the whole path of the bound which hits the Moon
            for bound, evidence in encounter.get('by_bound', {}).items():
                if evidence['intersects'] and (evidence.get('closest_lunar_hill') is not None):
                    hit_radii = evidence['closest_lunar_hill']*LUNAR_HILL_RADIUS/MOON_RADIUS
                    hit_bound = bound
                    break
            lines.append("INTERSECTS THE MOON: {:s}, {:.3f} lunar radii{:s}{:s}".format( \
                "yes" if encounter['intersects'] else "no", hit_radii, "" if hit_bound is None \
                else ", from the {:s} bound".format(hit_bound), mc_intersects))

        lines.append(("    {:s}: {:.0f} km = {:.2f} lunar radii = {:.3f} lunar Hill radii (R_H = {:.0f} " \
            + "km)").format("Last close encounter" if encounter['close'] \
            else "Closest approach to the Moon", encounter['min_distance'], encounter['min_lunar_radii'], \
            encounter['min_lunar_hill'], LUNAR_HILL_RADIUS))
        lines.append("    At {:s} UTC, {:.3f} days before entry, speed relative to the Moon {:.3f} km/s" \
            .format(jd2Date(encounter['jd'], dt_obj=True).strftime("%Y-%m-%d %H:%M:%S"), \
            encounter['days_before_entry'], \
            encounter['rel_speed']))
        if 'closest_lunar_hill' in encounter:
            lines.append("    Closest approach of the whole path: {:.3f} lunar Hill radii, {:.2f} days " \
                "before entry".format(encounter['closest_lunar_hill'], \
                encounter['closest_days_before_entry']))
        if encounter.get('passages'):
            lines.append("    Passed through the upper air at earlier perigees (days before entry, lowest " \
                "height): " + ", ".join(["{:.2f} d at {:.0f} km".format(days, ht) for days, ht \
                in encounter['passages']]))

        # The two bounds of the speed at the entry interface
        bounds = encounter.get('bounds', {})
        if len(bounds) > 1:
            for name, text in [('upper', "fitted state (upper bound of the speed, K held above the first " \
                "observed point)"), ('lower', "lower bound of the speed (no drag above the first observed " \
                "point)")]:
                hill, days, close, reason = bounds[name]
                lines.append("    From the {:s}: {:s} {:.3f} lunar Hill radii, {:.2f} days before entry, " \
                    "stopped {:s}".format(text, "last close encounter" if close else "closest approach", \
                    hill, days, reason))
            lines.append("    Reported: the one from the {:s} bound".format(encounter['bound']))

        if encounter_mc is not None:
            dist = encounter_mc['min_distance']
            lines.append("    MC: closest approach {:.0f} km (16-84%: {:.0f} - {:.0f} km), {:d} of " \
                "{:d} runs searched (the others did not survive their previous perigee passage)".format( \
                dist[1], dist[0], dist[2], encounter_mc.get('n_searched', encounter_mc['n_runs']), \
                encounter_mc['n_runs']))
            if encounter_mc['coherent_days'] is not None:
                lines.append(("    MC: the runs stay within 1 lunar Hill radius of the nominal path for " \
                    + "{:.2f} days before entry (median, 16th percentile {:.2f} days)").format( \
                    *encounter_mc['coherent_days']))

        return lines



    def savePlots(self, dir_path, file_prefix):
        """ Save the plots of the solution: the residuals along and across the motion of each station, the
            lag and the speed, the ground track as the straight-line solver makes them, and the speed against
            the height with the escape speed and the orbit with the path back through the previous perigee.

        Arguments:
            dir_path: [str] Output directory.
            file_prefix: [str] Beginning of the file names.

        Return:
            [list] Paths of the saved plots.
        """

        import matplotlib.pyplot as plt

        mkdirP(dir_path)
        paths = []
        title = "GEOCENTRIC solution, {:s} UTC".format(jd2Date(self.measurements.jd_ref, \
            dt_obj=True).strftime("%Y-%m-%d %H:%M:%S"))

        points = self.pointTable()

        # The stations sorted by the height of their first point, coloured as in the straight-line plots
        points = sorted(points, key=lambda pts: -np.max(pts['ht_model']))
        colors, alpha = stationColors(len(points))

        def _save(fig, name):
            path = os.path.join(dir_path, "{:s}_geocentric_{:s}.png".format(file_prefix, name))
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            paths.append(path)

        t_first = (self.nominal['first']['jd'] - self.measurements.jd_ref)*86400.0
        pos0, vel0, _, _ = self.fit.unpack(self.fit.params)
        prop = self.fit.propagator(self.fit.params)

        # The last observed point, which a solution of an older version may not have
        if self.nominal.get('last') is not None:
            t_last = (self.nominal['last']['jd'] - self.measurements.jd_ref)*86400.0
        else:
            t_last = self.observedTimeRange()[1]
        model_t = np.linspace(t_first, t_last, 300)
        model_pos, model_vel = prop.statesAtTimes(pos0, vel0, self.fit.t_ref, model_t)
        model_speed = np.linalg.norm(model_vel, axis=1)
        model_len = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(model_pos, axis=0), axis=1))])
        model_lag = model_len - self.nominal['first']['speed']*(model_t - t_first)

        # Residuals along and across the motion
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
        for pts, color in zip(points, colors):
            for ax, key in zip(axes, ['res_along', 'res_across']):
                ax.scatter(pts['time'][pts['used']], pts[key][pts['used']], s=6, color=color, alpha=alpha, \
                    label=pts['station_id'])
                ignored = ~pts['used']
                if np.any(ignored):
                    ax.scatter(pts['time'][ignored], pts[key][ignored], s=10, facecolors='none', \
                        edgecolors=color, alpha=alpha)
        axes[0].set_ylabel("Along the motion (arcsec)")
        axes[1].set_ylabel("Across the motion (arcsec)")
        axes[1].set_xlabel("Time (s)")
        axes[0].set_title(title + "\nResiduals of the lines of sight (open: not used)")
        axes[0].legend(fontsize=7, ncol=2)
        for ax in axes:
            ax.grid(alpha=0.3)
        _save(fig, "all_angular_residuals")

        # Lag behind the speed at the first observed point
        fig, ax = plt.subplots(figsize=(7, 6))
        for pts, color in zip(points, colors):
            ax.scatter(1000*pts['lag'][pts['used']], pts['time'][pts['used']], s=6, color=color, \
                alpha=alpha, \
                label=pts['station_id'])
        ax.plot(1000*model_lag, model_t, color='k', lw=1, label="Fit")
        ax.invert_yaxis()
        ax.set_xlabel("Lag (m)")
        ax.set_ylabel("Time (s)")
        ax.set_title(title + "\nLag behind the speed at the first observed point")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        _save(fig, "lags_all")

        # Speed between the measured points against the fitted speed
        fig, ax = plt.subplots(figsize=(7, 6))
        for pts, color in zip(points, colors):
            used = pts['used']
            if np.count_nonzero(used) < 2:
                continue
            t_used = pts['time'][used]
            speeds = np.diff(pts['length_obs'][used])/np.diff(t_used)
            ax.scatter(speeds, t_used[1:], s=6, color=color, alpha=alpha, label=pts['station_id'])
        ax.plot(model_speed, model_t, color='k', lw=1, label="Fit")
        ax.invert_yaxis()
        ax.set_xlim(0.8*np.min(model_speed), 1.1*np.max(model_speed))
        ax.set_xlabel("Speed (km/s, inertial)")
        ax.set_ylabel("Time (s)")
        ax.set_title(title + "\nSpeeds between the measured points")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        _save(fig, "velocities")

        # Ground track of the observed part and of the extrapolation from the entry interface
        fig = plt.figure(figsize=(8, 7))
        track_t = model_t
        entry_upper = entryBoundState(self.nominal, 'upper')
        if entry_upper is not None:
            t_entry = (entry_upper['jd'] - self.measurements.jd_ref)*86400.0
            track_t = np.linspace(t_entry, t_last, 400)
        track_pos, _ = prop.statesAtTimes(pos0, vel0, self.fit.t_ref, track_t)
        track_geo = np.array([cartesian2Geo(self.measurements.jd_ref + t/86400.0, *(1000.0*pos))[:2] \
            for t, pos in zip(track_t, track_pos)])
        obs_geo = np.array([cartesian2Geo(self.measurements.jd_ref + t/86400.0, *(1000.0*pos))[:2] \
            for t, pos in zip(model_t, model_pos)])
        stat_lat = np.radians([pts['lat'] for pts in points])
        stat_lon = np.radians([pts['lon'] for pts in points])
        ground = GroundMap(np.concatenate([track_geo[:, 0], stat_lat]), np.concatenate([track_geo[:, 1], \
            stat_lon]), border_size=50, color_scheme='light')
        ground.plot(track_geo[:, 0], track_geo[:, 1], color='0.5', linestyle='--', \
            label="From {:.0f} km".format(ENTRY_INTERFACE_HT))
        ground.plot(obs_geo[:, 0], obs_geo[:, 1], color='r', label="Observed")
        for pts, color, lat, lon in zip(points, colors, stat_lat, stat_lon):
            ground.scatter([lat], [lon], s=20, color=color, label=pts['station_id'])
        plt.legend(fontsize=7, loc='upper left')
        plt.title(title + "\nGround track")
        _save(fig, "ground_track")

        # Speed against the height, with the escape speed and the Monte Carlo speeds at the entry interface
        fig, ax = plt.subplots(figsize=(7, 6))
        ht_t = model_t
        if entry_upper is not None:
            ht_t = np.linspace(t_entry, t_last, 500)
        ht_pos, ht_vel = prop.statesAtTimes(pos0, vel0, self.fit.t_ref, ht_t)
        ht = np.atleast_1d(geodeticHeight(ht_pos))
        observed = ht_t >= t_first
        ax.plot(np.linalg.norm(ht_vel, axis=1)[~observed], ht[~observed], color='0.5', linestyle='--', \
            label="Extrapolated (K held)")
        ax.plot(np.linalg.norm(ht_vel, axis=1)[observed], ht[observed], color='k', label="Fit, observed part")
        ax.plot(np.sqrt(2*GM_EARTH/np.linalg.norm(ht_pos, axis=1)), ht, color='C3', label="Escape speed")
        entry_speeds = [res['entry']['speed'] for res in self.mc_results if res['entry'] is not None]
        if entry_speeds:
            ax.scatter(entry_speeds, np.full(len(entry_speeds), ENTRY_INTERFACE_HT), s=8, color='C0', \
                alpha=0.5, label="MC runs at {:.0f} km ({:s} speed bound)".format(ENTRY_INTERFACE_HT, \
                getattr(self, 'entry_bound', 'upper')))
        ax.set_xlabel("Speed (km/s, inertial)")
        ax.set_ylabel("Height (km)")
        ax.set_title(title + "\nSpeed against height")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
        _save(fig, "speed_height")

        # The orbit in its plane, with the path back through the previous perigee passage
        survival = self.survival
        if (survival is not None) and ('track' in survival):

            # The state at the start of the path back, from the bound of the speed it is from
            entry = {'pos': survival['track'][1][0], 'vel': survival['track'][2][0]}
            normal = np.cross(entry['pos'], entry['vel'])
            normal /= np.linalg.norm(normal)
            ex = entry['pos']/np.linalg.norm(entry['pos'])
            ey = np.cross(normal, ex)
            path = survival['track'][1]

            # The osculating orbit at the end of the path back, through its perigee
            pos_end, vel_end = survival['track'][1][-1], survival['track'][2][-1]
            h_vect = np.cross(pos_end, vel_end)
            e_vect = np.cross(vel_end, h_vect)/GM_EARTH - pos_end/np.linalg.norm(pos_end)
            ecc = np.linalg.norm(e_vect)
            semi_latus = np.dot(h_vect, h_vect)/GM_EARTH
            e_dir = e_vect/ecc
            q_dir = np.cross(h_vect/np.linalg.norm(h_vect), e_dir)
            limit = np.arccos(-1.0/ecc) - 0.01 if ecc >= 1 else np.pi
            anomaly = np.linspace(-limit, limit, 800)
            radius = semi_latus/(1 + ecc*np.cos(anomaly))
            conic = radius[:, None]*(np.cos(anomaly)[:, None]*e_dir + np.sin(anomaly)[:, None]*q_dir)
            fig, axes = plt.subplots(1, 2, figsize=(13, 6))
            for ax, zoom in zip(axes, [False, True]):
                ax.add_patch(plt.Circle((0, 0), R_MEAN_EARTH, color='C0', alpha=0.3))
                ax.add_patch(plt.Circle((0, 0), R_MEAN_EARTH + SURVIVAL_MIN_HT, fill=False, color='C0', \
                    lw=0.5))
                ax.plot(conic.dot(ex), conic.dot(ey), color='C3', lw=0.8, linestyle='--', \
                    label="Osculating orbit of the previous passage")
                ax.plot(path.dot(ex), path.dot(ey), color='k', lw=1, label="Path back from {:.0f} " \
                    "km".format( \
                    ENTRY_INTERFACE_HT))
                ax.scatter([np.linalg.norm(entry['pos'])], [0.0], color='r', s=15, zorder=3, label="Entry")
                if not zoom:
                    angle = np.linspace(0, 2*np.pi, 400)
                    if survival['apogee_dist'] > 0.5*MOON_DISTANCE:
                        ax.plot(MOON_DISTANCE*np.cos(angle), MOON_DISTANCE*np.sin(angle), color='0.6', \
                            lw=0.5, \
                            linestyle=':', label="Distance of the Moon")
                    ax.set_title(title + "\nPath back in the plane of the orbit at {:.0f} km".format( \
                        ENTRY_INTERFACE_HT))
                else:
                    lim = 3*R_MEAN_EARTH
                    ax.set_xlim(-lim, lim)
                    ax.set_ylim(-lim, lim)
                    ax.set_title("Near the Earth (circle: {:.0f} km), previous perigee {:s}".format( \
                        SURVIVAL_MIN_HT, "{:,.0f} km".format(survival['min_ht']) if survival['min_ht'] \
                        is not None else "not reached"))
                ax.set_aspect('equal')
                ax.set_xlabel("km")
                ax.set_ylabel("km")
                ax.legend(fontsize=7)
            _save(fig, "orbit")

        return paths



    def saveReport(self, dir_path, file_prefix, plots=True):
        """ Write the report as text, this object as a pickle, from which the report can be made again, and
            the plots.

        Arguments:
            dir_path: [str] Output directory.
            file_prefix: [str] Beginning of the file names, e.g. the time of the event as YYYYMMDD_hhmmss.

        Keyword arguments:
            plots: [bool] Save the plots. True by default.

        Return:
            (report_path, pickle_path): [str] Paths of the written files.
        """

        mkdirP(dir_path)

        report_path = os.path.join(dir_path, file_prefix + "_geocentric_report.txt")
        with open(report_path, 'w') as f:
            f.write(self.reportText())

        pickle_name = file_prefix + "_geocentric_trajectory.pickle"
        savePickle(self, dir_path, pickle_name)

        if plots:
            self.savePlots(dir_path, file_prefix)

        return report_path, os.path.join(dir_path, pickle_name)



def loadStraightLineSolution(paths):
    """ Load the straight-line solution of an object from a trajectory pickle, or solve it from ECSV files.

    Arguments:
        paths: [list] One trajectory pickle, or two or more ECSV files.

    Return:
        [Trajectory object] The solved straight-line trajectory, or None if the fit failed.
    """

    if (len(paths) == 1) and paths[0].endswith('.pickle'):
        dir_path, file_name = os.path.split(os.path.abspath(paths[0]))
        return loadPickle(dir_path, file_name)

    if all([path.lower().endswith('.ecsv') for path in paths]) and (len(paths) >= 2):
        jdt_ref, meteor_list = loadECSVs(paths)

        # Keep the straight-line solver's diagnostics for a failed fit
        dir_path = os.path.dirname(os.path.abspath(paths[0]))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            traj = solveTrajectoryGeneric(jdt_ref, meteor_list, dir_path, monte_carlo=False, \
                show_plots=False, save_results=False, verbose=True)

        if traj is None:
            sys.stderr.write(output.getvalue())

        return traj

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

    arg_parser.add_argument('--densityruns', metavar='DENSITY_RUNS', type=int, default=None, \
        help="Number of the Monte Carlo runs of the density model, which also change the shape of the air density profile and are reported separately. {:d} by default.".format(MC_RUNS_DENSITY))

    arg_parser.add_argument('--nodensitymc', action='store_true', \
        help="Do not make the Monte Carlo runs of the density model.")

    arg_parser.add_argument('-c', '--cores', metavar='CORES', type=int, default=1, \
        help="Number of processes of the Monte Carlo runs. 1 by default.")

    arg_parser.add_argument('--noapogee', action='store_true', \
        help="Do not propagate back to the previous apogee.")

    arg_parser.add_argument('--encounterdays', metavar='DAYS', type=float, default=ENCOUNTER_DAYS, \
        help="Time to propagate back to search for close encounters with the Moon (days), twice that if none was found by then. The search also stops when the object goes beyond {:.0f} Earth Hill radii. {:.0f} days by default.".format(ENCOUNTER_FAR_HILL, ENCOUNTER_DAYS))

    arg_parser.add_argument('--noencounters', action='store_true', \
        help="Do not search for close encounters with the Moon.")

    arg_parser.add_argument('--nosurvival', action='store_true', \
        help="Do not do the survival test of the previous perigee passage, and always propagate back to the previous apogee and the close encounters.")

    arg_parser.add_argument('--noplots', action='store_true', \
        help="Do not save the plots.")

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
    if traj is None:
        arg_parser.exit(1, "The initial straight-line fit failed. Cannot fit the geocentric trajectory.\n")

    # Solve the geocentric trajectory
    geo_traj = geocentric.GeocentricTrajectory(traj, mc_runs=cml_args.mcruns, cores=cml_args.cores, \
        find_apogee=(not cml_args.noapogee), exclude_stations=cml_args.exclude, \
        drag_models=cml_args.dragmodels, clock_sigma=cml_args.clocksigma, \
        fit_offsets=(not cml_args.holdclocks), find_encounters=(not cml_args.noencounters), \
        encounter_days=cml_args.encounterdays, find_survival=(not cml_args.nosurvival), \
        density_shape_mc=(not cml_args.nodensitymc), mc_runs_density=cml_args.densityruns).run()

    # Write the report next to the input
    output_dir = cml_args.output
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(cml_args.input_paths[0]))

    file_prefix = jd2Date(geo_traj.measurements.jd_ref, dt_obj=True).strftime("%Y%m%d_%H%M%S")
    report_path, pickle_path = geo_traj.saveReport(output_dir, file_prefix, plots=(not cml_args.noplots))

    print(geo_traj.reportText())
    print("Report written to:", report_path)
    print("Pickle written to:", pickle_path)
