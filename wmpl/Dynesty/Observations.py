""" Load the light curve and the lag of a meteor for the MetSim nested sampling. """

from __future__ import print_function, division, absolute_import

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile

import numpy as np
import scipy
from scipy.optimize import minimize

from wmpl.Dynesty.Cameras import CAMERA_DATA, CameraFileError, readCameraFile, matchCamera, \
    medianFrameRate
from wmpl.Dynesty.Likelihood import integrateLuminosity, leadingFragmentDescent
from wmpl.Dynesty.Priors import DEFAULT_FIT_DATA
from wmpl.Dynesty.Wake import WAKE_N_PROFILES, WAKE_NOISE, WakeError, WakeProfile, findWakeFiles, \
    loadWakeProfiles, wakeFilesHash
from wmpl.MetSim.GUI import LightCurveContainer, SimulationResults, loadConstants, loadUSGInputFile
from wmpl.MetSim.MetSimErosion import Constants, runSimulation, zenithAngleAtSimulationBegin, \
    atmDensityDescription, constantsToInertial, Fragment
from wmpl.Utils.Math import meanAngle, mergeClosePoints, movingAverage
from wmpl.Utils.Physics import calcMass, earthRotationSpeed, lightCurveHeights, trapezoid
from wmpl.Utils.AtmosphereDensity import fitAtmPoly, getAtmDensityTable, atmDensityTableInfo, \
    ATM_TABLE_HT_MIN, ATM_TABLE_HT_MAX
from wmpl.Utils.Pickling import loadPickle


# Intensity of a zero magnitude meteor in the USG light curves (W/sr), see MetSim.GUI.loadUSGInputFile
USG_ZERO_MAG_INTENSITY = 248.0

# Energy of a kiloton of TNT (J)
KT_TNT = 4.185e12

# Points over which the USG light curve is smoothed to find the fireball, and its faint beginning and end
USG_SMOOTHING_POINTS = 9
USG_SMOOTHING_POINTS_ENDS = 31

# Lowest noise floor of a USG light curve, relative to its peak
USG_MIN_NOISE_FLOOR = 0.001

# Lowest height and speed simulated for USG fireballs (m and m/s), as their end is not measured
USG_H_KILL = 1000.0
USG_V_KILL = 3000.0

# Noise of the lag if there are too few points to compute it (m)
DEFAULT_NOISE_LAG = 40.0

# Smallest number of points from which the noise of the lag is computed
MIN_POINTS_NOISE_LAG = 10


class NoLightCurveError(ValueError):
    """ The trajectory has no light curve which can be used. """



class NoLagError(ValueError):
    """ All points of the lag are ignored in the trajectory. """



def meteorAbsMagnitudeToApparent(abs_mag, distance):
    """ Calculate apparent magnitude from absolute magnitude and distance.

    Either a single set of values can be given (i.e. every argument is a float number), or all arguments 
    must be numpy arrays.
        
    Arguments:
        abs_mag: [float or ndarray] Absolute magnitude of the meteor.
        distance: [float or ndarray] Distance to the meteor (meters).

    Return:
        apparent_mag: [float or ndarray] Apparent magnitude.

    """
    
    return 5*np.log10(distance/100000) + abs_mag



def _prep_unique_sorted(x, y):
    o = np.argsort(x)
    x = np.asarray(x)[o]
    y = np.asarray(y)[o]
    _, ui = np.unique(x, return_index=True)
    return x[ui], y[ui]



def buildGlobalTimeAxis(
    data,
    height_key="height",
    time_key="time",
    station_key="flag_station",
    length_key="length",     # optional in data
    lag_key="lag",           # optional in data
    v_init=None,             # if given, recompute lag = length - v_init*time
    min_overlap_pts=8,
    offset_tol=2e-3,
    mag_key=None,):
    """ Align station clocks to the station that starts at the highest altitude.

    If length exists, also align length and re-zero it at the same global start.
    If v_init is provided and length exists, recompute lag from (length,time).

    Arguments:
        data: [dict] Dictionary containing the observation data (height, time, station, etc.).

    Keyword arguments:
        height_key: [str] Key for height data. "height" by default.
        time_key: [str] Key for time data. "time" by default.
        station_key: [str] Key for station identifiers. "flag_station" by default.
        length_key: [str] Key for length data. "length" by default.
        lag_key: [str] Key for lag data. "lag" by default.
        v_init: [float] Initial velocity. If provided, lag is recomputed. None by default.
        min_overlap_pts: [int] Minimum number of overlapping points required for alignment. 8 by default.
        offset_tol: [float] Offset tolerance for time alignment. 2e-3 by default.
        mag_key: [str] Key for magnitude data. Of the points with the same time, the ones with a magnitude are
            kept before the ones without (NaN). None by default, in which case any of them may be kept.

    Return:
        out: [dict] Updated data dictionary with aligned time (and optionally length/lag).
        did_align: [bool] True if alignment was performed.

    """
    out = {k: np.asarray(v) for k, v in data.items()}
    h = out[height_key].astype(float)
    t = out[time_key].astype(float)
    s = out[station_key]

    stations = np.unique(s)
    if stations.size <= 1:
        # sort by time + set t0 at first finite
        idx = np.argsort(t)
        out = {k: np.asarray(v)[idx] for k, v in out.items()}
        return out, False

    # Reference station = highest max height
    maxh = {st: np.nanmax(h[s == st]) for st in stations}
    ref = max(maxh, key=maxh.get)

    # ref t(h)
    href, tref = _prep_unique_sorted(h[s == ref], t[s == ref])
    href_min, href_max = np.nanmin(href), np.nanmax(href)
    def ref_of_h(hq): return np.interp(hq, href, tref)

    # need alignment?
    need_align = False
    for st in stations:
        if st == ref:
            continue
        hs, ts = _prep_unique_sorted(h[s == st], t[s == st])
        h_lo = max(href_min, np.nanmin(hs))
        h_hi = min(href_max, np.nanmax(hs))
        if h_hi <= h_lo:
            continue
        h_match = hs[(hs >= h_lo) & (hs <= h_hi)]
        if h_match.size < min_overlap_pts:
            continue
        dt = ref_of_h(h_match) - np.interp(h_match, hs, ts)
        if np.abs(np.nanmedian(dt)) > offset_tol:
            need_align = True
            break

    # Align time (and optionally length/lag)
    if need_align:
        t_new = t.copy()

        # If we have length, we will align it too
        has_length = (length_key in out)
        L_new = out[length_key].astype(float).copy() if has_length else None

        for st in stations:
            if st == ref:
                continue
            ms = (s == st)
            hs, ts = _prep_unique_sorted(h[ms], t[ms])

            h_lo = max(href_min, np.nanmin(hs))
            h_hi = min(href_max, np.nanmax(hs))
            if h_hi <= h_lo:
                continue

            h_match = hs[(hs >= h_lo) & (hs <= h_hi)]
            if h_match.size < min_overlap_pts:
                h_match = np.array([h_lo, h_hi], dtype=float)

            # time offset
            offset_t = np.nanmedian(ref_of_h(h_match) - np.interp(h_match, hs, ts))
            t_new[ms] = t[ms] + offset_t

            # length offset (match length(h) on overlap)
            if has_length:
                href2, Lref = _prep_unique_sorted(h[s == ref], out[length_key][s == ref])
                def Lref_of_h(hq): return np.interp(hq, href2, Lref)

                hs2, Ls = _prep_unique_sorted(h[ms], out[length_key][ms])
                offset_L = np.nanmedian(Lref_of_h(h_match) - np.interp(h_match, hs2, Ls))
                L_new[ms] = out[length_key][ms] + offset_L

        out[time_key] = t_new
        if has_length:
            out[length_key] = L_new

        # Global start = reference station top point (highest height)
        ref_mask = (s == ref)
        idx_ref_top = np.nanargmax(h[ref_mask])

        t0 = out[time_key][ref_mask][idx_ref_top]
        out[time_key] = out[time_key] - t0

        if has_length:
            L0 = out[length_key][ref_mask][idx_ref_top]
            out[length_key] = out[length_key] - L0

        # Recompute lag consistently if possible
        if has_length and (v_init is not None):
            out[lag_key] = out[length_key] - (float(v_init)*out[time_key])
        elif lag_key in out:
            # at least re-zero lag at the same global start
            lag0 = out[lag_key][ref_mask][idx_ref_top]
            out[lag_key] = out[lag_key] - lag0

    # Finally sort by time (required for integration)
    idx = np.argsort(out[time_key])

    # Put the points without a magnitude after the others with the same time, so they are the duplicates
    if (mag_key is not None) and (mag_key in out) and np.any(np.isnan(out[mag_key].astype(float))):
        idx = np.lexsort((np.isnan(out[mag_key].astype(float)), out[time_key]))
    out = {k: np.asarray(v)[idx] for k, v in out.items()}

    # Drop duplicate times
    tt = out[time_key]
    _, keep = np.unique(tt, return_index=True)
    keep = np.sort(keep)
    out = {k: np.asarray(v)[keep] for k, v in out.items()}

    return out, need_align



def loadLightCurveFile(lc_file, P_0m):
    """ Load the light curve from a CSV file of the MetSim GUI, with the time (s), the height (km) and the
        absolute magnitude of every station.

    Arguments:
        lc_file: [str] Path to the CSV file.
        P_0m: [float] Power of a zero-magnitude meteor (W).

    Return:
        lum_data, fps_stations: [tuple of dict] Light curve of all stations, and the frames per second of
            every station.
    """

    if not os.path.isfile(lc_file):
        raise NoLightCurveError("The light curve file {:s} was not found".format(lc_file))

    try:
        light_curves = LightCurveContainer(*os.path.split(os.path.abspath(lc_file)))
    except ValueError as e:
        raise NoLightCurveError("The light curve file {:s} could not be read: {}".format(lc_file, e))

    if len(set(light_curves.sites)) < len(light_curves.sites):
        raise NoLightCurveError("The light curve file {:s} has the same station more than once".format( \
            lc_file))

    lum_data_stations = []
    fps_stations = {}
    for station in light_curves.sites:

        time_data, height_data = light_curves.time_data[station], light_curves.height_data[station]
        mag_data = light_curves.abs_mag_data[station]

        # Take only the points with all values
        good = np.isfinite(time_data) & np.isfinite(height_data) & np.isfinite(mag_data)
        time_data, height_data, mag_data = time_data[good], height_data[good], mag_data[good]

        # The clock of a station cannot be compared with the others from its beginning and end only
        if len(np.unique(time_data)) < 3:
            print("  {:s} is not used, it has less than 3 points".format(station))
            continue

        fps_stations[station] = float(medianFrameRate(time_data, np.zeros(len(time_data))))

        lum_data_stations.append({
            'height': height_data,
            'absolute_magnitudes': mag_data,
            'luminosity': P_0m*10**(-0.4*mag_data),
            'time': time_data,
            'flag_station': np.array([station]*len(time_data)),
            'apparent_magnitudes': np.full(len(time_data), np.nan)})

    if not fps_stations:
        raise NoLightCurveError("The light curve file {:s} has no station with at least 3 points".format( \
            lc_file))

    # The clocks are aligned to the station which begins the highest
    ref_data = max(lum_data_stations, key=lambda station_data: np.max(station_data['height']))
    for station_data in lum_data_stations:
        if np.max(station_data['height']) <= np.min(ref_data['height']):
            print("WARNING: {:s} has no heights in common with {:s}, so its times are used as they are".format( \
                station_data['flag_station'][0], ref_data['flag_station'][0]))

    lum_data = {key: np.concatenate([station_data[key] for station_data in lum_data_stations]) \
        for key in lum_data_stations[0]}

    return lum_data, fps_stations



def stationFrameRates(stations, fps_stations):
    """ Take the frame rates of the stations which have points, and the one of the main station.

    Arguments:
        stations: [ndarray] Station of every point.
        fps_stations: [dict] Frames per second of the stations, NaN if they are not known.

    Return:
        fps_stations, fps_main: [tuple] Frames per second of the stations with points (dictionary), and of the
            station with the most points (float), NaN if there are no points.
    """

    names, n_points = np.unique(stations, return_counts=True)
    if len(names) == 0:
        return {}, np.nan

    return {str(name): fps_stations[name] for name in names}, fps_stations[names[np.argmax(n_points)]]



def pointsFrameRates(points_list, frame_rates=None):
    """ Choose the frame rates of the stations. The rates which are not given are computed from the times
        between the points, which is only correct if the meteor was measured on every frame.

    Arguments:
        points_list: [list of VisiblePoints objects] Points of the light curves and of the lengths.

    Keyword arguments:
        frame_rates: [dict] Given frames per second of the stations, by the key() of their points. None by
            default.

    Return:
        [dict] Frames per second of all stations, by the key() of their points. NaN if a station has only one
            time.
    """

    keys = set([points.key() for points in points_list])

    frame_rates = dict(frame_rates or {})
    for key, fps in frame_rates.items():
        if key not in keys:
            raise ValueError("There are no points of the station {} for its frame rate".format(key))
        if not (np.isfinite(fps) and (fps > 0)):
            raise ValueError("The frame rate of the station {} is not above zero".format(key))

    n_times = {}
    for points in points_list:

        times = np.array(points.time_data, dtype=float)
        times = times[np.isfinite(times)]

        # Take the light curve or the lengths, whichever has more points
        if (points.key() not in frame_rates) or (len(times) > n_times.get(points.key(), np.inf)):
            frame_rates[points.key()] = float(medianFrameRate(times, np.zeros(len(times))))
            n_times[points.key()] = len(times)

    return frame_rates



def fireballAboveNoise(luminosity, noise_floor):
    """ Find the part of a light curve where the fireball is above the noise. All points between its beginning
        and end are taken, so that faint parts between the flares are kept.

    Arguments:
        luminosity: [ndarray] Observed luminosity (W), sorted by time.
        noise_floor: [float] Standard deviation of the luminosity without the fireball (W).

    Return:
        [ndarray] True for the points of the fireball. All are True if no point is above the noise.
    """

    # Average the neighbouring points, and repeat the first and the last one at the edges
    smoothLuminosity = lambda n_points: movingAverage(np.pad(luminosity, n_points//2, mode='edge'), \
        n=n_points)

    # Find where the smoothed light is clearly visible, so that single noisy points are not taken
    significant = np.flatnonzero(smoothLuminosity(USG_SMOOTHING_POINTS) > 3*noise_floor)
    if len(significant) == 0:
        return np.ones(len(luminosity), dtype=bool)

    # Extend the clearly visible part to where the light drops to the noise floor, and average more points so
    #   that the end does not depend on a few noisy ones
    n_points = min(USG_SMOOTHING_POINTS_ENDS, max(USG_SMOOTHING_POINTS, 2*(len(luminosity)//20) + 1))
    smooth = smoothLuminosity(n_points)
    first, last = significant[0], significant[-1]
    while (first > 0) and (smooth[first - 1] > noise_floor):
        first -= 1
    while (last < len(luminosity) - 1) and (smooth[last + 1] > noise_floor):
        last += 1

    fireball = np.zeros(len(luminosity), dtype=bool)
    fireball[first:last + 1] = True

    return fireball



class ObservationData:
    """ Class to load the observation data and create an object.

    Arguments:
        obs_file_path: [str or list] Path to the observation file(s) (pickle or json).

    Keyword arguments:
        use_all_cameras: [bool] Flag to use all cameras. False by default.
        lag_noise_prior: [float] Prior estimate for lag noise (in meters). 40 by default.
        lum_noise_prior: [float] Prior estimate for luminosity noise (in mag). 2.5 by default.
        fps_prior: [float] Prior override for FPS. np.nan by default.
        P_0m_prior: [float] Prior override for P_0m (power of zero magnitude, in Watts). np.nan by default.
        pick_position: [float] Position of the picks in the frames, 0 for the leading edge of the meteor,
            0.5 for its centre and 1 for the trailing edge. 0 by default.
        prior_file_path: [str] Path to a prior file. Empty string by default.
        camera_file: [str] Path to a camera file, which chooses the stations and has priority over
            use_all_cameras, fps_prior and P_0m_prior. Only used for pickle files. Empty string by default.
        lc_file: [str] Path to a CSV file with the light curve, which is used in place of the one in the
            pickle file. Empty string by default.
        usg_input: [bool] The file is a USG/CNEOS input file of the MetSim GUI. False by default.
        wake_dir: [str] Path to the folder with the wake profiles measured with mirfit. Only used for pickle
            files. Empty string by default.
        n_wakes: [int] Number of fitted wake profiles, 0 for all. WAKE_N_PROFILES by default.

    """
    def __init__(self, obs_file_path, use_all_cameras=False, lag_noise_prior=40, lum_noise_prior=2.5, 
                 fps_prior=np.nan, P_0m_prior=np.nan, pick_position=0, prior_file_path="", camera_file="",
                 lc_file="", usg_input=False, wake_dir="", n_wakes=WAKE_N_PROFILES):
        self.noise_lag = lag_noise_prior
        self.noise_lum = lum_noise_prior
        self.file_name = obs_file_path

        # check obs_file_path is a list if so take the first element
        if isinstance(obs_file_path, list):
            obs_file_path = obs_file_path[0]

        # check if the file is a json file
        if usg_input:
            self.loadUSGData(obs_file_path, P_0m_prior)
        elif obs_file_path.endswith('.pickle'):
            self.loadPickleData(use_all_cameras,pick_position,prior_file_path, fps_prior, P_0m_prior, \
                camera_file, lc_file)
            if wake_dir:
                self.loadWake(wake_dir, n_wakes)
        elif obs_file_path.endswith('.json'):
            if camera_file:
                print("The camera file is only used for pickle files, not for:", obs_file_path)
            if lc_file:
                print("The light curve file is only used for pickle files, not for:", obs_file_path)
            if wake_dir:
                print("The wake profiles are only used for pickle files, not for:", obs_file_path)
            self.loadJSONData(use_all_cameras)
        else:
            # file type not supported
            raise ValueError("File type not supported, only .json and .pickle files are supported")



    @classmethod
    def fromPoints(cls, lum_points, lag_points, const, height_ref, height_window=None, pick_position=0.5, \
        frame_rates=None, file_name=""):
        """ Make the observations from points which are already chosen, e.g. the ones shown in the MetSim GUI.
            All points are taken as they are, so no stations are chosen, the clocks of the stations are not
            aligned and faint points are not removed. The settings of the simulation are taken from the
            constants.

        Arguments:
            lum_points: [list of VisiblePoints objects] Points with magnitudes, one object per station.
            lag_points: [list of VisiblePoints objects] Points with lengths, one object per station.
            const: [Constants object] Constants of the manual fit relative to the ground, with v_rotation.
            height_ref: [float] Height at which the lengths are zero, i.e. of the state vector (m).

        Keyword arguments:
            height_window: [tuple of float] Lowest and highest height of the used points (m). None by default,
                which uses all points.
            pick_position: [float] Where the meteor was picked in the frames, 0 for the leading edge, 0.5 for
                the middle and 1 for the trailing edge. 0.5 by default.
            frame_rates: [dict] Frames per second of the stations, by the key() of their points. None by
                default. The rates which are not given are computed from the times between the points, which
                is only correct if the meteor was measured on every frame.
            file_name: [str] Path to the file of the trajectory. Empty string by default.

        Return:
            obs: [ObservationData object] Observations, ready for the likelihood. The frame rates which are
                used are in its frame_rates, as pairs of the key and the rate.
        """

        obs = cls.__new__(cls)
        obs.file_name = file_name
        obs.height_window = None if height_window is None else tuple([float(height) for height in \
            height_window])

        # Name the stations which are in several files by the file too
        keys = set([points.key() for points in list(lum_points) + list(lag_points)])
        names = {}
        for source, station_id, number in keys:
            names[(source, station_id, number)] = station_id
            if len([key for key in keys if key[1] == station_id]) > 1:
                names[(source, station_id, number)] = "{:s} ({:s} {:d})".format(station_id, source, number)

        # Compute the missing frame rates from all points, also the ones outside of the height window
        frame_rates = pointsFrameRates(list(lum_points) + list(lag_points), frame_rates=frame_rates)
        obs.frame_rates = [(key, float(frame_rates[key])) for key in sorted(keys)]


        def _combine(points_list, value_name):

            columns = [[], [], [], []]
            for points in points_list:

                time_data, height, values = [np.array(getattr(points, name), dtype=float) for name in \
                    ('time_data', 'height_data', value_name)]

                # Some light curve files have no times, but the lengths are compared by the time
                used = np.isfinite(height) & np.isfinite(values)
                if value_name == 'len_data':
                    used &= np.isfinite(time_data)
                if height_window is not None:
                    used &= (height >= height_window[0]) & (height <= height_window[1])

                station_names = np.array([names[points.key()]]*len(height), dtype=str)
                for column, data in zip(columns, (time_data, height, values, station_names)):
                    column.append(data[used])

            if not points_list:
                return np.array([]), np.array([]), np.array([]), np.array([], dtype=str)

            return tuple([np.concatenate(column) for column in columns])


        ### Settings of the simulation ###

        for name in ('dens_co', 'atm_density_model', 'atm_table_ht', 'atm_table_log10_rho', \
            'atm_density_info', 'dt', 'P_0m', 'disruption_on', 'lum_eff_type', 'h_kill', 'v_kill', \
            'fit_lag_time_offset'):

            setattr(obs, name, copy.deepcopy(getattr(const, name)))

        obs.dens_co = np.array(obs.dens_co)
        obs.v_rotation = getattr(const, 'v_rotation', 0.0)
        obs.m_init = const.m_init

        # Keep the motion of the manual fit in both frames, so that it is simulated exactly
        const_inertial = constantsToInertial(copy.copy(const))
        obs.v_init, obs.zenith_angle = const_inertial.v_init, const_inertial.zenith_angle
        obs.manual_motion = {'inertial': [obs.v_init, obs.zenith_angle], \
            'ground': [const.v_init, const.zenith_angle]}

        # Simulate the fragmentation entries in the order in which the GUI does
        obs.sort_fragmentation = True

        ### ###


        ### Light curve ###

        time_lum, height_lum, magnitudes, stations_lum = _combine(lum_points, 'abs_mag_data')

        # Sort the points by height, by which they are compared with the simulation
        order = np.argsort(-height_lum, kind='stable')
        obs.time_lum, obs.height_lum = time_lum[order], height_lum[order]
        obs.absolute_magnitudes, obs.stations_lum = magnitudes[order], stations_lum[order]
        obs.luminosity = obs.P_0m*10**(-0.4*obs.absolute_magnitudes)
        obs.apparent_magnitudes = np.full(len(order), np.nan)
        obs.pick_position = pick_position

        obs.noise_mag = 0.1
        obs.noise_lum = obs.fitLumScatter() if len(order) else np.nan

        ### ###


        ### Lag ###

        time_lag, height_lag, length, stations_lag = _combine(lag_points, 'len_data')

        order = np.argsort(time_lag, kind='stable')
        obs.time_lag, obs.height_lag = time_lag[order], height_lag[order]
        obs.length, obs.stations_lag = length[order], stations_lag[order]
        obs.height_ref = float(height_ref)

        # Compute the lag with the same velocity as the simulated lag
        obs.lag = obs.length - obs.v_init*obs.time_lag

        # Compute the velocities between the points of every station
        obs.velocities = np.full(len(order), np.nan)
        for station in np.unique(obs.stations_lag):
            indices = np.where(obs.stations_lag == station)[0]
            time_diffs = np.diff(obs.time_lag[indices])
            moved = time_diffs > 0
            obs.velocities[indices[1:][moved]] = np.diff(obs.length[indices])[moved]/time_diffs[moved]

        # Use the usual noise if there are too few points for the curve which is fitted to find it
        obs.noise_lag = obs.fitLagNoise() if len(order) >= MIN_POINTS_NOISE_LAG else np.nan
        if len(order) and (not obs.noise_lag > 0):
            obs.noise_lag = DEFAULT_NOISE_LAG

        ### ###


        # Take the frame rate of every station and of the one with the most points
        fps_stations = {names[key]: fps for key, fps in obs.frame_rates}
        obs.fps_stations_lum, obs.fps_lum = stationFrameRates(obs.stations_lum, fps_stations)
        _, obs.fps_lag = stationFrameRates(obs.stations_lag, fps_stations)
        obs.fps_lum_points = np.array([obs.fps_stations_lum[station] for station in obs.stations_lum])
        obs.noise_vel = obs.noise_lag*np.sqrt(2)*obs.fps_lag

        obs.available_data = tuple([name for name, values in (('lum', obs.luminosity), ('lag', obs.length)) \
            if len(values)])

        return obs



    def saveToJSON(self, filepath="output.json"):
        """Save all attributes of self to a JSON file (numpy arrays converted to lists)."""

        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            if isinstance(obj, list) and obj and isinstance(obj[0], WakeProfile):
                return [profile.toDict() for profile in obj]
            return obj

        data = {k: convert(v) for k, v in self.__dict__.items()}
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        
        print(f"Saved object state to {filepath}")

    def loadWake(self, wake_dir, n_wakes=WAKE_N_PROFILES):
        """ Load the wake profiles, which are placed on the trajectory with the sites they were measured on.

        Arguments:
            wake_dir: [str] Path to the folder with the wid_<site>_<frame>.txt files.

        Keyword arguments:
            n_wakes: [int] Number of fitted profiles, 0 for all. WAKE_N_PROFILES by default.
        """

        # Do nothing if the trajectory could not be loaded
        if not hasattr(self, 'height_lag'):
            return

        file_names = self.file_name if isinstance(self.file_name, list) else [self.file_name]
        for file_name in file_names:

            traj = loadPickle(*os.path.split(file_name))
            self.wake_profiles = loadWakeProfiles(traj, wake_dir, n_profiles=n_wakes)

            if self.wake_profiles:
                break

        else:
            raise WakeError("There are no wid_<site>_<frame>.txt files in {:s} with the sites of the " \
                "trajectory".format(wake_dir))

        self.noise_wake = WAKE_NOISE
        self.available_data = tuple(getattr(self, 'available_data', DEFAULT_FIT_DATA)) + ('wake', )

        # Save the content of the files with the run
        self.wake_files = findWakeFiles(traj, wake_dir)
        files_hash = wakeFilesHash(self.wake_files)

        n_fitted, n_all = sum([profile.fitted for profile in self.wake_profiles]), len(self.wake_profiles)
        n_text = "{:d}".format(n_all) if n_fitted == n_all else "{:d} of {:d}".format(n_fitted, n_all)
        self.wake_settings = "wake with {:s} profiles, {:s}".format(n_text, files_hash[:8])


    def loadUSGData(self, usg_file, P_0m_prior=np.nan):
        """ Load the light curve of a USG/CNEOS input file. The motion of the fireball is not measured, only
            its speed, its direction and the height at the peak brightness.

        Arguments:
            usg_file: [str] Path to the input file.

        Keyword arguments:
            P_0m_prior: [float] Power of a zero-magnitude meteor (W). NaN by default, which takes it from the
                input file.
        """

        print("Loading USG file:", usg_file)

        # Load a copy, as files are written next to the input file
        with tempfile.TemporaryDirectory() as temp_dir:
            shutil.copy(usg_file, temp_dir)
            usg_data, traj = loadUSGInputFile(temp_dir, os.path.basename(usg_file))

        station = traj.observations[0].station_id
        if len(traj.observations) > 1:
            print("Only the {:s} light curve is used, and not: {:s}".format(station, \
                ", ".join([obs.station_id for obs in traj.observations[1:]])))

        self.usg_input = True
        self.available_data = ('lum', )
        self.P_0m = float(usg_data.P_0m_bolo) if np.isnan(P_0m_prior) else P_0m_prior

        # Sort by time, which is zero at the peak, and keep the negative points as they are a part of the noise
        order = np.argsort(traj.observations[0].time_data)
        self.time_lum = np.array(traj.observations[0].time_data, dtype=float)[order]
        self.height_lum = np.array(traj.observations[0].model_ht, dtype=float)[order]
        intensity = np.array(usg_data.usg_intensity_data, dtype=float)[order, 1]
        self.luminosity = self.P_0m*intensity/USG_ZERO_MAG_INTENSITY
        self.absolute_magnitudes = np.full(len(intensity), np.nan)
        positive = intensity > 0
        self.absolute_magnitudes[positive] = -2.5*np.log10(intensity[positive]/USG_ZERO_MAG_INTENSITY)
        self.apparent_magnitudes = np.full(len(intensity), np.nan)
        self.stations_lum = np.array([station]*len(intensity))
        self.lum_files = self.lag_files = [usg_file]
        self.fps_lum = self.fps_lag = float(1.0/np.median(np.diff(self.time_lum)))
        self.peak_height = 1000.0*usg_data.ht

        # Mark the motion as not measured
        self.height_lag = self.height_lum.copy()
        self.time_lag = self.time_lum.copy()
        self.stations_lag = self.stations_lum.copy()
        self.velocities = np.full(len(intensity), np.nan)
        self.lag = np.full(len(intensity), np.nan)
        self.length = None
        self.noise_lag = np.nan
        self.noise_vel = np.nan

        # The speed of the input file is relative to the ground
        self.v_init = float(traj.orbit.v_init)
        self.v_rotation = 0.0

        # Take the noise floor from the beginning or the end, where there is the least light of the fireball
        n_edge = min(max(10, len(intensity)//10), len(intensity)//2)
        edge_noise = [np.std(self.luminosity[:n_edge]), np.std(self.luminosity[-n_edge:])]

        # Skip an edge without any scatter, e.g. filled with zeros
        edge_noise = [noise for noise in edge_noise if noise > 0]
        if not edge_noise:
            print("NOTE: The beginning and the end of the light curve are constant, so the noise is " \
                "set to 1% of the peak.")
            edge_noise = [0.01*np.max(self.luminosity)]

        self.noise_floor = float(min(edge_noise))

        # Add the error of the zero level, which shows as negative light before or after the fireball
        zero_level = min(0.0, np.mean(self.luminosity[:n_edge]), np.mean(self.luminosity[-n_edge:]))
        if abs(zero_level) > 3*self.noise_floor:
            print("WARNING: The light curve goes down to {:.3g} W before or after the fireball, which is " \
                "much more than its noise of {:.3g} W. Its zero level is uncertain, so the noise floor is " \
                "increased.".format(zero_level, self.noise_floor))
        self.noise_floor = float(np.hypot(self.noise_floor, zero_level))

        # Do not trust an unrealistically small scatter, e.g. of a digitized light curve
        self.noise_floor = float(max(self.noise_floor, USG_MIN_NOISE_FLOOR*np.max(self.luminosity)))

        if np.isnan(self.noise_lum):
            self.noise_lum = self.noise_floor
        self.noise_mag = 0.1

        # Only fit the fireball, and use the points around it as an upper limit
        self.lum_fitted = fireballAboveNoise(self.luminosity, self.noise_floor)
        self.lum_upper_limit = 3*self.noise_floor
        print("Noise floor {:.3g} W ({:+.1f} mag), the fireball is above it from {:.2f} s to {:.2f} s, " \
            "{:d} of {:d} points are fitted".format(self.noise_floor, \
            -2.5*np.log10(self.noise_floor/self.P_0m), self.time_lum[self.lum_fitted][0], \
            self.time_lum[self.lum_fitted][-1], np.sum(self.lum_fitted), len(intensity)))
        if np.all(self.lum_fitted):
            print("WARNING: The light curve has no part without the fireball, so the noise floor can be " \
                "wrong. If you know the noise, give it as noise_lum in a prior file.")

        # Compute the luminous efficiency for the total optical energy (Brown et al. 2002)
        optical_energy = float(trapezoid(self.luminosity, x=self.time_lum))
        self.lum_eff_brown = 100*0.1212*(optical_energy/KT_TNT)**0.115
        print("Optical energy {:.3g} kt, luminous efficiency of Brown et al. (2002) {:.2f}%".format( \
            optical_energy/KT_TNT, self.lum_eff_brown))
        self.m_init = 2*optical_energy/(self.lum_eff_brown/100*self.v_init**2)

        # Compute the atmosphere and the zenith angle at the beginning of the simulation
        const = Constants()
        lat_mean, lon_mean = np.radians(usg_data.lat), np.radians(usg_data.lon)
        self.dens_co = fitAtmPoly(lat_mean, lon_mean, 14000, 180000, traj.jdt_ref)
        self.atm_table_ht, self.atm_table_log10_rho = getAtmDensityTable(lat_mean, lon_mean, \
            ATM_TABLE_HT_MIN, ATM_TABLE_HT_MAX, traj.jdt_ref)
        self.atm_density_info = atmDensityTableInfo(lat_mean, lon_mean, traj.jdt_ref, \
            height_max=ATM_TABLE_HT_MAX)
        self.atm_density_model = 'table'
        self.zenith_angle = zenithAngleAtSimulationBegin(const.h_init, self.peak_height, traj.orbit.zc, \
            const.r_earth)
        print(atmDensityDescription(self))

        # Save the content of the file with the run
        with open(usg_file, 'rb') as f:
            self.camera_settings = "USG file with {:d} points, {:s}, P_0m={:g}".format(len(intensity), \
                hashlib.md5(f.read()).hexdigest()[:8], self.P_0m)



    def loadPickleData(self, use_all_cameras=False, pick_position=0, prior_file_path="", fps_prior=np.nan, 
                       P_0m_prior=np.nan, camera_file="", lc_file=""):
        """ Load the pickle file(s) and create a dictionary keyed by each file name.

        Each file's data (e.g., list of station IDs, dens_co, zenith_angle, etc.) goes into a sub-dict.
        
        Keyword arguments:
            use_all_cameras: [bool] Flag to use all cameras (i.e. not filtering for specific types). False by default.
            pick_position: [float] Position of the picks in the frames, 0 for the leading edge of the meteor,
                0.5 for its centre and 1 for the trailing edge. 0 by default.
            prior_file_path: [str] Path to a prior file. Empty string by default.
            fps_prior: [float] Prior override for FPS. np.nan by default.
            P_0m_prior: [float] Prior override for P_0m (power of zero magnitude, in Watts). np.nan by default.
            camera_file: [str] Path to a camera file. Empty string by default.
            lc_file: [str] Path to a CSV file with the light curve. Empty string by default.

        """
        
        print('Loading pickle file(s):', self.file_name)
        
        # Top-level dictionary.
        combined_obs_dict = {}
        const = Constants()
        # check if it is not an array
        if not isinstance(self.file_name, list):
            self.file_name = [self.file_name]     

        # Read the settings of the stations
        cameras = None
        if camera_file:
            cameras = readCameraFile(camera_file)
            self.camera_file = camera_file

        P_0m_stations = {}
        mag_offsets = {}

        obs_dict = []  # accumulates everything from all files   
        # Loop over each pickle file
        for current_file_name in self.file_name:
            traj = loadPickle(*os.path.split(current_file_name))

            # Skip if there's no .orbit attribute
            if not hasattr(traj, 'orbit'):
                print(f"Trajectory data not found in file: {current_file_name}")
                continue

            # self.v_init=traj.orbit.v_init+100
            # self.stations = []

            obs_data_dict = []
            for obs in traj.observations:
                # print('Station:', obs.station_id)

                # check that fps is not nan and P_0m is not nan
                if np.isnan(P_0m_prior) or (cameras is not None):
                    # print('P_0m is not set, consider it as CAMO-narrowfield if 1 and 2 in camera station (i.e. output from .Met file)')
                    # check if the station_id is in the old format from .Met solution normally is CAMO narrow-field
                    if "1" == obs.station_id:
                        obs.station_id = obs.station_id.replace("1", "01T")
                    elif "2" == obs.station_id:
                        obs.station_id = obs.station_id.replace("2", "02T")
                    else:
                        P_0m = 840
                else:
                    P_0m = P_0m_prior

                # check if among obs.station_id there is one of the following 01T or 02T
                if "1T" in obs.station_id or "2T" in obs.station_id:
                    P_0m = 840
                elif "1K" in obs.station_id or "2K" in obs.station_id:
                    P_0m = 840
                elif "1G" in obs.station_id or "2G" in obs.station_id or "1F" in obs.station_id or "2F" in obs.station_id:
                    P_0m = 935
                # else:
                #     print(obs.station_id,'Station unknown\nMake sure the station is either EMCCD or CAMO (i.e. contains in the name 1T, 2T, 1K, 2K, 1G, 2G, 1F, 2F)')
                #     continue

                # Take the zero-magnitude power from the camera file, or from the prior file
                if cameras is not None:
                    camera = matchCamera(obs.station_id, cameras)
                    if (camera is not None) and (camera['P_0m'] is not None):
                        P_0m = camera['P_0m']
                    elif not np.isnan(P_0m_prior):
                        P_0m = P_0m_prior

                P_0m_stations[obs.station_id] = P_0m

                # check if obs.absolute_magnitudes is a 'NoneType' object
                if obs.absolute_magnitudes is None:
                    # create an array with the same length as obs.model_ht and fill it with 15
                    obs.absolute_magnitudes = np.array([15.5]*len(obs.model_ht))

                obs_data_camera = {
                    # make an array that is long as len(obs.model_ht) and has only obs.station_id
                    'flag_station': np.array([obs.station_id]*len(obs.model_ht)),
                    'flag_file': np.array([current_file_name]*len(obs.model_ht)),
                    'height': lightCurveHeights(obs), # m
                    'absolute_magnitudes': np.array(obs.absolute_magnitudes),
                    'luminosity': np.array(P_0m*(10 ** (obs.absolute_magnitudes/(-2.5)))), # const.P_0m)
                    'time': np.array(obs.time_data), # s
                    'ignore_list': np.array(obs.ignore_list),
                    'ignore_station': np.full(len(obs.model_ht), np.all(obs.ignore_list)),
                    'velocities': np.array(obs.velocities), # m/s
                    'lag': np.array(obs.lag), # m
                    'length': np.array(obs.state_vect_dist), # m
                    'time_lag': np.array(obs.time_data), # s
                    'height_lag': np.array(obs.model_ht), # m
                    'apparent_magnitudes': np.array(meteorAbsMagnitudeToApparent(np.array(obs.absolute_magnitudes), np.array(obs.meas_range))) # model_range
                    }
                obs_data_camera['velocities'][0] = obs.v_init
                obs_data_dict.append(obs_data_camera)
            
            obs_dict.extend(obs_data_dict)  # Add this file's data to the big list
            
        # check if obs_dict is empty
        if len(obs_dict) == 0:
            print('No valid station data found')
            return

        # Combine obs1 and obs2
        for key in obs_dict[0].keys():
            combined_obs_dict[key] = np.concatenate([obs[key] for obs in obs_dict])

        sorted_indices = np.argsort(combined_obs_dict['time'])
        for key in obs_dict[0].keys():
            combined_obs_dict[key] = combined_obs_dict[key][sorted_indices]

        # take all the unique values of the flag_station
        unique_stations = np.unique(combined_obs_dict['flag_station'])
        print('Unique stations:', unique_stations)

        # check if 1T 2T 1G 2G 1F 2F 1K 2K are present in unique_stations
        if (cameras is None) and not any(("1T" in station) or 
                ("2T" in station) or 
                ("1G" in station) or 
                ("2G" in station) or 
                ("1F" in station) or 
                ("2F" in station) or 
                ("1K" in station) or 
                ("2K" in station) 
                for station in unique_stations):
            print('Not EMCCD nor CAMO station found! Use all cameras since it is not known which one is best for luminosity or lag')
            use_all_cameras = True

        # Choose the stations from the camera file
        if cameras is not None:
            lum_data, lum_files, lag_data, lag_files, mag_offsets = self.selectCameras(combined_obs_dict, \
                cameras, P_0m_stations, fps_prior, use_light_curve=(not lc_file))

        # check if among the unique_stations there is one of the following 01T or 02T
        elif use_all_cameras==False:

            # check if among unique_stations there is one of the following 01G or 02G or 01F or 02F
            if any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                camera_name_lag = [camera for camera in unique_stations if "1G" in camera or "2G" in camera or "1F" in camera or "2F" in camera]
                lum_data, lum_files = self.extractLumData(combined_obs_dict, camera_name_lag)
                self.P_0m = 935
                self.fps_lum = 32
            elif any(("1K" in station) or ("2K" in station) or ("1T" in station) or ("2T" in station) for station in unique_stations):
                camera_name_lag = [camera for camera in unique_stations if "1K" in camera or "2K" in camera or "1T" in camera or "2T" in camera]
                lum_data, lum_files = self.extractLumData(combined_obs_dict, camera_name_lag)
                self.P_0m = 840
                self.fps_lum = 80
            else:
                # print the unique_stations
                print(unique_stations,'no known camera found')
                return

            # check if among unique_stations there is one of the following 01T or 02T  
            if any(("1T" in station) or ("2T" in station) for station in unique_stations):
                # find the name of the camera that has 1T or 2T
                camera_name_lag = [camera for camera in unique_stations if "1T" in camera or "2T" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 80
            elif any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                # find the name of the camera that has 1G or 2G or 1F or 2F
                camera_name_lag = [camera for camera in unique_stations if "1G" in camera or "2G" in camera or "1F" in camera or "2F" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 32
            elif any(("1K" in station) or ("2K" in station) for station in unique_stations):
                # find the name of the camera that has 1K or 2K
                camera_name_lag = [camera for camera in unique_stations if "1K" in camera or "2K" in camera]
                lag_data, lag_files = self.extractLagData(combined_obs_dict, camera_name_lag)
                self.fps_lag = 80
            else:
                # print the unique_stations
                print(unique_stations,'no known camera found')
                return
            
        else:
            lum_data = combined_obs_dict

            # Leave out the points which are ignored in the trajectory
            used = combined_obs_dict['ignore_list'] == 0
            lag_data = {key: combined_obs_dict[key][used] for key in combined_obs_dict.keys()}
            lum_files = self.file_name
            lag_files = self.file_name

            # if it is a list of files consider a warning
            if len(lag_files) > 1:
                print('WARNING: Multiple files detected. Using all cameras for lag, the recorded data might have different starting time.')

            if any(("1G" in station) or ("2G" in station) or ("1F" in station) or ("2F" in station) for station in unique_stations):
                self.P_0m = 935
                self.fps_lum = 32
                self.fps_lag = 32
            elif any(("1K" in station) or ("2K" in station) or ("1T" in station) or ("2T" in station) for station in unique_stations):
                self.P_0m = 840
                self.fps_lum = 80
                self.fps_lag = 80
            else:
                # print(unique_stations,'no known camera found')
                # return
                if np.isnan(P_0m_prior):
                    print('P_0m is not set, consider it as P_0m=840')
                    self.P_0m = 840
                else:
                    self.P_0m = P_0m_prior
                if np.isnan(fps_prior):
                    # take for each of the station the average time in between the time and time lag with the same flag_station
                    for station in unique_stations:
                        indices = np.where(lum_data['flag_station'] == station)[0]
                        # Assign the average time lag to the station
                        time_diffs = np.diff(lum_data['time'][indices])
                        self.fps_lum = np.round(1/np.mean(time_diffs)) # if time_diffs.size > 0 or np.mean(time_diffs) != 0 else 32
                        self.fps_lag = np.round(1/np.mean(time_diffs)) # if time_diffs.size > 0 or np.mean(time_diffs) != 0 else 32
                    print('Computed fps_lag and fps_lum for each camera', np.round(1/np.mean(time_diffs)))
                else:
                    self.fps_lum = fps_prior
                    self.fps_lag = fps_prior

        # Replace the light curve by the one from the file, with the stations and the frame rates in it
        if lc_file:

            # The power of the cameras in the trajectory does not belong to this light curve
            self.P_0m = P_0m_prior
            if np.isnan(P_0m_prior):
                self.P_0m = 840
                print("WARNING: The prior file has no P_0m for the light curve file, 840 W is used. The mass " \
                    "depends directly on it.")

            lum_data, self.fps_stations_lum = loadLightCurveFile(lc_file, self.P_0m)
            stations, n_points = np.unique(lum_data['flag_station'], return_counts=True)
            self.fps_lum = self.fps_stations_lum[stations[np.argmax(n_points)]]
            lum_files = lag_files
            mag_offsets = {}

            # Save the content of the file with the run, so that a renamed copy can be used to resume it
            self.lc_file = lc_file
            with open(lc_file, 'rb') as f:
                description = "light curve file with {:d} points, {:s}, P_0m={:g}".format( \
                    len(lum_data['time']), hashlib.md5(f.read()).hexdigest()[:8], self.P_0m)

            self.camera_settings = "; ".join([text for text in (getattr(self, 'camera_settings', ""), \
                description) if text])

            print("Light curve from {:s}, P_0m = {:.1f} W".format(lc_file, self.P_0m))
            for station in stations:
                print("  {:s}: {:.2f} fps".format(station, self.fps_stations_lum[station]))

        # for the lum data delete all the keys that have values above 8
        if np.any(lum_data['absolute_magnitudes'] > 8):
            print(obs.station_id,'Found values below 8 absolute magnitudes :', lum_data['absolute_magnitudes'][lum_data['absolute_magnitudes'] > 8])

            # delete any values above 8 absolute_magnitudes and delete the corresponding values in the other
            #   arrays, keeping the points without a magnitude (NaN) until the station clocks are aligned
            keep = (lum_data['absolute_magnitudes'] < 8) | np.isnan(lum_data['absolute_magnitudes'])
            lum_data = {key: lum_data[key][keep] for key in lum_data.keys()}

        # Compute the height step of every point between the frames of its station (in the order of time),
        #   before the points without a magnitude are removed, for the pick position adjustment below
        height_step = np.zeros(len(lum_data['height']))
        for station in np.unique(lum_data['flag_station']):
            indices = np.where(lum_data['flag_station'] == station)[0]

            # Take the steps between the distinct frames, as the same frame can come from several files
            _, first, inverse = np.unique(lum_data['time'][indices], return_index=True, return_inverse=True)
            if len(first) > 1:
                diffs = np.diff(lum_data['height'][indices][first])

                # Take the step of one frame at the gaps, which are not marked in a light curve file
                if lc_file:
                    time_diffs = np.diff(lum_data['time'][indices][first])
                    diffs = diffs*np.minimum(1.0, 1.0/(self.fps_stations_lum[station]*time_diffs))

                height_step[indices] = np.concatenate(([diffs[0]], diffs))[inverse.ravel()]
        lum_data['height_step'] = height_step

        # Leave out the stations which are ignored in the trajectory, as in the MetSim GUI
        if ('ignore_station' in lum_data) and np.any(lum_data['ignore_station']):
            used = ~lum_data['ignore_station']
            print("Points of the light curve of stations ignored in the trajectory, not used: {:d}".format( \
                np.count_nonzero(~used & (lum_data['absolute_magnitudes'] < 8))))
            lum_data = {key: lum_data[key][used] for key in lum_data.keys()}

        if not np.any(lum_data['absolute_magnitudes'] < 8):
            raise NoLightCurveError("There is no light curve brighter than magnitude +8, which can also be " \
                "given in a separate file with --lc")

        if len(lag_data['time']) == 0:
            raise NoLagError("All points of the stations used for the lag are ignored in the trajectory, " \
                "other stations can be chosen with a camera file")

        # # print all the keys in the lag_data
        # print('Keys in lag_data:',lag_data.keys())
        # # print all the keys in the lum_data
        # print('Keys in lum_data:',lum_data.keys())
        # print(lum_files)
        # print(lag_files)
        
        self.lum_files = lum_files
        self.lag_files = lag_files

        v_init_list = []
        v_rotation_list = []
        for curr_lag_file in lag_files:
            # take the v_init from the trajectory file
            traj=loadPickle(*os.path.split(curr_lag_file))
            # get the trajectory
            # v_avg = traj.v_avg
            # Use the solver's gated pre-atmospheric velocity when applied, else keep the legacy +100 m/s seed
            v_inf = getattr(traj.orbit, 'v_inf', None)
            if (v_inf is not None) and (getattr(traj.orbit, 'dv_pre_atm', 0.0) > 0.0):
                v_init_list.append(v_inf)
            else:
                v_init_list.append(traj.orbit.v_init + 100)
            v_rotation_list.append(earthRotationSpeed(traj))
        # do the mean of the v_init_list
        self.v_init = np.mean(v_init_list)

        # Average the Earth's rotation along the path, which constructConstants() takes off v_init
        self.v_rotation = np.mean(v_rotation_list)

        # sort base on the lag_data['height'] from the biggest to the smallest
        sorted_indices_lag = np.argsort(lag_data['height'])[::-1]
        lag_data = {key: lag_data[key][sorted_indices_lag] for key in lag_data.keys()}

        # sort base on the lum_data['height'] from the biggest to the smallest
        sorted_indices_lum = np.argsort(lum_data['height'])[::-1]
        lum_data = {key: lum_data[key][sorted_indices_lum] for key in lum_data.keys()}

        if self.fps_lum > 80:
            offset_tol_use=0.2*(1/self.fps_lum)
        else:
            offset_tol_use=0.2*(1/80.0)

        # The stations of a light curve file can have few points and any clock, so all are aligned
        lum_data, lum_aligned = buildGlobalTimeAxis(lum_data,offset_tol=offset_tol_use, \
            mag_key='absolute_magnitudes', min_overlap_pts=(1 if lc_file else 8))
        if lum_aligned:
            print('Luminosity data aligned to global time axis.')

        # delete the points without a magnitude (NaN), after their positions were used to align the clocks
        keep = ~np.isnan(lum_data['absolute_magnitudes'])
        if not np.all(keep):
            lum_data = {key: lum_data[key][keep] for key in lum_data.keys()}

        if self.fps_lag > 80:
            offset_tol_use=0.2*(1/self.fps_lag)
        else:
            offset_tol_use=0.2*(1/80.0)
        lag_data, lag_aligned = buildGlobalTimeAxis(
            lag_data,
            offset_tol=offset_tol_use,
            v_init=self.v_init,          # important: recompute lag from length & time
            length_key="length",
            lag_key="lag",)
        if lag_aligned:
            print('Lag data aligned to global time axis.')

        # # Now these are safe for your integration windows:
        # assert np.all(np.diff(lum_data["time"]) >= 0)
        # assert np.all(np.diff(lag_data["time"]) >= 0)

        # put all the lag_data in the object
        self.velocities = lag_data['velocities']
        self.lag = lag_data['lag']
        self.length = lag_data['length']
        self.height_lag = lag_data['height']
        self.time_lag = lag_data['time']
        self.stations_lag = lag_data['flag_station']
        # put all the lum_data in the object
        self.height_lum = lum_data['height']
        self.absolute_magnitudes = lum_data['absolute_magnitudes']
        self.luminosity = lum_data['luminosity']
        self.time_lum = lum_data['time']
        self.stations_lum = lum_data['flag_station']
        self.apparent_magnitudes = lum_data['apparent_magnitudes']

        # Keep the frame rate of every point if the cameras are different
        if hasattr(self, 'fps_stations_lum') and (len(np.unique(list(self.fps_stations_lum.values()))) > 1):
            self.fps_lum_points = np.array([self.fps_stations_lum[station] for station in self.stations_lum])

        # Move the heights from the picked position to the end of the frames, at which the simulated light is
        #   compared
        self.height_lum = self.height_lum + lum_data['height_step']*pick_position

        # for lag measurements start from 0 for length and time
        self.length = self.length-self.length[0]
        self.time_lag = self.time_lag-np.min(self.time_lag)
        self.time_lum = self.time_lum-np.min(self.time_lum)

        # Compute the lag with the same velocity as the simulated lag, without the intercept of the solver
        self.lag = self.length - self.v_init*self.time_lag

        # usually noise_lum = 2.5
        if np.isnan(self.noise_lum):
            if lc_file:
                self.noise_lum = self.fitLumScatter()
                print('Assumed Noise in luminosity based on the scatter:',self.noise_lum)
            else:
                self.noise_lum = self.fitLumNoise()
                print('Assumed Noise in luminosity based on SNR:',self.noise_lum)
        self.noise_mag = 0.1
        
        # usually noise_lag = 40 or 5 for CAMO
        if np.isnan(self.noise_lag):
            self.noise_lag = self.fitLagNoise()
            print('Assumed Noise in lag based on polynomial fit:',self.noise_lag)
        self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)

        zenith_angle_list = []
        m_init_list = []
        for curr_lum_file in lum_files:
            # take the m_init_list from the trajectory file
            traj=loadPickle(*os.path.split(curr_lum_file))

            # now find the zenith angle mass v_init and dens_co
            dens_fit_ht_beg = 180000
            dens_fit_ht_end = traj.rend_ele - 5000
            if dens_fit_ht_end < 14000:
                dens_fit_ht_end = 14000

            lat_mean = np.mean([traj.rbeg_lat, traj.rend_lat])
            lon_mean = meanAngle([traj.rbeg_lon, traj.rend_lon])
            jd_dat=traj.jdt_ref

            # Fit the polynomial describing the density
            self.dens_co = fitAtmPoly(lat_mean, lon_mean, dens_fit_ht_end, dens_fit_ht_beg, jd_dat)

            # Tabulate the density over the whole simulation, used instead of the polynomial
            atm_ht_max = max(ATM_TABLE_HT_MAX, dens_fit_ht_beg)
            self.atm_table_ht, self.atm_table_log10_rho = getAtmDensityTable(lat_mean, lon_mean, \
                ATM_TABLE_HT_MIN, atm_ht_max, jd_dat)
            self.atm_density_info = atmDensityTableInfo(lat_mean, lon_mean, jd_dat, height_max=atm_ht_max)
            self.atm_density_model = 'table'

            zenith_angle_list.append(zenithAngleAtSimulationBegin(const.h_init, traj.rbeg_ele, traj.orbit.zc, const.r_earth))
            time_mag_arr = []
            avg_t_diff_max = 0
            # take only the stations that are unique in the stations_lum
            lum_stations = np.unique(self.stations_lum)
            # Extract time vs. magnitudes from the trajectory pickle file
            for obs in traj.observations:
                # print('Station:', obs.station_id)

                if np.isnan(P_0m_prior) or (cameras is not None):
                    # check if the station_id is in the old format from .Met solution
                    if "1" == obs.station_id:
                        obs.station_id = obs.station_id.replace("1", "01T")
                    elif "2" == obs.station_id:
                        obs.station_id = obs.station_id.replace("2", "02T")

                # check if the station_id is not in the lum_stations and continue
                if obs.station_id not in lum_stations:
                    continue

                # If there are not magnitudes for this site or it is ignored in the trajectory, skip it
                if (obs.absolute_magnitudes is None) or np.all(obs.ignore_list):
                    continue

                # Compute average time difference
                avg_t_diff_max = max(avg_t_diff_max, np.median(obs.time_data[1:] - obs.time_data[:-1]))

                for t, mag in zip(obs.time_data, obs.absolute_magnitudes):
                    if (mag is not None) and (not np.isnan(mag)) and (not np.isinf(mag)):
                        time_mag_arr.append([t, mag + mag_offsets.get(obs.station_id, 0.0)])

            

            # Take the light curve from the file
            if lc_file:
                time_mag_arr = np.c_[self.time_lum, self.absolute_magnitudes]
                avg_t_diff_max = 1.0/min(self.fps_stations_lum.values())

            # Sort array by time
            time_mag_arr = np.array(sorted(time_mag_arr, key=lambda x: x[0]))

            # check if not enough values to unpack (expected 2, got 0)
            if len(time_mag_arr) == 0:
                print('No valid luminosity data found')
                continue

            time_arr, mag_arr = time_mag_arr.T

            # Average out the magnitudes
            time_arr, mag_arr = mergeClosePoints(time_arr, mag_arr, avg_t_diff_max, method='avg')

            # A light curve of a single point cannot be integrated
            if len(np.unique(time_arr)) < 2:
                print('Too few valid luminosity points to compute the photometric mass')
                continue

            # # Calculate the radiated energy
            # radiated_energy = calcRadiatedEnergy(np.array(time_arr), np.array(mag_arr), P_0m=self.P_0m)
            lum_eff_type_val = None
            lum_eff_type_fixed = False
            luminous_efficiency = None
            if prior_file_path != "":

                with open(prior_file_path, 'r') as file:
                    for line in file:
                        stripped = line.strip().split('#')[0]  # Remove comments
                        if not stripped or ',' not in stripped:
                            continue

                        parts = [p.strip() for p in stripped.split(',')]

                        if parts[0] == 'lum_eff_type':
                            try:
                                lum_eff_type_val = int(parts[1])
                                lum_eff_type_fixed = 'fix' in parts[2:]
                            except (IndexError, ValueError):
                                continue

                        elif parts[0] == 'lum_eff':
                            try:
                                val1 = float(parts[1])
                                val2 = None

                                # Try parse second value if it exists and isn't 'fix'
                                if len(parts) > 2:
                                    second = parts[2].lower()
                                    if second != 'fix':
                                        val2 = float(second)
                                is_fixed = 'fix' in parts[2:]

                                if is_fixed:
                                    luminous_efficiency = val1
                                elif val2 is not None:
                                    luminous_efficiency = np.mean([val1, val2])
                                else:
                                    luminous_efficiency = val1  # fallback to first
                            except (IndexError, ValueError):
                                continue

            # Use the fixed efficiency or the midpoint of its prior for types 0 and 9
            if (luminous_efficiency is None) or not lum_eff_type_fixed or (lum_eff_type_val not in (0, 9)):
                luminous_efficiency = 0.7

            # Evaluate the chosen model at the average ground-relative speed
            if lum_eff_type_val in (None, 0):
                tau = luminous_efficiency/100
                print("Computing the mass with a constant luminous efficiency of {:.3g}%".format( \
                    luminous_efficiency))

            else:
                tau = lum_eff_type_val
                print("Computing the mass with luminous efficiency model {:d} at the average speed".format( \
                    tau))

            photom_mass = calcMass(np.array(time_arr), np.array(mag_arr), traj.orbit.v_avg_norot, \
                tau=tau, P_0m=self.P_0m, lum_eff=luminous_efficiency)

            m_init_list.append(photom_mass)

        # Print the atmosphere the simulations use
        print(atmDensityDescription(self))

        # do the mean of the zenith_angle_list and m_init_list
        self.zenith_angle = np.mean(zenith_angle_list)
        self.m_init = np.mean(m_init_list)

        # ### DEBUG purposes ###
        # json_file_path = self.file_name[0]
        # # save the data to a json file base on self.obs_file_path but with .json extension for DEBUGGING purposes
        # if json_file_path.endswith('.pickle'):
        #     json_file_path = json_file_path.replace('.pickle', '.json')
        # self.saveToJSON(json_file_path)
                    
    def selectCameras(self, combined_obs_dict, cameras, P_0m_stations, fps_prior=np.nan, \
        use_light_curve=True):
        """ Choose the stations of the light curve and the lag from the camera file.

        The zero-magnitude power and the frame rate of the event are taken from the station with the most
        points in the light curve, and the magnitudes of the other stations are converted to that power.

        Arguments:
            combined_obs_dict: [dict] Observations of all stations.
            cameras: [list of dict] Settings from the camera file.
            P_0m_stations: [dict] Power of a zero-magnitude meteor (W) of every station.

        Keyword arguments:
            fps_prior: [float] Frames per second of the stations without it in the camera file. NaN by
                default, which computes it from the times of the frames.
            use_light_curve: [bool] Take the light curve of the stations. If False it is from another file,
                and only the stations of the lag are chosen. True by default.

        Return:
            lum_data, lum_files, lag_data, lag_files, mag_offsets:
                - lum_data: [dict] Light curve.
                - lum_files: [list] File of every station of the light curve.
                - lag_data: [dict] Lag.
                - lag_files: [list] File of every station of the lag.
                - mag_offsets: [dict] Correction of the magnitudes of every station of the light curve.
        """

        stations = {name: [] for name in CAMERA_DATA}
        n_lum_points = {}
        n_lag_points = {}
        fps_stations = {}

        print("Stations from the camera file:")
        for station in np.unique(combined_obs_dict['flag_station']):
            camera = matchCamera(station, cameras)
            mask = combined_obs_dict['flag_station'] == station

            # Count the points used for the lag, and the magnitudes brighter than 8 of the used stations
            n_lag_points[station] = np.sum(combined_obs_dict['ignore_list'][mask] == 0)
            n_lum_points[station] = np.sum((combined_obs_dict['absolute_magnitudes'][mask] < 8) \
                & ~combined_obs_dict['ignore_station'][mask])

            # Compute the frame rate if it is not given
            fps = None if camera is None else camera['fps']
            if fps is None:
                fps = fps_prior
            if np.isnan(fps):
                fps = medianFrameRate(combined_obs_dict['time'][mask], combined_obs_dict['flag_file'][mask])
            fps_stations[station] = float(fps)

            if (camera is None) or (not camera['data']):
                print("  {:s}: not used{:s}".format(station, ", not in the file" if camera is None else ""))
                continue

            if np.isnan(fps):
                raise CameraFileError("The frame rate of station {:s} cannot be computed from one point, set " \
                    "it in the camera file".format(station))

            for name in camera['data']:
                stations[name].append(station)

            print("  {:s}: {:s}, P_0m = {:.1f} W, {:.2f} fps".format(station, ",".join(camera['data']), \
                P_0m_stations[station], fps))

        # Choose only the lag if the light curve is from another file
        if not use_light_curve:

            lag_stations = stations['lag'] or stations['lum']
            if not lag_stations:
                raise CameraFileError("None of the stations {:s} is used in the camera file".format( \
                    ", ".join(n_lag_points)))

            self.available_data = tuple([name for name in CAMERA_DATA if (name == 'lum') or stations[name]])
            self.camera_settings = "; ".join(["{:s} lag fps={:.4g}".format(station, fps_stations[station]) \
                for station in sorted(lag_stations)])
            self.fps_lag = fps_stations[max(lag_stations, key=n_lag_points.get)]

            lag_data, lag_files = self.extractLagData(combined_obs_dict, lag_stations)

            return None, lag_files, lag_data, lag_files, {}

        # Leave out the data without a station
        self.available_data = tuple([name for name in CAMERA_DATA if stations[name]])
        if not self.available_data:
            raise CameraFileError("None of the stations {:s} is used in the camera file".format( \
                ", ".join(np.unique(combined_obs_dict['flag_station']))))

        # Save the choice with the run
        self.camera_settings = "; ".join(["{:s} {:s} P_0m={:g} fps={:.4g}".format(station, \
            ",".join([name for name in CAMERA_DATA if station in stations[name]]), P_0m_stations[station], \
            fps_stations[station]) for station in sorted(set(stations['lum'] + stations['lag']))])

        # Load data which is not fitted too, as the light curve is needed for the initial mass
        lag_stations = stations['lag'] or stations['lum']
        lum_stations = stations['lum']
        if not lum_stations:

            # Take the light curve of the lag stations if it is not much shorter than the ones of the others
            lum_stations = [station for station in n_lum_points if n_lum_points[station]]
            if 2*max([n_lum_points[station] for station in lag_stations]) >= max(n_lum_points.values()):
                lum_stations = [station for station in lag_stations if n_lum_points[station]] or lum_stations

        if not any([n_lum_points[station] for station in lum_stations]):
            raise CameraFileError("None of the stations {:s} has magnitudes brighter than 8".format( \
                ", ".join(stations['lum'] or n_lum_points)))

        if not stations['lum']:
            print("  No station for the light curve, the initial mass is computed from: {:s}".format( \
                ", ".join(lum_stations)))

        lum_data, lum_files = self.extractLumData(combined_obs_dict, lum_stations)
        lag_data, lag_files = self.extractLagData(combined_obs_dict, lag_stations)

        # Take the settings of the event from the station with the most points
        main_station = max(lum_stations, key=n_lum_points.get)
        self.P_0m = P_0m_stations[main_station]
        self.fps_lum = fps_stations[main_station]
        self.fps_lag = fps_stations[max(lag_stations, key=n_lag_points.get)]
        self.fps_stations_lum = {station: fps_stations[station] for station in lum_stations}

        # Convert the magnitudes to the zero-magnitude power of the event
        mag_offsets = {}
        for station in lum_stations:
            if P_0m_stations[station] != self.P_0m:
                mag_offsets[station] = -2.5*np.log10(P_0m_stations[station]/self.P_0m)
                lum_data['absolute_magnitudes'][lum_data['flag_station'] == station] += mag_offsets[station]
                print("  {:s}: magnitudes corrected by {:+.3f} to P_0m = {:.1f} W".format(station, \
                    mag_offsets[station], self.P_0m))

        return lum_data, lum_files, lag_data, lag_files, mag_offsets



    def extractLagData(self, combined_obs_dict, camera_name_lag):
        """ Extract lag data from the combined observation dictionary. """

        lag_dict = []
        combined_lag_dict = {}
        lag_files = []
        # now for each of the camera_name save it in the lag_data
        for camera in camera_name_lag:
            lag_file=np.unique(combined_obs_dict['flag_file'][combined_obs_dict['flag_station'] == camera])[0]
            # the velocities, lag, height, time, flag_station and the unique flag_file
            lag_data = {
                'velocities': combined_obs_dict['velocities'][combined_obs_dict['flag_station'] == camera],
                'lag': combined_obs_dict['lag'][combined_obs_dict['flag_station'] == camera],
                'length': combined_obs_dict['length'][combined_obs_dict['flag_station'] == camera],
                'height': combined_obs_dict['height_lag'][combined_obs_dict['flag_station'] == camera],
                'time': combined_obs_dict['time_lag'][combined_obs_dict['flag_station'] == camera],
                'flag_station': combined_obs_dict['flag_station'][combined_obs_dict['flag_station'] == camera],
                'ignore_list': combined_obs_dict['ignore_list'][combined_obs_dict['flag_station'] == camera]
            }
            # Create a mask of all rows which have ignore_list == 0
            ignore_mask = (lag_data['ignore_list'] == 0)

            # Now rebuild lag_data so that each array is filtered by ignore_mask
            lag_data = {key: lag_data[key][ignore_mask] for key in lag_data.keys()}

            lag_dict.append(lag_data)

            # Do not take the speed from the trajectory of a station which is not used
            if np.any(ignore_mask):
                lag_files.append(lag_file)

        # sort the indices by time in lag_dict
        for key in lag_dict[0].keys():
            combined_lag_dict[key] = np.concatenate([obs[key] for obs in lag_dict])

        sorted_indices = np.argsort(combined_lag_dict['time'])
        for key in lag_dict[0].keys():
            combined_lag_dict[key] = combined_lag_dict[key][sorted_indices]

        return combined_lag_dict, lag_files
    
    def extractLumData(self, combined_obs_dict, camera_name_lum):
        """ Extract luminosity data from the combined observation dictionary. """
        
        # consider that has to have height_lum absolute_magnitudes luminosity time_lum stations_lum apparent_magnitudes
        lum_dict = []
        combined_lum_dict = {}
        lum_files = []
        # now for each of the camera_name save it in the lum_data
        for camera in camera_name_lum:
            lum_file=np.unique(combined_obs_dict['flag_file'][combined_obs_dict['flag_station'] == camera])[0]
            # the velocities, lag, height, time, flag_station and the unique flag_file
            lum_data = {
                'height': combined_obs_dict['height'][combined_obs_dict['flag_station'] == camera],
                'absolute_magnitudes': combined_obs_dict['absolute_magnitudes'][combined_obs_dict['flag_station'] == camera],
                'luminosity': combined_obs_dict['luminosity'][combined_obs_dict['flag_station'] == camera],
                'time': combined_obs_dict['time'][combined_obs_dict['flag_station'] == camera],
                'flag_station': combined_obs_dict['flag_station'][combined_obs_dict['flag_station'] == camera],
                'apparent_magnitudes': combined_obs_dict['apparent_magnitudes'][combined_obs_dict['flag_station'] == camera],
                'ignore_station': combined_obs_dict['ignore_station'][combined_obs_dict['flag_station'] \
                    == camera]
            }
            # Extract heights
            heights = lum_data['height']
            # Compute differences between consecutive heights
            diffs = np.diff(heights)
            # Prepend the first difference to align array lengths
            diffheight = np.concatenate(([diffs[0]], diffs))
            # Compute middle heights
            lum_data['height_middle'] = heights - diffheight/2
            lum_dict.append(lum_data)
            lum_files.append(lum_file)
        # sort the indices by time in lum_dict
        for key in lum_dict[0].keys():
            combined_lum_dict[key] = np.concatenate([obs[key] for obs in lum_dict])

        sorted_indices = np.argsort(combined_lum_dict['time'])
        for key in lum_dict[0].keys():
            combined_lum_dict[key] = combined_lum_dict[key][sorted_indices]

        return combined_lum_dict, lum_files
        
    def fitLagNoise(self):
        ''' Define the lag fit noise '''
        # Fit a polynomial to the lag data

        def lagPoly(t, a, b, c, t0):
            """
            Quadratic lag function.
            """

            # Only take times <= t0
            t_before = t[t <= t0]

            # Only take times > t0
            t_after = t[t > t0]

            # Compute the lag linearly before t0
            l_before = np.zeros_like(t_before) # +c

            # Compute the lag quadratically after t0
            l_after = -abs(a)*(t_after - t0)**3 - abs(b)*(t_after - t0)**2

            c = 0

            lag_funct = np.concatenate((l_before, l_after))

            lag_funct = lag_funct - lag_funct[0]

            return lag_funct
        
        def lagPolyResiduals(params, t_time, l_data):
            """ Residuals of the lag after the fitted deceleration and a straight line are taken out. The
                line is free because the lag is computed with a velocity which differs from the initial one,
                so its linear trend is not noise.
            """

            res = l_data - lagPoly(t_time, *params)

            return res - np.polyval(np.polyfit(t_time, res, 1), t_time)

        def lagPolyRes(params, t_time, l_data):
            """
            Residual function for the optimization.
            """

            return np.sum(lagPolyResiduals(params, t_time, l_data)**2)

        # initial guess of deceleration decel equal to linear fit of velocity
        p0 = [np.mean(self.lag), 0, 0, np.mean(self.time_lag)]

        opt_res = minimize(lagPolyRes, p0, args=(np.array(self.time_lag), np.array(self.lag)), method='Nelder-Mead')

        # sample the fit for the velocity and acceleration
        residuals_t0 = lagPolyResiduals(opt_res.x, np.array(self.time_lag), np.array(self.lag))
        # avg_residual = np.mean(abs(residuals))
        rmsd_lag_polyn = np.sqrt(np.mean(residuals_t0**2))

        return rmsd_lag_polyn
    
    def fitLumScatter(self):
        """ Compute the noise of the light curve from the difference of every point to the line between its
            neighbours, for light curves without apparent magnitudes.

        Return:
            [float] Noise of the luminosity (W).
        """

        residuals = []
        for station in np.unique(self.stations_lum):

            # Skip the points without a time, as some light curve files have none
            mask = (self.stations_lum == station) & np.isfinite(self.time_lum)
            order = np.argsort(self.time_lum[mask], kind='stable')
            time_data, lum = self.time_lum[mask][order], self.luminosity[mask][order]
            if len(time_data) < 3:
                continue

            # Compute the weights of both neighbours
            w = (time_data[2:] - time_data[1:-1])/(time_data[2:] - time_data[:-2])
            diff = lum[1:-1] - w*lum[:-2] - (1.0 - w)*lum[2:]

            # Take out the noise of the neighbours
            residuals.append(diff/np.sqrt(1.0 + w**2 + (1.0 - w)**2))

        # Take the median, as flares are not noise
        lum_noise = 1.4826*np.median(np.abs(np.concatenate(residuals))) if residuals else 0.0

        # Use 10% of the typical luminosity if there is no scatter
        return lum_noise if lum_noise > 0 else 0.1*np.median(self.luminosity)



    def fitLumNoise(self):
        ''' Define the SNR luminosity noise '''

        # Compute the SNR of the luminosity data
        shower_code = self.findIAUCode()
        # check if shower_code is None
        if shower_code is None:
            print("No IAU code found")
        else:
            print("Shower code:", shower_code)

        const = np.nan
        # if the last 3 letters of dir_pickle_files are DRA set const 8.0671
        if shower_code == 'DRA':
            const = 8.0671
        elif shower_code == 'CAP':
            const = 7.8009
        elif shower_code == 'ORI':
            const = 7.3346

        if np.isnan(const):
            # inverse polynomial fit
            velocities = np.array([20, 23, 66])*1000 # km/s
            offsets = np.array([8.0671, 7.8009, 7.3346]) # constant values
            
            log_velocities = np.log(velocities)
            log_offsets = np.log(offsets)

            b, log_a = np.polyfit(log_velocities, log_offsets, 1)
            a = np.exp(log_a)
        
            const = a*self.v_init**b

        apparent_mag = np.max(self.apparent_magnitudes)
        # find the index of the apparent magnitude in the list
        index = np.where(np.array(self.apparent_magnitudes) == apparent_mag)[0][0]

        lum_noise = self.luminosity[index]/10**((apparent_mag-const)/(-2.5))

        return lum_noise

    def findIAUCode(self):
        # check if self.file_name is a array or a string
        if not isinstance(self.file_name, str):
            # check if among the file_name there is one that contains _mir if so take it
            if any("_mir" in f for f in self.file_name):
                # take the first element of the array that contains _mir
                file_name_IAU = [f for f in self.file_name if "_mir" in f][0]
            else:
                # take the first element of the array
                file_name_IAU = self.file_name[0]
        else:
            file_name_IAU = self.file_name
        # Get the directory where self.file_name is stored
        file_dir = os.path.dirname(file_name_IAU) or '.'
        
        # Define the filenames to look for
        report_file = None
        for file_name in os.listdir(file_dir):
            if file_name.endswith("report.txt"):
                print("Found report.txt file to extract IAU code")
                report_file = file_name
                break
        if report_file is None:
            for file_name in os.listdir(file_dir):
                if file_name.endswith("report_sim.txt"):
                    print("Found report_sim.txt file to extract IAU code")
                    report_file = file_name
                    break
        
        # If no report file is found, return None
        if report_file is None:
            print("No report .txt file found in the directory")
            return None
        
        # Open and read the report file
        report_path = os.path.join(file_dir, report_file)
        with open(report_path, 'r', encoding='utf-8') as file:
            for line in file:
                match = re.search(r"IAU code =\s+(\S+)", line)
                if match:
                    return match.group(1)  # Extracted IAU code
        
        return None  # Return None if no match is found

    def _photometric_adjustment(self,unique_stations,peak_abs_mag_CAMO):
        
        print("NOTE: Applying photometric adjustment to mach the luminosity of the two stations")

        # Find indices of each station in self.stations_lum
        station_0_indices = np.where(self.stations_lum == unique_stations[0])[0]
        station_1_indices = np.where(self.stations_lum == unique_stations[1])[0]

        # Extract corresponding time arrays
        time_0 = self.time_lum[station_0_indices]
        time_1 = self.time_lum[station_1_indices]

        # Define a common time grid (union of both time arrays, sorted)
        common_time = np.linspace(max(time_0.min(), time_1.min()), min(time_0.max(), time_1.max()), num=100)

        # Interpolate absolute magnitudes onto the common time grid
        absolute_magnitudes_0 = np.interp(common_time, time_0, self.absolute_magnitudes[station_0_indices])
        absolute_magnitudes_1 = np.interp(common_time, time_1, self.absolute_magnitudes[station_1_indices])

        # Compute the mean
        avg_mag_0 = np.mean(absolute_magnitudes_0)
        avg_mag_1 = np.mean(absolute_magnitudes_1)
        # take the 4 smallest values from the absolute_magnitudes_0 and absolute_magnitudes_1
        small4_0 = np.mean(np.sort(absolute_magnitudes_0)[:4])
        small4_1 = np.mean(np.sort(absolute_magnitudes_1)[:4])
        # Compute the average difference between the two stations
        avg_diff = np.sqrt(np.mean((absolute_magnitudes_0 - absolute_magnitudes_1) ** 2))

        if peak_abs_mag_CAMO is not None:
            diff_0 = np.abs(peak_abs_mag_CAMO - small4_0)
            diff_1 = np.abs(peak_abs_mag_CAMO - small4_1)
            if diff_0 < diff_1 and avg_mag_0 < avg_mag_1:
                self.absolute_magnitudes[station_1_indices] -= avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))
            elif diff_0 < diff_1 and avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_1_indices] += avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))
            elif diff_0 > diff_1 and avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_0_indices] -= avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
            elif diff_0 > diff_1 and avg_mag_0 < avg_mag_1:
                self.absolute_magnitudes[station_0_indices] += avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
        else: 
            # Apply correction to station_0's absolute magnitudes
            if avg_mag_0 > avg_mag_1:
                self.absolute_magnitudes[station_0_indices] -= avg_diff
                # Update luminosity for station_0
                self.luminosity[station_0_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_0_indices]/(-2.5)))
            else:
                self.absolute_magnitudes[station_1_indices] -= avg_diff
                # Update luminosity for station_1
                self.luminosity[station_1_indices] = self.P_0m*(10 ** (self.absolute_magnitudes[station_1_indices]/(-2.5)))



    def loadJSONData(self, use_all_cameras):

        '''
        dict_keys(['const', 'frag_main', 'time_arr', 'luminosity_arr', 'luminosity_main_arr', 'luminosity_eroded_arr', 
        'electron_density_total_arr', 'tau_total_arr', 'tau_main_arr', 'tau_eroded_arr', 'brightest_height_arr', 
        'brightest_length_arr', 'brightest_vel_arr', 'leading_frag_height_arr', 'leading_frag_length_arr', 
        'leading_frag_vel_arr', 'leading_frag_dyn_press_arr', 'mass_total_active_arr', 'main_mass_arr', 
        'main_height_arr', 'main_length_arr', 'main_vel_arr', 'main_dyn_press_arr', 'abs_magnitude', 
        'abs_magnitude_main', 'abs_magnitude_eroded', 'wake_results', 'wake_max_lum'])

        in const

        dict_keys(['dt', 'total_time', 'n_active', 'm_kill', 'v_kill', 'h_kill', 'len_kill', 'h_init', 'P_0m', 
        'dens_co', 'r_earth', 'total_fragments', 'wake_psf', 'wake_extension', 'rho', 'm_init', 'v_init', 
        'shape_factor', 'sigma', 'zenith_angle', 'gamma', 'rho_grain', 'lum_eff_type', 'lum_eff', 'mu', 
        'erosion_on', 'erosion_bins_per_10mass', 'erosion_height_start', 'erosion_coeff', 'erosion_height_change', 
        'erosion_coeff_change', 'erosion_rho_change', 'erosion_sigma_change', 'erosion_mass_index', 'erosion_mass_min', 
        'erosion_mass_max', 'disruption_on', 'compressive_strength', 'disruption_height', 'disruption_erosion_coeff', 
        'disruption_mass_index', 'disruption_mass_min_ratio', 'disruption_mass_max_ratio', 'disruption_mass_grain_ratio', 
        'fragmentation_on', 'fragmentation_show_individual_lcs', 'fragmentation_entries', 'fragmentation_file_name', 
        'electron_density_meas_ht', 'electron_density_meas_q', 'erosion_beg_vel', 'erosion_beg_mass', 'erosion_beg_dyn_press', 
        'mass_at_erosion_change', 'energy_per_cs_before_erosion', 'energy_per_mass_before_erosion', 'main_mass_exhaustion_ht', 'main_bottom_ht'])
        '''

        print(f"Loading json file: {self.file_name}")

        # Read the JSON file
        with open(self.file_name, 'r') as f:
            data_dict = json.load(f)

        # check if data_dict has the key time_lag
        if 'time_lag' in data_dict.keys():

            # Convert lists back to numpy arrays where necessary
            def restore_data(obj):
                if isinstance(obj, dict):
                    return {k: restore_data(v) for k, v in obj.items()}

                elif isinstance(obj, list):
                    # If all items are numeric, convert to np.array of floats
                    if all(isinstance(i, (int, float)) for i in obj):
                        return np.array(obj)

                    # If all items are strings, convert to np.array of strings
                    if all(isinstance(i, str) for i in obj):
                        return np.array(obj, dtype=str)

                    # Otherwise, recurse in case it's a nested list
                    return [restore_data(v) for v in obj]

                else:
                    return obj

            restored_dict = restore_data(data_dict)
            self.__dict__.update(restored_dict)

            # Make the wake profiles again from their measurements
            if 'wake_profiles' in restored_dict:
                self.wake_profiles = [WakeProfile(**profile) for profile in restored_dict['wake_profiles']]

            # Keep the paths to the wake files as a plain list of strings
            if 'wake_files' in restored_dict:
                self.wake_files = [str(file_path) for file_path in restored_dict['wake_files']]

            # The data saved by an older version of wmpl was simulated with the shape kept
            if isinstance(getattr(self, 'const', None), dict):
                self.const.setdefault('shape_change_coeff', 2/3.0)

            # check if self.fps exist for old version of the code
            if 'fps' in restored_dict.keys():
                if restored_dict['fps'] == 32:
                    self.fps_lum = 32
                    self.fps_lag = 32
                else:
                    self.fps_lum = 32
                    self.fps_lag = 80

        else:

            # Load the constants
            const, _ = loadConstants(self.file_name)
            const.dens_co = np.array(const.dens_co)

            # Simulate a synthetic meteor on a non-rotating Earth
            const.v_rotation = 0.0

            # const_nominal.P_0m = 935

            # const.disruption_on = False

            const.lum_eff_type = 5

            if const.v_init < 30000:
                print('v_init < 30000 use 0.01 dt')
                const.dt = 0.01
                # const_nominal.erosion_bins_per_10mass = 5
            else:
                print('v_init > 30000 use 0.005 dt')
                const.dt = 0.005
                # const_nominal.erosion_bins_per_10mass = 10

            # Run the simulation
            frag_main, results_list, wake_results = runSimulation(const, compute_wake=False)
            simulation_MetSim_object = SimulationResults(const, frag_main, results_list, wake_results)

            # Store results in the object
            self.__dict__.update(simulation_MetSim_object.__dict__)

            # self.noise_lum = 2.5
            if np.isnan(self.noise_lum):
                self.noise_lum = 2.5
                print('Assumed default Noise in luminosity:',self.noise_lum)
            self.noise_mag = 0.1

            self.P_0m = self.const.P_0m
            self.fps_lum = 32
           
            if 1/self.fps_lum > self.const.dt:

                # integration time step lumionosity
                self.luminosity_arr, self.abs_magnitude = integrateLuminosity(self.time_arr, self.time_arr, 
                    self.luminosity_arr, self.const.dt, self.fps_lum, self.P_0m)

            # add a gaussian noise to the luminosity of 2.5
            lum_obs_data = self.luminosity_arr + np.random.normal(loc=0, scale=self.noise_lum, size=len(self.luminosity_arr))

            # Identify indices where lum_obs_data > 0
            positive_indices = np.where(lum_obs_data > 0)[0]  # Get only valid indices

            # If no positive values exist, return empty list
            if len(positive_indices) == 0:
                indices_visible = []
                return
            else:
                # Find differences between consecutive indices
                diff = np.diff(positive_indices)

                # Identify breaks (where difference is more than 1)
                breaks = np.where(diff > 1)[0]

                # Split the indices into uninterrupted sequences
                sequences = np.split(positive_indices, breaks + 1)

                # Find the longest sequence
                indices_visible = max(sequences, key=len)

            # Store the constants
            self.v_init = self.const.v_init
            self.zenith_angle = self.const.zenith_angle
            self.m_init = self.const.m_init

            self.dens_co = np.array(self.const.dens_co) 
            self.atm_table_ht = getattr(self.const, 'atm_table_ht', None)
            self.atm_table_log10_rho = getattr(self.const, 'atm_table_log10_rho', None)
            self.atm_density_info = getattr(self.const, 'atm_density_info', None)
            self.atm_density_model = getattr(self.const, 'atm_density_model', 'polynomial')

            # Print the atmosphere the simulations use
            print(atmDensityDescription(self))

            # Compute absolute magnitudes
            absolute_magnitudes_check = -2.5*np.log10(lum_obs_data/self.P_0m)

            # Check if absolute_magnitudes_check exceeds 8
            if len(indices_visible) > 0:
                mask = absolute_magnitudes_check[indices_visible] > 8  # Only check relevant indices
                if np.any(mask):
                    print('Found values below 8 absolute magnitudes:', absolute_magnitudes_check[indices_visible][mask])

                    # Remove invalid indices
                    indices_visible = indices_visible[~mask]

                    # If gaps exist, extract longest continuous segment
                    indices_visible = np.sort(indices_visible)
                    diff = np.diff(indices_visible)
                    breaks = np.where(diff > 1)[0]
                    sequences = np.split(indices_visible, breaks + 1)
                    indices_visible = max(sequences, key=len) if sequences else []
            
            # extra filter that ensures no NaNs remain in the height array:
            finite_mask = np.isfinite(self.leading_frag_height_arr[indices_visible])
            indices_visible = indices_visible[finite_mask]

            # Select time, magnitude, height, and length above the visibility limit
            time_visible = self.time_arr[indices_visible]
            # the rest of the arrays are the same length as time_arr
            lum_visible = lum_obs_data[indices_visible]
            ht_visible   = self.leading_frag_height_arr[indices_visible]
            len_visible  = self.leading_frag_length_arr[indices_visible]
            vel_visible  = self.leading_frag_vel_arr[indices_visible]

            mag_visible  = self.abs_magnitude[indices_visible]
            maglim=8
            # check that all are below 8 mag_visible
            if np.any(mag_visible > maglim):
                print('Found values below',maglim,'absolute magnitudes:', mag_visible[mag_visible > maglim])
                # delete any values above 8 absolute_magnitudes and delete the corresponding values in the other arrays
                time_visible = time_visible[mag_visible < maglim]
                lum_visible = lum_visible[mag_visible < maglim]
                ht_visible = ht_visible[mag_visible < maglim]
                len_visible = len_visible[mag_visible < maglim]
                vel_visible = vel_visible[mag_visible < maglim]

            # Resample the time to the system FPS
            lum_interpol = scipy.interpolate.CubicSpline(time_visible, lum_visible)
            ht_interpol  = scipy.interpolate.CubicSpline(time_visible, ht_visible)
            len_interpol = scipy.interpolate.CubicSpline(time_visible, len_visible)
            vel_interpol = scipy.interpolate.CubicSpline(time_visible, vel_visible)

            fps_lum = 32
            if use_all_cameras == False:
                self.stations = ['01G','02G','01T','02T']
                self.fps_lag = 80
                # self.noise_lag = 5
                if np.isnan(self.noise_lag):
                    self.noise_lag = 5
                self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)
                # multiply by a number between 0.6 and 0.4 for the time to track for CAMO
                time_to_track = (time_visible[-1]-time_visible[0])*np.random.uniform(0.3,0.6)
                time_sampled_lag, stations_array_lag = self.mimicCameraFPS(time_visible, time_to_track, 
                    self.fps_lag, self.stations[2], self.stations[3])
                time_sampled_lum, stations_array_lum = self.mimicCameraFPS(time_visible, 0, fps_lum, 
                    self.stations[0], self.stations[1])
            else:
                self.stations = ['01F','02F']
                self.fps_lag = 32
                # self.noise_lag = 40
                if np.isnan(self.noise_lag):
                    self.noise_lag = 40
                self.noise_vel = self.noise_lag*np.sqrt(2)/(1.0/self.fps_lag)
                time_to_track = 0
                time_sampled_lag, stations_array_lag = self.mimicCameraFPS(time_visible, time_to_track, 
                    self.fps_lag, self.stations[0], self.stations[1])
                time_sampled_lum, stations_array_lum = time_sampled_lag, stations_array_lag

            # Create new mag, height and length arrays at FPS frequency
            self.stations_lum = stations_array_lum
            self.time_lum = time_sampled_lum - time_sampled_lum[0]
            self.height_lum = ht_interpol(time_sampled_lum)
            self.luminosity = lum_interpol(time_sampled_lum) # after the integration
            self.absolute_magnitudes = -2.5*np.log10(self.luminosity/self.P_0m) # P_0m*(10 ** (obs.absolute_magnitudes/(-2.5)))

            # mag_sampled = mag_interpol(time_sampled_lum)
            self.stations_lag = stations_array_lag
            self.height_lag = ht_interpol(time_sampled_lag)
            self.time_lag = time_sampled_lag - time_sampled_lag[0]

            # Find the index closest to the first height without NaNs
            index = np.argmin(np.abs(self.leading_frag_height_arr[~np.isnan(self.leading_frag_height_arr)]
                                      - self.height_lag[0]))

            # Compute the theoretical lag (without noise)
            lag_no_noise = (self.leading_frag_length_arr - self.leading_frag_length_arr[index]) - \
                           (self.v_init*(self.time_arr - self.time_arr[index]))
            lag_no_noise -= lag_no_noise[index]

            # Interpolate only up to the first rise or the end of the leading fragment
            n_descent = leadingFragmentDescent(self)

            # Interpolate to align with observed height_lag
            self.lag = np.interp(self.height_lag, np.flip(self.leading_frag_height_arr[:n_descent]), np.flip(lag_no_noise[:n_descent])) + np.random.normal(loc=0, scale=self.noise_lag, size=len(time_sampled_lag))

            self.length = len_interpol(time_sampled_lag) 
            self.length = self.length - self.length[0]
            self.length = self.length + np.random.normal(loc=0, scale=self.noise_lag, size=len(time_sampled_lag))

            # velocity noise
            self.velocities = vel_interpol(time_sampled_lag) + np.random.normal(loc=0, scale=self.noise_vel, size=len(time_sampled_lag))
            
            # Make const behave like a dict
            if hasattr(self, 'const'):
                self.const = self.const.__dict__

            self.new_json_file_save = self._save_json_data()


    def mimicCameraFPS(self, time_visible, time_to_track, fps, station1, station2):
        """ Mimic the camera FPS by sampling the time array.
        
        Arguments:
            time_visible: [ndarray] Array of time steps where the meteor is visible.
            time_to_track: [float] Duration of tracking time to skip at start (simulating tracking delay).
            fps: [float] Frames per second of the camera.
            station1: [str] Name of the first station.
            station2: [str] Name of the second station.

        Return:
            time_sampled: [ndarray] Array of time steps sampled at the camera FPS.
            stations: [ndarray] Array of station names corresponding to `time_sampled`.

        """

        # Sample the time according to the FPS from one camera
        time_sampled_cam1 = np.arange(np.min(time_visible)+time_to_track, np.max(time_visible), 1.0/fps)

        # Simulate sampling of the data from a second camera, with a random phase shift
        time_sampled_cam2 = time_sampled_cam1 + np.random.uniform(-1.0/fps, 1.0/fps)

        # Ensure second camera does not start before time_visible[0]
        time_sampled_cam2 = time_sampled_cam2[time_sampled_cam2 >= np.min(time_visible)]

        # The second camera will only capture 50 - 100% of the data, simulate this
        cam2_portion = np.random.uniform(0.5, 1.0)
        cam2_start = np.random.uniform(0, 1.0 - cam2_portion)
        cam2_start_index = int(cam2_start*len(time_sampled_cam2))
        cam2_end_index = int((cam2_start + cam2_portion)*len(time_sampled_cam2))

        # Cut the cam2 time to the portion of the data it will capture
        time_sampled_cam2 = time_sampled_cam2[cam2_start_index:cam2_end_index]

        # Cut the time array to the length of the visible data
        time_sampled_cam2 = time_sampled_cam2[(time_sampled_cam2 >= np.min(time_visible)) 
                                            & (time_sampled_cam2 <= np.max(time_visible))]

        # Combine the two camera time arrays
        time_sampled = np.sort(np.concatenate([time_sampled_cam1, time_sampled_cam2]))

        # # find the index of the time_sampled_cam1 in time_sampled
        # index_cam1 = np.searchsorted(time_sampled,time_sampled_cam1)
        # find the index of the time_sampled_cam2 in time_sampled
        index_cam2 = np.searchsorted(time_sampled,time_sampled_cam2)
        # create a array with self.station[-1] for the length of time_sampled
        stations = np.array([station1]*len(time_sampled))
        # replace the values of the index_cam1 with self.stations[0]
        stations[index_cam2] = station2
        
        return time_sampled,stations


    def _save_json_data(self):
        """Save the object to a JSON file."""

        # Deep copy to avoid modifying the original object
        json_self_save = copy.deepcopy(self)

        # Convert all numpy arrays in `self2` to lists
        def convertToSerializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convertToSerializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convertToSerializable(v) for v in obj]
            elif isinstance(obj, Fragment):
                return convertToSerializable(obj.toDict())
            elif hasattr(obj, '__dict__'):  # Convert objects with __dict__
                return convertToSerializable(obj.__dict__)
            else:
                return obj  # Leave as is if it's already serializable

        serializable_dict = convertToSerializable(json_self_save.__dict__)

        # Define file path for saving
        json_file_save = os.path.splitext(self.file_name)[0] + "_with_noise.json"
        # check if the file exists if so give a _1, _2, _3, etc. at the end of the file name
        i_json = 1
        if os.path.exists(json_file_save):
            while os.path.exists(json_file_save):
                json_file_save = os.path.splitext(self.file_name)[0] + f"_{i_json}_with_noise.json"
                i_json += 1

        # update the file name
        self.file_name = json_file_save

        # Write to JSON file
        with open(json_file_save, 'w') as f:
            json.dump(serializable_dict, f, indent=4)

        print("Saved fit parameters with noise to:", json_file_save)

        return json_file_save



def defaultKillVelocity(velocities, time_data, v_init, window=9):
    """ Compute the velocity below which the simulated fragments are stopped. It has to be below the slowest
        velocity of the meteor, so that the simulation reaches every observed point. The fragments are stopped
        5 km/s below the slowest observed velocity. The point to point velocities are noisy and some can be
        much lower than the velocity of the meteor, so if the slowest of them is more than 10 km/s below the
        initial velocity, the slowest velocity is taken from their running median instead, and the fragments
        are stopped 5 km/s below it, but not lower than half of it, so that the grains of a strongly
        decelerating fireball are not simulated until they almost stop, which takes a long time.

    Arguments:
        velocities: [ndarray] Observed point to point velocities (m/s).
        time_data: [ndarray] Observed times of the velocities (s).
        v_init: [float] Initial velocity (m/s).

    Keyword arguments:
        window: [int] Number of points in the running median. 9 by default.

    Return:
        v_kill: [float] Velocity below which the fragments are stopped (m/s).
    """

    velocities = np.asarray(velocities, dtype=np.float64)
    v_min = np.nanmin(velocities)

    # Stop 5 km/s below the slowest velocity of a meteor which slows down by less than 10 km/s
    if v_min >= v_init - 10000:
        v_kill = v_min - 5000

    else:

        # Take the slowest velocity from the running median of the velocities in time, which is not affected
        #   by a few noisy points
        velocities_sorted = velocities[np.argsort(time_data)]
        half_window = window//2
        v_slow = np.nanmin([np.nanmedian(velocities_sorted[max(i - half_window, 0):i + half_window + 1]) \
            for i in range(len(velocities_sorted))])

        # Stop 5 km/s below the slowest velocity, but not lower than half of it
        v_kill = max(v_slow - 5000, v_slow/2)

    # Keep the velocity positive
    if v_kill < 0:
        v_kill = 1.0


    return v_kill
