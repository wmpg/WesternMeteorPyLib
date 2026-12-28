""" Times, heights, speeds and dynamic pressures of the flares of a meteor, flagged in its ECSV files.

Every flare point is placed on the solved trajectory of the main fragment, with its uncertainty from the Monte
Carlo runs and the duration of a frame. A point used in the trajectory is where its line of sight passes
closest to it, and a point not used is only a time. The flares of different stations are then compared, to
propose the flares of the event.
"""

from __future__ import print_function, division, absolute_import

import copy

import numpy as np

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.GenericFunctions import pointsToUse
from wmpl.Trajectory.FragmentTrajectories import addToReport, appliedTimeOffsets, mainDragFit, \
    originalPicksTrajectory, saveWithOriginalPicks, solverStationIDs, updateKML
from wmpl.Trajectory.Trajectory import ObservedPoints
from wmpl.Utils.AtmosphereDensity import getAtmDensity_vect
from wmpl.Utils.Math import vectNorm
from wmpl.Utils.TrajConversions import cartesian2Geo, equatorialCoordJ2000ToDate_vect, jd2Date


# Real error of the time offset the solver estimates between two stations, from simulations (s)
FLARE_TIME_OFFSET_ERROR = 0.007



def loadFlares(ecsv_paths):
    """ Load the observations of the main fragment from ECSV files, and their points flagged as flares.

    Arguments:
        ecsv_paths: [list] List of paths to ECSV files.

    Return:
        (flare_meteors, input_meteors):
            - flare_meteors: [list] MeteorObservation objects with only the points flagged as flares, used in
                the trajectory or not. Their positions among the points of the file in time are in flare_rows.
            - input_meteors: [list] MeteorObservation objects with all points, which the main trajectory is
                solved from.
    """

    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)

    flare_meteors = []
    for meteor in input_meteors:

        flare_rows = np.flatnonzero(meteor.flare_data)
        if len(flare_rows) == 0:
            continue

        # Keep only the points flagged as flares
        flare_meteor = copy.copy(meteor)
        for name in ('time_data', 'ra_data', 'dec_data', 'ignore_list'):
            setattr(flare_meteor, name, getattr(meteor, name)[flare_rows])

        flare_meteor.flare_rows = flare_rows
        flare_meteors.append(flare_meteor)

    return flare_meteors, input_meteors



def frameDuration(meteor):
    """ Compute the duration of a frame of an observation, from its frame numbers if its file gives them, or
        else from the time between its points.

    Arguments:
        meteor: [MeteorObservation object] Observation from loadECSVs().

    Return:
        [float] Median duration of a frame (s).
    """

    time_steps = np.diff(meteor.time_data)

    # Take the time per frame between the points with increasing frame numbers
    frame_steps = np.diff(meteor.frame_numbers)
    valid = np.isfinite(frame_steps) & (frame_steps > 0)
    if np.any(valid):
        return float(np.median(time_steps[valid]/frame_steps[valid]))

    return float(np.median(time_steps))



def mainMotion(traj, drag_fit=None, time_diffs=None):
    """ Get the motion of the main fragment on a solution of its trajectory. It is that of the drag fit of the
        solution with the original picks, moved by a straight line in time fitted to the differences between
        the points of this solution and it, so one drag fit serves all Monte Carlo runs.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, or one of its Monte Carlo runs.

    Keyword arguments:
        drag_fit: [DragFit object] Drag fit of the solution with the original picks, see mainDragFit(). None
            by default, in which case the motion is interpolated between the points.
        time_diffs: [dict] Time offsets of station IDs to add to the applied ones (s), see projectPoints().
            None by default.

    Return:
        [function] The ECI coordinates (m) of the main fragment at the given Julian dates, one row per date,
            NaN where the drag fit does not reach, or outside the points without it.
    """

    # Take the used points of this solution, at their times with its time offsets
    main_obs = [obs for obs in traj.observations if not obs.ignore_station]
    main_jd = np.concatenate([obs.JD_data[obs.ignore_list == 0] \
        + (time_diffs or {}).get(str(obs.station_id), 0.0)/86400 for obs in main_obs])
    main_eci = np.concatenate([obs.model_eci[obs.ignore_list == 0] for obs in main_obs])


    def pointsAt(jd):
        """ Interpolate the ECI coordinates between the points at the given Julian dates (m). """

        order = np.argsort(main_jd)

        return np.column_stack([np.interp(jd, main_jd[order], main_eci[order, i], left=np.nan, \
            right=np.nan) for i in range(3)])


    if drag_fit is None:
        return pointsAt


    def dragFitAt(jd):
        """ Compute the ECI coordinates of the drag fit at the given Julian dates (m). """

        return drag_fit.eciAtLength(drag_fit.lengthAtTime((jd - drag_fit.traj.jdt_ref)*86400))


    # Fit the differences of the points from the drag fit
    diff = main_eci - dragFitAt(main_jd)
    known = np.all(np.isfinite(diff), axis=1)
    coeffs = np.polyfit((main_jd[known] - traj.jdt_ref)*86400, diff[known], 1)


    def movedFitAt(jd):
        """ Compute the ECI coordinates of the drag fit moved to the points at the given Julian dates (m). """

        t = (jd - traj.jdt_ref)*86400

        return dragFitAt(jd) + np.column_stack([np.polyval(coeffs[:, i], t) for i in range(3)])


    return movedFitAt



def projectPoints(traj, meteors, input_meteors, drag_fit=None, noise_sigma=None, ang_res_std=None, \
    time_diffs=None):
    """ Project points, e.g. those of the flares or of another fragment, on a solved trajectory as the solver
        does with its own points, at their times corrected by the time offset the trajectory applied to their
        station.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, or one of its Monte Carlo runs.
        meteors: [list] MeteorObservation objects with the points, from loadFlares() or loadECSVs().
        input_meteors: [list] Observations the trajectory was solved from, from loadECSVs().

    Keyword arguments:
        drag_fit: [DragFit object] Drag fit of the main fragment, for where it was at the time of every point
            (see mainMotion()). None by default, in which case that is only known between its points.
        noise_sigma: [float] Add Gaussian noise of this many times the angular residual of the station to
            the lines of sight, as in the Monte Carlo runs of the solver. None by default, for no noise.
        ang_res_std: [dict] Angular residual of every station ID (rad), used with noise_sigma. None by
            default.
        time_diffs: [dict] Time offsets of station IDs to add to the applied ones (s), e.g. those a Monte
            Carlo run estimated. None by default.

    Return:
        [dict] For the key (ecsv_file, index) of every point of a station in the trajectory:
            - station_id, ecsv_file, and row, its position in time among the points of the main fragment in
                the file (see loadFlares(), None if not known).
            - jd (corrected time), used (in the trajectory) and frame_dt (duration of a frame, s).
            - stat (station) and los (line of sight), ECI vectors.
            - eci, the ECI coordinates of the point of the trajectory closest to the line of sight (m), and
                its ht (m above sea level), lat and lon (rad).
            - eci_time, ht_time, lat_time and lon_time, the same for the point of the trajectory at the time
                of the point.
    """

    offsets = appliedTimeOffsets(traj, input_meteors)
    station_ids = dict(zip([meteor.ecsv_file for meteor in input_meteors], solverStationIDs(input_meteors)))
    frame_dts = {meteor.ecsv_file: frameDuration(meteor) for meteor in input_meteors}

    # Correct the points for the refraction of the meteor if the solver corrected its own
    refraction_applied = any([getattr(obs, 'meteor_refraction_applied', False) for obs in traj.observations])

    point_obs, obs_meteors = [], []
    for meteor in meteors:

        if meteor.ecsv_file not in offsets:
            continue

        # Times from the reference time of the trajectory, with the time offset of the station
        t_rel = (meteor.jdt_ref - traj.jdt_ref)*86400 + np.array(meteor.time_data) + offsets[meteor.ecsv_file]
        if time_diffs is not None:
            t_rel += time_diffs.get(station_ids[meteor.ecsv_file], 0.0)

        # Precess and nutate to the epoch of date, as for the solver
        ra, dec = equatorialCoordJ2000ToDate_vect(np.zeros_like(meteor.ra_data) + traj.jdt_ref, \
            meteor.ra_data, meteor.dec_data)

        # Take the times the R.A./Dec. were computed at, as the solver does
        radec_jd = None
        if meteor.radec_per_point:
            radec_jd = meteor.jdt_ref + np.array(meteor.time_data)/86400.0

        obs = ObservedPoints(traj.jdt_ref, ra, dec, t_rel, meteor.latitude, meteor.longitude, meteor.height, \
            1, station_id=station_ids[meteor.ecsv_file], radec_jd=radec_jd)

        # Raise the lines of sight as the solver does, with their distances to its line
        if refraction_applied:
            obs.refraction_scale = getattr(meteor, 'refraction_scale', None)
            traj_points = copy.copy(traj)
            traj_points.observations, traj_points.meastype = [obs], 1
            traj_points.correctMeteorRefraction(np.r_[traj.state_vect_mini, traj.radiant_eci_mini])

        # Add noise to the lines of sight as the Monte Carlo runs of the solver do
        if noise_sigma is not None:

            sigma = noise_sigma*abs(ang_res_std.get(str(obs.station_id), np.nan))
            if not (sigma >= 0):
                sigma = np.radians(1)

            for i, rhat in enumerate(obs.meas_eci_los):
                rhat = vectNorm(rhat)
                uhat = vectNorm(np.cross(rhat, np.array([0.0, 0.0, 1.0])))
                vhat = vectNorm(np.cross(uhat, rhat))
                obs.meas_eci_los[i] = vectNorm(rhat + np.random.normal(0, sigma)*uhat \
                    + np.random.normal(0, sigma)*vhat)

        point_obs.append(obs)
        obs_meteors.append(meteor)

    if not point_obs:
        return {}

    # Project the points with the observations of the trajectory, on a copy of it
    traj_copy = copy.copy(traj)
    observations = copy.deepcopy(traj.observations) + point_obs
    traj_copy.calcECIEqAltAz(traj.state_vect_mini, traj.radiant_eci_mini, observations)
    traj_copy.calcLLA(traj.state_vect_mini, traj.radiant_eci_mini, observations)

    # Get the motion of the main fragment, for the points of the trajectory at the times of the given ones
    eciAt = mainMotion(traj, drag_fit=drag_fit, time_diffs=time_diffs)

    projected = {}
    for meteor, obs in zip(obs_meteors, point_obs):

        eci_time = eciAt(obs.JD_data)
        rows = getattr(meteor, 'flare_rows', None)

        for i, used in enumerate(pointsToUse(meteor)):

            lat_time, lon_time, ht_time = cartesian2Geo(obs.JD_data[i], *eci_time[i])

            projected[(meteor.ecsv_file, i)] = {'station_id': str(obs.station_id), \
                'ecsv_file': meteor.ecsv_file, 'row': None if (rows is None) else int(rows[i]), \
                'jd': obs.JD_data[i], 'used': bool(used), 'frame_dt': frame_dts[meteor.ecsv_file], \
                'stat': np.array(obs.stat_eci_los[i]), 'los': np.array(obs.meas_eci_los[i]), \
                'eci': np.array(obs.model_eci[i]), 'ht': obs.model_ht[i], 'lat': obs.model_lat[i], \
                'lon': obs.model_lon[i], 'eci_time': eci_time[i], 'ht_time': ht_time, \
                'lat_time': lat_time, 'lon_time': lon_time}

    return projected



def runTimeOffsets(mc_traj, traj):
    """ Get the time offsets a Monte Carlo run estimated but did not apply to the times of its observations,
        none for the solution with the original picks among the runs (see projectPoints()).

    Arguments:
        mc_traj: [Trajectory object] One of the Monte Carlo runs.
        traj: [Trajectory object] The solution with the original picks (see originalPicksTrajectory()).

    Return:
        [dict] {station ID: time offset (s)}.
    """

    # Recognize the solution with the original picks by its values
    same = np.array_equal(mc_traj.state_vect_mini, traj.state_vect_mini) \
        and np.array_equal(mc_traj.time_diffs_final, traj.time_diffs_final)

    return {str(obs.station_id): 0.0 if same else t_diff for obs, t_diff \
        in zip(mc_traj.observations, mc_traj.time_diffs_final)}



def groundSpeedFit(traj, drag_fit):
    """ Get the speed of the meteor relative to the ground along a solved trajectory from its drag fit, for
        the dynamic pressure.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        drag_fit: [DragFit object] Drag fit of the trajectory, from mainDragFit(), None if its motion could
            not be modelled.

    Return:
        (speedAt, speedStdAt):
            - speedAt: [function] The speed relative to the ground (m/s) at the given times from the reference
                time of the trajectory (s), NaN outside the drag fit.
            - speedStdAt: [function] The uncertainty of that speed from the covariance of the fit (m/s, see
                DragFit.motionStdAtTime()), from the noise of the points only.
            Both are None without the drag fit.
    """

    if drag_fit is None:
        return None, None

    # Take the Earth's rotation along the path off the inertial speeds of the fit
    v_rotation = 0.0
    if (traj.orbit is not None) and (getattr(traj.orbit, 'v_init_norot', None) is not None):
        v_rotation = traj.orbit.v_init - traj.orbit.v_init_norot


    def speedAt(t_rel):
        """ Compute the speed relative to the ground at the given times (m/s). """

        return drag_fit.velocityAtTime(np.atleast_1d(t_rel)) - v_rotation


    def speedStdAt(t_rel):
        """ Compute the uncertainty of the speed at the given times (m/s). """

        return drag_fit.motionStdAtTime(np.atleast_1d(t_rel))[0]


    return speedAt, speedStdAt



def flareHeights(traj, ecsv_paths, mc_trajs=None):
    """ Compute the times and heights of the points of the main fragment flagged as flares in ECSV files, on
        a solution of it (see projectPoints()), with their uncertainties from its Monte Carlo runs. A point
        not used in the trajectory takes the point of the trajectory at its time.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        ecsv_paths: [list] List of paths to ECSV files it was solved from.

    Keyword arguments:
        mc_trajs: [list] Its Monte Carlo runs, on which the flares are projected with the noise of the runs
            and the time offsets each run estimated (see runTimeOffsets()). Every run also shifts the speed
            of the drag fit within its uncertainty. None by default.

    Return:
        [list] Dictionaries of the flare points sorted by time, with the station_id, jd, t_rel (s from the
            reference time of the trajectory), ht (m above sea level), used, frame_dt (s), ht_rate (rate of
            change of the height of the trajectory, m/s), the uncertainties t_std (s) and ht_std (m), and
            their parts from the Monte Carlo runs, t_std_mc and ht_std_mc, None without the runs. Also the
            speed relative to the ground v (m/s, see groundSpeedFit()) and the dynamic pressure p (Pa), with
            v_std, v_std_mc, p_std and p_std_mc, None if the drag model could not be fitted.
    """

    flare_meteors, input_meteors = loadFlares(ecsv_paths)
    if not flare_meteors:
        return []

    # Fit the motion of this solution, for the points not used in it and for the dynamic pressure
    drag_fit = mainDragFit(traj)
    speedAt, speedStdAt = groundSpeedFit(traj, drag_fit)

    projected = projectPoints(traj, flare_meteors, input_meteors, drag_fit=drag_fit)


    def pressureAt(t_rel, ht, lat, lon, speed_shift=0.0):
        """ Compute the dynamic pressure (Pa), with the speed shifted by speed_shift, NaN without the fit. """

        if speedAt is None:
            return np.nan

        rho = getAtmDensity_vect(np.atleast_1d(lat), np.atleast_1d(lon), np.atleast_1d(ht), traj.jdt_ref)

        return float(rho[0]*(speedAt(t_rel)[0] + speed_shift)**2)


    # Note the stations which are not in the main trajectory
    for meteor in flare_meteors:
        if (meteor.ecsv_file, 0) not in projected:
            print("The flares of station {:s} are skipped, as it is not in the main trajectory: " \
                "{:s}".format(str(meteor.station_id), meteor.ecsv_file))

    # Leave out the points not used in the trajectory at times its motion does not reach
    for key, flare in list(projected.items()):
        if (not flare['used']) and (not np.isfinite(flare['ht_time'])):
            print("The flare of station {:s} at t = {:.2f} s is skipped, as the motion of the main " \
                "fragment is not known there".format(flare['station_id'], (flare['jd'] - traj.jdt_ref)*86400))
            del projected[key]

    # Collect the values of the flares in the Monte Carlo runs
    mc_values = {key: [] for key in projected}
    if mc_trajs:

        # Uncertainty of the speed of every flare point from the drag fit
        speed_std = {key: 0.0 for key in projected}
        if speedAt is not None:
            stds = speedStdAt(np.array([(flare['jd'] - traj.jdt_ref)*86400 for flare in projected.values()]))
            speed_std = {key: (float(std) if np.isfinite(std) else 0.0) for key, std in zip(projected, stds)}

        ang_res_std = {str(obs.station_id): obs.ang_res_std for obs in traj.observations}
        for mc_traj in mc_trajs:

            # Draw the shift of the speed of the run within the uncertainty of the drag fit
            speed_draw = np.random.normal(0, 1)

            mc_projected = projectPoints(mc_traj, flare_meteors, input_meteors, drag_fit=drag_fit, \
                noise_sigma=traj.mc_noise_std, ang_res_std=ang_res_std, \
                time_diffs=runTimeOffsets(mc_traj, traj))

            for key, flare in mc_projected.items():
                if key in mc_values:
                    ht, lat, lon = (flare['ht'], flare['lat'], flare['lon']) if flare['used'] \
                        else (flare['ht_time'], flare['lat_time'], flare['lon_time'])
                    t_rel = (flare['jd'] - traj.jdt_ref)*86400
                    speed_shift = speed_draw*speed_std[key]
                    speed = (float(speedAt(t_rel)[0]) + speed_shift) if (speedAt is not None) else np.nan
                    mc_values[key].append(((flare['jd'] - projected[key]['jd'])*86400, ht, \
                        pressureAt(t_rel, ht, lat, lon, speed_shift), speed))

    # Heights of the trajectory in time, to compare flares seen at different times
    used_obs = [obs for obs in traj.observations if not obs.ignore_station]
    traj_t = np.concatenate([obs.time_data[obs.ignore_list == 0] for obs in used_obs])
    traj_ht = np.concatenate([obs.model_ht[obs.ignore_list == 0] for obs in used_obs])

    flares = []
    for key, flare in projected.items():

        flare['t_rel'] = (flare['jd'] - traj.jdt_ref)*86400
        if not flare['used']:
            flare['ht'], flare['lat'], flare['lon'] = flare['ht_time'], flare['lat_time'], flare['lon_time']

        # Local rate of change of the height, from the points of the trajectory within 0.3 s
        near = np.abs(traj_t - flare['t_rel']) <= 0.3
        if np.sum(near) < 3:
            near = np.ones_like(traj_t, dtype=bool)
        flare['ht_rate'] = np.polyfit(traj_t[near], traj_ht[near], 1)[0]
        flare['t_std'] = flare['ht_std'] = flare['t_std_mc'] = flare['ht_std_mc'] = None

        # Speed and dynamic pressure, and how fast they change along the trajectory
        flare['v'] = flare['p'] = flare['p_std'] = flare['p_std_mc'] = None
        flare['v_std'] = flare['v_std_mc'] = None
        if speedAt is not None:
            flare['v'] = float(speedAt(flare['t_rel'])[0])
            flare['p'] = pressureAt(flare['t_rel'], flare['ht'], flare['lat'], flare['lon'])
            p_rate = (pressureAt(flare['t_rel'] + 0.01, flare['ht'] + 0.01*flare['ht_rate'], flare['lat'], \
                flare['lon']) - pressureAt(flare['t_rel'] - 0.01, flare['ht'] - 0.01*flare['ht_rate'], \
                flare['lat'], flare['lon']))/0.02
            v_rate = (speedAt(flare['t_rel'] + 0.01)[0] - speedAt(flare['t_rel'] - 0.01)[0])/0.02

        # Uncertainties from the Monte Carlo runs
        if len(mc_values[key]) > 1:
            values = np.array(mc_values[key])
            flare['t_std_mc'], flare['ht_std_mc'] = np.std(values[:, :2], axis=0)

            # Add the duration of the frame, as a uniform distribution in time and in height
            frame_std = flare['frame_dt']/np.sqrt(12)
            flare['t_std'] = np.hypot(flare['t_std_mc'], frame_std)
            flare['ht_std'] = np.hypot(flare['ht_std_mc'], flare['ht_rate']*frame_std)

            # The same for the dynamic pressure, from the runs in which it could be computed
            pressures = values[:, 2][np.isfinite(values[:, 2])]
            if (flare['p'] is not None) and np.isfinite(flare['p']) and (len(pressures) > 1):
                flare['p_std_mc'] = np.std(pressures)
                flare['p_std'] = np.hypot(flare['p_std_mc'], p_rate*frame_std) if np.isfinite(p_rate) \
                    else flare['p_std_mc']

            # The same for the speed
            speeds = values[:, 3][np.isfinite(values[:, 3])]
            if (flare['v'] is not None) and np.isfinite(flare['v']) and (len(speeds) > 1):
                flare['v_std_mc'] = np.std(speeds)
                flare['v_std'] = np.hypot(flare['v_std_mc'], v_rate*frame_std) if np.isfinite(v_rate) \
                    else flare['v_std_mc']

        # Leave out the speed and the pressure outside the drag fit
        if (flare['p'] is not None) and (not np.isfinite(flare['p'])):
            flare['v'] = flare['p'] = flare['v_std'] = flare['v_std_mc'] = None

        flares.append(flare)

    return sorted(flares, key=lambda flare: flare['jd'])



def timeReferenceStations(traj, mc_trajs=None):
    """ Find the stations whose time offsets a solution does not estimate, to whose clocks the times of all
        stations refer. That is the reference station, or the stations with fixed time offsets.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Keyword arguments:
        mc_trajs: [list] Its Monte Carlo runs, which estimate the time offsets even if the solution does not,
            and give the uncertainties of the times. None by default.

    Return:
        [list] Station IDs, empty if the time offsets were not estimated.
    """

    # Take the timing of the Monte Carlo runs, if any
    timing_traj = mc_trajs[0] if mc_trajs else traj
    stations_time_dict = getattr(timing_traj, 'stations_time_dict', None)
    if (not timing_traj.estimate_timing_vel) or (not stations_time_dict):
        return []

    return [str(station_id) for station_id, status in stations_time_dict.items() \
        if not isinstance(status, bool)]



def timeReferenceStr(ref_stations):
    """ Say which clocks the times of a report refer to.

    Arguments:
        ref_stations: [list] Stations whose clocks the times refer to, from timeReferenceStations(), or None.

    Return:
        [str] The sentence, empty if ref_stations is None.
    """

    if ref_stations is None:
        return ""

    if len(ref_stations) == 1:
        return "Times relative to the clock of the reference station {:s}, whose time offset is not\n" \
            "estimated: their absolute accuracy depends on how well it was synchronised (e.g. NTP, GPS).\n" \
            .format(ref_stations[0])

    if ref_stations:
        return "Times relative to the clocks of the stations with fixed time offsets, {:s}: their\n" \
            "absolute accuracy depends on how well those clocks were synchronised (e.g. NTP, GPS).\n" \
            .format(", ".join(ref_stations))

    return "The time offsets of the stations were not estimated: times from the clock of each station.\n"



def flareReport(flares, match_window=1.0, ref_stations=None):
    """ Report the flare points from flareHeights(), the flares of every station, and how the flares of
        different stations compare. The flares of a station are its flare points in consecutive rows of its
        file, or at most 1.5 frames apart if the rows are not known.

    Arguments:
        flares: [list] Flare points from flareHeights().

    Keyword arguments:
        match_window: [float] Largest time between the flares of two stations compared (s). 1 by default.
        ref_stations: [list] Stations whose clocks the times refer to, from timeReferenceStations(). The
            comparison of two stations not both among them adds FLARE_TIME_OFFSET_ERROR to the uncertainty
            of their times. None by default, to leave both out.

    Return:
        [str] The report.
    """

    def valueStr(value, std, fmt):
        """ Format a value with its uncertainty, if known. """

        return (fmt + " +/- " + fmt).format(value, std) if (std is not None) else fmt.format(value)


    def timeStr(jd):
        """ Format the time of a Julian date. """

        return jd2Date(jd, dt_obj=True).strftime("%H:%M:%S.%f")[:-3]


    def motionStr(flare):
        """ Format the speed and the dynamic pressure of a flare point, if known. """

        if flare.get('p') is None:
            return ""

        return ", v = {:s} km/s, p = {:s} kPa".format(speedStr(flare), pressureStr(flare))


    def speedStr(flare):
        """ Format the speed of a flare point in km/s, empty if not known. """

        if flare.get('v') is None:
            return ""

        return valueStr(flare['v']/1000, None if flare.get('v_std') is None else flare['v_std']/1000, \
            "{:.3f}")


    def pressureStr(flare):
        """ Format the dynamic pressure of a flare point in kPa, empty if not known. """

        if flare.get('p') is None:
            return ""

        return valueStr(flare['p']/1000, None if flare.get('p_std') is None else flare['p_std']/1000, \
            "{:.1f}")


    def sameFlare(prev, flare):
        """ Check whether a flare point is in the row after the previous flare point of its file, or without
            the rows, at most 1.5 frames after it.
        """

        if (prev.get('row') is None) or (flare.get('row') is None):
            return (flare['jd'] - prev['jd'])*86400 <= 1.5*flare['frame_dt']

        return (flare.get('ecsv_file') == prev.get('ecsv_file')) and (flare['row'] == prev['row'] + 1)


    # Flares of every station, from the flare points of each of its files in consecutive rows
    events = []
    for station_id in sorted(set(flare['station_id'] for flare in flares)):

        station_flares = [flare for flare in flares if flare['station_id'] == station_id]

        station_events = []
        for ecsv_file in list(dict.fromkeys(flare.get('ecsv_file') for flare in station_flares)):

            file_events = []
            for flare in [flare for flare in station_flares if flare.get('ecsv_file') == ecsv_file]:
                if file_events and sameFlare(file_events[-1][-1], flare):
                    file_events[-1].append(flare)
                else:
                    file_events.append([flare])

            station_events += file_events

        events += sorted(station_events, key=lambda event: event[0]['jd'])

    uncertain = any(flare['ht_std'] is not None for flare in flares)

    # Explain the report
    out_str = "\n"
    out_str += "Flares\n"
    out_str += "------\n"
    out_str += "Points flagged as flares, used in the trajectory or not, at the times of their frames\n"
    out_str += "corrected by the time offsets of their stations. Heights above sea level. A point used in\n"
    out_str += "the trajectory is projected on it. A point not used (trajectory_use = False) is only a\n"
    out_str += "time, as where it was clicked is not a measurement (e.g. a saturated flare in which the\n"
    out_str += "meteor cannot be seen): it takes the height of the trajectory at that time.\n"
    out_str += "The flares of a station are its flare points in consecutive rows of its file: a point not\n"
    out_str += "flagged as a flare between two flagged ones separates two flares.\n"
    out_str += timeReferenceStr(ref_stations)
    if uncertain:
        out_str += "Uncertainties (1 sigma) from projecting them on the Monte Carlo runs, and from the " \
            "duration\n"
        out_str += "of the frame the flare was seen in, at any time within it (in time, and in height as " \
            "the\n"
        out_str += "meteor descends during the frame).\n"
    else:
        out_str += "Without the Monte Carlo runs the times and heights have no uncertainties.\n"
    if any(flare.get('p') is not None for flare in flares):
        out_str += "Speeds v relative to the ground from a drag fit of the trajectory (wmpl.Utils.DragFit),\n"
        out_str += "and dynamic pressures p = rho*v^2 with the NRLMSISE air density, whose own error is not\n"
        out_str += "included.\n"
        if uncertain:
            out_str += "The uncertainty of the speed from the noise of the points, from the covariance\n"
            out_str += "of the drag fit, is drawn in every Monte Carlo run. The bias of the fit where the\n"
            out_str += "meteor fragments is not included.\n"
    out_str += "\n"

    # List the flares of every station
    out_str += "Flares of every station (t from the reference time of the trajectory):\n"
    for i, event in enumerate(events):
        used = sum(flare['used'] for flare in event)
        out_str += "{:2d}  {:12s} {:s}-{:s} UTC, {:d} point(s), {:s} used in the trajectory\n".format(i + 1, \
            event[0]['station_id'], timeStr(event[0]['jd']), timeStr(event[-1]['jd']), len(event), \
            "all" if used == len(event) else ("none" if used == 0 else "{:d}".format(used)))
        out_str += "      Begin: t = {:s} s, ht = {:s} km{:s}\n".format(valueStr(event[0]['t_rel'], \
            event[0]['t_std'], "{:.4f}"), valueStr(event[0]['ht']/1000, \
            None if event[0]['ht_std'] is None else event[0]['ht_std']/1000, "{:.3f}"), motionStr(event[0]))
        if len(event) > 1:
            out_str += "      End:   t = {:s} s, ht = {:s} km{:s}\n".format(valueStr(event[-1]['t_rel'], \
                event[-1]['t_std'], "{:.4f}"), valueStr(event[-1]['ht']/1000, \
                None if event[-1]['ht_std'] is None else event[-1]['ht_std']/1000, "{:.3f}"), \
                motionStr(event[-1]))

    out_str += "\n"

    # Give the speed and the dynamic pressure of every point, if any is known
    motion = any(flare.get('p') is not None for flare in flares)

    # List the flare points
    out_str += "Flare points:\n"
    out_str += "Flare  Station       Time (UTC)      t (s)                  Ht (km)               " \
        + ("{:18s}  {:20s}  ".format("v (km/s)", "p (kPa)") if motion else "") + "Used\n"
    for i, event in enumerate(events):
        for flare in event:
            motion_str = "{:18s}  {:20s}  ".format(speedStr(flare), pressureStr(flare)) if motion else ""
            out_str += "{:5d}  {:12s}  {:s}    {:21s}  {:20s}  {:s}{:s}\n".format(i + 1, \
                flare['station_id'], timeStr(flare['jd']), \
                valueStr(flare['t_rel'], flare['t_std'], "{:.4f}"), \
                valueStr(flare['ht']/1000, None if flare['ht_std'] is None else flare['ht_std']/1000, \
                "{:.3f}"), motion_str, "yes" if flare['used'] else "no")

    # Compare the flares of different stations, which need not be the same
    stations = sorted(set(event[0]['station_id'] for event in events))
    if len(stations) > 1:

        def compare(a, b):
            """ Compute the time between two flares (0 if their times overlap), and the difference of their
                heights at the same time, between their closest points in time, which are also returned.
            """

            gap = max(0.0, b[0]['t_rel'] - a[-1]['t_rel'], a[0]['t_rel'] - b[-1]['t_rel'])
            pa, pb = min(((fa, fb) for fa in a for fb in b), \
                key=lambda x: abs(x[1]['t_rel'] - x[0]['t_rel']))

            # Height of b at the time of a, along the trajectory
            dht = pb['ht'] - pa['ht'] - pa['ht_rate']*(pb['t_rel'] - pa['t_rel'])

            return gap, dht, pa, pb


        def pairTest(a, b):
            """ Compare two flares of different stations as compare() does, and weigh the time between them
                and the difference of their heights against their uncertainties. Return also both in sigma,
                and whether they are consistent at 3 sigma, None without the uncertainties.
            """

            gap, dht, pa, pb = compare(a, b)
            if (pa['t_std'] is None) or (pb['t_std'] is None):
                return gap, dht, None, None, None

            # Add the real error of the estimated time offsets, unless both stations are references
            offset_error = 0.0
            if ref_stations and not ((pa['station_id'] in ref_stations) \
                and (pb['station_id'] in ref_stations)):
                offset_error = FLARE_TIME_OFFSET_ERROR

            # Uncertainties of the time between them, and of the heights at the same time without the frames
            t_sig = np.sqrt(pa['t_std']**2 + pb['t_std']**2 + offset_error**2)
            ht_sig = np.sqrt(pa['ht_std_mc']**2 + pb['ht_std_mc']**2 \
                + (pa['ht_rate']**2)*(pa['t_std_mc']**2 + pb['t_std_mc']**2 + offset_error**2))

            # Take a frame of the slower camera off the time between the flares
            t_dist = max(gap - max(pa['frame_dt'], pb['frame_dt']), 0.0)

            consistent = (t_dist <= 3*t_sig) and (abs(dht) <= 3*ht_sig)

            return gap, dht, t_dist/t_sig, abs(dht)/ht_sig, consistent


        out_str += "\n"
        out_str += "Flares of different stations compared, each one with the closest one in time of every " \
            "other\n"
        out_str += "station: the time between them (none if their times overlap; the time uncertainty " \
            "includes a\n"
        out_str += "frame of each camera) and the difference of their heights at the same time. Between\n"
        out_str += "points not used in the trajectory, whose heights are those of the trajectory, only the\n"
        out_str += "times count. Two cameras can mark the same flare a frame apart, e.g. as it lasts longer\n"
        out_str += "than a frame, so one frame of the slower camera is taken off the time between them\n"
        out_str += "before it is weighed against its uncertainty.\n"
        if ref_stations and any(station_id not in ref_stations for station_id in stations):
            out_str += "The uncertainty of the time between two stations also includes the real error of\n"
            out_str += "the time offsets the solver estimated, {:.0f} ms, measured in simulations, far\n" \
                .format(1000*FLARE_TIME_OFFSET_ERROR)
            out_str += "above the uncertainty of their fit.\n"

        # Compare every flare with the closest flare of every other station
        compared = set()
        for i, event in enumerate(events):
            for station_id in stations:

                if station_id == event[0]['station_id']:
                    continue

                others = [j for j, other in enumerate(events) if other[0]['station_id'] == station_id]
                j = min(others, key=lambda j: (compare(event, events[j])[0], \
                    abs(compare(event, events[j])[3]['t_rel'] - compare(event, events[j])[2]['t_rel'])))
                gap, dht, pa, pb = compare(event, events[j])

                if gap > match_window:
                    out_str += "{:2d} {:s}: no flare of {:s} within {:.1f} s\n".format(i + 1, \
                        event[0]['station_id'], station_id, match_window)
                    continue

                # Compare every two flares once
                if (min(i, j), max(i, j)) in compared:
                    continue
                compared.add((min(i, j), max(i, j)))

                line = "{:2d} {:s} - {:2d} {:s}: {:s}, heights {:+.3f} km apart".format(i + 1, \
                    event[0]['station_id'], j + 1, station_id, \
                    "times overlap" if gap == 0 else "{:.3f} s apart".format(gap), dht/1000)

                _, _, t_sigma, ht_sigma, consistent = pairTest(event, events[j])
                if consistent is not None:
                    line += " ({:.1f} and {:.1f} sigma): {:s}".format(t_sigma, ht_sigma, \
                        "consistent" if consistent else "NOT consistent, different flares?")

                out_str += line + "\n"

        out_str += eventFlaresStr(events, pairTest, valueStr, speedStr, pressureStr)

    return out_str



def joinFlares(events, consistent):
    """ Join the flares of different stations taken as the same flare of the event. Two flares are linked if
        each one is the only consistent flare of its station for the other. A flare consistent with several
        flares of a station, and the flares of a group with two flares of one station, are ambiguous.

    Arguments:
        events: [list] Flares of the stations, each a list of flare points with their station_id.
        consistent: [function] consistent(i, j) says whether the flares i and j of two stations are
            consistent.

    Return:
        (groups, ambiguous):
            - groups: [list] Flares of the event, each a list of the indices of its flares in events, sorted
                by the time of their first point.
            - ambiguous: [dict] For the index of every ambiguous flare, the indices of the flares it could be.
    """

    stations = [event[0]['station_id'] for event in events]

    # The consistent flares of every flare in every other station
    matches = {}
    for i in range(len(events)):
        for j in range(len(events)):
            if (stations[i] != stations[j]) and consistent(i, j):
                matches.setdefault((i, stations[j]), []).append(j)

    # Link the flares which are the only consistent flare of each other in their stations
    parent = list(range(len(events)))


    def root(i):
        """ Find the root of the group of a flare. """

        while parent[i] != i:
            i = parent[i]

        return i


    ambiguous = {}
    for (i, station_id), others in matches.items():

        # A flare and the flares it could be are all ambiguous
        if len(others) > 1:
            ambiguous.setdefault(i, set()).update(others)
            for j in others:
                ambiguous.setdefault(j, set()).add(i)
            continue

        j = others[0]
        if matches.get((j, stations[i])) == [i]:
            parent[root(i)] = root(j)

    groups = {}
    for i in range(len(events)):
        groups.setdefault(root(i), []).append(i)

    # Leave alone the flares of a group with two flares of one station
    joined = []
    for group in groups.values():

        group_stations = [stations[i] for i in group]
        if len(set(group_stations)) < len(group_stations):
            for i in group:
                ambiguous.setdefault(i, set()).update(j for j in group if j != i)
                joined.append([i])

        else:
            joined.append(sorted(group, key=lambda i: events[i][0]['jd']))

    joined = sorted(joined, key=lambda group: min(events[i][0]['jd'] for i in group))

    return joined, {i: sorted(others) for i, others in ambiguous.items()}



def eventFlaresStr(events, pairTest, valueStr, speedStr, pressureStr):
    """ Report the flares of the event proposed by joinFlares() from the comparison of the flares of different
        stations, with the values of the first point of each one in time among its stations.

    Arguments:
        events: [list] Flares of the stations, each a list of flare points.
        pairTest: [function] Comparison of two flares of different stations in flareReport().
        valueStr: [function] Formats a value with its uncertainty.
        speedStr: [function] Formats the speed of a flare point.
        pressureStr: [function] Formats the dynamic pressure of a flare point.

    Return:
        [str] The report, which says that the flares are not joined without the uncertainties.
    """

    out_str = "\n"

    tests = {(i, j): pairTest(events[i], events[j]) for i in range(len(events)) for j in range(len(events)) \
        if events[i][0]['station_id'] != events[j][0]['station_id']}
    if any(test[4] is None for test in tests.values()):
        out_str += "Without the Monte Carlo runs the flares of different stations are not joined.\n"
        return out_str

    groups, ambiguous = joinFlares(events, lambda i, j: tests[(i, j)][4])


    def onePointApart(indices):
        """ Find the pairs of the given flares of one file with a single point not flagged between them. """

        pairs = []
        for a in indices:
            for b in indices:
                last, first = events[a][-1], events[b][0]
                if (last.get('row') is not None) and (first.get('row') is not None) \
                    and (last.get('ecsv_file') == first.get('ecsv_file')) \
                    and (first['row'] - last['row'] == 2):
                    pairs.append((a, b))

        return pairs


    motion = any(flare.get('p') is not None for event in events for flare in event)

    out_str += "Flares of the event, proposed from the comparison above: two flares of different stations\n"
    out_str += "are taken as the same flare when they are consistent and each one is the only consistent\n"
    out_str += "flare of its station for the other. A flare consistent with two or more flares of another\n"
    out_str += "station is left alone as ambiguous, and so are the flares of a group that would hold two\n"
    out_str += "flares of one station. The values are those of the first point of the flare in time among\n"
    out_str += "its stations, the earliest any camera saw it.\n"
    out_str += " #  t (s)                  Ht (km)               " \
        + ("{:18s}  {:s}".format("v (km/s)", "p (kPa)") if motion else "") + "\n"

    for k, group in enumerate(groups):

        # Take the first point in time among the stations (see Docs/Trajectory.md)
        first = min((events[i][0] for i in group), key=lambda flare: flare['jd'])
        ht_std = None if first['ht_std'] is None else first['ht_std']/1000
        motion_str = "{:18s}  {:s}".format(speedStr(first), pressureStr(first)) if motion else ""
        out_str += "{:2d}  {:21s}  {:20s}  {:s}".format(k + 1, valueStr(first['t_rel'], first['t_std'], \
            "{:.4f}"), valueStr(first['ht']/1000, ht_std, "{:.3f}"), motion_str).rstrip() + "\n"

        names = ["{:d} {:s}".format(i + 1, events[i][0]['station_id']) for i in group]

        # Flares seen by one station, alone or ambiguous
        if len(group) == 1:
            i = group[0]
            line = "      Flare {:s} only".format(names[0])
            if i in ambiguous:
                line += ", ambiguous: it could be flare(s) {:s}".format(", ".join(["{:d} {:s}".format(j + 1, \
                    events[j][0]['station_id']) for j in ambiguous[i]]))
            out_str += line + "\n"

            # Two of the flares it could be may be one flare split by a frame left unflagged
            for a, b in onePointApart(ambiguous.get(i, [])):
                out_str += ("      Flares {:d} and {:d} of {:s} are one point apart: if they are one " \
                    + "flare, flag the point between them\n").format(a + 1, b + 1, events[a][0]['station_id'])

            continue

        # Compare the beginnings of the flare at its stations
        begins = [events[i][0]['t_rel'] for i in group]
        frame_dt = max(events[i][0]['frame_dt'] for i in group)
        t_sigma = max(tests[(i, j)][2] for i in group for j in group if tests.get((i, j)) is not None)
        line = "      Flares {:s}: beginnings {:.1f} frames apart, up to {:.1f} sigma in time".format( \
            ", ".join(names), (max(begins) - min(begins))/frame_dt, t_sigma)

        # How far apart the pressures at the beginnings are
        pressures = [events[i][0]['p'] for i in group if events[i][0].get('p') is not None]
        if len(pressures) > 1:
            line += ", pressures {:.0f} % apart".format(100*(max(pressures) - min(pressures))/min(pressures))

        out_str += line + "\n"

    return out_str



def processFlares(traj, ecsv_paths, save_kml=False, kml_measured=False):
    """ Report the flares of the main fragment flagged in ECSV files. The report is printed and added to the
        saved one, and the flares are kept in the saved solution and added to its 3D KML if it was asked for.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        save_kml: [bool] Save the 3D KML again with the flares. False by default.
        kml_measured: [bool] Whether the 3D KML has the measured points. False by default.

    Return:
        [list] Flare points from flareHeights(), empty without flares.
    """

    # Use the solution with the original picks, which the saved report describes
    traj_orig = originalPicksTrajectory(traj)
    mc_trajs = getattr(traj, 'mc_traj_list', None)

    flares = flareHeights(traj_orig, ecsv_paths, mc_trajs=mc_trajs)
    if not flares:
        return []

    addToReport(traj, flareReport(flares, ref_stations=timeReferenceStations(traj_orig, mc_trajs=mc_trajs)))

    # Keep the flares in the saved solution
    traj_orig = saveWithOriginalPicks(traj, flares=flares)

    if save_kml:
        updateKML(traj_orig, measured=kml_measured, flares=flares)

    return flares
