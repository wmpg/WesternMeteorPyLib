""" Times, heights, speeds and dynamic pressures of the flares of a meteor, flagged in its ECSV files.

Every flare point is placed on the solved trajectory of the main fragment, with its uncertainty from the Monte
Carlo runs and the duration of a frame. A point used in the trajectory is where the solver put it, and a point
not used is only a time. The flares of different stations are joined by their times.
"""

from __future__ import print_function, division, absolute_import

import numpy as np

from wmpl.Formats.ECSV import loadECSVs
from wmpl.Formats.GenericFunctions import flareStarts
from wmpl.Trajectory.FragmentTrajectories import addToReport, mainDragFit, monteCarloRuns, \
    originalPicksTrajectory, saveWithOriginalPicks, solvedObservations, updateKML
from wmpl.Utils.FragmentFlight import lengthPerRadian, pickNoise, stationNoise
from wmpl.Utils.Physics import dynamicPressure
from wmpl.Utils.TrajConversions import cartesian2Geo, jd2Date


# Largest time between the flares of two stations which are the same flare of the meteor (frames of the slower
#   camera), unless it is given in seconds
FLARE_JOIN_FRAMES = 2.0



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



def joinFlares(flares, join_time=None):
    """ Join the flare points into the flares of the meteor, by their times. The points of a station in
        consecutive rows of its file are one flare, so a point not flagged separates two, and so does a
        long time without points (see flareStarts()). The flares of different stations are the same one if
        they are at most FLARE_JOIN_FRAMES apart in time.

    Arguments:
        flares: [list] Flare points from flareHeights(). Each one gets the number of its flare, from 1 on in
            the order of time.

    Keyword arguments:
        join_time: [float] Largest time between the flares of two stations which are the same one (s). None
            by default, for FLARE_JOIN_FRAMES.
    """

    # Join the points of every file in consecutive rows
    station_flares = []
    for flare in sorted(flares, key=lambda flare: (flare['ecsv_file'], flare['row'])):

        prev = station_flares[-1][-1] if station_flares else {'ecsv_file': None}
        if (flare['ecsv_file'] == prev['ecsv_file']) and (flare['row'] == prev['row'] + 1) \
            and (not flare['starts']):
            station_flares[-1].append(flare)
        else:
            station_flares.append([flare])

    # Join every flare to the previous one of the meteor, unless its station already has a flare in it
    joined = []
    for points in sorted(station_flares, key=lambda points: points[0]['t_rel']):

        prev = joined[-1] if joined else []
        gap = points[0]['t_rel'] - max([flare['t_rel'] for flare in prev], default=-np.inf)
        max_gap = join_time
        if max_gap is None:
            max_gap = FLARE_JOIN_FRAMES*max(flare['frame_dt'] for flare in prev + points)

        if (gap <= max_gap) \
            and (points[0]['ecsv_file'] not in [flare['ecsv_file'] for flare in prev]):
            prev += points
        else:
            joined.append(points)

        for flare in points:
            flare['number'] = len(joined)



def flareHeights(traj, ecsv_paths, mc_trajs=None, join_time=None):
    """ Compute the times and heights of the points of the main fragment flagged as flares in ECSV files, on
        a solution of it, with their uncertainties from its Monte Carlo runs. A point used in the trajectory
        is where the solver put it, and a point not used is where the drag fit of the trajectory was at its
        time.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        ecsv_paths: [list] List of paths to ECSV files it was solved from.

    Keyword arguments:
        mc_trajs: [list] Its Monte Carlo runs. None by default.
        join_time: [float] Largest time between the flares of two stations which are the same one (s), see
            joinFlares(). None by default.

    Return:
        [list] Dictionaries of the flare points sorted by time, empty if there are none or if the motion of
            the main fragment could not be modelled, with:
            - number, the flare of the meteor the point belongs to (see joinFlares()).
            - station_id, ecsv_file, row (position among the points of the file) and used (in the trajectory).
            - starts, True for the first point of a flare of the station (see flareStarts()).
            - jd, t_rel (s from the reference time of the trajectory) and frame_dt (duration of a frame, s).
            - ht (m above sea level), lat and lon (rad).
            - v, the speed relative to the ground (m/s), and p, the dynamic pressure (Pa).
            - t_std, ht_std, v_std and p_std, their uncertainties with the frame, None without the runs.
    """

    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)
    flare_meteors = [meteor for meteor in input_meteors if np.any(meteor.flare_data)]
    if not flare_meteors:
        return []

    drag_fit = mainDragFit(traj)
    if drag_fit is None:
        print("The flares are not reported, as the motion of the main fragment is not known")
        return []

    solved = solvedObservations(traj, input_meteors)
    noise = pickNoise(drag_fit)[0] if mc_trajs else {}

    # Move the heights of the drag fit to the points of every Monte Carlo run, by a straight line in time
    runs = []
    for mc_traj in (mc_trajs or []):

        used_obs = [obs for obs in mc_traj.observations if not obs.ignore_station]
        times = np.concatenate([obs.JD_data[obs.ignore_list == 0] - traj.jdt_ref for obs in used_obs])*86400
        hts = np.concatenate([obs.model_ht[obs.ignore_list == 0] for obs in used_obs])
        shift = hts - drag_fit.heightAtTime(times)
        known = np.isfinite(shift)
        runs.append((solvedObservations(mc_traj, input_meteors), np.polyfit(times[known], shift[known], 1)))


    def motionAt(times, jd, lat, lon):
        """ Compute the height (m), the speed relative to the ground (m/s) and the dynamic pressure (Pa) of
            the drag fit at the given times.
        """

        hts = drag_fit.heightAtTime(times)
        speeds = drag_fit.groundVelocityAtLength(drag_fit.lengthAtTime(times))

        return np.array([hts, speeds, dynamicPressure(lat, lon, hts, jd, speeds)])


    flares = []
    for meteor in flare_meteors:

        if meteor.ecsv_file not in solved:
            print("The flares of station {:s} are skipped, as it is not in the main trajectory: " \
                "{:s}".format(str(meteor.station_id), meteor.ecsv_file))
            continue

        obs = solved[meteor.ecsv_file]
        frame_dt = frameDuration(meteor)

        # Leave out the points not used in the trajectory at times the drag fit does not reach
        rows = np.flatnonzero(meteor.flare_data)
        starts = flareStarts(meteor)
        t_rel = (obs.JD_data[rows] - traj.jdt_ref)*86400
        used = obs.ignore_list[rows] == 0
        known = used | np.isfinite(drag_fit.heightAtTime(t_rel))
        for t in t_rel[~known]:
            print("The flare of station {:s} at t = {:.2f} s is skipped, as the motion of the main " \
                "fragment is not known there".format(str(obs.station_id), t))

        rows, t_rel, used = rows[known], t_rel[known], used[known]
        if len(rows) == 0:
            continue

        # Take the points of the solver, and those of the drag fit for the ones not used
        jd = obs.JD_data[rows]
        length = drag_fit.lengthAtTime(t_rel)
        eci = np.where(used[:, None], obs.model_eci[rows], drag_fit.eciAtLength(length))
        lat, lon, ht = np.array([cartesian2Geo(*point) for point in np.column_stack([jd, eci])]).T
        v = drag_fit.groundVelocityAtLength(length)
        p = dynamicPressure(lat, lon, ht, jd, v)

        stds = [[None]*len(rows)]*4
        if len(runs) > 1:

            # Scatter of the times and of the heights in the runs
            run_obs = [(run_solved[meteor.ecsv_file], shift) for run_solved, shift in runs \
                if meteor.ecsv_file in run_solved]
            run_t = np.array([(mc_obs.JD_data[rows] - traj.jdt_ref)*86400 for mc_obs, _ in run_obs])
            run_ht = np.array([np.where(used, mc_obs.model_ht[rows], drag_fit.heightAtTime(times) \
                + np.polyval(shift, times)) for (mc_obs, shift), times in zip(run_obs, run_t)])
            t_std, ht_std = np.std(run_t, axis=0), np.std(run_ht, axis=0)

            # Change of the height, of the speed and of the pressure during a frame
            frame_change = np.abs(motionAt(t_rel + frame_dt/2, jd, lat, lon) \
                - motionAt(t_rel - frame_dt/2, jd, lat, lon))

            # Add the noise of the picks along the path, which the runs do not have, to the heights
            own_noise, drift = stationNoise(noise, str(obs.station_id))
            path_noise = traj.mc_noise_std*np.hypot(max(own_noise, obs.ang_res_std), drift) \
                *lengthPerRadian(traj, obs)[rows]
            descent = frame_change[0]/frame_dt
            ht_std = np.hypot(ht_std, used*path_noise*descent/drag_fit.velocityAtTime(t_rel))

            # Move the pressure by the errors of the height and of the speed
            v_std = drag_fit.motionStdAtTime(t_rel)[0]
            p_std = np.hypot(dynamicPressure(lat, lon, ht + ht_std, jd, v) - p, \
                dynamicPressure(lat, lon, ht, jd, v + v_std) - p)

            # Add the frame, in which the flare was at any time
            stds = [np.hypot(std, change/np.sqrt(12)) for std, change in zip((t_std, ht_std, v_std, p_std), \
                (frame_dt,) + tuple(frame_change))]

        for i, row in enumerate(rows):
            flares.append({'station_id': str(obs.station_id), 'ecsv_file': meteor.ecsv_file, \
                'row': int(row), 'starts': bool(starts[row]), 'used': bool(used[i]), 'jd': jd[i], \
                't_rel': t_rel[i], 'frame_dt': frame_dt, 'ht': ht[i], 'lat': lat[i], 'lon': lon[i], \
                'v': v[i], 'p': p[i], \
                't_std': stds[0][i], 'ht_std': stds[1][i], 'v_std': stds[2][i], 'p_std': stds[3][i]})

    joinFlares(flares, join_time=join_time)

    return sorted(flares, key=lambda flare: flare['jd'])



def timeReferenceStr(traj):
    """ Say which clock the times of a trajectory refer to. That is the one of the station whose time offset
        is zero, or those of the stations with fixed time offsets.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [str] The sentence.
    """

    if not traj.estimate_timing_vel:
        return "Times from the clock of each station, as the time offsets were not estimated.\n"

    used = {str(obs.station_id): offset for obs, offset in zip(traj.observations, traj.time_diffs_final) \
        if not obs.ignore_station}

    fixed = [station_id for station_id in used if station_id in traj.fixed_time_offsets]
    if fixed:
        return "Times from the clocks of the stations with fixed time offsets: {:s}.\n".format( \
            ", ".join(fixed))

    # Take the smallest offset, as that of the reference is not exactly zero if the solver changed it when it
    #   rejected picks
    return "Times from the clock of station {:s}, the reference of the time offsets.\n".format( \
        min(used, key=lambda station_id: abs(used[station_id])))



def flareReport(flares, clock_str="", join_time=None):
    """ Report the flares of the meteor and their points.

    Arguments:
        flares: [list] Flare points from flareHeights().

    Keyword arguments:
        clock_str: [str] The clock the times refer to, from timeReferenceStr(). Empty by default.
        join_time: [float] Largest time given to joinFlares() (s). None by default.

    Return:
        [str] The report.
    """

    columns = "{:19s}  {:17s}  {:16s}  {:18s}"
    header = columns.format("t (s)", "Ht (km)", "v (km/s)", "p (kPa)")


    def valuesStr(flare):
        """ Format the time, the height, the speed and the dynamic pressure of a flare point. """

        values = []
        for name, std_name, scale, fmt in (('t_rel', 't_std', 1, "{:.4f}"), ('ht', 'ht_std', 1000, \
            "{:.3f}"), ('v', 'v_std', 1000, "{:.3f}"), ('p', 'p_std', 1000, "{:.1f}")):

            value_str = fmt.format(flare[name]/scale)
            if flare[std_name] is not None:
                value_str += " +/- " + fmt.format(flare[std_name]/scale)

            values.append(value_str)

        return columns.format(*values)


    flares = sorted(flares, key=lambda flare: (flare['number'], flare['jd']))

    out_str = "\n"
    out_str += "Flares\n"
    out_str += "------\n"
    out_str += "Heights above sea level, speeds relative to the ground, and dynamic pressures rho*v^2 with\n"
    out_str += "the NRLMSISE air density. "
    if flares[0]['t_std'] is None:
        out_str += "Without the Monte Carlo runs they have no uncertainties.\n"
    else:
        out_str += "The uncertainties (1 sigma) include the duration of a frame.\n"
    out_str += clock_str
    out_str += "\n"

    # List the flares of the meteor with the values of their first points in time
    out_str += "Flares joined by their times between the stations"
    if join_time is not None:
        out_str += " if at most {:.3f} s apart".format(join_time)
    out_str += ", at their first points:\n"
    out_str += " #  {:s}  Stations\n".format(header)
    for number in range(1, flares[-1]['number'] + 1):

        points = [flare for flare in flares if flare['number'] == number]
        out_str += "{:2d}  {:s}  {:s}\n".format(number, valuesStr(points[0]), \
            ", ".join(sorted(set(flare['station_id'] for flare in points))))

    # List their points
    out_str += "\n"
    out_str += "Points (one not used in the trajectory is where the meteor was at its time):\n"
    out_str += " #  {:12s}  {:12s}  {:s}  Used\n".format("Station", "Time (UTC)", header)
    for flare in flares:
        out_str += "{:2d}  {:12s}  {:s}  {:s}  {:s}\n".format(flare['number'], flare['station_id'], \
            jd2Date(flare['jd'], dt_obj=True).strftime("%H:%M:%S.%f")[:-3], valuesStr(flare), \
            "yes" if flare['used'] else "no")

    return out_str



def processFlares(traj, ecsv_paths, save_kml=False, kml_measured=False, join_time=None):
    """ Report the flares of the main fragment flagged in ECSV files. The report is printed and added to the
        saved one, and the flares are kept in the saved solution and added to its 3D KML if it was asked for.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        save_kml: [bool] Save the 3D KML again with the flares. False by default.
        kml_measured: [bool] Whether the 3D KML has the measured points. False by default.
        join_time: [float] Largest time between the flares of two stations which are the same one (s), see
            joinFlares(). None by default.

    Return:
        [list] Flare points from flareHeights(), empty without flares.
    """

    # Use the solution with the original picks, which the saved report describes
    traj_orig = originalPicksTrajectory(traj)

    flares = flareHeights(traj_orig, ecsv_paths, mc_trajs=monteCarloRuns(traj), join_time=join_time)
    if not flares:
        return []

    addToReport(traj, flareReport(flares, clock_str=timeReferenceStr(traj_orig), join_time=join_time))

    # Keep the flares in the saved solution
    traj_orig = saveWithOriginalPicks(traj, flares=flares)

    if save_kml:
        updateKML(traj_orig, measured=kml_measured, flares=flares)

    return flares
