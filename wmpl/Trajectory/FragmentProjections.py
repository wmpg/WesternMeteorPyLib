""" Projections of the additional fragments of a meteor on the trajectory of the main one, each station on its
own.

A fragment seen from one station has no trajectory, and the one of a fragment seen from stations which hardly
converge says little. Their points are projected on the main trajectory instead, which gives their heights as
if the fragment was on it, and how far off the path it is seen. The projections also match the fragments of
every two stations, whatever their numbers in the ECSV files.
"""

from __future__ import print_function, division, absolute_import

import itertools

import numpy as np
import scipy.optimize

from wmpl.Formats.ECSV import ecsvFragments, loadECSVs
from wmpl.Trajectory.FlareHeights import projectPoints, timeReferenceStations, timeReferenceStr
from wmpl.Trajectory.FragmentTrajectories import FRAGMENT_END_WINDOW, FRAGMENT_MIN_CONVERGENCE, \
    FRAGMENT_OFF_PATH_LIMIT, addToReport, convergenceAngle, fragmentFlightReport, fragmentFlights, \
    mainDragFit, monteCarloRuns, offMainPath, originalPicksTrajectory, projectionMismatch, \
    saveWithOriginalPicks
from wmpl.Utils.FragmentFlight import FRAGMENT_TIME_ERROR, pickNoise, stationErrors
from wmpl.Utils.Math import valuesAtEnds, vectNorm
from wmpl.Utils.TrajConversions import jd2Date


# Largest distance along the path between the projections of a fragment from two stations (m)
FRAGMENT_MATCH_LIMIT = 1500.0

# Least margin of a match over the closest other candidate, not to be ambiguous (m)
FRAGMENT_MATCH_MARGIN = 500.0

# Least time two stations must both see a pair of fragments to compare them (s)
FRAGMENT_MATCH_OVERLAP = 0.08



def oneStationSolution(traj, meteor, input_meteors, drag_fit, **noise_kwargs):
    """ Measure the points of a fragment seen from one station against a solution of the main trajectory, on
        which they are projected as the flares are (see projectPoints()).

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, or one of its Monte Carlo runs.
        meteor: [MeteorObservation object] Points of the fragment from one file, from loadECSVs().
        input_meteors: [list] Observations the trajectory was solved from.
        drag_fit: [DragFit object] Drag fit of the main fragment, from mainDragFit(), None if its motion could
            not be modelled (see projectPoints()).

    Keyword arguments:
        noise_kwargs: [dict] noise_sigma, ang_res_std and pick_noise of projectPoints().

    Return:
        [dict] None if the station is not in the trajectory. Otherwise the station_id, and for every point
            sorted by time, in arrays: jd, eci (point on the path), stat and los (ECI position of the station
            and line of sight), ht (m), off (signed distance between its line of sight and the path, m),
            ahead (distance along the path from the main fragment at the same time, m, NaN where the motion
            of that one is not known), ht_per_m and ahead_per_m (errors of ht and ahead per metre off the
            path in the plane of the path and the line of sight). Also off_first, off_last, off_rate (m/s),
            ahead_first and ahead_last from fits over the noise of the points, off_noise (scatter about the
            fit, m), los_noise (the same as an angle, rad) and outside (time seen outside the main fragment,
            s).
    """

    projected = projectPoints(traj, [meteor], input_meteors, drag_fit=drag_fit, **noise_kwargs)
    if not projected:
        return None

    points = [projected[(meteor.ecsv_file, i)] for i in range(len(meteor.time_data))]
    jd = np.array([point['jd'] for point in points])
    eci = np.array([point['eci'] for point in points])
    stat = np.array([point['stat'] for point in points])
    los = np.array([point['los'] for point in points])
    main_eci = np.array([point['eci_time'] for point in points])
    t = (jd - jd[0])*86400

    direction = -vectNorm(traj.radiant_eci_mini)

    # Distance between the line of sight and the path, along the normal to both
    normal = np.cross(los, direction)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    off = np.sum((eci - stat)*normal, axis=1)
    off_poly = np.polyfit(t, off, 1)
    off_residuals = off - np.polyval(off_poly, t)

    # Distance ahead of the main fragment, over the noise of the points at its ends
    ahead = np.dot(eci - main_eci, direction)
    ahead_first, ahead_last = valuesAtEnds(t, ahead, FRAGMENT_END_WINDOW)

    # Take how long it was seen outside the main fragment
    used_jd = np.concatenate([obs.JD_data[obs.ignore_list == 0] for obs in traj.observations \
        if not obs.ignore_station])
    outside = max(jd[-1] - np.max(used_jd), np.min(used_jd) - jd[0])*86400

    # Errors of the height and of the distance ahead per metre off the path along the line of sight
    los_path_angle = np.arccos(np.clip(np.abs(np.dot(los, direction)), 0, 1))
    sin_altitude = np.abs(np.sum(los*eci, axis=1))/np.linalg.norm(eci, axis=1)

    return {'station_id': points[0]['station_id'], 'jd': jd, 'eci': eci, 'stat': stat, 'los': los, \
        'ht': np.array([point['ht'] for point in points]), 'off': off, 'ahead': ahead, \
        'ht_per_m': sin_altitude/np.sin(los_path_angle), 'ahead_per_m': 1/np.tan(los_path_angle), \
        'off_first': np.polyval(off_poly, t[0]), 'off_last': np.polyval(off_poly, t[-1]), \
        'off_rate': off_poly[0], 'ahead_first': ahead_first, 'ahead_last': ahead_last, \
        'off_noise': np.std(off_residuals, ddof=2), \
        'outside': outside, \
        'los_noise': np.std(off_residuals/np.linalg.norm(eci - stat, axis=1), ddof=2)}



def poorFragmentTrajectories(traj, fragment_trajs):
    """ Find the solved fragments whose trajectory says little, to project their points on the main
        trajectory too (see unsolvedFragments()). Their stations converge by less than
        FRAGMENT_MIN_CONVERGENCE, or they are further than FRAGMENT_OFF_PATH_LIMIT off the main path.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().

    Return:
        [dict] {fragment: why}, with why saying it in a few words.
    """

    poor = {}
    for fragment, frag_traj in fragment_trajs:

        conv_angle = convergenceAngle(frag_traj)
        off = max(offMainPath(traj, frag_traj))

        # Note a small convergence angle, or a trajectory far off the main path
        if (conv_angle is not None) and (conv_angle < FRAGMENT_MIN_CONVERGENCE):
            poor[fragment] = "its stations converge by only {:.1f} deg".format(conv_angle)

        elif off > FRAGMENT_OFF_PATH_LIMIT:
            poor[fragment] = "its trajectory is {:.1f} km off the main path".format(off/1000)

    return poor



def unsolvedFragments(traj, ecsv_paths, fragments, drag_fit, mc_trajs=None, why=None):
    """ Project on the main trajectory the points of additional fragments in ECSV files which have no
        useful trajectory of their own, each station on its own (see oneStationSolution()). This assumes
        that the fragment is on the main path.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        ecsv_paths: [list] List of paths to ECSV files it was solved from.
        fragments: [list] Numbers of the fragments to project.
        drag_fit: [DragFit object] Drag fit of the main fragment, from mainDragFit(), None if its motion could
            not be modelled (see projectPoints()).

    Keyword arguments:
        mc_trajs: [list] Its Monte Carlo runs, on which the points are projected with the scatter of the
            points of the fragment as their noise, and that of the picks of the main one along the path, with
            their drift (see pickNoise()). None by default.
        why: [dict] Why a fragment is projected, {fragment: why}, e.g. from poorFragmentTrajectories(). None
            by default, for seen from one station or not solved.

    Return:
        [list] A dictionary for every file of every fragment: the values of oneStationSolution(), with also
            fragment, n_stations (distinct stations of the fragment), why, n_points, t_rel (s from the
            reference time of the trajectory), and std, the standard deviations in the Monte Carlo runs of
            the time of every point (t, s), of its height (ht), and of off_first, off_last, off_rate,
            ahead_first and ahead_last. Those of the last two include the errors which all points of the
            station share (see stationErrors()). std is None without runs.
    """

    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)

    # Measure the noise of the picks along the path on the main fragment
    pick_noise = pickNoise(drag_fit) if (drag_fit is not None) else None

    solutions = []
    for fragment in fragments:

        _, meteors = loadECSVs(ecsv_paths, no_prepare=True, fragment=fragment)
        n_stations = len(set(str(meteor.station_id) for meteor in meteors))

        for meteor in meteors:

            solution = oneStationSolution(traj, meteor, input_meteors, drag_fit)
            if solution is None:
                print("Fragment {:d} from {:s} is not projected, as the station is not in the main " \
                    "trajectory: {:s}".format(fragment, str(meteor.station_id), meteor.ecsv_file))
                continue

            solution.update(fragment=fragment, n_stations=n_stations, n_points=len(meteor.time_data), \
                std=None, t_rel=(solution['jd'] - traj.jdt_ref)*86400)
            solution['why'] = (why or {}).get(fragment, "seen from one station" if (n_stations == 1) \
                else "its trajectory could not be solved")

            # Project the points on every Monte Carlo run of the main trajectory
            mc_solutions = []
            for mc_traj in (mc_trajs or []):

                mc_solution = oneStationSolution(mc_traj, meteor, input_meteors, drag_fit, \
                    noise_sigma=traj.mc_noise_std, \
                    ang_res_std={solution['station_id']: solution['los_noise']}, pick_noise=pick_noise)

                if mc_solution is not None:
                    mc_solutions.append(mc_solution)

            # Standard deviations in the Monte Carlo runs
            if len(mc_solutions) > 1:

                solution['std'] = {'t': np.std([(mc['jd'] - solution['jd'])*86400 for mc in mc_solutions], \
                    axis=0), 'ht': np.std([mc['ht'] for mc in mc_solutions], axis=0)}
                for name in ('off_first', 'off_last', 'off_rate', 'ahead_first', 'ahead_last'):
                    values = np.array([mc[name] for mc in mc_solutions])
                    solution['std'][name] = np.std(values[np.isfinite(values)]) \
                        if np.any(np.isfinite(values)) else np.nan

                # Add the errors which all points of the station share along the path
                if drag_fit is not None:
                    shared = np.hypot(*stationErrors(traj, drag_fit, solution['station_id'], \
                        solution['t_rel'], drag_fit.velocityAtTime(solution['t_rel'])))
                    for name, i in (('ahead_first', 0), ('ahead_last', -1)):
                        solution['std'][name] = np.hypot(solution['std'][name], shared[i])

            solutions.append(solution)

    return solutions



def unsolvedFragmentReport(solutions, traj, ref_stations=None):
    """ Report the projections of the fragments without a trajectory, from unsolvedFragments().

    Arguments:
        solutions: [list] Projections from unsolvedFragments().
        traj: [Trajectory object] Solved trajectory of the main fragment they were projected on.

    Keyword arguments:
        ref_stations: [list] Stations whose clocks the times refer to, from timeReferenceStations(), to say
            so in the report. None by default, to leave it out.

    Return:
        [str] The report.
    """

    def valueStr(value, std, fmt, scale=1):
        """ Format a value with its standard deviation, if known. """

        if std is None:
            return fmt.format(value/scale)

        return (fmt + " +/- " + fmt.replace("+", "")).format(value/scale, std/scale)


    def stdOf(frag, name, i=None):
        """ Get a standard deviation of a projection, None without the Monte Carlo runs. """

        if frag['std'] is None:
            return None

        return frag['std'][name] if (i is None) else frag['std'][name][i]


    # Explain the report
    out_str = "\n"
    out_str += "Additional fragments projected on the main trajectory\n"
    out_str += "-----------------------------------------------------\n"
    out_str += "Fragments seen from one station, whose trajectory could not be solved, or whose\n"
    out_str += "trajectory says little (stations converging by less than {:.0f} deg, or more than\n" \
        .format(FRAGMENT_MIN_CONVERGENCE)
    out_str += "{:.1f} km off the main path), have their points projected on the main trajectory, each\n" \
        .format(FRAGMENT_OFF_PATH_LIMIT/1000)
    out_str += "station on its own, at the times of their frames corrected by the time offset of the\n"
    out_str += "station. Heights above sea level. This assumes that the fragment is on the main path,\n"
    out_str += "which one station cannot test: only the part of a separation across the line of sight is\n"
    out_str += "seen, so the distances off the path and the speeds are lower limits, and the rest moves the\n"
    out_str += "heights, as given below. The heights are those of the main path where the line of sight\n"
    out_str += "passes closest to it.\n"
    out_str += timeReferenceStr(ref_stations)
    if any(frag['std'] is not None for frag in solutions):
        out_str += "Uncertainties (1 sigma) from projecting them on the Monte Carlo runs, with the\n"
        out_str += "scatter of the points of each fragment as their noise, and the drift along the path of\n"
        out_str += "the picks of the main one, if it could be measured. The distances ahead also have the\n"
        out_str += "errors which all points of a station share: how far its points of the main one are from\n"
        out_str += "its motion, and {:.0f} ms in its time offset. They do not include a separation from\n" \
            .format(1000*FRAGMENT_TIME_ERROR)
        out_str += "the main path.\n"
    else:
        out_str += "Without the Monte Carlo runs the values have no uncertainties.\n"

    # Summarize every projection
    for frag in solutions:

        sign = np.sign(frag['off_last'])
        why = frag.get('why', "seen from one station" if (frag['n_stations'] == 1) \
            else "its trajectory could not be solved")

        out_str += "\n"
        out_str += "Fragment {:d}, from {:s} ({:s})\n".format(frag['fragment'], frag['station_id'], why)
        out_str += "  Points                : {:d}\n".format(frag['n_points'])
        out_str += "  First seen            : {:+.3f} s from the main fragment\n".format( \
            (frag['jd'][0] - traj.rbeg_jd)*86400)
        out_str += "  Begin / end height    : {:s} / {:s} km (main fragment: {:.2f} / {:.2f} km)\n".format( \
            valueStr(frag['ht'][0], stdOf(frag, 'ht', 0), "{:.2f}", 1000), \
            valueStr(frag['ht'][-1], stdOf(frag, 'ht', -1), "{:.2f}", 1000), traj.rbeg_ele/1000, \
            traj.rend_ele/1000)
        out_str += "  Off the main path     : {:s} m at the fragment's first point, {:s} m at its last, " \
            "across the\n                          line of sight only (scatter of the points: {:.0f} " \
            "m)\n".format(valueStr(abs(frag['off_first']), stdOf(frag, 'off_first'), "{:.0f}"), \
            valueStr(abs(frag['off_last']), stdOf(frag, 'off_last'), "{:.0f}"), frag['off_noise'])
        out_str += "  Moving off the path   : {:s} m/s, across the line of sight only\n".format( \
            valueStr(sign*frag['off_rate'], stdOf(frag, 'off_rate'), "{:+.0f}"))

        # Give how far ahead of the main fragment it is, where the motion of that one is known
        ahead_first, ahead_last = ["not known" if np.isnan(frag[name]) else valueStr(frag[name], \
            stdOf(frag, name), "{:+.0f}") + " m" for name in ('ahead_first', 'ahead_last')]
        out_str += "  Ahead of the main one : {:s} at the fragment's first point, {:s} at its last (at the " \
            "same\n                          time), as if on the main path\n".format(ahead_first, ahead_last)

        # Warn that the motion of the main fragment is extrapolated where it was not seen
        if (frag['outside'] > 0.05) and np.any(np.isfinite(frag['ahead'])):
            out_str += "  NOTE: the fragment is seen {:.2f} s outside the main one, whose motion there is " \
                "extrapolated\n        with its drag fit\n".format(frag['outside'])

        out_str += "  If 100 m off the path : in the plane of the path and the line of sight, which is not " \
            "seen, the\n                          heights are off by {:.0f} m at the fragment's first " \
            "point and {:.0f} m at its\n                          last, and how far ahead it is by {:.0f} " \
            "and {:.0f} m\n".format(100*frag['ht_per_m'][0], 100*frag['ht_per_m'][-1], \
            100*abs(frag['ahead_per_m'][0]), 100*abs(frag['ahead_per_m'][-1]))

        # List every point of the fragment
        out_str += "\n"
        out_str += "  Time (UTC)      t (s)                  Ht (km)               Off (m)  Ahead (m)\n"
        for i in range(frag['n_points']):
            out_str += "  {:s}    {:21s}  {:20s}  {:7.0f}  {:>9s}\n".format( \
                jd2Date(frag['jd'][i], dt_obj=True).strftime("%H:%M:%S.%f")[:-3], \
                valueStr(frag['t_rel'][i], stdOf(frag, 't', i), "{:.4f}"), \
                valueStr(frag['ht'][i], stdOf(frag, 'ht', i), "{:.3f}", 1000), abs(frag['off'][i]), \
                "-" if np.isnan(frag['ahead'][i]) else "{:+.0f}".format(frag['ahead'][i]))

    return out_str



def fragmentMatches(traj, ecsv_paths, fragments):
    """ Match the additional fragments seen from every two stations by where they are along the main path at
        the same times, whatever their numbers in the ECSV files. The points of every station are projected
        on the main trajectory on their own (see projectPoints()), and the pairs closer than
        FRAGMENT_MATCH_LIMIT are chosen by the least total distance (Hungarian algorithm).

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        ecsv_paths: [list] List of paths to ECSV files it was solved from.
        fragments: [list] Numbers of the fragments to match.

    Return:
        [list] For every two stations of the trajectory with fragments seen at the same times, a dictionary
            with stations (their two station IDs), fragments (the numbers of the fragments of each, two
            lists), distance (the distance along the path of every pair, m, a matrix with a row for every
            fragment of the first station, NaN when they are not seen at the same times) and pairs, the
            matches as (fragment of the first station, fragment of the second, distance (m), distance of the
            closest other candidate of either fragment (m), None if there is none).
    """

    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)
    direction = -vectNorm(traj.radiant_eci_mini)

    # Times and positions along the path of every fragment from every station in the trajectory
    tracks, cameras = {}, {}
    for fragment in fragments:

        _, meteors = loadECSVs(ecsv_paths, no_prepare=True, fragment=fragment)
        projected = projectPoints(traj, meteors, input_meteors)

        for meteor in meteors:

            points = [projected[(meteor.ecsv_file, i)] for i in range(len(meteor.time_data)) \
                if (meteor.ecsv_file, i) in projected]
            if not points:
                continue

            station_id = points[0]['station_id']
            cameras[station_id] = str(meteor.station_id)
            tracks.setdefault(station_id, {})[fragment] = ( \
                np.array([(point['jd'] - traj.jdt_ref)*86400 for point in points]), \
                np.array([np.dot(point['eci'] - traj.state_vect_mini, direction) for point in points]))

    matches = []
    for station_a, station_b in itertools.combinations(sorted(tracks), 2):

        # Two files of one camera are one station
        if cameras[station_a] == cameras[station_b]:
            continue

        frags_a, frags_b = sorted(tracks[station_a]), sorted(tracks[station_b])

        # Distance along the path of every two fragments seen at the same times
        distance = np.full((len(frags_a), len(frags_b)), np.nan)
        for (i, frag_a), (j, frag_b) in itertools.product(enumerate(frags_a), enumerate(frags_b)):

            (t_a, along_a), (t_b, along_b) = tracks[station_a][frag_a], tracks[station_b][frag_b]
            overlap = min(np.max(t_a), np.max(t_b)) - max(np.min(t_a), np.min(t_b))
            if overlap < FRAGMENT_MATCH_OVERLAP:
                continue

            mismatch = projectionMismatch(t_a, along_a, t_b, along_b)
            if mismatch is not None:
                distance[i, j] = abs(mismatch)

        if np.all(np.isnan(distance)):
            continue

        # Pairs further apart than the limit, or not compared, cannot be matched
        allowed = np.nan_to_num(distance, nan=np.inf) < FRAGMENT_MATCH_LIMIT
        not_allowed = 10*FRAGMENT_MATCH_LIMIT*max(len(frags_a), len(frags_b))
        cost = np.where(allowed, np.nan_to_num(distance), not_allowed)

        # Choose the pairs by the least total distance
        pairs = []
        for i, j in zip(*scipy.optimize.linear_sum_assignment(cost)):

            if not allowed[i, j]:
                continue

            # The closest other candidate of either fragment
            others = np.concatenate([np.delete(cost[i, :], j), np.delete(cost[:, j], i)])
            others = others[others < not_allowed]
            closest_other = np.min(others) if len(others) else None

            pairs.append((frags_a[i], frags_b[j], distance[i, j], closest_other))

        matches.append({'stations': (station_a, station_b), 'fragments': (frags_a, frags_b), \
            'distance': distance, 'pairs': pairs})

    return matches



def fragmentMatchReport(matches):
    """ Report the matches of the fragments of every two stations, from fragmentMatches().

    Arguments:
        matches: [list] Matches from fragmentMatches().

    Return:
        [str] The report, empty if there are no matches.
    """

    if not matches:
        return ""

    # Explain the report
    out_str = "\n"
    out_str += "Additional fragments matched between stations\n"
    out_str += "---------------------------------------------\n"
    out_str += "The fragments of every two stations are matched by where they are along the main path\n"
    out_str += "at the same times, whatever their numbers in the files. The points of every station are\n"
    out_str += "projected on the main trajectory on their own, with the time offsets of the stations, and\n"
    out_str += "the distance is how far apart along the path the two projections are, which also takes\n"
    out_str += "part of a separation from the path. Fragments more than {:.1f} km apart are not matched,\n" \
        .format(FRAGMENT_MATCH_LIMIT/1000)
    out_str += "and a match less than {:.1f} km closer than the closest other candidate of either\n" \
        .format(FRAGMENT_MATCH_MARGIN/1000)
    out_str += "fragment is ambiguous. As the pairs are chosen together, that candidate can be closer\n"
    out_str += "than the match. A match of different numbers which is not ambiguous suggests that the\n"
    out_str += "stations measured the fragments under crossed numbers, and a fragment further than\n"
    out_str += "{:.1f} km from the one with its number at the other station may not be the same\n" \
        .format(FRAGMENT_MATCH_LIMIT/1000)
    out_str += "fragment.\n"

    for match in matches:

        station_a, station_b = match['stations']
        frags_a, frags_b = match['fragments']
        width = max(len(station_a), len(station_b), 8)

        def distanceOf(frag_a, frag_b):
            """ Get the distance of two fragments (m), NaN if they were not compared. """

            if (frag_a not in frags_a) or (frag_b not in frags_b):
                return np.nan

            return match['distance'][frags_a.index(frag_a), frags_b.index(frag_b)]


        def distanceStr(dist):
            """ Format a distance, in km from 1 km on. """

            return "{:.2f} km".format(dist/1000) if (dist >= 1000) else "{:.0f} m".format(dist)


        # List the matches of the two stations
        out_str += "\n"
        out_str += "{:s} and {:s}\n".format(station_a, station_b)
        out_str += "  {:>{w}s}  {:>{w}s}  Distance (m)  Closest other (m)\n".format(station_a, station_b, \
            w=width)

        for frag_a, frag_b, dist, closest_other in match['pairs']:

            notes = []
            if frag_a != frag_b:
                same_dist = distanceOf(frag_a, frag_a)
                notes.append("NOTE: different numbers" + ("" if (frag_a not in frags_b) \
                    else " ({:d} at {:s}: {:s})".format(frag_a, station_b, "not seen at the same times" \
                    if np.isnan(same_dist) else distanceStr(same_dist))))

            if (closest_other is not None) and (closest_other - dist < FRAGMENT_MATCH_MARGIN):
                notes.append("ambiguous")

            line = "  {:{w}d}  {:{w}d}  {:12.0f}  {:>17s}  {:s}".format(frag_a, frag_b, dist, \
                "-" if (closest_other is None) else "{:.0f}".format(closest_other), ", ".join(notes), w=width)
            out_str += line.rstrip() + "\n"

        # List the fragments left without a partner
        partners_a = {pair[0]: pair[1] for pair in match['pairs']}
        partners_b = {pair[1]: pair[0] for pair in match['pairs']}
        unmatched = [(str(frag), "-", frag, station_b, frags_b, partners_b) for frag in frags_a \
            if frag not in partners_a] + [("-", str(frag), frag, station_a, frags_a, partners_a) \
            for frag in frags_b if frag not in partners_b]

        for frag_a_str, frag_b_str, frag, other_station, other_frags, other_partners in unmatched:

            dist = distanceOf(frag, frag)
            if frag not in other_frags:
                note = "not matched"

            elif np.isnan(dist):
                note = "not matched, {:d} at {:s} is not seen at the same times".format(frag, other_station)

            elif dist >= FRAGMENT_MATCH_LIMIT:
                note = "NOTE: not matched, {:d} at {:s} is {:s} away".format(frag, other_station, \
                    distanceStr(dist))

            # The fragment with its number is close, but matched with another one
            else:
                note = "not matched, {:d} at {:s} ({:s} away) is matched with {:d}".format(frag, \
                    other_station, distanceStr(dist), other_partners.get(frag, -1))

            out_str += "  {:>{w}s}  {:>{w}s}  {:>12s}  {:>17s}  {:s}\n".format(frag_a_str, frag_b_str, "-", \
                "-", note, w=width)

    return out_str



def processProjections(traj, ecsv_paths, fragment_trajs, flares=None, **kwargs):
    """ Project the additional fragments of ECSV files without a useful trajectory on the main one, fly every
        fragment from its separation from the main one, and match the fragments of every two stations. The
        reports are printed and added to the saved one, and the results are kept in the saved solution.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.
        fragment_trajs: [list] (fragment, trajectory) of the solved fragments, from
            FragmentTrajectories.processFragments().

    Keyword arguments:
        flares: [list] Flare points of the main fragment, from FlareHeights.processFlares(), at which the
            flights are given too. None by default.
        **kwargs: Keyword arguments of FragmentFlight, e.g. the errors of the points or the ablation
            coefficient.

    Return:
        [list] Projections, from unsolvedFragments().
    """

    fragments = ecsvFragments(ecsv_paths)
    if not fragments:
        return []

    traj_orig = originalPicksTrajectory(traj)
    mc_trajs = monteCarloRuns(traj)
    drag_fit = mainDragFit(traj_orig)

    # Project the fragments which were not solved, and those whose trajectory says little
    solved = [fragment for fragment, _ in fragment_trajs]
    why = poorFragmentTrajectories(traj_orig, fragment_trajs)
    projections = unsolvedFragments(traj_orig, ecsv_paths, [fragment for fragment in fragments \
        if (fragment not in solved) or (fragment in why)], drag_fit, mc_trajs=mc_trajs, why=why)

    if projections:
        addToReport(traj, unsolvedFragmentReport(projections, traj_orig, \
            ref_stations=timeReferenceStations(traj_orig, mc_trajs=mc_trajs)))

    # Fly the fragments from their separation from the main one
    flights = fragmentFlights(traj_orig, fragment_trajs, drag_fit, projections=projections, **kwargs)
    if flights:
        addToReport(traj, fragmentFlightReport(flights, flares=flares))

    # Keep them in the saved solution
    saveWithOriginalPicks(traj, unsolved_fragments=projections, fragment_flights=flights)

    # Match the fragments of every two stations
    matches = fragmentMatches(traj_orig, ecsv_paths, fragments)
    if matches:
        addToReport(traj, fragmentMatchReport(matches))

    return projections
