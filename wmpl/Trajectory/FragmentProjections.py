""" Projections of the additional fragments of a meteor on the trajectory of the main one, each station on its
own.

A fragment seen from one station has no trajectory, and the one of a fragment seen from stations which hardly
converge says little. Their points are projected on the main trajectory instead, which gives their heights as
if the fragment was on it, and how far off the path it is seen. The projections also match the fragments of
every two stations, whatever their numbers in the ECSV files.
"""

from __future__ import print_function, division, absolute_import

import copy
import itertools

import numpy as np
import scipy.optimize

from wmpl.Formats.ECSV import ecsvFragments, loadECSVs
from wmpl.Trajectory.FlareHeights import timeReferenceStr
from wmpl.Trajectory.FragmentTrajectories import FRAGMENT_END_WINDOW, FRAGMENT_MIN_CONVERGENCE, \
    FRAGMENT_OFF_PATH_LIMIT, addToReport, appliedTimeOffsets, convergenceAngle, fragmentFlightReport, \
    fragmentFlights, mainFlight, monteCarloRuns, offMainPath, originalPicksTrajectory, projectionMismatch, \
    saveWithOriginalPicks, solverStationIDs
from wmpl.Trajectory.Trajectory import ObservedPoints
from wmpl.Utils.FragmentFlight import FRAGMENT_TIME_ERROR, driftCovariance, pickNoise, stationErrors, \
    stationNoise
from wmpl.Utils.Math import valuesAtEnds, vectNorm
from wmpl.Utils.TrajConversions import equatorialCoordJ2000ToDate_vect, jd2Date


# Largest distance along the path between the projections of a fragment from two stations (m)
FRAGMENT_MATCH_LIMIT = 1500.0

# Least margin of a match over the closest other candidate, not to be ambiguous (m)
FRAGMENT_MATCH_MARGIN = 500.0

# Least time two stations must both see a pair of fragments to compare them (s)
FRAGMENT_MATCH_OVERLAP = 0.08



def fragmentSights(traj, meteor, input_meteors, noise_sigma=None, los_noise=0.0, pick_noise=None):
    """ Compute the lines of sight to the points of a fragment from one file as the solver does with its own
        points, at their times corrected by the time offset a trajectory applied to the station.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, or one of its Monte Carlo runs.
        meteor: [MeteorObservation object] Points of the fragment, from loadECSVs().
        input_meteors: [list] Observations the trajectory was solved from, from loadECSVs().

    Keyword arguments:
        noise_sigma: [float] Add Gaussian noise of this many times the noise of the points, as in the Monte
            Carlo runs of the solver. None by default, for no noise.
        los_noise: [float] Noise of the points in every direction (rad). 0 by default.
        pick_noise: [tuple] Noise of the picks of every station along the path and correlation time of its
            drift, from pickNoise(). The points have that noise along the path if it is larger than los_noise,
            and they also drift together. None by default.

    Return:
        [tuple] None if the station is not in the trajectory. Otherwise the ID of the station in it, the
            Julian dates of the points, and the ECI positions of the station (m) and unit vectors of the lines
            of sight, one row for every point.
    """

    offset = appliedTimeOffsets(traj, input_meteors).get(meteor.ecsv_file)
    if offset is None:
        return None

    station_id = dict(zip([other.ecsv_file for other in input_meteors], \
        solverStationIDs(input_meteors)))[meteor.ecsv_file]
    input_jd = meteor.jdt_ref + np.array(meteor.time_data)/86400
    t_rel = (input_jd - traj.jdt_ref)*86400 + offset

    # Precess and nutate to the epoch of date, and take the times the R.A./Dec. were computed at
    ra, dec = equatorialCoordJ2000ToDate_vect(np.zeros_like(meteor.ra_data) + traj.jdt_ref, meteor.ra_data, \
        meteor.dec_data)
    obs = ObservedPoints(traj.jdt_ref, ra, dec, t_rel, meteor.latitude, meteor.longitude, meteor.height, 1, \
        station_id=station_id, radec_jd=input_jd if meteor.radec_per_point else None)

    # Correct them for the refraction of the meteor if the solver corrected its own
    if any([getattr(main_obs, 'meteor_refraction_applied', False) for main_obs in traj.observations]):
        obs.refraction_scale = getattr(meteor, 'refraction_scale', None)
        traj_points = copy.copy(traj)
        traj_points.observations, traj_points.meastype = [obs], 1
        traj_points.correctMeteorRefraction(np.r_[traj.state_vect_mini, traj.radiant_eci_mini])

    los = np.array([vectNorm(rhat) for rhat in obs.meas_eci_los])

    if noise_sigma is not None:

        # Draw the drift of the picks along the path, and their noise if it is larger there
        own_noise, drift_noise = (0.0, 0.0) if (pick_noise is None) else stationNoise(pick_noise[0], \
            station_id)
        cov = max(own_noise**2 - los_noise**2, 0.0)*np.eye(len(t_rel))
        if pick_noise is not None:
            cov += driftCovariance(np.full(len(t_rel), drift_noise), t_rel, pick_noise[1])
        along_noise = np.random.multivariate_normal(np.zeros(len(t_rel)), cov)

        # Move the lines of sight along the path and across it
        for i, rhat in enumerate(los):
            across = vectNorm(np.cross(rhat, traj.radiant_eci_mini))
            along = np.cross(rhat, across)
            los[i] = vectNorm(rhat + noise_sigma*((along_noise[i] + los_noise*np.random.normal())*along \
                + los_noise*np.random.normal()*across))

    return station_id, obs.JD_data, np.array(obs.stat_eci_los), los



def oneStationSolution(flight, sights):
    """ Measure the points of a fragment seen from one station against the path of the main one over the
        ground, which a fragment that lags follows later (see FragmentFlight.projectPoints()).

    Arguments:
        flight: [FragmentFlight object] Flights from the main trajectory, or moved to one of its Monte Carlo
            runs with FragmentFlight.movedTo().
        sights: [tuple] Lines of sight from fragmentSights().

    Return:
        [dict] The station_id, and for every point, in arrays: jd, t_rel (s from the reference time of the
            trajectory), stat and los (ECI position of the station and line of sight), ht (m), off (signed
            distance between its line of sight and the path, m), ahead (distance along the path from the main
            fragment at the same time, m, NaN where the motion of that one is not known), ht_per_m and
            ahead_per_m (errors of ht and ahead per metre off the path in the plane of the path and the line
            of sight). Also off_first, off_last, off_rate (m/s), ahead_first and ahead_last from fits over the
            noise of the points, off_noise (scatter about the fit, m), los_noise (the same as an angle, rad)
            and outside (time seen outside the main fragment, s).
    """

    station_id, jd, stat, los = sights
    t_rel = (jd - flight.traj.jdt_ref)*86400
    points = flight.projectPoints(t_rel, stat, los)

    # Fit the distance off the path and the one ahead of the main fragment over the noise of the points
    t = t_rel - t_rel[0]
    off_poly = np.polyfit(t, points['off'], 1)
    off_residuals = points['off'] - np.polyval(off_poly, t)
    ahead_first, ahead_last = valuesAtEnds(t, -points['lag'], FRAGMENT_END_WINDOW)

    # Sine of the altitude of the lines of sight at the path, for the errors of the heights
    eci = stat + points['dist'][:, None]*los
    sin_altitude = np.abs(np.sum(los*eci, axis=1))/np.linalg.norm(eci, axis=1)

    return {'station_id': station_id, 'jd': jd, 't_rel': t_rel, 'stat': stat, 'los': los, \
        'ht': points['ht'], 'off': points['off'], 'ahead': -points['lag'], \
        'ht_per_m': sin_altitude*np.hypot(1.0, points['cot_angle']), 'ahead_per_m': points['cot_angle'], \
        'off_first': np.polyval(off_poly, t[0]), 'off_last': np.polyval(off_poly, t[-1]), \
        'off_rate': off_poly[0], 'ahead_first': ahead_first, 'ahead_last': ahead_last, \
        'off_noise': np.std(off_residuals, ddof=2), \
        'los_noise': np.std(off_residuals/points['dist'], ddof=2), \
        'outside': max(t_rel[-1] - flight.t_last, flight.t_beg - t_rel[0])}



def poorFragmentTrajectories(traj, fragment_trajs, drag_fit):
    """ Find the solved fragments whose trajectory says little, to project their points on the main
        trajectory too (see unsolvedFragments()). Their stations converge by less than
        FRAGMENT_MIN_CONVERGENCE, or they are further than FRAGMENT_OFF_PATH_LIMIT off the main path.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().
        drag_fit: [DragFit object] Drag fit of the main fragment, from mainDragFit() (see offMainPath()).

    Return:
        [dict] {fragment: why}, with why saying it in a few words.
    """

    poor = {}
    for fragment, frag_traj in fragment_trajs:

        conv_angle = convergenceAngle(frag_traj)
        off = max(offMainPath(traj, frag_traj, drag_fit))

        # Note a small convergence angle, or a trajectory far off the main path
        if (conv_angle is not None) and (conv_angle < FRAGMENT_MIN_CONVERGENCE):
            poor[fragment] = "its stations converge by only {:.1f} deg".format(conv_angle)

        elif off > FRAGMENT_OFF_PATH_LIMIT:
            poor[fragment] = "its trajectory is {:.1f} km off the main path".format(off/1000)

    return poor



def unsolvedFragments(flight, ecsv_paths, fragments, mc_trajs=None, why=None):
    """ Project on the main trajectory the points of additional fragments in ECSV files which have no
        useful trajectory of their own, each station on its own (see oneStationSolution()). This assumes
        that the fragment is on the main path.

    Arguments:
        flight: [FragmentFlight object] Flights from the main trajectory, from mainFlight().
        ecsv_paths: [list] List of paths to ECSV files it was solved from.
        fragments: [list] Numbers of the fragments to project.

    Keyword arguments:
        mc_trajs: [list] Its Monte Carlo runs, on which the points are projected with the scatter of the
            points of the fragment as their noise, and that of the picks of the main one along the path, with
            their drift (see pickNoise()). None by default.
        why: [dict] Why a fragment is projected, {fragment: why}, e.g. from poorFragmentTrajectories(). None
            by default, for seen from one station or not solved.

    Return:
        [list] A dictionary for every file of every fragment: the values of oneStationSolution(), with also
            fragment, n_stations (distinct stations of the fragment), why, n_points, and std, the standard
            deviations in the Monte Carlo runs of the time of every point (t_rel, s), of its height (ht), and
            of off_first, off_last, off_rate, ahead_first and ahead_last. Those of the last two include the
            errors which all points of the station share (see stationErrors()). std is None without runs.
    """

    traj = flight.traj
    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)

    # Measure the noise of the picks along the path on the main fragment, and move its path to every run
    pick_noise = pickNoise(flight.drag_fit) if mc_trajs else None
    runs = [(mc_traj, flight.movedTo(mc_traj)) for mc_traj in (mc_trajs or [])]

    solutions = []
    for fragment in fragments:

        _, meteors = loadECSVs(ecsv_paths, no_prepare=True, fragment=fragment)
        n_stations = len(set(str(meteor.station_id) for meteor in meteors))

        for meteor in meteors:

            sights = fragmentSights(traj, meteor, input_meteors)
            if sights is None:
                print("Fragment {:d} from {:s} is not projected, as the station is not in the main " \
                    "trajectory: {:s}".format(fragment, str(meteor.station_id), meteor.ecsv_file))
                continue

            solution = oneStationSolution(flight, sights)
            solution.update(fragment=fragment, n_stations=n_stations, n_points=len(meteor.time_data), \
                std=None)
            solution['why'] = (why or {}).get(fragment, "seen from one station" if (n_stations == 1) \
                else "its trajectory could not be solved")

            # Project the points on every Monte Carlo run of the main trajectory
            mc_solutions = []
            for mc_traj, mc_flight in runs:

                mc_sights = fragmentSights(mc_traj, meteor, input_meteors, noise_sigma=traj.mc_noise_std, \
                    los_noise=solution['los_noise'], pick_noise=pick_noise)
                if mc_sights is not None:
                    mc_solutions.append(oneStationSolution(mc_flight, mc_sights))

            # Standard deviations in the Monte Carlo runs
            if len(mc_solutions) > 1:

                solution['std'] = {name: np.std([mc[name] for mc in mc_solutions], axis=0) \
                    for name in ('t_rel', 'ht')}
                for name in ('off_first', 'off_last', 'off_rate', 'ahead_first', 'ahead_last'):
                    values = np.array([mc[name] for mc in mc_solutions])
                    solution['std'][name] = np.std(values[np.isfinite(values)]) \
                        if np.any(np.isfinite(values)) else np.nan

                # Add the errors which all points of the station share along the path
                shared = np.hypot(*stationErrors(traj, flight.drag_fit, solution['station_id'], \
                    solution['t_rel'], flight.drag_fit.velocityAtTime(solution['t_rel'])))
                for name, i in (('ahead_first', 0), ('ahead_last', -1)):
                    solution['std'][name] = np.hypot(solution['std'][name], shared[i])

            solutions.append(solution)

    return solutions



def unsolvedFragmentReport(solutions, traj, clock_str=""):
    """ Report the projections of the fragments without a trajectory, from unsolvedFragments().

    Arguments:
        solutions: [list] Projections from unsolvedFragments().
        traj: [Trajectory object] Solved trajectory of the main fragment they were projected on.

    Keyword arguments:
        clock_str: [str] The clock the times refer to, from timeReferenceStr(). Empty by default.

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
    out_str += clock_str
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
                valueStr(frag['t_rel'][i], stdOf(frag, 't_rel', i), "{:.4f}"), \
                valueStr(frag['ht'][i], stdOf(frag, 'ht', i), "{:.3f}", 1000), abs(frag['off'][i]), \
                "-" if np.isnan(frag['ahead'][i]) else "{:+.0f}".format(frag['ahead'][i]))

    return out_str



def fragmentMatches(flight, ecsv_paths, fragments):
    """ Match the additional fragments seen from every two stations by where they are along the main path at
        the same times, whatever their numbers in the ECSV files. The points of every station are projected
        on the main path on their own (see FragmentFlight.projectPoints()), and the pairs closer than
        FRAGMENT_MATCH_LIMIT are chosen by the least total distance (Hungarian algorithm).

    Arguments:
        flight: [FragmentFlight object] Flights from the main trajectory, from mainFlight().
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

    # Times and positions along the path of every fragment from every station in the trajectory
    tracks, cameras = {}, {}
    for fragment in fragments:

        _, meteors = loadECSVs(ecsv_paths, no_prepare=True, fragment=fragment)
        for meteor in meteors:

            sights = fragmentSights(flight.traj, meteor, input_meteors)
            if sights is None:
                continue

            station_id, jd, stat, los = sights
            t_rel = (jd - flight.traj.jdt_ref)*86400
            cameras[station_id] = str(meteor.station_id)
            tracks.setdefault(station_id, {})[fragment] = (t_rel, flight.projectPoints(t_rel, stat, \
                los)['path'])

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
    flight = mainFlight(traj_orig, **kwargs)
    if flight is None:
        return []

    # Project the fragments which were not solved, and those whose trajectory says little
    solved = [fragment for fragment, _ in fragment_trajs]
    why = poorFragmentTrajectories(traj_orig, fragment_trajs, flight.drag_fit)
    projections = unsolvedFragments(flight, ecsv_paths, [fragment for fragment in fragments \
        if (fragment not in solved) or (fragment in why)], mc_trajs=monteCarloRuns(traj), why=why)

    if projections:
        addToReport(traj, unsolvedFragmentReport(projections, traj_orig, \
            clock_str=timeReferenceStr(traj_orig)))

    # Fly the fragments from their separation from the main one
    flights = fragmentFlights(flight, fragment_trajs, projections=projections)
    if flights:
        addToReport(traj, fragmentFlightReport(flights, flares=flares))

    # Keep them in the saved solution
    saveWithOriginalPicks(traj, unsolved_fragments=projections, fragment_flights=flights)

    # Match the fragments of every two stations
    matches = fragmentMatches(flight, ecsv_paths, fragments)
    if matches:
        addToReport(traj, fragmentMatchReport(matches))

    return projections
