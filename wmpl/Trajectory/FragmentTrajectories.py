""" Trajectories of the additional fragments of a meteor, measured in the same ECSV files as the main one.

The main fragment is solved as any other meteor. The additional ones seen from two stations or more are solved
after it with the same options, with the time offsets of the stations and the size of their systematic errors
from the main trajectory, which many more points constrain. Every trajectory is compared with the main one,
and every fragment is flown from its separation from it (see wmpl.Utils.FragmentFlight).
"""

from __future__ import print_function, division, absolute_import

import itertools
import os

import numpy as np
import scipy.stats

from wmpl.Formats.ECSV import ecsvFragments, loadECSVs
from wmpl.Formats.GenericFunctions import pointsToUse, prepareObservations, solveTrajectoryGeneric
from wmpl.Trajectory.StationSystematics import stationSystematicErrors, systematicErrorSize
from wmpl.Utils.DragFit import BULK_DENSITY, DragFit
from wmpl.Utils.FragmentFlight import FRAGMENT_K_MAX, FRAGMENT_K_MIN, FragmentFlight
from wmpl.Utils.Math import angleBetweenSphericalCoords, valuesAtEnds, vectMag, vectNorm
from wmpl.Utils.Physics import ABLATION_COEFF_CHONDRITE, GAMMA_A, groundFixed
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajectoryKML import trajectoryToKML


# Distance off the main path (m) beyond which no fragment of the main went in fireballs simulated with MetSim
FRAGMENT_OFF_PATH_LIMIT = 1500.0

# Least convergence angle of the stations (deg) the trajectory correlator of WMPL takes (see CorrelateEngine)
FRAGMENT_MIN_CONVERGENCE = 3.0

# Least number of Monte Carlo runs of each trajectory to give the distance off the main path in sigma
FRAGMENT_MIN_MC_RUNS = 10

# Distance off the main path in sigma within which a fragment further than FRAGMENT_OFF_PATH_LIMIT is only
#   noted as poorly constrained
FRAGMENT_OFF_PATH_SIGMA = 3.0

# Largest distance along the path of a fragment between two of its stations at the same times, with the time
#   offsets of the main trajectory (m). In fireballs simulated with MetSim 0.2-0.3 % of the fragments of the
#   main one were further, and 56-70 % of those whose stations measured different fragments
FRAGMENT_TIMING_LIMIT = 1000.0

# Time from the first and the last point of a fragment within which its points give how far ahead of the main
#   one it is there (s)
FRAGMENT_END_WINDOW = 0.5

# Probability of the chi-square of a fragment below which it does not fly as released from the main one
FRAGMENT_FLIGHT_MIN_PROBABILITY = 0.001



def solverStationIDs(meteors):
    """ Compute the station IDs the trajectory solver gives the observations when they are added in the
        given order. A station whose ID was already given gets the suffix _2, or the one after the largest
        suffix given to it (see Trajectory.infillTrajectory()).

    Arguments:
        meteors: [list] MeteorObservation objects, in the order they are given to the solver.

    Return:
        [list] Station IDs.
    """

    station_ids = []
    for meteor in meteors:

        station_id = str(meteor.station_id)

        if station_id in station_ids:

            # Suffixes already given to this station
            suffixes = [int(sid.split('_')[-1]) for sid in station_ids \
                if sid.startswith(station_id + '_') and sid.split('_')[-1].isdigit()]

            station_id += '_' + str(max(suffixes) + 1 if suffixes else 2)

        station_ids.append(station_id)

    return station_ids



def parseStationOffsets(offsets_str):
    """ Parse the time offsets given per station on the command line, e.g. "CA001A:0.42,CA0005:-0.3".

    Arguments:
        offsets_str: [str] The offsets. Anything else than a string (e.g. True or None) gives none.

    Return:
        [dict] {station ID: time offset (s)}.
    """

    if not isinstance(offsets_str, str):
        return {}

    offsets = {}
    for entry in offsets_str.split(','):
        if ':' in entry:
            station_id, offset = entry.rsplit(':', 1)
            offsets[station_id] = float(offset)

    return offsets



def formatStationOffsets(offsets):
    """ Format time offsets per station as they are given on the command line (see parseStationOffsets()).

    Arguments:
        offsets: [dict] {station ID: time offset (s)}.

    Return:
        [str] The offsets, None if there are none.
    """

    if not offsets:
        return None

    return ",".join("{:s}:{:.6f}".format(station_id, offset) for station_id, offset in offsets.items())



def fragmentStationOffsets(offsets, main_ids, station_ids, meteors):
    """ Rename the time offsets given per station for the main trajectory to the station IDs of a fragment.
        A station with several files can have other IDs in the fragment, e.g. when the fragment is not in its
        first file.

    Arguments:
        offsets: [dict] {station ID in the main trajectory: time offset (s)}, see parseStationOffsets().
        main_ids: [dict] {ecsv_file: station ID in the main trajectory}.
        station_ids: [list] Station IDs of the observations of the fragment, see solverStationIDs().
        meteors: [list] MeteorObservation objects of the fragment.

    Return:
        [dict] {station ID in the fragment: time offset (s)}.
    """

    frag_offsets = {}
    for station_id, meteor in zip(station_ids, meteors):

        # A file of the main trajectory takes the offset given under its ID there, another file the one given
        #   under its own ID, unless that ID is the one of another file of the main trajectory
        main_id = main_ids.get(meteor.ecsv_file)
        if main_id is None:
            if station_id in main_ids.values():
                continue

            main_id = station_id

        if main_id in offsets:
            frag_offsets[station_id] = offsets[main_id]

    return frag_offsets



def solvedObservations(traj, input_meteors):
    """ Match the observations a trajectory was solved from to the solved ones.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        input_meteors: [list] MeteorObservation objects it was solved from, from loadECSVs(), in the order
            they were given to the solver.

    Return:
        [dict] {ecsv_file: ObservedPoints object} of every input observation matched by a solved one which was
            not ignored, by the station ID the solver gave it (see solverStationIDs()), its number of points
            and its time steps.
    """

    solved = {str(obs.station_id): obs for obs in traj.observations}

    matched = {}
    for station_id, meteor in zip(solverStationIDs(input_meteors), input_meteors):

        obs = solved.get(station_id)

        # Skip the stations the solver ignored, e.g. without an overlap in time to estimate their offsets
        if (obs is None) or getattr(obs, 'ignore_station', False):
            continue

        # Check that the solved observation has the same points
        if len(meteor.time_data) != len(obs.JD_data):
            continue

        if not np.allclose(np.array(meteor.time_data) - meteor.time_data[0], \
            (obs.JD_data - obs.JD_data[0])*86400, atol=1e-3):
            continue

        matched[meteor.ecsv_file] = obs

    return matched



def appliedTimeOffsets(traj, input_meteors):
    """ Compute the time offset applied to every observation of a solved trajectory, as the shift of its
        times from the input ones. It includes the offsets fixed in the input, and can differ by about a
        millisecond from the reported timing offsets, which do not account for every iteration of the timing
        estimation.

    Arguments:
        traj: [Trajectory object] Solved trajectory.
        input_meteors: [list] MeteorObservation objects it was solved from, from loadECSVs(), in the order
            they were given to the solver.

    Return:
        [dict] {ecsv_file: time offset (s)} of every input observation used in the trajectory (see
            solvedObservations()).
    """

    solved = solvedObservations(traj, input_meteors)

    return {meteor.ecsv_file: np.mean(solved[meteor.ecsv_file].JD_data - meteor.jdt_ref \
        - np.array(meteor.time_data)/86400)*86400 for meteor in input_meteors if meteor.ecsv_file in solved}



def originalPicksTrajectory(traj):
    """ Load the solution with the original picks of a trajectory solved with the Monte Carlo runs, for
        which the solver returns the best of the runs instead. It is loaded from the pickle saved with the
        results.

    Arguments:
        traj: [Trajectory object] Solved trajectory, from solveTrajectoryGeneric().

    Return:
        [Trajectory object] The solution with the original picks, with the uncertainties of the Monte Carlo
            runs. The given trajectory if it was solved without them, or if its results were not saved.
    """

    if (traj.uncertainties is None) or (not traj.save_results):
        return traj

    traj_path = os.path.join(traj.output_dir, traj.file_name + '_trajectory.pickle')
    if not os.path.isfile(traj_path):
        return traj

    return loadPickle(*os.path.split(traj_path))



def saveWithOriginalPicks(traj, **attributes):
    """ Set attributes of the solution with the original picks of a trajectory, and save it again in the
        pickle of its results, so that the pickle keeps what is computed after the solver.

    Arguments:
        traj: [Trajectory object] Solved trajectory, from solveTrajectoryGeneric().

    Keyword arguments:
        **attributes: Values to set, by attribute name.

    Return:
        [Trajectory object] The solution with the original picks (see originalPicksTrajectory()), saved again
            only if its results were saved.
    """

    # Set the attributes of the solution with the original picks
    traj_orig = originalPicksTrajectory(traj)
    for name, value in attributes.items():
        setattr(traj_orig, name, value)

    # Save it over the pickle of the results
    traj_path = os.path.join(traj.output_dir, traj.file_name + '_trajectory.pickle')
    if traj.save_results and os.path.isfile(traj_path):
        savePickle(traj_orig, *os.path.split(traj_path))


    return traj_orig



def addToReport(traj, report):
    """ Print a report, and add it to the one saved with the results of a trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory, from solveTrajectoryGeneric().
        report: [str] The report.
    """

    print(report)

    # Append it to the saved report
    report_path = os.path.join(traj.output_dir, traj.file_name + '_report.txt')
    if traj.save_results and os.path.isfile(report_path):
        with open(report_path, 'a') as f:
            f.write(report)



def updateKML(traj, measured=False, fragments=None, flares=None):
    """ Save the 3D KML of the main trajectory again, with its additional fragments and its flares.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).

    Keyword arguments:
        measured: [bool] Whether the 3D KML has the measured points. False by default.
        fragments: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories(). None by default.
        flares: [list] Flare points, from FlareHeights.flareHeights(). None by default.
    """

    try:
        trajectoryToKML(traj, os.path.join(traj.output_dir, traj.file_name + '_3D.kml'), measured=measured, \
            fragments=fragments, flares=flares)

    except Exception as e:
        print("WARNING: The 3D KML could not be saved with the fragments and the flares: {:s}".format( \
            repr(e)))



def monteCarloRuns(traj):
    """ Load the trajectories of the Monte Carlo runs of a solved trajectory, from the uncertainties saved
        with its results.

    Arguments:
        traj: [Trajectory object] Solved trajectory, the solution with the original picks or the best of the
            Monte Carlo runs.

    Return:
        [list] Trajectory objects of the runs, empty if it was solved without them or if its results were not
            saved.
    """

    if (traj.uncertainties is None) or (not traj.save_results):
        return []

    mc_path = os.path.join(traj.output_dir, 'Monte Carlo', traj.file_name + '_mc_uncertainties.pickle')
    if not os.path.isfile(mc_path):
        return []

    return list(getattr(loadPickle(*os.path.split(mc_path)), 'mc_traj_list', []))



def solveFragmentTrajectories(traj, ecsv_paths, reuse_timing=True, systematics=True, calib_error=None, \
    radec_per_point=True, **kwargs):
    """ Solve the trajectories of the additional fragments described in ECSV files (see ecsvFragments()) with
        the original solver, after the main one and with the same options. Each one is saved in a fragment_k
        folder of the output directory of the main trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        reuse_timing: [bool] Fix the time offsets of the stations to the ones of the main trajectory, those
            of its solution with the original picks, instead of estimating them again from the fewer points
            of every fragment. Only used when the time offsets are estimated, as otherwise the fragments
            take the fixed ones of the main trajectory anyway. True by default.
        systematics: [bool] Include in the Monte Carlo uncertainties of every fragment the systematic errors
            of the stations, measured on the main trajectory if it has 3 stations or more (see
            StationSystematics). True by default.
        calib_error: [tuple] Error of the astrometric calibration (see calibrationErrorFromArcsec()) of the
            stations whose file does not give it. None by default.
        radec_per_point: [bool] How the R.A./Dec. of the points are converted, see loadECSVs(). True by
            default.
        **kwargs: Keyword arguments for the trajectory solver, those the main trajectory was solved with.

    Return:
        [list] (fragment, trajectory) of every fragment solved, with the solution with the original picks
            (see originalPicksTrajectory()).
    """

    _, input_meteors = loadECSVs(ecsv_paths, no_prepare=True)
    main_offsets = appliedTimeOffsets(originalPicksTrajectory(traj), input_meteors)

    # Station IDs of the files in the main trajectory, under which the offsets on the command line are given
    main_ids = dict(zip([meteor.ecsv_file for meteor in input_meteors], solverStationIDs(input_meteors)))

    # The time offsets are estimated unless the timing estimation was turned off, or given offsets
    #   for every station (estimate_timing_vel is then False or a string)
    estimate_timing = (kwargs.get('estimate_timing_vel', True) is True)

    # Measure the systematic errors of the stations on the main trajectory, which needs 3 distinct stations
    main_errors = {}
    if systematics and kwargs.get('monte_carlo', True):

        used_ids = [str(meteor.station_id) for meteor in input_meteors if np.any(pointsToUse(meteor))]
        if len(set(used_ids)) >= 3:
            traj_orig = originalPicksTrajectory(traj)
            main_errors = stationSystematicErrors(traj_orig)

        if not main_errors:
            print("The systematic errors of the stations can only be measured with 3 stations or more in " \
                "the main trajectory, the uncertainties of the fragments do not include them.")

    fragment_trajs = []
    for fragment in ecsvFragments(ecsv_paths):

        print()
        print("Solving the trajectory of fragment {:d}...".format(fragment))

        # A fragment needs two stations, which several files of the same station are not
        _, meteor_list = loadECSVs(ecsv_paths, no_prepare=True, radec_per_point=radec_per_point, \
            fragment=fragment)
        n_stations = len(set(str(meteor.station_id) for meteor in meteor_list))

        # Use the given error of the astrometric calibration for the stations without one
        for meteor in meteor_list:
            if meteor.calib_error is None:
                meteor.calib_error = calib_error

        if n_stations < 2:
            print("Fragment {:d} has enough points (4 or more) from only {:d} station(s), but 2 are needed, "
                "skipping.".format(fragment, n_stations))
            continue

        jdt_ref, meteor_list = prepareObservations(meteor_list)

        # Station IDs the solver will give the observations of the fragment
        station_ids = solverStationIDs(meteor_list)

        # Offsets fixed on the command line, under the station IDs of the fragment
        given_fixed = fragmentStationOffsets(parseStationOffsets(kwargs.get('fixed_times')), main_ids, \
            station_ids, meteor_list)

        frag_kwargs = dict(kwargs)
        if not estimate_timing:

            # Without the timing estimation, keep the offsets given for every station, under the IDs of the
            #   fragment
            if isinstance(kwargs.get('estimate_timing_vel'), str):
                given = fragmentStationOffsets(parseStationOffsets(kwargs['estimate_timing_vel']), main_ids, \
                    station_ids, meteor_list)
                frag_kwargs['estimate_timing_vel'] = formatStationOffsets(given) or False

        elif reuse_timing:

            # Fix the offsets of the stations in the main trajectory, which are then kept in the Monte Carlo
            #   runs too, and those fixed on the command line for the other ones. They are given as fixed
            #   times with the timing estimation on, so that the timing residuals the Monte Carlo runs are
            #   checked against are still computed
            fixed = dict(given_fixed)
            for station_id, meteor in zip(station_ids, meteor_list):
                if meteor.ecsv_file in main_offsets:
                    fixed[station_id] = main_offsets[meteor.ecsv_file]

            missing = [station_id for station_id in station_ids if station_id not in fixed]
            if missing:
                print("Stations not in the main trajectory, whose time offsets are estimated:", \
                    ", ".join(missing))

            frag_kwargs['fixed_times'] = formatStationOffsets(fixed)

        elif isinstance(kwargs.get('fixed_times'), str):
            frag_kwargs['fixed_times'] = formatStationOffsets(given_fixed)

        # Add the systematic errors of the stations at the fragment to its Monte Carlo runs
        if main_errors:
            frag_kwargs['mc_systematics'] = systematicErrorSize(traj_orig, main_errors, meteor_list)
            print("Systematic errors of the stations in the Monte Carlo runs: {:.1f} arcsec across the " \
                "trajectory, {:.1f} arcsec/km along it".format( \
                np.degrees(frag_kwargs['mc_systematics']['sigma_c'])*3600, \
                np.degrees(frag_kwargs['mc_systematics']['sigma_g'])*3600*1000))

        frag_traj = solveTrajectoryGeneric(jdt_ref, meteor_list, \
            os.path.join(traj.output_dir, "fragment_{:d}".format(fragment)), **frag_kwargs)

        if frag_traj is None:
            print("The trajectory of fragment {:d} could not be solved.".format(fragment))
            continue

        fragment_trajs.append((fragment, originalPicksTrajectory(frag_traj)))

    return fragment_trajs



def convergenceAngle(traj):
    """ Get the convergence angle of the best pair of stations of a solved trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [float] The angle (deg), None if the solver did not compute it.
    """

    best = getattr(traj, 'best_conv_inter', None)
    if best is None:
        return None

    return np.degrees(best.conv_angle)



def trajectoryModelPoints(traj):
    """ Get the ECI positions on the fitted path of a solved trajectory (with the gravity drop, if corrected),
        sorted by time, with their Julian dates.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        (jd, eci): [tuple of ndarrays] Julian dates and ECI positions (m) of its used points.
    """

    used = [obs for obs in traj.observations if not obs.ignore_station]
    jd = np.concatenate([obs.JD_data[obs.ignore_list == 0] for obs in used])
    eci = np.concatenate([obs.model_eci[obs.ignore_list == 0] for obs in used])
    order = np.argsort(jd)

    return jd[order], eci[order]



def offMainPath(traj, frag_traj, drag_fit, vectors=False):
    """ Compute how far the first and the last point of a fragment are from the main path, each one from the
        point of the main path as far along it. A fragment which lags follows the path of the main one over
        the ground, so its points are first turned with the Earth to when the main one was there.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.
        frag_traj: [Trajectory object] Solved trajectory of the fragment.
        drag_fit: [DragFit object] Drag fit of the main fragment, from mainDragFit(), for when it was at every
            place. Without it (None) the points are not turned, nor for a solution with fixed stations, whose
            frame rotates with the Earth.

    Keyword arguments:
        vectors: [bool] Return the offsets from the main path as ECI vectors (m) instead of their lengths.
            False by default.

    Return:
        (off_first, off_last): [tuple] The distances (m), or the offsets if vectors is True.
    """

    def interpolate(x, xp, fp):
        """ Interpolate fp(xp) linearly at x, extrapolating linearly from the end points. """

        if (x < xp[0]) and (xp[1] > xp[0]):
            return fp[0] + (x - xp[0])*(fp[1] - fp[0])/(xp[1] - xp[0])

        if (x > xp[-1]) and (xp[-1] > xp[-2]):
            return fp[-1] + (x - xp[-1])*(fp[-1] - fp[-2])/(xp[-1] - xp[-2])

        return np.interp(x, xp, fp)


    # Distance travelled along the main path by each of its points
    _, main_eci = trajectoryModelPoints(traj)
    direction = -vectNorm(traj.radiant_eci_mini)
    main_along = np.dot(main_eci - traj.state_vect_mini, direction)
    along_order = np.argsort(main_along)

    turn_points = (drag_fit is not None) and (getattr(traj, 'orbit_los_success', True) is not False)


    def crossOffset(point, time):
        """ Compute the offset (m) of a point across the main path, from its point as far along. """

        along = np.dot(point - traj.state_vect_mini, direction)

        # Turn the point with the Earth to when the main fragment was there. That moves it along the path too,
        #   by little, so three steps are enough
        turned = point
        for _ in range(3 if turn_points else 0):

            delay = np.nan_to_num(time - drag_fit.timeAtLength(along))
            turned = groundFixed(point[None, :], delay)[0]
            along = np.dot(turned - traj.state_vect_mini, direction)

        # Point of the main path as far along as the given one, with the gravity drop
        main_point = np.array([interpolate(along, main_along[along_order], main_eci[along_order, i]) \
            for i in range(3)])
        diff = turned - main_point

        return diff - np.dot(diff, direction)*direction


    frag_jd, frag_eci = trajectoryModelPoints(frag_traj)
    off_first, off_last = [crossOffset(frag_eci[i], (frag_jd[i] - traj.jdt_ref)*86400) for i in (0, -1)]

    if vectors:
        return off_first, off_last

    return vectMag(off_first), vectMag(off_last)



def offMainPathSigma(traj, frag_traj, main_runs, frag_runs, drag_fit):
    """ Compute how far the first and the last point of a fragment are from the main path in units of the
        uncertainty of both paths there. It is the Mahalanobis distance across the main path, with the
        scatter of the lines of the Monte Carlo runs of both trajectories where they cross it.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.
        frag_traj: [Trajectory object] Solved trajectory of the fragment.
        main_runs: [list] Trajectories of the Monte Carlo runs of the main fragment (see monteCarloRuns()).
        frag_runs: [list] Trajectories of the Monte Carlo runs of the fragment.
        drag_fit: [DragFit object] Drag fit of the main fragment (see offMainPath()).

    Return:
        (sigma_first, sigma_last): [tuple] The distances in units of the uncertainty, None with fewer than
            FRAGMENT_MIN_MC_RUNS runs of either trajectory or without any scatter.
    """

    if min(len(main_runs), len(frag_runs)) < FRAGMENT_MIN_MC_RUNS:
        return None, None

    # Two directions across the main path
    direction = -vectNorm(traj.radiant_eci_mini)
    across_1 = vectNorm(np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))]))
    across = np.array([across_1, np.cross(direction, across_1)])

    def crossings(runs, point):
        """ Compute where the lines of Monte Carlo runs cross the plane across the main path through a point,
            as offsets from the point in that plane (m).
        """

        state_vects = np.array([run.state_vect_mini for run in runs])
        run_dirs = -np.array([vectNorm(run.radiant_eci_mini) for run in runs])

        # Move along every line to the plane
        with np.errstate(divide='ignore', invalid='ignore'):
            dist = np.dot(point - state_vects, direction)/np.dot(run_dirs, direction)

        return np.dot(state_vects + dist[:, np.newaxis]*run_dirs - point, across.T)


    _, frag_eci = trajectoryModelPoints(frag_traj)
    offsets = offMainPath(traj, frag_traj, drag_fit, vectors=True)

    sigmas = []
    for point, offset in zip((frag_eci[0], frag_eci[-1]), offsets):

        # The runs of the two trajectories are independent, so their scatters add up
        cov = np.cov(crossings(main_runs, point).T) + np.cov(crossings(frag_runs, point).T)

        # Without any scatter, or with a run parallel to the plane, which never crosses it
        if not (np.linalg.det(cov) > 0):
            sigmas.append(None)
            continue

        offset = np.dot(across, offset)
        sigmas.append(np.sqrt(np.dot(offset, np.linalg.solve(cov, offset))))

    return sigmas[0], sigmas[1]



def projectionMismatch(t_a, along_a, t_b, along_b, deg=2):
    """ Measure how far apart along the path the projections of a fragment from two stations are at the same
        times, as the constant difference of the second station in a joint polynomial fit of their positions
        in time. The points further from the fit than 4 times its robust scatter are dropped, keeping at
        least 2 points of each station.

    Arguments:
        t_a: [ndarray] Times of the points of the first station (s).
        along_a: [ndarray] Their positions along the path (m).
        t_b: [ndarray] Times of the points of the second station (s).
        along_b: [ndarray] Their positions along the path (m).

    Keyword arguments:
        deg: [int] Degree of the polynomial, lowered when there are few points. 2 by default.

    Return:
        [float] Position of the second station minus that of the first (m), None with too few points.
    """

    t = np.concatenate([t_a, t_b])
    along = np.concatenate([along_a, along_b])
    is_b = np.concatenate([np.zeros(len(t_a)), np.ones(len(t_b))])

    deg = min(deg, len(t) - 3)
    if deg < 1:
        return None

    design = np.column_stack([(t - np.mean(t))**p for p in range(deg + 1)] + [is_b])

    # Drop the outliers, with a scatter of at least a metre for points without noise
    good = np.ones(len(t), dtype=bool)
    for _ in range(4):

        coeffs = np.linalg.lstsq(design[good], along[good], rcond=None)[0]
        residuals = along - design.dot(coeffs)
        scatter = 1.4826*np.median(np.abs(residuals[good]))
        new_good = np.abs(residuals) < 4*max(scatter, 1.0)

        if (np.sum(new_good & (is_b == 0)) < 2) or (np.sum(new_good & (is_b == 1)) < 2) \
            or np.array_equal(new_good, good):
            break

        good = new_good

    return np.linalg.lstsq(design[good], along[good], rcond=None)[0][-1]



def stationsApart(traj):
    """ Measure how far apart along the path of a solved trajectory every two of its stations see the meteor
        at the same times, from their points on the path (see projectionMismatch()). Stations which measured
        different fragments under one number give a line on which they are far apart, unless the time
        offsets were estimated for that line, which absorbs it.

    Arguments:
        traj: [Trajectory object] Solved trajectory.

    Return:
        [dict] {(station ID, station ID): distance (m)} for every two stations with 3 used points or more.
    """

    direction = -vectNorm(traj.radiant_eci_mini)

    tracks = {}
    for obs in traj.observations:

        if getattr(obs, 'ignore_station', False):
            continue

        used = np.array(obs.ignore_list) == 0
        if np.sum(used) < 3:
            continue

        tracks[str(obs.station_id)] = ((np.array(obs.JD_data)[used] - traj.jdt_ref)*86400, \
            np.dot(np.array(obs.model_eci)[used] - traj.state_vect_mini, direction))

    apart = {}
    for station_a, station_b in itertools.combinations(sorted(tracks), 2):

        (t_a, along_a), (t_b, along_b) = tracks[station_a], tracks[station_b]
        mismatch = projectionMismatch(t_a, along_a, t_b, along_b)
        if mismatch is not None:
            apart[(station_a, station_b)] = abs(mismatch)

    return apart



def mainDragFit(traj):
    """ Fit the motion of the main fragment along its path under drag, which also gives it past its last
        point. The ballistic coefficient can jump at the flares, as in the solver, if it kept their knots.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.

    Return:
        [DragFit object] The fit, None if the motion could not be fitted.
    """

    # Take the heights of the knots the solver used at the flares
    info = getattr(traj, 'flare_knot_info', None)
    knot_hts = None if ((info is None) or (info['dropped'] is not None)) else info['hts']

    try:
        return DragFit(traj, knot_hts=knot_hts)

    except ValueError as e:
        print("The motion of the main fragment could not be modelled: {:s}".format(str(e)))
        return None



def distanceAhead(traj, frag_traj, drag_fit):
    """ Compute how far ahead of the main fragment the first and the last point of a fragment are, along the
        main path at the same times.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.
        frag_traj: [Trajectory object] Solved trajectory of the fragment.
        drag_fit: [DragFit object] Drag fit of the main fragment, see mainDragFit().

    Return:
        (ahead_first, ahead_last): [tuple] The distances (m), NaN at the times the drag fit does not reach.
    """

    # Take the positions of the main fragment at the times of the points
    frag_jd, frag_eci = trajectoryModelPoints(frag_traj)
    frag_t = (frag_jd - traj.jdt_ref)*86400
    main_eci = drag_fit.eciAtLength(drag_fit.lengthAtTime(frag_t))
    ahead = np.dot(frag_eci - main_eci, -vectNorm(traj.radiant_eci_mini))

    return valuesAtEnds(frag_t, ahead, FRAGMENT_END_WINDOW)



def fragmentComparison(traj, fragment_trajs, drag_fit, reuse_timing=True):
    """ Summarize how the trajectories of additional fragments differ from the main one, to judge at a
        glance whether they are consistent with it.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().
        drag_fit: [DragFit object] Drag fit of the main fragment, from mainDragFit(). Without it (None) the
            distances of the fragments ahead of the main one are not given (see also offMainPath()).

    Keyword arguments:
        reuse_timing: [bool] Whether the fragments took the time offsets of the main trajectory. True by
            default.

    Return:
        [str] The summary.
    """

    def radiantSigma(t):
        """ Compute the 1 sigma of the geocentric radiant (rad) from the Monte Carlo runs, None without
            them.
        """

        un = t.uncertainties
        if (un is None) or (getattr(un, 'ra_g', None) is None) or (getattr(un, 'dec_g', None) is None):
            return None

        return np.hypot(un.ra_g*np.cos(t.orbit.dec_g), un.dec_g)


    def valueSigma(t, name):
        """ Get the 1 sigma of a value from the Monte Carlo runs, None without them. """

        if t.uncertainties is None:
            return None

        return getattr(t.uncertainties, name, None)


    def sigmaStr(diff, sig1, sig2):
        """ Format the difference in units of the combined 1 sigma, if both are known. """

        if (sig1 is None) or (sig2 is None) or (np.hypot(sig1, sig2) == 0):
            return ""

        return " ({:.1f} sigma)".format(abs(diff)/np.hypot(sig1, sig2))


    main_jd, _ = trajectoryModelPoints(traj)

    # Monte Carlo runs of the main fragment, for the distance off its path in sigma
    main_runs = monteCarloRuns(traj)


    def stationsPoints(t):
        """ Format the number of stations and points used in a trajectory. """

        used = [obs for obs in t.observations if not obs.ignore_station]

        return "{:d} / {:d}".format(len(used), sum(np.count_nonzero(obs.ignore_list == 0) for obs in used))


    out_str = "\n"
    out_str += "Additional fragments compared with the main fragment (fragment 0)\n"
    out_str += "-----------------------------------------------------------------\n"
    out_str += "Time offsets of the stations: {:s}\n".format("those of the main trajectory" if reuse_timing \
        else "estimated for every fragment")
    if traj.uncertainties is None:
        out_str += "Without the Monte Carlo runs the differences cannot be compared with the uncertainties.\n"
    else:
        out_str += "Solutions with the original picks, with the uncertainties (1 sigma) of the Monte Carlo " \
            "runs.\n"

        if any(getattr(frag_traj, 'mc_systematics', None) is not None for _, frag_traj in fragment_trajs):
            out_str += "The uncertainties of the fragments include the systematic errors of the stations, " \
                "measured on the main trajectory.\n"

    if not fragment_trajs:
        out_str += "\nNone of the additional fragments could be solved.\n"

    for fragment, frag_traj in fragment_trajs:

        out_str += "\n"
        out_str += "Fragment {:d}\n".format(fragment)
        out_str += "  Stations / points     : {:s} (main fragment: {:s})\n".format( \
            stationsPoints(frag_traj), stationsPoints(traj))

        # Warn about stations which hardly converge for the fragment, which leave its line unconstrained
        conv_angle, main_conv_angle = convergenceAngle(frag_traj), convergenceAngle(traj)
        if conv_angle is not None:
            out_str += "  Convergence angle     : {:.1f} deg{:s}\n".format(conv_angle, \
                "" if main_conv_angle is None else " (main fragment: {:.1f} deg)".format(main_conv_angle))
            if conv_angle < FRAGMENT_MIN_CONVERGENCE:
                out_str += "  NOTE: less than {:.0f} deg, the least the trajectory correlator of WMPL " \
                    "takes: its trajectory\n        is poorly constrained\n".format(FRAGMENT_MIN_CONVERGENCE)

        if (frag_traj.orbit is not None) and (traj.orbit is not None) and (frag_traj.orbit.ra_g is not None) \
            and (traj.orbit.ra_g is not None):

            radiant_diff = angleBetweenSphericalCoords(traj.orbit.dec_g, traj.orbit.ra_g, \
                frag_traj.orbit.dec_g, frag_traj.orbit.ra_g)
            out_str += "  Geocentric radiant    : {:.3f} deg from the main one{:s}\n".format( \
                np.degrees(radiant_diff), sigmaStr(radiant_diff, radiantSigma(traj), radiantSigma(frag_traj)))

            v_g_diff = frag_traj.orbit.v_g - traj.orbit.v_g
            out_str += "  Geocentric velocity   : {:.3f} km/s ({:+.3f} km/s{:s})\n".format( \
                frag_traj.orbit.v_g/1000, v_g_diff/1000, \
                sigmaStr(v_g_diff, valueSigma(traj, 'v_g'), valueSigma(frag_traj, 'v_g')))

        v_init_diff = frag_traj.v_init - traj.v_init
        out_str += "  Initial velocity      : {:.3f} km/s ({:+.3f} km/s{:s})\n".format( \
            frag_traj.v_init/1000, v_init_diff/1000, \
            sigmaStr(v_init_diff, valueSigma(traj, 'v_init'), valueSigma(frag_traj, 'v_init')))

        out_str += "  Begin / end height    : {:.2f} / {:.2f} km (main fragment: {:.2f} / {:.2f} " \
            "km)\n".format(frag_traj.rbeg_ele/1000, frag_traj.rend_ele/1000, traj.rbeg_ele/1000, \
            traj.rend_ele/1000)

        off_first, off_last = offMainPath(traj, frag_traj, drag_fit)

        # The distances in units of the uncertainty of both paths, with their Monte Carlo runs
        sigmas = offMainPathSigma(traj, frag_traj, main_runs, monteCarloRuns(frag_traj), drag_fit)
        off_sigmas = ["" if sigma is None else " ({:.1f} sigma)".format(sigma) for sigma in sigmas]
        out_str += "  Off the main path     : {:.0f} m at the fragment's first point{:s}, {:.0f} m at its " \
            "last{:s}\n".format(off_first, off_sigmas[0], off_last, off_sigmas[1])

        # Warn about a fragment too far from the main path to have come from the main fragment, unless it is
        #   within the uncertainty of both paths
        known = [sigma for sigma in sigmas if sigma is not None]
        if (max(off_first, off_last) > FRAGMENT_OFF_PATH_LIMIT) and known \
            and (max(known) <= FRAGMENT_OFF_PATH_SIGMA):
            out_str += "  NOTE: more than {:.1f} km off the main path, but within {:.0f} sigma: its " \
                "trajectory is poorly constrained\n".format(FRAGMENT_OFF_PATH_LIMIT/1000, \
                FRAGMENT_OFF_PATH_SIGMA)

        elif max(off_first, off_last) > FRAGMENT_OFF_PATH_LIMIT:
            out_str += "  NOTE: more than {:.1f} km off the main path, where no fragment of the main one " \
                "was in simulated\n        fireballs: another body, different fragments measured by the " \
                "stations, or a poorly\n        constrained trajectory?\n" \
                .format(FRAGMENT_OFF_PATH_LIMIT/1000)

        # Warn about stations which see the fragment at different places along its path at the same times, as
        #   when they measured different fragments under one number. Time offsets estimated for the fragment
        #   would absorb it
        apart = stationsApart(frag_traj) if (reuse_timing and (len(frag_traj.observations) > 1)) else {}
        if apart:

            pairs = ["{:s}-{:s} {:.0f} m".format(station_a, station_b, dist) \
                for (station_a, station_b), dist in sorted(apart.items())]
            out_str += "  Stations apart        : {:s}\n".format(",\n                          ".join( \
                ", ".join(pairs[i:i + 3]) for i in range(0, len(pairs), 3)))
            out_str += "                          along the path at the same times\n"

            if max(apart.values()) > FRAGMENT_TIMING_LIMIT:
                out_str += "  NOTE: more than {:.1f} km apart, which hardly any fragment of the main one " \
                    "was in simulated\n        fireballs: different fragments measured by the " \
                    "stations?\n".format(FRAGMENT_TIMING_LIMIT/1000)

        # Give how far ahead of the main fragment it is, where the motion of that one is known
        ahead = (np.nan, np.nan) if (drag_fit is None) else distanceAhead(traj, frag_traj, drag_fit)
        ahead_first, ahead_last = ["not known" if np.isnan(dist) else "{:+.0f} m".format(dist) \
            for dist in ahead]
        out_str += "  Ahead of the main one : {:s} at the fragment's first point, {:s} at its last (at the " \
            "same time)\n".format(ahead_first, ahead_last)

        # Warn that the motion of the main fragment is extrapolated where it was not seen
        frag_jd, _ = trajectoryModelPoints(frag_traj)
        outside = max(frag_jd[-1] - main_jd[-1], main_jd[0] - frag_jd[0])*86400
        if (outside > 0.05) and np.any(np.isfinite(ahead)):
            out_str += "  NOTE: the fragment is seen {:.2f} s outside the main one, whose motion there is " \
                "extrapolated\n        with its drag fit\n".format(outside)

        out_str += "  First seen            : {:+.3f} s from the main fragment\n".format( \
            (frag_traj.rbeg_jd - traj.rbeg_jd)*86400)

    return out_str



def mainFlight(traj, **kwargs):
    """ Prepare the flights of the additional fragments from the main one.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).

    Keyword arguments:
        **kwargs: Keyword arguments of FragmentFlight, e.g. the errors of the points or the ablation
            coefficient.

    Return:
        [FragmentFlight object] The flights, None if the motion of the main fragment could not be modelled.
    """

    drag_fit = mainDragFit(traj)
    if drag_fit is None:
        return None

    try:
        return FragmentFlight(traj, drag_fit=drag_fit, **kwargs)

    except ValueError as e:
        print("The fragments could not be compared with the main path: {:s}".format(str(e)))
        return None



def fragmentFlights(flight, fragment_trajs, projections=None):
    """ Fit the flights of additional fragments from their separation from the main one to where every station
        saw them. Only their lines of sight are used, not their trajectories, which are poor if the stations
        hardly converge (see wmpl.Utils.FragmentFlight).

    Arguments:
        flight: [FragmentFlight object] Flights from the main trajectory, from mainFlight().
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().

    Keyword arguments:
        projections: [list] Fragments projected on the main trajectory, from
            FragmentProjections.unsolvedFragments(). Those without a trajectory are flown to their lines of
            sight too. None by default.

    Return:
        [dict] {fragment: FragmentFit object}, None for a fragment seen as early as the main one.
    """

    # Collect the station, the Julian dates, the station positions and the lines of sight of every fragment
    sights = {}
    for fragment, frag_traj in fragment_trajs:
        for obs in frag_traj.observations:

            if obs.ignore_station:
                continue

            used = np.array(obs.ignore_list) == 0
            sights.setdefault(fragment, []).append((str(obs.station_id), obs.JD_data[used], \
                obs.stat_eci_los[used], obs.meas_eci_los[used]))

    # Add the fragments without a trajectory
    solved = [fragment for fragment, _ in fragment_trajs]
    for projection in (projections or []):
        if projection['fragment'] not in solved:
            sights.setdefault(projection['fragment'], []).append((projection['station_id'], \
                projection['jd'], projection['stat'], projection['los']))

    fits = {}
    for fragment, stations in sights.items():

        # Take the times from the reference time of the main trajectory
        station_ids = [station_id for station_id, jd, _, _ in stations for _ in jd]
        times = (np.concatenate([jd for _, jd, _, _ in stations]) - flight.traj.jdt_ref)*86400

        fits[fragment] = flight.fit(station_ids, times, np.vstack([stat for _, _, stat, _ in stations]), \
            np.vstack([los for _, _, _, los in stations]))


    return fits



def fragmentFlightReport(fits, flares=None):
    """ Summarize the flights of additional fragments from their separation from the main one.

    Arguments:
        fits: [dict] {fragment: FragmentFit object}, from fragmentFlights().

    Keyword arguments:
        flares: [list] Flare points, from FlareHeights.flareHeights(), to give also the values of every
            fragment if it separated at each flare. None by default.

    Return:
        [str] The summary, empty without fragments.
    """

    if not fits:
        return ""


    def intervalStr(quantiles, scale=1.0, digits=3):
        """ Format the median and the 95 % interval of a value. """

        return "{0:#.{3:d}g} ({1:#.{3:d}g} - {2:#.{3:d}g})".format(quantiles[2]/scale, quantiles[0]/scale, \
            quantiles[-1]/scale, digits)


    def errorsStr(fit):
        """ Format the errors of the points of a fragment along the path. """

        errors_str = "{:.0f} m each, ".format(np.median(fit.point_std))
        if np.any(fit.drift_std > 0):
            errors_str += "{:.0f} m of drift over {:g} s, ".format(np.median(fit.drift_std), fit.drift_time)

        return errors_str + "{:.0f} m common to each station".format( \
            np.median(np.linalg.norm(fit.shared_errors, axis=0)))


    out_str = "\n"
    out_str += "Flights of the additional fragments from their separation from the main one\n"
    out_str += "--------------------------------------------------------------------------\n"
    out_str += "Every fragment leaves the main one with its velocity, and the air slows it down until " \
        "where it\nwas seen. Medians, with the 95 % intervals.\n"

    # Say what the flights assume, as the values depend on it
    sigmas = [fit.sigma for fit in fits.values() if fit is not None]
    if sigmas:
        out_str += "Assumed: an ablation coefficient of {:g} s^2/km^2 (--fragsigma), a density of {:.0f} " \
            "kg/m^3\nand a Gamma*A of {:.2f}.\n".format(sigmas[0]*1e6, BULK_DENSITY, GAMMA_A)

    for fragment, fit in sorted(fits.items()):

        out_str += "\n"
        out_str += "Fragment {:d}\n".format(fragment)

        if fit is None:
            out_str += "  Seen as early as the main fragment, so its separation was not seen\n"
            continue

        summary = fit.summary()
        out_str += "  Separation height     : {:s} km\n".format(intervalStr(summary['ht_sep'], 1000, 4))
        out_str += "  Ballistic coefficient : {:s} m^2/kg at the separation\n".format( \
            intervalStr(summary['k_sep']))
        out_str += "  Mass                  : {:s} kg at the separation,\n".format( \
            intervalStr(summary['mass_sep']))
        out_str += "                          {:s} kg at its last point\n".format( \
            intervalStr(summary['mass_last']))
        out_str += "  Last point            : {:.2f} km high, at {:s} km/s from the ground\n".format( \
            summary['ht_last'][2]/1000, intervalStr(summary['vel_last'], 1000))
        out_str += "  Points off the flight : {:.0f} m along the path (rms)\n".format(summary['rms'])
        out_str += "  Errors of the points  : {:s}\n".format(errorsStr(fit))

        # Give the values for a separation at every flare, before the fragment was first seen
        if flares:
            out_str += "  If it separated at a flare (dchi2 is how much worse it fits than at any height):\n"

        for number in sorted(set(flare['number'] for flare in (flares or []))):

            hts = [flare['ht'] for flare in flares if flare['number'] == number]
            ht_high, ht_low = max(hts), min(hts)
            span_str = "{:.2f}".format(ht_high/1000)
            if ht_high - ht_low >= 10.0:
                span_str += " - {:.2f}".format(ht_low/1000)

            if (ht_high < fit.ht_range[0]) or (ht_low > fit.ht_range[1]):
                out_str += "    {:s} km: outside the heights at which it could separate\n".format(span_str)
                continue

            at_flare = fit.summary(ht_min=ht_low, ht_max=ht_high)
            if at_flare is None:
                out_str += "    {:s} km: does not fit (dchi2 > 16)\n".format(span_str)
                continue

            out_str += "    {:s} km: dchi2 {:.1f}, K {:s} m^2/kg,\n".format(span_str, \
                at_flare['chi2'] - summary['chi2'], intervalStr(at_flare['k_sep']))
            out_str += "      mass {:s} kg at the separation, {:s} kg at its last point\n".format( \
                intervalStr(at_flare['mass_sep']), intervalStr(at_flare['mass_last']))

        # Compute the probability of its chi-square, with the height and the ballistic coefficient fitted
        probability = scipy.stats.chi2.sf(summary['chi2'], fit.n_points - 2)

        # Warn about a fragment which does not move as one released from the main one
        if probability < FRAGMENT_FLIGHT_MIN_PROBABILITY:
            out_str += "  NOTE: it does not move as one body released from the main one: another body, " \
                "different\n        fragments under one number, a second break-up, or more ablation than " \
                "assumed? Do not\n        use its separation height, ballistic coefficient and mass\n"

        # Warn about a fragment whose lag is within the errors, or which almost stopped
        if (summary['k_sep'][0] < 1.1*FRAGMENT_K_MIN) or (summary['k_sep'][-1] > 0.9*FRAGMENT_K_MAX):
            out_str += "  NOTE: its lag behind the main one only limits its ballistic coefficient and mass\n"


    return out_str



def addFragmentOptions(arg_parser):
    """ Add the options of the additional fragments to the command line arguments parser of the ECSV solver.

    Arguments:
        arg_parser: [ArgumentParser object] Command line arguments parser.

    Return:
        arg_parser: [ArgumentParser object] Parser with the options of the fragments.
    """

    arg_parser.add_argument('--fragments', \
        help="After the main fragment, also solve the trajectories of the additional fragments in the ECSV " \
            "files (columns with a numeric suffix, e.g. azimuth1, as in Appendix 4 of the GFE standard), " \
            "with the same options, and print how they differ from the main one. Each one is saved in a " \
            "fragment_k folder of the output directory.", \
        action="store_true")

    arg_parser.add_argument('--fragnosys', \
        help="With --fragments, do not include in the Monte Carlo uncertainties of the fragments the " \
            "systematic errors of the stations, measured on the main trajectory if it has 3 stations or " \
            "more.", \
        action="store_true")

    arg_parser.add_argument('--fragtimefit', \
        help="With --fragments, estimate the time offsets of the stations for every fragment instead of " \
            "taking the ones of the main trajectory, which are better constrained by its larger number of " \
            "points.", \
        action="store_true")

    arg_parser.add_argument('--fragerr', metavar='METRES', nargs=2, type=float, \
        help="With --fragments, errors of the positions of the fragments along the path, used to fit their " \
            "flights from their separation instead of the estimated ones: the one of every point, and the " \
            "one shared by all points of a station (m, 1 sigma). E.g. --fragerr 100 200")

    arg_parser.add_argument('--fragsigma', metavar='SIGMA', type=float, \
        default=ABLATION_COEFF_CHONDRITE*1e6, \
        help="With --fragments, ablation coefficient of the fragments (s^2/km^2) in their flights from " \
            "their separation, which a short track does not give. {:g} by default.".format( \
            ABLATION_COEFF_CHONDRITE*1e6))

    return arg_parser



def processFragments(traj, ecsv_paths, solver='original', reuse_timing=True, flares=None, **kwargs):
    """ Solve the trajectories of the additional fragments of ECSV files and compare them with the main one.
        The comparison is printed, and the trajectories are kept in the saved solution of the main one and
        added to its 3D KML if it was asked for. They are flown from their separation from the main fragment
        in FragmentProjections.processProjections(), with those which have no trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        solver: [str] Solver the main trajectory was solved with, only "original" is supported. "original" by
            default.
        reuse_timing: [bool] Take the time offsets of the main trajectory (see solveFragmentTrajectories()).
            True by default.
        flares: [list] Flare points of the main fragment, from FlareHeights.processFlares(), for the 3D KML.
            None by default.
        **kwargs: Other keyword arguments of solveFragmentTrajectories(), with those of the trajectory solver.

    Return:
        [list] (fragment, trajectory) of every fragment solved.
    """

    if solver != 'original':
        print("\nThe trajectories of additional fragments can only be solved with the original solver.")
        return []

    if not ecsvFragments(ecsv_paths):
        print("\nThere are no additional fragments in the ECSV files.")
        return []

    fragment_trajs = solveFragmentTrajectories(traj, ecsv_paths, reuse_timing=reuse_timing, **kwargs)

    # Keep the solved fragments in the saved solution
    traj_orig = saveWithOriginalPicks(traj, fragment_trajs=fragment_trajs)

    drag_fit = mainDragFit(traj_orig) if fragment_trajs else None
    print(fragmentComparison(traj_orig, fragment_trajs, drag_fit, reuse_timing=reuse_timing))

    # Save the 3D KML again with the fragments
    if fragment_trajs and kwargs.get('save_kml', False):
        updateKML(traj_orig, measured=kwargs.get('kml_measured', False), fragments=fragment_trajs, \
            flares=flares)

    return fragment_trajs
