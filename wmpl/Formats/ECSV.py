""" Solve the trajectory from observations in ECSV files. """

from __future__ import print_function, division, absolute_import

import os
import sys
import glob
import datetime
import itertools

import numpy as np

from wmpl.Formats.GenericFunctions import addKMLOptions, addSolverOptions, solveTrajectoryGeneric, \
    MeteorObservation, prepareObservations, writeMiligInputFileMeteorObservation
from wmpl.Trajectory.StationSystematics import stationSystematicErrors, systematicErrorSize
from wmpl.Trajectory.Trajectory import calibrationErrorFromArcsec
from wmpl.Utils.DragFit import BULK_DENSITY
from wmpl.Utils.FragmentFlight import FRAGMENT_K_MAX, FRAGMENT_K_MIN, FragmentFlight
from wmpl.Utils.Math import vectNorm, vectMag, angleBetweenSphericalCoords
from wmpl.Utils.Physics import GAMMA_A
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.TrajConversions import datetime2JD, altAz2RADec_vect, equatorialCoordDateToJ2000_vect, jd2Date
from wmpl.Utils.TrajectoryKML import trajectoryToKML



# Use a fixed FPS (not really important in the grand scheme of things, it's just for compatibility with
#   used functions)
FPS = 15



def ecsvFragments(ecsv_paths):
    """ Find the additional fragments described in ECSV files, whose columns have a numeric suffix (e.g.
        ra1, azimuth1) as in Appendix 4 of the GFE standard.

    Arguments:
        ecsv_paths: [list] List of paths to ECSV files.

    Return:
        [list] Sorted numbers of the additional fragments (1, 2, ...), empty if there are none.
    """

    fragments = set()
    for ecsv_file in ecsv_paths:

        with open(ecsv_file) as f:
            header = next((line for line in f if not line.startswith('#')), '')

        for name in header.split(','):

            suffix = name.strip()[len('azimuth'):]
            if name.strip().startswith('azimuth') and suffix.isdigit() and int(suffix):
                fragments.add(int(suffix))

    return sorted(fragments)



def parseECSVDatetime(date):
    """ Parse a time of an ECSV file, in ISO format with or without fractional seconds and a final Z.

    Arguments:
        date: [str] Time, e.g. 2024-01-01T00:00:10.040000.

    Return:
        [datetime] The time.
    """

    # Remove the final Z of UTC times
    date = date.strip()
    if date.endswith('Z'):
        date = date[:-1]

    # Try the format with fractional seconds, then the one without
    for time_format in ["%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"]:
        try:
            return datetime.datetime.strptime(date, time_format)

        except ValueError:
            continue

    raise ValueError("The time {:s} of the ECSV file is not in ISO format".format(date))



def loadECSVs(ecsv_paths, no_prepare=False, radec_per_point=True, fragment=0):
    """ Load meteor observations from ECSV files. 
    
    Arguments:
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        no_prepare: [bool] If True, only load the observations, do not prepare them for the solver.
        radec_per_point: [bool] Have the solver convert each point's R.A./Dec. back to azimuth/altitude at
            that point's own time, at which they were computed from the file. True by default. False is
            incorrect and only for reproducing solutions from before this option existed: it converts them
            all at the reference time, which rotates each line of sight by the Earth's rotation since then.
        fragment: [int] Fragment to load. 0 (default) is the main fragment, without the points flagged as not
            to be used in its trajectory (trajectory_use = False). An additional fragment k is read from the
            columns with the suffix k (e.g. azimuth1), as in Appendix 4 of the GFE standard, which makes the
            suffix 0 optional for the main fragment; files without the columns of the fragment are skipped.
    
    """

    # Init meteor objects
    jdt_ref = None
    meteor_list = []
    for ecsv_file in ecsv_paths:

        
        station_lat = None
        station_lon = None
        station_ele = None
        station_id = None
        image_file = ''
        refraction = {}
        calib_error = {}

        # Load the station information from the ECSV file
        with open(ecsv_file) as f:

            for line in f:
                if line.startswith("#"):

                    # Split a metadata entry into its key and value at the first colon
                    entry = line.lstrip('#').strip()
                    if entry.startswith('-'):
                        entry = entry[1:].strip()

                    entry = entry.strip('{}').strip()
                    if ':' not in entry:
                        continue

                    key, value = [part.strip() for part in entry.split(':', 1)]
                    text = value.strip("'").strip('"')

                    # Take the station and the image file from their keys
                    if key == 'obs_latitude':
                        station_lat = float(value)

                    if key == 'obs_longitude':
                        station_lon = float(value)

                    if key == 'obs_elevation':
                        station_ele = float(value)

                    if key == 'image_file':
                        image_file = text

                    if key == 'camera_id':
                        station_id = text

                    if (station_id is None) and (key == 'dfn_camera_codename'):
                        station_id = text

                    # What the astrometry removed from the directions (CroatianMeteorNetwork/RMS#1239), with a
                    #   YAML null taken as not given
                    if key.startswith('refraction_'):
                        refraction[key[len('refraction_'):]] = None if (text.lower() in ('null', '~', '')) \
                            else text

                    # The error of the astrometric calibration at the meteor (arcsec)
                    if key.startswith('calib_error_'):
                        calib_error[key[len('calib_error_'):]] = text


            if (station_lat is None) or (station_lon is None) or (station_ele is None) \
                or (station_id is None):

                print("Station info could not be read from file:", ecsv_file, ", skipping...")
                continue


            # Load meteor measurements
            delimiter = ','
            data = np.loadtxt(ecsv_file, comments='#', delimiter=delimiter, dtype=str)

            # Determine the column indices from the header
            header = [name.strip() for name in data[0].tolist()]

            # Suffix of the columns of the fragment, optional for the main one (e.g. azimuth or azimuth0).
            #   Skip the files which do not describe it
            suffix = next((sfx for sfx in ([str(fragment)] if fragment else ['', '0']) \
                if ('azimuth' + sfx) in header), None)
            if suffix is None:
                continue

            dt_indx = header.index('datetime' + suffix)
            azim_indx = header.index('azimuth' + suffix)
            alt_indx = header.index('altitude' + suffix)
            x_indx = header.index('x_image' + suffix)
            y_indx = header.index('y_image' + suffix)

            # Only the main fragment has photometry
            if ('mag_data' in header) and (not fragment):
                mag_indx = header.index('mag_data')
            else:
                mag_indx = None


            # Skip the header
            data = data[1:]

            # Skip the rows without this fragment, e.g. for the main fragment (fragment 0) the frames on which
            #   only other fragments were measured (their columns have a numeric suffix, e.g. azimuth1)
            data = data[np.char.strip(data[:, azim_indx]) != '']

            # Leave out the points of the main fragment not to be used in its trajectory
            if (not fragment) and ('trajectory_use' in header):
                data = data[np.char.lower(np.char.strip(data[:, header.index('trajectory_use')])) != 'false']

            if len(data) == 0:
                print("The station {:s} has no points of fragment {:d}, skipping: {:s}".format(station_id, \
                    fragment, ecsv_file))
                continue

            # Unpack data
            dt_data, azim_data, alt_data, x_data, y_data = data[:, dt_indx], data[:, azim_indx], \
                data[:, alt_indx], data[:, x_indx], data[:, y_indx]

            azim_data = azim_data.astype(np.float64)
            alt_data = alt_data.astype(np.float64)
            x_data = x_data.astype(np.float64)
            y_data = y_data.astype(np.float64)

            # Get magnitude data, if any
            if mag_indx is not None:
                mag_data = data[:, mag_indx].astype(np.float64)

                # SkyFit2 sets the integrated pixel value to 1 if no photometry pixels were chosen, which
                #   leaves the magnitude at the photometric offset, so these points get no magnitude
                if 'integrated_pixel_value' in header:
                    no_photometry = data[:, header.index('integrated_pixel_value')].astype(np.float64) <= 1
                    mag_data[no_photometry] = np.nan

                    if np.any(no_photometry):
                        print(("Station {:s}: {:d} of {:d} points were picked without photometry " \
                            + "(integrated pixel value 1), they have no magnitude").format(station_id, \
                            int(np.sum(no_photometry)), len(mag_data)))

            # Without a magnitude column, the points have no magnitude
            else:
                mag_data = np.zeros_like(azim_data) + np.nan


            # Convert time to JD
            dt_list = [parseECSVDatetime(date) for date in dt_data]
            jd_data = np.array([datetime2JD(dt) for dt in dt_list])

            # Take the first time as reference time
            jdt_ref = jd_data[0]


            # Compute the relative times from the differences of the times, to the microsecond
            time_data = np.array([(dt - dt_list[0]).total_seconds() for dt in dt_list])


            # Compute RA/Dec
            ra_data, dec_data = altAz2RADec_vect(np.radians(azim_data), np.radians(alt_data), jd_data, \
                np.radians(station_lat), np.radians(station_lon))

            # Precess and nutate from the epoch of date to J2000
            ra_data, dec_data = equatorialCoordDateToJ2000_vect(jdt_ref, ra_data, dec_data)

            comment = '{"ff_name":' + f'"{image_file}"' +'}'


            # Init the meteor object
            meteor = MeteorObservation(jdt_ref, station_id, np.radians(station_lat), \
                np.radians(station_lon), station_ele, FPS, ff_name=comment)

            # The R.A./Dec. above were computed at each point's own time
            meteor.radec_per_point = radec_per_point

            # Keep the scale of Bennett's formula with which RMS removed the refraction of a star, if it says
            #   it
            meteor.refraction_scale = None
            if (str(refraction.get('corrected')).lower() == 'true') and (refraction.get('scale') is not None):
                meteor.refraction_scale = float(refraction['scale'])

            # Keep the error of the astrometric calibration, or None if it is not given
            meteor.calib_error = calibrationErrorFromArcsec(calib_error.get('offset_arcsec'), \
                calib_error.get('tilt_arcsec'))

            # Add data to meteor object
            for t_rel, x_centroid, y_centroid, ra, dec, azim, alt, mag in zip(time_data, x_data, y_data, \
                np.degrees(ra_data), np.degrees(dec_data), azim_data, alt_data, mag_data):

                meteor.addPoint(t_rel*FPS, x_centroid, y_centroid, azim, alt, ra, dec, mag)

            meteor.finish()

            # Keep the file the observation comes from, to match the fragments in it to the main one
            meteor.ecsv_file = ecsv_file


            # Check that the observation has a minimum number of points
            if len(meteor.time_data) < 4:
                print("The station {:s} has too few points (<4), skipping: {:s}".format(station_id, ecsv_file))
                continue


            meteor_list.append(meteor)


    if no_prepare:

        # Take the earliest reference time of the loaded observations
        if meteor_list:
            jdt_ref = min([meteor.jdt_ref for meteor in meteor_list])

        return jdt_ref, meteor_list

    else:
        
        # Normalize all observations to the same JD and precess from J2000 to the epoch of date
        return prepareObservations(meteor_list)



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
        [dict] {ecsv_file: time offset (s)} of every input observation matched by a solved one which was not
            ignored, by the station ID the solver gave it (see solverStationIDs()), its number of points and
            its time steps.
    """

    solved = {str(obs.station_id): obs for obs in traj.observations}

    offsets = {}
    for station_id, meteor in zip(solverStationIDs(input_meteors), input_meteors):

        obs = solved.get(station_id)
        input_jd = meteor.jdt_ref + np.array(meteor.time_data)/86400

        # Skip the stations the solver ignored, e.g. without an overlap in time to estimate their offsets
        if (obs is None) or getattr(obs, 'ignore_station', False):
            continue

        # Check that the solved observation has the same points
        if len(input_jd) != len(obs.JD_data):
            continue

        if not np.allclose((input_jd - input_jd[0])*86400, (obs.JD_data - obs.JD_data[0])*86400, atol=1e-3):
            continue

        offsets[meteor.ecsv_file] = np.mean(obs.JD_data - input_jd)*86400

    return offsets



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



def solveFragmentTrajectories(traj, ecsv_paths, solver='original', reuse_timing=True, systematics=True, \
    calib_error=None, radec_per_point=True, **kwargs):
    """ Solve the trajectories of the additional fragments described in ECSV files (see ecsvFragments()),
        after the main one and with the same solver options. Each one is saved in a fragment_k folder of the
        output directory of the main trajectory.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, from solveTrajectoryGeneric().
        ecsv_paths: [list] List of paths to ECSV files.

    Keyword arguments:
        solver: [str] Solver the main trajectory was solved with, only "original" is supported here.
            "original" by default.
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

    if solver != 'original':
        print("The trajectories of additional fragments can only be solved with the original solver.")
        return []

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

        if len(set(str(meteor.station_id) for meteor in input_meteors)) >= 3:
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
            os.path.join(traj.output_dir, "fragment_{:d}".format(fragment)), solver=solver, **frag_kwargs)

        if frag_traj is None:
            print("The trajectory of fragment {:d} could not be solved.".format(fragment))
            continue

        fragment_trajs.append((fragment, originalPicksTrajectory(frag_traj)))

    return fragment_trajs



def localMotionFit(t, along, window=0.3):
    """ Fit the distance travelled along a path locally, to get it at any time. The deceleration of a
        meteor is not a parabola over the whole flight, and one would be off by tens of metres at the end.

    Arguments:
        t: [ndarray] Times of the points (s).
        along: [ndarray] Distance along the path of every point (m).

    Keyword arguments:
        window: [float] The fit uses the points within this time (s), or those of the 10 closest distinct
            times if there are fewer. Past the ends of the path the window is that of its closest end. 0.3 by
            default.

    Return:
        [function] Distance along the path at a given time.
    """

    times = np.unique(t)

    def motion(time):

        # Past the ends of the path, fit its last part
        centre = np.clip(time, times[0], times[-1])

        # Take enough distinct times, as the points of several stations can share one
        near_times = times[np.abs(times - centre) <= window]
        if len(near_times) < 10:
            near_times = times[np.argsort(np.abs(times - centre))[:10]]

        near = np.isin(t, near_times)

        return np.polyval(np.polyfit(t[near], along[near], min(2, len(near_times) - 1)), time)

    return motion



# Distance off the main path (m) beyond which no fragment of the main went in fireballs simulated with MetSim
FRAGMENT_OFF_PATH_LIMIT = 1500.0

# Least convergence angle of the stations (deg) the trajectory correlator of WMPL takes (see CorrelateEngine)
FRAGMENT_MIN_CONVERGENCE = 3.0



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



def offMainPath(traj, frag_traj, vectors=False):
    """ Compute how far the first and the last point of a fragment are from the main path, each one from the
        point of the main path as far along it.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.
        frag_traj: [Trajectory object] Solved trajectory of the fragment.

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

    def crossOffset(point):
        """ Compute the offset (m) of a point across the main path, from its point as far along. """

        along = np.dot(point - traj.state_vect_mini, direction)

        # Point of the main path as far along as the given one, with the gravity drop
        main_point = np.array([interpolate(along, main_along[along_order], main_eci[along_order, i]) \
            for i in range(3)])
        diff = point - main_point

        return diff - np.dot(diff, direction)*direction


    _, frag_eci = trajectoryModelPoints(frag_traj)
    off_first, off_last = crossOffset(frag_eci[0]), crossOffset(frag_eci[-1])

    if vectors:
        return off_first, off_last

    return vectMag(off_first), vectMag(off_last)



# Least number of Monte Carlo runs of each trajectory to give the distance off the main path in sigma
FRAGMENT_MIN_MC_RUNS = 10

# Distance off the main path in sigma within which a fragment further than FRAGMENT_OFF_PATH_LIMIT is only
#   noted as poorly constrained
FRAGMENT_OFF_PATH_SIGMA = 3.0



def offMainPathSigma(traj, frag_traj, main_runs, frag_runs):
    """ Compute how far the first and the last point of a fragment are from the main path in units of the
        uncertainty of both paths there. It is the Mahalanobis distance across the main path, with the
        scatter of the lines of the Monte Carlo runs of both trajectories where they cross it.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment.
        frag_traj: [Trajectory object] Solved trajectory of the fragment.
        main_runs: [list] Trajectories of the Monte Carlo runs of the main fragment (see monteCarloRuns()).
        frag_runs: [list] Trajectories of the Monte Carlo runs of the fragment.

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
    offsets = offMainPath(traj, frag_traj, vectors=True)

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



# Largest distance along the path of a fragment between two of its stations at the same times, with the time
#   offsets of the main trajectory (m). In fireballs simulated with MetSim 0.2-0.3 % of the fragments of the
#   main one were further, and 56-70 % of those whose stations measured different fragments
FRAGMENT_TIMING_LIMIT = 1000.0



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



def fragmentComparison(traj, fragment_trajs, reuse_timing=True):
    """ Summarize how the trajectories of additional fragments differ from the main one, to judge at a
        glance whether they are consistent with it.

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().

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


    # Distance travelled along the main path by each of its points
    main_jd, main_eci = trajectoryModelPoints(traj)
    direction = -vectNorm(traj.radiant_eci_mini)
    main_along = np.dot(main_eci - traj.state_vect_mini, direction)
    main_motion = localMotionFit((main_jd - main_jd[0])*86400, main_along)

    # Monte Carlo runs of the main fragment, for the distance off its path in sigma
    main_runs = monteCarloRuns(traj)


    def stationsPoints(t):
        """ Format the number of stations and points of a trajectory. """

        return "{:d} / {:d}".format(len(t.observations), sum(len(obs.time_data) for obs in t.observations))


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

        frag_jd, frag_eci = trajectoryModelPoints(frag_traj)

        # How far ahead of the main fragment, fitted over the noise of the individual points. The fit is on
        #   the difference between the two, which is much smoother than the motion of either
        frag_t = (frag_jd - main_jd[0])*86400
        ahead = np.dot(frag_eci - traj.state_vect_mini, direction) \
            - np.array([main_motion(t) for t in frag_t])
        ahead_poly = np.polyfit(frag_t, ahead, min(2, len(frag_t) - 1))

        off_first, off_last = offMainPath(traj, frag_traj)

        # The distances in units of the uncertainty of both paths, with their Monte Carlo runs
        sigmas = offMainPathSigma(traj, frag_traj, main_runs, monteCarloRuns(frag_traj))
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

        out_str += "  Ahead of the main one : {:+.0f} m at the fragment's first point, {:+.0f} m at its " \
            "last (at the same time)\n".format(np.polyval(ahead_poly, frag_t[0]), \
            np.polyval(ahead_poly, frag_t[-1]))

        # Where the main fragment was not seen its motion is extrapolated, which is poor if it was slowing
        #   down
        outside = max(frag_t[-1] - (main_jd[-1] - main_jd[0])*86400, -frag_t[0])
        if outside > 0.05:
            out_str += "  NOTE: the fragment is seen {:.2f} s outside the main one, for which that part is " \
                "extrapolated\n".format(outside)

        out_str += "  First seen            : {:+.3f} s from the main fragment\n".format( \
            (frag_traj.rbeg_jd - traj.rbeg_jd)*86400)

    return out_str



# Chi-square per point beyond which a fragment does not fly as released from the main one
FRAGMENT_FLIGHT_CHI2_LIMIT = 4.0



def fragmentFlights(traj, fragment_trajs, **kwargs):
    """ Fit the flights of additional fragments from their separation from the main one to where every station
        saw them. Only their lines of sight are used, not their trajectories, which are poor if the stations
        hardly converge (see wmpl.Utils.FragmentFlight).

    Arguments:
        traj: [Trajectory object] Solved trajectory of the main fragment, the solution with the original
            picks (see originalPicksTrajectory()).
        fragment_trajs: [list] (fragment, trajectory) pairs, from solveFragmentTrajectories().

    Keyword arguments:
        **kwargs: Keyword arguments of FragmentFlight, e.g. the errors of the points.

    Return:
        [dict] {fragment: FragmentFit object}, None for a fragment seen as early as the main one. Empty if
            the motion of the main fragment could not be modelled.
    """

    if not fragment_trajs:
        return {}

    try:
        flight = FragmentFlight(traj, **kwargs)

    except ValueError as e:
        print("The flights of the fragments could not be fitted: {:s}".format(str(e)))
        return {}

    fits = {}
    for fragment, frag_traj in fragment_trajs:

        # Collect the lines of sight, at their times from the reference time of the main trajectory
        station_ids, times, stat, los = [], [], [], []
        for obs in frag_traj.observations:

            if obs.ignore_station:
                continue

            used = np.array(obs.ignore_list) == 0
            station_ids += [str(obs.station_id)]*np.count_nonzero(used)
            times.append((obs.JD_data[used] - traj.jdt_ref)*86400)
            stat.append(obs.stat_eci_los[used])
            los.append(obs.meas_eci_los[used])

        fits[fragment] = flight.fit(station_ids, np.concatenate(times), np.vstack(stat), np.vstack(los))


    return fits



def fragmentFlightReport(fits):
    """ Summarize the flights of additional fragments from their separation from the main one.

    Arguments:
        fits: [dict] {fragment: FragmentFit object}, from fragmentFlights().

    Return:
        [str] The summary, empty without fragments.
    """

    if not fits:
        return ""


    def intervalStr(quantiles, scale=1.0, digits=3):
        """ Format the median and the 95 % interval of a value. """

        return "{0:#.{3:d}g} ({1:#.{3:d}g} - {2:#.{3:d}g})".format(quantiles[2]/scale, quantiles[0]/scale, \
            quantiles[-1]/scale, digits)


    out_str = "\n"
    out_str += "Flights of the additional fragments from their separation from the main one\n"
    out_str += "--------------------------------------------------------------------------\n"
    out_str += "Every fragment leaves the main one with its velocity, and the air slows it down until where " \
        "it\nwas seen. Medians, with the 95 % intervals. The masses are for a density of {:.0f} kg/m^3 and " \
        "a\nGamma*A of {:.2f}.\n".format(BULK_DENSITY, GAMMA_A)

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

        # Warn about a fragment which does not move as one released from the main one
        if summary['chi2'] > FRAGMENT_FLIGHT_CHI2_LIMIT*fit.n_points:
            out_str += "  NOTE: it does not move as one body released from the main one: another body, " \
                "different\n        fragments under one number, or did it break up again?\n"

        # Warn about a fragment whose lag is within the errors, or which almost stopped
        if (summary['k_sep'][0] < 1.1*FRAGMENT_K_MIN) or (summary['k_sep'][-1] > 0.9*FRAGMENT_K_MAX):
            out_str += "  NOTE: its lag behind the main one only limits its ballistic coefficient and mass\n"


    return out_str



def saveECSV(dir_path, meteor_observations, 
             network_name='RMS', x_res=None, y_res=None, photom_band=None, img_name=None, calib_stars=None, 
             fov_mid_azim=None, fov_mid_elev=None, fov_mid_rot_horiz=None, fov_horiz=None, fov_vert=None):
    """ Save meteor observations to ECSV files. 
    
    Arguments:
        dir_path: [str] Directory path where the ECSV files will be saved.
        meteor_observations: [list] List of MeteorObservation objects to save.

    Keyword arguments:
        network_name: [str] Name of the network, used in the ECSV file name and header. "RMS" by default.
        x_res: [int] Horizontal resolution of the camera in pixels.
        y_res: [int] Vertical resolution of the camera in pixels.
        photom_band: [str] Photometric band of the star catalogue, e.g. "B", "V", etc.
        img_name: [str] Name of the original image or video file, used in the ECSV header.
        calib_stars: [int] Number of stars used in the astrometric calibration, used in the ECSV header.
        fov_mid_azim: [float] Azimuth of the centre of the field of view in decimal degrees. North = 0, 
            increasing to the East.
        fov_mid_elev: [float] Elevation of the centre of the field of view in decimal degrees. Horizon = 0,
            Zenith = 90.
        fov_mid_rot_horiz: [float] Rotation of the field of view from horizontal, decimal degrees. Clockwise 
            is positive.
        fov_horiz: [float] Horizontal extent of the field of view in decimal degrees.
        fov_vert: [float] Vertical extent of the field of view in decimal degrees.
    
    """

    # Names of the files saved so far
    ecsv_names = []

    for meteor in meteor_observations:
        
        # Get the reference datetime
        dt_ref = jd2Date(meteor.jdt_ref, dt_obj=True)

        isodate_format_file = "%Y-%m-%dT%H_%M_%S"
        isodate_format_entry = "%Y-%m-%dT%H:%M:%S.%f"

        # Construct the file name
        # E.g. 2025-06-24T07_55_23_RMS_CA003D.ecsv
        ecsv_name = f"{dt_ref.strftime(isodate_format_file)}_{network_name}_{meteor.station_id}.ecsv"

        # Add a counter to a name taken by an earlier observation, e.g. 2025-06-24T07_55_23_RMS_CA003D_2.ecsv
        ecsv_name_base, ecsv_ext = os.path.splitext(ecsv_name)
        name_count = 1
        while ecsv_name in ecsv_names:
            name_count += 1
            ecsv_name = "{:s}_{:d}{:s}".format(ecsv_name_base, name_count, ecsv_ext)

        ecsv_names.append(ecsv_name)
        ecsv_path = os.path.join(dir_path, ecsv_name)

        
        # Prepare the metadata/header
        meta_dict = {
            'obs_latitude': np.degrees(meteor.latitude),   # Decimal signed latitude (-90 S to +90 N)
            'obs_longitude': np.degrees(meteor.longitude), # Decimal signed longitude (-180 W to +180 E)
            'obs_elevation': meteor.height,                # Altitude in metres above MSL. Note not WGS84
            'origin': 'SkyFit2',                           # The software which produced the data file
            'camera_id': meteor.station_id,                # The code name of the camera, likely to be network-specific
            'cx' : x_res,                                  # Horizontal camera resolution in pixels
            'cy' : y_res,                                  # Vertical camera resolution in pixels
            'photometric_band' : photom_band,              # The photometric band of the star catalogue
            'image_file' : img_name,                       # The name of the original image or video
            'isodate_start_obs': str(dt_ref.strftime(isodate_format_entry)), # The date and time of the start of the video or exposure
            'astrometry_number_stars' : calib_stars,       # The number of stars identified and used in the astrometric calibration
            'mag_label': 'mag_data',                       # The label of the Magnitude column in the Point Observation data
            'no_frags': 1,                                 # The number of meteoroid fragments described in this data
            'obs_az': fov_mid_azim,                        # The azimuth of the centre of the field of view in decimal degrees. North = 0, increasing to the East
            'obs_ev': fov_mid_elev,                        # The elevation of the centre of the field of view in decimal degrees. Horizon =0, Zenith = 90
            'obs_rot': fov_mid_rot_horiz,                  # Rotation of the field of view from horizontal, decimal degrees. Clockwise is positive
            'fov_horiz': fov_horiz,                        # Horizontal extent of the field of view, decimal degrees
            'fov_vert': fov_vert,                          # Vertical extent of the field of view, decimal degrees
           }

        # Keep the scale of Bennett's formula with which the refraction of a star was removed, if it is known
        #   (CroatianMeteorNetwork/RMS#1239)
        refraction_scale = getattr(meteor, 'refraction_scale', None)
        if refraction_scale is not None:
            meta_dict.update({'refraction_corrected': True, 'refraction_target': 'star', \
                'refraction_model': 'bennett', 'refraction_scale': refraction_scale})

        # Keep the error of the astrometric calibration (arcsec), if it is known
        calib_error = getattr(meteor, 'calib_error', None)
        if calib_error is not None:
            calib_offset, calib_tilt = 3600*np.degrees(calib_error)
            meta_dict.update({'calib_error_offset_arcsec': round(calib_offset, 2), \
                'calib_error_tilt_arcsec': round(calib_tilt, 2)})

                # Write the header
        out_str = """# %ECSV 0.9
# ---
# datatype:
# - {name: datetime, datatype: string}
# - {name: ra, unit: deg, datatype: float64}
# - {name: dec, unit: deg, datatype: float64}
# - {name: azimuth, datatype: float64}
# - {name: altitude, datatype: float64}
# - {name: x_image, unit: pix, datatype: float64}
# - {name: y_image, unit: pix, datatype: float64}
# - {name: mag_data, datatype: float64}
# delimiter: ','
# meta: !!omap
"""
        # Add the meta information
        for key in meta_dict:

            value = meta_dict[key]

            # Write a string quoted and a boolean as YAML writes it
            if isinstance(value, str):
                value_str = "'{:s}'".format(value)
            elif isinstance(value, (bool, np.bool_)):
                value_str = 'true' if value else 'false'
            else:
                value_str = str(value)

            out_str += "# - {" + "{:s}: {:s}".format(key, value_str) + "}\n"

        
        out_str += "# schema: astropy-2.0\n"
        out_str += "datetime,ra,dec,azimuth,altitude,x_image,y_image,mag_data\n"


        # Go though the meteor points
        for (
            t_rel, 
            x_centroid, y_centroid, 
            azim, alt, ra, dec, 
            mag
            ) in zip(
            meteor.time_data, 
            meteor.x_data, meteor.y_data, 
            meteor.azim_data, meteor.elev_data, meteor.ra_data, meteor.dec_data, 
            meteor.mag_data
            ):

            # Compute the absolute time
            frame_time = dt_ref + datetime.timedelta(seconds=t_rel)


            # Precess RA/Dec to J2000
            ra_J2000, dec_J2000 = equatorialCoordDateToJ2000_vect(meteor.jdt_ref, ra, dec)


            # Add an entry to the ECSV file
            entry = [
                frame_time.strftime(isodate_format_entry),
                "{:10.6f}".format(np.degrees(ra_J2000)), "{:+10.6f}".format(np.degrees(dec_J2000)),
                "{:10.6f}".format(np.degrees(azim)), "{:+10.6f}".format(np.degrees(alt)),
                "{:9.3f}".format(x_centroid), "{:9.3f}".format(y_centroid),
                "{:+7.2f}".format(mag)
                ]

            out_str += ",".join(entry) + "\n"


        # Write file to disk
        with open(ecsv_path, 'w') as f:
            f.write(out_str)


        print("ECSV file saved to:", ecsv_path)
            




if __name__ == "__main__":

    import argparse


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Run the trajectory solver on DFN ECSV files.")

    arg_parser.add_argument('ecsv_files', nargs="+", metavar='ECSV_PATH', type=str, \
        help="Path to 2 of more ECSV files. Wildcards are supported, so e.g. /path/to/*.ecsv also works.")

    # Add other solver options
    arg_parser = addSolverOptions(arg_parser)
    arg_parser = addKMLOptions(arg_parser)

    arg_parser.add_argument('-w', '--walk', \
        help="Recursively find all ECSV files in the given folder and use them for trajectory estimation. If a directory containing the file contains the word 'REJECT', it will be skipped. ", \
        action="store_true")
    
    arg_parser.add_argument('--writemilig', metavar='MILIG_PATH', type=str, \
        help="Write the observations to a MILIG input file and exit. The MILIG_PATH argument is the path to the output file.")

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

    arg_parser.add_argument('--radec_at_ref', \
        help="Legacy and incorrect, only to reproduce older solutions. Convert every point's R.A./Dec. to azimuth/altitude at the reference time, as before this option existed, instead of at the time each was computed, which rotates each line of sight by the Earth's rotation since the reference time.", \
        action="store_true")

    arg_parser.add_argument('--caliberr', metavar='ARCSEC', nargs='+', type=float, \
        help="Error of the astrometric calibration for the stations whose ECSV file does not give it: the error common to all points of the meteor, and optionally its change from the middle to the ends of the track (arcsec, 1 sigma along one direction on the sky). The Monte Carlo uncertainties then include it. E.g. --caliberr 30 6")

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    #########################

    ### Parse command line arguments ###

    ecsv_paths = []
    print('Using ECSV files:')


    # If the recursive walk option is given, find all ECSV files recursively in the given folder
    if cml_args.walk:

        # Take the dir path as the given path
        dir_path = cml_args.ecsv_files[0]

        # Find all manual reduction ECSV files in the given folder
        ecsv_names = []
        for entry in sorted(os.walk(dir_path), key=lambda x: x[0]):

            dir_name, _, file_names = entry

            # Skip all directories with the word "REJECT" in them
            if "REJECT" in dir_name:
                print("Directory {:s} skipped because it contains 'REJECT'.".format(dir_name))
                continue

            # Add all ECSV files with picks to the processing list
            for fn in file_names:
                if fn.lower().endswith(".ecsv"):

                    # Add ECSV file, but skip duplicates
                    if fn not in ecsv_names:
                        ecsv_paths.append(os.path.join(dir_name, fn))
                        ecsv_names.append(fn)

                        print(fn)


    else:
        for ecsv_p in cml_args.ecsv_files:
            for ecsv_full_p in glob.glob(ecsv_p):
                ecsv_full_path = os.path.abspath(ecsv_full_p)

                # Check that the path exists
                if os.path.exists(ecsv_full_path):
                    ecsv_paths.append(ecsv_full_path)
                    print(ecsv_full_path)
                else:
                    print('File not found:', ecsv_full_path)


        # Extract dir path
        dir_path = os.path.dirname(ecsv_paths[0])


    # Load the observations into container objects
    jdt_ref, meteor_list = loadECSVs(ecsv_paths, radec_per_point=not cml_args.radec_at_ref)

    # Use the given error of the astrometric calibration for the stations without one
    calib_error = None
    if cml_args.caliberr is not None:
        calib_error = calibrationErrorFromArcsec(*cml_args.caliberr[:2])
        for meteor in meteor_list:
            if meteor.calib_error is None:
                meteor.calib_error = calib_error


    # Write the observations to a MILIG input file and exit
    if cml_args.writemilig:
        writeMiligInputFileMeteorObservation(jdt_ref, meteor_list, cml_args.writemilig)
        print("MILIG input file written to:", cml_args.writemilig)
        print("Exiting...")
        sys.exit()



    # Check that there are more than 2 ECSV files given
    if len(ecsv_paths) < 2:
        print("At least 2 files are needed for trajectory estimation!")
        sys.exit()


    max_toffset = None
    if cml_args.maxtoffset:
        max_toffset = cml_args.maxtoffset[0]

    velpart = None
    if cml_args.velpart is not None:
        velpart = cml_args.velpart

    vinitht = None
    if cml_args.vinitht:
        vinitht = cml_args.vinitht[0]

    ### ###


    # Options of the trajectory solver, the same for the main fragment and the additional ones
    solver_kwargs = dict(
        max_toffset=max_toffset, monte_carlo=(not cml_args.disablemc), mc_runs=cml_args.mcruns, \
        geometric_uncert=cml_args.uncertgeom, gravity_correction=(not cml_args.disablegravity), 
        air_rotation=(not cml_args.disableairrot), \
        drag_fit_timing=(not cml_args.disabledragfit), \
        pre_atm_correction=(not cml_args.disablepreatm), \
        los_fit=cml_args.losfit, \
        gravity_factor=cml_args.gfact,
        plot_all_spatial_residuals=cml_args.plotallspatial, plot_file_type=cml_args.imgformat, \
        show_plots=(not cml_args.hideplots), v_init_part=velpart, v_init_ht=vinitht, \
        show_jacchia=cml_args.jacchia,
        estimate_timing_vel=(False if cml_args.notimefit is None else cml_args.notimefit), \
        fixed_times=cml_args.fixedtimes, mc_noise_std=cml_args.mcstd, \
        enable_OSM_plot=cml_args.enableOSM, save_kml=(cml_args.kml or cml_args.kmlmeas), \
        kml_measured=cml_args.kmlmeas)

    # Solve the trajectory
    traj = solveTrajectoryGeneric(jdt_ref, meteor_list, dir_path, solver=cml_args.solver, **solver_kwargs)


    # Solve the trajectories of the additional fragments, after the main one
    fragment_trajs = []
    if cml_args.fragments and (traj is not None):

        if cml_args.solver != 'original':
            print()
            print("The trajectories of additional fragments can only be solved with the original solver.")

        elif not ecsvFragments(ecsv_paths):
            print()
            print("There are no additional fragments in the ECSV files.")

        else:
            fragment_trajs = solveFragmentTrajectories(traj, ecsv_paths, solver=cml_args.solver,
                reuse_timing=(not cml_args.fragtimefit), systematics=(not cml_args.fragnosys), \
                calib_error=calib_error, radec_per_point=(not cml_args.radec_at_ref), **solver_kwargs)

            # Fly the fragments from their separation from the main one
            fragment_flights = fragmentFlights(originalPicksTrajectory(traj), fragment_trajs, \
                errors=cml_args.fragerr)

            # Keep the solved fragments in the saved solution
            saveWithOriginalPicks(traj, fragment_trajs=fragment_trajs, fragment_flights=fragment_flights)

            print(fragmentComparison(originalPicksTrajectory(traj), fragment_trajs, \
                reuse_timing=(not cml_args.fragtimefit)))
            print(fragmentFlightReport(fragment_flights))


    # Save the 3D KML again with the fragments
    if fragment_trajs and solver_kwargs['save_kml']:

        try:
            traj_orig = originalPicksTrajectory(traj)
            trajectoryToKML(traj_orig, os.path.join(traj_orig.output_dir, traj_orig.file_name + '_3D.kml'), \
                measured=cml_args.kmlmeas, fragments=fragment_trajs)

        except Exception as e:
            print("WARNING: The 3D KML could not be saved with the fragments: {:s}".format(repr(e)))
