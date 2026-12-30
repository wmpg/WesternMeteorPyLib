""" Solve the trajectory from observations in ECSV files. """

from __future__ import print_function, division, absolute_import

import os
import sys
import glob
import datetime

import numpy as np

from wmpl.Formats.GenericFunctions import addKMLOptions, addSolverOptions, solveTrajectoryGeneric, \
    MeteorObservation, pointsToUse, prepareObservations, writeMiligInputFileMeteorObservation
from wmpl.Trajectory.Trajectory import calibrationErrorFromArcsec
from wmpl.Utils.TrajConversions import datetime2JD, altAz2RADec_vect, equatorialCoordDateToJ2000_vect, jd2Date



# Use a fixed FPS (not really important in the grand scheme of things, it's just for compatibility with
#   used functions)
FPS = 15

# Ways of writing in an ECSV file that a value is not given, in lower case
ECSV_NOT_GIVEN = ['', 'nan', 'null', 'none', '--']

# Least number of points of a station to be used in the trajectory
MIN_POINTS = 4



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



def ecsvColumnName(header, name, fragment=0):
    """ Find the name which a column of a fragment has in an ECSV file. The columns of an additional fragment
        end in its number, and those of the main one may end in 0, as in Appendix 4 of the GFE standard.

    Arguments:
        header: [list] Names of the columns of the file.
        name: [str] Name of the column without the number, e.g. azimuth.

    Keyword arguments:
        fragment: [int] Number of the fragment. 0 by default, the main one.

    Return:
        [str] Name in the file, None if the file does not have the column.
    """

    names = [name + str(fragment)] if fragment else [name, name + '0']

    return next((column for column in names if column in header), None)



def ecsvColumn(data, header, name, fragment=0, numeric=True):
    """ Read a column of a fragment from the rows of an ECSV file.

    Arguments:
        data: [ndarray] Rows of the file, as strings.
        header: [list] Names of the columns of the file.
        name: [str] Name of the column without the number of the fragment, e.g. azimuth.

    Keyword arguments:
        fragment: [int] Number of the fragment. 0 by default, the main one.
        numeric: [bool] Convert the values to numbers. True by default.

    Return:
        [ndarray] Values of the column, NaN (or empty strings if numeric is False) where they are not given,
            also if the file does not have the column.
    """

    column = ecsvColumnName(header, name, fragment)
    if column is None:
        values = np.full(len(data), '')

    else:
        values = np.char.strip(data[:, header.index(column)], ' \t"\'')
        values = np.where(np.isin(np.char.lower(values), ECSV_NOT_GIVEN), '', values)

    if not numeric:
        return values

    return np.where(values == '', 'nan', values).astype(np.float64)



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
        fragment: [int] Fragment to load. 0 (default) is the main fragment, whose points flagged as not to be
            used in its trajectory (trajectory_use = False) are kept in the ignore_list, for their
            magnitudes, and whose flares (flare = True) are kept in flare_data. An additional fragment k is
            read from the columns with the suffix k (e.g. azimuth1), as in Appendix 4 of the GFE standard,
            which makes the suffix 0 optional for the main fragment; files without the columns of the
            fragment are skipped. The standard only asks for the directions of every fragment, so the time of
            the row is taken if the fragment has none of its own, and the image coordinates and the
            magnitudes are NaN if they are not given.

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
            data = np.loadtxt(ecsv_file, comments='#', delimiter=delimiter, dtype=str, ndmin=2)

            # Read the names of the columns
            header = [name.strip() for name in data[0].tolist()]
            data = data[1:]

            # Skip the files which do not describe the fragment
            if ecsvColumnName(header, 'azimuth', fragment) is None:
                continue

            # Skip the rows without this fragment, e.g. for the main fragment (fragment 0) the frames on which
            #   only other fragments were measured (their columns have a numeric suffix, e.g. azimuth1)
            directions = [ecsvColumn(data, header, name, fragment) for name in ('azimuth', 'altitude')]
            data = data[np.all(np.isfinite(directions), axis=0)]

            if len(data) == 0:
                print("The station {:s} has no points of fragment {:d}, skipping: {:s}".format(station_id, \
                    fragment, ecsv_file))
                continue

            # Unpack data
            azim_data, alt_data, x_data, y_data, mag_data = [ecsvColumn(data, header, name, fragment) \
                for name in ('azimuth', 'altitude', 'x_image', 'y_image', 'mag_data')]

            # Take the time of the row where the fragment has none of its own
            dt_data = ecsvColumn(data, header, 'datetime', fragment, numeric=False)
            dt_data = np.where(dt_data == '', ecsvColumn(data, header, 'datetime', numeric=False), dt_data)

            # SkyFit2 sets the integrated pixel value to 1 if no photometry pixels were chosen, which leaves
            #   the magnitude at the photometric offset, so these points get no magnitude
            no_photometry = ecsvColumn(data, header, 'integrated_pixel_value', fragment) <= 1
            mag_data[no_photometry] = np.nan

            if np.any(no_photometry):
                print(("Station {:s}: {:d} of {:d} points were picked without photometry " \
                    + "(integrated pixel value 1), they have no magnitude").format(station_id, \
                    int(np.sum(no_photometry)), len(mag_data)))

            # Find the points of the main fragment which only give their magnitudes, and its flares
            ignore_data = np.zeros(len(data), dtype=bool)
            flare_data = np.zeros(len(data), dtype=bool)
            if not fragment:
                trajectory_use = ecsvColumn(data, header, 'trajectory_use', numeric=False)
                ignore_data = np.char.lower(trajectory_use) == 'false'
                flare_data = np.char.lower(ecsvColumn(data, header, 'flare', numeric=False)) == 'true'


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
            for t_rel, x_centroid, y_centroid, ra, dec, azim, alt, mag, ignore, flare in zip(time_data, \
                x_data, y_data, np.degrees(ra_data), np.degrees(dec_data), azim_data, alt_data, mag_data, \
                ignore_data, flare_data):

                meteor.addPoint(t_rel*FPS, x_centroid, y_centroid, azim, alt, ra, dec, mag, ignore=ignore, \
                    flare=flare)

            meteor.finish()

            # Keep the file the observation comes from, to match the fragments in it to the main one
            meteor.ecsv_file = ecsv_file

            # Keep the numbers of the frames in the order of the points, for the duration of a frame
            meteor.frame_numbers = ecsvColumn(data, header, 'frame_number')[np.argsort(time_data, \
                kind='stable')]


            # Check that the observation has a minimum number of points
            if len(meteor.time_data) < MIN_POINTS:
                print("The station {:s} has too few points (<{:d}), skipping: {:s}".format(station_id, \
                    MIN_POINTS, ecsv_file))
                continue

            # Keep only the light curve of a station with too few points to use in the trajectory
            if np.sum(pointsToUse(meteor)) < MIN_POINTS:
                print("The station {:s} has too few points to use in the trajectory (<{:d}), only its " \
                    "light curve is used: {:s}".format(station_id, MIN_POINTS, ecsv_file))
                meteor.ignore_list[:] = 1


            meteor_list.append(meteor)


    if no_prepare:

        # Take the earliest reference time of the loaded observations
        if meteor_list:
            jdt_ref = min([meteor.jdt_ref for meteor in meteor_list])

        return jdt_ref, meteor_list

    else:
        
        # Normalize all observations to the same JD and precess from J2000 to the epoch of date
        return prepareObservations(meteor_list)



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
"""

        # Flag the points which are not used in the trajectory, if there are any
        used = pointsToUse(meteor)
        flag_points = not np.all(used)
        if flag_points:
            out_str += "# - {name: trajectory_use, datatype: bool}\n"

        out_str += "# delimiter: ','\n# meta: !!omap\n"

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
        out_str += "datetime,ra,dec,azimuth,altitude,x_image,y_image,mag_data{:s}\n".format( \
            ",trajectory_use" if flag_points else "")


        # Go though the meteor points
        for (
            t_rel, 
            x_centroid, y_centroid, 
            azim, alt, ra, dec, 
            mag, use
            ) in zip(
            meteor.time_data, 
            meteor.x_data, meteor.y_data, 
            meteor.azim_data, meteor.elev_data, meteor.ra_data, meteor.dec_data, 
            meteor.mag_data, used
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
            if flag_points:
                entry.append(str(bool(use)))

            out_str += ",".join(entry) + "\n"


        # Write file to disk
        with open(ecsv_path, 'w') as f:
            f.write(out_str)


        print("ECSV file saved to:", ecsv_path)
            




if __name__ == "__main__":

    import argparse

    # Import the reports of the flares and of the fragments here, as they read the files with this module
    from wmpl.Trajectory.FlareHeights import processFlares
    from wmpl.Trajectory.FragmentProjections import processProjections
    from wmpl.Trajectory.FragmentTrajectories import addFragmentOptions, processFragments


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

    arg_parser.add_argument('--noflareknots', \
        help="Do not let the ballistic coefficient K of the drag fit of the solver jump at the flares " \
            "flagged in the ECSV files (flare column). By default the fit has a knot of K at the first " \
            "point of every flare, and drops the knots with a warning if the fit with them fails, ends " \
            "with a higher cost than the fit without them, or moves the initial velocity by more than its " \
            "standard deviation.", \
        action="store_true")

    arg_parser.add_argument('--flarejoin', metavar='SECONDS', type=float, \
        help="Largest time between flares of different stations which are reported as the same flare of " \
            "the meteor (s), two frames of the slower camera by default. A shorter one separates flares " \
            "close in time. It does not change the knots of K.")

    # Add the options of the additional fragments
    arg_parser = addFragmentOptions(arg_parser)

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
        flare_knots=(not cml_args.noflareknots), \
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


    # Report the flares of the main fragment
    flares = []
    if (cml_args.solver == 'original') and (traj is not None):
        try:
            flares = processFlares(traj, ecsv_paths, save_kml=solver_kwargs['save_kml'], \
                kml_measured=cml_args.kmlmeas, join_time=cml_args.flarejoin)

        except Exception as e:

            # The trajectory is already saved, so go on with the fragments
            print("WARNING: The flares could not be reported: {:s}".format(repr(e)))


    # Solve the trajectories of the additional fragments, after the main one
    if cml_args.fragments and (traj is not None):

        fragment_trajs = processFragments(traj, ecsv_paths, solver=cml_args.solver, \
            reuse_timing=(not cml_args.fragtimefit), flares=flares, systematics=(not cml_args.fragnosys), \
            calib_error=calib_error, radec_per_point=(not cml_args.radec_at_ref), **solver_kwargs)

        # Project those without a useful trajectory on the main one, and fly them all from their separation
        if cml_args.solver == 'original':
            processProjections(traj, ecsv_paths, fragment_trajs, flares=flares, errors=cml_args.fragerr, \
                sigma=cml_args.fragsigma/1e6)
