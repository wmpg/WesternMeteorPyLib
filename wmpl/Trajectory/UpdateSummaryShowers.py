""" Associate the meteors in existing trajectory summary files with the current GMN shower table.

Only the two columns with the IAU number and the IAU code are changed, everything else in the files stays the
same. The solutions of the trajectories are not needed.
"""

from __future__ import print_function, division, absolute_import

import argparse
import os

import numpy as np

from wmpl.Utils.OSTools import mkdirP, temporaryPath
from wmpl.Utils.ShowerAssociation import gmn_iau_codes, gmn_shower_list, matchShowers


# Columns of the summary file (solar longitude, geocentric ecliptic longitude and latitude, and velocity)
ORBIT_COLUMNS = (5, 11, 13, 15)

# Columns with the IAU number and the IAU code
IAU_NO_COLUMN, IAU_CODE_COLUMN = 3, 4

# Beginning of the names of the summary files
SUMMARY_PREFIX = "traj_summary"



def readOrbitValue(text):
    """ Read a number from a column of the summary file.

    Arguments:
        text: [bytes] Text in the column.

    Return:
        [float] Value, NaN if there is no number.
    """

    try:
        return float(text)

    except ValueError:
        return np.nan



def updateSummaryShowers(content):
    """ Replace the showers in a trajectory summary with the ones from the current shower table.

    Arguments:
        content: [bytes] Content of the summary file.

    Return:
        content, n_meteors, n_changed:
            - content: [bytes] Content with the new showers.
            - n_meteors: [int] Number of meteors in the file.
            - n_changed: [int] Number of meteors with a different shower.
    """

    lines = content.split(b"\n")

    # Find the lines with meteors and read the geocentric orbit
    meteor_lines, meteor_columns, orbits = [], [], []
    for i, line in enumerate(lines):

        if (not line.strip()) or line.strip().startswith(b"#"):
            continue

        # Only split the columns up to the last one which is needed
        columns = line.split(b";", max(ORBIT_COLUMNS) + 1)
        if len(columns) <= max(ORBIT_COLUMNS):
            continue

        meteor_lines.append(i)
        meteor_columns.append(columns)
        orbits.append([readOrbitValue(columns[k]) for k in ORBIT_COLUMNS])

    if not len(meteor_lines):
        return content, 0, 0

    # Associate all meteors
    la_sun, L_g, B_g, v_g = np.array(orbits).T
    best_lines = matchShowers(np.radians(la_sun), np.radians(L_g), np.radians(B_g), 1000*v_g)

    n_changed = 0
    for i, columns, best_line in zip(meteor_lines, meteor_columns, best_lines):

        if best_line < 0:
            shower_no, shower_code = -1, '...'
        else:
            shower_no, shower_code = int(gmn_shower_list[best_line, 5]), gmn_iau_codes[best_line]

        # Skip the meteors with the same shower
        old_shower = columns[IAU_NO_COLUMN].strip(), columns[IAU_CODE_COLUMN].strip()
        new_shower = str(shower_no).encode('ascii'), shower_code.encode('ascii')
        if old_shower == new_shower:
            continue

        # Write the columns in the format of the summary file
        columns[IAU_NO_COLUMN] = " {:>5d}".format(shower_no).encode('ascii')
        columns[IAU_CODE_COLUMN] = " {:>5s}".format(shower_code).encode('ascii')
        lines[i] = b";".join(columns)
        n_changed += 1


    return b"\n".join(lines), len(meteor_lines), n_changed



def updateSummaryFile(file_path, output_path=None):
    """ Update the showers in one summary file.

    Arguments:
        file_path: [str] Path to the summary file.

    Keyword arguments:
        output_path: [str] Path to the updated file. None by default, in which case the file is replaced.

    Return:
        n_meteors, n_changed: [tuple of ints] Number of meteors, and how many of them have a different shower.
    """

    file_stat = os.stat(file_path)
    with open(file_path, 'rb') as f:
        content = f.read()

    content, n_meteors, n_changed = updateSummaryShowers(content)

    if output_path is None:

        # Leave the file as it is if there is nothing to change
        if not n_changed:
            return n_meteors, n_changed

        output_path = file_path

    # Write a temporary file first, so another process never reads a half written file
    tmp_path = temporaryPath(output_path)
    with open(tmp_path, 'wb') as f:
        f.write(content)
    os.chmod(tmp_path, file_stat.st_mode & 0o777)

    # Do not overwrite a file which another process has written in the meantime
    if (output_path == file_path) and (os.stat(file_path).st_mtime_ns != file_stat.st_mtime_ns):
        os.remove(tmp_path)
        raise RuntimeError("{:s} was changed by another process!".format(file_path))

    os.replace(tmp_path, output_path)


    return n_meteors, n_changed



def findSummaryFiles(input_path):
    """ Find all trajectory summary files in a folder and its subfolders.

    Arguments:
        input_path: [str] Path to a folder, or to one summary file.

    Return:
        [list] Sorted paths of the files, relative to the folder.
    """

    if os.path.isfile(input_path):
        return [os.path.basename(input_path)]

    file_list = []
    for dir_path, _, file_names in os.walk(input_path):
        for file_name in file_names:
            if file_name.startswith(SUMMARY_PREFIX) and file_name.endswith(".txt"):
                file_list.append(os.path.relpath(os.path.join(dir_path, file_name), input_path))


    return sorted(file_list)



if __name__ == "__main__":


    ### COMMAND LINE ARGUMENTS

    # Init the command line arguments parser
    arg_parser = argparse.ArgumentParser(description="Associate the meteors in existing trajectory summary "
        "files with the showers of the current GMN shower table. Only the columns with the shower are changed. "
        "Stop AggregateAndPlot before replacing the files of a running system.")

    arg_parser.add_argument('input_path', type=str, \
        help='Path to a trajectory summary file, or to a folder which is searched for them with all '
            'subfolders.')

    arg_parser.add_argument('-o', '--output', metavar='OUTPUT_DIR', type=str, default=None, \
        help='Folder for the updated files, with the same subfolders. By default, the files are replaced.')

    # Parse the command line arguments
    cml_args = arg_parser.parse_args()

    ##################################


    input_dir = cml_args.input_path
    if os.path.isfile(input_dir):
        input_dir = os.path.dirname(input_dir)

    n_meteors_all, n_changed_all, failed_list = 0, 0, []
    for file_name in findSummaryFiles(cml_args.input_path):

        # Make the same folder structure in the output folder
        updated_path = None
        if cml_args.output is not None:
            updated_path = os.path.join(cml_args.output, file_name)
            mkdirP(os.path.dirname(updated_path))

        try:
            n_total, n_updated = updateSummaryFile(os.path.join(input_dir, file_name), updated_path)

        except RuntimeError as e:
            print(e)
            failed_list.append(file_name)
            continue

        print("{:s}: {:d} meteors, {:d} with a different shower".format(file_name, n_total, n_updated))
        n_meteors_all += n_total
        n_changed_all += n_updated


    print("In total: {:d} meteors, {:d} with a different shower".format(n_meteors_all, n_changed_all))
    if len(failed_list):
        print("Not updated, run again for: {:s}".format(", ".join(failed_list)))
