""" Tests that the error of the astrometric calibration in the header of an ECSV file, as RMS writes it, gets
    to the observations of the trajectory solver.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_ECSVCalibrationError.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import subprocess
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Formats.ECSV import loadECSVs, saveECSV
from wmpl.Formats.GenericFunctions import solveTrajectoryGeneric
from wmpl.Formats.Tests.StraightMeteorECSV import writeStraightMeteorECSVs


# Header entries of the three stations: with the error, without the change along the track, and not known
ENTRIES = [
    ("# - {calib_error_offset_arcsec: 28.53}", "# - {calib_error_tilt_arcsec: 4.6}", \
        "# - {calib_star_rms_arcsec: 61.2}"),
    ("# - {calib_error_offset_arcsec: 12.0}",),
    ("# - {calib_error_offset_arcsec: null}", "# - {calib_error_tilt_arcsec: null}"),
]

# Expected errors of the stations (arcsec)
EXPECTED = [(28.53, 4.6), (12.0, 0.0), None]



def _writeECSVs(dir_path):
    """ Write the ECSV files of the straight meteor with the entries of ENTRIES in their headers.

    Arguments:
        dir_path: [str] Directory where the files are written.

    Return:
        paths: [list] Paths to the files.
    """

    paths, _, _ = writeStraightMeteorECSVs(dir_path)
    for path, entries in zip(paths, ENTRIES):

        with open(path) as f:
            text = f.read()

        # Add the entries after the last one of the header
        with open(path, 'w') as f:
            f.write(text.replace("\ndatetime,", "\n" + "\n".join(entries) + "\ndatetime,", 1))

    return paths



def _checkErrors(objects, expected=EXPECTED):
    """ Check the errors of the calibration of the loaded meteors or of the observations.

    Arguments:
        objects: [list] MeteorObservation or ObservedPoints objects, in the order of the stations.

    Keyword arguments:
        expected: [list] Expected errors (arcsec). EXPECTED by default.
    """

    assert len(objects) == len(expected)
    for obj, error in zip(objects, expected):
        if error is None:
            assert obj.calib_error is None
        else:
            assert np.allclose(3600*np.degrees(obj.calib_error), error, atol=1e-6)



def testErrorIsReadIntoTheObservations(tmp_path):
    """ Check that the error is read from the header, passed to the observations of the solver, and kept in
        the ECSV files saved from the loaded meteors.
    """

    jdt_ref, meteor_list = loadECSVs(_writeECSVs(str(tmp_path)))
    _checkErrors(meteor_list)

    traj = solveTrajectoryGeneric(jdt_ref, meteor_list, str(tmp_path), monte_carlo=False, show_plots=False, \
        save_results=False, verbose=False)
    _checkErrors(traj.observations)

    # Save the meteors and read them back
    out_dir = tmp_path/"saved"
    out_dir.mkdir()
    saveECSV(str(out_dir), meteor_list)
    saved_paths = sorted([str(path) for path in out_dir.glob("*.ecsv")])
    _, saved_meteors = loadECSVs(saved_paths)
    _checkErrors(saved_meteors)

    # An unknown error is not written
    with open(saved_paths[2]) as f:
        assert "calib_error" not in f.read()



def testFilesWithoutTheError(tmp_path):
    """ Check that files without the entries have no error. """

    paths, _, _ = writeStraightMeteorECSVs(str(tmp_path))
    _, meteor_list = loadECSVs(paths)
    _checkErrors(meteor_list, expected=[None, None, None])



def testErrorFromTheCommandLine(tmp_path):
    """ Check that the error given on the command line is used only for the stations without one in their
        file, and that the report gives the errors.
    """

    paths = _writeECSVs(str(tmp_path))
    env = dict(os.environ, MPLBACKEND='Agg')
    subprocess.check_call([sys.executable, '-m', 'wmpl.Formats.ECSV'] + paths + ['--caliberr', '40', '8', \
        '-x', '-r', '3', '-u'], env=env, stdout=subprocess.DEVNULL)

    reports = [os.path.join(root, name) for root, _, names in os.walk(str(tmp_path)) for name in names \
        if name.endswith("_report.txt")]
    assert len(reports) > 0
    for path in reports:
        with open(path) as f:
            text = f.read()

        assert "A: offset 28.5 arcsec, change to the ends of the track 4.6 arcsec\n" in text
        assert "B: offset 12.0 arcsec, change to the ends of the track 0.0 arcsec\n" in text
        assert "C: offset 40.0 arcsec, change to the ends of the track 8.0 arcsec\n" in text




if __name__ == "__main__":

    import pytest

    sys.exit(pytest.main([__file__, '-v']))
