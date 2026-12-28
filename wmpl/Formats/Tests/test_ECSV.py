""" Tests of reading ECSV files with loadECSVs(). The GFE standard (Appendix 4) keeps one row per frame, with
    additional fragments in columns with a numeric suffix (e.g. azimuth1), so the main fragment columns are
    empty on the frames on which only an additional fragment was measured, and main fragment points flagged
    with trajectory_use = False are ignored in its trajectory, but keep their magnitudes. The azimuth and
    altitude of each row are converted to R.A./Dec. at the time of the row, which the solver has to convert
    back at that time.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_ECSV.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import tempfile

import numpy as np
import pytest

import matplotlib
matplotlib.use('Agg')

from wmpl.Formats.ECSV import ecsvFragments, loadECSVs
from wmpl.Formats.GenericFunctions import flareTimes, solveTrajectoryGeneric
from wmpl.Formats.Tests.StraightMeteorECSV import writeStraightMeteorECSVs
from wmpl.Formats.Tests.SyntheticECSV import FRAGMENT, editECSV, writeFragmentECSV
from wmpl.Utils.Math import angleBetweenVectors



def testFragmentsAreFound(tmp_path):
    """ Check that the additional fragments are the suffixes of the azimuth columns, and that files without
        them have none.
    """

    assert ecsvFragments([writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")]) == [1]
    assert ecsvFragments([writeFragmentECSV(tmp_path/"b.ecsv", "XX0002", fragments=False)]) == []



def testMainFragmentSkipsEmptyAndIgnoresUnusedPoints(tmp_path):
    """ Check that of the 7 rows, the frame with only fragment 1 is skipped, and the main fragment point
        flagged as not to be used in the trajectory is kept with its magnitude, to be ignored.
    """

    _, meteors = loadECSVs([writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")], no_prepare=True)

    assert len(meteors) == 1
    assert np.allclose(np.degrees(meteors[0].azim_data), [120.0, 120.5, 121.0, 121.5, 122.0, 122.5])
    assert list(meteors[0].ignore_list) == [0, 0, 1, 0, 0, 0]
    assert list(meteors[0].mag_data) == [2.0, 1.9, 1.8, 1.7, 1.6, 1.5]



def testAdditionalFragmentColumns(tmp_path):
    """ Check that fragment 1 is read from its own columns, without the photometry nor the flags of the main
        fragment.
    """

    _, meteors = loadECSVs([writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")], no_prepare=True, fragment=1)

    assert len(meteors) == 1
    assert len(meteors[0].time_data) == 5
    assert np.isclose(np.degrees(min(meteors[0].elev_data)), 29.0 - 0.3*6)
    assert np.all(np.isnan(meteors[0].mag_data))
    assert not np.any(meteors[0].ignore_list)



def testMagnitudesOfAnAdditionalFragment(tmp_path):
    """ Check that the magnitudes of fragment 1 are read from its own columns, without those of the points
        picked without photometry.
    """

    def addPhotometry(table):
        table['integrated_pixel_value1'] = ['', '', '5000', '1', '4000', '', '3000']
        table['mag_data1'] = ['', '', '-1.0', '9.5', '-0.8', '', '-0.6']

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    editECSV(path, addPhotometry)

    _, meteors = loadECSVs([path], no_prepare=True, fragment=1)

    assert np.allclose(meteors[0].mag_data, [-1.0, np.nan, -0.8, np.nan, -0.6], equal_nan=True)



@pytest.mark.parametrize('empty', ['nan', 'NaN', 'null', '""', ' '])
def testValuesWhichAreNotGivenAreNotPoints(tmp_path, empty):
    """ Check that the frames without a fragment are skipped in all of the ways of writing a value which is
        not given.
    """

    def fillEmpty(table):
        for name, values in table.items():
            table[name] = [value if value else empty for value in values]

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    editECSV(path, fillEmpty)

    for fragment, n_points in [(0, 6), (1, 5)]:
        _, meteors = loadECSVs([path], no_prepare=True, fragment=fragment)
        assert len(meteors[0].time_data) == n_points
        assert np.all(np.isfinite(meteors[0].azim_data))



@pytest.mark.parametrize('fragment', [0, 1])
def testOnlyTheDirectionsAndTheTimeOfTheRowAreNeeded(tmp_path, fragment):
    """ Check that a fragment is read as from a complete file if the file only has the columns the GFE
        standard asks for, with the suffix 0 for the main one, and one time for the whole row.
    """

    def keepDirections(table):

        # The row with only fragment 1 has its time in the column of the row
        table['datetime'][-1] = table['datetime1'][-1]

        columns = {name + str(k): table[name + (str(k) if k else '')] for k in (0, 1) \
            for name in ('ra', 'dec', 'azimuth', 'altitude')}
        times = table['datetime']
        table.clear()
        table['datetime'] = times
        table.update(columns)

    complete = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    path = writeFragmentECSV(tmp_path/"b.ecsv", "XX0001")
    editECSV(path, keepDirections)

    _, (expected,) = loadECSVs([complete], no_prepare=True, fragment=fragment)
    _, (meteor,) = loadECSVs([path], no_prepare=True, fragment=fragment)

    assert meteor.jdt_ref == expected.jdt_ref
    for name in ('time_data', 'azim_data', 'elev_data', 'ra_data', 'dec_data'):
        assert np.array_equal(getattr(meteor, name), getattr(expected, name))

    assert np.all(np.isnan(meteor.x_data)) and np.all(np.isnan(meteor.mag_data))



def testTheTimeOfTheRowIsTakenWhereAFragmentHasNone(tmp_path):
    """ Check that a fragment with its own times takes that of the row only where its own is not given. """

    def removeTime(table):
        table['datetime1'][2] = ''
        table['datetime1'][3] = '2026-01-30T10:25:36.125000'

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    editECSV(path, removeTime)

    _, meteors = loadECSVs([path], no_prepare=True, fragment=1)

    assert np.allclose(meteors[0].time_data, [0.0, 0.045, 0.08, 0.12, 0.16], rtol=0, atol=1e-6)



def testFilesWithoutTheFragmentAreSkipped(tmp_path):
    """ Check that only the stations whose files describe a fragment are loaded for it. """

    paths = [writeFragmentECSV(tmp_path/"a.ecsv", "XX0001"), \
        writeFragmentECSV(tmp_path/"b.ecsv", "XX0002", fragments=False)]

    _, main = loadECSVs(paths, no_prepare=True)
    _, fragment = loadECSVs(paths, no_prepare=True, fragment=1)

    assert sorted(meteor.station_id for meteor in main) == ['XX0001', 'XX0002']
    assert [meteor.station_id for meteor in fragment] == ['XX0001']



def testPreviousFormatIsUnchanged(tmp_path):
    """ Check that a file without the annotation columns loads all its points, as before. """

    _, meteors = loadECSVs([writeFragmentECSV(tmp_path/"b.ecsv", "XX0002", fragments=False)], \
        no_prepare=True)

    assert len(meteors[0].time_data) == 6
    assert list(meteors[0].mag_data) == [2.0, 1.9, 1.8, 1.7, 1.6, 1.5]



def testMainFragmentWithTheZeroSuffix(tmp_path):
    """ Check that the suffix 0 of the main fragment is optional, as in the GFE standard (azimuth0 is
        azimuth).
    """

    path = writeFragmentECSV(tmp_path/"b.ecsv", "XX0002", fragments=False)
    with open(path) as f:
        lines = f.read().splitlines()

    header = [i for i, line in enumerate(lines) if not line.startswith('#')][0]
    lines[header] = ",".join(name + '0' if name in FRAGMENT else name for name in lines[header].split(','))
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")

    assert ecsvFragments([path]) == []

    _, meteors = loadECSVs([path], no_prepare=True)
    assert len(meteors[0].time_data) == 6



@pytest.mark.parametrize('n_used', [0, 3])
def testStationWithTooFewPointsToUseKeepsItsLightCurve(tmp_path, n_used):
    """ Check that all the points of a station are ignored, and keep their magnitudes, if fewer than 4 are to
        be used in the trajectory. The flags may be in any letter case.
    """

    def flagPoints(table):
        table['trajectory_use'] = ['true']*n_used + ['false']*(6 - n_used) + ['']

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    editECSV(path, flagPoints)

    _, meteors = loadECSVs([path], no_prepare=True)
    assert list(meteors[0].ignore_list) == [1]*6
    assert list(meteors[0].mag_data) == [2.0, 1.9, 1.8, 1.7, 1.6, 1.5]

    # The flags are those of the main fragment
    _, meteors = loadECSVs([path], no_prepare=True, fragment=1)
    assert not np.any(meteors[0].ignore_list)



def testFlaresOfTheMainFragment(tmp_path):
    """ Check that the points of the main fragment flagged as flares are marked in flare_data, also the ones
        not used in the trajectory, in the order of time whatever that of the rows, and that the flares are
        not taken for an additional fragment.
    """

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")


    def flagFlares(table):
        """ Flag frames 2 (not used in the trajectory) and 4 as flares, and reverse the rows. """

        table['flare'][2] = table['flare'][4] = 'True'
        for values in table.values():
            values.reverse()


    editECSV(path, flagFlares)

    _, meteors = loadECSVs([path], no_prepare=True)
    assert list(meteors[0].flare_data) == [False, False, True, False, True, False]
    assert list(meteors[0].ignore_list) == [0, 0, 1, 0, 0, 0]
    assert list(meteors[0].frame_numbers) == [0, 1, 2, 3, 4, 5]
    assert np.all(np.diff(meteors[0].time_data) > 0)

    # Each one gives the time of its first point
    assert np.allclose(flareTimes(meteors[0]), meteors[0].time_data[[2, 4]])

    _, meteors = loadECSVs([path], no_prepare=True, fragment=1)
    assert not np.any(meteors[0].flare_data)
    assert flareTimes(meteors[0]) is None



def testStationWithoutPointsIsSkipped(tmp_path):
    """ Check that a station without any point of the main fragment is skipped, and that a set of files
        without any gives nothing.
    """

    def removeMain(table):
        for name in ('azimuth', 'altitude'):
            table[name] = ['']*len(table[name])

    path = writeFragmentECSV(tmp_path/"a.ecsv", "XX0001")
    editECSV(path, removeMain)

    jdt_ref, meteors = loadECSVs([path], no_prepare=True)
    assert (jdt_ref is None) and (meteors == [])

    _, meteors = loadECSVs([path], no_prepare=True, fragment=1)
    assert len(meteors) == 1



# Header with the station of the points
HEADER = """# %ECSV 0.9
# ---
# delimiter: ','
# meta: !!omap
# - {obs_latitude: 45.0}
# - {obs_longitude: 15.0}
# - {obs_elevation: 200.0}
# - {camera_id: 'XX0001'}
"""
COLUMNS = ['datetime', 'ra', 'dec', 'azimuth', 'altitude', 'x_image', 'y_image', 'mag_data']



def _point(i):
    """ Make the values of a point on the given frame of a meteor moving at 25 frames per second.

    Arguments:
        i: [int] Frame index.

    Return:
        [list] Values of the columns, as strings.
    """

    return ["2024-01-01T00:00:{:09.6f}".format(10 + i*0.04), "{:.6f}".format(100.0 + i*0.2), \
        "{:+.6f}".format(20.0 + i*0.1), "{:.6f}".format(90.0 + i*0.3), "{:+.6f}".format(40.0 - i*0.2), \
        "{:.3f}".format(300.0 + 5*i), "{:.3f}".format(200.0 + 3*i), "{:+.2f}".format(-2.0 - 0.1*i)]



def _writeECSV(dir_path, n_main, n_fragment_only):
    """ Write an ECSV file with an additional fragment, measured on all frames, and the main fragment,
        measured only on the first frames.

    Arguments:
        dir_path: [str] Directory where the file is written.
        n_main: [int] Number of frames with the main fragment.
        n_fragment_only: [int] Number of the following frames with only the additional fragment.

    Return:
        path: [str] Path to the file.
    """

    header = COLUMNS + [name + '1' for name in COLUMNS[1:]]

    rows = []
    for i in range(n_main + n_fragment_only):

        fragment = _point(i)[1:]

        # Leave the main fragment columns empty after its last frame, except the time
        if i < n_main:
            main = _point(i)
        else:
            main = [_point(i)[0]] + ['']*(len(COLUMNS) - 1)

        rows.append(",".join(main + fragment))

    path = os.path.join(dir_path, "test.ecsv")
    with open(path, "w") as f:
        f.write(HEADER + ",".join(header) + "\n" + "\n".join(rows) + "\n")

    return path



def testRowsWithoutTheMainFragmentAreSkipped():
    """ Check that the rows on which only the additional fragment was measured are skipped, and that the
        points of the main fragment are loaded as they are.
    """

    with tempfile.TemporaryDirectory() as tmp_dir:
        _, meteor_list = loadECSVs([_writeECSV(tmp_dir, 6, 3)], no_prepare=True)

    meteor = meteor_list[0]
    assert len(meteor.azim_data) == 6
    assert np.allclose(np.degrees(meteor.azim_data), [90.0 + i*0.3 for i in range(6)])
    assert np.allclose(np.array(meteor.mag_data, dtype=np.float64), [-2.0 - 0.1*i for i in range(6)])



def testFilesWithoutEmptyRowsAreUnchanged():
    """ Check that all points are loaded from a file in which the main fragment was measured on every frame.
    """

    with tempfile.TemporaryDirectory() as tmp_dir:
        _, meteor_list = loadECSVs([_writeECSV(tmp_dir, 9, 0)], no_prepare=True)

    assert len(meteor_list[0].azim_data) == 9



def _solveStraightMeteor(radec_per_point=True, edit=None):
    """ Solve the straight meteor from its ECSV files without noise.

    Keyword arguments:
        radec_per_point: [bool] Passed to loadECSVs. True by default.
        edit: [function] Change to the table of the first station (see editECSV()). None by default.

    Return:
        (traj, radiant_diff): [tuple] The solution, and the angle between its radiant and the true one
            (arcsec).
    """

    with tempfile.TemporaryDirectory() as tmp_dir:

        paths, _, radiant_eci = writeStraightMeteorECSVs(tmp_dir)
        if edit is not None:
            editECSV(paths[0], edit)

        jdt_ref, meteor_list = loadECSVs(paths, radec_per_point=radec_per_point)

        traj = solveTrajectoryGeneric(jdt_ref, meteor_list, tmp_dir, estimate_timing_vel=False, \
            gravity_correction=False, filter_picks=False, monte_carlo=False, calc_orbit=False, \
            show_plots=False, save_results=False, verbose=False, meteor_refraction=False)

    return traj, 3600*np.degrees(angleBetweenVectors(traj.radiant_eci_mini, radiant_eci))



def testTheRaDecOfEachRowAreConvertedAtItsTime():
    """ Check that the straight meteor is recovered from its ECSV files. When the R.A./Dec. were converted to
        azimuth and altitude at the reference time, the radiant was 52 arcsec off.
    """

    assert _solveStraightMeteor()[1] < 0.05



def testTheLegacyConversionAtTheReferenceTimeIsKept():
    """ Check that the legacy and incorrect conversion at the reference time, only for reproducing older
        solutions, still rotates the lines of sight.
    """

    assert _solveStraightMeteor(radec_per_point=False)[1] > 30.0



def testUnusedPointsOnlyGiveTheirMagnitudes():
    """ Check that the points flagged as not to be used, picked 0.5 deg off the meteor during a flare, do not
        change the trajectory, and that the light curve of the solution has their magnitudes.
    """

    flare = slice(10, 14)

    def addFlare(table):
        table['trajectory_use'] = ['True']*len(table['datetime'])
        table['trajectory_use'][flare] = ['False']*4
        table['azimuth'][flare] = [str(float(azim) + 0.5) for azim in table['azimuth'][flare]]
        table['mag_data'][flare] = ['-7.0']*4

    traj, radiant_diff = _solveStraightMeteor(edit=addFlare)
    obs = traj.observations[0]

    assert radiant_diff < 0.05
    assert list(np.flatnonzero(obs.ignore_list)) == [10, 11, 12, 13]

    # The meteor is brighter during the flare by the 7 magnitudes, less the change of the distance
    assert np.all(np.isfinite(obs.absolute_magnitudes))
    assert np.max(obs.absolute_magnitudes[flare]) < np.min(np.delete(obs.absolute_magnitudes, \
        range(10, 14))) - 6.0




if __name__ == "__main__":

    # Run all tests
    test_list = [testRowsWithoutTheMainFragmentAreSkipped, testFilesWithoutEmptyRowsAreUnchanged, \
        testTheRaDecOfEachRowAreConvertedAtItsTime, testTheLegacyConversionAtTheReferenceTimeIsKept, \
        testUnusedPointsOnlyGiveTheirMagnitudes]

    for test in test_list:
        test()
        print("PASS {:s}".format(test.__name__))
