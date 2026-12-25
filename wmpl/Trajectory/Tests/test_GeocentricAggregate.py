""" Tests of the summaries, the tally of the candidates, the plots and the index page of the geocentric
    solutions, on a synthetic object solved and saved in the tree of the geocentric pipeline.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_GeocentricAggregate.py -v
"""

from __future__ import print_function, division, absolute_import

import copy
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')

import pytest

from wmpl.Trajectory.GeocentricAggregate import CANDIDATES_FILE, INDEX_FILE, PLOTS, PLOTS_DIR, \
    ROWS_CACHE_FILE, SUMMARY_DIR, TRAJECTORIES_DIR, aggregate, bestCandidates, candidatesText, indexHtml, \
    objectRow, otherBoundMargin, summaryText
from wmpl.Trajectory.GeocentricForces import GM_EARTH
from wmpl.Trajectory.GeocentricTrajectory import GeocentricTrajectory
from wmpl.Trajectory.Tests.GeocentricSimulation import GeocentricReentry, observeReentry
from wmpl.Utils.OSTools import wmplGitCommit
from wmpl.Utils.Pickling import loadPickle, savePickle
from wmpl.Utils.Tests.OptionalModules import requires_rebound



@pytest.fixture(scope='module')
def solvedRoot(tmp_path_factory):
    """ The root of a geocentric pipeline with one solved object, a short meteor below the escape speed, saved
        in the folder of its day.
    """

    root = str(tmp_path_factory.mktemp("geocentric"))

    reentry = GeocentricReentry(20.0, 30.0, 90.0, 45.0, 10.6, 0.02, density_along_track=True)
    traj, _, _ = observeReentry(reentry, 4, 7)
    traj.run()
    geo_traj = GeocentricTrajectory(traj, mc_runs=4, mc_runs_density=4, drag_models=['constant'], \
        encounter_days=10.0, verbose=False).run()

    day = os.path.join(root, TRAJECTORIES_DIR, "2024", "202410", "20241020", "20241020_000000_XX")
    geo_traj.saveReport(day, "20241020_000000", plots=False)

    return root



@requires_rebound
def testSummariesCandidatesPlotsAndIndex(solvedRoot):
    """ The summaries of the day, the month, the year and of all objects, the newest day, the tally of the
        candidates, the plots and the index page are written, and the index links the report of the object.
        A second run reads the object from the cache.
    """

    rows = aggregate(solvedRoot, verbose=False)
    assert len(rows) == 1
    assert rows[0]['class'] == 'inconsistent'

    # The fraction of the runs of the class given
    geo_traj = loadPickle(*os.path.split(os.path.join(solvedRoot, rows[0]['pickle'])))
    assert rows[0]['class_fraction'] == geo_traj.interpretation['class_fractions']['inconsistent']

    # A natural object is reported from the lower bound of the speed at 122 km, with both bounds in the row
    row = rows[0]
    assert (row['entry_bound'] == 'lower') and (row['entry']['speed'] == row['speed_entry_lower'])
    assert row['speed_entry_lower'] <= row['speed_entry_upper']

    # The version of WMPL which wrote the report, when it is in a git repository
    if wmplGitCommit() != "unknown":
        assert row['version'] != "unknown"

    # The day of the object
    day = rows[0]['utc'][:10].replace("-", "")

    summary_dir = os.path.join(solvedRoot, SUMMARY_DIR)
    for path in ["geocentric_summary_all.txt", "geocentric_summary_latest_daily.txt", \
        os.path.join("daily", "geocentric_summary_daily_{:s}.txt".format(day)), \
        os.path.join("monthly", "geocentric_summary_monthly_{:s}.txt".format(day[:6])), \
        os.path.join("yearly", "geocentric_summary_yearly_{:s}.txt".format(day[:4])), CANDIDATES_FILE, \
        INDEX_FILE, ROWS_CACHE_FILE]:
        assert os.path.isfile(os.path.join(summary_dir, path))

    for file_name, _, _ in PLOTS:
        assert os.path.isfile(os.path.join(summary_dir, PLOTS_DIR, file_name))

    # No temporary files are left behind
    assert not [name for name in os.listdir(summary_dir) if name.startswith('.')]

    with open(os.path.join(summary_dir, INDEX_FILE)) as f:
        index = f.read()
    assert "../" + rows[0]['report'] in index
    assert os.path.isfile(os.path.join(solvedRoot, rows[0]['report']))

    with open(os.path.join(summary_dir, CANDIDATES_FILE)) as f:
        text = f.read()
    assert "physically inconsistent" in text
    assert "Best candidates (0)" in text

    assert aggregate(solvedRoot, plots=False, verbose=False) == rows

    # With one day of objects, a summary of yesterday left from before is removed
    yesterday = os.path.join(summary_dir, "geocentric_summary_yesterday.txt")
    with open(yesterday, 'w') as f:
        f.write("stale\n")
    aggregate(solvedRoot, plots=False, verbose=False)
    assert not os.path.isfile(yesterday)

    # A changed report refreshes the version of the cached row, and a dangling link is skipped
    report_path = os.path.join(solvedRoot, rows[0]['report'])
    with open(report_path) as f:
        report = f.read()
    with open(report_path, 'w') as f:
        kept = [line for line in report.split("\n") if not line.startswith("WMPL version commit")]
        f.write("\n".join(kept) + "\nWMPL version commit: fedcba9876543210\n")
    link = os.path.join(os.path.dirname(report_path), "missing_geocentric_trajectory.pickle")
    os.symlink(os.path.join(os.path.dirname(report_path), "nowhere.pickle"), link)
    try:
        cached = aggregate(solvedRoot, plots=False, verbose=False)
        assert (len(cached) == 1) and (cached[0]['version'] == "fedcba98")
    finally:
        os.remove(link)
        with open(report_path, 'w') as f:
            f.write(report)



@requires_rebound
def testSummaryColumnsAreAligned(solvedRoot):
    """ Every line of a summary has as many columns as its titles, with the same widths. """

    rows = aggregate(solvedRoot, plots=False, verbose=False)
    lines = summaryText(rows*3, "test").splitlines()

    titles = [line for line in lines if line.startswith("# ") and ";" in line][0]
    assert "V122 low" in titles and "V122 up" in titles
    data = [line for line in lines if not line.startswith("#")]
    assert len(data) == 3
    for line in data:
        assert [len(cell) for cell in line[2:].split("; ")] == [len(cell) for cell in titles[2:].split("; ")]



@requires_rebound
def testObjectWithoutTrajectoryIdentifierIsNamedByItsFolder(solvedRoot):
    """ The solution of an older trajectory, whose identifier is missing or 'None', is named by its
        folder.
    """

    pickle_path = glob.glob(os.path.join(solvedRoot, TRAJECTORIES_DIR, "*", "*", "*", "*", \
        "*_geocentric_trajectory.pickle"))[0]
    geo_traj = loadPickle(*os.path.split(pickle_path))

    for traj_id in [None, "None", ""]:
        geo_traj.traj.traj_id = traj_id
        row = objectRow(geo_traj, pickle_path, solvedRoot)
        assert row['id'] == os.path.basename(os.path.dirname(pickle_path))



@requires_rebound
def testCandidatesAreRankedByTheEvidence(solvedRoot):
    """ A viable natural candidate comes before a close lunar encounter, a flag which applies before one which
        is undetermined, and objects without a candidate flag are not listed.
    """

    row = aggregate(solvedRoot, plots=False, verbose=False)[0]

    def _candidate(name, state, fraction):
        candidate = copy.deepcopy(row)
        candidate['id'] = "{:s}_{:s}".format(name, state)
        candidate['flags'][name] = {'state': state, 'mc_fraction': fraction, 'density_fraction': None, \
            'density_state': None}
        return candidate

    rows = [row, _candidate('close_lunar_encounter', 'applies', 0.95), \
        _candidate('viable_candidate', 'undetermined', 0.6), _candidate('viable_candidate', 'applies', 0.9), \
        _candidate('lunar_ejecta', 'applies', 1.0)]

    ranked = [candidate['id'] for candidate in bestCandidates(rows)]
    assert ranked == ["viable_candidate_applies", "lunar_ejecta_applies", "close_lunar_encounter_applies", \
        "viable_candidate_undetermined"]

    text = candidatesText(rows)
    assert "Best candidates (4)" in text
    assert "  1. " in text and "viable natural candidate A 90" in text



@requires_rebound
def testLinksFromAnotherOutputFolder(solvedRoot, tmp_path):
    """ With an output folder outside the root, the index and the candidates link the reports in the root. """

    output = str(tmp_path/"elsewhere")
    rows = aggregate(solvedRoot, summary_dir=output, plots=False, verbose=False)

    with open(os.path.join(output, INDEX_FILE)) as f:
        index = f.read()

    link = os.path.relpath(os.path.join(solvedRoot, rows[0]['report']), output)
    assert "href=\"{:s}\"".format(link) in index

    # Without plots, the index does not link any
    assert "<img" not in index

    # The daily summary is linked
    assert "daily/geocentric_summary_daily_" in index
    assert os.path.isfile(os.path.join(output, link))



@requires_rebound
def testFailedScanKeepsThePublishedFiles(solvedRoot, tmp_path):
    """ When the folder of the solutions cannot be scanned, nothing is published and the files of the previous
        rebuild are kept, instead of an empty archive.
    """

    output = str(tmp_path/"published")
    rows = aggregate(solvedRoot, summary_dir=output, plots=False, verbose=False)
    assert len(rows) == 1

    summary_path = os.path.join(output, "geocentric_summary_all.txt")
    with open(summary_path) as f:
        published = f.read()

    # The folder of the solutions is gone, as on an unmounted disk
    trajectories = os.path.join(solvedRoot, TRAJECTORIES_DIR)
    moved = trajectories + "_moved"
    os.rename(trajectories, moved)
    try:
        assert aggregate(solvedRoot, summary_dir=output, plots=False, verbose=False) is None
    finally:
        os.rename(moved, trajectories)

    with open(summary_path) as f:
        assert f.read() == published

    # A subfolder which cannot be read stops the scan too
    if os.geteuid() != 0:
        day = os.path.dirname(os.path.join(solvedRoot, rows[0]['dir']))
        os.chmod(day, 0)
        try:
            assert aggregate(solvedRoot, summary_dir=output, plots=False, verbose=False) is None
        finally:
            os.chmod(day, 0o755)

    with open(summary_path) as f:
        assert f.read() == published



@requires_rebound
def testSummariesOfRemovedObjectsAreRemoved(solvedRoot, tmp_path):
    """ The summaries of a day, a month and a year are removed with their last object, but not when the
        solutions cannot be scanned, and other files in their folders are kept.
    """

    root = str(tmp_path/"geocentric")
    pickle_path = os.path.join(solvedRoot, aggregate(solvedRoot, plots=False, verbose=False)[0]['pickle'])
    geo_traj = loadPickle(*os.path.split(pickle_path))

    # The same object in two different years
    trajectories = os.path.join(root, TRAJECTORIES_DIR)
    pickle_name = os.path.basename(pickle_path)
    for name in ["first", "second"]:
        os.makedirs(os.path.join(trajectories, name))
        savePickle(geo_traj, os.path.join(trajectories, name), pickle_name)
        geo_traj.nominal['first']['jd'] += 400.0

    summary_dir = os.path.join(root, SUMMARY_DIR)

    def _dated():
        return sorted(glob.glob(os.path.join(summary_dir, "*", "geocentric_summary_*.txt")))

    aggregate(root, plots=False, verbose=False)
    both = _dated()
    assert len(both) == 6

    notes_path = os.path.join(summary_dir, "daily", "notes.txt")
    with open(notes_path, 'w') as f:
        f.write("kept\n")

    # A scan which fails removes nothing
    os.rename(trajectories, trajectories + "_moved")
    assert aggregate(root, plots=False, verbose=False) is None
    os.rename(trajectories + "_moved", trajectories)
    assert _dated() == both

    # The day, the month and the year of the removed object
    shutil.rmtree(os.path.join(trajectories, "second"))
    rows = aggregate(root, plots=False, verbose=False)
    assert len(rows) == 1
    kept = _dated()
    assert (len(kept) == 3) and all([rows[0]['utc'][:4] in os.path.basename(path) for path in kept])

    # Without any objects
    shutil.rmtree(os.path.join(trajectories, "first"))
    assert aggregate(root, plots=False, verbose=False) == []
    assert not _dated()
    assert os.path.isfile(notes_path)



@requires_rebound
def testMarginOfTheOtherBoundAtItsOwnDistance(solvedRoot):
    """ The margin below the escape speed of the bound which is not reported is the one at its own distance
        from the centre of the Earth.
    """

    row = aggregate(solvedRoot, plots=False, verbose=False)[0]
    geo_traj = loadPickle(*os.path.split(os.path.join(solvedRoot, row['pickle'])))

    other = 'upper' if row['entry_bound'] == 'lower' else 'lower'
    state = geo_traj.nominal['entry_' + other]
    escape = np.sqrt(2*GM_EARTH/np.linalg.norm(state['pos']))
    assert abs(otherBoundMargin(row) - (escape - state['speed'])) < 1e-9

    # Not from the escape speed at the distance of the reported state
    reported = geo_traj.nominal['entry']
    assert np.linalg.norm(state['pos']) != np.linalg.norm(reported['pos'])



@requires_rebound
def testRebuildWithoutPlotsLinksNoOldPlots(solvedRoot, tmp_path):
    """ A rebuild without plots does not link the plots left by an earlier rebuild, which may no longer match
        the objects.
    """

    output = str(tmp_path/"published")
    aggregate(solvedRoot, summary_dir=output, verbose=False)
    with open(os.path.join(output, INDEX_FILE)) as f:
        assert "<img" in f.read()

    aggregate(solvedRoot, summary_dir=output, plots=False, verbose=False)
    with open(os.path.join(output, INDEX_FILE)) as f:
        assert "<img" not in f.read()



@requires_rebound
def testLinksEncodeTheRootPrefix(solvedRoot):
    """ The prefix of the links to the root folder is encoded as a URL too, so a folder named with '#' does
        not cut the links.
    """

    rows = aggregate(solvedRoot, plots=False, verbose=False)
    page = indexHtml(rows, [], root_link="../archive#1")

    assert "../archive%231/" in page
    assert "archive#1" not in page



def testFailedSingleRebuildExitsWithAnError(tmp_path):
    """ A single rebuild from the command line which cannot scan the solutions exits with an error status. """

    # The copy of WMPL being tested
    import wmpl
    code_dir = os.path.dirname(os.path.dirname(os.path.abspath(wmpl.__file__)))

    result = subprocess.run([sys.executable, "-m", "wmpl.Trajectory.GeocentricAggregate", \
        str(tmp_path/"missing"), "--skipplots"], cwd=code_dir, stdout=subprocess.PIPE, \
        stderr=subprocess.DEVNULL, universal_newlines=True)

    assert "could not be scanned" in result.stdout
    assert result.returncode != 0
