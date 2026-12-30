""" Test of the report of the flares through the command line of wmpl.Formats.ECSV: the additional fragments
    are processed also when it fails.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_ECSVFlareReport.py -v
"""

from __future__ import print_function, division, absolute_import

import glob
import os
import runpy
import sys

from wmpl.Trajectory.Tests.SyntheticEvent import FRAGMENT_START, flagFrames, writeEvent



def testTheFragmentsAreProcessedWhenTheFlareReportFails(tmp_path, monkeypatch, capsys):
    """ Check that a flare report which fails is only a warning, as the main solution is already saved, and
        that the report of the trajectory still gets the additional fragment.
    """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START])


    def failingReport(*args, **kwargs):
        """ Stand in for a report of the flares which fails. """

        raise RuntimeError("no flares")


    monkeypatch.setattr('wmpl.Trajectory.FlareHeights.processFlares', failingReport)
    monkeypatch.setattr(sys, 'argv', ['ECSV.py'] + paths + ['-d', '-x', '--fragments'])
    runpy.run_module('wmpl.Formats.ECSV', run_name='__main__')

    assert "WARNING: The flares could not be reported: RuntimeError('no flares'" in capsys.readouterr().out

    reports = glob.glob(os.path.join(str(tmp_path), '*', '*_report.txt'))
    assert len(reports) == 1
    with open(reports[0]) as f:
        assert "Additional fragments projected on the main trajectory" in f.read()
