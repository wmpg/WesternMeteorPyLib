""" Tests of the report of the flares through the command line of wmpl.Formats.ECSV: the additional fragments
    are processed also when it fails, and --flarejoin separates the flares of the stations.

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



def testTheLimitBetweenStationsSeparatesTheirFlares(tmp_path, monkeypatch, capsys):
    """ Check that flares of two 25 fps stations a frame apart are reported as two with --flarejoin 0.02. """

    paths = writeEvent(tmp_path)
    flagFrames(paths, 'XX0001', flares=[FRAGMENT_START])
    flagFrames(paths, 'XX0002', flares=[FRAGMENT_START + 1])

    monkeypatch.setattr(sys, 'argv', ['ECSV.py'] + paths + ['-d', '-x', '--flarejoin', '0.02'])
    runpy.run_module('wmpl.Formats.ECSV', run_name='__main__')

    report = capsys.readouterr().out.split("if at most 0.020 s apart, at their first points:")[1]
    flares = report.split("Points (")[0].strip().splitlines()[1:]
    assert [flare.split()[-1] for flare in flares] == ['XX0001', 'XX0002']
