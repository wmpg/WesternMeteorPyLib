""" Tests of the file system helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_OSTools.py -v
"""

from __future__ import print_function, division, absolute_import

import json
import os

import numpy as np

from wmpl.Utils.OSTools import jsonValues, reportVersion, temporaryPath, urlPath, writeFileAtomic



def testWriteFileAtomicReplacesTheFile(tmp_path):
    """ The file is written, replaced on a second write, and no temporary file is left behind. """

    file_path = str(tmp_path/"summary.txt")

    writeFileAtomic(file_path, "first\n")
    writeFileAtomic(file_path, "second\n")

    with open(file_path) as f:
        assert f.read() == "second\n"

    assert not os.path.exists(temporaryPath(file_path))
    assert os.listdir(str(tmp_path)) == ["summary.txt"]



def testJsonValuesOfNumpyScalars():
    """ The numpy scalars of a nested structure become Python values, which JSON can write. """

    values = jsonValues({'a': np.float64(1.5), 'b': [np.int32(2), (np.bool_(True), None)], 'c': "text"})

    assert values == {'a': 1.5, 'b': [2, [True, None]], 'c': "text"}
    assert type(values['a']) is float and type(values['b'][0]) is int and type(values['b'][1][0]) is bool
    assert json.loads(json.dumps(values)) == values



def testReportVersionFromTheFooter(tmp_path):
    """ The commit of WMPL is read from the footer of a report, and is unknown without one or without the
        report.
    """

    report_path = str(tmp_path/"report.txt")
    writeFileAtomic(report_path, "Report\nWMPL version commit: 0123456789abcdef\nWMPL version date: x\n")
    assert reportVersion(report_path) == "01234567"

    writeFileAtomic(report_path, "Report\n")
    assert reportVersion(report_path) == "unknown"
    assert reportVersion(str(tmp_path/"none.txt")) == "unknown"



def testUrlPathEncodesTheLink():
    """ A path is encoded as a URL, keeping its separators, so a folder with '#' or a space is linked
        right.
    """

    assert urlPath("a dir#2/report.txt") == "a%20dir%232/report.txt"
    assert urlPath(os.path.join("2024", "report.txt")) == "2024/report.txt"
