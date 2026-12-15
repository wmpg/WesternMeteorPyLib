""" Tests of the file system helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_OSTools.py -v
"""

from __future__ import print_function, division, absolute_import

import os

from wmpl.Utils.OSTools import temporaryPath, writeFileAtomic



def testWriteFileAtomicReplacesTheFile(tmp_path):
    """ The file is written, replaced on a second write, and no temporary file is left behind. """

    file_path = str(tmp_path/"summary.txt")

    writeFileAtomic(file_path, "first\n")
    writeFileAtomic(file_path, "second\n")

    with open(file_path) as f:
        assert f.read() == "second\n"

    assert not os.path.exists(temporaryPath(file_path))
    assert os.listdir(str(tmp_path)) == ["summary.txt"]
