""" Tests of the leap second table and of the dynamical time which is computed from it. """

from __future__ import print_function, division, absolute_import

import io
import os
import subprocess
import sys

import pytest

import wmpl.Config as Config
from wmpl.Config import config
from wmpl.Utils.TrajConversions import jd2DynamicalTimeJD


TABLE = Config.parseLeapSeconds(Config.DEFAULT_LEAP_SECONDS)



@pytest.fixture
def server(monkeypatch):
    """ Replaces the USNO server. The answer is in the list, None if there is no connection. """

    answer = [Config.DEFAULT_LEAP_SECONDS.encode('utf-8')]

    def urlopen(url, timeout=None):
        if answer[0] is None:
            raise IOError("No connection")

        return io.BytesIO(answer[0])

    monkeypatch.setattr(Config.urllibrary, 'urlopen', urlopen)

    return answer



def testTheTableOfTheRepositoryIsUsed():
    """ The file which comes with WMPL was empty, and dates before 2017 had 37 leap seconds. """

    assert len(config.leap_seconds) >= 41

    with open(config.leap_seconds_file) as f:
        assert Config.parseLeapSeconds(f.read())[:41] == TABLE



@pytest.mark.parametrize('jd, tai_utc', [
    (2435813.5, 1.422818),   # 1956, before the table
    (2442413.0, 13.0),       # 1974 December 31
    (2442500.5, 14.0),       # 1975
    (2451545.0, 32.0),       # 2000
    (2455000.5, 34.0),       # 2009
    (2461400.5, 37.0)        # 2026
    ])
def testDynamicalTime(monkeypatch, jd, tai_utc):
    """ TT - UTC has the leap seconds of the date. """

    monkeypatch.setattr(config, 'leap_seconds', TABLE)

    assert (jd2DynamicalTimeJD(jd) - jd)*86400 == pytest.approx(tai_utc + 32.184, abs=1e-3)



def testDownloadIsSaved(tmp_path, server):
    """ The downloaded table is saved, and used the next time without a download. """

    path = str(tmp_path/'tai-utc.dat')

    assert Config.loadLeapSeconds(path) == TABLE

    server[0] = None
    assert Config.loadLeapSeconds(path) == TABLE
    assert os.listdir(str(tmp_path)) == ['tai-utc.dat']



@pytest.mark.parametrize('contents', ['', '<html>Not found</html>'])
@pytest.mark.parametrize('answer', [None, b'', b'<html>Not found</html>'])
def testUnusableFileAndDownload(tmp_path, server, contents, answer):
    """ An empty or damaged file is not used, and a wrong answer of the server is not saved. """

    path = tmp_path/'tai-utc.dat'
    path.write_text(contents)
    server[0] = answer

    assert Config.loadLeapSeconds(str(path)) == TABLE
    assert path.read_text() == contents



def testNothingIsPrintedOnImport(tmp_path, server, capsys):
    """ Check that the standard output stays free for scripts which print a result of WMPL, also without a
        connection.
    """

    path = str(tmp_path/'tai-utc.dat')

    # Download the table, use the saved one, and use the hardcoded one
    Config.loadLeapSeconds(path)
    Config.loadLeapSeconds(path)
    assert capsys.readouterr() == ('', '')

    server[0] = None
    Config.loadLeapSeconds(str(tmp_path/'missing.dat'))
    output = capsys.readouterr()
    assert output.out == '' and "could not be downloaded" in output.err

    # Run a command as a shell script does
    result = subprocess.run([sys.executable, '-c', \
        "from wmpl.Utils.TrajConversions import date2JD; print(date2JD(2026, 12, 31, 8, 0, 0))"], \
        stdout=subprocess.PIPE, check=True)
    assert result.stdout.decode().split() == ['2461405.8333333335']



def testOldFileWithoutConnection(tmp_path, server):
    """ An older file is better than the hardcoded table, which ends in 2017. """

    path = tmp_path/'tai-utc.dat'
    path.write_text(Config.DEFAULT_LEAP_SECONDS \
        + "\n 2030 JAN  1 =JD 2462502.5  TAI-UTC=  38.0       S + (MJD - 41317.) X 0.0      S\n")
    os.utime(str(path), (0, 0))
    server[0] = None

    assert Config.loadLeapSeconds(str(path))[-1] == [2462502.5, 38.0]
