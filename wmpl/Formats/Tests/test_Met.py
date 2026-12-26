""" Tests of loading mirfit .met state files with loadMet() and of passing them to the trajectory solver with
    solveTrajectoryMet(). The files are small synthetic ones written by the tests.

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_Met.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import tempfile

import numpy as np
import pytest

import wmpl.Formats.Met
from wmpl.Formats.Met import loadMet, solveTrajectoryMet


# Header of a current mirfit state file
MIRFIT_HEADER = "mirfit ; ver 'uwo-45-g03ee67c' box 'test'"

# Header of a state file saved by a 2013 mirfit build
GEORGE_HEADER = "george ; ver '20110807-2887-gd0030f1' box 'test'"

# Reference UNIX time of the synthetic picks
TS_REF = 1680166225



def _siteLines(site, picks, points, lat=43.2642, lon=-80.77209, elev=329.0, plate_size=(640, 480)):
    """ Make the lines of one site of a synthetic mirfit state file. The plates map one pixel to one encoder
        count and one encoder count to 1e-5 rad.

    Arguments:
        site: [str] Site code.
        picks: [list] Meteor picks, each a tuple (fr, cx, cy, time, lsp, extra), where time is relative to
            TS_REF (s), lsp is written as given and extra is a string appended to the line.
        points: [list] Mirror positions, each a tuple (time, hx, hy), with the time relative to TS_REF (s).

    Keyword arguments:
        lat: [float] Site latitude (deg). 43.2642 by default.
        lon: [float] Site longitude (deg). -80.77209 by default.
        elev: [float] Site elevation (m). 329 by default.
        plate_size: [tuple] Image size in the scale plate (px). (640, 480) by default.

    Return:
        lines: [list] Lines of the site, without line ends.
    """

    lines = []

    # Video, scale plate and exact plate
    lines.append("video ; site {:s} text 'site{:s}' path 'ev_{:s}.vid' pos 0 num 10 band R maglim 10.000 " \
        "ts {:d} tu 0 lat {:.10f} lon {:.10f} elv {:.2f}".format(site, site, site, TS_REF, lat, lon, elev))
    lines.append("scale ; site {:s} type 'AFF' sx 1.000000 sy 1.000000 phi 0.000000 tx 0.000000 " \
        "ty 0.000000 wid {:d} ht {:d} site {:s} text 'synthetic'".format(site, plate_size[0], plate_size[1], \
        site))

    zeros = ":".join(["0.000000000000e+00"]*10)
    coeff_a = ":".join(["0.000000000000e+00", "1.000000000000e-05"] + ["0.000000000000e+00"]*8)
    coeff_b = ":".join(["0.000000000000e+00"]*4 + ["1.000000000000e-05"] + ["0.000000000000e+00"]*5)
    coeff_c = ":".join(["0.000000000000e+00", "1.000000000000e+05"] + ["0.000000000000e+00"]*8)
    coeff_d = ":".join(["0.000000000000e+00"]*4 + ["1.000000000000e+05"] + ["0.000000000000e+00"]*5)
    lines.append("exact ; site {:s} type 'AST' text 'synthetic' starcat 'unknown' sitename 'site{:s}' " \
        "lat {:.10f} lon {:.10f} elv {:.6f} ts 0 tu 0 th0 0.700000 phi0 2.100000 wid 65536 ht 65536  " \
        "a {:s} da {:s} b {:s} db {:s} c {:s} dc {:s} d {:s} dd {:s}".format(site, site, np.radians(lat), \
        np.radians(lon), elev, coeff_a, zeros, coeff_b, zeros, coeff_c, zeros, coeff_d, zeros))

    # Mirror positions
    for t, hx, hy in points:
        lines.append("point ; tv {:.9f} hx {:.2f} hy {:.2f} wx 0.000 wy 0.000".format(TS_REF + t, hx, hy))

    # Meteor picks
    for fr, cx, cy, t, lsp, extra in picks:
        lines.append(" mark ; site {:s} type meteor fr {:d} id 0 cx {:.6f} cy {:.6f} th 0.000000 " \
            "phi 0.000000 tau 0.000000 lsp {:s} ts {:d} tu {:d}{:s}".format(site, fr, cx, cy, lsp, TS_REF, \
            int(round(1e6*t)), extra))

    return lines



def _straightTrack():
    """ Mirror positions of a track that moves at a constant rate for 0.2 s.

    Return:
        points: [list] Mirror positions (time, hx, hy), the time relative to TS_REF (s).
    """

    return [(t, 30000.0 + 20000.0*t, 34000.0 - 10000.0*t) for t in np.linspace(0.0, 0.2, 21)]



def _curvedTrack():
    """ Mirror positions of a track whose rate changes in the middle, up to 5 counts from a line.

    Return:
        points: [list] Mirror positions (time, hx, hy), the time relative to TS_REF (s).
    """

    return [(t, 30000.0 + 20000.0*t + 100.0*max(t - 0.1, 0), 34000.0 - 10000.0*t) \
        for t in np.linspace(0.0, 0.2, 21)]



def _skyPicks(times, header, offset=0.0, plate_size=(640, 480)):
    """ Make picks with the sky coordinates which mirfit writes in the file.

    Arguments:
        times: [list] Times of the picks relative to TS_REF (s).
        header: [str] Header line of the file.

    Keyword arguments:
        offset: [float] Offset of the zenith angles in the file (deg). 0 by default.
        plate_size: [tuple] Size of the image (px). (640, 480) by default.

    Return:
        picks: [list] Picks with sky coordinates, for _siteLines.
    """

    # Compute the directions with a file which has none
    met = _loadSynthetic(header, [_siteLines('1', _picks(times), _straightTrack(), plate_size=plate_size)])

    # The last value of a key in a line is used
    return [pick[:5] + (" th {:.6f} phi {:.6f}".format(np.degrees(sky.theta) + offset, \
        np.degrees(sky.phi)), ) for pick, sky in zip(_picks(times), met.picks_objs['1'])]



def _writeMet(dir_path, header, site_lines):
    """ Write a synthetic state file.

    Arguments:
        dir_path: [str] Directory where the file is written.
        header: [str] First line of the file.
        site_lines: [list] Lines of each site, as returned by _siteLines.

    Return:
        file_name: [str] Name of the file.
    """

    file_name = "state_1.met"

    with open(os.path.join(dir_path, file_name), 'w') as f:
        f.write(header + "\n")
        for lines in site_lines:
            for line in lines:
                f.write(line + "\n")

    return file_name



def _loadSynthetic(header, site_lines, photom_dict=None):
    """ Write a synthetic state file into a temporary directory and load it.

    Arguments:
        header: [str] First line of the file.
        site_lines: [list] Lines of each site, as returned by _siteLines.

    Keyword arguments:
        photom_dict: [dict] Photometric zero points of the sites. None by default.

    Return:
        met: [MetStruct object] Loaded file.
    """

    with tempfile.TemporaryDirectory() as tmp_dir:
        file_name = _writeMet(tmp_dir, header, site_lines)
        met = loadMet(tmp_dir, file_name, photom_dict=photom_dict)

    return met



def _picks(times, lsp="1.000", extra=""):
    """ Make meteor picks at the given times.

    Arguments:
        times: [list] Pick times relative to TS_REF (s).

    Keyword arguments:
        lsp: [str] Log sum pixel written on every pick. "1.000" by default.
        extra: [str] Text appended to every pick line. Empty by default.

    Return:
        picks: [list] Picks as taken by _siteLines.
    """

    return [(i, 300.0 + i, 200.0 + i, t, lsp, extra) for i, t in enumerate(times)]



def testMirrorPositionsAreOnALine():
    """ Check that the mirror positions of the picks are not rounded if the recorded ones are, as they are in
        all mirfit files, and that a pick shortly outside of their time span is kept.
    """

    # Make a track at a constant rate, recorded in whole encoder counts as mirfit does
    points = [(t, np.round(30000.0 + 21234.5*t), np.round(34000.0 - 8765.4*t)) \
        for t in np.arange(0.0, 0.2, 0.0006)]
    times = np.array([-0.005, 0.0251, 0.0502, 0.0753, 0.1004, 0.1255, 0.1506, 0.204])

    met = _loadSynthetic(MIRFIT_HEADER, [_siteLines('1', _picks(times), points), \
        _siteLines('2', _picks(times), points)])

    for site in ['1', '2']:

        hx = np.array([pick.hx for pick in met.picks_objs[site]])
        hy = np.array([pick.hy for pick in met.picks_objs[site]])

        assert np.allclose(hx, 30000.0 + 21234.5*times, atol=0.1)
        assert np.allclose(hy, 34000.0 - 8765.4*times, atol=0.1)



def testMirrorPositionsNotOnALineAreInterpolated(capsys):
    """ Check that the mirror positions are interpolated if they are a few counts off a line, and that this
        is reported.
    """

    site_lines = [_siteLines('1', _picks([0.05, 0.1, 0.15]), _curvedTrack()), \
        _siteLines('2', _picks([0.05, 0.1, 0.15]), _curvedTrack())]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines)
    assert "The mirror positions of site 1 are not on a line" in capsys.readouterr().out

    for site in ['1', '2']:

        hx = np.array([pick.hx for pick in met.picks_objs[site]])
        hy = np.array([pick.hy for pick in met.picks_objs[site]])

        assert np.allclose(hx, [31000.0, 32000.0, 33005.0], atol=0.01)
        assert np.allclose(hy, [33500.0, 33000.0, 32500.0], atol=0.01)



@pytest.mark.parametrize('points, times', [(_straightTrack(), [-0.005, 0.0, 0.1, 0.2, 0.205]), \
    (_curvedTrack(), [0.0, 0.1, 0.2])])
def testPicksOutsidePointingSpanAreRemoved(points, times):
    """ Check that the picks which are too early or too late for the recorded mirror positions are removed.
        Those within one exposure are kept if the positions are on a line.
    """

    site_lines = [_siteLines('1', _picks([-0.02, -0.005, 0.0, 0.1, 0.2, 0.205, 0.23]), points), \
        _siteLines('2', _picks([0.05, 0.1]), points)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines)

    assert np.allclose([pick.unix_time - TS_REF for pick in met.picks_objs['1']], times, atol=1e-6)



@pytest.mark.parametrize('video_size', [(640, 480), (900, 900)])
@pytest.mark.parametrize('plate_size', [(0, 0), (640, 480), (900, 900)])
def testImageSizeOfThePlate(capsys, plate_size, video_size):
    """ Check that a scale plate without an image size gets the one which mirfit used, and that a different
        size is reported and not changed.
    """

    picks = _skyPicks([0.05, 0.1], MIRFIT_HEADER, plate_size=video_size)
    capsys.readouterr()

    met = _loadSynthetic(MIRFIT_HEADER, [_siteLines('1', picks, _straightTrack(), plate_size=plate_size)])
    output = capsys.readouterr().out

    scale = met.scale_plates['1']
    assert (scale.wid, scale.ht) == (video_size if plate_size == (0, 0) else plate_size)

    is_different = plate_size not in [(0, 0), video_size]
    assert ("deg from the ones which mirfit computed" in output) == is_different
    assert ("and mirfit used {:d}x{:d}".format(*video_size) in output) == is_different



def testPlateWithoutAnImageSize():
    """ Check that a scale plate without an image size gets the one of the first cameras if the picks have no
        sky coordinates.
    """

    met = _loadSynthetic(GEORGE_HEADER, [_siteLines('1', _picks([0.05, 0.1]), _straightTrack(), \
        plate_size=(0, 0))])

    assert (met.scale_plates['1'].wid, met.scale_plates['1'].ht) == (640, 480)



def testDirectionsOfAnotherPlateAreReported(capsys):
    """ Check that a file is read and a warning is printed if mirfit computed the directions in it with
        another plate.
    """

    picks = _skyPicks([0.05, 0.1], MIRFIT_HEADER, offset=0.7)
    capsys.readouterr()

    met = _loadSynthetic(MIRFIT_HEADER, [_siteLines('1', picks, _straightTrack())])
    output = capsys.readouterr().out

    assert len(met.picks_objs['1']) == 2
    assert "The directions of site 1 are 0.70 deg from the ones" in output
    assert "image size" not in output



def testSiteWithAllPicksOutsideSpanIsRemoved():
    """ Check that a site is removed when all its picks are outside the recorded mirror positions, and that
        the site after it keeps its picks.
    """

    points = _straightTrack()

    site_lines = [_siteLines('1', _picks([0.3, 0.4]), points), _siteLines('2', _picks([0.05, 0.1]), points), \
        _siteLines('3', _picks([0.05, 0.1]), points)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines)

    assert met.sites == ['2', '3']
    assert len(met.picks_objs['2']) == 2



def testSitesAreNotConfusedWithLongerSiteCodes():
    """ Check that the mirror positions of site 1 are not taken from site 12, whose video line also starts
        with "video ; site 1".
    """

    points_1 = [(t, 10000.0, 20000.0) for t in np.linspace(0.0, 0.2, 21)]
    points_12 = [(t, 50000.0, 60000.0) for t in np.linspace(0.0, 0.2, 21)]

    site_lines = [_siteLines('1', _picks([0.05, 0.1]), points_1), \
        _siteLines('12', _picks([0.05, 0.1]), points_12)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines)

    assert met.sites == ['1', '12']
    assert np.allclose([pick.hx for pick in met.picks_objs['1']], 10000.0)
    assert np.allclose([pick.hx for pick in met.picks_objs['12']], 50000.0)



def testRejectedPicksAreSkipped():
    """ Check that a pick with a non-zero reject key is not loaded, and that a zero reject key is ignored. """

    points = _straightTrack()

    picks_1 = _picks([0.02, 0.04, 0.06, 0.08])
    picks_1[1] = picks_1[1][:5] + (" reject 1",)
    picks_1[2] = picks_1[2][:5] + (" reject 0",)

    site_lines = [_siteLines('1', picks_1, points), _siteLines('2', _picks([0.05, 0.1]), points)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines)

    assert [pick.frame for pick in met.picks_objs['1']] == [0, 2, 3]
    assert len(met.picks_objs['2']) == 2



@pytest.mark.parametrize('lsp', ["0.000", "nan", "-nan", "inf", "-inf"])
def testMissingLspGivesNoMagnitude(lsp):
    """ Check that an lsp of 0, nan or inf, which mirfit writes for a pick with no photometry, gives no
        magnitude instead of a magnitude equal to the zero point.
    """

    points = _straightTrack()

    picks_1 = _picks([0.02, 0.04, 0.06])
    picks_1[1] = picks_1[1][:4] + (lsp, "")

    site_lines = [_siteLines('1', picks_1, points), _siteLines('2', _picks([0.05, 0.1]), points)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines, photom_dict={'1': 16.0, '2': 15.0})

    mags = np.array([pick.mag for pick in met.picks_objs['1']], dtype=np.float64)

    assert mags[0] == pytest.approx(17.0)
    assert np.isnan(mags[1])
    assert mags[2] == pytest.approx(17.0)



class _RecordingTrajectory(object):
    """ Stand-in for the trajectory solver which records what it is given. """

    def __init__(self, jdt_ref, **kwargs):

        self.magnitudes = {}



    def infillTrajectory(self, meas1, meas2, time_data, lat, lon, ele, station_id=None, magnitudes=None):

        self.magnitudes[station_id] = magnitudes



    def run(self):

        return self



def testNoMagnitudesArePassedWhenAllAreMissing(monkeypatch):
    """ Check that a site whose picks all lack photometry is passed to the solver without magnitudes, and a
        site with some photometry with its magnitudes.
    """

    points = _straightTrack()

    site_lines = [_siteLines('1', _picks([0.02, 0.04, 0.06], lsp="nan"), points), \
        _siteLines('2', _picks([0.02, 0.04, 0.06], lsp="0.000"), points), \
        _siteLines('3', _picks([0.02, 0.04]) + _picks([0.06], lsp="nan"), points)]

    met = _loadSynthetic(MIRFIT_HEADER, site_lines, photom_dict={'1': 16.0, '2': 16.0, '3': 16.0})

    monkeypatch.setattr(wmpl.Formats.Met, 'Trajectory', _RecordingTrajectory)

    traj = solveTrajectoryMet(met)

    assert traj.magnitudes['1'] is None
    assert traj.magnitudes['2'] is None
    assert np.allclose(traj.magnitudes['3'], [17.0, 17.0, np.nan], equal_nan=True)



def testGeorgeFileIsRead():
    """ Check that a file with the header word george is read like a mirfit file. """

    points = _straightTrack()

    site_lines = [_siteLines('1', _skyPicks([0.05, 0.1, 0.15], GEORGE_HEADER), points), \
        _siteLines('2', _picks([0.05, 0.1]), points)]

    met = _loadSynthetic(GEORGE_HEADER, site_lines)

    assert met.mirfit
    assert met.sites == ['1', '2']
    assert len(met.picks_objs['1']) == 3
    assert len(met.picks_objs['2']) == 2



def testGeorgeEraAIsRefused():
    """ Check that a george file raises an error if its picks are in the frame of the first builds (era A),
        in which the directions in the file are more than a degree from the computed ones.
    """

    points = _straightTrack()

    site_lines = [_siteLines('1', _skyPicks([0.05, 0.1], GEORGE_HEADER, offset=1.1), points), \
        _siteLines('2', _picks([0.05, 0.1]), points)]

    with pytest.raises(ValueError, match="era A"):
        _loadSynthetic(GEORGE_HEADER, site_lines)



@pytest.mark.parametrize('extra_line, extra', [("", " rx 1.000000 ry 1.000000"), ("milig; site 1", "")])
def testGeorgeEraALinesAreRefused(extra_line, extra):
    """ Check that a george file with METAL-style meteor marks, which have an rx key, or with a milig line
        without a space before the semicolon raises an error.
    """

    site_lines = [_siteLines('1', _picks([0.05, 0.1], extra=extra), _straightTrack()) + [extra_line], \
        _siteLines('2', _picks([0.05, 0.1]), _straightTrack())]

    with pytest.raises(ValueError, match="era A"):
        _loadSynthetic(GEORGE_HEADER, site_lines)
