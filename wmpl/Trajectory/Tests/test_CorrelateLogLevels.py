""" Tests of the log levels of the correlator: the details of every station pair and check are logged only
    in verbose mode, so the log of a busy night stays small.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_CorrelateLogLevels.py -v
"""

from __future__ import print_function, division, absolute_import

import logging

from wmpl.Trajectory.CorrelateEngine import TrajectoryConstraints, TrajectoryCorrelator



class StationPosition(object):
    def __init__(self, station_code, lat, lon):
        """ Position of a station, as much of a platepar as the station range check needs.

        Arguments:
            station_code: [str] Station code.
            lat: [float] Latitude (deg).
            lon: [float] Longitude (deg).
        """

        self.station_code = station_code
        self.lat = lat
        self.lon = lon



def rejectedPairMessages(caplog, level):
    """ Messages logged when a pair of stations too far apart is rejected.

    Arguments:
        caplog: [LogCaptureFixture] Pytest fixture.
        level: [int] Level of the correlator logger.

    Return:
        [list] Logged messages.
    """

    correlator = TrajectoryCorrelator(None, TrajectoryConstraints(), 0.4)
    caplog.clear()
    with caplog.at_level(level, logger="wmpl_logger"):
        accepted = correlator.stationRangeCheck(StationPosition("AA0001", 45.0, 10.0), \
            StationPosition("BB0001", 45.0, 40.0))

    assert not accepted

    return [record.getMessage() for record in caplog.records]



def testPairDetailsAreLoggedOnlyInVerboseMode(caplog):
    """ The rejection of a station pair is not in the normal log, but is in the verbose one. """

    assert not [message for message in rejectedPairMessages(caplog, logging.INFO) \
        if "Rejecting station combination" in message]
    assert [message for message in rejectedPairMessages(caplog, logging.DEBUG) \
        if "Rejecting station combination" in message]
