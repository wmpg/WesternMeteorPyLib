""" Tests of the automatic choice of the drag-coupled solver (drag_fit_timing='auto'), used by the GMN
    correlator: the drag fit is used only for meteors with an unobserved gap, a shallow entry angle, or a long
    duration together with a deep end, and the legacy solver for all others.

Run with pytest:
    python -m pytest wmpl/Trajectory/Tests/test_DragFitAuto.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np

import matplotlib
matplotlib.use('Agg')

from wmpl.Trajectory.Trajectory import DRAG_AUTO_MAX_ENTRY_ANGLE
from wmpl.Trajectory.Tests.SyntheticTrajectory import STRAIGHT_V_INIT, observeStraightMeteor


# Duration of a short meteor which ends high (s), about 66 km at the default elevation
SHORT_DURATION = 0.8

# Duration of a long meteor which ends deep (s), about 24 km at the default elevation
LONG_DURATION = 2.5



def testOptionValues():
    """ The 'auto' option sets the automatic choice, True and False keep a fixed choice. """

    traj, _, _ = observeStraightMeteor(drag_fit_timing='auto')
    assert traj.drag_fit_auto
    assert traj.drag_fit_timing is True

    for value in [True, False]:
        traj, _, _ = observeStraightMeteor(drag_fit_timing=value)
        assert not traj.drag_fit_auto
        assert traj.drag_fit_timing is value



def testShortSteepMeteorUsesLegacySolver():
    """ A short meteor at a steep angle which ends high is solved without the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')
    assert not traj.dragFitNeeded()

    traj.run()
    assert traj.drag_fit_timing is False
    assert getattr(traj, 'drag_timing_fit', None) is None
    assert abs(traj.v_init - STRAIGHT_V_INIT) < 500



def testLongDeepMeteorUsesDragFit():
    """ A meteor longer than 2 s which ends below 50 km is solved with the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=LONG_DURATION, drag_fit_timing='auto')
    assert traj.dragFitNeeded()

    traj.run()
    assert traj.drag_fit_timing is True
    assert getattr(traj, 'drag_timing_fit', None) is not None



def testLongHighMeteorUsesLegacySolver():
    """ A long meteor which ends above 50 km at a moderate angle does not need the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=LONG_DURATION, elevation=15.0, v_init=15000.0, \
        drag_fit_timing='auto')
    assert not traj.dragFitNeeded()



def testShallowMeteorUsesDragFit():
    """ A short meteor entering below the entry angle limit is solved with the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, elevation=DRAG_AUTO_MAX_ENTRY_ANGLE - 4.0, \
        drag_fit_timing='auto')
    assert traj.dragFitNeeded()

    # Just above the limit the legacy solver is used
    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, elevation=DRAG_AUTO_MAX_ENTRY_ANGLE + 4.0, \
        drag_fit_timing='auto')
    assert not traj.dragFitNeeded()



def testGapUsesDragFit():
    """ A short meteor with a part not observed by any station is solved with the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')

    # Ignore the middle of the meteor at all stations
    for obs in traj.observations:
        gap = (obs.time_data > 0.3) & (obs.time_data < 0.5)
        obs.ignore_list = np.where(gap, 1, obs.ignore_list)

    assert traj.dragFitNeeded()



def testShortGapIsIgnored():
    """ A gap of a few frames, short compared to the observed length, does not need the drag fit. """

    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')

    # Ignore about two frames in the middle of the meteor at all stations
    for obs in traj.observations:
        gap = (obs.time_data > 0.3) & (obs.time_data < 0.34)
        obs.ignore_list = np.where(gap, 1, obs.ignore_list)

    assert not traj.dragFitNeeded()



def testIgnoredStationIsNotUsed():
    """ The choice ignores the points of ignored stations. """

    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')

    # A gap at one station is covered by the other stations
    obs = traj.observations[0]
    gap = (obs.time_data > 0.3) & (obs.time_data < 0.5)
    obs.ignore_list = np.where(gap, 1, obs.ignore_list)
    assert not traj.dragFitNeeded()

    # With only one other station left, the meteor has no gap either
    traj.observations[1].ignore_station = True
    assert not traj.dragFitNeeded()



def testAdjoiningStationsWithoutOverlapUseDragFit():
    """ Short steep meteors observed in adjoining non-overlapping segments retain the drag fit even when
        the inter-station gap is below the significant-gap threshold.
    """

    # Two stations observing adjoining halves (0-0.38 s and 0.40-0.78 s) with only a tiny 20 ms gap
    traj, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')
    traj.observations[2].ignore_station = True
    traj.observations[0].ignore_list = np.where(traj.observations[0].time_data > 0.38, 1, 0)
    traj.observations[1].ignore_list = np.where(traj.observations[1].time_data < 0.40, 1, 0)

    assert traj.dragFitNeeded()

    traj.run()
    assert traj.drag_fit_timing is True
    assert getattr(traj, 'drag_timing_fit', None) is not None

    # Three stations where two overlap on the first half and the third sees only the trailing half
    traj3, _, _ = observeStraightMeteor(duration=SHORT_DURATION, drag_fit_timing='auto')
    traj3.observations[0].ignore_list = np.where(traj3.observations[0].time_data > 0.38, 1, 0)
    traj3.observations[1].ignore_list = np.where(traj3.observations[1].time_data > 0.38, 1, 0)
    traj3.observations[2].ignore_list = np.where(traj3.observations[2].time_data < 0.40, 1, 0)

    assert traj3.dragFitNeeded()
