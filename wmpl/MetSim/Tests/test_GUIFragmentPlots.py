""" Tests of the plots of individual fragments in the MetSim GUI.

The tests check that:
    - the motion and the mass kept for every fragmentation entry are those of its leading fragment,
    - the lengths and speeds of the fragments are in the same frame as those of the main fragment,
    - the fragments have different styles, and the grains and the dust the color of their parent,
    - the lines and the labels are drawn without changing the limits of the plot,
    - the luminous efficiency is plotted for all light and for every entry.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_GUIFragmentPlots.py -v
"""

from __future__ import print_function, division, absolute_import

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FRAGMENT_COLORS, FRAGMENT_LINE_STYLES, FragmentationEntry, SimulationResults, \
    fragmentPlotStyles, plotFragmentGrains, plotFragments, plotLuminousEfficiency
from wmpl.MetSim.Tests.test_MetSimFragmentationParent import fragmentingConstants



def cascadeEntries():
    """ Make a group of fragments which releases a heavier fragment and turns into dust, and dust of the main
        fragment.

    Return:
        [list] Fragmentation entries.
    """

    return [
        FragmentationEntry("F", 60000.0, 2, 30.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("D", 55000.0, None, 10.0, None, None, None, 1e-5, 1e-4, None),
        FragmentationEntry("F", 50000.0, 1, 40.0, None, None, None, None, None, None, parent="G"),
        FragmentationEntry("D", 46000.0, None, 100.0, None, None, None, 1e-5, 1e-4, None, parent="G")]



def simulateCascade(v_rotation=0.0):
    """ Simulate the cascade with the individual light curves.

    Keyword arguments:
        v_rotation: [float] Speed of the Earth's rotation along the path (m/s). 0 by default.

    Return:
        [SimulationResults object] Results of the simulation.
    """

    const = fragmentingConstants(cascadeEntries())
    const.fragmentation_show_individual_lcs = True
    const.v_rotation = v_rotation

    return SimulationResults(const, *MetSimErosion.runSimulation(const))



def testMotionOfTheLeadingFragment():
    """ Check the motion and the mass kept for the entries against the fragments they made. """

    sr = simulateCascade()
    group, _, child, _ = sr.const.fragmentation_entries

    for frag_entry in (group, child):

        # All outputs are given at the same times
        n_data = len(frag_entry.main_time_data)
        assert n_data > 10
        for data in (frag_entry.main_motion_time_data, frag_entry.main_length_data, \
            frag_entry.main_frag_height_data, frag_entry.main_vel_data, frag_entry.main_mass_data, \
            frag_entry.main_abs_mag):
            assert len(data) == n_data

        # The fragments move forward, go down, and lose mass
        assert np.all(np.diff(frag_entry.main_length_data) > 0)
        assert np.all(np.diff(frag_entry.main_frag_height_data) < 0)
        assert np.all(np.diff(frag_entry.main_mass_data) < 0)

        # The speed is the change of the length with time
        speed = np.diff(frag_entry.main_length_data)/np.diff(frag_entry.main_motion_time_data)
        assert np.allclose(speed, (frag_entry.main_vel_data[1:] + frag_entry.main_vel_data[:-1])/2, rtol=1e-3)

    # The fragments of the group end within a time step
    assert np.all(group.main_motion_time_data[:-1] == group.main_time_data[:-1])
    assert group.main_time_data[-2] < group.main_motion_time_data[-1] < group.main_time_data[-1]

    # The mass is that of one fragment, not of the group
    assert np.isclose(group.main_mass_data[0], group.mass/2, rtol=1e-2)

    # Each fragment of the group released one lighter fragment, which is slowed down more
    assert len(child.fragments) == 2
    assert child.main_mass_data[0] < group.main_mass_data[-1]
    index = np.searchsorted(child.main_time_data, group.main_time_data[-2])
    assert child.main_time_data[index] == group.main_time_data[-2]
    assert child.main_length_data[index] < group.main_length_data[-2]



def testFragmentsAreInTheFrameOfTheMainFragment():
    """ Check that the Earth's rotation along the path is added to the lengths and speeds of the fragments as
        it is added to those of the main fragment.
    """

    v_rotation = 250.0
    ground = simulateCascade()
    inertial = simulateCascade(v_rotation=v_rotation)

    assert np.allclose(inertial.main_vel_arr - ground.main_vel_arr, v_rotation)

    for frag_ground, frag_inertial in zip(ground.const.fragmentation_entries[::2], \
        inertial.const.fragmentation_entries[::2]):

        assert np.allclose(frag_inertial.main_vel_data - frag_ground.main_vel_data, v_rotation)
        assert np.allclose(frag_inertial.main_length_data - frag_ground.main_length_data, \
            v_rotation*frag_ground.main_motion_time_data)
        assert np.allclose(frag_inertial.main_mass_data, frag_ground.main_mass_data)



def testStylesOfTheFragments():
    """ Check the labels and the colors of the fragments, and that their dust has the same color. """

    styles = fragmentPlotStyles(cascadeEntries())

    # The name of the group, and the number of the F entry without a name
    assert [style[2] for style in styles] == ["G", None, "F2", None]

    assert styles[0][0] != styles[2][0]
    assert styles[1][0] is None
    assert styles[3][0] == styles[0][0]

    # The styles do not repeat until all colors were used with all line styles
    n_styles = len(FRAGMENT_COLORS)*len(FRAGMENT_LINE_STYLES)
    entries = [FragmentationEntry("F", 60000.0, 1, 1.0, None, None, None, None, None, None) \
        for _ in range(n_styles + 1)]
    styles = fragmentPlotStyles(entries)

    assert len(set([style[:2] for style in styles[:n_styles]])) == n_styles
    assert styles[n_styles][:2] == styles[0][:2]

    # A parent which does not exist
    assert fragmentPlotStyles([FragmentationEntry("D", 40000.0, None, 100.0, None, None, None, 1e-5, 1e-4, \
        None, parent="H")]) == [(None, None, None)]



def testLinesAndLabelsOfTheFragments():
    """ Check the lines and the labels in a plot whose limits cut the lines, and an entry without data. """

    sr = simulateCascade()
    entries = sr.const.fragmentation_entries

    fig, ax = plt.subplots()
    ax.set_xlim([-2.0, -16.0])
    ax.set_ylim([42.0, 90.0])

    plotFragments(ax, entries, \
        lambda frag_entry: (frag_entry.main_abs_mag, frag_entry.main_height_data/1000))
    plotFragmentGrains(ax, entries, \
        lambda frag_entry: (frag_entry.grains_abs_mag, frag_entry.grains_height_data/1000))

    assert len(ax.get_lines()) == 4
    assert ax.get_xlim() == (-2.0, -16.0)
    assert ax.get_ylim() == (42.0, 90.0)

    # The labels are inside of the plot
    assert [text.get_text() for text in ax.texts] == ["G", "F2"]
    for text in ax.texts:
        assert -16.0 < text.get_position()[0] < -2.0
        assert 42.0 < text.get_position()[1] < 90.0

    # The dust of the main fragment is red and the dust of the group has its color
    assert ax.get_lines()[2].get_color() == 'red'
    assert ax.get_lines()[3].get_color() == ax.get_lines()[0].get_color()

    # Entries which were not applied or were run without the individual light curves are not plotted
    ax.clear()
    plotFragments(ax, cascadeEntries(), lambda frag_entry: (frag_entry.main_abs_mag, []))
    plotFragmentGrains(ax, cascadeEntries(), lambda frag_entry: (frag_entry.grains_abs_mag, []))
    assert len(ax.get_lines()) == 0

    plt.close(fig)



def testLuminousEfficiencyPlot():
    """ Check the lines of the luminous efficiency, in percent, with a constant efficiency. """

    const = fragmentingConstants(cascadeEntries())
    const.fragmentation_show_individual_lcs = True
    const.lum_eff_type = 0
    const.lum_eff = 0.7
    sr = SimulationResults(const, *MetSimErosion.runSimulation(const))

    fig, ax = plt.subplots()
    plotLuminousEfficiency(ax, sr, 42.0, 90.0)

    # The lines of all light and the main fragment, and two groups of fragments and two of dust
    assert len(ax.get_lines()) == 6
    assert ax.get_ylim() == (42.0, 90.0)

    # The efficiency is the same for everything which gives light
    for line in ax.get_lines():
        tau = np.array(line.get_xdata(), dtype=np.float64)
        assert np.any(np.isfinite(tau)) and np.allclose(tau[np.isfinite(tau)], 0.7)

    plt.close(fig)
