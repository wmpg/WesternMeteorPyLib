""" Tests of the fragmentation entries which fragment again the fragments made by other entries, and of the
    drag coefficient given in the entries.

The tests check that:
    - an entry with a parent is applied once to each fragment made by the entry of that name,
    - the mass of an entry with a parent is a percentage of the mass of each of these fragments,
    - the main fragment does not take the entries with a parent,
    - the drag coefficient of an F, EF, D or M entry is given to the fragments it makes or changes,
    - the name and the parent are kept in the fragmentation file, in the runs of the GUI and in the saved
      constants, and a parent without its entry is reported,
    - the loop over the fragments gives the same results as the reference with these entries,
    - the example of the Kosice fall gives the published fragmentation.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimFragmentationParent.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import tempfile
import types

import numpy as np

import wmpl.MetSim.MetSimErosion as MetSimErosion
from wmpl.MetSim.GUI import FragmentationContainer, FragmentationEntry, SimulationResults, loadConstants, \
    saveConstants
from wmpl.MetSim.Tests.test_MetSimLoopReference import assertSameAsReference, baseConstants, tableConstants


# Example of the Kosice fall (2010-02-28)
KOSICE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", \
    "20100228_222447_Kosice")



def fragmentingConstants(entries):
    """ Make the constants of a 100 kg meteoroid at 15 km/s which only fragments by the given entries.

    Arguments:
        entries: [list] Fragmentation entries.

    Return:
        const: [Constants object] Constants of the meteoroid.
    """

    const = MetSimErosion.Constants()
    const.erosion_on = False
    const.disruption_on = False
    const.fragmentation_on = True
    const.m_init = 100.0
    const.v_init = 15000.0
    const.rho = 3400.0
    const.sigma = 0.005e-6
    const.h_init = 100000.0
    const.h_kill = 30000.0
    const.zenith_angle = np.radians(30.0)
    const.fragmentation_entries = entries

    return const



def runAndTrackEntries(const):
    """ Run the simulation and track every application of the entries which made new fragments.

    Arguments:
        const: [Constants object] Constants of the meteoroid.

    Return:
        (frag_main, results_list, applied):
            - frag_main: [object] Main fragment at the end.
            - results_list: [list] Results of every time step.
            - applied: [list] The fragment the entries were applied to, its height, its mass before and
                after the entries, the fragments the entries made and their masses then, for every
                application.
    """

    applied = []
    apply_entries = MetSimErosion.applyFragmentationEntries

    def applyFragmentationEntries(const, frag, fragments, frag_children_all, dyn_press):

        mass_before = frag.m
        n_children = len(frag_children_all)

        apply_entries(const, frag, fragments, frag_children_all, dyn_press)

        # Keep the applications which made new fragments, with the masses of the new fragments then
        if len(frag_children_all) > n_children:
            children = frag_children_all[n_children:]
            applied.append((frag, frag.h, mass_before, frag.m, children, \
                [child.m*child.n_grains for child in children]))

    MetSimErosion.applyFragmentationEntries = applyFragmentationEntries

    try:
        frag_main, results_list, _ = MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.applyFragmentationEntries = apply_entries


    return frag_main, results_list, applied



def testEntryIsAppliedToEveryFragmentOfTheParent():
    """ Check that an entry with a parent splits each fragment of the parent once, by its own mass. """

    entries = [
        FragmentationEntry("F", 60000.0, 3, 30.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("F", 45000.0, 2, 50.0, None, None, None, None, None, None, parent="G")]

    const = fragmentingConstants(entries)
    _, _, applied = runAndTrackEntries(const)

    # Take the applications to the fragments other than the main one
    applied = [entry for entry in applied if not entry[0].main]

    # Each of the three fragments was split once, below the height of the entry
    assert len(applied) == 3
    assert len(set([id(frag) for frag, _, _, _, _, _ in applied])) == 3

    for frag, ht, mass_before, mass_after, children, children_mass in applied:

        assert 44000.0 < ht < 45000.0

        # Half of the mass of the fragment went into two new fragments
        assert np.isclose(mass_after, 0.5*mass_before, rtol=1e-12, atol=0)
        assert len(children) == 2
        assert np.allclose(children_mass, 0.25*mass_before, rtol=1e-12, atol=0)

    assert const.fragmentation_entries[1].done
    assert len(const.fragmentation_entries[1].fragments) == 6



def testDustOfAParentDestroysItsFragments():
    """ Check that an eroding fragment and the dust of all the rest take the whole mass of each fragment. """

    entries = [
        FragmentationEntry("F", 60000.0, 2, 20.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("EF", 45000.0, 1, 80.0, None, None, 0.3e-6, 1e-4, 1e-2, None, parent="G"),
        FragmentationEntry("D", 45000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None, parent="G")]

    const = fragmentingConstants(entries)
    _, _, applied = runAndTrackEntries(const)

    applied = [entry for entry in applied if not entry[0].main]
    assert len(applied) == 2

    # The eroding fragment and the dust took the whole mass of each fragment, but for less than a grain
    for frag, _, mass_before, mass_after, children, children_mass in applied:

        assert mass_after == 0
        assert len([child for child in children if not child.grain]) == 1
        assert np.isclose(children_mass[0], 0.8*mass_before, rtol=1e-12, atol=0)
        assert 0 <= mass_before - sum(children_mass) < 1e-5

    # The fragments of the parent stopped
    assert not any([frag.active for frag in const.fragmentation_entries[0].fragments])



def testMainFragmentDoesNotTakeTheEntriesOfAParent():
    """ Check that the entries with a parent do not change the main fragment. """

    def mainFragmentPath(entries):
        _, results_list, _ = runAndTrackEntries(fragmentingConstants(entries))

        # Time, mass, height and speed of the main fragment
        return [(row[0], row[16], row[17], row[19]) for row in results_list]

    entries = [FragmentationEntry("F", 60000.0, 3, 30.0, None, None, None, None, None, None, name="G")]
    entries_parent = entries + [ \
        FragmentationEntry("D", 50000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None, parent="G")]

    # Compare to the accuracy of the integration, as the entry splits a time step
    assert np.allclose(mainFragmentPath(entries_parent), mainFragmentPath(entries), rtol=1e-6)



def testEntriesGiveTheDragCoefficient():
    """ Check that the drag coefficient of the entries is given to the fragments they make or change. """

    entries = [
        FragmentationEntry("M", 70000.0, None, None, None, 0.8, None, None, None, None),
        FragmentationEntry("F", 60000.0, 1, 30.0, None, 0.5, None, None, None, None),
        FragmentationEntry("EF", 60000.0, 1, 30.0, None, 0.6, 0.3e-6, 1e-4, 1e-2, None),
        FragmentationEntry("D", 60000.0, None, 10.0, None, 0.7, None, 1e-5, 1e-5, None)]

    const = fragmentingConstants(entries)
    frag_main, _, applied = runAndTrackEntries(const)

    def shapeDensityCoeff(frag):
        return frag.gamma*const.shape_factor*frag.rho**(-2/3.0)

    # The main fragment took the drag coefficient of the M entry
    assert frag_main.gamma == 0.8
    assert np.isclose(frag_main.K, shapeDensityCoeff(frag_main), rtol=1e-12, atol=0)

    # The fragments and the dust took the drag coefficients of their entries
    assert len(applied) == 1
    _, _, _, _, children, _ = applied[0]

    fragments = [child for child in children if not child.grain]
    grains = [child for child in children if child.grain]

    assert [frag.gamma for frag in fragments] == [0.5, 0.6]
    assert len(grains) > 0
    assert all([grain.gamma == 0.7 for grain in grains])

    for frag in fragments + grains:
        assert np.isclose(frag.K, shapeDensityCoeff(frag), rtol=1e-12, atol=0)



def testNameAndParentInTheFragmentationFile():
    """ Check that the fragmentation file keeps the name and the parent, and reads the lines without them. """

    gui = types.SimpleNamespace(const=MetSimErosion.Constants(), simulation_results=None)
    container = FragmentationContainer(gui, None)

    container.fragmentation_entries = [
        FragmentationEntry("F", 60000.0, 3, 30.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("D", 45000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None, parent="G")]

    container.loadFromString(container.toString())

    assert [(entry.frag_type, entry.name, entry.parent) for entry in container.fragmentation_entries] \
        == [("F", "G", None), ("D", None, "G")]

    # Read a line without the name and the parent
    container.loadFromString("    F,      60.000,      3,   30.000,               ,      ,              , " \
        + "         ,          ,       # \n")

    assert len(container.fragmentation_entries) == 1
    assert container.fragmentation_entries[0].height == 60000.0
    assert container.fragmentation_entries[0].name is None
    assert container.fragmentation_entries[0].parent is None



def testColumnsAreOnlyWrittenIfUsed(tmp_path):
    """ Check that a file without names and parents is written with the 10 inputs which older versions of WMPL
        read, that all lines have both columns as soon as one entry uses them, and that the parent can be left
        out of a line which only has a name.
    """

    def writtenLines(entries):
        """ Write the entries to a file and return the inputs of its lines and the header of the table. """

        gui = types.SimpleNamespace(const=fragmentingConstants([]), simulation_results=None)
        container = FragmentationContainer(gui, str(tmp_path/'fragmentation.txt'))
        container.fragmentation_entries = entries
        container.writeFragmentationFile()

        with open(container.fragmentation_file_path) as f:
            lines = f.read().splitlines()

        inputs = [line.replace("# INIT", "INIT").split("#")[0].split(",") for line in lines \
            if not line.startswith("#")]
        header = [line for line in lines if line.startswith("# Type, ")]

        return inputs, header[0], container

    # Without names and parents
    entries = [
        FragmentationEntry("F", 60000.0, 2, 20.0, None, 0.8, None, None, None, None),
        FragmentationEntry("D", 45000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None)]
    inputs, header, container = writtenLines(entries)

    assert all([len(line) == 10 for line in inputs])
    assert "Parent #" not in header

    container.loadFragmentationFile()
    assert len(container.fragmentation_entries) == 2

    # One entry with a name
    entries[0].name = "G"
    inputs, header, container = writtenLines(entries)

    assert all([len(line) == 12 for line in inputs])
    assert "Parent #" in header

    # A line with the name and without the parent
    container.loadFromString("F, 60.0, 3, 30.0, , , , , , , G\n")
    assert container.fragmentation_entries[0].name == "G"
    assert container.fragmentation_entries[0].parent is None



def testNameAndParentInTheRunsOfTheGUI(tmp_path, capsys):
    """ Check that a run of the GUI (load the file, sort it by height, run, write the outputs, load it again)
        keeps the names, the parents and the order of the entries at the same height, and that an entry whose
        parent no F or EF entry has as its name is reported.
    """

    gui = types.SimpleNamespace(const=fragmentingConstants([]), simulation_results=None)
    container = FragmentationContainer(gui, str(tmp_path/'fragmentation.txt'))
    container.fragmentation_entries = [
        FragmentationEntry("EF", 45000.0, 1, 80.0, None, None, 0.3e-6, 1e-4, 1e-2, None, parent="G"),
        FragmentationEntry("D", 45000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None, parent="G"),
        FragmentationEntry("F", 60000.0, 2, 20.0, None, None, None, None, None, None, name="G")]
    container.writeFragmentationFile()

    # As in GUI.runSimulationGUI
    container.loadFragmentationFile()
    container.sortByHeight()
    container.resetAll()
    frag_main, results_list, wake_results = MetSimErosion.runSimulation(gui.const)
    gui.simulation_results = SimulationResults(gui.const, frag_main, results_list, wake_results)
    container.writeFragmentationFile()

    assert all([frag_entry.done for frag_entry in gui.const.fragmentation_entries])

    container.loadFragmentationFile()
    assert [(entry.frag_type, entry.name, entry.parent) for entry in container.fragmentation_entries] \
        == [("F", "G", None), ("EF", None, "G"), ("D", None, "G")]

    # A parent without its entry
    capsys.readouterr()
    container.loadFromString("    D,      45.000,       ,  100.000,               ,      ,              , " \
        + "1.00e-05,  1.00e-05,  2.00,       ,      H # \n")
    assert "No F or EF entry has the name H" in capsys.readouterr().out



def testMEntryStartsTheErosionOfItsParent():
    """ Check that an M entry with an erosion coefficient erodes the single-body fragments of the parent, and
        that the main fragment does not erode.
    """

    const = fragmentingConstants([
        FragmentationEntry("F", 60000.0, 2, 50.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("M", 50000.0, None, None, None, None, 0.5e-6, 1e-5, 1e-4, 2.0, parent="G")])

    # Keep the fragments of the parent and count the fragments which erode
    parents = []
    eroding = []
    apply_entries = MetSimErosion.applyFragmentationEntries
    erode_into_grains = MetSimErosion.erodeIntoGrains

    def applyFragmentationEntries(const, frag, *args):
        apply_entries(const, frag, *args)
        if (not frag.main) and (id(frag) not in [id(parent) for parent in parents]):
            parents.append(frag)

    def erodeIntoGrains(const, frag, *args):
        eroding.append(frag)
        return erode_into_grains(const, frag, *args)

    MetSimErosion.applyFragmentationEntries = applyFragmentationEntries
    MetSimErosion.erodeIntoGrains = erodeIntoGrains

    try:
        MetSimErosion.runSimulation(const)

    finally:
        MetSimErosion.applyFragmentationEntries = apply_entries
        MetSimErosion.erodeIntoGrains = erode_into_grains

    # Only the two fragments of the parent erode
    assert len(parents) == 2
    assert set([id(frag) for frag in eroding]) == set([id(frag) for frag in parents])



def testUpwardEntryOfAParentIsAppliedOnlyGoingUp():
    """ Check that an upward entry with a parent is applied only when the fragment itself is going up, and not
        when it is still going down above the lowest height of the main fragment.
    """

    const = fragmentingConstants([
        FragmentationEntry("F", 90000.0, 1, 10.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("F", 70000.0, 1, 50.0, None, None, None, None, None, None, upward_only=True, \
            parent="G")])

    for i, frag_entry in enumerate(const.fragmentation_entries):
        frag_entry.id = i

    # The main fragment is already going up
    const.main_bottom_ht = 60000.0

    # A fragment of the parent entry
    frag = MetSimErosion.Fragment()
    frag.init(const, 1.0, const.rho, const.v_init, const.sigma, const.gamma, const.zenith_angle, 2.0, 1e-5, \
        1e-4)
    frag.complex_id = 0

    # Move the fragment down and then up, and take the heights at which the entry was applied
    applied = []
    for ht in [80000.0, 75000.0, 65000.0, 68000.0, 71000.0, 74000.0]:
        frag.h = ht
        frag_children_all = []
        MetSimErosion.applyFragmentationEntries(const, frag, [frag], frag_children_all, 0.0)
        applied += [ht]*len(frag_children_all)

    assert applied == [71000.0]



def testAEntryCannotHaveAParent(capsys):
    """ Check that an A entry with a parent does not change the main fragment, and that it is skipped when it
        is read from the fragmentation file.
    """

    const = fragmentingConstants([
        FragmentationEntry("F", 60000.0, 2, 50.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("A", 50000.0, None, None, 0.1e-6, None, None, None, None, None, parent="G")])

    frag_main, _, _ = MetSimErosion.runSimulation(const)

    assert frag_main.sigma == const.sigma
    assert not const.fragmentation_entries[1].done

    # The fragmentation file
    container = FragmentationContainer(types.SimpleNamespace(const=const, simulation_results=None), None)
    container.loadFromString("    A,      50.000,       ,         ,         0.1000,      ,              , " \
        + "         ,          ,      ,       ,      G # \n")
    assert len(container.fragmentation_entries) == 0
    assert "cannot have a parent" in capsys.readouterr().out



def testNameAndParentInTheSavedConstants():
    """ Check that the saved constants keep the name and the parent of the entries. """

    const = fragmentingConstants([
        FragmentationEntry("F", 60000.0, 3, 30.0, None, None, None, None, None, None, name="G"),
        FragmentationEntry("D", 45000.0, None, 100.0, None, None, None, 1e-5, 1e-5, None, parent="G")])

    MetSimErosion.runSimulation(const)

    dir_path = tempfile.mkdtemp()
    saveConstants(const, dir_path, 'const.json')
    const_loaded, _ = loadConstants(os.path.join(dir_path, 'const.json'))

    assert [(entry.name, entry.parent) for entry in const_loaded.fragmentation_entries] \
        == [("G", None), (None, "G")]



def testParentEntriesSameAsReference():
    """ Check the entries with a parent and with a drag coefficient against the reference loop. """

    const = tableConstants(baseConstants(m_init=1e-3, v_init=30000.0, h_kill=88000.0))
    const.fragmentation_on = True
    const.fragmentation_entries = [
        FragmentationEntry("F", 97000.0, 2, 30.0, None, 0.8, None, None, None, None, name="G"),
        FragmentationEntry("EF", 93000.0, 1, 40.0, None, None, 0.3e-6, 1e-10, 5e-10, None, parent="G"),
        FragmentationEntry("D", 93000.0, None, 100.0, None, None, None, 1e-10, 5e-10, None, parent="G")]

    const_ref, _, _ = assertSameAsReference(const)

    assert all([entry.done for entry in const_ref.fragmentation_entries])
    assert len(const_ref.fragmentation_entries[1].fragments) == 2



def testKosiceExample():
    """ Check that the entries read from the fragmentation file of the Kosice example break at the pressures and
        the masses of Table 5 in Borovicka et al. (2013), and leave the same largest fragments.
    """

    const, const_json = loadConstants(os.path.join(KOSICE_DIR, "20100228_222447_sim_fit.json"))

    # The speed is relative to the ground, so the GUI does not convert it
    assert 'v_rotation' in const_json

    # Take the entries only from the text file
    const.fragmentation_entries = []
    gui = types.SimpleNamespace(const=const, simulation_results=None)
    container = FragmentationContainer(gui, os.path.join(KOSICE_DIR, "metsim_fragmentation.txt"))
    container.loadFragmentationFile()
    assert len(const.fragmentation_entries) == 29

    frag_main, _, _ = MetSimErosion.runSimulation(const)

    # Height (km), dynamic pressure (MPa) and mass of the parent (kg) in Table 5
    table = [(56.8, 0.09, 3496.0), (55.0, 0.11, 3344.0), (38.7, 0.97, 2009.0), (36.6, 1.13, 4.5), \
        (34.8, 1.47, 9.0), (33.7, 1.70, 8.9), (29.3, 3.6, 91.7), (27.6, 4.0, 43.0), (24.2, 5.6, 26.1), \
        (23.6, 4.4, 14.6), (21.6, 5.9, 18.1)]

    # The first entry at every height has the whole mass of the parent
    for height, dyn_pressure, parent_mass in table:
        entry = [entry for entry in const.fragmentation_entries if np.isclose(entry.height, 1000*height)][0]
        assert np.isclose(entry.dyn_pressure/1e6, dyn_pressure, rtol=0.06)
        assert np.isclose(entry.parent_mass, parent_mass, rtol=0.02)

    # Compare the masses of the three largest fragments
    final_masses = {entry.name: entry.final_mass for entry in const.fragmentation_entries}
    assert np.isclose(frag_main.m, 6.5, rtol=0.02)
    assert np.isclose(final_masses["A12"], 2.0, rtol=0.05)
    assert np.isclose(final_masses["1121"], 0.34, rtol=0.02)



if __name__ == "__main__":

    testEntryIsAppliedToEveryFragmentOfTheParent()
    testDustOfAParentDestroysItsFragments()
    testMainFragmentDoesNotTakeTheEntriesOfAParent()
    testEntriesGiveTheDragCoefficient()
    testNameAndParentInTheFragmentationFile()
    testMEntryStartsTheErosionOfItsParent()
    testUpwardEntryOfAParentIsAppliedOnlyGoingUp()
    testNameAndParentInTheSavedConstants()
    testParentEntriesSameAsReference()
    testKosiceExample()

    print("All tests passed")
