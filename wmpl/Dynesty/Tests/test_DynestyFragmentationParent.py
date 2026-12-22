""" Tests of the fragmentation entries with a name and a parent, and of the drag coefficient of the entries,
    in the extra prior files of the dynesty fits.

The tests check that:
    - the name, the parent and the gamma of the blocks of an extra prior file reach the fragmentation entries,
    - the entries are applied in the order of the file, also when some of their variables are sampled,
    - an entry whose parent no F or EF entry has as its name is refused.

Run with pytest:
    python -m pytest wmpl/Dynesty/Tests/test_DynestyFragmentationParent.py -v
"""

from __future__ import print_function, division, absolute_import

import numpy as np
import pytest

import wmpl.MetSim.MetSimErosion as MetSimErosion
import wmpl.Dynesty.DynestyMetSim as DynestyMetSim
from wmpl.Dynesty.Tests.test_DynestyMetSim import makeObs



EXTRAPRIOR = """- F
height, 60000, fix
number, 2, fix
mass_percent, 20, fix
sigma, 1e-8, fix
gamma, 0.8, fix
name, 12, fix
- EF
height, 45000, fix
number, 1, fix
mass_percent, 80, fix
erosion_coeff, 0.3e-6, fix
grain_mass_min, 1e-4, fix
grain_mass_max, 1e-2, fix
mass_index, 2, fix
parent, 12, fix
- D
height, 45000, fix
mass_percent, 100, fix
grain_mass_min, 1e-5, fix
grain_mass_max, 1e-5, fix
mass_index, 1.5, 2.5
gamma, 0.7, fix
parent, 12, fix
"""



def fragmentationEntries(text, tmp_path):
    """ Read an extra prior file and make the fragmentation entries of a sample, as constructConstants does:
        the sampled variables (at the middle of their range) first, then the fixed values.

    Arguments:
        text: [str] Content of the extra prior file.
        tmp_path: [Path] Folder for the file.

    Return:
        [list] Fragmentation entries.
    """

    obs = makeObs(m_init=1e-5, zenith_angle=0.5, absolute_magnitudes=np.array([2.0, 1.0, 0.0, 1.0, 2.0]))

    path = tmp_path/'tree.extraprior'
    path.write_text(text)
    bounds, flags_dict, fixed_values = DynestyMetSim.appendExtraPriorsToBounds(obs, [], {}, {}, str(path))

    var_frag_dic = {name: 0.5*(bound[0] + bound[1]) for name, bound in zip(flags_dict, bounds)}
    var_frag_dic.update(fixed_values)

    const = DynestyMetSim.addFragToConst(MetSimErosion.Constants(), var_frag_dic)

    return const.fragmentation_entries



def testNameParentAndGammaReachTheEntries(tmp_path):
    """ Check that the name, the parent and the gamma of the blocks are those of the entries, in the order of
        the file, although the D block has a sampled variable.
    """

    entries = fragmentationEntries(EXTRAPRIOR, tmp_path)

    assert [(entry.frag_type, entry.name, entry.parent, entry.gamma) for entry in entries] \
        == [("F", "12", None, 0.8), ("EF", None, "12", None), ("D", None, "12", 0.7)]
    assert entries[2].mass_index == 2.0



def testEntriesWithoutGammaKeepTheirDragCoefficient(tmp_path):
    """ Check that an entry without a gamma does not change the drag coefficient, as before. """

    text = EXTRAPRIOR.replace("gamma, 0.8, fix\n", "").replace("gamma, 0.7, fix\n", "")
    entries = fragmentationEntries(text, tmp_path)

    assert [entry.gamma for entry in entries] == [None, None, None]



def testParentWithoutItsEntryIsRefused(tmp_path):
    """ Check that an entry whose parent no F or EF entry has as its name is refused. """

    with pytest.raises(ValueError, match="No F or EF entry has the name 13"):
        fragmentationEntries(EXTRAPRIOR.replace("parent, 12, fix\n- D", "parent, 13, fix\n- D"), tmp_path)
