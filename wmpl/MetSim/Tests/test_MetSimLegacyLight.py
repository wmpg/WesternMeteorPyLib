""" Tests of the light in the MetSim model of Campbell-Brown and Koschny (2004), MetSim.py.

The light comes from the kinetic energy which the meteoroid loses to the air, by ablation and by deceleration.
Gravity and the turn of the local vertical take no kinetic energy from it, so without the atmosphere the
meteoroid must give no light.

Run with pytest:
    python -m pytest wmpl/MetSim/Tests/test_MetSimLegacyLight.py -v
"""

from __future__ import print_function, division, absolute_import

import os

import numpy as np
import pytest

import wmpl.MetSim.MetSim as MetSim



@pytest.mark.parametrize('m_init', [None, 1e-2])
def testNoLightWithoutAtmosphere(m_init):
    """ Check that the example meteoroid of the module, and a 10 g one, give no light without the atmosphere.
    """

    input_file = os.path.join(os.path.dirname(MetSim.__file__), 'Metsim0001_input.txt')
    met, consts = MetSim.loadInputs(input_file)

    # Take the mass of the example if none is given
    if m_init is not None:
        met.m_init = m_init

    frag_list, _ = MetSim.runSimulation(met, consts, no_atmosphere_end_ht=60000)
    results = np.array(frag_list[0].results_list)
    ht_data, lum_data = results[:, 1], results[:, 4]

    print("Mass {:.2e} kg, largest luminosity without the atmosphere down to {:.1f} km: {:.3e}".format( \
        met.m_init, ht_data[-1]/1000, np.max(np.abs(lum_data))))

    assert ht_data[-1] < 61000
    assert np.all(lum_data == 0)
