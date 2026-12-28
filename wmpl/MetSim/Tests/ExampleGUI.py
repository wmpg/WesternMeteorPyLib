""" The MetSim GUI opened with the example trajectory of the repository, shared by the tests of the GUI. """

from __future__ import print_function, division, absolute_import

import os
import shutil

import pytest
from PyQt5.QtWidgets import QApplication

from wmpl.MetSim.GUI import MetSimGUI, saveConstants
from wmpl.MetSim.MetSimErosion import Constants


# A solved trajectory shipped with the repository (2019-10-23)
EXAMPLE_PICKLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), \
    "Dynesty", "examples", "20191023_091225", "20191023_091225_trajectory.pickle")



@pytest.fixture(scope='module')
def qtApp():
    """ Make the Qt application which the GUI needs, without a display. """

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

    return QApplication.instance() or QApplication([])



def saveModel(dir_path, model_values):
    """ Save the given model to a constants file.

    Arguments:
        dir_path: [str] Directory of the file.
        model_values: [dict] Values of the constants, in the units of the model.

    Return:
        [str] Path to the file.
    """

    # Save the constants relative to the ground, so they are loaded unchanged
    const = Constants()
    const.v_rotation = 0.0
    for key in model_values:
        setattr(const, key, model_values[key])

    saveConstants(const, dir_path, "event_sim_fit.json")

    return os.path.join(dir_path, "event_sim_fit.json")



def openGUI(dir_path, const_json_file=None):
    """ Open the example trajectory in the GUI.

    Arguments:
        dir_path: [str] Directory to which the trajectory is copied.

    Keyword arguments:
        const_json_file: [str] Path to the constants file with which the GUI is started. None by default.

    Return:
        gui: [MetSimGUI object] The GUI.
    """

    traj_path = os.path.join(dir_path, "event_trajectory.pickle")
    shutil.copy(EXAMPLE_PICKLE, traj_path)

    return MetSimGUI(traj_path, const_json_file=const_json_file)
