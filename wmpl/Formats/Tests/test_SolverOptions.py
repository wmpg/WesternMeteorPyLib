""" Tests of the command line options shared by the trajectory solver front ends (addSolverOptions).

Run with pytest:
    python -m pytest wmpl/Formats/Tests/test_SolverOptions.py -v
"""

from __future__ import print_function, division, absolute_import

import argparse

import pytest

from wmpl.Formats.GenericFunctions import addSolverOptions


@pytest.mark.parametrize('skip_velpart', [False, True])
def test_imageFormatIsAString(skip_velpart):
    """ The image format is used to build the plot file names, e.g. file_name + '.' + plot_file_type, so it
        has to be a string whether it is given or left at its default. A one-element list from nargs=1 made
        the Monte Carlo solver fail at its first plot, before the report was saved.
    """

    arg_parser = addSolverOptions(argparse.ArgumentParser(), skip_velpart=skip_velpart)

    assert arg_parser.parse_args([]).imgformat == 'png'
    assert arg_parser.parse_args(['-i', 'pdf']).imgformat == 'pdf'
    assert arg_parser.parse_args(['--imgformat', 'eps']).imgformat == 'eps'
