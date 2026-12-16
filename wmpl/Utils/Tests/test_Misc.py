""" Tests of the miscellaneous helpers.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_Misc.py -v
"""

from __future__ import print_function, division, absolute_import

from wmpl.Utils.Misc import valueText



def testValueTextOfAValueAndOfNone():
    """ A value is given in its format, and a missing value as "None". """

    assert valueText(1.23456, "{:.2f}") == "1.23"
    assert valueText(None, "{:.2f}") == "None"
    assert valueText(0.0, "{:.1f}") == "0.0"
