""" Markers which skip the tests that need optional modules when the modules cannot be imported. """

from __future__ import print_function, division, absolute_import

import importlib
import warnings

import pytest



def missingModuleReason(*module_names):
    """ Try to import the given modules and return why the first missing one cannot be imported.

    Arguments:
        module_names: [str] Names of the modules, e.g. 'astropy.time'.

    Return:
        [str] The reason the module cannot be imported, None if all modules were imported.
    """

    for module_name in module_names:

        try:

            # Silence the "pkg_resources is deprecated" warning emitted while importing reboundx
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="pkg_resources is deprecated")
                importlib.import_module(module_name)

        # OSError covers a reboundx library compiled against a different REBOUND version
        except (ImportError, OSError) as e:
            return "{:s} cannot be imported: {:s}".format(module_name, str(e))

    return None



def requiresModules(*module_names):
    """ Make a marker which skips a test if any of the given modules cannot be imported.

    Arguments:
        module_names: [str] Names of the modules the test needs.

    Return:
        [MarkDecorator] The pytest skipif marker.
    """

    reason = missingModuleReason(*module_names)

    return pytest.mark.skipif(reason is not None, reason=str(reason))



# REBOUND and REBOUNDx, needed by the geocentric solver and the REBOUND orbit propagation, which have no
#   wheels for some platforms (e.g. Linux aarch64)
requires_rebound = requiresModules('rebound', 'reboundx')

# ERFA (pyerfa), used as an independent reference for the IAU transformations
requires_erfa = requiresModules('erfa')

# Astropy time and tables, which need ERFA
requires_astropy = requiresModules('astropy.time', 'astropy.table')
