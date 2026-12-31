""" Install the compiler of the Cython modules, and import the modules of wmpl when they are first used. """

from __future__ import print_function, division, absolute_import

import functools
import importlib
import pkgutil

# Install pyximport before any submodule does, so the Cython modules are compiled in the build directory of
#   this copy of wmpl (see wmpl.Utils.CythonBuild), not in one shared with other copies
try:
    from wmpl.Utils.CythonBuild import installPyximport
    installPyximport()
except ImportError:
    pass



def importOnUse(package_name, name):
    """ Import a module when it is first used as an attribute of its package, e.g. wmpl.Utils.Physics after
        only "import wmpl". Python calls this for the attributes which a package does not have.

    Arguments:
        package_name: [str] Full name of the package, e.g. "wmpl.Utils".
        name: [str] Name of the attribute.

    Return:
        [module] The imported module.
    """

    module_name = package_name + '.' + name
    try:
        return importlib.import_module(module_name)

    except ModuleNotFoundError as e:

        # A module which exists but needs a package which is not installed reports that package
        if e.name != module_name:
            raise

    raise AttributeError("module '{:s}' has no attribute '{:s}'".format(package_name, name))



__getattr__ = functools.partial(importOnUse, __name__)

# Import only the packages, whose modules are imported when they are used. This way a module which needs a
#   package which is not installed, e.g. PyQt5, does not stop the others
__all__ = [module_info.name for module_info in pkgutil.iter_modules(__path__) if module_info.ispkg]
for name in __all__:
    package = importlib.import_module(__name__ + '.' + name)
    package.__getattr__ = functools.partial(importOnUse, package.__name__)
