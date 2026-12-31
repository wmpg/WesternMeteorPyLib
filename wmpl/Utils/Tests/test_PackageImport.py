""" Tests that the modules of wmpl are imported when they are used, once and under their full names.

Run with pytest:
    python -m pytest wmpl/Utils/Tests/test_PackageImport.py -v
"""

from __future__ import print_function, division, absolute_import

import os
import pickle
import subprocess
import sys

from wmpl.Utils.Pickling import loadPickle


# Root of the repository which holds this copy of wmpl
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))



def runPython(code):
    """ Run code in a fresh process, from the root of the repository, so the copy of wmpl under test is
        imported.

    Arguments:
        code: [str] Python code.

    Return:
        [list] Lines which the code printed.
    """

    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=REPO_ROOT, \
        env=dict(os.environ, MPLBACKEND='Agg'))
    assert result.returncode == 0, result.stderr

    return result.stdout.strip().splitlines()



def testModulesAreImportedOnceUnderTheirFullNames():
    """ Check in a fresh process that after importing the correlator and MetSim, no module is also loaded
        without the wmpl prefix, and that a module reached through the package attributes is the one in
        sys.modules.
    """

    # List the modules loaded under the names of the top-level packages of wmpl, without the prefix
    code = "import pkgutil, sys, wmpl; import wmpl.Utils.AtmosphereDensity as module; " \
        "import wmpl.Trajectory.CorrelateRMS, wmpl.MetSim.MetSimErosion; " \
        "print(module is sys.modules['wmpl.Utils.AtmosphereDensity']); " \
        "packages = [info.name for info in pkgutil.iter_modules(wmpl.__path__)]; " \
        "print(sorted(name for name in sys.modules if name.split('.')[0] in packages))"

    lines = runPython(code)

    assert lines[-2] == 'True'
    assert lines[-1] == '[]'



def testPickleWithModulesWithoutThePrefixLoads(tmp_path):
    """ Check that a pickle which names a wmpl module without the wmpl prefix, as older versions of wmpl could
        save them, still loads.
    """

    from wmpl.Utils.TrajConversions import EARTH

    # Save the object under the name of its module without the prefix
    data = pickle.dumps(EARTH, protocol=2).replace(b'wmpl.Utils.TrajConversions', b'Utils.TrajConversions')
    assert b'wmpl.' not in data
    (tmp_path / 'old.pickle').write_bytes(data)

    earth = loadPickle(str(tmp_path), 'old.pickle')

    assert type(earth) is type(EARTH)
    assert earth.EQUATORIAL_RADIUS == EARTH.EQUATORIAL_RADIUS



def testModulesAreImportedWhenTheyAreUsed():
    """ Check that importing wmpl leaves out the modules which are not used, that every module can still be
        reached through the packages, and that a wrong name is reported as usual.
    """

    lines = runPython("import sys, wmpl; is_loaded = 'wmpl.Utils.TrajConversions' in sys.modules; " \
        "days = wmpl.Utils.TrajConversions.J2000_JD.days; print(is_loaded, days, " \
        "hasattr(wmpl.Utils, 'NoSuchModule'), hasattr(wmpl, 'NoSuchPackage'), " \
        "'wmpl.MetSim.GUI' in sys.modules)")

    assert lines[-1] == 'False 2451545 False False False'



def testSolverAndCorrelatorWorkWithoutQt():
    """ Check that the trajectory solver and the correlator are imported without PyQt5, and that a module
        which needs it names it in the error.
    """

    lines = runPython("import sys; sys.modules['PyQt5'] = None; import wmpl.Trajectory.CorrelateRMS, " \
        "wmpl.Trajectory.Trajectory, wmpl.Trajectory.AggregateAndPlot, wmpl.Utils.Pickling\n" \
        "try: wmpl.MetSim.GUI\nexcept ImportError as e: print('PyQt5' in str(e))")

    assert lines[-1] == 'True'
