""" Functions for pickling and unpickling Python objects. """

from __future__ import print_function, absolute_import

import io
import os
import pkgutil
import sys
import uuid
import pickle


from wmpl.Utils.OSTools import mkdirP



def savePickle(obj, dir_path, file_name):
    """ Dump the given object into a file using Python 'pickling'. The file can be loaded into Python
        ('unpickled') afterwards for further use.

        The object is written to a temporary file which is then moved onto the target name, so a
        reader watching for the file never sees a partially written one. This matters for the
        correlator, where one process writes trajectories that another polls for. The temporary name
        has no extension, as the correlator looks for "*.pickle*" to find work, and is unique, so two
        processes writing the same file name do not share a temporary file.

    Arguments:
    	obj: [object] Object which will be pickled.
        dir_path: [str] Path of the directory where the pickle file will be stored.
        file_name: [str] Name of the file where the object will be stored.

    """

    mkdirP(dir_path)

    # Write to a unique temporary name without an extension
    tmp_path = os.path.join(dir_path, "_tmp_" + uuid.uuid4().hex)

    with open(tmp_path, 'wb') as f:
        pickle.dump(obj, f, protocol=2)

    # os.replace is atomic on POSIX and Windows alike, and overwrites the target without a separate
    #   remove, which would otherwise leave a window where the file does not exist at all
    os.replace(tmp_path, os.path.join(dir_path, file_name))



# Top-level packages of wmpl, which old pickles may name without the wmpl prefix
WMPL_PACKAGES = [module_info.name for module_info \
    in pkgutil.iter_modules([os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]) if module_info.ispkg]



# Classes of a trajectory, which are saved without their module if the trajectory solver was run as a script
TRAJECTORY_CLASSES = ('Trajectory', 'ObservedPoints', 'PlaneIntersection', 'MCUncertainties', \
    'DragTimingFit')



class NPCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        """ Special unpickler to handle numpy._core rename to numpy.core, the wmpl classes saved with the
            module names without wmpl that older versions of wmpl also loaded, e.g. Trajectory.Trajectory, and
            the trajectories saved by a script.
        """

        if (module == '__main__') and (name in TRAJECTORY_CLASSES):
            module = 'wmpl.Trajectory.Trajectory'

        if module.startswith('numpy._core'):
            module = module.replace('numpy._core', 'numpy.core')

        # Add the wmpl prefix to the modules of wmpl saved without it
        if module.split('.')[0] in WMPL_PACKAGES:
            module = 'wmpl.' + module

        return super().find_class(module, name)


def loadPickle(dir_path, file_name):
    """ Loads pickle file. Trajectories pickled by older versions get the attributes added since, e.g. the
        L-BFGS-B station cutoff, which estimateTimingAndVelocity reads.

    Arguments:
        dir_path: [str] Path of the directory where the pickle file will be stored.
        file_name: [str] Name of the file where the object will be stored.
    """

    path = os.path.join(dir_path, file_name)

    with open(path, 'rb') as f:
        buf = f.read()

    def _loads_compat(b):
        # Python 2
        if sys.version_info[0] < 3:
            return pickle.loads(b)
        # Python 3
        return pickle.loads(b, encoding='latin1')

    # First try normal unpickling
    try:
        p = _loads_compat(buf)

    except (ModuleNotFoundError, AttributeError) as e:

        # Fall back only for the numpy._core rename, the wmpl modules saved without the prefix and the
        #   trajectories saved by a script
        if isinstance(e, AttributeError):
            renamed = any(["'{:s}'".format(name) in str(e) for name in TRAJECTORY_CLASSES])
        else:
            renamed = ("numpy._core" in str(e)) or (str(e.name).split('.')[0] in WMPL_PACKAGES)
        if not renamed:
            raise

        # Unpickle with the renamed modules
        p = NPCompatUnpickler(io.BytesIO(buf), encoding='latin1').load()

    # Fix attribute compatibility in trajectory objects with older versions which had a
    # typo "uncertanties"
    if hasattr(p, "uncertainties"):
        p.uncertanties = p.uncertainties

    if hasattr(p, "uncertanties"):
        p.uncertainties = p.uncertanties


    # Check if the pickle file is a trajectory file
    if hasattr(p, 'orbit') and hasattr(p, 'observations'):

        # If there is no orbit object, create one
        if p.orbit is not None:
            p.orbit.fixMissingParameters()

        # If the gravity factor is missing, add it
        if not hasattr(p, 'gravity_factor'):
            p.gravity_factor = 1.0

        # If v0z is missing, add it
        if not hasattr(p, 'v0z'):
            p.v0z = 0.0

        # If the L-BFGS-B station cutoff is missing, add its default
        if not hasattr(p, 'l_bfgs_b_cutoff'):
            p.l_bfgs_b_cutoff = 5

    return p

