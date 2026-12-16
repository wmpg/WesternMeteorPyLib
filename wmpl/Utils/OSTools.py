""" OS and file system functions. """

from __future__ import print_function, absolute_import, division

import contextlib
import html
import os
import signal
import sys
import errno
import threading
import urllib.parse

import numpy as np


# not used here but required to force-load Cartopy before basemap. Otherwise
# loadBaseMap() crashes on Windows 10
try:
    import cartopy.io.img_tiles as cimgt 
except:
    pass


def mkdirP(path):
    """ Makes a directory and handles all errors.
    """

    # Try to make a directory
    try:
        os.makedirs(path)

    # If it already exist, do nothing
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            pass

        # Raise all other errors
        else: 
            raise


def temporaryPath(file_path):
    """ Path of a temporary file to write before it replaces the given file. It is a hidden file in the same
        folder with the same extension, named after the process, so two processes never write the same
        temporary file and a pattern matching the file's name does not match it.

    Arguments:
        file_path: [str] Path to the file.

    Return:
        [str] Path to the temporary file.
    """

    dir_path, file_name = os.path.split(file_path)

    return os.path.join(dir_path, ".{:d}.{:s}".format(os.getpid(), file_name))



@contextlib.contextmanager
def keepSigintHandler():
    """ Restore the Python handler of SIGINT (CTRL-C) when the block ends. Some C libraries install their
        own handler and leave it there, e.g. REBOUND during an integration, after which CTRL-C no longer
        raises KeyboardInterrupt. The handler can only be set in the main thread, so the block runs
        without it in other threads.
    """

    # Without a Python handler or outside the main thread the handler cannot be restored
    handler = None
    if threading.current_thread() is threading.main_thread():
        handler = signal.getsignal(signal.SIGINT)

    try:
        yield

    finally:

        # Install the Python handler again, which replaces the one of the C library
        if handler is not None:
            signal.signal(signal.SIGINT, handler)



def writeFileAtomic(file_path, text):
    """ Write a text file through a temporary file in the same folder (see temporaryPath()), which then
        replaces it, so a reader never sees the file half written.

    Arguments:
        file_path: [str] Path to the file.
        text: [str] Contents of the file.
    """

    tmp_path = temporaryPath(file_path)
    with open(tmp_path, 'w') as f:
        f.write(text)

    os.replace(tmp_path, file_path)



def reportVersion(report_path):
    """ The commit of WMPL which wrote a report, from its footer (see Trajectory.reportFooter()).

    Arguments:
        report_path: [str] Path of the report.

    Return:
        [str] The first 8 characters of the commit, or "unknown".
    """

    # A report which is missing or cannot be read has no known version
    try:
        with open(report_path) as f:
            for line in f:
                if line.startswith("WMPL version commit:"):
                    return line.split(":")[1].strip()[:8]

    except (OSError, UnicodeDecodeError):
        return "unknown"

    return "unknown"



def urlPath(path):
    """ A relative path as the link of a page: encoded as a URL, keeping the separators, and escaped for HTML.

    Arguments:
        path: [str] The path.

    Return:
        [str] The link.
    """

    return html.escape(urllib.parse.quote(path.replace(os.sep, "/")))



def jsonValues(obj):
    """ Turn the numpy values of a nested structure of dictionaries, lists and tuples into Python ones, so it
        can be written as JSON.

    Arguments:
        obj: [object] The structure.

    Return:
        [object] The same structure, with tuples as lists.
    """

    if isinstance(obj, dict):
        return {key: jsonValues(value) for key, value in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [jsonValues(value) for value in obj]

    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()

    return obj



def walkDirsToDepth(dir_path, depth=-1):
    """ Mimic os.walk, but define the maximum depth. 
    
    Arguments:
        dir_path: [str] Path to the directory.

    Keyword arguments:
        depth: [int] Maximum depth. Use -1 for no limit, in which case the function behaves the same as
            os.walk.

    Return:
        file_list: [list] List where the elements are:
            - dir_path - path to the directory
            - dir_list - list of directories in the path
            - file_list - list of files in the path
    """
    
    final_list = []
    dir_list = []
    file_list = []

    # Find all files and directories in the given path and sort them accordingly
    for entry in sorted(os.listdir(dir_path)):

        entry_path = os.path.join(dir_path, entry)

        if os.path.isdir(entry_path):
            dir_list.append(entry)

        else:
            file_list.append(entry)


    # Mimic the output of os.walk
    final_list.append([dir_path, dir_list, file_list])


    # Decrement depth for the next recursion
    depth -= 1

    # Stop the recursion if the final depth has been reached
    if depth != 0:

        # Do this recursively for all directories up to a certain depth
        for dir_name in dir_list:

            final_list_rec = walkDirsToDepth(os.path.join(dir_path, dir_name), depth=depth)

            # Add the list to the total list
            final_list += final_list_rec


    return final_list


def listDirRecursive(dir_path):
    """ Return a list of all files in the given directory tree.

    Arguments:
        dir_path: [str] Path to the directory.

    Return:
        [list] A list of full paths of all files.
    """


    return [os.path.join(os.path.abspath(dp), f) for dp, dn, fn in os.walk(dir_path) for f in fn]



def importBasemap():
    """ Fix basemap import when PROJ_LIB is not defined. """

    try:
        # Try importing Basemap as is
        from mpl_toolkits.basemap import Basemap
    
    except KeyError:

        # Choose which error will be checked for if no "conda" module is found
        if sys.version_info.major < 3:
            import_error = ImportError
        else:
            import_error = ModuleNotFoundError

        try:
            # If PROJ_LIB could not be found, add it to the environment
            import os

            try:
                import conda

                conda_file_dir = conda.__file__
                conda_dir = conda_file_dir.split('lib')[0]

            except:

                # If no "conda" module is found, try making a path from matplotlib
                import matplotlib

                mpl_path = matplotlib.__file__
                mpl_path_split = mpl_path.split(os.sep)
                conda_dir = os.sep.join(mpl_path_split[:mpl_path_split.index("anaconda3") + 1])


            if sys.platform == "linux":
                proj_lib = os.path.join(conda_dir, "envs", "wmpl", "share", "basemap")
            else:
                proj_lib = os.path.join(conda_dir, "envs", "wmpl", "Library", "share")

            os.environ["PROJ_LIB"] = proj_lib


            try:
                from mpl_toolkits.basemap import Basemap

            except FileNotFoundError:

                # The epsg file is probably missing
                print("The epsg file is probably missing, download it from the following link and put it in the path given above: https://raw.githubusercontent.com/matplotlib/basemap/master/lib/mpl_toolkits/basemap/data/epsg")
                sys.exit()


        except import_error:

            # Throw an error if everything failed
            from mpl_toolkits.basemap import Basemap

        except FileNotFoundError:

            # The epsg file is probably missing
            print("The epsg file is probably missing, download it from the following link and put it in the path given above: https://raw.githubusercontent.com/matplotlib/basemap/master/lib/mpl_toolkits/basemap/data/epsg")
            sys.exit()



    return Basemap
