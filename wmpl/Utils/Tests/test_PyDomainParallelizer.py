""" Tests of the parallel computation of functions. """

from __future__ import print_function, division, absolute_import

import signal

from wmpl.Utils.PyDomainParallelizer import parallelComputeGenerator



def ignoresInterrupt(number):
    """ Check if the process ignores CTRL-C.

    Arguments:
        number: [int] Number of the run.

    Return:
        (number, is_ignored):
            - number: [int] The given number.
            - is_ignored: [bool] True if CTRL-C is ignored.
    """

    return number, signal.getsignal(signal.SIGINT) == signal.SIG_IGN



def testWorkersIgnoreInterrupt():
    """ The workers leave CTRL-C to the main process, which keeps its own handler. """

    handler = signal.getsignal(signal.SIGINT)

    # Reject every second result, so the runs continue after the first batch
    results = parallelComputeGenerator(iter(range(100)), ignoresInterrupt, \
        lambda results: [result for result in results if result[0]%2 == 0], 5, n_proc=2)

    assert results == [(0, True), (2, True), (4, True), (6, True), (8, True)]
    assert signal.getsignal(signal.SIGINT) == handler
