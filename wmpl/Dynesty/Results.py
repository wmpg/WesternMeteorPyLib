""" Results of a nested sampling run restored from the backup file. """

from __future__ import print_function, division, absolute_import

import gzip
import pickle
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np


# End of the name of the file with the problem of a run started in the MetSim GUI, and the name of the file
#   with its state, which are JSON files as the MetSim solutions
PROBLEM_SUFFIX = '_fit_problem.json'
STATUS_FILE = 'run_status.json'



def priorVolumeFromWeights(logl, logwt):
    """ Compute the prior volume above the likelihood of every sample from the weights of the samples.

    Arguments:
        logl: [ndarray] Logarithm of the likelihood, in increasing order.
        logwt: [ndarray] Logarithm of the weight of every sample, not normalized.

    Return:
        [ndarray] Logarithm of the prior volume.
    """

    # Take no volume for the samples without a likelihood, which is -1e300 in dynesty
    log_volume = np.full(len(logl), -np.inf)
    valid = (np.asarray(logl) > -1e200) & np.isfinite(logwt)
    log_volume[valid] = logwt[valid] - logl[valid]

    # Add up the volume from the highest likelihood
    return np.logaddexp.accumulate(log_volume[::-1])[::-1]



@dataclass
class RestoredDynestyResults:
    """Small 'dynesty Results-like' wrapper."""
    samples: np.ndarray
    logl: np.ndarray
    logwt: np.ndarray
    logz: np.ndarray
    logzerr: np.ndarray | None = None
    niter: int | None = None
    ncall: int | None = None
    eff: float | None = None
    _summary_text: str | None = None

    # anything else you want to stash/retrieve by key
    _extra: dict[str, Any] = field(default_factory=dict)

    # ---- dict-like interface ----
    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        if key in self._extra:
            return self._extra[key]
        raise KeyError(key)

    def get(self, key: str, default=None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self) -> Iterator[str]:
        base = [f.name for f in self.__dataclass_fields__.values()
                if not f.name.startswith("_")]
        # base includes _extra only if you didn't filter; so keep this simple:
        base = ["samples", "logl", "logwt", "logz", "logzerr", "niter", "ncall", "eff"]
        return iter(base + list(self._extra.keys()))

    def items(self):
        for k in self.keys():
            yield k, self.get(k)

    def importance_weights(self) -> np.ndarray:
        """
        Reconstruct normalized posterior weights (same concept as dynesty's importance_weights()).
        """
        if self.logz is None or len(self.logz) == 0:
            raise ValueError("Cannot compute importance weights: missing logz.")
        logz_final = self.logz[-1]

        # Unnormalized weights
        w = np.exp(self.logwt - logz_final)

        # Normalize safely
        s = np.sum(w)
        if not np.isfinite(s) or s <= 0:
            raise ValueError("Importance weights are not finite/positive after reconstruction.")
        return w / s

    def summary(self) -> str:
        # Prefer stored exact text so printing reproduces exactly
        if self._summary_text is not None:
            return self._summary_text

        # Otherwise rebuild something close to dynesty's summary output
        w_eff = self.eff if self.eff is not None else float("nan")
        niter = self.niter if self.niter is not None else len(self.samples)
        ncall = self.ncall if self.ncall is not None else -1
        logz = self.logz[-1] if self.logz is not None and len(self.logz) else float("nan")
        logzerr = (self.logzerr[-1] if self.logzerr is not None and len(self.logzerr) else float("nan"))

        # check if ncall is an array
        if isinstance(ncall, (list, np.ndarray)):
            # sum all the ncall values
            ncall = np.sum(ncall)

        return (
            "Summary\n"
            "=======\n"
            f"niter: {niter}\n"
            f"ncall: {ncall}\n"
            f"eff(%):  {w_eff:.3f}\n"
            f"logz: {logz:.3f} +/-  {logzerr:.3f}\n"
        )



def restoreBackupDynesty(backup_file: str):
    print(f"Loading existing backup file: {backup_file}")
    with gzip.open(backup_file, "rb") as f:
        backup_small = pickle.load(f)

    d = backup_small["dynesty"]

    dynesty_res = RestoredDynestyResults(
        samples=np.asarray(d["samples"], dtype=np.float64),
        logl=np.asarray(d["logl"], dtype=np.float64),
        logwt=np.asarray(d["logwt"], dtype=np.float64),
        logz=np.asarray(d["logz"], dtype=np.float64),
        logzerr=np.asarray(d["logzerr"], dtype=np.float64) if "logzerr" in d else None,
        niter=d.get("niter"),
        ncall=d.get("ncall"),
        eff=d.get("eff"),
        _summary_text=d.get("summary"),
    )

    # Add the values which are needed for the trace plot
    dynesty_res._extra['logvol'] = priorVolumeFromWeights(dynesty_res.logl, dynesty_res.logwt)
    dynesty_res._extra['sampler'] = d.get('sampler', 'dynesty')

    bands = backup_small.get("bands", {})
    bands_lum = bands.get("lum", {})
    bands_mag = bands.get("mag", {})
    bands_vel = bands.get("vel", {})
    bands_lag = bands.get("lag", {})

    return dynesty_res, (bands_lum, bands_mag, bands_vel, bands_lag), backup_small
