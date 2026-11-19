"""Join forward weather maps and coherently replace one runoff forecast path."""
from pathlib import Path

import numpy as np

from .forecast_perturbations import path_features
from .raw_inputs import standardize
from .io import load_npz, read_json, verify_records, sha256


def replace_weather_path(ds, rain, scalers, target):
    """Keep histories, references, scales and publication support unchanged.

    The short forecast only consumes the first four positions even if a longer
    array is supplied. Unavailable publications keep their original finite
    placeholders; a missing future reference never removes a publication.
    """
    if target not in (0,1):
        raise ValueError("Choose the D+1 or D+7 endpoint")
    n=len(ds["issue"]); length=(4,10)[target]; key=("path1","path7")[target]
    rain=np.asarray(rain)
    if rain.ndim!=2 or rain.shape[0]!=n or rain.shape[1]<length:
        raise ValueError("Mapped rain does not cover the requested original prefix")
    available=np.asarray(ds.get("input_available",np.ones((n,2),bool)))
    if available.shape!=(n,2) or available.dtype!=bool:
        raise ValueError("Preserve the explicit independent publication mask")
    keep=available[:,target]
    path=ds[key].copy()
    if keep.any():
        path[keep]=standardize(path_features(rain[keep,:length]),scalers[key])
    return {**ds,key:path}


class MappedWeatherInputs:
    """Read frozen per-basin forward maps by issue date, without runoff labels."""
    def __init__(self, directory, *, workspace, mapping_lock, scalers, sites):
        self.directory=Path(directory); self.workspace=Path(workspace); self.sites=tuple(sites)
        self.report=read_json(self.directory/"report.json")
        self.choice=read_json(self.directory/"choice.json")
        lock=read_json(mapping_lock)
        if (self.report["status"]!="completed" or self.report["input_lock_sha256"]!=sha256(mapping_lock)
                or self.choice["input_lock_sha256"]!=sha256(mapping_lock)):
            raise ValueError("Completed forward mapping and its source lock must agree")
        verify_records(lock["sources"],self.workspace)
        self.records={r["path"]:r for r in self.report["outputs"]}
        weather_record=next(r for r in lock["sources"] if r["path"].endswith("later-weather-v1/weather.npz"))
        self.weather=load_npz(self.workspace/weather_record["path"])
        np.testing.assert_array_equal(self.weather["sites"],self.sites)
        self.scalers=read_json(scalers)

    def rain(self,queries,*,target,method,check=None):
        if target not in (0,1) or method not in ("raw",self.choice["method"]):
            raise ValueError("Only raw and the previously selected mapping are allowed")
        issue=np.asarray(queries["issue"]); site=np.asarray(queries["site_index"])
        if (issue.ndim!=1 or issue.dtype.kind!="M" or np.isnat(issue).any()
                or not np.array_equal(issue,issue.astype("datetime64[D]")) or site.shape!=issue.shape
                or site.dtype.kind not in "iu" or (site<0).any() or (site>=len(self.sites)).any()):
            raise ValueError("Explicit day and station identities are required")
        length=(4,10)[target]; result=np.full((len(issue),length),np.nan)
        for index in np.unique(site):
            index=int(index); rows=np.flatnonzero(site==index)
            file=self.directory/"points"/(self.sites[index]+".npz")
            key=str(file.resolve().relative_to(self.workspace.resolve()))
            verify_records([self.records[key]],self.workspace)
            with np.load(file,allow_pickle=False) as saved:
                days=saved["issue"]; where=np.searchsorted(days,issue[rows])
                if (where>=len(days)).any() or not np.array_equal(days[where],issue[rows]):
                    raise ValueError("A runoff issue has no forward mapped weather")
                np.testing.assert_array_equal(saved["positions"][:length],np.arange(1,length+1))
                origin=issue[rows]-np.timedelta64(1,"D")
                oi=np.searchsorted(self.weather["dates"],origin)
                if (oi>=len(self.weather["dates"])).any() or not np.array_equal(self.weather["dates"][oi],origin):
                    raise ValueError("A current forecast origin is absent")
                raw=self.weather["precipitation"][index,oi,:length].astype(np.float64)
                raw[~np.isfinite(raw)|(raw<0)]=np.nan
                np.testing.assert_array_equal(saved["raw"][where,:length],np.log1p(raw))
                result[rows]=raw if method=="raw" else np.expm1(saved[method][where,:length])
            if check is not None:check()
        return result

    def view(self,ds,*,target,method,check=None):
        rain=self.rain(ds,target=target,method=method,check=check)
        return replace_weather_path(ds,rain,self.scalers,target)
