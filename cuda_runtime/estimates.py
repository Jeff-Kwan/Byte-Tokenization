"""Conservative interpolation of measured nonnegative allocation features."""
import math


def scaling(wanted,have):
    if len(wanted)!=len(have):raise ValueError('allocation feature dimensions changed')
    if any(a>0 and b==0 for a,b in zip(wanted,have)):return float('inf')
    return max([1.]+[a/max(1,b) for a,b in zip(wanted,have)])


def forecast(wanted,observations,*,project=None):
    """Use nearest Pareto neighbors; older cheap points cannot erase evidence.

    Covering measurements bound interpolation. Beyond measured coverage, scale
    the nearest dominated frontier and honor every dominated measured floor.
    Incomparable geometries use the conservative maximum until measured.
    """
    observations=list(observations)
    exact=[value for shape,value in observations if shape==wanted]
    if exact:return max(exact)
    below=[(s,v) for s,v in observations if all(a<=b for a,b in zip(s,wanted))]
    above=[(s,v) for s,v in observations if all(a>=b for a,b in zip(s,wanted))]
    floor=max((v for _,v in below),default=0)
    if above:
        near=[(s,v) for s,v in above if not any(t!=s and all(a<=b for a,b in zip(t,s)) for t,_ in above)]
        return max(floor,min(v for _,v in near))
    if below:
        near=[(s,v) for s,v in below if not any(t!=s and all(a>=b for a,b in zip(t,s)) for t,_ in below)]
        # A dominated cheap point supplies additional evidence; it does not
        # explain away measurements with a different rows/length tradeoff.
        incomparable=[(s,v) for s,v in observations
                      if not all(a<=b for a,b in zip(s,wanted))
                      and not all(a>=b for a,b in zip(s,wanted))]
        observations=near+incomparable
    estimates=[project(s,v) if project is not None else v*scaling(wanted,s)
               for s,v in observations if math.isfinite(scaling(wanted,s))]
    return max([floor,*estimates]) if estimates else None
