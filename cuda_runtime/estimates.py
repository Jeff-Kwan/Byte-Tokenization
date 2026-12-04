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


def fixed_work_forecast(wanted, observations, *, features=lambda shape:shape):
    """Empirical one-axis fixed+variable capture cost; no zero-intercept guess.

    At least two capacities with identical other dimensions must be measured.
    Exact/interpolated evidence uses the ordinary forecast. Beyond coverage,
    use the largest measured adjacent slope and retain every measured floor.
    A nonnegative fixed component is needed to relax origin-based scaling;
    decreasing or incomparable evidence retains the original conservative rule.
    These are estimates, not bounds on an unseen backend/workspace transition.
    """
    rows=list(observations)
    ordinary=forecast(features(wanted),((features(s),v) for s,v in rows))
    if ordinary is None or any(s==wanted for s,_ in rows):return ordinary
    axes=[i for i in range(len(wanted)) if any(s[i]!=wanted[i] for s,_ in rows)]
    if len(axes)!=1:return ordinary
    axis=axes[0];points={}
    for shape,value in rows:points[shape[axis]]=max(points.get(shape[axis],0),value)
    points=sorted(points.items())
    if len(points)<2 or wanted[axis]<=points[-1][0]:return ordinary
    if any(vb<va for (_,va),(_,vb) in zip(points,points[1:])):return ordinary
    slope=max((vb-va)/(xb-xa) for (xa,va),(xb,vb) in zip(points,points[1:]))
    x,y=points[-1]
    projected=max(max(v for _,v in points),y+slope*(wanted[axis]-x))
    # Evidence of superlinear growth must not be relaxed into a cheap affine
    # model; keep the larger estimate, including the measured local slope.
    return math.ceil(max(ordinary,projected) if y-slope*x<0 else projected)
