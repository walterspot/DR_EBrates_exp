"""
This file is a Python translation of the Julia code for projecting onto the exponential cone, originally from Friberg's implementation. It includes safe exponentiation, heuristic projections, exact projections under a given rho, and root-finding methods. The code also provides utility functions for error reporting and testing. 
The translation has been performed with the assistance of ChatGPT; the original Julia code can be found at https://github.com/JuliaOpt/COSMO.jl/blob/master/src/cones/exponential.jl.
"""

import math
import numpy as np
import time

################################################################################
# Safe exponent function with overflow handling
################################################################################

def safe_exp(x):
    """
    Safely compute exp(x).
    If x is large positive, we return math.inf.
    If x is large negative, we return 0.0.
    """
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf if x > 0 else 0.0

################################################################################
# Utility functions
################################################################################

def hfun(v0, rho):
    """
    hfun(v0, rho) -> returns [f, df]
    where v0 = [t0, s0, r0].
    """
    t0, s0, r0 = v0
    exprho = safe_exp(rho)
    expnegrho = safe_exp(-rho)
    
    f  = ((rho - 1.0)*r0 + s0)*exprho \
         - (r0 - rho*s0)*expnegrho \
         - (rho*(rho - 1.0) + 1.0)*t0
         
    df = (rho*r0 + s0)*exprho \
         + (r0 - (rho - 1.0)*s0)*expnegrho \
         - (2.0*rho - 1.0)*t0
    
    return np.array([f, df])


def rootsearch_bn(fun, farg, xl, xh, x0):
    """
    Bisection-based root search specialized for strictly increasing f() 
    in the bracket [xl, xh]. It stops when x0 cannot be improved within 
    machine epsilon or the bracket is closed.
    """
    EPS = np.finfo(float).eps
    assert xl <= x0 <= xh
    
    while True:
        f_val = fun(farg, x0)[0]
        if f_val < 0.0:
            xl = x0
        else:
            xh = x0

        xx = 0.5*(xl + xh)
        
        # termination conditions
        if (abs(xx - x0) <= EPS*max(1.0, abs(xx))) or (xx == xl) or (xx == xh):
            break
        
        x0 = xx
    
    return xx


def rootsearch_ntinc(fun, farg, xl, xh, x0):
    """
    Newton-based root search specialized for strictly increasing f().
    Falls back to bisection if it does not converge quickly or if df < DFTOL.
    """
    EPS = np.finfo(float).eps
    DFTOL = EPS**(6.0/7.0)
    MAXITER = 20
    LODAMP = 0.05
    HIDAMP = 0.95
    
    assert xl <= x0 <= xh

    xx = x0
    converged = False

    for _ in range(MAXITER):
        f_val, df_val = fun(farg, x0)
        
        # shrink bracket based on sign
        if f_val < 0.0:
            xl = x0
        else:
            xh = x0
        
        if xh <= xl:
            converged = True
            break
        
        # check derivative
        if (math.isfinite(f_val)) and (df_val >= DFTOL):
            xx = x0 - f_val / df_val
        else:
            # fallback
            break
        
        if abs(xx - x0) <= EPS*max(1.0, abs(xx)):
            converged = True
            break
        
        # dampened steps to stay within the bracket
        if xx >= xh:
            x0 = min(LODAMP*x0 + HIDAMP*xh, xh)
        elif xx <= xl:
            x0 = max(LODAMP*x0 + HIDAMP*xl, xl)
        else:
            x0 = xx

    if converged:
        return max(xl, min(xh, xx))
    else:
        return rootsearch_bn(fun, farg, xl, xh, x0)


################################################################################
# Heuristic projections
################################################################################

def projheu_primalexpcone(v0):
    """
    Returns the heuristic primal-exponential-cone projection (vp) plus its distance.
    """
    t0, s0, r0 = v0
    
    # perspective boundary
    vp = np.array([max(t0, 0.0), 0.0, min(r0, 0.0)])
    dist = np.linalg.norm(vp - v0, 2)
    
    # perspective interior
    if s0 > 0.0:
        candidate = s0 * safe_exp(r0 / s0)
        tp = max(t0, candidate)
        newdist = tp - t0  # minimal increment from code
        if newdist < dist:
            vp = np.array([tp, s0, r0])
            dist = newdist
    
    return vp, dist


def projheu_polarexpcone(v0):
    """
    Returns the heuristic polar-exponential-cone projection (vd) plus its distance.
    """
    t0, s0, r0 = v0
    
    # perspective boundary
    vd = np.array([min(t0, 0.0), min(s0, 0.0), 0.0])
    dist = np.linalg.norm(vd - v0, 2)
    
    # perspective interior
    if r0 > 0.0:
        candidate = -r0 * safe_exp(s0 / r0 - 1.0)
        td = min(t0, candidate)
        newdist = t0 - td
        if newdist < dist:
            vd = np.array([td, s0, r0])
            dist = newdist
    
    return vd, dist


################################################################################
# Exact projections under a given rho
################################################################################

def projsol_primalexpcone(v0, rho):
    """
    Returns the exact primal cone projection for a specified rho, plus distance.
    """
    t0, s0, r0 = v0
    linrho = (rho - 1.0)*r0 + s0
    exprho = safe_exp(rho)
    
    if (linrho > 0.0) and math.isfinite(exprho):
        quadrho = rho*(rho - 1.0) + 1.0
        vp = np.array([exprho, 1.0, rho]) * (linrho / quadrho)
        dist = np.linalg.norm(vp - v0, 2)
    else:
        vp = np.array([math.inf, 0.0, 0.0])
        dist = math.inf
    
    return vp, dist


def projsol_polarexpcone(v0, rho):
    """
    Returns the exact polar cone projection for a specified rho, plus distance.
    """
    t0, s0, r0 = v0
    linrho = r0 - rho*s0
    expnegrho = safe_exp(-rho)
    
    if (linrho > 0.0) and math.isfinite(expnegrho):
        quadrho = rho*(rho - 1.0) + 1.0
        vd = np.array([-expnegrho, 1.0 - rho, 1.0]) * (linrho / quadrho)
        dist = np.linalg.norm(vd - v0, 2)
    else:
        vd = np.array([-math.inf, 0.0, 0.0])
        dist = math.inf
    
    return vd, dist


################################################################################
# Helper functions from the original code
################################################################################

def ppsi(v0):
    """
    ppsi(v0) -> used in bracket search
    """
    t0, s0, r0 = v0
    # avoid catastrophic cancellation
    if r0 > s0:
        psi = (r0 - s0 + math.sqrt(r0**2 + s0**2 - r0*s0)) / r0
    else:
        psi = -s0 / ((r0 - s0) - math.sqrt(r0**2 + s0**2 - r0*s0))
    return ((psi - 1.0)*r0 + s0) / (psi*(psi - 1.0) + 1.0)


def pomega(rho):
    """
    pomega(rho) -> clamp for large rhos
    """
    # safe_exp(2.0) won't overflow
    val = safe_exp(rho) / (rho*(rho - 1.0) + 1.0)
    if rho < 2.0:
        val = min(val, safe_exp(2.0)/3.0)
    return val


def dpsi(v0):
    """
    dpsi(v0) -> used in bracket search
    """
    t0, s0, r0 = v0
    if s0 > r0:
        psi = (r0 - math.sqrt(r0**2 + s0**2 - r0*s0)) / s0
    else:
        psi = (r0 - s0) / (r0 + math.sqrt(r0**2 + s0**2 - r0*s0))
    return (r0 - psi*s0) / (psi*(psi - 1.0) + 1.0)


def domega(rho):
    """
    domega(rho) -> clamp for large negative rhos
    """
    val = -safe_exp(-rho) / (rho*(rho - 1.0) + 1.0)
    # safe_exp(1.0) won't overflow
    if rho > -1.0:
        val = max(val, -safe_exp(1.0)/3.0)
    return val


def searchbracket(v0, pdist, ddist):
    """
    Returns [low, upr] for the bracket in which to root-search,
    based on the heuristic distances and geometry.
    """
    t0, s0, r0 = v0

    baselow = -math.inf
    baseupr = math.inf
    low = -math.inf
    upr = math.inf

    Dp = math.sqrt(pdist**2 - min(s0, 0.0)**2)
    Dd = math.sqrt(ddist**2 - min(r0, 0.0)**2)

    # from the code:
    # if t0>0
    if t0 > 0.0:
        tpl = t0
        # be careful if ppsi(v0) <= 0
        denom = ppsi(v0)
        if denom > 0.0:
            try:
                curbnd = math.log(tpl / denom)
                low = max(low, curbnd)
            except (ValueError, ZeroDivisionError):
                # log domain error or zero division => bracket might remain
                pass
    
    # if t0<0
    if t0 < 0.0:
        tdu = t0
        denom = dpsi(v0)
        if denom < 0.0:
            try:
                curbnd = -math.log(-tdu / denom)
                upr = min(upr, curbnd)
            except (ValueError, ZeroDivisionError):
                pass

    # if r0>0
    if r0 > 0.0:
        baselow = 1.0 - s0 / r0
        low = max(low, baselow)

        tpu = max(1e-12, min(Dd, Dp + t0))
        palpha = low
        pom = pomega(palpha)
        if (r0 * pom) != 0.0:
            curbnd = max(palpha, baselow + tpu/(r0 * pom))
            upr = min(upr, curbnd)

    # if s0>0
    if s0 > 0.0:
        baseupr = r0 / s0
        upr = min(upr, baseupr)

        tdl = -max(1e-12, min(Dp, Dd - t0))
        dalpha = upr
        dom = domega(dalpha)
        if (s0 * dom) != 0.0:
            curbnd = min(dalpha, baseupr - tdl/(s0 * dom))
            low = max(low, curbnd)

    # ensure baselow <= baseupr
    assert baselow <= baseupr
    assert math.isfinite(low)
    assert math.isfinite(upr)

    # clamp to [baselow, baseupr] to ensure a valid bracket
    low = min(low, upr)
    upr = max(low, upr)
    low = max(baselow, min(low, baseupr))
    upr = max(baselow, min(upr, baseupr))

    # if bracket is non-trivial, check sign of hfun
    if low != upr:
        fl = hfun(v0, low)[0]
        fu = hfun(v0, upr)[0]
        if not (fl * fu < 0.0):
            # attempt to pick whichever is smaller in magnitude
            if (abs(fl) < abs(fu)) or (math.isnan(fl)):
                upr = low
            else:
                low = upr
    
    return low, upr

################################################################################
# Final projection function
################################################################################

def proj_primalexpcone(v0):
    """
    Main solver that attempts a primal/polar exponential cone projection
    by combining heuristics and root-finding.
    Returns [vp, vd].
    """
    TOL = np.finfo(float).eps**(2.0/3.0)
    t0, s0, r0 = v0

    vp, pdist = projheu_primalexpcone(v0)
    vd, ddist = projheu_polarexpcone(v0)

    # skip root search if quick checks say it's unnecessary
    if not ((s0 <= 0.0 and r0 <= 0.0) \
            or min(pdist, ddist) <= TOL \
            or ( np.linalg.norm(vp + vd - v0, ord=np.inf) <= TOL and np.dot(vp, vd) <= TOL )):

        xl, xh = searchbracket(v0, pdist, ddist)
        # pick midpoint to start
        x0 = 0.5*(xl + xh)
        if xh > xl:  # ensure we do something if bracket is valid
            rho = rootsearch_ntinc(hfun, v0, xl, xh, x0)
            
            vp1, pdist1 = projsol_primalexpcone(v0, rho)
            if pdist1 <= pdist:
                vp, pdist = vp1, pdist1

            vd1, ddist1 = projsol_polarexpcone(v0, rho)
            if ddist1 <= ddist:
                vd, ddist = vd1, ddist1

    return vp, vd


################################################################################
# Error reporting
################################################################################

def abserr(v0, vp, vd):
    """
    abserr(v0, vp, vd) -> [ ||vp+vd - v0||,  |vp⋅vd| ]
    """
    return np.array([
        np.linalg.norm(vp + vd - v0, 2),
        abs(np.dot(vp, vd))
    ])


def relerr(v0, vp, vd):
    """
    relerr(v0, vp, vd) -> abserr(...) / max(1.0, ||v0||)
    """
    base = max(1.0, np.linalg.norm(v0, 2))
    return abserr(v0, vp, vd) / base


def solutionreport(v0, vp, vd):
    """
    Prints a short summary of absolute/relative error and the vectors.
    """
    ae = abserr(v0, vp, vd)
    re = relerr(v0, vp, vd)
    print(f"abserr=[{ae[0]:.1e}, {ae[1]:.1e}]")
    print(f"relerr=[{re[0]:.1e}, {re[1]:.1e}]")
    print(f"  v0={v0}")
    print(f"  vp={vp} in primal")
    print(f"  vd={vd} in polar\n")


################################################################################
# Test code
################################################################################

def test():
    """
    test() replicates the domain-based loop in Julia, specialized to double precision here.
    """
    low = -20
    upr = 21
    
    # domain = [-exp.(low:upr); 0.0; exp.(low:upr)]
    # For this range, np.exp won't overflow, but we keep it here as is.
    exps = np.exp(np.arange(low, upr + 1))
    domain = np.concatenate((-exps, [0.0], exps))

    maxerr1 = 0.0
    maxerr2 = 0.0

    # "warm up" or "precompile" step is not strictly needed in Python,
    # but we'll do the iteration once to measure error.
    for t0 in domain:
        for s0 in domain:
            for r0 in domain:
                v0 = np.array([t0, s0, r0], dtype=float)
                try:
                    vp, vd = proj_primalexpcone(v0)
                    curerr = relerr(v0, vp, vd)
                    maxerr1 = max(maxerr1, curerr[0])
                    maxerr2 = max(maxerr2, curerr[1])
                except Exception as e:
                    print(f"ERROR: {v0}")
                    raise e

    # timing pass
    start = time.time()
    for t0 in domain:
        for s0 in domain:
            for r0 in domain:
                v0 = np.array([t0, s0, r0], dtype=float)
                vp, vd = proj_primalexpcone(v0)
    end = time.time()

    numproj = domain.size**3
    totaltime = end - start
    avgtime = totaltime / numproj

    return {
        "maxerr1": maxerr1,
        "maxerr2": maxerr2,
        "numproj": numproj,
        "totaltime": totaltime,
        "avgtime": avgtime
    }


################################################################################
# Demonstration of usage
################################################################################

# Plotting functions

def f(x,y) -> float:
    return y * math.exp(x/y)

if __name__ == "__main__":
    # Simple demonstration with v0 = [1,1,1]
    v0 = np.array([1.0, 1.0, 1.0])
    vp, vd = proj_primalexpcone(v0)
    #solutionreport(v0, vp, vd)

    print("Projection onto K_exp = ", vp)
    # Full test
    # print("Running test() ...")
    # res = test()
    # print(res)

    # # Compare with "testCOSMO" (placeholder)
    # print("Running testCOSMO() ... (placeholder)")
    # res_cosmo = testCOSMO()
    # print(res_cosmo)
