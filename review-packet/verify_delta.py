"""RecallML review packet: independent verification of the Gaussian-mechanism deltas in Proposition 1.
Three independent routes: (a) Balle-Wang closed form in mpmath (50 digits),
(b) direct numerical integration of the privacy-loss random variable,
(c) Google's dp_accounting PLD accountant."""
import mpmath as mp
try:
    import dp_accounting as dpa          # optional third route: pip install dp-accounting
except ImportError:
    dpa = None
mp.mp.dps = 50
Phi = lambda x: mp.ncdf(x)
def c_of(eps, delta): return mp.sqrt(2*mp.log(mp.mpf('1.25')/delta))/eps
def bw(mu, eps):           # mu = Delta/sigma
    return Phi(mu/2 - eps/mu) - mp.e**eps*Phi(-mu/2 - eps/mu)
def integ(mu, eps):        # delta(eps) = E_{Z~N(0,1)}[(1 - e^{eps - L(Z)})_+], L = mu*Z + mu^2/2 under P
    f = lambda z: max(mp.mpf(0), 1 - mp.e**(eps - (mu*z + mu**2/2)))*mp.npdf(z)
    z0 = (eps - mu**2/2)/mu
    return mp.quad(f, [z0, z0+5, z0+20, mp.inf])
def pld(nm, eps, count=1):
    if dpa is None:
        return float('nan')
    acc = dpa.pld.PLDAccountant(value_discretization_interval=1e-5)
    acc.compose(dpa.GaussianDpEvent(nm), count)
    return acc.get_delta(eps)
delta = mp.mpf('1e-5')
for eps in [0.25, 1.0, 4.0]:
    c = c_of(eps, delta); mu = 1/c
    print(f"eps={eps}: c={float(c):.6f} mu_release={float(mu):.6f}")
    print("  per-release delta  closed=%.6e  integral=%.6e  PLD=%.6e" % (bw(mu, eps), integ(mu, eps), pld(float(c), eps)))
    muJ = mp.sqrt(1.5)/c
    print("  joint mu=%.6f  delta_joint(2eps) closed=%.6e integral=%.6e  PLD(single gaussian nm=c/sqrt1.5)=%.6e" % (
        muJ, bw(muJ, 2*eps), integ(muJ, 2*eps), pld(float(c/mp.sqrt(1.5)), 2*eps)))
    # composition of the two releases as two Gaussians (worst case both at full mu): mu=sqrt2/c
    print("  two-gaussian PLD composition delta(2eps)=%.6e" % pld(float(c), 2*eps, 2))
    eJ = mp.findroot(lambda e: mp.log(bw(muJ, e)) - mp.log(delta), (mp.mpf("1e-4"), 2*eps), solver="anderson")
    print("  joint eps at delta=1e-5: %.6f (vs basic 2eps=%g, delta 2e-5)" % (eJ, 2*eps))
