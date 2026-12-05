"""The HYB4 deviation and how it reaches SuperKludge's trajectory ODE.

For X in (pdot, edot, Omega_phi, Omega_r), with v = p^-1/2, eta = m1 m2 / (m1 + m2)^2, X_0PA the template's own
0PA rate at the same (p, e), v* = 0.35 (fixed) and F5 = v cos(beta) + (v^5 / v*^4) sin(beta):

    pdot      += eta * pdot_0PA      * c_p * F5
    edot      += eta * edot_0PA      * c_e * F5
    Omega_phi += eta * Omega_phi_0PA * [c_Om * v * cos(beta) + c_p * (v^5 / v*^4) * sin(beta)]
    Omega_r   += eta * Omega_r_0PA   * [c_Om * v * cos(beta) + c_p * (v^5 / v*^4) * sin(beta)]

Four coefficients, additional_args[5:9] = (c_p, c_e, c_Om, beta); c_p = c_e = c_Om = 0 (for any beta) is plain 0PA.

install() puts this form into few's SuperKludgeFlux when the grid's config.py is imported, so every waveform, SEF
derivative and CPU trajectory in this branch uses it. flux.py itself is not edited: install() replaces
SuperKludgeFlux.modify_rhs with the version below, which adds the 0PA-relative HYB4 deviation and then the 1PA / 2PA
corrections exactly as flux.py does. It needs a SuperKludge_r branch whose 0PA and 1PA rates are those of PN_v_3
(config.SUPERKLUDGE_BRANCH; checked by env.check_branch before any run).
"""
import numpy as np

NAMES = ("c_p", "c_e", "c_Om", "beta")              # additional_args[5:9]
V_STAR = 0.35                                       # fixed pivot velocity
EQUATION = (
    "pdot, edot += η X_0PA c_X F5;  Ω_φ, Ω_r += η Ω_0PA [c_Om v cos β + c_p (v⁵/v*⁴) sin β],  "
    "F5 = v cos β + (v⁵/v*⁴) sin β,  v = p^-1/2,  v* = 0.35"
)
SLOTS = (0, 1, 3, 5)                                # pdot, edot, Omega_phi, Omega_r in the ODE right-hand side


def relative(v, c):
    """The relative corrections (pdot, edot, Omega_phi, Omega_r) / (eta X_0PA) at v, for c = (c_p, c_e, c_Om, beta).
    Shape (4,) for scalar v, (4, n) for a 1-D array."""
    c_p, c_e, c_om, beta = (float(x) for x in c)
    v = np.asarray(v, dtype=float)
    vc = v * np.cos(beta)
    v5s = v ** 5 / V_STAR ** 4 * np.sin(beta)
    f5 = vc + v5s
    om = c_om * vc + c_p * v5s
    return np.array([c_p * f5, c_e * f5, om, om])


def basis(v, beta):
    """The 3 linear amplitude basis functions at fixed beta, shape (3, 4, *v.shape):
    relative(v, (c_p, c_e, c_Om, beta)) = sum_k c_k * basis(v, beta)[k]."""
    v = np.asarray(v, dtype=float)
    b = float(beta)
    vc = v * np.cos(b)
    v5s = v ** 5 / V_STAR ** 4 * np.sin(b)
    f5 = vc + v5s
    z = np.zeros_like(v)
    return np.array([
        [f5, z, v5s, v5s],                          # c_p
        [z, f5, z, z],                              # c_e
        [z, z, vc, vc],                             # c_Om
    ])


def install():
    """Replace SuperKludgeFlux.modify_rhs and DEVIATION_NAMES with the HYB4 versions (once per process)."""
    import few.trajectory.ode.flux as F

    cls = F.SuperKludgeFlux
    if getattr(cls, "_hyb4_installed", False):
        return

    def modify_rhs(self, ydot, y, **kwargs):
        """0PA rates in ydot -> + HYB4 deviation (relative to those 0PA rates) + 1PA + 2PA, as flux.py orders them."""
        pdot, edot, _, omega_phi, _, omega_r = ydot[:6]
        p, e = y[:2]
        a_at_t = self.a + y[-1]                     # flux.py: y[-1] is delta_a (0 unless the primary evolves)
        if self.evolve_primary:
            raise NotImplementedError("evolve_primary is not implemented in SuperKludgeFlux")

        if self.deviation_included:                 # HYB4, relative to the 0PA rates still in ydot
            d = self.massratio * np.array([pdot, edot, omega_phi, omega_r]) * relative(p ** -0.5, self.dev_c)
            pdot, edot, omega_phi, omega_r = pdot + d[0], edot + d[1], omega_phi + d[2], omega_r + d[3]

        if self.evolve_1PA:                         # as flux.py: one massratio (the 0PA pdot, edot carry the other)
            pdot += self.massratio * F.pdot1PA(a_at_t, p, e, self.chi2)
            edot += self.massratio * F.edot1PA(a_at_t, p, e, self.chi2)
            omega_phi += self.massratio * F.OmegaPhi1PA(a_at_t, p, e, self.chi2)
            omega_r += self.massratio * F.Omegar1PA(a_at_t, p, e, self.chi2)

        if self.evolve_2PA:
            pdot += self.massratio ** 2 * F.pdot2PA(a_at_t, p, e, self.chi2)
            edot += self.massratio ** 2 * F.edot2PA(a_at_t, p, e, self.chi2)
            omega_phi += self.massratio ** 2 * F.OmegaPhi2PA(a_at_t, p, e, self.chi2)
            omega_r += self.massratio ** 2 * F.Omegar2PA(a_at_t, p, e, self.chi2)

        ydot[0], ydot[1], ydot[3], ydot[5] = pdot, edot, omega_phi, omega_r

    cls.modify_rhs = modify_rhs
    cls.DEVIATION_NAMES = NAMES                     # add_fixed_parameters reads dev_c from additional_args[5:9]
    cls._hyb4_installed = True
