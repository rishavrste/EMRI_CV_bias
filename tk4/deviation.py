"""The TK4 deviation and how it reaches SuperKludge's trajectory ODE.

For X in (pdot, edot, Omega_phi, Omega_r), with v = p^-1/2, eta = m1 m2 / (m1 + m2)^2 and X_0PA the template's own
0PA rate at the same (p, e):

    pdot      += eta * pdot_0PA      * (c_p  v + K v^4)
    edot      += eta * edot_0PA      * (c_e  v + K v^4)
    Omega_phi += eta * Omega_phi_0PA * (c_Om v + K v^4)
    Omega_r   += eta * Omega_r_0PA   * (c_Om v + K v^4)

Four coefficients, additional_args[5:9] = (c_p, c_e, c_Om, K); all four at zero is plain 0PA.

install() puts this form into few's SuperKludgeFlux when the grid's config.py is imported, so every waveform, SEF
derivative and CPU trajectory in this branch uses it. flux.py itself is not edited: install() replaces
SuperKludgeFlux.modify_rhs with the version below, which adds the 0PA-relative TK4 deviation and then the 1PA / 2PA
corrections exactly as flux.py does. It needs a SuperKludge_r branch whose 0PA and 1PA rates are those of PN_v_3
(config.SUPERKLUDGE_BRANCH; checked by env.check_branch before any run).
"""
import numpy as np

NAMES = ("c_p", "c_e", "c_Om", "K")                 # additional_args[5:9]
EQUATION = "X += η X_0PA (c_X v + K v⁴),  c_Omphi = c_Omr = c_Om,  v = p^-1/2"
SLOTS = (0, 1, 3, 5)                                 # pdot, edot, Omega_phi, Omega_r in the ODE right-hand side


def relative(v, c):
    """The relative corrections (pdot, edot, Omega_phi, Omega_r) / (eta X_0PA) at v, for c = (c_p, c_e, c_Om, K).
    Shape (4,) for scalar v, (4, n) for an array."""
    c_p, c_e, c_om, k = (float(x) for x in c)
    v = np.asarray(v, dtype=float)
    lin = np.array([c_p, c_e, c_om, c_om]).reshape((4,) + (1,) * v.ndim)
    return lin * v + k * v ** 4


def design(v):
    """The four basis functions of TK4 along v, shape (4 coefficients, 4 rates, len(v)): relative(v, c) = c @ design."""
    return np.array([relative(v, e) for e in np.eye(4)])


def install():
    """Replace SuperKludgeFlux.modify_rhs and DEVIATION_NAMES with the TK4 versions (once per process)."""
    import few.trajectory.ode.flux as F

    cls = F.SuperKludgeFlux
    if getattr(cls, "_tk4_installed", False):
        return

    def modify_rhs(self, ydot, y, **kwargs):
        """0PA rates in ydot -> + TK4 deviation (relative to those 0PA rates) + 1PA + 2PA, as flux.py orders them."""
        pdot, edot, _, omega_phi, _, omega_r = ydot[:6]
        p, e = y[:2]
        a_at_t = self.a + y[-1]                     # flux.py: y[-1] is delta_a (0 unless the primary evolves)
        if self.evolve_primary:
            raise NotImplementedError("evolve_primary is not implemented in SuperKludgeFlux")

        if self.deviation_included:                 # TK4, relative to the 0PA rates still in ydot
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
    cls._tk4_installed = True
