from math import sqrt as msqrt

import ngsolve as ngs

import user_settings as params
from Limiter import Limiter


class Solver:
    """Newton solver with three-step adaptive time-stepping for CHNS.

    Attributes
    ----------
    fes            : ProductFESpace
    a              : BilinearForm   nonlinear spatial form
    b              : BilinearForm   mass matrix
    mesh           : ngsolve.Mesh
    dt             : ngsolve.Parameter  shared with the weak form
    s              : GridFunction   current solution
    sold           : GridFunction   previous time-step solution
    reassemble_b   : bool           set True for AGG (variable density mass matrix)
    """

    def __init__(self, fes : ngs.comp.FESpace, a : ngs.comp.BilinearForm,
                 b : ngs.comp.BilinearForm, mesh : ngs.comp.Mesh,
                 dt : ngs.fem.Parameter, gf_sold : ngs.comp.GridFunction = None):
        """
        Parameters
        ----------
        gf_sold : GridFunction, optional
            Pre-allocated sold GridFunction.  Pass the same object that was given
            to ModelAGG so that b's variable-density coefficient stays in sync.
            If None, a fresh GridFunction is created internally.
        """
        self.fes  = fes
        self.a    = a
        self.b    = b
        self.mesh = mesh
        self.dt   = dt

        self.s    = ngs.GridFunction(fes)
        self.sold = gf_sold if gf_sold is not None else ngs.GridFunction(fes)

        self.mstar = self.b.mat.CreateMatrix()
        self.rhs   = self.s.vec.CreateVector()
        self.As    = self.s.vec.CreateVector()
        self.w     = self.s.vec.CreateVector()

        self._s_save  = self.s.vec.CreateVector()
        self._s_mid   = self.s.vec.CreateVector()
        self._s_full  = self.s.vec.CreateVector()
        self._gf_full = ngs.GridFunction(fes)

        # Set True for AGG model — b depends on c_old and must be reassembled
        # at the start of each sub-step after sold is updated.
        self.reassemble_b = False

        #self._limiter = Limiter(mesh, bounds=(-1, 1))

    # ------------------------------------------------------------------
    #  Low-level helpers
    # ------------------------------------------------------------------

    def _build_invmat(self) -> object:
        self.a.AssembleLinearization(self.s.vec)
        self.mstar.AsVector().data = (self.b.mat.AsVector()
                                      + self.a.mat.AsVector())
        return self.mstar.Inverse(freedofs=self.fes.FreeDofs())

    def _newton_step(self, invmat : object) -> float:
        self.rhs.data  = self.b.mat * self.sold.vec
        self.rhs.data -= self.b.mat * self.s.vec
        self.a.Apply(self.s.vec, self.As)
        self.rhs.data -= self.As
        self.w.data    = invmat * self.rhs
        self.s.vec.data += self.w
        wnorm = self.w.Norm()
        print("|w| = {:7.3e} ".format(wnorm), end="")
        return wnorm

    # ------------------------------------------------------------------
    #  One Newton solve from a given old-state vector
    # ------------------------------------------------------------------

    def _do_step(self, s_old_vec : object, dt_val : float, label : str = "") -> tuple:
        self.dt.Set(dt_val)
        self.sold.vec.data = s_old_vec
        self.s.vec.data    = s_old_vec

        # Reassemble b when the mass matrix depends on the solution (AGG model).
        # sold has just been set to c_old, so b.Assemble() picks up the correct
        # lagged density rho(c_old) via the GridFunction coefficient in b.
        with ngs.TaskManager():
            if self.reassemble_b:
                self.b.Assemble()
            invmat = self._build_invmat()

        wnorm = float('inf')
        its   = 0
        while wnorm > params.newton_tol and its < params.newton_maxits:
            with ngs.TaskManager():
                wnorm = self._newton_step(invmat)
            its += 1

        #self._limiter.apply(self.s.components[2])

        converged = wnorm <= params.newton_tol
        tag       = "[{:s}] ".format(label) if label else ""
        status    = "OK" if converged else "FAIL"
        print("    {:s}Newton: {:2d} its  |delta| = {:.2e}  {:s}".format(
              tag, its, wnorm, status))
        return wnorm, its, converged

    # ------------------------------------------------------------------
    #  Three-step adaptive implicit-Euler step
    # ------------------------------------------------------------------

    def adaptive_step(self, dt : float) -> tuple:
        """One adaptive time step using the three-step error estimator.

        Returns
        -------
        accepted    : bool
        dt_new      : float
        local_error : float
        total_its   : int
        """
        self._s_save.data = self.s.vec

        _, its, conv = self._do_step(self._s_save, dt, label="full  ")
        total_its = its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            print("  REJECTED (Newton fail, full step)  dt_new = {:.2e}".format(dt_new))
            return False, dt_new, float('inf'), total_its

        self._s_full.data      = self.s.vec
        self._gf_full.vec.data = self.s.vec

        dt_half = dt * 0.5
        _, its, conv = self._do_step(self._s_save, dt_half, label="half-1")
        total_its += its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            print("  REJECTED (Newton fail, half-step 1)  dt_new = {:.2e}".format(dt_new))
            return False, dt_new, float('inf'), total_its

        self._s_mid.data = self.s.vec

        _, its, conv = self._do_step(self._s_mid, dt_half, label="half-2")
        total_its += its
        if not conv:
            self.s.vec.data = self._s_save
            dt_new = max(dt * 0.5, params.dt_min)
            print("  REJECTED (Newton fail, half-step 2)  dt_new = {:.2e}".format(dt_new))
            return False, dt_new, float('inf'), total_its

        diff_c      = self._gf_full.components[2] - self.s.components[2]
        local_error = msqrt(ngs.Integrate(diff_c ** 2, self.mesh))

        scale  = (params.local_tol / (2.0 * local_error + 1e-30)) ** 0.5
        scale  = min(max(scale, 0.3), 2.0)
        dt_new = 0.9 * dt * scale
        dt_new = min(max(dt_new, params.dt_min), params.dt_max)

        if local_error > params.local_tol:
            self.s.vec.data = self._s_save
            print("  REJECTED  err_c = {:.2e}  tol = {:.2e}  dt_new = {:.2e}".format(
                  local_error, params.local_tol, dt_new))
            return False, dt_new, local_error, total_its
        else:
            print("  ACCEPTED  err_c = {:.2e}  tol = {:.2e}  dt_new = {:.2e}".format(
                  local_error, params.local_tol, dt_new))
            return True, dt_new, local_error, total_its
