"""Eight-order Gauss linear propagator using conjugate-shift factorization."""

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu


def tableau():
    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes, weights = (nodes+1)/2, weights/2
    matrix = np.zeros((4, 4))
    for j in range(4):
        p = np.polynomial.Polynomial.fromroots(np.delete(nodes, j))
        primitive = (p/p(nodes[j])).integ()
        matrix[:, j] = primitive(nodes) - primitive(0)
    shifts, modes = linalg.eig(matrix)
    source = linalg.solve(modes, np.ones(4))
    half = shifts.imag > 0
    vectors = modes[:, half] * source[half][None, :]
    compute = (weights @ vectors) / shifts[half]
    if np.linalg.norm(2*np.real(vectors.sum(axis=1))-1) > 1e-12:
        raise ValueError("Conjugate stage reconstruction does not reproduce constant input")
    return matrix, weights, shifts[half], vectors, compute


def dense_audit():
    A,b,shifts,V,correct = tableau()
    H = np.array([[2.,.79],[.79,12.]])
    R = np.array([[0.,-1.],[1.,0.]])
    gamma, alpha = .176, .12
    L = gamma*(R-alpha*np.eye(2))@H/(1+alpha**2)
    step, z = .28, np.array([.2,-.3])
    stages = linalg.solve(np.eye(8)-step*np.kron(A,L),np.tile(z,4)).reshape(4,2)
    shifted = np.stack([linalg.solve(np.eye(2)-step*lam*L,z) for lam in shifts])
    reconstructed = 2*np.real(V@(shifted-z)) + z
    advanced = z+2*np.real(correct@(shifted-z))
    want = z+step*b@stages@L.T
    loss = step*gamma*alpha/(1+alpha**2)*np.dot(b,np.sum((reconstructed@H)**2,axis=1))
    result = {"stage_relative":float(np.linalg.norm(reconstructed-stages)/np.linalg.norm(stages)),
              "update_relative":float(np.linalg.norm(advanced-want)/np.linalg.norm(want)),
              "energy_balance_relative":float(abs(.5*advanced@H@advanced+loss-.5*z@H@z)/(.5*z@H@z))}
    if max(result.values()) > 1e-12:
        raise FloatingPointError("Fourth-stage Gauss step and loss verification failed")
    return result


class HighGauss:
    def __init__(self, wave, dt, end_control):
        _, self.b, self.shifts, self.V, self.correct = tableau()
        self.R = wave.R
        self.terminated = bool(end_control)
        self.wave, self.dt = wave, dt
        self.alpha = np.tile(wave.alpha(end_control), 2)
        gamma = wave.gamma_ps
        self.damping = gamma*self.alpha/(1+self.alpha**2)
        self.left = (sparse.diags(gamma/(1+self.alpha**2)) @
                     (wave.R - sparse.diags(self.alpha))).tocsr()
        # Circular exchange preconditioner. It is deliberately approximate;
        # only the full tangent operator appears in A and the true residual.
        n = wave.n
        I = sparse.eye(n, format="csc", dtype=np.complex128)
        stiff = (wave.film.exchange_white + sparse.diags(wave.normal + .35)).tocsc()
        action = wave.hess
        left = self.left

        def preconditioner(minus, plus):
            def solve(values):
                a = minus.solve(values[:n]+1j*values[n:])
                b = plus.solve(values[:n]-1j*values[n:])
                return np.r_[(a+b)/2, (a-b)/(2j)]
            return solve

        self.A, self.P, self.delays = [], [], []
        for shift in self.shifts:
            step = shift*dt
            a = splu(I-1j*step*wave.gamma_ps*stiff)
            b = splu(I+1j*step*wave.gamma_ps*stiff)
            self.A.append(LinearOperator((2*n,2*n),
                matvec=lambda z, s=step:z-s*(left@action(z)),dtype=np.complex128))
            self.P.append(LinearOperator((2*n,2*n),matvec=preconditioner(a,b),dtype=np.complex128))
            self.delays.append(None)

        self.iterations = self.max_iters_step = 0
        self.maximum_residual = 0.

    def update(self, z):
        shifts, hessian = [], []
        for i, (A, P, t) in enumerate(zip(self.A,self.P,self.shifts,strict=True)):
            steps = []
            val, info = gmres(A,z,M=P,x0=z if self.delays[i] is None else self.delays[i],
                             rtol=6e-13,restart=30,maxiter=10,callback=steps.append,callback_type="pr_norm")
            q = val-z
            res = float(np.linalg.norm(A@val-z)/np.linalg.norm(z))
            if info or not np.isfinite(res) or res > self.wave.plan["gate"]["relative_linear_solve_residual"]:
                raise FloatingPointError(f"Four-stage Gauss solver info {info}, residual {res}")
            self.delays[i] = val
            shifts.append(q)
            self.iterations += len(steps)
            self.max_iters_step = max(self.max_iters_step,len(steps))
            self.maximum_residual = max(self.maximum_residual,res)
            if self.terminated:
                lam = q/(self.dt*t)
                hessian.append((-self.R@lam-self.alpha*lam)/self.wave.gamma_ps)
        step = 2*np.real(self.correct@np.stack(shifts))
        heat = None
        if self.terminated:
            y = 2*np.real(self.V@np.stack(hessian))
            heat = self.dt*self.damping*(self.b@(y*y))
        return z+step,heat


