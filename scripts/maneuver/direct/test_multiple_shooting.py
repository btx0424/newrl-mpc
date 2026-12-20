"""Check the backward pass against a dense least-squares solve on CPU."""

import unittest

import torch

from multiple_shooting import solve_blocks


class TestShooting(unittest.TestCase):
    def test_blocks(self):
        rng = torch.Generator().manual_seed(42)

        def rand(*size):
            return torch.randn(*size, dtype=torch.float64, generator=rng)

        for B, n, m in [(1, 3, 2), (4, 2, 5), (5, 6, 3)]:
            d = n + m
            L = rand(B, d, d)
            H = L.mT @ L + torch.eye(d)
            g = rand(B, d)
            F = rand(B, n, d)
            defect = rand(B, n)
            C = torch.zeros((B - 1) * n, B * d, dtype=g.dtype)
            for i in range(B - 1):
                r = slice(i * n, (i + 1) * n)
                C[r, i * d : (i + 1) * d] = F[i]
                C[r, (i + 1) * d : (i + 1) * d + n] = -torch.eye(n)
            for rho in (2.0, 250.0):
                A = torch.block_diag(*H) + rho * C.T @ C
                b = g.flatten() + rho * C.T @ defect[:-1].flatten()
                expected = -torch.linalg.solve(A[n:, n:], b[n:])
                sol = torch.zeros_like(g)
                for i, (K, M, s) in enumerate(solve_blocks(H, g, F, defect, rho)):
                    sol[i, n:] = K[:, :n] @ sol[i, :n] + K[:, n]
                    if i + 1 < B:
                        sol[i + 1, :n] = M @ (F[i] @ sol[i] + defect[i]) - s / rho
                torch.testing.assert_close(
                    sol.flatten()[n:], expected, rtol=1e-8, atol=1e-9
                )


if __name__ == "__main__":
    unittest.main()
