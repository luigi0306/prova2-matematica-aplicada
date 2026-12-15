"""Questão 1 - Potes de sorvete.

Monta o sistema linear Ax = b nos volumes [p, m, g, x] (mL) e o resolve
pela decomposição LU com pivotamento (A = P L U).
"""
import numpy as np
from scipy.linalg import lu, solve_triangular

# Incógnitas: p (pequeno), m (médio), g (grande), x (máximo)
# Cada linha é uma equação do enunciado.
A = np.array([
    [2.0,  0.0, -1.0,  0.0],   # 2p = g
    [1.0,  1.0,  0.0, -1.0],   # p + m = x
    [1.0, -2.0,  1.0,  0.0],   # m = (p + g) / 2
    [1.0,  1.0,  1.0,  1.0],   # p + m + g + x = 1050 mL
])
b = np.array([0.0, 0.0, 0.0, 1050.0])

# Decomposição LU: A = P L U
P, L, U = lu(A)

# Resolve A v = b em duas etapas triangulares: L y = P^T b e U v = y
y = solve_triangular(L, P.T @ b, lower=True)
v = solve_triangular(U, y)

# Conferência: resíduo e comparação com o solver do NumPy
residuo = np.linalg.norm(A @ v - b)
dif_numpy = np.max(np.abs(v - np.linalg.solve(A, b)))

print("Matriz A:\n", A)
print("Vetor b:", b)
print("P:\n", P)
print("L:\n", L)
print("U:\n", U)
print()
for nome, vol in zip(["pequeno", "médio", "grande", "máximo"], v):
    print(f"Pote {nome}: {vol:.2f} mL")
print(f"\nSoma dos potes: {v.sum():.2f} mL")
print(f"Resíduo ||Av - b||: {residuo:.2e}")
print(f"Diferença para np.linalg.solve: {dif_numpy:.2e}")

# Resultado: pequeno = 150 mL, médio = 225 mL, grande = 300 mL, máximo = 375 mL
# (soma = 1050 mL). Resíduo ||Av - b|| = 0.
