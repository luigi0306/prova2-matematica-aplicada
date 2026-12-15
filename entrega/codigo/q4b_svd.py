"""Questão 4.2 - SVD completa e SVD econômica da imagem binária.

A = U Σ V^T. A versão completa devolve U quadrada (256 x 256); a econômica
guarda só as 128 colunas de U que se associam a valores singulares.
"""
from pathlib import Path

import numpy as np

# Pasta entrega/ (onde estão o CSV e a pasta imagens/)
pasta = Path(__file__).resolve().parents[1]
A = np.loadtxt(pasta / "imagembinaria.csv", delimiter=",")
m, n = A.shape

# SVD completa e SVD econômica
U_c, S_c, Vt_c = np.linalg.svd(A, full_matrices=True)
U_e, S_e, Vt_e = np.linalg.svd(A, full_matrices=False)

print(f"A: {A.shape}")
print(f"SVD completa:  U {U_c.shape}, S {S_c.shape}, Vt {Vt_c.shape}")
print(f"SVD econômica: U {U_e.shape}, S {S_e.shape}, Vt {Vt_e.shape}")

# Reconstrução da completa: Σ é m x n com S na diagonal
Sigma = np.zeros((m, n))
Sigma[:n, :n] = np.diag(S_c)
erro_c = np.max(np.abs(A - U_c @ Sigma @ Vt_c))

# Reconstrução da econômica: Σ já é n x n
erro_e = np.max(np.abs(A - U_e @ np.diag(S_e) @ Vt_e))

print(f"\nErro máximo de reconstrução (completa):  {erro_c:.2e}")
print(f"Erro máximo de reconstrução (econômica): {erro_e:.2e}")

# Os valores singulares são iguais; só U muda (as colunas extras não entram em A)
print(f"Max |S_completa - S_econômica|: {np.max(np.abs(S_c - S_e)):.2e}")
print(f"As {n} primeiras colunas de U coincidem? "
      f"{np.allclose(np.abs(U_c[:, :n]), np.abs(U_e))}")

# Valores singulares: o posto numérico é o número de valores acima da tolerância
tol = S_c.max() * max(A.shape) * np.finfo(float).eps
print(f"\nMaiores valores singulares: {np.round(S_c[:5], 4)}")
print(f"Posto numérico (tol = {tol:.2e}): {int(np.sum(S_c > tol))}")

# Resultado: completa U (256, 256), S (128,), Vt (128, 128); econômica
# U (256, 128), S (128,), Vt (128, 128). Erro de reconstrução ~7e-15 nas duas.
# Os valores singulares são os mesmos; posto numérico = 108.
