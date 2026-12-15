"""Questão 2 - Autovalores, autovetores e diagonalização.

E = 1/2 [[e^2 + e^-2, e^2 - e^-2], [e^2 - e^-2, e^2 + e^-2]]
Analiticamente, E = [[cosh 2, sinh 2], [sinh 2, cosh 2]], com
autovalores e^2 (autovetor (1, 1)/sqrt(2)) e e^-2 (autovetor (1, -1)/sqrt(2)).
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)

# Matriz E do enunciado
a, b = np.exp(2), np.exp(-2)
E = 0.5 * np.array([[a + b, a - b],
                    [a - b, a + b]])

# E é simétrica: eigh devolve autovalores reais e autovetores ortonormais (colunas de P)
autovalores, P = np.linalg.eigh(E)

# Ordem crescente, para comparar com [e^-2, e^2]
ordem = np.argsort(autovalores)
autovalores, P = autovalores[ordem], P[:, ordem]

# Compara com os valores esperados, em relação à precisão da máquina
esperados = np.array([b, a])
eps = np.finfo(float).eps
dif_rel = np.abs(autovalores - esperados) / esperados
print("Autovalores calculados:", autovalores)
print("Esperados [e^-2, e^2]: ", esperados)
print("Diferença absoluta:    ", np.array2string(np.abs(autovalores - esperados), formatter={"float": "{:.2e}".format}))
print("Diferença relativa:    ", np.array2string(dif_rel, formatter={"float": "{:.2e}".format}))
print(f"Precisão da máquina (eps): {eps:.2e}")
# Erro de autovalores é da ordem de eps * ||E||, não de eps * |λ| (o menor é afetado pelo maior)
print("Diferença absoluta <= eps * ||E||?",
      bool(np.all(np.abs(autovalores - esperados) <= eps * np.linalg.norm(E, 2))))

# Diagonalização: E = P D P^-1
D = np.diag(autovalores)
P_inv = np.linalg.inv(P)
print("\nAutovetores (colunas de P):\n", P)
print("D:\n", D)
print("P^-1:\n", P_inv)

# Conferência: P D P^-1 deve reproduzir E
reconstruida = P @ D @ P_inv
print("\nP D P^-1:\n", reconstruida)
print(f"Erro máximo |E - P D P^-1|: {np.max(np.abs(E - reconstruida)):.2e}")

# Resultado: autovalores e^-2 = 0.135335 e e^2 = 7.389056, com diferença
# absoluta <= 3.3e-16 (da ordem de eps * ||E||). Autovetores: (-1, 1)/sqrt(2) e
# (1, 1)/sqrt(2), os sinais podem variar. E = P D P^-1 com erro máximo 0.
