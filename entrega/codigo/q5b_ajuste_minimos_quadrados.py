"""Questão 5.2 - Previsão do sistema de Lorenz por mínimos quadrados (MQO).

Ajusta L = beta F, em que a coluna F_t é função não linear de L_t e L_{t+1}
é a resposta. Treino: t = 0..800. Teste: t = 801..1000, com previsão
recursiva (as features usam as previsões, não os dados reais).
"""
import numpy as np

DT = 0.01
N_ITER = 1000
T_TREINO = 800


def trajetoria(L0):
    """Devolve a matriz (N_ITER + 1) x 3 com os estados L_0, ..., L_1000."""
    L = np.zeros((N_ITER + 1, 3))
    L[0] = L0
    for t in range(N_ITER):
        x, y, z = L[t]
        U = np.array([10 * (y - x),
                      x * (28 - z) - y,
                      x * y - 8 / 3 * z])
        L[t + 1] = L[t] + DT * U
    return L


def features(estado):
    """F_t (NF = 5 <= 10), a mesma para todo t.

    Escolha: o update U é polinomial de grau 2 em (x, y, z), então
    L_{t+1} é combinação linear de x, y, z, x*z e x*y.
    """
    x, y, z = estado
    return np.array([x, y, z, x * z, x * y])


L = trajetoria([1.0, 1.0, 1.0])   # dados "reais" de L_0

# Treino: L = [L_1 ... L_800] (3 x 800) e F = [F_0 ... F_799] (NF x 800)
F_treino = np.column_stack([features(L[t]) for t in range(T_TREINO)])
L_treino = L[1:T_TREINO + 1].T

# beta (3 x NF) por mínimos quadrados: min ||L - beta F||, ou seja, F^T beta^T = L^T
beta = np.linalg.lstsq(F_treino.T, L_treino.T, rcond=None)[0].T

residuo_treino = np.linalg.norm(L_treino - beta @ F_treino) ** 2 / T_TREINO

# Teste: só L_800 é dado real; a partir daí, cada F usa a previsão anterior
L_prev = np.zeros((N_ITER - T_TREINO, 3))   # L^_801, ..., L^_1000
atual = L[T_TREINO]
for i in range(len(L_prev)):
    atual = beta @ features(atual)
    L_prev[i] = atual

# MSE do enunciado: soma de ||L^_t - L_t||^2 para t = 801..1000, dividida por 200
L_teste = L[T_TREINO + 1:]
mse = np.sum(np.linalg.norm(L_prev - L_teste, axis=1) ** 2) / len(L_teste)

np.set_printoptions(precision=6, suppress=True)
print("Features: [x, y, z, x*z, x*y]  (NF = 5)")
print("Método: mínimos quadrados via np.linalg.lstsq (SVD)")
print(f"Treino: {F_treino.shape[1]} amostras; teste: {len(L_teste)} previsões")
print("\nbeta (3 x 5):\n", beta)
print(f"\nErro quadrático médio no treino: {residuo_treino:.3e}")
print(f"MSE no teste (t = 801..1000):    {mse:.3e}")

# Resultado: beta = [[0.9, 0.1, 0, 0, 0], [0.28, 0.99, 0, -0.01, 0],
# [0, 0, 0.973333, 0, 0.01]]. MSE no teste (t = 801..1000) ~ 3.6e-23.
# O erro é desprezível porque o update de Lorenz é polinomial de grau 2,
# então as features escolhidas descrevem o passo de forma exata.
