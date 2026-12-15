"""Questão 5.1 - Efeito borboleta no sistema de Lorenz (tempo discreto).

L_{t+1} = L_t + dt * U_t, com
U = [10 (y - x),  x (28 - z) - y,  x y - (8/3) z] e dt = 0.01.
Compara duas condições iniciais próximas em 1000 iterações.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DT = 0.01
N_ITER = 1000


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


L = trajetoria([1.0, 1.0, 1.0])
L_linha = trajetoria([1.01, 1.01, 1.01])

# Distância entre as trajetórias em alguns instantes: cresce com o tempo (caos)
print(f"Matrizes de trajetória: {L.shape} e {L_linha.shape}")
for t in [0, 250, 500, 750, 1000]:
    print(f"t = {t:4d}: ||L_t - L'_t|| = {np.linalg.norm(L[t] - L_linha[t]):.4f}")

# Gráfico 3D com as duas trajetórias no mesmo eixo
fig = plt.figure(figsize=(8, 7))
ax = fig.add_subplot(projection="3d")
ax.plot(*L.T, color="tab:blue", lw=1, label="L0 = [1, 1, 1]")
ax.plot(*L_linha.T, color="tab:red", lw=1, label="L0' = [1.01, 1.01, 1.01]")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
ax.set_title("Sistema de Lorenz: efeito borboleta (1000 iterações)")
ax.legend()

# Pasta entrega/ (onde estão o CSV e a pasta imagens/)
pasta = Path(__file__).resolve().parents[1]
destino = pasta / "imagens" / "q5a_lorenz_3d.png"
fig.savefig(destino, dpi=150, bbox_inches="tight")
print(f"\nImagem salva em: {destino.relative_to(pasta)}")

# Resultado: ||L_t - L'_t|| = 0.0173 (t = 0), 1.58 (t = 250), 1.96 (t = 500),
# 9.70 (t = 750) e 7.56 (t = 1000): partindo de estados próximos, as
# trajetórias se afastam (efeito borboleta).
