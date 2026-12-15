"""Questão 4.3 - Reconstruções de rank 2, 4, 16 e 32 da imagem.

Usa a SVD econômica: A_k = U[:, :k] diag(S[:k]) Vt[:k, :]. As quatro
reconstruções são colocadas lado a lado em uma imagem de 256 x (128*4) pixels.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Pasta entrega/ (onde estão o CSV e a pasta imagens/)
pasta = Path(__file__).resolve().parents[1]
A = np.loadtxt(pasta / "imagembinaria.csv", delimiter=",")
U, S, Vt = np.linalg.svd(A, full_matrices=False)

ranks = [2, 4, 16, 32]   # ordem crescente, da esquerda para a direita
reconstrucoes = []
for k in ranks:
    A_k = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]
    reconstrucoes.append(A_k)

    # Erro de Frobenius = raiz da soma dos quadrados dos valores singulares descartados
    erro = np.linalg.norm(A - A_k)
    energia = np.sum(S[:k] ** 2) / np.sum(S ** 2)
    print(f"Rank {k:2d}: erro de Frobenius = {erro:.2f}, energia retida = {energia:.1%}")

# Imagem única 256 x 512. Valores limitados a [0, 1] e mesmo mapa da Q4.1
# (0 = branco, 1 = preto); os tons de cinza são mantidos.
painel = np.clip(np.hstack(reconstrucoes), 0, 1)
destino = pasta / "imagens" / "q4c_reconstrucoes.png"
plt.imsave(destino, painel, cmap="gray_r", vmin=0, vmax=1)

print(f"\nImagem {painel.shape[0]} x {painel.shape[1]} salva em: {destino.relative_to(pasta)}")

# Resultado (erro de Frobenius / energia retida):
# rank 2: 59.93 / 59.8%; rank 4: 52.98 / 68.6%; rank 16: 31.14 / 89.2%;
# rank 32: 19.69 / 95.7%. Imagem final de 256 x 512 px.
