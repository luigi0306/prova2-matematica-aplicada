"""Questão 4.1 - Plot da imagem binária.

Lê imagembinaria.csv (256 x 128), mostra 0 como pixel branco e 1 como preto,
e salva a imagem com a mesma resolução da matriz (1 pixel por elemento).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# O que a imagem representa: uma grade de 8 linhas x 4 colunas de ícones
# pretos (emojis) de 32x32 pixels: carinhas (sorrindo, piscando, surpresa,
# brava), coração inteiro e partido, polegar para cima, sinal de paz, estrela,
# lua, sol, nuvem, raio, fogo, gota, floco de neve, árvore, flor, gato, peixe,
# maçã, pizza, cerejas, copo, nota musical, casa, coroa e um "check".

# Pasta entrega/ (onde estão o CSV e a pasta imagens/)
pasta = Path(__file__).resolve().parents[1]
A = np.loadtxt(pasta / "imagembinaria.csv", delimiter=",")
assert A.shape == (256, 128), A.shape

# gray_r: 0 vira branco e 1 vira preto
destino = pasta / "imagens" / "q4a_imagem.png"
plt.imsave(destino, A, cmap="gray_r", vmin=0, vmax=1)

print(f"Matriz lida: {A.shape[0]} x {A.shape[1]} (altura x largura)")
print(f"Valores distintos: {np.unique(A)}")
print(f"Imagem salva em: {destino.relative_to(pasta)}")

# Resultado: imagem 128 x 256 px (largura x altura) em entrega/imagens/q4a_imagem.png.
