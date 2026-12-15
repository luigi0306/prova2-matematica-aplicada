"""Questão 3 - Quarta derivada por diferenças finitas.

Monta a matriz pentadiagonal M tal que q = M y e compara q com a quarta
derivada exata de f(x) = sin(2*pi*x) no intervalo [0, 1], com h = 0.01.
"""
import numpy as np

h = 0.01
x = np.arange(101) * h   # 0, 0.01, ..., 1 (N = 101 pontos)
N = len(x)

# Matriz pentadiagonal: coeficientes [1, -4, 6, -4, 1] / h^4.
# Os pontos fora de [x_1, x_N] valem 0, então basta cortar a matriz nas bordas.
coeficientes = [1, -4, 6, -4, 1]
M = sum(np.diag(np.full(N - abs(k), c), k)
        for k, c in zip(range(-2, 3), coeficientes)) / h**4

# Aproximação numérica e derivada exata: f''''(x) = (2*pi)^4 sin(2*pi*x)
y = np.sin(2 * np.pi * x)
q = M @ y
exata = (2 * np.pi) ** 4 * np.sin(2 * np.pi * x)

# Erro absoluto em cada ponto
erro = np.abs(q - exata)
erro_max = erro.max()

# O erro máximo pode se repetir (simetria): lista todos os pontos praticamente empatados
empatados = np.flatnonzero(erro >= erro_max * (1 - 1e-6))

print(f"M: {M.shape}, elementos não nulos por linha: {sorted({int(n) for n in np.count_nonzero(M, axis=1)})}")
print(f"Maior erro: {erro_max:.6e}")
for i in empatados:
    print(f"  ocorre em i = {i + 1}, x = {x[i]:.2f}  (erro = {erro[i]:.6e})")

# Erro no interior, sem os 2 pontos de cada borda
print(f"Maior erro no interior (x de 0.02 a 0.98): {erro[2:-2].max():.4f}")

# O erro enorme nas bordas vem da hipótese artificial f = 0 fora do domínio.
# No interior sobra só o erro de truncamento, ~ (h^2/6) * f^(6) = 1.03 no máximo.

# Resultado: maior erro = 1.258288e+07, em x = 0.00 e (empatado, por simetria)
# em x = 1.00. No interior (x de 0.02 a 0.98) o maior erro é 1.0252.
