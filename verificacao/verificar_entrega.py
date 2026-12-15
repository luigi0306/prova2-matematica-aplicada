"""Verificação final da entrega (Etapa 9). Não faz parte da entrega.

Uso, a partir da raiz do projeto:  python verificacao/verificar_entrega.py
Apaga as imagens, roda os 8 scripts e confere arquivos, tamanhos e resultados.
"""
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp())
import matplotlib.image as mpimg
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
ENTREGA = RAIZ / "entrega"
CODIGOS = [
    "q1_potes_sorvete.py", "q2_autovalores.py", "q3_derivada_quarta.py",
    "q4a_plot_imagem.py", "q4b_svd.py", "q4c_reconstrucao_rank.py",
    "q5a_lorenz_borboleta.py", "q5b_ajuste_minimos_quadrados.py",
]
IMAGENS = {  # nome: (largura, altura) ou None se o tamanho é livre
    "q4a_imagem.png": (128, 256),
    "q4c_reconstrucoes.png": (512, 256),
    "q5a_lorenz_3d.png": None,
}

falhas = []


def checar(ok, descricao):
    print(f"  [{'OK' if ok else 'FALHA'}] {descricao}")
    if not ok:
        falhas.append(descricao)


def numeros(texto):
    return [float(n) for n in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", texto)]


# 1. Estrutura: apaga imagens e confere os arquivos de código
print("1. Estrutura da entrega")
for img in (ENTREGA / "imagens").glob("*"):
    img.unlink()
codigos = sorted(p.name for p in (ENTREGA / "codigo").glob("*"))
checar(codigos == sorted(CODIGOS), f"8 arquivos de código com os nomes previstos ({len(codigos)} encontrados)")

# 2. Código: sem caminhos absolutos, com cabeçalho (docstring) e sem importar outros scripts
print("2. Qualidade do código")
for nome in CODIGOS:
    fonte = (ENTREGA / "codigo" / nome).read_text(encoding="utf-8")
    arvore = ast.parse(fonte)
    checar(ast.get_docstring(arvore) is not None, f"{nome}: tem cabeçalho (docstring)")
    checar("/home/" not in fonte, f"{nome}: sem caminho absoluto")
    checar("# Resultado" in fonte, f"{nome}: tem comentário com o resultado")
    importados = {n.names[0].name.split(".")[0] if isinstance(n, ast.Import) else (n.module or "").split(".")[0]
                  for n in ast.walk(arvore) if isinstance(n, (ast.Import, ast.ImportFrom))}
    checar(not any(i.startswith("q") and i[1:2].isdigit() for i in importados), f"{nome}: não importa outros scripts")

# 3. Roda cada script a partir da raiz, sem gerar __pycache__
print("3. Execução dos scripts")
ambiente = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=tempfile.mkdtemp())
saidas = {}
for nome in CODIGOS:
    r = subprocess.run([sys.executable, f"entrega/codigo/{nome}"], cwd=RAIZ, env=ambiente,
                       capture_output=True, text=True)
    saidas[nome] = r.stdout
    checar(r.returncode == 0 and not r.stderr.strip(), f"{nome}: código de saída 0 e sem avisos/erros")
    if r.returncode != 0 or r.stderr.strip():
        print(r.stderr)

# 4. Imagens
print("4. Imagens")
imagens = sorted(p.name for p in (ENTREGA / "imagens").glob("*"))
checar(imagens == sorted(IMAGENS), f"3 imagens com os nomes previstos ({len(imagens)} encontradas)")
for nome, tam in IMAGENS.items():
    arquivo = ENTREGA / "imagens" / nome
    if not arquivo.exists():
        checar(False, f"{nome}: existe")
        continue
    img = mpimg.imread(arquivo)
    altura, largura = img.shape[:2]
    if tam:
        checar((largura, altura) == tam, f"{nome}: {largura}x{altura} px (esperado {tam[0]}x{tam[1]})")
    else:
        checar(arquivo.stat().st_size > 10_000, f"{nome}: {largura}x{altura} px, {arquivo.stat().st_size} bytes")

A = np.loadtxt(ENTREGA / "imagembinaria.csv", delimiter=",")
img = mpimg.imread(ENTREGA / "imagens" / "q4a_imagem.png")[:, :, 0]
checar(np.array_equal(img == 0, A == 1) and np.array_equal(img == 1, A == 0),
       "q4a_imagem.png: 0 = branco e 1 = preto, igual ao CSV")

painel = mpimg.imread(ENTREGA / "imagens" / "q4c_reconstrucoes.png")[:, :, 0]
U, S, Vt = np.linalg.svd(A, full_matrices=False)
erros = []
for i, k in enumerate([2, 4, 16, 32]):
    esperado = np.clip(U[:, :k] @ np.diag(S[:k]) @ Vt[:k], 0, 1)   # 0 = branco
    obtido = 1 - painel[:, i * 128:(i + 1) * 128]                  # gray_r inverte
    erros.append(np.max(np.abs(obtido - esperado)))
# Tolerância de 0.01: o PNG tem 8 bits por canal (tons quantizados)
checar(max(erros) < 0.01, f"q4c: painéis são os ranks 2, 4, 16, 32 em ordem (erro máx. {max(erros):.4f})")
dist = [np.linalg.norm(A - (1 - painel[:, i * 128:(i + 1) * 128])) for i in range(4)]
checar(all(a > b for a, b in zip(dist, dist[1:])), "q4c: erro em relação ao original cai com o rank")

# 5. Resultados numéricos
print("5. Resultados")
s1 = saidas["q1_potes_sorvete.py"]
vols = [float(v) for v in re.findall(r"Pote \w+: ([\d.]+) mL", s1)]
checar(np.allclose(vols, [150, 225, 300, 375], atol=1e-6), f"Q1: volumes {vols} = [150, 225, 300, 375] mL")
checar("lu(" in (ENTREGA / "codigo" / CODIGOS[0]).read_text(), "Q1: usa decomposição LU")

s2 = saidas["q2_autovalores.py"]
checar("<= eps * ||E||? True" in s2, "Q2: autovalores iguais a e^-2 e e^2 na precisão da máquina")
checar("e-1" in s2.split("Erro máximo")[-1] or "0.00e+00" in s2.split("Erro máximo")[-1], "Q2: P D P^-1 reproduz E")

s3 = saidas["q3_derivada_quarta.py"]
erro_max = numeros(re.search(r"Maior erro: (\S+)", s3).group(1))[0]
xs = [float(v) for v in re.findall(r"x = ([\d.]+)", s3)]
checar(abs(erro_max - 1.258288e7) / 1.258288e7 < 1e-5, f"Q3: maior erro {erro_max:.6e}")
checar(xs == [0.0, 1.0], f"Q3: ocorre em x = {xs}")
checar("[3, 4, 5]" in s3 and "(101, 101)" in s3, "Q3: M 101x101 pentadiagonal")

s4b = saidas["q4b_svd.py"]
checar("U (256, 256)" in s4b and "U (256, 128)" in s4b, "Q4.2: SVD completa (U 256x256) e econômica (U 256x128)")
checar(all(e < 1e-10 for e in numeros(" ".join(re.findall(r"reconstrução \(\w+\):\s+(\S+)", s4b)))), "Q4.2: reconstruções com erro < 1e-10")
checar("Posto numérico (tol = 3.96e-12): 108" in s4b, "Q4.2: posto numérico 108")

s4c = saidas["q4c_reconstrucao_rank.py"]
f = [float(v) for v in re.findall(r"erro de Frobenius = ([\d.]+)", s4c)]
checar(np.allclose(f, [59.93, 52.98, 31.14, 19.69], atol=0.01), f"Q4.3: erros de Frobenius {f}")

s5a = saidas["q5a_lorenz_borboleta.py"]
checar("(1001, 3) e (1001, 3)" in s5a, "Q5.1: duas trajetórias 1001x3")
d = [float(v) for v in re.findall(r"= ([\d.]+)\n", s5a)][:5]
checar(abs(d[0] - 0.0173) < 1e-3 and d[2] > 1 and max(d) > 5, f"Q5.1: distâncias crescem {d}")

s5b = saidas["q5b_ajuste_minimos_quadrados.py"]
mse = float(re.search(r"MSE no teste.*?:\s+(\S+)", s5b).group(1))
checar("NF = 5" in s5b and "800 amostras; teste: 200" in s5b, "Q5.2: NF = 5 (<= 10), treino 800, teste 200")
checar(mse < 1e-10, f"Q5.2: MSE de teste = {mse:.3e}")

# Independência entre previsão e dados reais: no loop de teste só aparece 'atual'/'beta'
fonte5b = (ENTREGA / "codigo" / "q5b_ajuste_minimos_quadrados.py").read_text()
laco = fonte5b.split("for i in range(len(L_prev)):")[1].split("\n\n")[0]
checar(re.search(r"\bL\[|L_teste|L_treino", laco) is None, "Q5.2: laço de previsão não usa dados reais")
checar("atual = L[T_TREINO]" in fonte5b, "Q5.2: previsão parte de L_800 conhecido")

# 6. Limpeza e conteúdo final
print("6. Conteúdo final de entrega/")
extras = [str(p.relative_to(ENTREGA)) for p in ENTREGA.rglob("*") if p.is_file()]
checar(len(extras) == 13 and {"imagembinaria.csv", "README.md"} <= set(extras),
       f"exatamente 13 arquivos = 8 códigos + 3 imagens + CSV + README ({len(extras)}): sem __pycache__ ou extras")
checar(not list(ENTREGA.rglob("__pycache__")), "sem __pycache__")

# 7. Simula o professor: copia só entrega/ para outra pasta e roda de lá
print("7. Execução a partir do zip extraído (cópia isolada)")
with tempfile.TemporaryDirectory() as tmp:
    copia = Path(tmp) / "entrega"
    shutil.copytree(ENTREGA, copia)
    for img in (copia / "imagens").glob("*"):
        img.unlink()
    for nome in CODIGOS:
        r = subprocess.run([sys.executable, str(copia / "codigo" / nome)], cwd=tmp, env=ambiente,
                           capture_output=True, text=True)
        checar(r.returncode == 0, f"{nome}: roda na cópia isolada (cwd diferente)")
    checar(sorted(p.name for p in (copia / "imagens").glob("*")) == sorted(IMAGENS),
           "cópia isolada: as 3 imagens foram regeneradas")

print()
if falhas:
    print(f"{len(falhas)} verificação(ões) falharam:")
    for f_ in falhas:
        print("  -", f_)
    sys.exit(1)
print("Todas as verificações passaram.")
