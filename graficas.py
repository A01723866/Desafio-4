"""Tabla resumen y gráficas del Desafío 4. Todo sale de resultados.csv.

  resumen.csv                      media ± sd por agente y escenario, % de llegadas
  graficas/llegada.png             % de corridas que llegaron vs densidad
  graficas/pasos.png               pasos de la ruta (corridas que llegaron) vs densidad
  graficas/nodos.png               nodos explorados vs densidad
  graficas/tiempo.png              tiempo vs densidad (escala log)
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (agente, color, marcador, estilo de línea, grosor): A* grueso y Q-Learning punteado
# para que se vean los dos cuando coinciden (p. ej. ambos dan la ruta óptima).
AGENTES = [("Robotito", "#e8743b", "o", "-", 1.8), ("A*", "#2a6fdb", "s", "-", 4), ("Q-Learning", "#1a9e5c", "^", "--", 1.8)]
TAMANOS = [("8x8", "Fácil 8×8"), ("15x15", "Medio 15×15"), ("25x25", "Difícil 25×25")]


def media_sd(vals):
    vals = [float(v) for v in vals if v != ""]
    if not vals:
        return None, None
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)


def resumen(filas):
    grupos = defaultdict(list)
    for f in filas:
        grupos[(f["escenario"], f["agente"])].append(f)
    salida = []
    for (esc, ag), g in grupos.items():
        ok = [f for f in g if f["llego"] == "1"]
        fila = {"escenario": esc, "tamano": g[0]["tamano"], "densidad_obstaculos": g[0]["densidad_obstaculos"],
                "agente": ag, "corridas": len(g), "llego_pct": round(100 * len(ok) / len(g), 1),
                "pasos_optimos": g[0]["pasos_optimos"]}
        for col, datos in (("pasos", ok), ("choques", g), ("nodos_explorados", g),
                           ("episodio_convergencia", ok), ("tiempo_s", g)):
            m, s = media_sd([f[col] for f in datos])
            fila[f"{col}_media"] = "" if m is None else round(m, 6 if col == "tiempo_s" else 2)
            fila[f"{col}_sd"] = "" if s is None else round(s, 6 if col == "tiempo_s" else 2)
        salida.append(fila)
    return salida


def grafica(res, metrica, titulo, ylabel, destino, log=False, optimos=False):
    fig, ejes = plt.subplots(1, 3, figsize=(13, 4), sharey=not log and metrica == "llego_pct")
    for ax, (tam, nombre) in zip(ejes, TAMANOS):
        filas_tam = [r for r in res if r["tamano"] == tam]
        for agente, color, marca, estilo, grosor in AGENTES:
            pts = sorted((float(r["densidad_obstaculos"]), r) for r in filas_tam if r["agente"] == agente)
            xs, ys, es = [], [], []
            for x, r in pts:
                if metrica == "llego_pct":
                    y, e = r["llego_pct"], 0
                else:
                    y, e = r[f"{metrica}_media"], r[f"{metrica}_sd"] or 0
                if y == "":
                    continue  # sin datos (p. ej. pasos del robotito cuando no llegó)
                xs.append(100 * x); ys.append(float(y)); es.append(float(e))
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=color, marker=marca, capsize=3, lw=grosor, ls=estilo,
                            alpha=0.55 if agente == "A*" else 1, label=agente)
        if optimos:
            pts = sorted({(float(r["densidad_obstaculos"]), int(r["pasos_optimos"])) for r in filas_tam})
            ax.plot([100 * p[0] for p in pts], [p[1] for p in pts], color="gray", ls=":", lw=1.2, label="ruta óptima")
        ax.set_title(nombre)
        ax.set_xlabel("densidad de obstáculos (%)")
        ax.grid(alpha=0.3)
        if log:
            ax.set_yscale("log")
    ejes[0].set_ylabel(ylabel)
    ejes[0].legend(fontsize=8)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(destino, dpi=150)
    plt.close(fig)
    print(destino)


def main():
    filas = list(csv.DictReader(open("resultados.csv", encoding="utf-8")))
    res = resumen(filas)
    with open("resumen.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)
    print("resumen.csv")
    Path("graficas").mkdir(exist_ok=True)
    grafica(res, "llego_pct", "Corridas que llegaron a la meta", "% de corridas que llegaron", "graficas/llegada.png")
    grafica(res, "pasos", "Pasos de la ruta (solo corridas que llegaron)", "pasos", "graficas/pasos.png", optimos=True)
    grafica(res, "nodos_explorados", "Nodos (celdas) explorados", "nodos explorados", "graficas/nodos.png")
    grafica(res, "tiempo_s", "Tiempo de cómputo (Q-Learning incluye entrenamiento)", "tiempo (s, escala log)",
            "graficas/tiempo.png", log=True)


if __name__ == "__main__":
    main()
