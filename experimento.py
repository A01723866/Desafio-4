"""Desafío 4: compara Robotito, A* y Q-Learning en los mismos laberintos.

Escenarios: 3 tamaños (Fácil 8x8, Medio 15x15, Difícil 25x25) × 3 densidades
(base del TestBed, +10 y +20 puntos de obstáculos) = 9 laberintos.
Corridas: A* 1 vez por escenario (es determinista); Robotito y Q-Learning con
las semillas 1 a 10 en cada escenario. 9 × (1 + 10 + 10) = 189 corridas.

Escribe:
  resultados.csv           una fila por corrida
  resultados_json/<escenario>/resultado_<agente>.json   JSON para el TestBed
"""

import csv
import json
import time
from pathlib import Path

from astar import a_estrella
from qlearning import cargar_laberinto, entrenar, guardar_resultado
from robotito import correr_robotito, resultado_json

ESCENARIOS = [
    (f"laberinto_{tam}{sufijo}", tam, extra)
    for tam in ("Facil", "Medio", "Dificil")
    for sufijo, extra in (("", "base"), ("_+10", "+10"), ("_+20", "+20"))
]
SEMILLAS = range(1, 11)
QL = {"alpha": 0.9, "gamma": 0.95, "episodios": 500}  # configuración final del Desafío 3
LIMITE_ROBOTITO = 10  # × ancho × alto intentos

COLUMNAS = ["agente", "escenario", "tamano", "densidad_extra", "densidad_obstaculos", "semilla", "llego",
            "pasos", "pasos_optimos", "choques", "nodos_explorados", "episodios_entrenamiento",
            "episodio_convergencia", "tiempo_s"]


def a_dicts(celdas):
    return [{"x": x, "y": y} for x, y in celdas]


def main():
    filas = []
    salida_json = Path("resultados_json")
    for archivo, tam, extra in ESCENARIOS:
        ancho, alto, obs, start, goal = cargar_laberinto(Path("laberintos") / f"{archivo}.json")
        densidad = round(len(obs) / (ancho * alto), 3)
        base = {"escenario": archivo.replace("laberinto_", ""), "tamano": f"{ancho}x{alto}",
                "densidad_extra": extra, "densidad_obstaculos": densidad}
        carpeta = salida_json / base["escenario"]
        carpeta.mkdir(parents=True, exist_ok=True)

        # A*: determinista, una corrida
        t0 = time.perf_counter()
        ruta, explorados = a_estrella(ancho, alto, obs, start, goal)
        t = time.perf_counter() - t0
        optimos = len(ruta) - 1
        filas.append({**base, "agente": "A*", "semilla": "", "llego": 1, "pasos": optimos,
                      "pasos_optimos": optimos, "choques": 0, "nodos_explorados": len(explorados),
                      "episodios_entrenamiento": "", "episodio_convergencia": "", "tiempo_s": round(t, 6)})
        json.dump({"algoritmo": "A*", "ruta": a_dicts(ruta), "pasos": optimos,
                   "nodosExplorados": a_dicts(explorados), "tiempoMeta": t, "tiempoRecolectables": 0},
                  open(carpeta / "resultado_astar.json", "w", encoding="utf-8"), indent=2)

        for semilla in SEMILLAS:
            # Robotito
            r = correr_robotito(ancho, alto, obs, start, goal, semilla, LIMITE_ROBOTITO * ancho * alto)
            filas.append({**base, "agente": "Robotito", "semilla": semilla, "llego": int(r["llego"]),
                          "pasos": r["pasos"], "pasos_optimos": optimos, "choques": r["choques"],
                          "nodos_explorados": r["celdas_distintas"], "episodios_entrenamiento": "",
                          "episodio_convergencia": "", "tiempo_s": round(r["tiempo"], 6)})
            if r["llego"] and not (carpeta / "resultado_robotito.json").exists():
                json.dump(resultado_json(r), open(carpeta / "resultado_robotito.json", "w", encoding="utf-8"),
                          indent=2)

            # Q-Learning
            q = entrenar(ancho, alto, obs, start, goal, semilla=semilla, **QL)
            filas.append({**base, "agente": "Q-Learning", "semilla": semilla, "llego": int(q["llego"]),
                          "pasos": len(q["ruta"]) - 1 if q["llego"] else "", "pasos_optimos": optimos,
                          "choques": 0, "nodos_explorados": len(q["explorados"]),
                          "episodios_entrenamiento": QL["episodios"],
                          "episodio_convergencia": q["convergencia"] or "", "tiempo_s": round(q["tiempo"], 6)})
            if semilla == 1 and q["llego"]:
                guardar_resultado(q["ruta"], q["explorados"], q["tiempo"], carpeta / "resultado_qlearning.json")
        print(f"{base['escenario']:<14} densidad {densidad:.1%}: listo")

    with open("resultados.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNAS)
        w.writeheader()
        w.writerows(filas)
    print(f"{len(filas)} corridas guardadas en resultados.csv")


if __name__ == "__main__":
    main()
