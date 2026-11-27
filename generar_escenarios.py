"""Genera las variantes de densidad de los laberintos asignados del TestBed.

Para cada laberinto base (Fácil 8x8, Medio 15x15, Difícil 25x25) crea dos variantes
agregando obstáculos al azar: +10 y +20 puntos porcentuales de densidad. Cada
obstáculo nuevo solo se acepta si sigue existiendo un camino de start a goal.
La semilla es fija, así que siempre se generan los mismos laberintos.
"""

import json
import random
from collections import deque
from pathlib import Path

CARPETA = Path("laberintos")
BASES = ["Facil", "Medio", "Dificil"]
EXTRAS = [0.10, 0.20]
SEMILLA = 2026


def hay_camino(ancho, alto, obstaculos, start, goal):
    vistos = {start}
    cola = deque([start])
    while cola:
        x, y = cola.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            n = (x + dx, y + dy)
            if 0 <= n[0] < ancho and 0 <= n[1] < alto and n not in obstaculos and n not in vistos:
                vistos.add(n)
                cola.append(n)
    return False


def main():
    rng = random.Random(SEMILLA)
    for nombre in BASES:
        datos = json.load(open(CARPETA / f"laberinto_{nombre}.json", encoding="utf-8"))
        ancho, alto = datos["gridSize"]["x"], datos["gridSize"]["y"]
        start = (datos["start"]["x"], datos["start"]["y"])
        goal = (datos["goal"]["x"], datos["goal"]["y"])
        obstaculos = {(o["x"], o["y"]) for o in datos["obstaculos"]}
        base = len(obstaculos)
        libres = [(x, y) for y in range(alto) for x in range(ancho)
                  if (x, y) not in obstaculos and (x, y) not in (start, goal)]
        rng.shuffle(libres)
        for extra in EXTRAS:
            objetivo = base + round(extra * ancho * alto)
            for celda in libres:
                if len(obstaculos) >= objetivo:
                    break
                if celda in obstaculos:
                    continue
                obstaculos.add(celda)
                if not hay_camino(ancho, alto, obstaculos, start, goal):
                    obstaculos.remove(celda)  # bloquearía la meta: no se agrega
            variante = {
                "gridSize": {"x": ancho, "y": alto},
                "obstaculos": [{"x": x, "y": y} for x, y in sorted(obstaculos)],
                "recolectables": [],
                "start": datos["start"],
                "goal": datos["goal"],
            }
            destino = CARPETA / f"laberinto_{nombre}_+{int(extra * 100)}.json"
            json.dump(variante, open(destino, "w", encoding="utf-8"), indent=2)
            print(f"{destino.name}: {len(obstaculos)} obstáculos ({len(obstaculos) / (ancho * alto):.1%})")


if __name__ == "__main__":
    main()
