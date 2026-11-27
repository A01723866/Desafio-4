"""Robotito reactivo (Desafío 1) adaptado al TestBed.

Mismas reglas que A* y Q-Learning: coordenadas (x, y) desde 0 con origen arriba a la
izquierda, 4 direcciones y un movimiento por paso. El robotito no conoce el mapa:
el JSON del laberinto solo se usa para simular el ambiente.

Regla de acción:
  - si no chocó en el paso anterior -> derecha
  - si chocó -> dirección al azar entre las otras tres (sin repetir la que chocó)
  - si está en la meta -> se detiene
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

from qlearning import LaberintoInvalido, cargar_laberinto

DIRECCIONES = {"arriba": (0, -1), "abajo": (0, 1), "izquierda": (-1, 0), "derecha": (1, 0)}


def correr_robotito(ancho, alto, obstaculos, start, goal, semilla=1, max_pasos=None):
    """Regresa un diccionario con la ruta (solo celdas a las que sí se movió), si llegó,
    los intentos, los choques y el tiempo."""
    max_pasos = max_pasos or 10 * ancho * alto
    rng = random.Random(semilla)
    pos = start
    ruta = [start]
    choques = 0
    intentos = 0
    ultimo_choque = False
    ultima_dir = None

    inicio = time.perf_counter()
    while pos != goal and intentos < max_pasos:
        if ultimo_choque:
            opciones = [d for d in DIRECCIONES if d != ultima_dir]
            direccion = rng.choice(opciones)
        else:
            direccion = "derecha"
        dx, dy = DIRECCIONES[direccion]
        nuevo = (pos[0] + dx, pos[1] + dy)
        intentos += 1
        if not (0 <= nuevo[0] < ancho and 0 <= nuevo[1] < alto) or nuevo in obstaculos:
            choques += 1
            ultimo_choque = True  # un choque no cambia de celda: no se agrega a la ruta
        else:
            pos = nuevo
            ruta.append(pos)
            ultimo_choque = False
        ultima_dir = direccion
    tiempo = time.perf_counter() - inicio

    return {
        "ruta": ruta,
        "llego": pos == goal,
        "pasos": len(ruta) - 1,  # movimientos que sí cambiaron de celda
        "intentos": intentos,
        "choques": choques,
        "celdas_distintas": len(set(ruta)),
        "tiempo": tiempo,
        "max_pasos": max_pasos,
    }


def resultado_json(res):
    celdas = [{"x": x, "y": y} for x, y in res["ruta"]]
    return {
        "algoritmo": "aleatorio",
        "ruta": celdas,
        "pasos": res["pasos"],
        "nodosExplorados": celdas,  # las mismas celdas de la ruta
        "tiempoMeta": res["tiempo"],
        "tiempoRecolectables": 0,
    }


def main():
    ap = argparse.ArgumentParser(description="Robotito reactivo en un laberinto del TestBed.")
    ap.add_argument("laberinto", help="JSON del laberinto del TestBed")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--max-pasos", type=int, help="límite de intentos (por defecto 10 × ancho × alto)")
    ap.add_argument("-o", "--salida", help="JSON de resultado (por defecto resultado_robotito_<laberinto>.json)")
    args = ap.parse_args()

    entrada = Path(args.laberinto)
    try:
        ancho, alto, obstaculos, start, goal = cargar_laberinto(entrada)
    except (FileNotFoundError, json.JSONDecodeError, LaberintoInvalido) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    res = correr_robotito(ancho, alto, obstaculos, start, goal, args.semilla, args.max_pasos)
    print(f"Laberinto: {entrada.name} ({ancho}x{alto}, {len(obstaculos)} obstáculos), semilla {args.semilla}")
    print(f"Llegó: {res['llego']} | pasos: {res['pasos']} | choques: {res['choques']} | "
          f"intentos: {res['intentos']} de {res['max_pasos']} | tiempo: {res['tiempo']:.4f} s")
    if not res["llego"]:
        print("No llegó a la meta: no se escribe el JSON (el TestBed solo acepta corridas que llegaron).")
        return 1
    salida = Path(args.salida) if args.salida else entrada.with_name(f"resultado_robotito_{entrada.stem}.json")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(resultado_json(res), f, indent=2, ensure_ascii=False)
    print(f"Resultado guardado en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
