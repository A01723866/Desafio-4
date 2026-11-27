import argparse
import heapq
import json
import sys
import time
from itertools import count
from pathlib import Path

# Orden fijo en que se generan los vecinos: arriba, abajo, izquierda, derecha.
DIRECCIONES = [(0, -1), (0, 1), (-1, 0), (1, 0)]


class LaberintoInvalido(Exception):
    """El JSON del laberinto no tiene el formato esperado."""


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def cargar_laberinto(ruta_archivo):
    with open(ruta_archivo, encoding="utf-8") as f:
        datos = json.load(f)

    try:
        ancho = int(datos["gridSize"]["x"])
        alto = int(datos["gridSize"]["y"])
        obstaculos = {(int(obstaculo["x"]), int(obstaculo["y"])) for obstaculo in datos.get("obstaculos", [])}
        start = (int(datos["start"]["x"]), int(datos["start"]["y"]))
        goal = (int(datos["goal"]["x"]), int(datos["goal"]["y"]))
    except (KeyError, TypeError, ValueError) as e:
        raise LaberintoInvalido(f"falta un campo o tiene un valor inválido ({e})") from e

    if ancho <= 0 or alto <= 0:
        raise LaberintoInvalido(f"gridSize inválido: {ancho}x{alto}")
    for nombre, celda in (("start", start), ("goal", goal)):
        if not (0 <= celda[0] < ancho and 0 <= celda[1] < alto):
            raise LaberintoInvalido(f"{nombre} {celda} está fuera del grid {ancho}x{alto}")
        if celda in obstaculos:
            raise LaberintoInvalido(f"{nombre} {celda} está sobre un obstáculo")

    return ancho, alto, obstaculos, start, goal


def vecinos(celda, ancho, alto, obstaculos):
    x, y = celda
    for dx, dy in DIRECCIONES:
        nx, ny = x + dx, y + dy 
        if 0 <= nx < ancho and 0 <= ny < alto and (nx, ny) not in obstaculos: 
            yield (nx, ny)


def a_estrella(ancho, alto, obstaculos, start, goal):
    """Búsqueda A* con f(n) = g(n) + h(n), h = Manhattan.

    Regresa (ruta, explorados). ruta es None si no existe camino.

    Desempate en la lista abierta (heap ordenado por la tupla):
      1. menor f
      2. a igual f, menor h (el nodo que se estima más cerca de la meta)
      3. a igual f y h, el que entró primero a la lista abierta (FIFO)
    """
    contador = count()
    h0 = manhattan(start, goal)
    abierta = [(h0, h0, next(contador), start)] # (f, h, contador, celda)
    g = {start: 0}
    padre = {start: None}
    cerrada = set()
    explorados = []

    while abierta:
        _, _, _, actual = heapq.heappop(abierta)
        if actual in cerrada: # nodo ya explorado
            continue
        cerrada.add(actual)
        explorados.append(actual)

        if actual == goal:
            return reconstruir_ruta(padre, goal), explorados

        for vecino in vecinos(actual, ancho, alto, obstaculos):
            if vecino in cerrada:
                continue # nodo ya explorado
            g_nuevo = g[actual] + 1
            if g_nuevo < g.get(vecino, float("inf")): # si el nuevo camino es mejor que el anterior
                g[vecino] = g_nuevo
                padre[vecino] = actual
                h = manhattan(vecino, goal) # heurística
                heapq.heappush(abierta, (g_nuevo + h, h, next(contador), vecino))

    return None, explorados


def reconstruir_ruta(padre, goal):
    ruta = []
    celda = goal
    while celda is not None:
        ruta.append(celda)
        celda = padre[celda]
    ruta.reverse()
    return ruta


def a_dicts(celdas):
    return [{"x": x, "y": y} for x, y in celdas]


def main():
    parser = argparse.ArgumentParser(
        description="Resuelve un laberinto del TestBed con A* (heurística Manhattan)."
    )
    parser.add_argument("laberinto", help="JSON del laberinto descargado del TestBed")
    parser.add_argument(
        "-o", "--salida",
        help="archivo de resultado (por defecto: resultado_<nombre del laberinto>.json)",
    )
    args = parser.parse_args()

    entrada = Path(args.laberinto)
    salida = Path(args.salida) if args.salida else entrada.with_name(f"resultado_{entrada.stem}.json")

    try:
        ancho, alto, obstaculos, start, goal = cargar_laberinto(entrada)
    except FileNotFoundError:
        print(f"Error: no existe el archivo {entrada}", file=sys.stderr)
        return 2
    except json.JSONDecodeError as e:
        print(f"Error: {entrada} no es un JSON válido ({e})", file=sys.stderr)
        return 2
    except LaberintoInvalido as e:
        print(f"Error: laberinto inválido: {e}", file=sys.stderr)
        return 2

    inicio = time.perf_counter()
    ruta, explorados = a_estrella(ancho, alto, obstaculos, start, goal)
    tiempo = time.perf_counter() - inicio

    if ruta is None:
        print(
            f"No existe ruta de start {start} a goal {goal}: la meta está encerrada.\n"
            f"A* exploró las {len(explorados)} celdas alcanzables y agotó la lista abierta.\n"
            f"No se escribió archivo de resultado.",
            file=sys.stderr,
        )
        return 1

    resultado = {
        "algoritmo": "A*",
        "ruta": a_dicts(ruta),
        "pasos": len(ruta) - 1,
        "nodosExplorados": a_dicts(explorados),
        "tiempoMeta": tiempo,
        "tiempoRecolectables": 0,
    }
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    print(f"Laberinto: {entrada.name} ({ancho}x{alto}, {len(obstaculos)} obstáculos)")
    print(f"Ruta encontrada: {resultado['pasos']} pasos")
    print(f"Nodos explorados: {len(explorados)}")
    print(f"Tiempo: {tiempo:.6f} s")
    print(f"Resultado guardado en {salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
