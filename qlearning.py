"""Desafío 3: agente que aprende con Q-Learning tabular.

El programa lee el JSON del laberinto del TestBed solo para SIMULAR el ambiente.
El agente no ve ese mapa: en cada paso solo sabe en qué celda está, qué acciones
puede intentar y la recompensa que le devolvió el ambiente.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

# Orden fijo de las acciones (índice en la tabla Q): arriba, abajo, izquierda, derecha.
ACCIONES = [(0, -1), (0, 1), (-1, 0), (1, 0)]
NOMBRES_ACCIONES = ["arriba", "abajo", "izquierda", "derecha"]

# Recompensas del desafío (crítico): -1 por moverse a una celda libre, -10 por intentar
# entrar a un obstáculo o salir del mapa (no se mueve) y +10 al llegar a la meta.
RECOMPENSAS = {"paso": -1.0, "choque": -10.0, "meta": 10.0}

HIPERPARAMETROS_DEFAULT = {
    "alpha": 0.9,
    "gamma": 0.95,
    "epsilon_inicial": 1.0,
    "epsilon_min": 0.01,
    "fraccion_decaimiento": 0.7,  # ε llega a epsilon_min en el 70% de los episodios
    "episodios": 500,
    "max_pasos": None,  # None = 4 * ancho * alto
    "semilla": 42,
}


class LaberintoInvalido(Exception):
    """El JSON del laberinto no tiene el formato esperado."""


# --------------------------------------------------------------------------- #
# Ambiente (lo único que conoce el mapa)
# --------------------------------------------------------------------------- #
def cargar_laberinto(ruta_archivo):
    with open(ruta_archivo, encoding="utf-8") as f:
        datos = json.load(f)
    try:
        ancho = int(datos["gridSize"]["x"])
        alto = int(datos["gridSize"]["y"])
        obstaculos = {(int(o["x"]), int(o["y"])) for o in datos.get("obstaculos", [])}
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


class Ambiente:
    """Simula el laberinto. El agente solo interactúa con reset() y paso()."""

    def __init__(self, ancho, alto, obstaculos, start, goal, recompensas):
        self.ancho, self.alto = ancho, alto
        self.obstaculos = obstaculos
        self.start, self.goal = start, goal
        self.r = recompensas
        self.estado = start

    def reset(self):
        self.estado = self.start
        return self.estado

    def paso(self, accion):
        """Aplica la acción. Regresa (nuevo_estado, recompensa, terminó)."""
        dx, dy = ACCIONES[accion]
        nx, ny = self.estado[0] + dx, self.estado[1] + dy
        if not (0 <= nx < self.ancho and 0 <= ny < self.alto) or (nx, ny) in self.obstaculos:
            return self.estado, self.r["choque"], False  # no se mueve
        self.estado = (nx, ny)
        if self.estado == self.goal:
            return self.estado, self.r["meta"], True
        return self.estado, self.r["paso"], False


# --------------------------------------------------------------------------- #
# Agente
# --------------------------------------------------------------------------- #
def tabla_q_vacia(ancho, alto):
    """Un valor por celda y por cada una de las 4 acciones, inicializado en 0."""
    return {(x, y): [0.0, 0.0, 0.0, 0.0] for y in range(alto) for x in range(ancho)}


def argmax(valores):
    """Índice del mayor valor; en empate gana la primera acción (orden fijo)."""
    mejor = 0
    for i in range(1, len(valores)):
        if valores[i] > valores[mejor]:
            mejor = i
    return mejor


def elegir_accion(q, estado, epsilon, rng):
    """Política ε-greedy (generador de problemas + elemento de desempeño)."""
    if rng.random() < epsilon:
        return rng.randrange(len(ACCIONES))  # explora
    valores = q[estado]
    m = max(valores)
    empatadas = [i for i, v in enumerate(valores) if v == m]
    return empatadas[0] if len(empatadas) == 1 else rng.choice(empatadas)  # explota


def actualizar_q(q, s, a, r, s2, termino, alpha, gamma):
    """Elemento de aprendizaje: Q(s,a) ← Q(s,a) + α [r + γ·max Q(s',·) − Q(s,a)]."""
    objetivo = r if termino else r + gamma * max(q[s2])
    q[s][a] += alpha * (objetivo - q[s][a])


def ruta_greedy(q, start, goal, ancho, alto, obstaculos, max_pasos):
    """Recorre desde start eligiendo siempre argmax Q (sin explorar).

    Usa las mismas reglas de movimiento del ambiente. Regresa la lista de celdas
    y True si llegó a la meta; False si se cicló, chocó en el mismo lugar o se
    le acabaron los pasos.
    """
    ruta = [start]
    visitadas = {start}
    estado = start
    for _ in range(max_pasos):
        if estado == goal:
            return ruta, True
        dx, dy = ACCIONES[argmax(q[estado])]
        nx, ny = estado[0] + dx, estado[1] + dy
        if not (0 <= nx < ancho and 0 <= ny < alto) or (nx, ny) in obstaculos:
            return ruta, False  # la mejor acción es un choque: se quedaría ahí para siempre
        estado = (nx, ny)
        if estado in visitadas:
            return ruta, False  # ciclo
        visitadas.add(estado)
        ruta.append(estado)
    return ruta, estado == goal


def entrenar(ancho, alto, obstaculos, start, goal, **hp):
    """Entrena con Q-Learning. Regresa un diccionario con todo lo necesario."""
    p = {**HIPERPARAMETROS_DEFAULT, **{k: v for k, v in hp.items() if v is not None}}
    max_pasos = p["max_pasos"] or 4 * ancho * alto
    episodios = p["episodios"]
    eps0, eps_min = p["epsilon_inicial"], p["epsilon_min"]
    # Decaimiento exponencial: ε_k = max(ε_min, ε0 · d^k), con d tal que ε llega a
    # ε_min en fraccion_decaimiento · episodios.
    n_decae = max(1, int(p["fraccion_decaimiento"] * episodios))
    decaimiento = (eps_min / eps0) ** (1 / n_decae) if eps0 > 0 and eps_min > 0 else 1.0

    rng = random.Random(p["semilla"])
    amb = Ambiente(ancho, alto, obstaculos, start, goal, RECOMPENSAS)
    q = tabla_q_vacia(ancho, alto)

    explorados = [start]  # celdas distintas en orden de primera visita
    vistos = {start}
    historial = []
    epsilon = eps0

    inicio = time.perf_counter()
    for ep in range(1, episodios + 1):
        s = amb.reset()
        total, pasos, llego = 0.0, 0, False
        while pasos < max_pasos:
            a = elegir_accion(q, s, epsilon, rng)
            s2, r, termino = amb.paso(a)  # crítico: el ambiente califica la acción
            actualizar_q(q, s, a, r, s2, termino, p["alpha"], p["gamma"])
            total += r
            pasos += 1
            if s2 not in vistos:
                vistos.add(s2)
                explorados.append(s2)
            s = s2
            if termino:
                llego = True
                break
        ruta_ep, ok = ruta_greedy(q, start, goal, ancho, alto, obstaculos, max_pasos)
        historial.append({
            "episodio": ep,
            "pasos": pasos,
            "recompensa_total": round(total, 4),
            "llego_meta": int(llego),
            "epsilon": round(epsilon, 6),
            "pasos_ruta_greedy": len(ruta_ep) - 1 if ok else -1,
        })
        epsilon = max(eps_min, epsilon * decaimiento)

    ruta, ok = ruta_greedy(q, start, goal, ancho, alto, obstaculos, max_pasos)
    tiempo = time.perf_counter() - inicio

    return {
        "q": q,
        "ruta": ruta,
        "llego": ok,
        "explorados": explorados,
        "historial": historial,
        "tiempo": tiempo,
        "convergencia": episodio_convergencia(historial, len(ruta) - 1 if ok else None),
        "hiperparametros": {**p, "max_pasos": max_pasos, "decaimiento_epsilon": decaimiento},
    }


def episodio_convergencia(historial, pasos_finales):
    """Primer episodio a partir del cual la ruta greedy ya llega a la meta con
    los pasos finales y no vuelve a cambiar hasta el final del entrenamiento."""
    if pasos_finales is None:
        return None
    conv = None
    for fila in reversed(historial):
        if fila["pasos_ruta_greedy"] != pasos_finales:
            break
        conv = fila["episodio"]
    return conv


# --------------------------------------------------------------------------- #
# Archivos
# --------------------------------------------------------------------------- #
def a_dicts(celdas):
    return [{"x": x, "y": y} for x, y in celdas]


def guardar_tabla_q(q, ruta_archivo, ancho, alto, start, goal, hiperparametros):
    datos = {
        "gridSize": {"x": ancho, "y": alto},
        "start": {"x": start[0], "y": start[1]},
        "goal": {"x": goal[0], "y": goal[1]},
        "acciones": NOMBRES_ACCIONES,
        "hiperparametros": hiperparametros,
        "q": {f"{x},{y}": vals for (x, y), vals in q.items()},
    }
    with open(ruta_archivo, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=1, ensure_ascii=False)


def cargar_tabla_q(ruta_archivo):
    with open(ruta_archivo, encoding="utf-8") as f:
        datos = json.load(f)
    q = {}
    for clave, vals in datos["q"].items():
        x, y = (int(v) for v in clave.split(","))
        q[(x, y)] = [float(v) for v in vals]
    return q, datos


def guardar_entrenamiento(historial, ruta_archivo):
    with open(ruta_archivo, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(historial[0].keys()))
        w.writeheader()
        w.writerows(historial)


def guardar_resultado(ruta, explorados, tiempo, ruta_archivo):
    resultado = {
        "algoritmo": "Q-Learning",
        "ruta": a_dicts(ruta),
        "pasos": len(ruta) - 1,
        "nodosExplorados": a_dicts(explorados),
        "tiempoMeta": tiempo,
        "tiempoRecolectables": 0,
    }
    with open(ruta_archivo, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Entrena un agente Q-Learning en un laberinto del TestBed.")
    ap.add_argument("laberinto", help="JSON del laberinto descargado del TestBed")
    ap.add_argument("-o", "--salida", help="carpeta de salida (por defecto: salidas/<nombre del laberinto>)")
    ap.add_argument("--cargar", metavar="TABLA_Q", help="no entrena: carga tabla_q.json y regenera la ruta")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--epsilon-inicial", type=float)
    ap.add_argument("--epsilon-min", type=float)
    ap.add_argument("--fraccion-decaimiento", type=float)
    ap.add_argument("--episodios", type=int)
    ap.add_argument("--max-pasos", type=int)
    ap.add_argument("--semilla", type=int)
    args = ap.parse_args()

    entrada = Path(args.laberinto)
    salida = Path(args.salida) if args.salida else Path("salidas") / entrada.stem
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
    salida.mkdir(parents=True, exist_ok=True)
    print(f"Laberinto: {entrada.name} ({ancho}x{alto}, {len(obstaculos)} obstáculos)")

    if args.cargar:
        q, datos = cargar_tabla_q(args.cargar)
        if (datos["gridSize"]["x"], datos["gridSize"]["y"]) != (ancho, alto):
            print("Error: la tabla Q es de un laberinto de otro tamaño", file=sys.stderr)
            return 2
        inicio = time.perf_counter()
        ruta, ok = ruta_greedy(q, start, goal, ancho, alto, obstaculos, 4 * ancho * alto)
        t = time.perf_counter() - inicio
        print(f"Tabla Q cargada de {args.cargar} (sin reentrenar)")
        if not ok:
            print(f"La ruta greedy NO llega a la meta (se detuvo tras {len(ruta) - 1} pasos).", file=sys.stderr)
            return 1
        print(f"Ruta aprendida: {len(ruta) - 1} pasos (recorrido en {t:.6f} s)")
        print(" -> ".join(f"({x},{y})" for x, y in ruta))
        return 0

    hp = {
        "alpha": args.alpha, "gamma": args.gamma, "epsilon_inicial": args.epsilon_inicial,
        "epsilon_min": args.epsilon_min, "fraccion_decaimiento": args.fraccion_decaimiento,
        "episodios": args.episodios, "max_pasos": args.max_pasos, "semilla": args.semilla,
    }
    res = entrenar(ancho, alto, obstaculos, start, goal, **hp)
    h = res["hiperparametros"]
    print(f"Hiperparámetros: α={h['alpha']} γ={h['gamma']} ε={h['epsilon_inicial']}→{h['epsilon_min']} "
          f"(decae en {int(h['fraccion_decaimiento'] * 100)}% de los episodios) episodios={h['episodios']} "
          f"max_pasos={h['max_pasos']} semilla={h['semilla']}")

    # Progreso resumido del entrenamiento, en bloques de 10%
    hist = res["historial"]
    bloque = max(1, len(hist) // 10)
    for i in range(0, len(hist), bloque):
        tramo = hist[i:i + bloque]
        exito = sum(f["llego_meta"] for f in tramo) / len(tramo) * 100
        prom = sum(f["pasos"] for f in tramo) / len(tramo)
        print(f"  episodios {tramo[0]['episodio']:>5}-{tramo[-1]['episodio']:<5} "
              f"ε={tramo[0]['epsilon']:.3f}  pasos prom={prom:8.1f}  llegó a la meta={exito:5.1f}%")

    guardar_entrenamiento(hist, salida / "entrenamiento.csv")
    guardar_tabla_q(res["q"], salida / "tabla_q.json", ancho, alto, start, goal, h)
    print(f"Celdas distintas visitadas en el entrenamiento: {len(res['explorados'])}")
    print(f"Tiempo (entrenamiento + recorrido final): {res['tiempo']:.4f} s")

    if not res["llego"]:
        print(f"La ruta aprendida NO llega a la meta (se detuvo tras {len(res['ruta']) - 1} pasos): "
              f"el agente no aprendió lo suficiente. Entrena más episodios o ajusta α, γ, ε.\n"
              f"No se escribió el JSON de resultado (el TestBed lo rechazaría).", file=sys.stderr)
        return 1

    guardar_resultado(res["ruta"], res["explorados"], res["tiempo"], salida / f"resultado_{entrada.stem}.json")
    print(f"Ruta aprendida: {len(res['ruta']) - 1} pasos; converge en el episodio {res['convergencia']}")
    print(f"Archivos en {salida}/: resultado_{entrada.stem}.json, entrenamiento.csv, tabla_q.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
