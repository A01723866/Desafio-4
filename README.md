# Desafío 4: comparación de Robotito, A* y Q-Learning

Los tres agentes corren en los mismos laberintos del TestBed y con las mismas reglas:
coordenadas (x, y) desde 0 con origen arriba a la izquierda, 4 direcciones y un
movimiento por paso.

| Archivo | Qué es |
|---|---|
| `robotito.py` | Robotito reactivo del Desafío 1 adaptado al TestBed (regla: derecha si no choca; dirección al azar si choca) |
| `astar.py` | A* con heurística Manhattan (Desafío 2) |
| `qlearning.py` | Q-Learning tabular (Desafío 3): α = 0.9, γ = 0.95, ε 1.0 → 0.01, 500 episodios |
| `generar_escenarios.py` | Crea las variantes de densidad (+10 y +20 puntos de obstáculos) de los laberintos asignados |
| `experimento.py` | Corre los 3 agentes en los 9 escenarios y escribe `resultados.csv` y los JSON de resultado |
| `graficas.py` | Calcula `resumen.csv` y dibuja las gráficas en `graficas/` a partir de `resultados.csv` |

## Requisitos

- Python 3.10 o superior (probado con 3.15). Los agentes y el experimento solo usan la biblioteca estándar.
- `graficas.py` usa matplotlib:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Cómo reproducir todo

```bash
python3 generar_escenarios.py   # laberintos/laberinto_<tamaño>_+10.json y _+20.json (semilla fija 2026)
python3 experimento.py          # resultados.csv (189 corridas) y resultados_json/
python graficas.py              # resumen.csv y graficas/*.png
```

Todo es reproducible: las variantes usan la semilla 2026, y el robotito y Q-Learning usan las semillas 1 a 10.

## Correr un agente suelto

```bash
python3 robotito.py laberintos/laberinto_Facil_+20.json --semilla 1   # escribe resultado_robotito_<laberinto>.json si llega
python3 astar.py laberintos/laberinto_Medio.json
python3 qlearning.py laberintos/laberinto_Dificil.json
```

El robotito tiene un límite de 10 × ancho × alto intentos. Si no llega, lo avisa y no
escribe JSON (el TestBed solo acepta corridas que llegaron). En su JSON, `ruta` y
`nodosExplorados` tienen solo las celdas a las que sí se movió; los choques se cuentan
aparte en `resultados.csv`.

## Escenarios

| Escenario | Tamaño | Densidad |
|---|---|---|
| `Facil`, `Facil_+10`, `Facil_+20` | 8×8 | 15.6%, 25.0%, 35.9% |
| `Medio`, `Medio_+10`, `Medio_+20` | 15×15 | 19.1%, 28.9%, 39.1% |
| `Dificil`, `Dificil_+10`, `Dificil_+20` | 25×25 | 28.6%, 38.6%, 48.6% |

Los escenarios `Facil`, `Medio` y `Dificil` son los laberintos asignados del TestBed sin cambios.

## Columnas de `resultados.csv`

`agente, escenario, tamano, densidad_extra, densidad_obstaculos, semilla, llego, pasos,
pasos_optimos, choques, nodos_explorados, episodios_entrenamiento, episodio_convergencia, tiempo_s`

- `pasos`: movimientos que sí cambiaron de celda. Para Q-Learning, los pasos de la ruta aprendida.
- `nodos_explorados`: A* = nodos sacados de la lista abierta; Q-Learning = celdas distintas visitadas en el entrenamiento; Robotito = celdas distintas por las que pasó.
- `tiempo_s`: Q-Learning incluye el entrenamiento.
- Las columnas que no aplican a un agente quedan vacías.
