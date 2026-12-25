# Rosa ASCII 3D

Renderizador procedural en **NumPy** y **Pygame** (`pygame-ce`) que proyecta una rosa 3D animada sobre una cuadrícula de caracteres tipográficos/ASCII con *Z-buffer*, detección de bordes, reflejo en el suelo, partículas (chispas, polvo brillante y gotas de rocío), estela temporal y resplandor (*bloom*).

## Requisitos

- Python 3.13+ (asegúrate de instalar paquetes en el mismo intérprete con el que ejecutas el script).
- `numpy`
- `pygame-ce` (recomendado sobre `pygame` clásico por compatibilidad y ruedas precompiladas).

## Instalación

```bash
python -m pip install numpy pygame-ce
