"""6.13 Posición en el grupo, anónima y solo si el docente la activa (Configurar: `posicion_grupo`).

- El grupo son todos los estudiantes que entregaron el examen; de cada uno cuenta su mejor calificación
  (como en Mi progreso, 6.5). El estudiante ve dónde queda su mejor calificación respecto al promedio:
  por encima, cerca (a menos de MARGEN) o por debajo, y si está entre el 25 % más alto (con
  MIN_CUARTO estudiantes o más). También el promedio del grupo y cuántos son.
- Nunca nombres, lugares ni las calificaciones de otros. Con menos de MIN_ESTUDIANTES no se muestra:
  con dos o tres, el promedio dejaría deducir la nota de otro.
- Si el examen tiene fecha límite, solo después del cierre: antes, el grupo no está completo y la
  comparación cambiaría con cada entrega (y no presiona a los que aún no lo presentan).
- El docente ya ve todas las calificaciones; esto es solo para el estudiante.
"""
import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session

from database import Cuestionario, Intento

MIN_ESTUDIANTES = 5
MIN_CUARTO = 8
MARGEN = 0.25  # en la escala de 0 a 10


def comparar(mia: float, calificaciones: list[float]) -> dict:
    """Dónde queda `mia` en el grupo (`calificaciones` incluye la suya): categoría y si está en el cuarto superior."""
    n = len(calificaciones)
    promedio = sum(calificaciones) / n
    diferencia = mia - promedio
    categoria = "por_encima" if diferencia > MARGEN else "por_debajo" if diferencia < -MARGEN else "en_el_promedio"
    mejores_que_yo = sum(1 for c in calificaciones if c > mia)
    return {
        "categoria": categoria,
        "cuarto_superior": n >= MIN_CUARTO and mejores_que_yo < n / 4,
        "promedio_grupo": round(promedio, 1),
        "estudiantes": n,
    }


def posicion(cuestionario: Cuestionario, estudiante_id: int, db: Session, ahora: datetime.datetime) -> dict | None:
    """None si el docente no la activó o el estudiante no ha entregado; si no, {disponible, ...}."""
    if not cuestionario.posicion_grupo:
        return None
    filas = db.query(Intento.estudiante_id, func.max(Intento.calificacion)).filter(
        Intento.cuestionario_id == cuestionario.id, Intento.calificacion.isnot(None),
    ).group_by(Intento.estudiante_id).all()
    mejores = {estudiante: float(calificacion) for estudiante, calificacion in filas}
    if estudiante_id not in mejores:
        return None
    if cuestionario.fecha_limite is not None and ahora <= cuestionario.fecha_limite:
        return {"disponible": False, "motivo": "abierto", "desde": cuestionario.fecha_limite}
    if len(mejores) < MIN_ESTUDIANTES:
        return {"disponible": False, "motivo": "pocos", "minimo": MIN_ESTUDIANTES}
    mia = mejores[estudiante_id]
    return {"disponible": True, "tu_mejor": round(mia, 1), **comparar(mia, list(mejores.values()))}
