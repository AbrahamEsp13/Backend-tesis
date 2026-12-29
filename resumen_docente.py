"""Inicio del docente (3.2): lo que conviene atender, en una sola petición.

- entregas_recientes: los últimos intentos en sus exámenes.
- borradores: exámenes sin publicar.
- publicados_sin_clase: publicados pero sin asignar a ninguna clase (nadie los ve).
- clases: con número de estudiantes y exámenes, y el promedio de la clase
  (mejor intento de cada estudiante inscrito en cada examen asignado a la clase).
- reportes: preguntas reportadas por los estudiantes, por examen.
- 5.10, para las gráficas y el seguimiento:
  - examenes: los publicados más recientes con entregas, con su promedio (mejor intento de cada
    estudiante) y cuántos entregaron de los inscritos en sus clases.
  - en_riesgo: estudiantes de sus clases con promedio reprobatorio o con dos o más exámenes
    vencidos sin entregar (los peores primero); total_en_riesgo cuenta todos.
  - proximos_vencimientos: publicados con fecha límite en los próximos días y cuántos faltan.
"""
import datetime
from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from auth import docente_actual
import configuracion
import revisiones
from database import Clase, ClaseCuestionario, ClaseEstudiante, Cuestionario, Intento, Reporte, Usuario, ahora_utc, get_db

router = APIRouter(tags=["inicio"])

MAX_ENTREGAS = 8
MAX_EXAMENES = 8
MAX_EN_RIESGO = 8
APROBATORIA = 6  # la misma frontera que el frontend (utils/estadisticas.js)
VENCIDOS_EN_RIESGO = 2
DIAS_VENCIMIENTO = 14


def _nombre(cuestionario) -> str:
    return cuestionario.nombre_examen or cuestionario.nombre_documento or "Examen sin título"


def _promedios_por_clase(clases: list, db: Session) -> dict[int, dict]:
    ids = [c.id for c in clases]
    if not ids:
        return {}
    miembros = defaultdict(set)
    for fila in db.query(ClaseEstudiante.clase_id, ClaseEstudiante.estudiante_id).filter(ClaseEstudiante.clase_id.in_(ids)):
        miembros[fila.clase_id].add(fila.estudiante_id)
    examenes = defaultdict(set)
    for fila in db.query(ClaseCuestionario.clase_id, ClaseCuestionario.cuestionario_id).filter(ClaseCuestionario.clase_id.in_(ids)):
        examenes[fila.clase_id].add(fila.cuestionario_id)

    todos_estudiantes = set().union(*miembros.values()) if miembros else set()
    todos_examenes = set().union(*examenes.values()) if examenes else set()
    mejores: dict[tuple[int, int], float] = {}
    if todos_estudiantes and todos_examenes:
        filas = db.query(Intento.estudiante_id, Intento.cuestionario_id, func.max(Intento.calificacion).label("mejor")) \
            .filter(Intento.estudiante_id.in_(todos_estudiantes), Intento.cuestionario_id.in_(todos_examenes)) \
            .group_by(Intento.estudiante_id, Intento.cuestionario_id)
        mejores = {(f.estudiante_id, f.cuestionario_id): f.mejor for f in filas}

    resultado = {}
    for clase_id in ids:
        notas = [
            nota for (estudiante, examen), nota in mejores.items()
            if estudiante in miembros[clase_id] and examen in examenes[clase_id]
        ]
        resultado[clase_id] = {
            "num_estudiantes": len(miembros[clase_id]),
            "num_cuestionarios": len(examenes[clase_id]),
            "entregas": len(notas),
            "promedio": round(sum(notas) / len(notas), 2) if notas else None,
        }
    return resultado


def _seguimiento(cuestionarios: list, clases: list, db: Session) -> dict:
    """Promedio por examen, estudiantes en riesgo y próximos vencimientos (5.10)."""
    publicados = {c.id: c for c in cuestionarios if c.publicado}
    vacio = {"examenes": [], "en_riesgo": [], "total_en_riesgo": 0, "proximos_vencimientos": []}
    if not publicados:
        return vacio
    clase_por_id = {c.id: c for c in clases}
    miembros = defaultdict(set)   # clase -> estudiantes
    clases_de = defaultdict(set)  # estudiante -> clases
    if clase_por_id:
        for f in db.query(ClaseEstudiante.clase_id, ClaseEstudiante.estudiante_id).filter(ClaseEstudiante.clase_id.in_(list(clase_por_id))):
            miembros[f.clase_id].add(f.estudiante_id)
            clases_de[f.estudiante_id].add(f.clase_id)
    esperados = defaultdict(set)  # examen -> estudiantes inscritos en sus clases
    asignados_a = defaultdict(set)  # estudiante -> exámenes que le tocan
    if clase_por_id:
        for f in db.query(ClaseCuestionario.clase_id, ClaseCuestionario.cuestionario_id)                 .filter(ClaseCuestionario.clase_id.in_(list(clase_por_id)), ClaseCuestionario.cuestionario_id.in_(list(publicados))):
            esperados[f.cuestionario_id] |= miembros[f.clase_id]
            for estudiante in miembros[f.clase_id]:
                asignados_a[estudiante].add(f.cuestionario_id)

    mejores: dict[tuple[int, int], float] = {}  # (estudiante, examen) -> mejor calificación
    for f in db.query(Intento.estudiante_id, Intento.cuestionario_id, func.max(Intento.calificacion).label("mejor"))             .filter(Intento.cuestionario_id.in_(list(publicados))).group_by(Intento.estudiante_id, Intento.cuestionario_id):
        mejores[(f.estudiante_id, f.cuestionario_id)] = f.mejor
    notas_de_examen = defaultdict(list)
    notas_de_estudiante = defaultdict(list)
    for (estudiante, examen), nota in mejores.items():
        notas_de_examen[examen].append(nota)
        notas_de_estudiante[estudiante].append(nota)

    def entregaron(examen_id: int) -> int:
        return sum(1 for e in esperados[examen_id] if (e, examen_id) in mejores)

    examenes = [
        {
            "id": c.id, "nombre_examen": _nombre(c),
            "promedio": round(sum(notas_de_examen[c.id]) / len(notas_de_examen[c.id]), 2),
            "entregas": len(notas_de_examen[c.id]),
            "entregaron": entregaron(c.id), "esperados": len(esperados[c.id]),
        }
        for c in publicados.values() if notas_de_examen[c.id]
    ][:MAX_EXAMENES]  # cuestionarios viene del más reciente al más antiguo

    ahora = ahora_utc()
    riesgo = []
    estudiantes = set(clases_de)
    nombres = dict(db.query(Usuario.id, Usuario.nombre).filter(Usuario.id.in_(list(estudiantes)))) if estudiantes else {}
    for estudiante in estudiantes:
        propias = notas_de_estudiante[estudiante]
        vencidos = [
            x for x in asignados_a[estudiante]
            if publicados[x].fecha_limite is not None and publicados[x].fecha_limite < ahora and (estudiante, x) not in mejores
        ]
        promedio = round(sum(propias) / len(propias), 2) if propias else None
        if (promedio is not None and promedio < APROBATORIA) or len(vencidos) >= VENCIDOS_EN_RIESGO:
            riesgo.append({
                "estudiante_id": estudiante,
                "nombre": nombres.get(estudiante) or "Estudiante",
                "clases": sorted(clase_por_id[c].nombre for c in clases_de[estudiante]),
                "promedio": promedio,
                "calificados": len(propias),
                "reprobados": sum(1 for n in propias if n < APROBATORIA),
                "sin_entregar": len(vencidos),
            })
    riesgo.sort(key=lambda r: (r["promedio"] if r["promedio"] is not None else APROBATORIA, -r["sin_entregar"], r["nombre"]))

    limite = ahora + datetime.timedelta(days=DIAS_VENCIMIENTO)
    proximos = sorted(
        (
            {"id": c.id, "nombre_examen": _nombre(c), "fecha_limite": c.fecha_limite,
             "entregaron": entregaron(c.id), "esperados": len(esperados[c.id])}
            for c in publicados.values() if c.fecha_limite is not None and ahora <= c.fecha_limite <= limite
        ),
        key=lambda v: v["fecha_limite"],
    )
    return {"examenes": examenes, "en_riesgo": riesgo[:MAX_EN_RIESGO], "total_en_riesgo": len(riesgo),
            "proximos_vencimientos": proximos}


@router.get("/api/docente/resumen")
def resumen_docente(usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    cuestionarios = db.query(Cuestionario).filter(Cuestionario.usuario_id == usuario.id) \
        .order_by(Cuestionario.id.desc()).all()
    por_id = {c.id: c for c in cuestionarios}
    ids = list(por_id)
    configuracion.entregar_vencidos(db, cuestionario_ids=ids)  # que aparezcan las entregas automáticas

    entregas = []
    asignados: set[int] = set()
    reportes = []
    if ids:
        filas = db.query(Intento, Usuario.nombre) \
            .join(Usuario, Usuario.id == Intento.estudiante_id) \
            .filter(Intento.cuestionario_id.in_(ids)) \
            .order_by(Intento.fecha.desc(), Intento.id.desc()).limit(MAX_ENTREGAS).all()
        entregas = [
            {
                "intento_id": intento.id,
                "cuestionario_id": intento.cuestionario_id,
                "nombre_examen": _nombre(por_id[intento.cuestionario_id]),
                "nombre_estudiante": nombre,
                "calificacion": intento.calificacion,
                "fecha": intento.fecha,
            }
            for intento, nombre in filas
        ]
        asignados = {f.cuestionario_id for f in db.query(ClaseCuestionario.cuestionario_id).filter(ClaseCuestionario.cuestionario_id.in_(ids))}
        conteo = db.query(Reporte.cuestionario_id, func.count(Reporte.id).label("n")) \
            .filter(Reporte.cuestionario_id.in_(ids)).group_by(Reporte.cuestionario_id).all()
        reportes = sorted(
            ({"cuestionario_id": f.cuestionario_id, "nombre_examen": _nombre(por_id[f.cuestionario_id]), "reportes": f.n} for f in conteo),
            key=lambda r: -r["reportes"],
        )

    def examen_corto(c):
        return {"id": c.id, "nombre_examen": _nombre(c), "materia": c.materia,
                "fecha_creacion": c.fecha_creacion, "num_preguntas": len(c.preguntas_json or [])}

    clases = db.query(Clase).filter(Clase.docente_id == usuario.id).order_by(Clase.nombre).all()
    datos_clases = _promedios_por_clase(clases, db)

    return {
        "entregas_recientes": entregas,
        "borradores": [examen_corto(c) for c in cuestionarios if not c.publicado],
        "publicados_sin_clase": [examen_corto(c) for c in cuestionarios if c.publicado and c.id not in asignados],
        "clases": [{"id": c.id, "nombre": c.nombre, "codigo": c.codigo, **datos_clases[c.id]} for c in clases],
        "reportes": reportes,
        # 6.8: solicitudes de revisión de calificación sin responder, por examen
        "revisiones": sorted(
            ({"cuestionario_id": c, "nombre_examen": _nombre(por_id[c]), "pendientes": n}
             for c, n in revisiones.pendientes_por_examen(usuario.id, db).items() if c in por_id),
            key=lambda r: -r["pendientes"],
        ),
        "total_examenes": len(cuestionarios),
        **_seguimiento(cuestionarios, clases, db),
    }
