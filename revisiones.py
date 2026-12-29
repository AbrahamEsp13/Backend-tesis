"""6.8 Pedir revisión de una calificación.

El estudiante, en la revisión de su intento, explica por qué su respuesta a una pregunta es válida; el docente
la acepta (ajusta el puntaje de esa pregunta y se recalcula la calificación) o la rechaza con un comentario.

- Una solicitud por intento y pregunta (por su id estable, 4.6). Solo si el docente ya muestra las respuestas
  (4.1), la pregunta se le presentó (5.7) y no obtuvo el puntaje completo. Las respuestas cortas que todavía no
  califica nadie (pendientes) no se pueden pedir: el docente ya tiene que calificarlas.
- Mientras está pendiente, el estudiante puede cambiar su argumento o retirarla. Ya resuelta, es definitiva.
- Al aceptarla, el docente elige el puntaje (medio o completo):
  - respuesta corta: se fija como cuando el docente corrige (4.2), con su comentario;
  - opción múltiple o verdadero/falso: se guarda en `intento.ajustes`, que la calificación respeta (y el repaso,
    el mapa de temas, la práctica y las estadísticas, que dejan de contarla como error si vale completa).
- Avisos (4.8): 'revision_pedida' al docente y 'revision_resuelta' al estudiante.
- Se borran con el examen o la cuenta; las de preguntas que el docente borró dejan de mostrarse.
"""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

import configuracion
import notificaciones
import versiones
from auth import docente_actual, usuario_actual
from calificacion import calificar, es_respuesta_corta, fraccion_ajustada, puntos_de_pregunta
from database import Cuestionario, Intento, SolicitudRevision, Usuario, ahora_utc, get_db
from identificadores import cortas_actuales, respuestas_para_mostrar, respuestas_por_indice_actual

router = APIRouter(tags=["revisiones"])

MIN_ARGUMENTO = 15
MAX_ARGUMENTO = 1500
MAX_POR_INTENTO = 5   # solicitudes por intento (pendientes o resueltas)


class NuevaSolicitud(BaseModel):
    argumento: str = Field(max_length=MAX_ARGUMENTO)


class Resolucion(BaseModel):
    decision: Literal["aceptar", "rechazar"]
    puntaje: Literal[0.5, 1] = 1     # al aceptar: medio punto o completo (fracción de la pregunta)
    respuesta: str = Field(default="", max_length=MAX_ARGUMENTO)


# ---------- Lógica ----------

def _preguntas(cuestionario: Cuestionario, intento: Intento, db: Session) -> list:
    from main import preguntas_con_ids  # aquí: main importa este módulo
    return versiones.preguntas_efectivas(preguntas_con_ids(cuestionario, db), intento.orden)


def fraccion_actual(preguntas: list, intento: Intento, indice: int) -> float:
    """Lo que vale hoy la respuesta del intento a esa pregunta (0 a 1), con los ajustes ya aceptados."""
    # Como al calificar: los ids de las opciones elegidas, con la posición actual de cada pregunta
    respuestas = respuestas_por_indice_actual(preguntas, intento.respuestas, intento.respuestas_cortas)
    cortas = cortas_actuales(preguntas, intento.respuestas_cortas)
    ajustes = cortas_actuales(preguntas, intento.ajustes)
    clave = str(indice)
    return fraccion_ajustada(preguntas[indice], respuestas.get(clave), cortas.get(clave), ajustes.get(clave))


def _indice_de(preguntas: list, pregunta_id: str) -> int | None:
    return next((i for i, p in enumerate(preguntas) if p.get("id") == pregunta_id), None)


def aplicar_ajuste(cuestionario: Cuestionario, intento: Intento, preguntas: list, indice: int, puntaje: float,
                   comentario: str, solicitud_id: int):
    """Fija el puntaje de la pregunta en el intento y recalcula su calificación (sin commit)."""
    cortas = cortas_actuales(preguntas, intento.respuestas_cortas)
    respuestas = respuestas_por_indice_actual(preguntas, intento.respuestas, intento.respuestas_cortas)
    ajustes = cortas_actuales(preguntas, intento.ajustes)
    pregunta = preguntas[indice]
    clave = str(indice)
    if es_respuesta_corta(pregunta):
        anterior = cortas.get(clave) or {"texto": str(respuestas.get(clave) or "")}
        cortas[clave] = {**anterior, "puntaje": puntaje, "comentario": comentario or anterior.get("comentario", ""),
                         "estado": "docente", "pregunta_id": pregunta.get("id")}
    else:
        ajustes[clave] = {"puntaje": puntaje, "pregunta_id": pregunta.get("id"), "solicitud_id": solicitud_id}
    resultado = calificar(preguntas, respuestas, cortas, versiones.presentadas(intento.orden, cuestionario.preguntas_json or []), ajustes)
    # Con las posiciones actuales (respuestas, cortas y ajustes juntos, para que sigan cuadrando)
    intento.respuestas = respuestas
    intento.respuestas_cortas = cortas
    intento.ajustes = ajustes
    intento.puntos_obtenidos = resultado["puntos_obtenidos"]
    intento.puntos_totales = resultado["puntos_totales"]
    intento.calificacion = resultado["calificacion"]


def solicitud_a_dict(solicitud: SolicitudRevision) -> dict:
    return {
        "id": solicitud.id,
        "intento_id": solicitud.intento_id,
        "estado": solicitud.estado,
        "argumento": solicitud.argumento,
        "puntaje_anterior": solicitud.puntaje_anterior,
        "puntaje_nuevo": solicitud.puntaje_nuevo,
        "calificacion_anterior": solicitud.calificacion_anterior,
        "calificacion_nueva": solicitud.calificacion_nueva,
        "respuesta_docente": solicitud.respuesta_docente,
        "fecha": solicitud.fecha,
        "fecha_resuelta": solicitud.fecha_resuelta,
    }


def borrar_solicitudes(db: Session, *, cuestionario_ids: list[int] | None = None, estudiante_id: int | None = None):
    consulta = db.query(SolicitudRevision)
    if cuestionario_ids is not None:
        consulta = consulta.filter(SolicitudRevision.cuestionario_id.in_(cuestionario_ids))
    if estudiante_id is not None:
        consulta = consulta.filter(SolicitudRevision.estudiante_id == estudiante_id)
    consulta.delete(synchronize_session=False)


def pendientes_por_examen(docente_id: int, db: Session) -> dict[int, int]:
    """{ id de examen: solicitudes pendientes } de los exámenes del docente (para el historial y el inicio)."""
    filas = db.query(SolicitudRevision.cuestionario_id).join(Cuestionario, Cuestionario.id == SolicitudRevision.cuestionario_id) \
        .filter(Cuestionario.usuario_id == docente_id, SolicitudRevision.estado == "pendiente").all()
    conteo: dict[int, int] = {}
    for (cuestionario_id,) in filas:
        conteo[cuestionario_id] = conteo.get(cuestionario_id, 0) + 1
    return conteo


def _intento_del_estudiante(intento_id: int, usuario: Usuario, db: Session) -> tuple[Intento, Cuestionario]:
    intento = db.query(Intento).filter(Intento.id == intento_id).first()
    cuestionario = intento and db.query(Cuestionario).filter(Cuestionario.id == intento.cuestionario_id).first()
    if intento is None or cuestionario is None or intento.estudiante_id != usuario.id:
        raise HTTPException(status_code=404, detail="Intento no encontrado.")
    return intento, cuestionario


def _solicitudes_del_intento(intento: Intento, preguntas: list, db: Session) -> dict[str, dict]:
    """{ "<índice actual>": solicitud } (las de preguntas borradas no aparecen)."""
    resultado = {}
    for solicitud in db.query(SolicitudRevision).filter(SolicitudRevision.intento_id == intento.id):
        indice = _indice_de(preguntas, solicitud.pregunta_id)
        if indice is not None:
            resultado[str(indice)] = solicitud_a_dict(solicitud)
    return resultado


# ---------- Endpoints del estudiante ----------

@router.get("/api/intentos/{intento_id}/revisiones")
def revisiones_del_intento(intento_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Las solicitudes del intento por pregunta. El estudiante: además, cuántas puede pedir todavía."""
    intento = db.query(Intento).filter(Intento.id == intento_id).first()
    cuestionario = intento and db.query(Cuestionario).filter(Cuestionario.id == intento.cuestionario_id).first()
    if intento is None or cuestionario is None or usuario.id not in (intento.estudiante_id, cuestionario.usuario_id):
        raise HTTPException(status_code=404, detail="Intento no encontrado.")
    preguntas = _preguntas(cuestionario, intento, db)
    solicitudes = _solicitudes_del_intento(intento, preguntas, db)
    if usuario.id == intento.estudiante_id:
        # Ya vio las respuestas a sus solicitudes: el aviso cumplió su función
        notificaciones.marcar_leidas_examen(db, usuario.id, cuestionario.id, ("revision_resuelta",))
    total = db.query(SolicitudRevision).filter(SolicitudRevision.intento_id == intento.id).count()
    return {"solicitudes": solicitudes, "restantes": max(0, MAX_POR_INTENTO - total),
            "min_caracteres": MIN_ARGUMENTO, "max_caracteres": MAX_ARGUMENTO}


@router.post("/api/intentos/{intento_id}/revisiones/{indice}")
def pedir_revision(intento_id: int, indice: int, datos: NuevaSolicitud, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Crea la solicitud de la pregunta, o cambia su argumento si sigue pendiente."""
    intento, cuestionario = _intento_del_estudiante(intento_id, usuario, db)
    if not configuracion.respuestas_visibles(cuestionario, ahora_utc()):
        raise HTTPException(status_code=403, detail="Podrás pedir una revisión cuando tu docente muestre las respuestas de esta evaluación.")
    preguntas = _preguntas(cuestionario, intento, db)
    if not 0 <= indice < len(preguntas) or not preguntas[indice].get("id"):
        raise HTTPException(status_code=404, detail="Pregunta no encontrada.")
    presentadas = versiones.presentadas(intento.orden, preguntas)
    if presentadas is not None and indice not in presentadas:
        raise HTTPException(status_code=400, detail="Esa pregunta no venía en tu examen.")
    argumento = " ".join(datos.argumento.split())
    if len(argumento) < MIN_ARGUMENTO:
        raise HTTPException(status_code=400, detail=f"Explica en al menos {MIN_ARGUMENTO} caracteres por qué tu respuesta es válida.")
    pregunta = preguntas[indice]
    solicitud = db.query(SolicitudRevision).filter(SolicitudRevision.intento_id == intento.id,
                                                   SolicitudRevision.pregunta_id == pregunta["id"]).first()
    if solicitud is not None:
        if solicitud.estado != "pendiente":
            raise HTTPException(status_code=409, detail="Tu docente ya respondió esta solicitud.")
        solicitud.argumento = argumento
        db.commit()
        return {"solicitud": solicitud_a_dict(solicitud)}

    corta = cortas_actuales(preguntas, intento.respuestas_cortas).get(str(indice))
    if es_respuesta_corta(pregunta) and (corta or {}).get("estado") == "pendiente":
        raise HTTPException(status_code=409, detail="Tu docente todavía tiene que calificar esta respuesta.")
    fraccion = fraccion_actual(preguntas, intento, indice)
    if fraccion >= 1:
        raise HTTPException(status_code=400, detail="Esta pregunta ya tiene el puntaje completo.")
    if db.query(SolicitudRevision).filter(SolicitudRevision.intento_id == intento.id).count() >= MAX_POR_INTENTO:
        raise HTTPException(status_code=429, detail=f"Ya pediste {MAX_POR_INTENTO} revisiones en este intento.")
    solicitud = SolicitudRevision(intento_id=intento.id, cuestionario_id=cuestionario.id, estudiante_id=usuario.id,
                                  pregunta_id=pregunta["id"], argumento=argumento, estado="pendiente",
                                  puntaje_anterior=fraccion, calificacion_anterior=intento.calificacion, fecha=ahora_utc())
    db.add(solicitud)
    notificaciones.entrega_nueva(db, cuestionario, usuario.id, tipo="revision_pedida")
    db.commit()
    print(f"INFO revisión pedida: intento {intento.id}, pregunta {pregunta['id']}")
    return {"solicitud": solicitud_a_dict(solicitud)}


@router.delete("/api/intentos/{intento_id}/revisiones/{indice}")
def retirar_revision(intento_id: int, indice: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """El estudiante retira su solicitud mientras sigue pendiente."""
    intento, cuestionario = _intento_del_estudiante(intento_id, usuario, db)
    preguntas = _preguntas(cuestionario, intento, db)
    pregunta_id = preguntas[indice].get("id") if 0 <= indice < len(preguntas) else None
    solicitud = pregunta_id and db.query(SolicitudRevision).filter(SolicitudRevision.intento_id == intento.id,
                                                                   SolicitudRevision.pregunta_id == pregunta_id).first()
    if not solicitud:
        raise HTTPException(status_code=404, detail="Solicitud no encontrada.")
    if solicitud.estado != "pendiente":
        raise HTTPException(status_code=409, detail="Tu docente ya respondió esta solicitud.")
    db.delete(solicitud)
    db.commit()
    return {"solicitud": None}


# ---------- Endpoints del docente ----------

@router.get("/api/cuestionarios/{cuestionario_id}/revisiones")
def revisiones_del_examen(cuestionario_id: int, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """
    Docente: las solicitudes de su examen (las pendientes primero, de la más antigua a la más reciente), con
    la pregunta como la vio el estudiante, lo que respondió, la clave y cuánto vale hoy.
    """
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == cuestionario_id, Cuestionario.usuario_id == usuario.id).first()
    if cuestionario is None:
        raise HTTPException(status_code=404, detail="Examen no encontrado.")
    solicitudes = db.query(SolicitudRevision).filter(SolicitudRevision.cuestionario_id == cuestionario.id).all()
    intentos = {i.id: i for i in db.query(Intento).filter(Intento.id.in_({s.intento_id for s in solicitudes}))} if solicitudes else {}
    ids_estudiantes = {s.estudiante_id for s in solicitudes}
    nombres = {u.id: u.nombre for u in db.query(Usuario.id, Usuario.nombre).filter(Usuario.id.in_(ids_estudiantes))} if ids_estudiantes else {}
    resultado = []
    for solicitud in solicitudes:
        intento = intentos.get(solicitud.intento_id)
        if intento is None:
            continue
        preguntas = _preguntas(cuestionario, intento, db)
        indice = _indice_de(preguntas, solicitud.pregunta_id)
        if indice is None:  # el docente borró la pregunta
            continue
        pregunta = preguntas[indice]
        respuestas, _ = respuestas_para_mostrar(preguntas, intento.respuestas, cortas=intento.respuestas_cortas)
        corta = cortas_actuales(preguntas, intento.respuestas_cortas).get(str(indice)) or {}
        resultado.append({
            **solicitud_a_dict(solicitud),
            "estudiante": nombres.get(solicitud.estudiante_id, "Estudiante"),
            "indice": indice,
            "pregunta": {
                "texto": pregunta.get("pregunta", ""),
                "tipo": pregunta.get("tipo"),
                "respuesta_correcta": pregunta.get("respuesta_correcta"),
                "puntos": puntos_de_pregunta(pregunta),
                "version_equivalente": bool(pregunta.get("version_equivalente")),
            },
            "respuesta_estudiante": corta.get("texto") if es_respuesta_corta(pregunta) else respuestas.get(str(indice)),
            "comentario_ia": corta.get("comentario") if es_respuesta_corta(pregunta) and corta.get("estado") == "ia" else None,
            "puntaje_actual": fraccion_actual(preguntas, intento, indice),
            "calificacion_actual": intento.calificacion,
        })
    resultado.sort(key=lambda s: (s["estado"] != "pendiente", s["fecha"] if s["estado"] == "pendiente" else -s["fecha_resuelta"].timestamp()))
    notificaciones.marcar_leidas_examen(db, usuario.id, cuestionario.id, ("revision_pedida",))
    return {"solicitudes": resultado, "pendientes": sum(s["estado"] == "pendiente" for s in resultado)}


@router.put("/api/revisiones/{solicitud_id}")
def resolver_revision(solicitud_id: int, datos: Resolucion, usuario: Usuario = Depends(docente_actual), db: Session = Depends(get_db)):
    """Docente: acepta (con medio punto o completo) o rechaza la solicitud. Al aceptarla se recalcula la calificación."""
    solicitud = db.query(SolicitudRevision).filter(SolicitudRevision.id == solicitud_id).first()
    cuestionario = solicitud and db.query(Cuestionario).filter(Cuestionario.id == solicitud.cuestionario_id).first()
    if solicitud is None or cuestionario is None or cuestionario.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="Solicitud no encontrada.")
    if solicitud.estado != "pendiente":
        raise HTTPException(status_code=409, detail="Esta solicitud ya se respondió.")
    intento = db.query(Intento).filter(Intento.id == solicitud.intento_id).first()
    preguntas = _preguntas(cuestionario, intento, db) if intento else []
    indice = _indice_de(preguntas, solicitud.pregunta_id)
    if indice is None:
        raise HTTPException(status_code=409, detail="La pregunta ya no existe en el examen.")
    respuesta = (datos.respuesta or "").strip()
    if datos.decision == "rechazar" and not respuesta:
        raise HTTPException(status_code=400, detail="Explica al estudiante por qué rechazas la solicitud.")
    ahora = ahora_utc()
    solicitud.respuesta_docente = respuesta or None
    solicitud.fecha_resuelta = ahora
    solicitud.calificacion_anterior = intento.calificacion
    if datos.decision == "aceptar":
        if datos.puntaje <= fraccion_actual(preguntas, intento, indice):
            raise HTTPException(status_code=400, detail="La respuesta ya vale eso o más: elige un puntaje mayor.")
        aplicar_ajuste(cuestionario, intento, preguntas, indice, float(datos.puntaje), respuesta, solicitud.id)
        solicitud.estado, solicitud.puntaje_nuevo = "aceptada", float(datos.puntaje)
    else:
        solicitud.estado = "rechazada"
    solicitud.calificacion_nueva = intento.calificacion
    notificaciones.revision_resuelta(db, solicitud, usuario.id)
    db.commit()
    print(f"INFO revisión {solicitud.estado}: intento {intento.id}, calificación {solicitud.calificacion_anterior} -> {solicitud.calificacion_nueva}")
    return {"solicitud": solicitud_a_dict(solicitud), "calificacion": intento.calificacion}
