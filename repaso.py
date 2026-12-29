"""6.2 Tarjetas de repaso con repetición espaciada.

Cada pregunta que el estudiante falló (en un examen cuyas respuestas ya muestra el docente, 4.1) se vuelve
una tarjeta que reaparece al día siguiente; si la acierta, a los 3 días y luego a los 7; al acertarla en
el repaso de los 7 días queda dominada. Si la falla en un repaso, vuelve a empezar (al día siguiente).

- Sin IA: usa las preguntas del examen con su clave y su retroalimentación (como la vio en el intento,
  con su versión equivalente si le tocó una, 2.6).
- Una tarjeta por estudiante y pregunta (por su id estable, 4.6), aunque la haya fallado en varios
  intentos. Si vuelve a fallarla en un intento posterior, la tarjeta reinicia su ciclo.
- Las tarjetas se crean al consultar el repaso (`sincronizar`), a partir de los intentos: así cuentan
  también los intentos anteriores a esta función y los que el docente califica en papel (4.10).
- Los días son de la zona horaria de la escuela (ZONA_HORARIA): una tarjeta "de mañana" aparece desde la
  medianoche local.
- El resultado de cada repaso lo da el navegador: no cambia ninguna calificación. Las de respuesta corta
  se autoevalúan ("La sabía" / "No la sabía").
- Privado del estudiante; se borra con el examen o la cuenta.
"""
import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

import configuracion
import notas
import versiones
from auth import usuario_actual
from avisos_correo import zona_horaria
from database import Cuestionario, Intento, TarjetaRepaso, Usuario, ahora_utc, get_db
from identificadores import cortas_actuales, respuestas_para_mostrar
from practicas import preguntas_falladas

router = APIRouter(prefix="/api/repaso", tags=["repaso"])

INTERVALOS = (1, 3, 7)   # días hasta cada repaso; la etapa es cuántos repasos lleva acertados seguidos
MAX_POR_SESION = 20      # tarjetas que se entregan de una vez (las más atrasadas primero)
CAMPOS_PREGUNTA = ("pregunta", "tipo", "opciones", "respuesta_correcta", "justificacion_pedagogica", "fuente",
                   "version_equivalente")


class ResultadoRepaso(BaseModel):
    resultado: Literal["bien", "mal"]


# ---------- Fechas (días locales) ----------

def dia_local(fecha_utc: datetime.datetime) -> datetime.date:
    return fecha_utc.replace(tzinfo=datetime.timezone.utc).astimezone(zona_horaria()).date()


def a_los_dias(desde_utc: datetime.datetime, dias: int) -> datetime.datetime:
    """Medianoche local de `dias` días después de `desde_utc`, en UTC sin zona."""
    dia = dia_local(desde_utc) + datetime.timedelta(days=dias)
    medianoche = datetime.datetime.combine(dia, datetime.time.min, tzinfo=zona_horaria())
    return medianoche.astimezone(datetime.timezone.utc).replace(tzinfo=None)


# ---------- Lógica (sin FastAPI, para probarla directo) ----------

def aplicar_resultado(tarjeta: TarjetaRepaso, bien: bool, ahora: datetime.datetime):
    """Avanza o reinicia el ciclo de la tarjeta."""
    tarjeta.fecha_repaso = ahora
    if not bien:
        tarjeta.etapa = 0
        tarjeta.proxima = a_los_dias(ahora, INTERVALOS[0])
        return
    tarjeta.etapa += 1
    if tarjeta.etapa >= len(INTERVALOS):
        tarjeta.fecha_dominada = ahora
    else:
        tarjeta.proxima = a_los_dias(ahora, INTERVALOS[tarjeta.etapa])


def _preguntas_del_intento(cuestionario: Cuestionario, intento: Intento, db: Session) -> list:
    from main import preguntas_con_ids  # aquí: main importa este módulo
    return versiones.preguntas_efectivas(preguntas_con_ids(cuestionario, db), intento.orden)


def _falladas(preguntas: list, intento: Intento) -> list[int]:
    respuestas, _ = respuestas_para_mostrar(preguntas, intento.respuestas, cortas=intento.respuestas_cortas)
    falladas = preguntas_falladas(preguntas, respuestas, cortas_actuales(preguntas, intento.respuestas_cortas),
                                  cortas_actuales(preguntas, intento.ajustes))
    presentadas = versiones.presentadas(intento.orden, preguntas)  # 5.7: las no impresas no son errores
    return [i for i in falladas if presentadas is None or i in presentadas]


def _cuestionarios_visibles(ids, ahora: datetime.datetime, db: Session) -> dict[int, Cuestionario]:
    if not ids:
        return {}
    return {c.id: c for c in db.query(Cuestionario).filter(Cuestionario.id.in_(ids))
            if configuracion.respuestas_visibles(c, ahora)}


def sincronizar(estudiante_id: int, db: Session, ahora: datetime.datetime | None = None):
    """Crea (o reinicia) las tarjetas de las preguntas falladas en sus intentos. Idempotente."""
    ahora = ahora or ahora_utc()
    intentos = db.query(Intento).filter(Intento.estudiante_id == estudiante_id).order_by(Intento.fecha, Intento.id).all()
    cuestionarios = _cuestionarios_visibles({i.cuestionario_id for i in intentos}, ahora, db)
    tarjetas = {(t.cuestionario_id, t.pregunta_id): t
                for t in db.query(TarjetaRepaso).filter(TarjetaRepaso.estudiante_id == estudiante_id)}
    cambios = False
    for intento in intentos:
        cuestionario = cuestionarios.get(intento.cuestionario_id)
        if cuestionario is None or intento.fecha is None:
            continue
        preguntas = _preguntas_del_intento(cuestionario, intento, db)
        for indice in _falladas(preguntas, intento):
            pregunta_id = preguntas[indice].get("id")
            if not pregunta_id:
                continue
            tarjeta = tarjetas.get((cuestionario.id, pregunta_id))
            if tarjeta is None:
                tarjeta = TarjetaRepaso(estudiante_id=estudiante_id, cuestionario_id=cuestionario.id, pregunta_id=pregunta_id,
                                        intento_id=intento.id, fecha_fallo=intento.fecha, etapa=0,
                                        proxima=a_los_dias(intento.fecha, INTERVALOS[0]))
                db.add(tarjeta)
                tarjetas[(cuestionario.id, pregunta_id)] = tarjeta
                cambios = True
            elif intento.fecha > tarjeta.fecha_fallo:
                # La volvió a fallar en un intento posterior: el ciclo empieza de nuevo
                tarjeta.intento_id, tarjeta.fecha_fallo = intento.id, intento.fecha
                tarjeta.etapa, tarjeta.fecha_dominada = 0, None
                tarjeta.proxima = a_los_dias(intento.fecha, INTERVALOS[0])
                cambios = True
    if cambios:
        db.commit()


def _activas(estudiante_id: int, ahora: datetime.datetime, db: Session) -> list[TarjetaRepaso]:
    """Tarjetas sin dominar de exámenes que aún muestran sus respuestas."""
    tarjetas = db.query(TarjetaRepaso).filter(
        TarjetaRepaso.estudiante_id == estudiante_id, TarjetaRepaso.fecha_dominada.is_(None)
    ).order_by(TarjetaRepaso.proxima, TarjetaRepaso.id).all()
    visibles = _cuestionarios_visibles({t.cuestionario_id for t in tarjetas}, ahora, db)
    return [t for t in tarjetas if t.cuestionario_id in visibles]


def resumen(estudiante_id: int, db: Session, ahora: datetime.datetime | None = None) -> dict:
    ahora = ahora or ahora_utc()
    activas = _activas(estudiante_id, ahora, db)
    futuras = [t.proxima for t in activas if t.proxima > ahora]
    dominadas = db.query(TarjetaRepaso).filter(
        TarjetaRepaso.estudiante_id == estudiante_id, TarjetaRepaso.fecha_dominada.isnot(None)).count()
    return {
        "pendientes": len(activas) - len(futuras),
        "proximas": len(futuras),
        "dominadas": dominadas,
        "siguiente": min(futuras) if futuras else None,
        # El día de la próxima en la zona de la escuela ("2026-12-07"): `siguiente` es su medianoche local y,
        # mostrada en otra zona, caería en el día anterior
        "siguiente_dia": dia_local(min(futuras)).isoformat() if futuras else None,
    }


def borrar_tarjetas(db: Session, *, cuestionario_ids: list[int] | None = None, estudiante_id: int | None = None):
    consulta = db.query(TarjetaRepaso)
    if cuestionario_ids is not None:
        consulta = consulta.filter(TarjetaRepaso.cuestionario_id.in_(cuestionario_ids))
    if estudiante_id is not None:
        consulta = consulta.filter(TarjetaRepaso.estudiante_id == estudiante_id)
    consulta.delete(synchronize_session=False)


def _solo_estudiante(usuario: Usuario):
    if usuario.rol != "estudiante":
        raise HTTPException(status_code=403, detail="El repaso es solo para estudiantes.")


# ---------- Endpoints ----------

@router.get("/resumen")
def ver_resumen(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Cuántas tarjetas tocan hoy, cuántas vienen después y cuántas domina (para el aviso del panel)."""
    _solo_estudiante(usuario)
    sincronizar(usuario.id, db)
    return resumen(usuario.id, db)


@router.get("")
def tarjetas_de_hoy(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Las tarjetas que tocan hoy (las más atrasadas primero), con la pregunta y su clave."""
    _solo_estudiante(usuario)
    ahora = ahora_utc()
    sincronizar(usuario.id, db, ahora)
    pendientes = [t for t in _activas(usuario.id, ahora, db) if t.proxima <= ahora]
    cuestionarios = {c.id: c for c in db.query(Cuestionario).filter(Cuestionario.id.in_({t.cuestionario_id for t in pendientes}))} if pendientes else {}
    intentos = {i.id: i for i in db.query(Intento).filter(Intento.id.in_({t.intento_id for t in pendientes}))} if pendientes else {}
    notas_por_examen = {c: notas.notas_de(usuario.id, c, db) for c in cuestionarios}  # 6.7: su nota, si escribió una
    resultado, huerfanas = [], []
    for tarjeta in pendientes:
        if len(resultado) >= MAX_POR_SESION:
            break
        cuestionario, intento = cuestionarios.get(tarjeta.cuestionario_id), intentos.get(tarjeta.intento_id)
        pregunta = None
        if cuestionario is not None and intento is not None:
            pregunta = next((p for p in _preguntas_del_intento(cuestionario, intento, db) if p.get("id") == tarjeta.pregunta_id), None)
        if pregunta is None:  # el docente borró la pregunta (o el intento ya no existe)
            huerfanas.append(tarjeta)
            continue
        resultado.append({
            "id": tarjeta.id,
            "etapa": tarjeta.etapa,
            "examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
            "materia": cuestionario.materia,
            "pregunta": {campo: pregunta[campo] for campo in CAMPOS_PREGUNTA if campo in pregunta},
            "nota": nota.texto if (nota := notas_por_examen.get(cuestionario.id, {}).get(tarjeta.pregunta_id)) else None,
        })
    for tarjeta in huerfanas:
        db.delete(tarjeta)
    if huerfanas:
        db.commit()
    return {"tarjetas": resultado, "intervalos": list(INTERVALOS), **resumen(usuario.id, db, ahora)}


@router.post("/{tarjeta_id}")
def repasar(tarjeta_id: int, datos: ResultadoRepaso, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Registra el resultado del repaso de una tarjeta. Devuelve cuándo vuelve (o si ya la domina)."""
    _solo_estudiante(usuario)
    tarjeta = db.query(TarjetaRepaso).filter(TarjetaRepaso.id == tarjeta_id).first()
    if tarjeta is None or tarjeta.estudiante_id != usuario.id:
        raise HTTPException(status_code=404, detail="Tarjeta no encontrada.")
    ahora = ahora_utc()
    if tarjeta.fecha_dominada is not None or tarjeta.proxima > ahora:
        raise HTTPException(status_code=409, detail="Esta tarjeta todavía no toca repasarla.")
    aplicar_resultado(tarjeta, datos.resultado == "bien", ahora)
    import logros  # aquí: logros importa este módulo
    logros.registrar_dia(db, usuario.id, ahora)  # 6.12: cuenta para la racha
    db.commit()
    return {
        "racha": logros.racha_de(usuario.id, db, ahora),
        "tarjeta": {"id": tarjeta.id, "etapa": tarjeta.etapa, "dominada": tarjeta.fecha_dominada is not None,
                    "proxima": None if tarjeta.fecha_dominada else tarjeta.proxima,
                    "dias": None if tarjeta.fecha_dominada else (dia_local(tarjeta.proxima) - dia_local(ahora)).days},
    }
