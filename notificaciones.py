"""4.8 Notificaciones dentro de la app (el correo queda para después).

Tipos:
- 'nuevo_examen' (estudiante): un examen publicado quedó disponible en una de sus clases. Se crea al
  publicar con clases o al asignar a una clase un examen ya publicado. Una sola vez por estudiante y
  examen: ocultarlo y volver a publicarlo no la repite. No se crea si el estudiante ya lo inició.
- 'por_vencer' (estudiante): el examen cierra en menos de VENTANA_POR_VENCER y todavía no lo entrega.
  No hay tarea programada: se crea al consultar las notificaciones (como la entrega automática de 4.1).
- 'entregas' (docente): entregas nuevas en uno de sus exámenes, en línea o automáticas (las hojas en
  papel no: las registra el mismo docente). Se agrupan: mientras la notificación del examen no se lea,
  cada entrega suma 1 a `cantidad` y la sube al principio con el nombre del último estudiante.
- 'revision_pedida' (docente, 6.8): un estudiante pidió revisar la calificación de una pregunta. Se agrupan
  como las entregas; se marcan leídas al abrir las solicitudes del examen.
- 'revision_resuelta' (estudiante, 6.8): el docente aceptó o rechazó su solicitud (`referencia_id`). Se
  muestra aunque el examen ya no esté en su clase (es sobre su intento) y se marca leída al ver la revisión.

Se guardan solo los datos (tipo, examen, cantidad, quién); el nombre del examen y el texto se arman al
leerlas, así un examen renombrado se ve con su nombre actual. Las de un examen que el estudiante ya no
puede ver (oculto, quitado de su clase, salió de la clase) no se muestran, y la de "por vencer" deja de
mostrarse cuando entrega o cuando el examen cierra.

Por correo: avisos_correo.py manda las que siguen sin leer al rato (se desactiva en Configuración).
Al celular (6.11): push.py las manda a los dispositivos que activaron los avisos.

Se marcan leídas solas cuando ya cumplieron su función: las de entregas al abrir los resultados del
examen, y las del estudiante al iniciar o entregar ese examen.
"""
import datetime
import hmac
import os

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

import clases
import push
from auth import usuario_actual
from database import (
    ClaseCuestionario, ClaseEstudiante, Cuestionario, InicioIntento, Intento, Notificacion, SolicitudRevision, Usuario,
    ahora_utc, get_db,
)

router = APIRouter(prefix="/api/notificaciones", tags=["notificaciones"])


class Preferencias(BaseModel):
    correo: bool

VENTANA_POR_VENCER = datetime.timedelta(hours=24)
MAXIMO_LISTA = 30
CONSERVAR_LEIDAS = datetime.timedelta(days=60)  # las leídas más antiguas se borran al consultar

TIPOS_ESTUDIANTE = ("nuevo_examen", "por_vencer")   # se marcan leídas al iniciar o entregar el examen
TIPOS_DOCENTE = ("entregas", "revision_pedida")


# ---------- Crear ----------

def examen_disponible(db: Session, cuestionario: Cuestionario) -> int:
    """
    Avisa a los estudiantes de las clases del examen que ya pueden presentarlo (si está publicado).
    Hace commit si creó alguna. Devuelve cuántas creó.
    """
    if not cuestionario.publicado:
        return 0
    estudiantes = {
        fila.estudiante_id for fila in db.query(ClaseEstudiante.estudiante_id)
        .join(ClaseCuestionario, ClaseCuestionario.clase_id == ClaseEstudiante.clase_id)
        .filter(ClaseCuestionario.cuestionario_id == cuestionario.id)
    }
    if not estudiantes:
        return 0
    ya_avisados = {
        fila.usuario_id for fila in db.query(Notificacion.usuario_id).filter(
            Notificacion.cuestionario_id == cuestionario.id, Notificacion.tipo == "nuevo_examen",
        )
    }
    # Quien ya lo inició o entregó (p. ej. estaba asignado a otra de sus clases) no necesita el aviso
    ya_empezaron = {fila.estudiante_id for fila in db.query(InicioIntento.estudiante_id).filter(InicioIntento.cuestionario_id == cuestionario.id)}
    ya_empezaron |= {fila.estudiante_id for fila in db.query(Intento.estudiante_id).filter(Intento.cuestionario_id == cuestionario.id)}
    nuevos = sorted(estudiantes - ya_avisados - ya_empezaron)
    for estudiante_id in nuevos:
        db.add(Notificacion(usuario_id=estudiante_id, tipo="nuevo_examen", cuestionario_id=cuestionario.id))
    if nuevos:
        db.commit()
        push.avisar_pronto()  # 6.11
    return len(nuevos)


def entrega_nueva(db: Session, cuestionario: Cuestionario, estudiante_id: int, tipo: str = "entregas"):
    """Suma la entrega (o la solicitud de revisión, 6.8) a la notificación sin leer del docente, o crea una. No hace commit."""
    ahora = ahora_utc()
    notificacion = db.query(Notificacion).filter(
        Notificacion.usuario_id == cuestionario.usuario_id,
        Notificacion.cuestionario_id == cuestionario.id,
        Notificacion.tipo == tipo,
        Notificacion.leida == False,  # noqa: E712
    ).order_by(Notificacion.id.desc()).first()
    if notificacion is None:
        db.add(Notificacion(usuario_id=cuestionario.usuario_id, tipo=tipo, cuestionario_id=cuestionario.id,
                            cantidad=1, actor_id=estudiante_id, fecha=ahora))
        db.flush()  # la sesión no hace autoflush: la siguiente entrega del mismo lote debe encontrarla
    else:
        notificacion.cantidad = (notificacion.cantidad or 1) + 1
        notificacion.actor_id = estudiante_id
        notificacion.fecha = ahora
        notificacion.push_enviado = None  # 6.11: se vuelve a mandar con la cuenta nueva (reemplaza el aviso)
    push.avisar_pronto()


def revision_resuelta(db: Session, solicitud: SolicitudRevision, docente_id: int):
    """6.8: avisa al estudiante que el docente respondió su solicitud de revisión. No hace commit."""
    db.add(Notificacion(usuario_id=solicitud.estudiante_id, tipo="revision_resuelta", cuestionario_id=solicitud.cuestionario_id,
                        cantidad=1, actor_id=docente_id, referencia_id=solicitud.id, fecha=ahora_utc()))
    push.avisar_pronto()  # 6.11


def generar_por_vencer(db: Session, estudiante_id: int, ahora: datetime.datetime) -> int:
    """Crea el aviso de los exámenes visibles que cierran pronto y que el estudiante no ha entregado."""
    import configuracion  # aquí: configuracion importa este módulo
    creadas = 0
    for cuestionario, _ in clases.cuestionarios_visibles(estudiante_id, db):
        limite = cuestionario.fecha_limite
        if limite is None or not (ahora < limite <= ahora + VENTANA_POR_VENCER):
            continue
        if _entrego(db, estudiante_id, cuestionario.id):
            continue
        if not configuracion.estado_estudiante(cuestionario, estudiante_id, db, ahora)["puede_iniciar"]:
            continue  # sin intentos: el aviso no le sirve
        existe = db.query(Notificacion.id).filter(
            Notificacion.usuario_id == estudiante_id, Notificacion.cuestionario_id == cuestionario.id,
            Notificacion.tipo == "por_vencer",
        ).first()
        if not existe:
            db.add(Notificacion(usuario_id=estudiante_id, tipo="por_vencer", cuestionario_id=cuestionario.id, fecha=ahora))
            creadas += 1
    if creadas:
        db.commit()
        push.avisar_pronto()  # 6.11
    return creadas


def _entrego(db: Session, estudiante_id: int, cuestionario_id: int) -> bool:
    return db.query(Intento.id).filter(
        Intento.estudiante_id == estudiante_id, Intento.cuestionario_id == cuestionario_id,
    ).first() is not None


# ---------- Marcar y borrar ----------

def marcar_leidas_examen(db: Session, usuario_id: int, cuestionario_id: int, tipos: tuple[str, ...]):
    """Marca leídas las notificaciones del usuario sobre ese examen. Hace commit si cambió alguna."""
    cambiadas = db.query(Notificacion).filter(
        Notificacion.usuario_id == usuario_id, Notificacion.cuestionario_id == cuestionario_id,
        Notificacion.tipo.in_(tipos), Notificacion.leida == False,  # noqa: E712
    ).update({Notificacion.leida: True}, synchronize_session=False)
    if cambiadas:
        db.commit()


def borrar_notificaciones(db: Session, *, cuestionario_ids: list[int] | None = None, usuario_id: int | None = None):
    """Sin commit (lo hace quien borra el examen o la cuenta)."""
    if cuestionario_ids is not None and not cuestionario_ids:
        return
    consulta = db.query(Notificacion)
    if cuestionario_ids is not None:
        consulta = consulta.filter(Notificacion.cuestionario_id.in_(cuestionario_ids))
    if usuario_id is not None:
        consulta = consulta.filter(Notificacion.usuario_id == usuario_id)
    consulta.delete(synchronize_session=False)


# ---------- Leer ----------

def _vigentes(db: Session, usuario: Usuario, ahora: datetime.datetime) -> list[tuple[Notificacion, Cuestionario]]:
    """Las notificaciones que se muestran, de la más reciente a la más antigua."""
    filas = db.query(Notificacion, Cuestionario) \
        .join(Cuestionario, Cuestionario.id == Notificacion.cuestionario_id) \
        .filter(Notificacion.usuario_id == usuario.id) \
        .order_by(Notificacion.fecha.desc(), Notificacion.id.desc()).all()
    if usuario.rol == "docente":
        return [(n, c) for n, c in filas if n.tipo in TIPOS_DOCENTE and c.usuario_id == usuario.id]

    visibles = {c.id for c, _ in clases.cuestionarios_visibles(usuario.id, db)}
    referencias = {n.referencia_id for n, _ in filas if n.tipo == "revision_resuelta" and n.referencia_id}
    solicitudes = {s.id for s in db.query(SolicitudRevision.id).filter(SolicitudRevision.id.in_(referencias))} if referencias else set()
    resultado = []
    for notificacion, cuestionario in filas:
        if notificacion.tipo == "revision_resuelta":
            if notificacion.referencia_id in solicitudes:
                resultado.append((notificacion, cuestionario))
            continue
        if notificacion.tipo not in TIPOS_ESTUDIANTE or cuestionario.id not in visibles:
            continue
        if notificacion.tipo == "por_vencer" and (
            cuestionario.fecha_limite is None or ahora > cuestionario.fecha_limite
            or _entrego(db, usuario.id, cuestionario.id)
        ):
            continue
        resultado.append((notificacion, cuestionario))
    return resultado


def solicitudes_de(avisos: list[tuple[Notificacion, Cuestionario]], db: Session) -> dict[int, SolicitudRevision]:
    """6.8: las solicitudes de revisión a las que se refieren los avisos (para su texto)."""
    ids = {n.referencia_id for n, _ in avisos if n.referencia_id}
    return {s.id: s for s in db.query(SolicitudRevision).filter(SolicitudRevision.id.in_(ids))} if ids else {}


def notificacion_a_dict(notificacion: Notificacion, cuestionario: Cuestionario, nombres: dict[int, str],
                        solicitudes: dict[int, SolicitudRevision] | None = None) -> dict:
    solicitud = (solicitudes or {}).get(notificacion.referencia_id) if notificacion.referencia_id else None
    return {
        "id": notificacion.id,
        "tipo": notificacion.tipo,
        "cuestionario_id": cuestionario.id,
        "nombre_examen": cuestionario.nombre_examen or cuestionario.nombre_documento,
        "cantidad": notificacion.cantidad or 1,
        # Último estudiante que entregó (None si borró su cuenta)
        "estudiante": nombres.get(notificacion.actor_id) if notificacion.actor_id else None,
        "fecha_limite": cuestionario.fecha_limite if notificacion.tipo == "por_vencer" else None,
        "fecha": notificacion.fecha,
        "leida": bool(notificacion.leida),
        # 6.8: el resultado de la solicitud de revisión y el intento al que lleva
        "revision": {"estado": solicitud.estado, "intento_id": solicitud.intento_id} if solicitud else None,
    }


# ---------- Endpoints ----------

@router.get("")
def listar(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Las notificaciones más recientes y cuántas sin leer hay (el navegador lo consulta cada minuto)."""
    import configuracion
    ahora = ahora_utc()
    # Que aparezcan las entregas automáticas y los exámenes por vencer (no hay tareas programadas)
    if usuario.rol == "docente":
        ids = [fila.id for fila in db.query(Cuestionario.id).filter(Cuestionario.usuario_id == usuario.id)]
        configuracion.entregar_vencidos(db, cuestionario_ids=ids)
    else:
        configuracion.entregar_vencidos(db, estudiante_id=usuario.id)
        generar_por_vencer(db, usuario.id, ahora)

    borradas = db.query(Notificacion).filter(
        Notificacion.usuario_id == usuario.id, Notificacion.leida == True,  # noqa: E712
        Notificacion.fecha < ahora - CONSERVAR_LEIDAS,
    ).delete(synchronize_session=False)
    if borradas:
        db.commit()

    vigentes = _vigentes(db, usuario, ahora)
    mostradas = vigentes[:MAXIMO_LISTA]
    actores = {n.actor_id for n, _ in mostradas if n.actor_id}
    nombres = {u.id: u.nombre for u in db.query(Usuario.id, Usuario.nombre).filter(Usuario.id.in_(actores))} if actores else {}
    return {
        "data": [notificacion_a_dict(n, c, nombres, solicitudes_de(mostradas, db)) for n, c in mostradas],
        "no_leidas": sum(1 for n, _ in vigentes if not n.leida),
    }


@router.put("/leidas")
def marcar_todas(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    db.query(Notificacion).filter(
        Notificacion.usuario_id == usuario.id, Notificacion.leida == False,  # noqa: E712
    ).update({Notificacion.leida: True}, synchronize_session=False)
    db.commit()
    return {"no_leidas": 0}


@router.put("/{notificacion_id}/leida")
def marcar_una(notificacion_id: int, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    notificacion = db.query(Notificacion).filter(Notificacion.id == notificacion_id).first()
    if notificacion is None or notificacion.usuario_id != usuario.id:
        raise HTTPException(status_code=404, detail="Notificación no encontrada.")
    notificacion.leida = True
    db.commit()
    return {"id": notificacion.id, "leida": True}


@router.put("/preferencias")
def guardar_preferencias(datos: Preferencias, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Recibir o no los avisos por correo."""
    usuario.correo_notificaciones = datos.correo
    db.commit()
    return {"correo": datos.correo}


@router.post("/procesar")
def procesar_desde_cron(x_cron_token: str | None = Header(default=None), db: Session = Depends(get_db)):
    """
    Corre un ciclo de avisos por correo (avisos_correo.procesar). Para un cron externo cuando el servidor
    se duerme por inactividad. Requiere CRON_TOKEN en el .env (16 caracteres o más); sin él, no existe.
    """
    esperado = os.getenv("CRON_TOKEN") or ""
    if len(esperado) < 16:
        raise HTTPException(status_code=404, detail="Not Found")
    if not x_cron_token or not hmac.compare_digest(x_cron_token, esperado):
        raise HTTPException(status_code=403, detail="Token incorrecto.")
    import avisos_correo
    return avisos_correo.procesar(db)
