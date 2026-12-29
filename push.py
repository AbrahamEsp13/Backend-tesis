"""6.11 Avisos en el celular o la computadora aunque QuizAI no esté abierto (Web Push).

- Cada navegador que acepta los avisos (Configuración > Notificaciones) guarda aquí su suscripción.
  Al cerrar sesión, el navegador la borra (un celular compartido no recibe los avisos de otra cuenta).
- Se mandan las mismas notificaciones de la campana (4.8) que siguen sin leer, una vez cada una
  (`push_enviado`), después de DEMORA (así una ráfaga de entregas llega como un solo aviso). Si son
  varias del mismo usuario, va un solo aviso con el resumen. Cuando una entrega se suma a una notificación
  ya enviada, se vuelve a mandar con el mismo identificador: el celular reemplaza el aviso anterior.
- El envío corre en el ciclo de avisos (avisos_correo.procesar, cada AVISOS_CORREO_MINUTOS) y, para no
  esperar a ese ciclo, poco después de crear una notificación (`avisar_pronto`).
- Requiere un par de claves VAPID en el .env (VAPID_PUBLIC_KEY, VAPID_PRIVATE_KEY y VAPID_CONTACTO, un
  mailto: o https:). Se generan con `python generar_claves_push.py`. Sin ellas, los avisos al celular no se ofrecen.
- Solo se aceptan direcciones de los servicios de avisos de los navegadores (el servidor les hace POST).
  Si el servicio responde que la suscripción ya no existe (404/410), se borra.
"""
import datetime
import json
import os
import threading
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from auth import usuario_actual
from database import Notificacion, SessionLocal, SuscripcionPush, Usuario, ahora_utc, get_db

router = APIRouter(prefix="/api/push", tags=["push"])

DEMORA = datetime.timedelta(seconds=45)
ANTIGUEDAD_MAXIMA = datetime.timedelta(days=1)   # al activar los avisos no llegan los viejos
MAXIMO_POR_USUARIO = 10                          # dispositivos; al pasar, se borra el más antiguo
VIGENCIA_AVISO = 24 * 60 * 60                    # segundos que el servicio guarda un aviso si el celular está apagado

# Servicios de avisos de Chrome/Edge/Android, Firefox, Safari y Windows
SERVICIOS = ("fcm.googleapis.com", "push.services.mozilla.com", "push.apple.com", "notify.windows.com")


class Claves(BaseModel):
    p256dh: str = Field(min_length=20, max_length=200)
    auth: str = Field(min_length=8, max_length=100)


class Suscripcion(BaseModel):
    endpoint: str = Field(min_length=10, max_length=1000)
    keys: Claves


class Endpoint(BaseModel):
    endpoint: str = Field(min_length=10, max_length=1000)


# ---------- Configuración ----------

def clave_publica() -> str | None:
    return (os.getenv("VAPID_PUBLIC_KEY") or "").strip() or None


def configurado() -> bool:
    return bool(clave_publica() and (os.getenv("VAPID_PRIVATE_KEY") or "").strip())


def contacto() -> str:
    valor = (os.getenv("VAPID_CONTACTO") or "").strip()
    if valor.startswith(("mailto:", "https:")):
        return valor
    from recuperacion import url_frontend
    url = url_frontend()
    return url if url.startswith("https:") else "mailto:avisos@quizai.local"


def servicio_valido(endpoint: str) -> bool:
    partes = urlparse(endpoint)
    host = (partes.hostname or "").lower()
    return partes.scheme == "https" and any(host == s or host.endswith("." + s) for s in SERVICIOS)


# ---------- Envío ----------

def _enviar(suscripcion: SuscripcionPush, datos: dict) -> bool | None:
    """True si se entregó al servicio; False si la suscripción ya no existe (hay que borrarla); None si falló."""
    from pywebpush import WebPushException, webpush  # aquí: solo lo carga quien envía
    try:
        webpush(
            subscription_info={"endpoint": suscripcion.endpoint, "keys": {"p256dh": suscripcion.p256dh, "auth": suscripcion.auth}},
            data=json.dumps(datos, ensure_ascii=False),
            vapid_private_key=os.getenv("VAPID_PRIVATE_KEY", "").strip(),
            vapid_claims={"sub": contacto()},
            ttl=VIGENCIA_AVISO,
            timeout=10,
        )
        return True
    except WebPushException as e:
        estado = getattr(e.response, "status_code", None)
        if estado in (404, 410):
            return False
        print(f"ERROR al mandar un aviso push ({estado}): {e}")
        return None
    except Exception as e:
        print(f"ERROR al mandar un aviso push: {e}")
        return None


def enviar_a_usuario(db: Session, usuario_id: int, datos: dict) -> int:
    """Manda el aviso a todos los dispositivos del usuario. Borra los que ya no existen. Devuelve a cuántos llegó."""
    entregados = 0
    for suscripcion in db.query(SuscripcionPush).filter(SuscripcionPush.usuario_id == usuario_id).all():
        resultado = _enviar(suscripcion, datos)
        if resultado is False:
            db.delete(suscripcion)
        elif resultado:
            entregados += 1
    db.commit()
    return entregados


def armar_aviso(avisos: list[dict], ahora: datetime.datetime) -> dict:
    """{titulo, cuerpo, enlace, etiqueta} del aviso de un usuario (uno o el resumen de varios)."""
    import avisos_correo  # aquí: avisos_correo importa este módulo
    textos = [avisos_correo.texto_aviso(a, ahora) for a in avisos]
    if len(textos) == 1:
        return {"titulo": textos[0]["titulo"], "cuerpo": textos[0]["detalle"], "enlace": textos[0]["enlace"],
                "etiqueta": f"aviso-{avisos[0]['id']}"}
    lineas = [t["titulo"] for t in textos[:3]] + ([f"y {len(textos) - 3} más"] if len(textos) > 3 else [])
    return {"titulo": f"Tienes {len(textos)} avisos nuevos en QuizAI", "cuerpo": "\n".join(lineas),
            "enlace": avisos_correo._url("/app"), "etiqueta": "avisos"}


def enviar_pendientes(db: Session, ahora: datetime.datetime) -> int:
    """Manda los avisos pendientes a los dispositivos. Devuelve a cuántos usuarios se les mandó."""
    if not configurado():
        return 0
    import notificaciones
    con_dispositivo = {fila.usuario_id for fila in db.query(SuscripcionPush.usuario_id).distinct()}
    if not con_dispositivo:
        return 0
    usuarios = {
        fila.usuario_id for fila in db.query(Notificacion.usuario_id).filter(
            Notificacion.usuario_id.in_(con_dispositivo),
            Notificacion.push_enviado.is_(None), Notificacion.leida == False,  # noqa: E712
            Notificacion.fecha <= ahora - DEMORA, Notificacion.fecha >= ahora - ANTIGUEDAD_MAXIMA,
        )
    }
    enviados = 0
    for usuario_id in sorted(usuarios):
        usuario = db.get(Usuario, usuario_id)
        if usuario is None:
            continue
        pendientes = [
            (n, c) for n, c in notificaciones._vigentes(db, usuario, ahora)
            if n.push_enviado is None and not n.leida and ahora - ANTIGUEDAD_MAXIMA <= n.fecha <= ahora - DEMORA
        ]
        if not pendientes:
            continue
        # Se reclaman antes de enviar: si otro proceso ya las tomó, no se repiten
        marca = ahora_utc()
        ids = [n.id for n, _ in pendientes]
        db.query(Notificacion).filter(Notificacion.id.in_(ids), Notificacion.push_enviado.is_(None)) \
            .update({Notificacion.push_enviado: marca}, synchronize_session=False)
        db.commit()
        propias = {fila.id for fila in db.query(Notificacion.id).filter(Notificacion.id.in_(ids), Notificacion.push_enviado == marca)}
        pendientes = [(n, c) for n, c in pendientes if n.id in propias]
        if not pendientes:
            continue
        actores = {n.actor_id for n, _ in pendientes if n.actor_id}
        nombres = {u.id: u.nombre for u in db.query(Usuario.id, Usuario.nombre).filter(Usuario.id.in_(actores))} if actores else {}
        avisos = [notificaciones.notificacion_a_dict(n, c, nombres, notificaciones.solicitudes_de(pendientes, db)) for n, c in pendientes]
        if enviar_a_usuario(db, usuario_id, armar_aviso(avisos, ahora)):
            enviados += 1
    return enviados


_temporizador: threading.Timer | None = None
_candado = threading.Lock()


def avisar_pronto():
    """Programa un envío poco después de DEMORA (sin esperar el ciclo). Varias llamadas seguidas se juntan en una."""
    global _temporizador
    if not configurado():
        return
    with _candado:
        if _temporizador is not None and _temporizador.is_alive():
            return

        def correr():
            global _temporizador
            db = SessionLocal()
            try:
                enviar_pendientes(db, ahora_utc())
            except Exception as e:
                db.rollback()
                print(f"ERROR en los avisos push: {e}")
            finally:
                db.close()
                with _candado:
                    _temporizador = None

        _temporizador = threading.Timer(DEMORA.total_seconds() + 5, correr)
        _temporizador.daemon = True
        _temporizador.start()


def borrar_suscripciones(db: Session, usuario_id: int):
    db.query(SuscripcionPush).filter(SuscripcionPush.usuario_id == usuario_id).delete(synchronize_session=False)


# ---------- Endpoints ----------

@router.get("/clave")
def obtener_clave():
    """La clave pública con la que el navegador se suscribe (None si el servidor no tiene avisos push)."""
    return {"disponible": configurado(), "clave_publica": clave_publica() if configurado() else None}


@router.post("/suscripciones")
def suscribir(datos: Suscripcion, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Guarda este dispositivo. Si ya estaba (p. ej. con otra cuenta), pasa a la cuenta actual."""
    if not configurado():
        raise HTTPException(status_code=503, detail="Este servidor todavía no tiene activados los avisos en el dispositivo.")
    if not servicio_valido(datos.endpoint):
        raise HTTPException(status_code=400, detail="Este navegador usa un servicio de avisos que QuizAI no reconoce.")
    suscripcion = db.query(SuscripcionPush).filter(SuscripcionPush.endpoint == datos.endpoint).first()
    if suscripcion is None:
        suscripcion = SuscripcionPush(endpoint=datos.endpoint)
        db.add(suscripcion)
    suscripcion.usuario_id = usuario.id
    suscripcion.p256dh = datos.keys.p256dh
    suscripcion.auth = datos.keys.auth
    suscripcion.fecha = ahora_utc()
    db.flush()
    sobrantes = db.query(SuscripcionPush).filter(SuscripcionPush.usuario_id == usuario.id) \
        .order_by(SuscripcionPush.fecha.desc(), SuscripcionPush.id.desc()).offset(MAXIMO_POR_USUARIO).all()
    for vieja in sobrantes:
        db.delete(vieja)
    db.commit()
    return {"activo": True}


@router.delete("/suscripciones")
def desuscribir(datos: Endpoint, usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Este dispositivo deja de recibir avisos (al desactivarlos o al cerrar sesión)."""
    db.query(SuscripcionPush).filter(
        SuscripcionPush.endpoint == datos.endpoint, SuscripcionPush.usuario_id == usuario.id,
    ).delete(synchronize_session=False)
    db.commit()
    return {"activo": False}


@router.post("/prueba")
def aviso_de_prueba(usuario: Usuario = Depends(usuario_actual), db: Session = Depends(get_db)):
    """Manda un aviso de prueba a los dispositivos del usuario."""
    if not configurado():
        raise HTTPException(status_code=503, detail="Este servidor todavía no tiene activados los avisos en el dispositivo.")
    if not db.query(SuscripcionPush.id).filter(SuscripcionPush.usuario_id == usuario.id).first():
        raise HTTPException(status_code=409, detail="Activa primero los avisos en este dispositivo.")
    from avisos_correo import _url
    entregados = enviar_a_usuario(db, usuario.id, {
        "titulo": "Avisos de QuizAI activados",
        "cuerpo": "Así te llegarán los avisos de tus evaluaciones aunque no tengas QuizAI abierto.",
        "enlace": _url("/app"), "etiqueta": "prueba",
    })
    if not entregados:
        raise HTTPException(status_code=502, detail="No se pudo mandar el aviso. Desactiva y vuelve a activar los avisos en este dispositivo.")
    return {"enviados": entregados}
