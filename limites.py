"""Límite de intentos: frena a quien prueba contraseñas o códigos de clase al azar.

- Se cuentan eventos (p. ej. un inicio de sesión fallido) por acción y por clave (la cuenta, el usuario o
  la IP) en una ventana de tiempo. Al pasar el máximo se responde 429 con `Retry-After`, sin revelar nada
  más (exista o no la cuenta).
- Se guardan en la base (tabla `eventos_limite`), no en memoria: así valen aunque el servidor se reinicie,
  se duerma o corra en varios procesos. Las claves se guardan como hash (ni correos ni IPs en claro), y los
  eventos viejos se borran solos.
- Los límites por cuenta o por usuario son estrictos; los de IP son amplios a propósito: en una escuela,
  todo el salón suele salir a internet con la misma IP y no debe bloquearse por los errores de unos pocos.
- La IP del cliente: detrás de un proxy (el hosting), la última dirección de X-Forwarded-For, que agrega el
  propio proxy. Con IP_CLIENTE=directo en el .env se usa la conexión directa (servidor sin proxy).
"""
import datetime
import hashlib
import math
import os
from dataclasses import dataclass

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from database import EventoLimite, ahora_utc

CONSERVAR = datetime.timedelta(days=1)  # el límite con la ventana más larga es de 1 hora


@dataclass(frozen=True)
class Limite:
    accion: str
    maximo: int
    ventana: datetime.timedelta
    mensaje: str  # {minutos} se reemplaza por la espera


MINUTOS = datetime.timedelta(minutes=1)

# Inicio de sesión (solo cuentan los fallidos; uno correcto limpia el de la cuenta en esa IP)
LOGIN_CUENTA_IP = Limite("login_cuenta_ip", 5, 15 * MINUTOS,
                         "Demasiados intentos fallidos. Espera {minutos} o restablece tu contraseña con «¿Olvidaste tu contraseña?».")
LOGIN_CUENTA = Limite("login_cuenta", 20, 60 * MINUTOS,
                      "Demasiados intentos fallidos en esta cuenta. Espera {minutos} o restablece tu contraseña con «¿Olvidaste tu contraseña?».")
LOGIN_IP = Limite("login_ip", 40, 15 * MINUTOS,
                  "Demasiados intentos fallidos desde esta red. Espera {minutos} e inténtalo de nuevo.")
# Crear cuentas (amplio: un salón entero puede registrarse a la vez)
REGISTRO_IP = Limite("registro_ip", 60, 60 * MINUTOS,
                     "Se crearon demasiadas cuentas desde esta red. Espera {minutos} e inténtalo de nuevo.")
# Recuperar la contraseña (además del límite por cuenta de recuperacion.py): evita mandar correos a muchas
RECUPERAR_IP = Limite("recuperar_ip", 10, 60 * MINUTOS,
                      "Demasiadas solicitudes desde esta red. Espera {minutos} e inténtalo de nuevo.")
# Códigos de clase equivocados (unirse o ver la clase del QR)
CODIGO_USUARIO = Limite("codigo_usuario", 10, 15 * MINUTOS,
                        "Demasiados códigos incorrectos. Espera {minutos} y revisa el código con tu docente.")
CODIGO_IP = Limite("codigo_ip", 60, 15 * MINUTOS,
                   "Demasiados códigos incorrectos desde esta red. Espera {minutos} e inténtalo de nuevo.")


def ip_cliente(request: Request) -> str:
    if (os.getenv("IP_CLIENTE") or "").strip().lower() != "directo":
        reenviada = request.headers.get("x-forwarded-for", "")
        ultima = reenviada.split(",")[-1].strip()
        if ultima:
            return ultima
    return request.client.host if request.client else "desconocida"


def _hash(accion: str, clave: str) -> str:
    return hashlib.sha256(f"{accion}:{clave}".encode()).hexdigest()


def _texto_minutos(segundos: int) -> str:
    minutos = max(1, math.ceil(segundos / 60))
    return "1 minuto" if minutos == 1 else f"{minutos} minutos"


def espera(db: Session, limite: Limite, clave: str, ahora: datetime.datetime | None = None) -> int:
    """Segundos que faltan para poder intentar de nuevo (0 = puede)."""
    ahora = ahora or ahora_utc()
    desde = ahora - limite.ventana
    fechas = [fila.fecha for fila in db.query(EventoLimite.fecha).filter(
        EventoLimite.accion == limite.accion, EventoLimite.clave == _hash(limite.accion, clave), EventoLimite.fecha > desde,
    ).order_by(EventoLimite.fecha.desc()).limit(limite.maximo)]
    if len(fechas) < limite.maximo:
        return 0
    # Vuelve a poder cuando el más antiguo de los últimos `maximo` sale de la ventana
    return max(1, math.ceil((fechas[-1] + limite.ventana - ahora).total_seconds()))


def exigir(db: Session, limites: list[tuple[Limite, str]], ahora: datetime.datetime | None = None):
    """429 si alguno de los límites (límite, clave) ya se alcanzó. Se llama ANTES de verificar."""
    ahora = ahora or ahora_utc()
    for limite, clave in limites:
        segundos = espera(db, limite, clave, ahora)
        if segundos:
            print(f"AVISO límite de intentos: {limite.accion} ({segundos} s)")
            raise HTTPException(status_code=429, detail=limite.mensaje.format(minutos=_texto_minutos(segundos)),
                                headers={"Retry-After": str(segundos)})


def anotar(db: Session, limites: list[tuple[Limite, str]], ahora: datetime.datetime | None = None):
    """Registra un evento (un intento fallido) en cada límite y hace commit."""
    ahora = ahora or ahora_utc()
    for limite, clave in limites:
        db.add(EventoLimite(accion=limite.accion, clave=_hash(limite.accion, clave), fecha=ahora))
    db.commit()


def limpiar(db: Session, limite: Limite, clave: str):
    """Olvida los eventos de una clave (p. ej. al iniciar sesión bien). Hace commit."""
    db.query(EventoLimite).filter(EventoLimite.accion == limite.accion, EventoLimite.clave == _hash(limite.accion, clave)) \
        .delete(synchronize_session=False)
    db.commit()


def borrar_viejos(db: Session, ahora: datetime.datetime | None = None) -> int:
    """Borra los eventos que ya no cuentan para ningún límite (lo llama el ciclo de avisos)."""
    borrados = db.query(EventoLimite).filter(EventoLimite.fecha < (ahora or ahora_utc()) - CONSERVAR) \
        .delete(synchronize_session=False)
    db.commit()
    return borrados
