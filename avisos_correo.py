"""4.8 (segunda parte) Notificaciones por correo.

Una tarea periódica del servidor (cada AVISOS_CORREO_MINUTOS, 5 por omisión; 0 la desactiva):
1. Hace las entregas automáticas vencidas (4.1): así el docente recibe el aviso aunque nadie abra la app.
2. Crea los avisos de "cierra pronto" de todos los estudiantes (en la app se crean al consultar).
3. Manda por correo las notificaciones que siguen SIN LEER después de DEMORA: si el usuario ya la vio
   en la app, no le llega el correo. Un solo correo por usuario con todos sus avisos pendientes.
   Esperar también agrupa las entregas: mientras siguen llegando, la notificación cambia de fecha y el
   correo sale cuando se calman (con "Ana y 12 entregas más").

Cada notificación se manda una sola vez (`correo_enviado`; se reclama con un UPDATE condicional, así
dos procesos del servidor no la mandan dos veces) y solo si es reciente (ANTIGUEDAD_MAXIMA: al activar el
correo no llegan avisos viejos). El usuario lo desactiva en Configuración (`correo_notificaciones`).

Si el servidor se duerme por inactividad (planes gratuitos de hosting), la tarea no corre: un cron
externo puede llamar POST /api/notificaciones/procesar con el encabezado `X-Cron-Token: <CRON_TOKEN>`.
"""
import datetime
import html
import os
import threading
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

import correo
import notificaciones
from database import ClaseCuestionario, ClaseEstudiante, Cuestionario, Notificacion, SessionLocal, Usuario, ahora_utc

DEMORA = datetime.timedelta(minutes=10)
ANTIGUEDAD_MAXIMA = datetime.timedelta(days=2)


def minutos_entre_ciclos() -> float:
    try:
        return float(os.getenv("AVISOS_CORREO_MINUTOS", "5"))
    except ValueError:
        return 5.0


def zona_horaria() -> ZoneInfo:
    try:
        return ZoneInfo(os.getenv("ZONA_HORARIA", "America/Mexico_City"))
    except Exception:
        return ZoneInfo("UTC")


# ---------- Textos ----------

def _url(ruta: str) -> str:
    from recuperacion import url_frontend  # aquí: evita importar main al cargar el módulo
    return f"{url_frontend()}{ruta}"


def _cierre(fecha_limite: datetime.datetime | None, ahora: datetime.datetime) -> str:
    if fecha_limite is None:
        return ""
    local = fecha_limite.replace(tzinfo=datetime.timezone.utc).astimezone(zona_horaria())
    horas = max(0, round((fecha_limite - ahora).total_seconds() / 3600))
    falta = "en menos de una hora" if horas < 1 else f"en unas {horas} {'hora' if horas == 1 else 'horas'}"
    return f"Cierra el {local.strftime('%d/%m/%Y a las %H:%M')} ({falta}) y aún no la entregas."


def texto_aviso(aviso: dict, ahora: datetime.datetime) -> dict:
    """{titulo, detalle, enlace} de una notificación (como notificacion_a_dict la devuelve)."""
    examen = f"«{aviso['nombre_examen']}»"
    if aviso["tipo"] == "nuevo_examen":
        return {"titulo": f"Nueva evaluación: {examen}", "detalle": "Ya puedes presentarla.", "enlace": _url("/app/evaluaciones")}
    if aviso["tipo"] == "por_vencer":
        return {"titulo": f"{examen} cierra pronto", "detalle": _cierre(aviso["fecha_limite"], ahora), "enlace": _url("/app/evaluaciones")}
    cantidad, estudiante = aviso["cantidad"], aviso["estudiante"]
    if aviso["tipo"] == "revision_resuelta":  # 6.8
        revision = aviso.get("revision") or {}
        resultado = "aceptó" if revision.get("estado") == "aceptada" else "respondió"
        enlace = _url(f"/app/mis-resultados/{revision['intento_id']}") if revision.get("intento_id") else _url("/app/mis-resultados")
        return {"titulo": f"Tu docente {resultado} tu solicitud de revisión en {examen}", "detalle": "Revisa tu calificación y su respuesta.", "enlace": enlace}
    if aviso["tipo"] == "revision_pedida":
        quien = estudiante or "Un estudiante"
        titulo = f"{quien} pidió revisar una calificación en {examen}" if cantidad == 1 else f"{cantidad} solicitudes de revisión en {examen}"
        return {"titulo": titulo, "detalle": "Acéptala o recházala desde los resultados.", "enlace": _url(f"/app/resultados/{aviso['cuestionario_id']}?seccion=revisiones")}
    if not estudiante:
        titulo = f"Entrega nueva en {examen}" if cantidad == 1 else f"{cantidad} entregas nuevas en {examen}"
    elif cantidad == 1:
        titulo = f"{estudiante} entregó {examen}"
    else:
        titulo = f"{estudiante} y {cantidad - 1} {'entrega más' if cantidad == 2 else 'entregas más'} en {examen}"
    return {"titulo": titulo, "detalle": "Revisa los resultados.", "enlace": _url(f"/app/resultados/{aviso['cuestionario_id']}")}


def armar_correo(nombre: str, avisos: list[dict], ahora: datetime.datetime) -> tuple[str, str, str]:
    """(asunto, texto, html) con todos los avisos de un usuario."""
    textos = [texto_aviso(a, ahora) for a in avisos]
    asunto = textos[0]["titulo"] if len(textos) == 1 else f"Tienes {len(textos)} avisos nuevos en QuizAI"
    configuracion = _url("/app/configuracion?seccion=notificaciones")
    pie = f"Recibes este correo porque tienes activados los avisos de QuizAI. Puedes desactivarlos en Configuración: {configuracion}"

    texto = f"Hola, {nombre}:\n\n" + "\n\n".join(
        f"- {t['titulo']}\n  {t['detalle']}\n  {t['enlace']}" for t in textos
    ) + f"\n\n--\n{pie}\n"

    e = html.escape
    filas = "".join(
        f'<li style="margin:0 0 16px"><a href="{e(t["enlace"])}" style="color:#1d4ed8;font-weight:bold;text-decoration:none">{e(t["titulo"])}</a>'
        f'<br><span style="color:#4b5563">{e(t["detalle"])}</span></li>'
        for t in textos
    )
    cuerpo_html = f"""<div style="font-family:Arial,sans-serif;max-width:560px;margin:auto;color:#111827">
  <h2 style="color:#1d4ed8;margin-bottom:4px">QuizAI</h2>
  <p>Hola, {e(nombre)}:</p>
  <ul style="padding-left:20px">{filas}</ul>
  <p style="color:#6b7280;font-size:12px;border-top:1px solid #e5e7eb;padding-top:12px">
  Recibes este correo porque tienes activados los avisos de QuizAI.
  <a href="{e(configuracion)}" style="color:#6b7280">Desactívalos en Configuración</a>.</p>
</div>"""
    return asunto, texto, cuerpo_html


# ---------- Ciclo ----------

def generar_por_vencer_todos(db: Session, ahora: datetime.datetime) -> int:
    """Los avisos de "cierra pronto" de todos los estudiantes con un examen por cerrar."""
    estudiantes = {
        fila.estudiante_id for fila in db.query(ClaseEstudiante.estudiante_id)
        .join(ClaseCuestionario, ClaseCuestionario.clase_id == ClaseEstudiante.clase_id)
        .join(Cuestionario, Cuestionario.id == ClaseCuestionario.cuestionario_id)
        .filter(Cuestionario.publicado == True,  # noqa: E712
                Cuestionario.fecha_limite > ahora,
                Cuestionario.fecha_limite <= ahora + notificaciones.VENTANA_POR_VENCER)
    }
    return sum(notificaciones.generar_por_vencer(db, estudiante_id, ahora) for estudiante_id in sorted(estudiantes))


def enviar_pendientes(db: Session, ahora: datetime.datetime) -> int:
    """Manda los correos pendientes. Devuelve a cuántos usuarios se les escribió."""
    usuarios_con_pendientes = {
        fila.usuario_id for fila in db.query(Notificacion.usuario_id).filter(
            Notificacion.correo_enviado.is_(None), Notificacion.leida == False,  # noqa: E712
            Notificacion.fecha <= ahora - DEMORA, Notificacion.fecha >= ahora - ANTIGUEDAD_MAXIMA,
        )
    }
    enviados = 0
    for usuario_id in sorted(usuarios_con_pendientes):
        usuario = db.get(Usuario, usuario_id)
        if usuario is None or usuario.correo_notificaciones is False or not usuario.correo:
            continue
        # Solo las que todavía se muestran (examen visible, "cierra pronto" sin entregar...)
        pendientes = [
            (n, c) for n, c in notificaciones._vigentes(db, usuario, ahora)
            if n.correo_enviado is None and not n.leida and ahora - ANTIGUEDAD_MAXIMA <= n.fecha <= ahora - DEMORA
        ]
        if not pendientes:
            continue
        # Se reclaman antes de enviar: si otro proceso ya las tomó, no se repiten
        marca = ahora_utc()
        db.query(Notificacion).filter(
            Notificacion.id.in_([n.id for n, _ in pendientes]), Notificacion.correo_enviado.is_(None),
        ).update({Notificacion.correo_enviado: marca}, synchronize_session=False)
        db.commit()
        propias = {fila.id for fila in db.query(Notificacion.id).filter(
            Notificacion.id.in_([n.id for n, _ in pendientes]), Notificacion.correo_enviado == marca)}
        pendientes = [(n, c) for n, c in pendientes if n.id in propias]
        if not pendientes:
            continue
        actores = {n.actor_id for n, _ in pendientes if n.actor_id}
        nombres = {u.id: u.nombre for u in db.query(Usuario.id, Usuario.nombre).filter(Usuario.id.in_(actores))} if actores else {}
        solicitudes = notificaciones.solicitudes_de(pendientes, db)
        avisos = [notificaciones.notificacion_a_dict(n, c, nombres, solicitudes) for n, c in pendientes]
        asunto, texto, cuerpo_html = armar_correo(usuario.nombre or "", avisos, ahora)
        correo.enviar(usuario.correo, asunto, texto, cuerpo_html)  # un fallo se registra y no se reintenta
        enviados += 1
    return enviados


def procesar(db: Session | None = None) -> dict:
    """Un ciclo completo. Nunca lanza: un error se registra y el siguiente ciclo lo vuelve a intentar."""
    import configuracion
    propia = db is None
    db = db or SessionLocal()
    resumen = {"entregas_automaticas": 0, "por_vencer": 0, "correos": 0, "push": 0}
    try:
        resumen["entregas_automaticas"] = configuracion.entregar_vencidos(db)
        ahora = ahora_utc()
        resumen["por_vencer"] = generar_por_vencer_todos(db, ahora)
        resumen["correos"] = enviar_pendientes(db, ahora)
        import push  # 6.11: los mismos avisos, al celular
        resumen["push"] = push.enviar_pendientes(db, ahora)
        import limites  # los intentos que ya no cuentan para ningún límite
        limites.borrar_viejos(db, ahora)
        import documentos  # los documentos analizados que ya caducaron (fase 3)
        documentos.borrar_vencidos(db, ahora)
        if resumen["correos"]:
            print(f"INFO avisos por correo: {resumen['correos']} usuario(s)")
    except Exception as e:
        db.rollback()
        print(f"ERROR en los avisos por correo: {e}")
    finally:
        if propia:
            db.close()
    return resumen


_detener = threading.Event()


def iniciar_tarea_periodica() -> threading.Thread | None:
    minutos = minutos_entre_ciclos()
    if minutos <= 0:
        return None
    _detener.clear()

    def bucle():
        while not _detener.wait(minutos * 60):
            procesar()

    hilo = threading.Thread(target=bucle, name="avisos-correo", daemon=True)
    hilo.start()
    print(f"[avisos] Notificaciones por correo cada {minutos:g} min"
          + ("" if correo.configurado() else " (SMTP sin configurar: se escriben en la consola)"))
    return hilo


def detener_tarea_periodica():
    _detener.set()
