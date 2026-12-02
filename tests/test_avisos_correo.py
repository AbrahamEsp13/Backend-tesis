"""4.8 Notificaciones por correo (avisos_correo.py)."""
import datetime

import pytest

import avisos_correo
from database import Cuestionario, Notificacion, ahora_utc


@pytest.fixture
def enviados(monkeypatch):
    lista = []
    monkeypatch.setattr(avisos_correo.correo, "enviar",
                        lambda destino, asunto, texto, html=None: lista.append({"destino": destino, "asunto": asunto, "texto": texto, "html": html}) or True)
    return lista


def envejecer(db, minutos=15):
    """Simula que las notificaciones se crearon hace `minutos`."""
    for n in db.query(Notificacion).all():
        n.fecha = ahora_utc() - datetime.timedelta(minutes=minutos)
    db.commit()


def entregar(cliente, encabezados, examen_id):
    assert cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=encabezados,
                        json={"respuestas": {"0": "a"}}).status_code == 200


def test_entrega_sin_leer_llega_por_correo_una_sola_vez(cliente, clase_con_examen, db, enviados):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])

    avisos_correo.procesar()
    assert enviados == []  # todavía no pasa la demora: quizá la ve en la app

    envejecer(db)
    assert avisos_correo.procesar()["correos"] == 1
    assert enviados[0]["destino"] == "docente@correo.com"
    assert enviados[0]["asunto"] == "ana entregó «Examen»"
    assert f"/app/resultados/{datos['examen_id']}" in enviados[0]["texto"]

    avisos_correo.procesar()
    assert len(enviados) == 1  # no se repite


def test_leida_en_la_app_no_se_manda(cliente, clase_con_examen, db, enviados):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    cliente.get(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["docente"])  # la marca leída
    envejecer(db)
    avisos_correo.procesar()
    assert enviados == []


def test_varios_avisos_van_en_un_correo_y_se_escapa_el_html(cliente, registrar, crear_cuestionario, db, enviados):
    docente, usuario_docente = registrar("docente", "docente")
    ana, _ = registrar("ana")
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    cliente.post("/api/clases/unirse", headers=ana, json={"codigo": clase["codigo"]})
    for nombre in ("Parcial <b>1</b>", "Parcial 2"):
        examen_id = crear_cuestionario(usuario_docente["id"], nombre=nombre, publicado=False)
        cliente.put(f"/api/cuestionarios/{examen_id}/publicar", headers=docente, json={"clases": [clase["id"]]})
    envejecer(db)
    avisos_correo.procesar()
    assert len(enviados) == 1
    assert enviados[0]["destino"] == "ana@correo.com" and enviados[0]["asunto"] == "Tienes 2 avisos nuevos en QuizAI"
    assert "Parcial &lt;b&gt;1&lt;/b&gt;" in enviados[0]["html"] and "<b>1</b>" not in enviados[0]["html"]
    assert "/app/configuracion" in enviados[0]["texto"]


def test_quien_los_desactiva_no_recibe_correos(cliente, clase_con_examen, db, enviados):
    datos = clase_con_examen
    respuesta = cliente.put("/api/notificaciones/preferencias", headers=datos["docente"], json={"correo": False})
    assert respuesta.status_code == 200
    login = cliente.post("/api/auth/login", json={"correo": "docente@correo.com", "password": "secreta123"}).json()
    assert login["usuario"]["correo_notificaciones"] is False
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    envejecer(db)
    avisos_correo.procesar()
    assert enviados == []
    assert notificaciones_en_app(cliente, datos["docente"]) == 1  # en la app sigue llegando


def notificaciones_en_app(cliente, encabezados):
    return cliente.get("/api/notificaciones", headers=encabezados).json()["no_leidas"]


def test_por_vencer_se_crea_sin_abrir_la_app(cliente, clase_con_examen, db, enviados):
    datos = clase_con_examen
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == datos["examen_id"]).first()
    cuestionario.fecha_limite = ahora_utc() + datetime.timedelta(hours=5)
    db.commit()
    assert avisos_correo.procesar()["por_vencer"] == 1
    envejecer(db)
    avisos_correo.procesar()
    assert enviados[0]["asunto"] == "«Examen» cierra pronto"
    assert "unas 5 horas" in enviados[0]["texto"]


def test_avisos_viejos_no_se_mandan(cliente, clase_con_examen, db, enviados):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    envejecer(db, minutos=60 * 24 * 3)
    avisos_correo.procesar()
    assert enviados == []


def test_procesar_desde_cron(cliente, monkeypatch, enviados):
    assert cliente.post("/api/notificaciones/procesar").status_code == 404  # sin CRON_TOKEN no existe
    monkeypatch.setenv("CRON_TOKEN", "token-de-cron-de-pruebas")
    assert cliente.post("/api/notificaciones/procesar", headers={"X-Cron-Token": "otro"}).status_code == 403
    respuesta = cliente.post("/api/notificaciones/procesar", headers={"X-Cron-Token": "token-de-cron-de-pruebas"})
    assert respuesta.status_code == 200 and respuesta.json()["correos"] == 0
