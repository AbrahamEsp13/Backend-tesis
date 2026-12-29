"""6.11 Avisos en el dispositivo (Web Push): suscripciones y envío de las notificaciones pendientes."""
import datetime

import pytest

import push
from database import Notificacion, SuscripcionPush, ahora_utc
from generar_claves_push import generar_claves
from tests.conftest import PASSWORD

ENDPOINT = "https://fcm.googleapis.com/fcm/send/abc123"
CLAVES = {"p256dh": "B" + "x" * 86, "auth": "a" * 22}


@pytest.fixture
def con_claves(monkeypatch):
    for nombre, valor in generar_claves().items():
        monkeypatch.setenv(nombre, valor)
    monkeypatch.setenv("VAPID_CONTACTO", "mailto:pruebas@correo.com")
    monkeypatch.setattr(push, "avisar_pronto", lambda: None)  # sin hilos en las pruebas


@pytest.fixture
def enviados(monkeypatch):
    """Reemplaza el envío real: guarda (endpoint, datos) y responde True (o lo que diga `respuesta`)."""
    lista = []
    estado = {"respuesta": True}

    def falso(suscripcion, datos):
        lista.append((suscripcion.endpoint, datos))
        return estado["respuesta"]

    monkeypatch.setattr(push, "_enviar", falso)
    return lista, estado


def suscribir(cliente, encabezados, endpoint=ENDPOINT):
    return cliente.post("/api/push/suscripciones", headers=encabezados, json={"endpoint": endpoint, "keys": CLAVES})


def envejecer(db, minutos=2):
    for n in db.query(Notificacion).all():
        n.fecha = ahora_utc() - datetime.timedelta(minutes=minutos)
    db.commit()


def entregar(cliente, encabezados, examen_id):
    assert cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=encabezados,
                        json={"respuestas": {"0": "a"}}).status_code == 200


def test_sin_claves_no_se_ofrece(cliente, registrar, monkeypatch):
    monkeypatch.delenv("VAPID_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("VAPID_PRIVATE_KEY", raising=False)
    ana, _ = registrar("ana")
    assert cliente.get("/api/push/clave").json() == {"disponible": False, "clave_publica": None}
    assert suscribir(cliente, ana).status_code == 503


def test_suscribir_y_desuscribir(cliente, registrar, db, con_claves):
    ana, _ = registrar("ana")
    beto, usuario_beto = registrar("beto")
    clave = cliente.get("/api/push/clave").json()
    assert clave["disponible"] is True and len(clave["clave_publica"]) == 87

    assert suscribir(cliente, ana).status_code == 200
    assert suscribir(cliente, ana).status_code == 200  # el mismo dispositivo no se duplica
    assert db.query(SuscripcionPush).count() == 1

    # Solo servicios de avisos conocidos y por https
    assert suscribir(cliente, ana, "https://mi-servidor.com/push").status_code == 400
    assert suscribir(cliente, ana, "http://fcm.googleapis.com/fcm/send/x").status_code == 400
    assert suscribir(cliente, ana, "https://fcm.googleapis.com.evil.com/x").status_code == 400
    assert suscribir(cliente, ana, "https://web.push.apple.com/abc").status_code == 200

    # El mismo celular con otra cuenta pasa a esa cuenta
    suscribir(cliente, beto)
    db.expire_all()
    assert db.query(SuscripcionPush).filter_by(endpoint=ENDPOINT).one().usuario_id == usuario_beto["id"]

    # Ana no puede quitar el dispositivo de Beto
    cliente.request("DELETE", "/api/push/suscripciones", headers=ana, json={"endpoint": ENDPOINT})
    assert db.query(SuscripcionPush).filter_by(endpoint=ENDPOINT).count() == 1
    cliente.request("DELETE", "/api/push/suscripciones", headers=beto, json={"endpoint": ENDPOINT})
    assert db.query(SuscripcionPush).filter_by(endpoint=ENDPOINT).count() == 0


def test_maximo_de_dispositivos(cliente, registrar, db, con_claves):
    ana, _ = registrar("ana")
    for i in range(push.MAXIMO_POR_USUARIO + 2):
        suscribir(cliente, ana, f"{ENDPOINT}-{i}")
    assert db.query(SuscripcionPush).count() == push.MAXIMO_POR_USUARIO


def test_la_entrega_llega_al_celular_una_vez(cliente, clase_con_examen, db, con_claves, enviados):
    lista, _ = enviados
    d = clase_con_examen
    suscribir(cliente, d["docente"])
    entregar(cliente, d["estudiante"], d["examen_id"])

    assert push.enviar_pendientes(db, ahora_utc()) == 0  # todavía no pasa la demora
    envejecer(db)
    assert push.enviar_pendientes(db, ahora_utc()) == 1
    endpoint, datos = lista[0]
    assert endpoint == ENDPOINT
    assert datos["titulo"] == "ana entregó «Examen»"
    assert datos["enlace"].endswith(f"/app/resultados/{d['examen_id']}")
    assert datos["etiqueta"].startswith("aviso-")

    assert push.enviar_pendientes(db, ahora_utc()) == 0  # no se repite


def test_otra_entrega_reemplaza_el_aviso(cliente, registrar, clase_con_examen, db, con_claves, enviados):
    lista, _ = enviados
    d = clase_con_examen
    suscribir(cliente, d["docente"])
    entregar(cliente, d["estudiante"], d["examen_id"])
    envejecer(db)
    push.enviar_pendientes(db, ahora_utc())

    beto, _ = registrar("beto")
    cliente.post("/api/clases/unirse", headers=beto, json={"codigo": d["clase"]["codigo"]})
    entregar(cliente, beto, d["examen_id"])
    envejecer(db)
    assert push.enviar_pendientes(db, ahora_utc()) == 1
    assert lista[1][1]["titulo"] == "beto y 1 entrega más en «Examen»"
    assert lista[1][1]["etiqueta"] == lista[0][1]["etiqueta"]  # el celular reemplaza el anterior


def test_leida_o_sin_dispositivo_no_se_manda(cliente, clase_con_examen, db, con_claves, enviados):
    lista, _ = enviados
    d = clase_con_examen
    entregar(cliente, d["estudiante"], d["examen_id"])
    envejecer(db)
    assert push.enviar_pendientes(db, ahora_utc()) == 0  # el docente no activó ningún dispositivo

    suscribir(cliente, d["docente"])
    cliente.put("/api/notificaciones/leidas", headers=d["docente"])
    assert push.enviar_pendientes(db, ahora_utc()) == 0
    assert lista == []


def test_varios_avisos_van_en_un_resumen(cliente, clase_con_examen, crear_cuestionario, db, con_claves, enviados):
    lista, _ = enviados
    d = clase_con_examen
    suscribir(cliente, d["estudiante"])
    for nombre in ("Parcial 1", "Parcial 2"):
        examen_id = crear_cuestionario(d["usuario_docente"]["id"], nombre=nombre)
        cliente.post(f"/api/clases/{d['clase']['id']}/cuestionarios/{examen_id}", headers=d["docente"])
    envejecer(db)
    assert push.enviar_pendientes(db, ahora_utc()) == 1
    datos = lista[0][1]
    assert datos["titulo"] == "Tienes 2 avisos nuevos en QuizAI"
    assert "Parcial 1" in datos["cuerpo"] and "Parcial 2" in datos["cuerpo"]


def test_dispositivo_que_ya_no_existe_se_borra(cliente, clase_con_examen, db, con_claves, enviados):
    _, estado = enviados
    estado["respuesta"] = False  # el servicio respondió 410
    d = clase_con_examen
    suscribir(cliente, d["docente"])
    entregar(cliente, d["estudiante"], d["examen_id"])
    envejecer(db)
    push.enviar_pendientes(db, ahora_utc())
    assert db.query(SuscripcionPush).count() == 0


def test_aviso_de_prueba(cliente, registrar, con_claves, enviados):
    lista, _ = enviados
    ana, _ = registrar("ana")
    assert cliente.post("/api/push/prueba", headers=ana).status_code == 409  # sin dispositivo
    suscribir(cliente, ana)
    assert cliente.post("/api/push/prueba", headers=ana).json() == {"enviados": 1}
    assert lista[0][1]["etiqueta"] == "prueba"


def test_se_borran_con_la_cuenta(cliente, registrar, db, con_claves):
    ana, usuario = registrar("ana")
    suscribir(cliente, ana)
    respuesta = cliente.request("DELETE", f"/api/usuarios/{usuario['id']}", headers=ana, json={"password": PASSWORD})
    assert respuesta.status_code == 200
    assert db.query(SuscripcionPush).count() == 0


def test_envio_real_cifra_el_aviso(con_claves, monkeypatch):
    """pywebpush arma y cifra la petición con las claves del .env (sin red: se intercepta el POST)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    import base64

    navegador = ec.generate_private_key(ec.SECP256R1())
    p256dh = base64.urlsafe_b64encode(navegador.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)).rstrip(b"=").decode()
    peticiones = []

    class Respuesta:
        status_code = 201
        text = ""
        headers = {}

    def post_falso(url, data=None, headers=None, timeout=None, **_):
        peticiones.append({"url": url, "headers": headers, "data": data})
        return Respuesta()

    import requests
    monkeypatch.setattr(requests, "post", post_falso)
    suscripcion = SuscripcionPush(endpoint=ENDPOINT, p256dh=p256dh, auth="a" * 22)
    assert push._enviar(suscripcion, {"titulo": "Hola"}) is True
    assert peticiones[0]["url"] == ENDPOINT
    assert peticiones[0]["headers"]["Authorization"].startswith("vapid ")
    assert b"Hola" not in peticiones[0]["data"]  # va cifrado
