"""Límite de intentos (limites.py): inicio de sesión, registro, recuperación y códigos de clase."""
import datetime

import limites
from database import EventoLimite, ahora_utc
from tests.conftest import PASSWORD


def _login(cliente, correo, password, ip=None):
    encabezados = {"X-Forwarded-For": ip} if ip else {}
    return cliente.post("/api/auth/login", json={"correo": correo, "password": password}, headers=encabezados)


def test_login_se_bloquea_tras_cinco_fallos(cliente, registrar):
    registrar("ana")
    for _ in range(5):
        assert _login(cliente, "ana@correo.com", "equivocada").status_code == 401
    bloqueado = _login(cliente, "ana@correo.com", "equivocada")
    assert bloqueado.status_code == 429
    assert int(bloqueado.headers["Retry-After"]) > 0
    assert "minutos" in bloqueado.json()["detail"]
    # Ni con la contraseña correcta: si no, el bloqueo no serviría
    assert _login(cliente, "ana@correo.com", PASSWORD).status_code == 429


def test_correo_inexistente_se_bloquea_igual(cliente):
    for _ in range(5):
        assert _login(cliente, "nadie@correo.com", "x").status_code == 401
    assert _login(cliente, "nadie@correo.com", "x").status_code == 429


def test_login_correcto_reinicia_la_cuenta(cliente, registrar):
    registrar("ana")
    for _ in range(4):
        _login(cliente, "ana@correo.com", "equivocada")
    assert _login(cliente, "ana@correo.com", PASSWORD).status_code == 200
    for _ in range(4):
        assert _login(cliente, "ana@correo.com", "equivocada").status_code == 401


def test_bloqueo_por_cuenta_no_afecta_a_otras_ni_a_otra_red(cliente, registrar):
    registrar("ana")
    registrar("beto")
    for _ in range(5):
        _login(cliente, "ana@correo.com", "equivocada", ip="10.0.0.1")
    assert _login(cliente, "ana@correo.com", PASSWORD, ip="10.0.0.1").status_code == 429
    assert _login(cliente, "beto@correo.com", PASSWORD, ip="10.0.0.1").status_code == 200
    assert _login(cliente, "ana@correo.com", PASSWORD, ip="10.0.0.2").status_code == 200


def test_el_bloqueo_vence_con_la_ventana(cliente, registrar, db):
    registrar("ana")
    for _ in range(5):
        _login(cliente, "ana@correo.com", "equivocada")
    assert _login(cliente, "ana@correo.com", PASSWORD).status_code == 429
    # Simula que pasaron 16 minutos
    for evento in db.query(EventoLimite).all():
        evento.fecha -= datetime.timedelta(minutes=16)
    db.commit()
    assert _login(cliente, "ana@correo.com", PASSWORD).status_code == 200


def test_las_claves_se_guardan_como_hash(cliente, db):
    _login(cliente, "secreto@correo.com", "x", ip="203.0.113.7")
    claves = [evento.clave for evento in db.query(EventoLimite).all()]
    assert len(claves) == 3
    assert all("secreto" not in clave and "203.0.113.7" not in clave for clave in claves)


def test_codigos_de_clase_equivocados(cliente, registrar):
    encabezados, _ = registrar("ana")
    for _ in range(10):
        assert cliente.get("/api/clases/codigo/ZZZZZZ", headers=encabezados).status_code == 404
    assert cliente.get("/api/clases/codigo/ZZZZZZ", headers=encabezados).status_code == 429
    assert cliente.post("/api/clases/unirse", json={"codigo": "ZZZZZZ"}, headers=encabezados).status_code == 429
    # Otro estudiante (en otra red) no queda bloqueado
    otro, _ = registrar("beto")
    otro["X-Forwarded-For"] = "10.9.9.9"
    assert cliente.get("/api/clases/codigo/ZZZZZZ", headers=otro).status_code == 404


def test_registro_limitado_por_red(cliente):
    def registrar(i):
        return cliente.post("/api/auth/register", headers={"X-Forwarded-For": "10.1.1.1"}, json={
            "nombre": f"alumno{i}", "correo": f"alumno{i}@correo.com", "password": PASSWORD, "rol": "estudiante"})
    for i in range(limites.REGISTRO_IP.maximo):
        assert registrar(i).status_code == 200
    assert registrar(999).status_code == 429


def test_recuperacion_limitada_por_red(cliente):
    for _ in range(limites.RECUPERAR_IP.maximo):
        assert cliente.post("/api/auth/recuperar", json={"correo": "x@correo.com"}).status_code == 200
    assert cliente.post("/api/auth/recuperar", json={"correo": "x@correo.com"}).status_code == 429


def test_borrar_viejos(db):
    ahora = ahora_utc()
    db.add(EventoLimite(accion="login_ip", clave="a", fecha=ahora - datetime.timedelta(days=2)))
    db.add(EventoLimite(accion="login_ip", clave="b", fecha=ahora))
    db.commit()
    assert limites.borrar_viejos(db, ahora) == 1
    assert db.query(EventoLimite).count() == 1


def test_ip_directa_ignora_el_encabezado(monkeypatch):
    class Peticion:
        headers = {"x-forwarded-for": "1.1.1.1, 2.2.2.2"}
        client = type("C", (), {"host": "9.9.9.9"})()
    assert limites.ip_cliente(Peticion()) == "2.2.2.2"
    monkeypatch.setenv("IP_CLIENTE", "directo")
    assert limites.ip_cliente(Peticion()) == "9.9.9.9"
