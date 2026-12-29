"""6.10 Ajustes por alumno: tiempo extra, letra grande y lectura en voz alta."""
from database import AjusteEstudiante, InicioIntento
from tests.conftest import PASSWORD
from tests.test_configuracion import configurar, entregar, iniciar, mover_inicio


def ruta(datos, estudiante_id=None):
    estudiante_id = estudiante_id or datos["usuario_estudiante"]["id"]
    return f"/api/clases/{datos['clase']['id']}/estudiantes/{estudiante_id}/ajustes"


def guardar(cliente, datos, **ajustes):
    return cliente.put(ruta(datos), headers=datos["docente"], json=ajustes)


def ajustes_en_detalle(cliente, datos):
    detalle = cliente.get(f"/api/clases/{datos['clase']['id']}", headers=datos["docente"]).json()
    return detalle["estudiantes"][0]["ajustes"]


def test_guardar_y_ver_en_la_clase(cliente, clase_con_examen, db):
    d = clase_con_examen
    assert ajustes_en_detalle(cliente, d) == {"tiempo_extra": 0, "letra_grande": False, "lectura_voz": False}

    respuesta = guardar(cliente, d, tiempo_extra=25, letra_grande=True, lectura_voz=True)
    assert respuesta.status_code == 200
    assert ajustes_en_detalle(cliente, d) == {"tiempo_extra": 25, "letra_grande": True, "lectura_voz": True}

    # Sin ningún ajuste no queda fila
    guardar(cliente, d)
    assert db.query(AjusteEstudiante).count() == 0
    assert ajustes_en_detalle(cliente, d)["tiempo_extra"] == 0


def test_validaciones_y_permisos(cliente, registrar, clase_con_examen):
    d = clase_con_examen
    assert guardar(cliente, d, tiempo_extra=30).status_code == 422          # solo 0, 25, 50 o 100
    assert cliente.put(ruta(d), headers=d["estudiante"], json={}).status_code == 403
    otro, _ = registrar("otro", "docente")
    assert cliente.put(ruta(d), headers=otro, json={"letra_grande": True}).status_code == 403
    _, beto = registrar("beto")
    assert cliente.put(ruta(d, beto["id"]), headers=d["docente"], json={"letra_grande": True}).status_code == 404


def test_tiempo_extra_alarga_el_intento(cliente, clase_con_examen, db):
    d = clase_con_examen
    configurar(cliente, d, tiempo_limite=10)
    guardar(cliente, d, tiempo_extra=50, lectura_voz=True)

    inicio = iniciar(cliente, d).json()
    assert 14 * 60 < inicio["segundos_restantes"] <= 15 * 60
    assert inicio["ajustes"] == {"tiempo_extra": 50, "letra_grande": False, "lectura_voz": True}

    # A los 12 minutos todavía está a tiempo (10 + 50 %)
    mover_inicio(db, inicio["inicio_id"], 12)
    assert entregar(cliente, d, inicio["inicio_id"]).json()["intento"]["fuera_de_tiempo"] is False

    tarde = iniciar(cliente, d).json()["inicio_id"]
    mover_inicio(db, tarde, 17)
    assert entregar(cliente, d, tarde).json()["intento"]["fuera_de_tiempo"] is True


def test_el_ajuste_se_copia_al_iniciar(cliente, clase_con_examen, db):
    d = clase_con_examen
    configurar(cliente, d, tiempo_limite=10)
    guardar(cliente, d, tiempo_extra=100)
    inicio_id = iniciar(cliente, d).json()["inicio_id"]

    # Bajarlo no acorta el intento en curso
    guardar(cliente, d, tiempo_extra=25)
    db.expire_all()
    assert db.get(InicioIntento, inicio_id).tiempo_extra == 100
    assert iniciar(cliente, d).json()["segundos_restantes"] > 19 * 60


def test_subirlo_alarga_el_intento_en_curso(cliente, clase_con_examen, db):
    d = clase_con_examen
    configurar(cliente, d, tiempo_limite=10)
    inicio = iniciar(cliente, d).json()
    assert inicio["segundos_restantes"] <= 10 * 60
    guardar(cliente, d, tiempo_extra=25)
    assert 12 * 60 < iniciar(cliente, d).json()["segundos_restantes"] <= 12.5 * 60


def test_el_estudiante_ve_sus_ajustes_en_la_lista(cliente, clase_con_examen):
    d = clase_con_examen
    guardar(cliente, d, tiempo_extra=25, letra_grande=True)
    lista = cliente.get("/api/cuestionarios", headers=d["estudiante"]).json()["data"]
    assert lista[0]["mis_ajustes"] == {"tiempo_extra": 25, "letra_grande": True, "lectura_voz": False}


def test_se_borran_con_la_cuenta(cliente, clase_con_examen, db):
    d = clase_con_examen
    guardar(cliente, d, letra_grande=True)
    estudiante_id = d["usuario_estudiante"]["id"]
    respuesta = cliente.request("DELETE", f"/api/usuarios/{estudiante_id}", headers=d["estudiante"], json={"password": PASSWORD})
    assert respuesta.status_code == 200, respuesta.text
    assert db.query(AjusteEstudiante).count() == 0


def test_el_borrador_devuelve_el_tiempo_real(cliente, clase_con_examen):
    """El navegador alarga su cuenta regresiva si el docente sube el tiempo extra mientras responde."""
    d = clase_con_examen
    configurar(cliente, d, tiempo_limite=10)
    inicio_id = iniciar(cliente, d).json()["inicio_id"]
    guardar(cliente, d, tiempo_extra=50)
    respuesta = cliente.put(f"/api/inicios/{inicio_id}/borrador", headers=d["estudiante"], json={"respuestas": {"0": "a"}})
    assert respuesta.status_code == 200
    assert 14 * 60 < respuesta.json()["segundos_restantes"] <= 15 * 60
