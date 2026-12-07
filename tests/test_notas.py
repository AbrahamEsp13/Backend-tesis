"""6.7 Notas personales: guardar, editar y borrar, la misma nota en todos los intentos, Mis notas, privacidad y borrado."""
import datetime

from database import Cuestionario, Intento, NotaPregunta, TarjetaRepaso


def entregar(cliente, datos, respuestas):
    respuesta = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["estudiante"], json={"respuestas": respuestas})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["intento"]["id"]


def test_guardar_editar_y_borrar(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    assert cliente.get(f"/api/intentos/{intento_id}/notas", headers=estudiante).json()["notas"] == {}

    respuesta = cliente.put(f"/api/intentos/{intento_id}/notas/1", headers=estudiante, json={"texto": "  Repasar herencia  "})
    assert respuesta.status_code == 200 and respuesta.json()["nota"]["texto"] == "Repasar herencia"
    cliente.put(f"/api/intentos/{intento_id}/notas/1", headers=estudiante, json={"texto": "Repasar herencia y clases"})
    notas = cliente.get(f"/api/intentos/{intento_id}/notas", headers=estudiante).json()["notas"]
    assert list(notas) == ["1"] and notas["1"]["texto"] == "Repasar herencia y clases"
    assert db.query(NotaPregunta).count() == 1

    assert cliente.put(f"/api/intentos/{intento_id}/notas/1", headers=estudiante, json={"texto": "   "}).json() == {"nota": None}
    assert db.query(NotaPregunta).count() == 0
    # Borrar una que no existe no falla
    assert cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=estudiante, json={"texto": ""}).status_code == 200


def test_validaciones_y_privacidad(cliente, clase_con_examen, registrar):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a"})
    assert cliente.put(f"/api/intentos/{intento_id}/notas/7", headers=estudiante, json={"texto": "x"}).status_code == 404
    assert cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=estudiante, json={"texto": "x" * 2001}).status_code == 422
    cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=estudiante, json={"texto": "privada"})
    # Ni el docente ni otro estudiante ven ni escriben las notas del intento
    otro, _ = registrar("beto", "estudiante")
    for encabezados in (docente, otro):
        assert cliente.get(f"/api/intentos/{intento_id}/notas", headers=encabezados).status_code == 404
        assert cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=encabezados, json={"texto": "x"}).status_code == 404
    assert cliente.get("/api/notas", headers=docente).status_code == 403
    assert cliente.get("/api/notas", headers=otro).json() == {"examenes": []}


def test_la_misma_nota_en_todos_los_intentos_aunque_se_reordene(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    primero = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    cliente.put(f"/api/intentos/{primero}/notas/1", headers=estudiante, json={"texto": "nota de p2"})
    segundo = entregar(cliente, clase_con_examen, {"0": "a", "1": "b"})
    assert cliente.get(f"/api/intentos/{segundo}/notas", headers=estudiante).json()["notas"]["1"]["texto"] == "nota de p2"

    # El docente invierte el orden de las preguntas: la nota sigue a su pregunta
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.preguntas_json = list(reversed(cuestionario.preguntas_json))
    db.commit()
    assert list(cliente.get(f"/api/intentos/{segundo}/notas", headers=estudiante).json()["notas"]) == ["0"]


def test_mis_notas_y_preguntas_borradas(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    cliente.put(f"/api/intentos/{intento_id}/notas/1", headers=estudiante, json={"texto": "segunda"})
    cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=estudiante, json={"texto": "primera"})
    examenes = cliente.get("/api/notas", headers=estudiante).json()["examenes"]
    assert len(examenes) == 1 and examenes[0]["nombre_examen"] == "Examen" and examenes[0]["intento_id"] == intento_id
    assert [(n["numero"], n["pregunta"], n["texto"]) for n in examenes[0]["notas"]] == [(1, "p1", "primera"), (2, "p2", "segunda")]

    # El docente borra la pregunta 2: su nota desaparece
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.preguntas_json = cuestionario.preguntas_json[:1]
    db.commit()
    examenes = cliente.get("/api/notas", headers=estudiante).json()["examenes"]
    assert [n["texto"] for n in examenes[0]["notas"]] == ["primera"]
    db.expire_all()
    assert db.query(NotaPregunta).count() == 1


def test_la_nota_aparece_en_el_repaso(cliente, clase_con_examen, db):
    estudiante = clase_con_examen["estudiante"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})  # falla la 2
    cliente.put(f"/api/intentos/{intento_id}/notas/1", headers=estudiante, json={"texto": "acuérdate"})
    cliente.get("/api/repaso/resumen", headers=estudiante)
    db.expire_all()
    for tarjeta in db.query(TarjetaRepaso):
        tarjeta.proxima = datetime.datetime(2000, 1, 1)
    db.commit()
    tarjeta = cliente.get("/api/repaso", headers=estudiante).json()["tarjetas"][0]
    assert tarjeta["nota"] == "acuérdate"


def test_se_borran_con_el_examen_y_con_la_cuenta(cliente, clase_con_examen, registrar, db):
    estudiante, docente = clase_con_examen["estudiante"], clase_con_examen["docente"]
    intento_id = entregar(cliente, clase_con_examen, {"0": "a"})
    cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=estudiante, json={"texto": "x"})
    usuario = clase_con_examen["usuario_estudiante"]
    respuesta = cliente.request("DELETE", f"/api/usuarios/{usuario['id']}", headers=estudiante, json={"password": "secreta123"})
    assert respuesta.status_code == 200, respuesta.text
    assert db.query(NotaPregunta).count() == 0

    otra, usuario_otra = registrar("carla", "estudiante")
    cliente.post("/api/clases/unirse", headers=otra, json={"codigo": clase_con_examen["clase"]["codigo"]})
    intento_id = entregar(cliente, {**clase_con_examen, "estudiante": otra}, {"0": "a"})
    cliente.put(f"/api/intentos/{intento_id}/notas/0", headers=otra, json={"texto": "y"})
    assert db.query(NotaPregunta).count() == 1
    assert cliente.delete(f"/api/cuestionarios/{clase_con_examen['examen_id']}", headers=docente).status_code == 200
    db.expire_all()
    assert db.query(NotaPregunta).count() == 0 and db.query(Intento).count() == 0
