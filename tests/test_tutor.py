"""6.1 Tutor sobre una pregunta revisada: contexto, permisos, conversación guardada y límites."""
import pytest

import tutor
from database import ConversacionTutor, Cuestionario


# ---------- Lógica ----------

def test_contexto_con_fragmento_clave_y_respuesta_del_estudiante():
    pregunta = {"pregunta": "¿Qué es una clase?", "opciones": ["a) molde", "b) objeto"], "respuesta_correcta": "a) molde",
                "justificacion_pedagogica": "La clase define.",
                "fuente": {"texto": "cita", "fragmento": "Una clase es el molde de sus objetos.", "pagina": 4, "pagina_fin": 5}}
    contexto = tutor.contexto_de_pregunta(pregunta, "b) objeto", None)
    assert "Una clase es el molde de sus objetos." in contexto and "páginas 4 a 5" in contexto
    assert "RESPUESTA CORRECTA: a) molde" in contexto
    assert "RESPUESTA DEL ESTUDIANTE: b) objeto (incorrecta)" in contexto
    assert "La clase define." in contexto


def test_contexto_sin_fuente_y_respuesta_corta():
    pregunta = {"pregunta": "Define herencia", "tipo": "respuesta_corta", "opciones": [], "respuesta_correcta": "Reutilizar"}
    contexto = tutor.contexto_de_pregunta(pregunta, None, {"texto": "copiar", "puntaje": 0.5, "comentario": "Incompleta", "estado": "ia"})
    assert "no disponible" in contexto
    assert "RESPUESTA MODELO: Reutilizar" in contexto
    assert "LO QUE ESCRIBIÓ EL ESTUDIANTE: copiar" in contexto and "0.5 de 1" in contexto and "Incompleta" in contexto
    assert "OPCIONES" not in contexto


# ---------- Endpoints ----------

@pytest.fixture
def ia(monkeypatch):
    """Reemplaza a Gemini: registra las instrucciones y los mensajes con que se llamó."""
    llamadas = []

    def conversar(instrucciones, mensajes):
        llamadas.append({"instrucciones": instrucciones, "mensajes": [dict(m) for m in mensajes]})
        return f"Respuesta {len(llamadas)}"
    monkeypatch.setattr(tutor.generacion, "conversar", conversar)
    return llamadas


def entregar(cliente, datos, respuestas):
    respuesta = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["estudiante"],
                             json={"respuestas": respuestas})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["intento"]["id"]


def test_conversacion_sobre_una_pregunta(cliente, clase_con_examen, ia):
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    estudiante = clase_con_examen["estudiante"]
    ruta = f"/api/intentos/{intento_id}/tutor/1"

    vacia = cliente.get(ruta, headers=estudiante).json()
    assert vacia == {"mensajes": [], "turnos_restantes": tutor.MAX_TURNOS, "restantes": tutor.MENSAJES_DIARIOS, "limite": tutor.MENSAJES_DIARIOS}

    primera = cliente.post(ruta, headers=estudiante, json={"mensaje": "¿Por qué no es la a?"})
    assert primera.status_code == 200, primera.text
    assert primera.json()["mensajes"] == [{"rol": "estudiante", "texto": "¿Por qué no es la a?"}, {"rol": "tutor", "texto": "Respuesta 1"}]
    # El tutor conoce la pregunta, la clave y lo que eligió el estudiante
    assert "p2" in ia[0]["instrucciones"] and "RESPUESTA CORRECTA: b" in ia[0]["instrucciones"]
    assert "RESPUESTA DEL ESTUDIANTE: a (incorrecta)" in ia[0]["instrucciones"]

    segunda = cliente.post(ruta, headers=estudiante, json={"mensaje": "Dame un ejemplo"}).json()
    assert len(segunda["mensajes"]) == 4
    assert segunda["turnos_restantes"] == tutor.MAX_TURNOS - 2 and segunda["restantes"] == tutor.MENSAJES_DIARIOS - 2
    # La IA recibe la conversación completa
    assert [m["rol"] for m in ia[1]["mensajes"]] == ["estudiante", "tutor", "estudiante"]

    # Se retoma al volver; otra pregunta tiene su propia conversación
    assert len(cliente.get(ruta, headers=estudiante).json()["mensajes"]) == 4
    assert cliente.get(f"/api/intentos/{intento_id}/tutor/0", headers=estudiante).json()["mensajes"] == []


def test_la_conversacion_sigue_a_la_pregunta_si_el_docente_reordena(cliente, clase_con_examen, ia, db):
    intento_id = entregar(cliente, clase_con_examen, {"0": "a", "1": "a"})
    estudiante = clase_con_examen["estudiante"]
    cliente.post(f"/api/intentos/{intento_id}/tutor/1", headers=estudiante, json={"mensaje": "¿Por qué?"})
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.preguntas_json = list(reversed(cuestionario.preguntas_json))
    db.commit()
    assert len(cliente.get(f"/api/intentos/{intento_id}/tutor/0", headers=estudiante).json()["mensajes"]) == 2
    assert cliente.get(f"/api/intentos/{intento_id}/tutor/1", headers=estudiante).json()["mensajes"] == []


def test_permisos(cliente, registrar, clase_con_examen, ia):
    intento_id = entregar(cliente, clase_con_examen, {})
    otro, _ = registrar("beto", "estudiante")
    ruta = f"/api/intentos/{intento_id}/tutor/0"
    assert cliente.post(ruta, headers=otro, json={"mensaje": "hola"}).status_code == 404
    assert cliente.get(ruta, headers=clase_con_examen["docente"]).status_code == 403
    assert cliente.post(f"/api/intentos/{intento_id}/tutor/9", headers=clase_con_examen["estudiante"], json={"mensaje": "hola"}).status_code == 404
    assert cliente.post(ruta, headers=clase_con_examen["estudiante"], json={"mensaje": ""}).status_code == 422
    assert cliente.post(ruta, headers=clase_con_examen["estudiante"], json={"mensaje": "x" * (tutor.MAX_MENSAJE + 1)}).status_code == 422
    assert ia == []


def test_sin_respuestas_visibles_no_hay_tutor(cliente, clase_con_examen, ia, db):
    intento_id = entregar(cliente, clase_con_examen, {})
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.mostrar_respuestas = "nunca"
    db.commit()
    respuesta = cliente.post(f"/api/intentos/{intento_id}/tutor/0", headers=clase_con_examen["estudiante"], json={"mensaje": "¿Por qué?"})
    assert respuesta.status_code == 403
    assert ia == []


def test_limites_de_la_conversacion_y_del_dia(cliente, clase_con_examen, ia, monkeypatch):
    intento_id = entregar(cliente, clase_con_examen, {})
    estudiante = clase_con_examen["estudiante"]
    for _ in range(tutor.MAX_TURNOS):
        assert cliente.post(f"/api/intentos/{intento_id}/tutor/0", headers=estudiante, json={"mensaje": "?"}).status_code == 200
    assert cliente.post(f"/api/intentos/{intento_id}/tutor/0", headers=estudiante, json={"mensaje": "?"}).status_code == 409

    monkeypatch.setattr(tutor, "MENSAJES_DIARIOS", tutor.MAX_TURNOS + 1)
    assert cliente.post(f"/api/intentos/{intento_id}/tutor/1", headers=estudiante, json={"mensaje": "?"}).status_code == 200
    respuesta = cliente.post(f"/api/intentos/{intento_id}/tutor/1", headers=estudiante, json={"mensaje": "?"})
    assert respuesta.status_code == 429
    assert len(ia) == tutor.MAX_TURNOS + 1


def test_si_la_ia_falla_no_se_guarda_ni_cuenta(cliente, clase_con_examen, monkeypatch, db):
    intento_id = entregar(cliente, clase_con_examen, {})

    def falla(instrucciones, mensajes):
        raise RuntimeError("sin conexión")
    monkeypatch.setattr(tutor.generacion, "conversar", falla)
    respuesta = cliente.post(f"/api/intentos/{intento_id}/tutor/0", headers=clase_con_examen["estudiante"], json={"mensaje": "?"})
    assert respuesta.status_code == 502
    assert db.query(ConversacionTutor).count() == 0
    assert cliente.get(f"/api/intentos/{intento_id}/tutor/0", headers=clase_con_examen["estudiante"]).json()["restantes"] == tutor.MENSAJES_DIARIOS


def test_borrar_el_examen_borra_las_conversaciones(cliente, clase_con_examen, ia, db):
    intento_id = entregar(cliente, clase_con_examen, {})
    cliente.post(f"/api/intentos/{intento_id}/tutor/0", headers=clase_con_examen["estudiante"], json={"mensaje": "?"})
    assert db.query(ConversacionTutor).count() == 1
    assert cliente.delete(f"/api/cuestionarios/{clase_con_examen['examen_id']}", headers=clase_con_examen["docente"]).status_code == 200
    db.expire_all()
    assert db.query(ConversacionTutor).count() == 0
