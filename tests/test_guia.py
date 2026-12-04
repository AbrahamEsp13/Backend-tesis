"""6.3 Guía de estudio: material sin preguntas, caché por firma, activación, permisos y regeneración."""
import pytest

import guia
from database import Cuestionario

PREGUNTAS = [
    {"pregunta": "PREGUNTA SECRETA 1", "opciones": ["a", "b"], "respuesta_correcta": "a", "justificacion_pedagogica": "j",
     "fuente": {"texto": "cita", "fragmento": "Las clases definen atributos y métodos.", "pagina": 4, "pagina_fin": 5}},
    {"pregunta": "PREGUNTA SECRETA 2", "opciones": ["a", "b"], "respuesta_correcta": "b", "justificacion_pedagogica": "j",
     "fuente": {"texto": "La herencia reutiliza código.", "pagina": 2, "pagina_fin": 2}},
    {"pregunta": "repetida", "opciones": ["a", "b"], "respuesta_correcta": "a",
     "fuente": {"texto": "cita", "fragmento": "Las clases definen atributos y métodos.", "pagina": 4, "pagina_fin": 5}},
    {"pregunta": "manual sin fuente", "opciones": ["a", "b"], "respuesta_correcta": "a"},
]


# ---------- Lógica ----------

def test_fragmentos_sin_repetir_y_en_orden_del_documento():
    fragmentos = guia.fragmentos_del_examen(PREGUNTAS)
    assert [f["texto"] for f in fragmentos] == ["La herencia reutiliza código.", "Las clases definen atributos y métodos."]
    assert [f["numero"] for f in fragmentos] == [1, 2]


def test_el_prompt_no_lleva_las_preguntas():
    prompt = guia.construir_prompt("Parcial", "POO", guia.fragmentos_del_examen(PREGUNTAS))
    assert "La herencia reutiliza código." in prompt and "(página 2)" in prompt
    assert "PREGUNTA SECRETA" not in prompt and "manual sin fuente" not in prompt


def test_validar_guia_agrega_paginas_y_descarta_temas_vacios():
    fragmentos = guia.fragmentos_del_examen(PREGUNTAS)
    datos = {"introduccion": "  Intro  ", "temas": [
        {"titulo": "Clases", "resumen": "Definen.", "ideas_clave": ["Atributos", "", "Métodos"], "fragmentos": [2, 99]},
        {"titulo": "", "resumen": "sin título", "ideas_clave": [], "fragmentos": []},
        {"titulo": "Herencia", "resumen": "Reutiliza.", "ideas_clave": ["Subclase"], "fragmentos": [1, 2]},
    ]}
    resultado = guia.validar_guia(datos, fragmentos)
    assert resultado["introduccion"] == "Intro"
    assert [t["titulo"] for t in resultado["temas"]] == ["Clases", "Herencia"]
    assert resultado["temas"][0]["paginas"] == [4, 5] and resultado["temas"][0]["ideas_clave"] == ["Atributos", "Métodos"]
    assert resultado["temas"][1]["paginas"] == [2, 5]
    with pytest.raises(guia.generacion.RespuestaInvalida):
        guia.validar_guia({"temas": []}, fragmentos)


# ---------- Endpoints ----------

@pytest.fixture
def ia(monkeypatch):
    llamadas = []

    def generar_guia(prompt):
        llamadas.append(prompt)
        return {"introduccion": f"Guía {len(llamadas)}", "temas": [
            {"titulo": "Clases", "resumen": "Resumen.", "ideas_clave": ["Idea"], "fragmentos": [1]}]}
    monkeypatch.setattr(guia.generacion, "generar_guia", generar_guia)
    return llamadas


@pytest.fixture
def examen(clase_con_examen, db):
    cuestionario = db.get(Cuestionario, clase_con_examen["examen_id"])
    cuestionario.preguntas_json = PREGUNTAS
    db.commit()
    return clase_con_examen


def activar(cliente, datos, activa=True):
    respuesta = cliente.put(f"/api/cuestionarios/{datos['examen_id']}/configuracion", headers=datos["docente"],
                            json={"guia_estudio": activa})
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["configuracion"]


def test_el_estudiante_la_ve_solo_si_esta_activa(cliente, examen, ia):
    ruta = f"/api/cuestionarios/{examen['examen_id']}/guia"
    assert cliente.get(ruta, headers=examen["estudiante"]).status_code == 403
    # El docente puede verla antes de activarla (vista previa)
    docente = cliente.get(ruta, headers=examen["docente"]).json()
    assert docente["activa"] is False and docente["guia"]["temas"][0]["paginas"] == [2, 2]

    assert activar(cliente, examen)["guia_estudio"] is True
    # La lista de evaluaciones del estudiante lo indica
    evaluaciones = cliente.get("/api/cuestionarios", headers=examen["estudiante"]).json()["data"]
    assert evaluaciones[0]["configuracion"]["guia_estudio"] is True
    estudiante = cliente.get(ruta, headers=examen["estudiante"]).json()
    assert estudiante["guia"]["introduccion"] == "Guía 1"  # la misma, guardada: no se volvió a generar
    assert "activa" not in estudiante and "firma" not in estudiante["guia"]
    assert len(ia) == 1


def test_se_regenera_sola_si_cambia_el_material(cliente, examen, ia, db):
    ruta = f"/api/cuestionarios/{examen['examen_id']}/guia"
    cliente.get(ruta, headers=examen["docente"])
    cliente.get(ruta, headers=examen["docente"])
    assert len(ia) == 1
    cuestionario = db.get(Cuestionario, examen["examen_id"])
    cuestionario.preguntas_json = PREGUNTAS[:1]
    db.commit()
    assert cliente.get(ruta, headers=examen["docente"]).json()["guia"]["introduccion"] == "Guía 2"


def test_regenerar_con_limite_diario(cliente, examen, ia):
    ruta = f"/api/cuestionarios/{examen['examen_id']}/guia"
    activar(cliente, examen)
    assert cliente.post(f"{ruta}/regenerar", headers=examen["estudiante"]).status_code == 403
    cliente.get(ruta, headers=examen["docente"])
    for restantes in range(guia.MAX_REGENERACIONES - 1, -1, -1):
        respuesta = cliente.post(f"{ruta}/regenerar", headers=examen["docente"]).json()
        assert respuesta["regeneraciones_restantes"] == restantes
    assert cliente.post(f"{ruta}/regenerar", headers=examen["docente"]).status_code == 429
    assert len(ia) == 1 + guia.MAX_REGENERACIONES


def test_permisos_y_examen_sin_material(cliente, registrar, examen, ia, db):
    ruta = f"/api/cuestionarios/{examen['examen_id']}/guia"
    activar(cliente, examen)
    otro, _ = registrar("beto", "estudiante")  # no está en la clase
    assert cliente.get(ruta, headers=otro).status_code == 404
    otro_docente, _ = registrar("eva", "docente")
    assert cliente.get(ruta, headers=otro_docente).status_code == 404

    cuestionario = db.get(Cuestionario, examen["examen_id"])
    cuestionario.preguntas_json = [PREGUNTAS[3]]
    db.commit()
    assert cliente.get(ruta, headers=examen["estudiante"]).status_code == 409
    assert len(ia) == 0


def test_si_la_ia_falla(cliente, examen, monkeypatch, db):
    def falla(prompt):
        raise RuntimeError("sin conexión")
    monkeypatch.setattr(guia.generacion, "generar_guia", falla)
    assert cliente.get(f"/api/cuestionarios/{examen['examen_id']}/guia", headers=examen["docente"]).status_code == 502
    db.expire_all()
    assert db.get(Cuestionario, examen["examen_id"]).guia_json is None
