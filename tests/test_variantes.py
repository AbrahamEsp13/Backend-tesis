"""2.6 Preguntas equivalentes: generación, elección al iniciar y calificación con los ids originales."""
import pytest

import generacion
import versiones
from database import Cuestionario, Usuario
from identificadores import normalizar_preguntas

PREGUNTAS = [
    {"pregunta": "¿Cuánto es 2 + 2?", "opciones": ["a) 3", "b) 4", "c) 5"], "respuesta_correcta": "b) 4",
     "justificacion_pedagogica": "Suma básica", "puntuacion": 1,
     "fuente": {"texto": "dos más dos son cuatro", "pagina": 3, "pagina_fin": 3, "literal": True,
                "fragmento": "En aritmética, dos más dos son cuatro y tres más tres son seis."}},
    {"pregunta": "El agua hierve a 100 °C al nivel del mar", "tipo": "verdadero_falso", "opciones": ["Verdadero", "Falso"],
     "respuesta_correcta": "Verdadero", "justificacion_pedagogica": "j", "puntuacion": 1},
    {"pregunta": "Define célula", "tipo": "respuesta_corta", "opciones": [], "respuesta_correcta": "Unidad básica de la vida",
     "justificacion_pedagogica": "Debe decir unidad básica", "puntuacion": 2},
]

GENERADAS = {
    1: {"numero": 1, "pregunta": "¿Cuánto es 3 + 3?", "opciones": ["a) 6", "b) 5", "c) 9"], "respuesta_correcta": "a) 6",
        "justificacion_pedagogica": "Otra suma", "cita": "tres más tres son seis"},
    2: {"numero": 2, "pregunta": "El agua se congela a 50 °C", "opciones": [], "respuesta_correcta": "Falso",
        "justificacion_pedagogica": "Se congela a 0 °C", "cita": ""},
    3: {"numero": 3, "pregunta": "¿Qué es un tejido?", "opciones": [], "respuesta_correcta": "Conjunto de células",
        "justificacion_pedagogica": "Debe decir conjunto de células", "cita": ""},
}


@pytest.fixture
def ia(monkeypatch):
    llamadas = []

    def generar(items, originales):
        llamadas.append(items)
        resultado = {}
        for item in items:
            variante = generacion.validar_variante(GENERADAS[item["numero"]], originales[item["numero"]])
            if variante:
                resultado[item["numero"]] = variante
        return resultado
    monkeypatch.setattr(generacion, "generar_variantes", generar)
    return llamadas


@pytest.fixture
def examen(cliente, clase_con_examen, db):
    datos = clase_con_examen
    cuestionario = db.get(Cuestionario, datos["examen_id"])
    cuestionario.preguntas_json = normalizar_preguntas(PREGUNTAS)
    db.commit()
    return datos


def generar(cliente, datos, cuerpo=None):
    return cliente.post(f"/api/cuestionarios/{datos['examen_id']}/variantes", headers=datos["docente"], json=cuerpo)


# ---------- Lógica ----------

def test_validar_variante():
    original = normalizar_preguntas(PREGUNTAS)[0]
    assert generacion.validar_variante(GENERADAS[1], original)["correcta"] == 0
    assert generacion.validar_variante({**GENERADAS[1], "opciones": ["a) 6", "b) 5"]}, original) is None  # otro número de opciones
    assert generacion.validar_variante({**GENERADAS[1], "pregunta": "¿cuánto es 2 + 2?"}, original) is None  # igual a la original
    assert generacion.validar_variante({**GENERADAS[1], "respuesta_correcta": "z"}, original) is None


def test_la_variante_usa_los_ids_originales_por_papel():
    original = normalizar_preguntas(PREGUNTAS)[0]
    variante = {"id": "va_1", "base": versiones.huella(original), **generacion.validar_variante(GENERADAS[1], original)}
    efectiva = versiones.aplicar_variante(original, variante)
    assert efectiva["opciones"] == ["a) 6", "b) 5", "c) 9"] and efectiva["respuesta_correcta"] == "a) 6"
    # La correcta de la variante lleva el id de la correcta original; los distractores, los demás en orden
    ids = original["ids_opciones"]
    assert efectiva["ids_opciones"] == [ids[1], ids[0], ids[2]] and efectiva["id_correcta"] == ids[1]
    assert efectiva["id"] == original["id"] and "variantes" not in efectiva

    # Si el docente edita la pregunta, la variante queda desactualizada y se usa la original
    editada = {**original, "pregunta": "¿Cuánto es dos más dos?", "variantes": [variante]}
    assert versiones.preguntas_efectivas([editada], {"versiones": {original["id"]: "va_1"}})[0]["pregunta"] == "¿Cuánto es dos más dos?"


# ---------- Generar ----------

def test_generar_guarda_una_version_por_pregunta_y_gasta_un_credito(cliente, examen, db, ia):
    respuesta = generar(cliente, examen)
    assert respuesta.status_code == 200, respuesta.text
    datos = respuesta.json()
    assert datos["generadas"] == 3 and datos["listas"] == 3 and datos["pendientes"] == 0
    assert datos["creditos_disponibles"] == 4
    assert "tres más tres son seis" in ia[0][0]["contexto"]  # el fragmento de la pregunta es el contexto
    db.expire_all()
    preguntas = db.get(Cuestionario, examen["examen_id"]).preguntas_json
    assert preguntas[0]["variantes"][0]["fuente"]["texto"] == "tres más tres son seis"  # cita literal del mismo fragmento
    assert preguntas[1]["variantes"][0]["correcta"] == 1  # "Falso"

    assert generar(cliente, examen).status_code == 400  # ya están todas
    # Regenerar una sola, a pedido
    una = generar(cliente, examen, {"pregunta_ids": [preguntas[2]["id"]]}).json()
    assert una["generadas"] == 1 and una["creditos_disponibles"] == 4  # una sola: usa el cupo de regeneraciones
    assert una["regeneraciones_restantes"] == 9
    # Quitarla
    quitada = cliente.delete(f"/api/cuestionarios/{examen['examen_id']}/preguntas/{preguntas[2]['id']}/variantes", headers=examen["docente"])
    assert quitada.json()["estados"][preguntas[2]["id"]] == "sin"


def test_sin_creditos_no_se_genera(cliente, examen, db, ia):
    usuario = db.get(Usuario, examen["usuario_docente"]["id"])
    usuario.creditos_disponibles = 0
    db.commit()
    assert generar(cliente, examen).status_code == 429
    assert ia == []


def test_guardar_el_examen_conserva_las_variantes_y_editar_las_desactualiza(cliente, examen, ia):
    generar(cliente, examen)
    url = f"/api/cuestionarios/{examen['examen_id']}"
    preguntas = [p for p in cliente.get("/api/cuestionarios", headers=examen["docente"]).json()["data"][0]["preguntas_json"]]
    sin_variantes = [{k: v for k, v in p.items() if k != "variantes"} for p in preguntas]
    sin_variantes[0]["pregunta"] = "¿Cuánto es dos más dos?"
    assert cliente.put(url, headers=examen["docente"], json={"preguntas_json": sin_variantes}).status_code == 200
    estado = cliente.get(f"{url}/variantes", headers=examen["docente"]).json()
    assert estado["listas"] == 2 and estado["desactualizadas"] == 1


# ---------- Presentar y calificar ----------

def activar(cliente, datos, monkeypatch, todas=True):
    cliente.put(f"/api/cuestionarios/{datos['examen_id']}/configuracion", headers=datos["docente"], json={"preguntas_equivalentes": True})
    if todas:  # que toquen todas las variantes (al azar podría tocar la original)
        monkeypatch.setattr(versiones, "elegir_versiones",
                            lambda preguntas, rng=None: {p["id"]: versiones.variantes_validas(p)[0]["id"] for p in preguntas if versiones.variantes_validas(p)})


def test_el_estudiante_recibe_la_version_equivalente_sin_clave(cliente, examen, ia, monkeypatch):
    generar(cliente, examen)
    activar(cliente, examen, monkeypatch)
    # La lista del estudiante nunca trae las variantes
    lista = cliente.get("/api/cuestionarios", headers=examen["estudiante"]).json()["data"][0]
    assert all("variantes" not in p for p in lista["preguntas_json"])
    assert lista["configuracion"]["preguntas_equivalentes"] is True

    inicio = cliente.post(f"/api/cuestionarios/{examen['examen_id']}/inicio", headers=examen["estudiante"]).json()
    vistas = inicio["preguntas_json"]
    assert [p["pregunta"] for p in vistas] == ["¿Cuánto es 3 + 3?", "El agua se congela a 50 °C", "¿Qué es un tejido?"]
    for p in vistas:
        assert not {"respuesta_correcta", "id_correcta", "variantes", "version_equivalente", "justificacion_pedagogica"} & set(p)


def test_se_califica_con_la_version_que_le_toco(cliente, examen, ia, monkeypatch):
    generar(cliente, examen)
    activar(cliente, examen, monkeypatch)
    calificadas = []
    monkeypatch.setattr(generacion, "calificar_respuestas_cortas",
                        lambda items: calificadas.append(items) or {i["numero"]: {"puntaje": 1.0, "comentario": "Bien"} for i in items})
    inicio = cliente.post(f"/api/cuestionarios/{examen['examen_id']}/inicio", headers=examen["estudiante"]).json()
    vistas = inicio["preguntas_json"]
    respuestas = {"0": vistas[0]["ids_opciones"][0],  # "a) 6": la correcta de la variante
                  "1": vistas[1]["ids_opciones"][1],  # "Falso": correcta en la variante
                  "2": "Un conjunto de células"}
    entrega = cliente.post(f"/api/cuestionarios/{examen['examen_id']}/intentos", headers=examen["estudiante"],
                           json={"respuestas": respuestas, "inicio_id": inicio["inicio_id"]}).json()
    assert entrega["intento"]["calificacion"] == 10
    assert entrega["respuestas_correctas"][0] == "a) 6"
    assert calificadas[0][0]["referencia"] == "Conjunto de células"  # la respuesta modelo de su versión

    # La revisión muestra la versión que vio, con su clave
    revision = cliente.get(f"/api/intentos/{entrega['intento']['id']}", headers=examen["estudiante"]).json()
    assert revision["examen"]["preguntas_json"][0]["pregunta"] == "¿Cuánto es 3 + 3?"
    assert revision["examen"]["preguntas_json"][0]["version_equivalente"] is True
    assert revision["intento"]["respuestas"]["0"] == "a) 6"
    assert all("variantes" not in p for p in revision["examen"]["preguntas_json"])

    # Para las estadísticas del docente, la respuesta es la de la opción original con el mismo papel
    intentos = cliente.get(f"/api/cuestionarios/{examen['examen_id']}/intentos", headers=examen["docente"]).json()["data"]
    assert intentos[0]["respuestas"]["0"] == "b) 4" and intentos[0]["respuestas"]["1"] == "Verdadero"


def test_sin_activar_todos_ven_la_original(cliente, examen, ia):
    generar(cliente, examen)
    inicio = cliente.post(f"/api/cuestionarios/{examen['examen_id']}/inicio", headers=examen["estudiante"]).json()
    assert inicio["preguntas_json"][0]["pregunta"] == "¿Cuánto es 2 + 2?"
