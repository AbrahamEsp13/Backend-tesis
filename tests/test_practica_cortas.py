"""4.2 en la práctica adaptativa: los tipos de lo fallado y la calificación de las respuestas cortas."""
import generacion
import practicas
from database import Cuestionario, Practica

PREGUNTAS = [
    {"pregunta": "¿Qué es una clase?", "tipo": "respuesta_corta", "opciones": [], "respuesta_correcta": "Un molde de objetos",
     "justificacion_pedagogica": "Debe decir que define objetos", "puntuacion": 1},
    {"pregunta": "Un objeto es una instancia", "tipo": "verdadero_falso", "opciones": ["Verdadero", "Falso"],
     "respuesta_correcta": "Verdadero", "justificacion_pedagogica": "j", "puntuacion": 1},
    {"pregunta": "p3", "opciones": ["a", "b"], "respuesta_correcta": "a", "justificacion_pedagogica": "j", "puntuacion": 1},
]


def test_tipos_de_practica_suman_opcion_multiple():
    assert practicas.tipos_de_practica(PREGUNTAS, [0]) == ["opcion_multiple", "respuesta_corta"]
    assert practicas.tipos_de_practica(PREGUNTAS, [1, 2]) == ["opcion_multiple", "verdadero_falso"]


def test_prompt_de_practica_con_respuesta_corta():
    errores = practicas.errores_para_prompt(PREGUNTAS, [0], {"0": "una cosa"})
    prompt = generacion.construir_prompt_practica("[Fragmento 1]\ntexto", 4, errores, ["opcion_multiple", "respuesta_corta"])
    assert "El estudiante escribió: una cosa" in prompt
    assert '"respuesta_corta"' in prompt and '"opcion_multiple"' in prompt
    # Solo opción múltiple: como antes
    solo = generacion.construir_prompt_practica("ctx", 3, practicas.errores_para_prompt(PREGUNTAS, [2], {"2": "b"}))
    assert "3 preguntas de opción múltiple" in solo and "El estudiante eligió: b" in solo


def crear_practica(db, estudiante_id, examen_id, preguntas):
    practica = Practica(estudiante_id=estudiante_id, intento_id=1, cuestionario_id=examen_id,
                        preguntas_json=preguntas, preguntas_origen=[0])
    db.add(practica)
    db.commit()
    return practica.id


def test_corregir_respuesta_corta_una_vez_y_cuenta_en_los_aciertos(cliente, clase_con_examen, db, monkeypatch):
    llamadas = []

    def calificar(items):
        llamadas.append(items)
        return {1: {"puntaje": 1.0, "comentario": "Bien."}}
    monkeypatch.setattr(generacion, "calificar_respuestas_cortas", calificar)
    datos = clase_con_examen
    pid = crear_practica(db, datos["usuario_estudiante"]["id"], datos["examen_id"], PREGUNTAS)
    url = f"/api/practicas/{pid}/preguntas/0/corregir"

    respuesta = cliente.post(url, headers=datos["estudiante"], json={"respuesta": "  Un molde  "})
    assert respuesta.status_code == 200, respuesta.text
    assert respuesta.json()["correccion"] == {"texto": "Un molde", "puntaje": 1.0, "comentario": "Bien.", "estado": "ia"}
    assert llamadas[0][0]["referencia"] == "Un molde de objetos"
    # La segunda vez devuelve la misma calificación sin llamar a la IA
    cliente.post(url, headers=datos["estudiante"], json={"respuesta": "otra"})
    assert len(llamadas) == 1

    assert cliente.post(f"/api/practicas/{pid}/preguntas/1/corregir", headers=datos["estudiante"], json={"respuesta": "x"}).status_code == 404
    assert cliente.post(url, headers=datos["docente"], json={"respuesta": "x"}).status_code == 404  # ajena

    terminada = cliente.put(f"/api/practicas/{pid}/respuestas", headers=datos["estudiante"],
                            json={"respuestas": {"0": "Un molde", "1": "Falso", "2": "a"}}).json()["practica"]
    assert terminada["aciertos"] == 2 and terminada["respuestas_cortas"]["0"]["puntaje"] == 1.0


def test_si_la_ia_falla_se_puede_reintentar(cliente, clase_con_examen, db, monkeypatch):
    def falla(items):
        raise RuntimeError("sin servicio")
    monkeypatch.setattr(generacion, "calificar_respuestas_cortas", falla)
    datos = clase_con_examen
    pid = crear_practica(db, datos["usuario_estudiante"]["id"], datos["examen_id"], PREGUNTAS)
    url = f"/api/practicas/{pid}/preguntas/0/corregir"
    assert cliente.post(url, headers=datos["estudiante"], json={"respuesta": "algo"}).status_code == 502

    monkeypatch.setattr(generacion, "calificar_respuestas_cortas", lambda items: {1: {"puntaje": 0.5, "comentario": "Incompleta."}})
    assert cliente.post(url, headers=datos["estudiante"], json={"respuesta": "algo"}).json()["correccion"]["puntaje"] == 0.5


def test_la_practica_pide_los_tipos_fallados(cliente, clase_con_examen, db, monkeypatch):
    datos = clase_con_examen
    cuestionario = db.get(Cuestionario, datos["examen_id"])
    cuestionario.preguntas_json = PREGUNTAS
    db.commit()
    monkeypatch.setattr(generacion, "calificar_respuestas_cortas", lambda items: {1: {"puntaje": 0, "comentario": "No."}})
    intento = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["estudiante"],
                           json={"respuestas": {"0": "nada", "1": "Verdadero", "2": "a"}}).json()["intento"]
    llamadas = []
    monkeypatch.setattr(practicas, "generar_practica", lambda contexto, n, errores, tipos=None: llamadas.append(tipos) or [
        {"pregunta": "nueva", "tipo": "respuesta_corta", "opciones": [], "respuesta_correcta": "m",
         "justificacion_pedagogica": "j", "puntuacion": 1, "fragmento": 1, "cita": ""}])
    assert cliente.post(f"/api/intentos/{intento['id']}/practica", headers=datos["estudiante"]).status_code == 200
    assert llamadas == [["opcion_multiple", "respuesta_corta"]]
