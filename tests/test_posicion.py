"""6.13 Posición anónima en el grupo."""
import datetime

import posicion
from database import Cuestionario, ahora_utc


# ---------- Lógica ----------

def test_comparar():
    grupo = [4.0, 6.0, 7.0, 8.0, 10.0]  # promedio 7
    assert posicion.comparar(10.0, grupo)["categoria"] == "por_encima"
    assert posicion.comparar(7.0, grupo)["categoria"] == "en_el_promedio"
    assert posicion.comparar(4.0, grupo)["categoria"] == "por_debajo"
    assert posicion.comparar(10.0, grupo)["cuarto_superior"] is False  # pocos para hablar de cuartos
    ocho = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0, 10.0]
    assert posicion.comparar(10.0, ocho)["cuarto_superior"] is True
    assert posicion.comparar(9.0, ocho)["cuarto_superior"] is True    # solo 1 de 8 arriba
    assert posicion.comparar(7.0, ocho)["cuarto_superior"] is False
    assert posicion.comparar(7.0, ocho)["promedio_grupo"] == 5.8


# ---------- Endpoint ----------

def preparar(cliente, registrar, crear_cuestionario, n=5):
    """Docente con una clase de `n` estudiantes; cada uno entrega con una calificación distinta."""
    docente, usuario_docente = registrar("docente", "docente")
    preguntas = [{"pregunta": f"p{i}", "opciones": ["a", "b"], "respuesta_correcta": "a",
                  "justificacion_pedagogica": "j", "puntuacion": 1} for i in range(4)]
    examen_id = crear_cuestionario(usuario_docente["id"], preguntas=preguntas)
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    cliente.post(f"/api/clases/{clase['id']}/cuestionarios/{examen_id}", headers=docente)
    estudiantes = []
    for k in range(n):
        encabezados, _ = registrar(f"est{k}")
        cliente.post("/api/clases/unirse", headers=encabezados, json={"codigo": clase["codigo"]})
        aciertos = k % 5  # 0, 2.5, 5, 7.5 y 10
        respuestas = {str(i): ("a" if i < aciertos else "b") for i in range(4)}
        intento = cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=encabezados, json={"respuestas": respuestas}).json()["intento"]
        estudiantes.append((encabezados, intento["id"]))
    return docente, examen_id, estudiantes


def configurar(cliente, docente, examen_id, **cambios):
    respuesta = cliente.put(f"/api/cuestionarios/{examen_id}/configuracion", headers=docente, json=cambios)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()["configuracion"]


def ver(cliente, encabezados, intento_id):
    return cliente.get(f"/api/intentos/{intento_id}", headers=encabezados).json()["posicion"]


def test_desactivada_por_omision(cliente, registrar, crear_cuestionario):
    _, _, estudiantes = preparar(cliente, registrar, crear_cuestionario)
    assert ver(cliente, *estudiantes[0]) is None


def test_activada(cliente, registrar, crear_cuestionario):
    docente, examen_id, estudiantes = preparar(cliente, registrar, crear_cuestionario)
    assert configurar(cliente, docente, examen_id, posicion_grupo=True)["posicion_grupo"] is True
    arriba = ver(cliente, *estudiantes[4])  # 10 de un promedio de 5
    assert arriba == {"disponible": True, "tu_mejor": 10.0, "categoria": "por_encima", "cuarto_superior": False,
                      "promedio_grupo": 5.0, "estudiantes": 5}
    assert ver(cliente, *estudiantes[2])["categoria"] == "en_el_promedio"
    assert ver(cliente, *estudiantes[0])["categoria"] == "por_debajo"
    # Nada de otros estudiantes
    assert set(arriba) == {"disponible", "tu_mejor", "categoria", "cuarto_superior", "promedio_grupo", "estudiantes"}


def test_cuenta_la_mejor_calificacion_de_cada_uno(cliente, registrar, crear_cuestionario):
    docente, examen_id, estudiantes = preparar(cliente, registrar, crear_cuestionario)
    configurar(cliente, docente, examen_id, posicion_grupo=True)
    encabezados, _ = estudiantes[0]
    otro = cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=encabezados,
                        json={"respuestas": {"0": "a", "1": "a", "2": "a", "3": "a"}}).json()["intento"]["id"]
    datos = ver(cliente, encabezados, otro)
    assert datos["tu_mejor"] == 10.0 and datos["estudiantes"] == 5   # el estudiante no cuenta dos veces
    assert datos["promedio_grupo"] == 7.0


def test_pocos_estudiantes(cliente, registrar, crear_cuestionario):
    docente, examen_id, estudiantes = preparar(cliente, registrar, crear_cuestionario, n=4)
    configurar(cliente, docente, examen_id, posicion_grupo=True)
    assert ver(cliente, *estudiantes[0]) == {"disponible": False, "motivo": "pocos", "minimo": 5}


def test_hasta_el_cierre(cliente, registrar, crear_cuestionario, db):
    docente, examen_id, estudiantes = preparar(cliente, registrar, crear_cuestionario)
    manana = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)).isoformat()
    configurar(cliente, docente, examen_id, posicion_grupo=True, fecha_limite=manana)
    datos = ver(cliente, *estudiantes[0])
    assert datos["disponible"] is False and datos["motivo"] == "abierto"

    examen = db.get(Cuestionario, examen_id)
    examen.fecha_limite = ahora_utc() - datetime.timedelta(minutes=1)
    db.commit()
    assert ver(cliente, *estudiantes[0])["disponible"] is True


def test_el_docente_no_la_recibe(cliente, registrar, crear_cuestionario):
    docente, examen_id, estudiantes = preparar(cliente, registrar, crear_cuestionario)
    configurar(cliente, docente, examen_id, posicion_grupo=True)
    assert ver(cliente, docente, estudiantes[0][1]) is None
