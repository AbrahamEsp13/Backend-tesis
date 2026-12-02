"""4.8 Notificaciones: nuevo examen, examen por vencer y entregas nuevas."""
import datetime

from database import Cuestionario, InicioIntento, Notificacion, ahora_utc


def notificaciones(cliente, encabezados):
    respuesta = cliente.get("/api/notificaciones", headers=encabezados)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


def entregar(cliente, encabezados, examen_id):
    respuesta = cliente.post(f"/api/cuestionarios/{examen_id}/intentos", headers=encabezados,
                             json={"respuestas": {"0": "a", "1": "b"}})
    assert respuesta.status_code == 200, respuesta.text


def unirse(cliente, encabezados, clase):
    cliente.post("/api/clases/unirse", headers=encabezados, json={"codigo": clase["codigo"]})


# ---------- Nuevo examen ----------

def test_publicar_con_clase_avisa_a_sus_estudiantes(cliente, registrar, crear_cuestionario):
    docente, usuario_docente = registrar("docente", "docente")
    ana, _ = registrar("ana")
    luis, _ = registrar("luis")
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    unirse(cliente, ana, clase)
    examen_id = crear_cuestionario(usuario_docente["id"], nombre="Parcial 1", publicado=False)

    assert notificaciones(cliente, ana)["no_leidas"] == 0
    cliente.put(f"/api/cuestionarios/{examen_id}/publicar", headers=docente, json={"clases": [clase["id"]]})

    datos = notificaciones(cliente, ana)
    assert datos["no_leidas"] == 1
    assert datos["data"][0]["tipo"] == "nuevo_examen" and datos["data"][0]["nombre_examen"] == "Parcial 1"
    assert notificaciones(cliente, luis)["no_leidas"] == 0  # no está en la clase
    assert notificaciones(cliente, docente)["no_leidas"] == 0

    # Ocultar y volver a publicar no repite el aviso
    cliente.put(f"/api/cuestionarios/{examen_id}/despublicar", headers=docente)
    assert notificaciones(cliente, ana)["data"] == []  # oculto: no se muestra
    cliente.put(f"/api/cuestionarios/{examen_id}/publicar", headers=docente, json={"clases": [clase["id"]]})
    assert len(notificaciones(cliente, ana)["data"]) == 1


def test_asignar_un_examen_publicado_avisa_y_uno_oculto_no(cliente, registrar, crear_cuestionario):
    docente, usuario_docente = registrar("docente", "docente")
    ana, _ = registrar("ana")
    clase = cliente.post("/api/clases", headers=docente, json={"nombre": "3A"}).json()["clase"]
    unirse(cliente, ana, clase)
    oculto = crear_cuestionario(usuario_docente["id"], publicado=False)
    publicado = crear_cuestionario(usuario_docente["id"], nombre="Publicado")

    cliente.post(f"/api/clases/{clase['id']}/cuestionarios/{oculto}", headers=docente)
    cliente.post(f"/api/clases/{clase['id']}/cuestionarios/{publicado}", headers=docente)
    datos = notificaciones(cliente, ana)["data"]
    assert [n["cuestionario_id"] for n in datos] == [publicado]


def test_iniciar_o_entregar_marca_leido_el_aviso(cliente, clase_con_examen, db):
    datos = clase_con_examen
    # La fixture asigna antes de que la estudiante se una: no hay aviso. Se crea a mano.
    db.add(Notificacion(usuario_id=datos["usuario_estudiante"]["id"], tipo="nuevo_examen", cuestionario_id=datos["examen_id"]))
    db.commit()
    assert notificaciones(cliente, datos["estudiante"])["no_leidas"] == 1
    cliente.post(f"/api/cuestionarios/{datos['examen_id']}/inicio", headers=datos["estudiante"])
    assert notificaciones(cliente, datos["estudiante"])["no_leidas"] == 0


def test_quien_ya_lo_entrego_no_recibe_aviso_al_asignarlo_a_otra_clase(cliente, clase_con_examen):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    otra = cliente.post("/api/clases", headers=datos["docente"], json={"nombre": "3B"}).json()["clase"]
    unirse(cliente, datos["estudiante"], otra)
    cliente.post(f"/api/clases/{otra['id']}/cuestionarios/{datos['examen_id']}", headers=datos["docente"])
    assert notificaciones(cliente, datos["estudiante"])["data"] == []


# ---------- Por vencer ----------

def fijar_fecha_limite(db, examen_id, horas):
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == examen_id).first()
    cuestionario.fecha_limite = ahora_utc() + datetime.timedelta(hours=horas)
    db.commit()


def test_por_vencer_aparece_dentro_de_24_horas_y_se_quita_al_entregar(cliente, clase_con_examen, db):
    datos = clase_con_examen
    fijar_fecha_limite(db, datos["examen_id"], 48)
    assert notificaciones(cliente, datos["estudiante"])["data"] == []

    fijar_fecha_limite(db, datos["examen_id"], 5)
    lista = notificaciones(cliente, datos["estudiante"])["data"]
    assert [n["tipo"] for n in lista] == ["por_vencer"] and lista[0]["fecha_limite"]
    assert len(notificaciones(cliente, datos["estudiante"])["data"]) == 1  # no se duplica

    entregar(cliente, datos["estudiante"], datos["examen_id"])
    assert notificaciones(cliente, datos["estudiante"])["data"] == []


def test_por_vencer_no_avisa_sin_intentos_ni_despues_del_cierre(cliente, clase_con_examen, db):
    datos = clase_con_examen
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == datos["examen_id"]).first()
    cuestionario.intentos_maximos = 1
    cuestionario.tiempo_limite = 10  # el inicio de hace 4 horas ya venció
    db.commit()
    db.add(InicioIntento(cuestionario_id=datos["examen_id"], estudiante_id=datos["usuario_estudiante"]["id"],
                         fecha_inicio=ahora_utc() - datetime.timedelta(hours=4)))  # abandonado (sin borrador)
    db.commit()
    fijar_fecha_limite(db, datos["examen_id"], 2)
    assert notificaciones(cliente, datos["estudiante"])["data"] == []  # sin intentos

    cuestionario.intentos_maximos = None
    db.commit()
    assert len(notificaciones(cliente, datos["estudiante"])["data"]) == 1
    fijar_fecha_limite(db, datos["examen_id"], -1)
    assert notificaciones(cliente, datos["estudiante"])["data"] == []  # ya cerró


# ---------- Entregas ----------

def test_entregas_se_agrupan_hasta_que_el_docente_las_ve(cliente, clase_con_examen, registrar):
    datos = clase_con_examen
    luis, _ = registrar("luis")
    unirse(cliente, luis, datos["clase"])

    entregar(cliente, datos["estudiante"], datos["examen_id"])
    entregar(cliente, luis, datos["examen_id"])
    lista = notificaciones(cliente, datos["docente"])
    assert lista["no_leidas"] == 1
    assert lista["data"][0]["tipo"] == "entregas"
    assert lista["data"][0]["cantidad"] == 2 and lista["data"][0]["estudiante"] == "luis"

    # Abrir los resultados del examen la marca leída; la siguiente entrega empieza otra
    cliente.get(f"/api/cuestionarios/{datos['examen_id']}/intentos", headers=datos["docente"])
    assert notificaciones(cliente, datos["docente"])["no_leidas"] == 0
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    lista = notificaciones(cliente, datos["docente"])
    assert lista["no_leidas"] == 1 and [n["cantidad"] for n in lista["data"]] == [1, 2]


def test_entrega_automatica_avisa_al_docente(cliente, clase_con_examen, db):
    datos = clase_con_examen
    cuestionario = db.query(Cuestionario).filter(Cuestionario.id == datos["examen_id"]).first()
    cuestionario.tiempo_limite = 10
    db.commit()
    inicio_id = cliente.post(f"/api/cuestionarios/{datos['examen_id']}/inicio", headers=datos["estudiante"]).json()["inicio_id"]
    cliente.put(f"/api/inicios/{inicio_id}/borrador", headers=datos["estudiante"], json={"respuestas": {"0": "a"}})
    inicio = db.query(InicioIntento).filter(InicioIntento.id == inicio_id).first()
    inicio.fecha_inicio = ahora_utc() - datetime.timedelta(minutes=30)
    db.commit()

    lista = notificaciones(cliente, datos["docente"])  # la consulta misma entrega el vencido
    assert lista["no_leidas"] == 1 and lista["data"][0]["estudiante"] == "ana"


# ---------- Marcar y borrar ----------

def test_marcar_una_y_todas(cliente, clase_con_examen, registrar):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    nid = notificaciones(cliente, datos["docente"])["data"][0]["id"]

    assert cliente.put(f"/api/notificaciones/{nid}/leida", headers=datos["estudiante"]).status_code == 404  # ajena
    assert cliente.put(f"/api/notificaciones/{nid}/leida", headers=datos["docente"]).status_code == 200
    assert notificaciones(cliente, datos["docente"])["no_leidas"] == 0

    entregar(cliente, datos["estudiante"], datos["examen_id"])
    assert cliente.put("/api/notificaciones/leidas", headers=datos["docente"]).json() == {"no_leidas": 0}
    assert notificaciones(cliente, datos["docente"])["no_leidas"] == 0


def test_borrar_el_examen_borra_sus_notificaciones(cliente, clase_con_examen, db):
    datos = clase_con_examen
    entregar(cliente, datos["estudiante"], datos["examen_id"])
    cliente.delete(f"/api/cuestionarios/{datos['examen_id']}", headers=datos["docente"])
    assert db.query(Notificacion).count() == 0


def test_requiere_sesion(cliente):
    assert cliente.get("/api/notificaciones").status_code == 401
