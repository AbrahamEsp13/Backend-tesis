"""4.4 Comunidad útil: compartir con datos, búsqueda, filtros, orden, valoración y clonaciones."""
from database import Cuestionario, ValoracionComunidad


def compartir(cliente, encabezados, examen_id, **datos):
    return cliente.put(f"/api/cuestionarios/{examen_id}/compartir", headers=encabezados, json=datos or None)


def listar(cliente, encabezados, **filtros):
    respuesta = cliente.get("/api/comunidad/cuestionarios", headers=encabezados, params=filtros)
    assert respuesta.status_code == 200, respuesta.text
    return respuesta.json()


def valorar(cliente, encabezados, examen_id, estrellas):
    return cliente.put(f"/api/comunidad/cuestionarios/{examen_id}/valoracion", headers=encabezados, json={"estrellas": estrellas})


def preparar(cliente, registrar, crear_cuestionario, db):
    """Dos autores con tres exámenes compartidos y un tercer docente que explora."""
    ana, u_ana = registrar("ana", "docente")
    beto, u_beto = registrar("beto", "docente")
    lector, _ = registrar("lector", "docente")
    ids = {
        "funciones": crear_cuestionario(u_ana["id"], nombre="Funciones lineales"),
        "celula": crear_cuestionario(u_beto["id"], nombre="La célula"),
        "privado": crear_cuestionario(u_beto["id"], nombre="Borrador privado"),
        "historia": crear_cuestionario(u_beto["id"], nombre="Revolución"),
    }
    db.get(Cuestionario, ids["funciones"]).complejidad = "basico"
    db.get(Cuestionario, ids["celula"]).complejidad = "avanzado"
    db.commit()
    compartir(cliente, ana, ids["funciones"], materia="Matemáticas", nivel_educativo="secundaria", descripcion="  Pendiente   y ordenada ")
    compartir(cliente, beto, ids["celula"], materia="Biología", nivel_educativo="bachillerato")
    compartir(cliente, beto, ids["historia"], materia="matematicas ", nivel_educativo="universidad")
    return {"ana": ana, "beto": beto, "lector": lector, **ids}


def test_compartir_guarda_los_datos_y_lista_solo_los_compartidos(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    datos = listar(cliente, d["lector"])
    assert {t["id"] for t in datos["data"]} == {d["funciones"], d["celula"], d["historia"]}
    assert datos["total_compartidos"] == 3
    # Materias sin repetir aunque cambien acentos, mayúsculas o espacios
    assert len(datos["materias"]) == 2 and "Biología" in datos["materias"]

    tarjeta = next(t for t in datos["data"] if t["id"] == d["funciones"])
    assert tarjeta["descripcion"] == "Pendiente y ordenada"
    assert tarjeta["nivel_educativo"] == "secundaria" and tarjeta["complejidad"] == "basico"
    assert tarjeta["autor"] == "ana" and tarjeta["es_propio"] is False
    assert tarjeta["num_preguntas"] == 2 and tarjeta["tipos"] == {"opcion_multiple": 2}
    assert tarjeta["valoracion"] == {"promedio": None, "total": 0, "mia": None}
    assert "preguntas_json" not in tarjeta

    propios = {t["id"] for t in listar(cliente, d["ana"])["data"] if t["es_propio"]}
    assert propios == {d["funciones"]}


def test_compartir_sin_cuerpo_sigue_funcionando(cliente, registrar, crear_cuestionario):
    docente, usuario = registrar("docente", "docente")
    examen_id = crear_cuestionario(usuario["id"])
    assert cliente.put(f"/api/cuestionarios/{examen_id}/compartir", headers=docente).status_code == 200
    tarjeta = listar(cliente, docente)["data"][0]
    assert tarjeta["materia"] == "Programación" and tarjeta["fecha_compartido"]


def test_busqueda_sin_acentos_y_filtros(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    ids = lambda datos: {t["id"] for t in datos["data"]}  # noqa: E731
    assert ids(listar(cliente, d["lector"], q="CELULA")) == {d["celula"]}
    assert ids(listar(cliente, d["lector"], q="ordenada")) == {d["funciones"]}  # busca en la descripción
    assert ids(listar(cliente, d["lector"], q="beto revolucion")) == {d["historia"]}  # todas las palabras
    assert ids(listar(cliente, d["lector"], materia="MATEMÁTICAS")) == {d["funciones"], d["historia"]}
    assert ids(listar(cliente, d["lector"], nivel="bachillerato")) == {d["celula"]}
    assert ids(listar(cliente, d["lector"], complejidad="basico")) == {d["funciones"]}
    assert ids(listar(cliente, d["lector"], materia="matematicas", nivel="secundaria")) == {d["funciones"]}
    assert listar(cliente, d["lector"], q="nada de esto")["data"] == []
    respuesta = cliente.get("/api/comunidad/cuestionarios", headers=d["lector"], params={"nivel": "kinder"})
    assert respuesta.status_code == 422


def test_valorar_y_ordenar(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    otro, _ = registrar("otro", "docente")
    assert valorar(cliente, d["lector"], d["celula"], 4).status_code == 200
    respuesta = valorar(cliente, otro, d["celula"], 5).json()
    assert respuesta["valoracion"] == {"promedio": 4.5, "total": 2, "mia": 5}
    valorar(cliente, d["lector"], d["funciones"], 5)

    # Cambiar la valoración no crea otra
    assert valorar(cliente, d["lector"], d["celula"], 2).json()["valoracion"]["total"] == 2
    assert db.query(ValoracionComunidad).count() == 3

    orden = [t["id"] for t in listar(cliente, d["lector"], orden="valorados")["data"]]
    assert orden == [d["funciones"], d["celula"], d["historia"]]  # 5.0, 3.5, sin valorar
    tarjeta = next(t for t in listar(cliente, d["lector"])["data"] if t["id"] == d["celula"])
    assert tarjeta["valoracion"]["mia"] == 2

    # null la quita
    assert valorar(cliente, d["lector"], d["celula"], None).json()["valoracion"] == {"promedio": 5.0, "total": 1, "mia": None}


def test_reglas_de_la_valoracion(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    assert valorar(cliente, d["ana"], d["funciones"], 5).status_code == 400  # propio
    assert valorar(cliente, d["lector"], d["privado"], 5).status_code == 404  # no compartido
    assert valorar(cliente, d["lector"], d["celula"], 6).status_code == 422
    assert valorar(cliente, d["lector"], d["celula"], 0).status_code == 422
    estudiante, _ = registrar("estu", "estudiante")
    assert valorar(cliente, estudiante, d["celula"], 5).status_code == 403
    assert cliente.get("/api/comunidad/cuestionarios", headers=estudiante).status_code == 403


def test_clonar_cuenta_solo_las_de_otros_y_guarda_el_origen(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    respuesta = cliente.post(f"/api/cuestionarios/{d['celula']}/clonar", headers=d["lector"])
    assert respuesta.status_code == 200
    copia = db.get(Cuestionario, respuesta.json()["id"])
    assert copia.clonado_de == d["celula"] and copia.nivel_educativo == "bachillerato"
    assert copia.compartido_comunidad is False and copia.publicado is False
    assert copia.nombre_examen == "La célula (Copia)"

    cliente.post(f"/api/cuestionarios/{d['celula']}/clonar", headers=d["ana"])
    cliente.post(f"/api/cuestionarios/{d['celula']}/clonar", headers=d["beto"])  # el autor: no cuenta
    db.expire_all()
    assert db.get(Cuestionario, d["celula"]).veces_clonado == 2

    orden = [t["id"] for t in listar(cliente, d["lector"], orden="clonados")["data"]]
    assert orden[0] == d["celula"]
    assert cliente.post(f"/api/cuestionarios/{d['privado']}/clonar", headers=d["lector"]).status_code == 403


def test_vista_previa_con_clave_y_sin_valoraciones_del_autor(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    examen = db.get(Cuestionario, d["celula"])
    preguntas = [dict(p) for p in examen.preguntas_json]
    preguntas[0]["valoracion"] = {"util": False, "motivo": "ambigua"}
    examen.preguntas_json = preguntas
    db.commit()

    previa = cliente.get(f"/api/comunidad/cuestionarios/{d['celula']}", headers=d["lector"]).json()
    assert previa["nombre_examen"] == "La célula" and len(previa["preguntas"]) == 2
    assert previa["preguntas"][0]["respuesta_correcta"] == "a"
    assert "valoracion" not in previa["preguntas"][0]
    assert cliente.get(f"/api/comunidad/cuestionarios/{d['privado']}", headers=d["lector"]).status_code == 404


def test_dejar_de_compartir_y_volver_a_compartir(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    valorar(cliente, d["lector"], d["celula"], 4)
    fecha = listar(cliente, d["lector"], q="celula")["data"][0]["fecha_compartido"]

    assert cliente.delete(f"/api/cuestionarios/{d['celula']}/compartir", headers=d["lector"]).status_code == 403  # ajeno
    respuesta = cliente.delete(f"/api/cuestionarios/{d['celula']}/compartir", headers=d["beto"])
    assert respuesta.json()["cuestionario"]["compartido_comunidad"] is False
    assert listar(cliente, d["lector"], q="celula")["data"] == []

    # Al volver, conserva sus valoraciones y la fecha en que se compartió por primera vez
    compartir(cliente, d["beto"], d["celula"], descripcion="Con más casos")
    tarjeta = listar(cliente, d["lector"], q="celula")["data"][0]
    assert tarjeta["valoracion"]["total"] == 1 and tarjeta["fecha_compartido"] == fecha
    assert tarjeta["descripcion"] == "Con más casos" and tarjeta["materia"] == "Biología"


def test_borrar_examen_o_cuenta_borra_sus_valoraciones(cliente, registrar, crear_cuestionario, db):
    d = preparar(cliente, registrar, crear_cuestionario, db)
    valorar(cliente, d["lector"], d["celula"], 4)
    valorar(cliente, d["lector"], d["funciones"], 3)
    valorar(cliente, d["beto"], d["funciones"], 5)

    assert cliente.delete(f"/api/cuestionarios/{d['celula']}", headers=d["beto"]).status_code == 200
    assert db.query(ValoracionComunidad).filter_by(cuestionario_id=d["celula"]).count() == 0

    usuario_lector = db.query(ValoracionComunidad).filter_by(cuestionario_id=d["funciones"], estrellas=3).one().docente_id
    respuesta = cliente.request("DELETE", f"/api/usuarios/{usuario_lector}", headers=d["lector"], json={"password": "secreta123"})
    assert respuesta.status_code == 200, respuesta.text
    db.expire_all()
    assert [v.estrellas for v in db.query(ValoracionComunidad).all()] == [5]
