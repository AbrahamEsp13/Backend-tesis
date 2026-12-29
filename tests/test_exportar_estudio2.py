"""Exportador del estudio 2: identificadores anónimos, letras del examen original y datos llenados a mano."""
import csv
import datetime
import json
import types

import pytest

import exportar_estudio2 as ex
from database import Clase, ClaseEstudiante, Cuestionario, InicioIntento, Intento, Practica, Reporte, Usuario

FECHA = datetime.datetime(2027, 2, 1, 12)
CLAVES = "BCA"


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def guardar(ruta, filas):
    with open(ruta, "w", encoding="utf-8-sig", newline="") as archivo:
        escritor = csv.DictWriter(archivo, filas[0])
        escritor.writeheader()
        escritor.writerows(filas)


def preguntas(prefijo):
    return [{"pregunta": f"{prefijo} {i}", "opciones": [f"{prefijo}{i}{x}" for x in "wxyz"],
             "respuesta_correcta": f"{prefijo}{i}{'wxyz'['ABCD'.index(c)]}", "puntuacion": 1} for i, c in enumerate(CLAVES)]


@pytest.fixture
def estudio(cliente, registrar, crear_cuestionario, db, tmp_path):
    """Dos clases (ana en la experimental, beto en la de control) y un examen del banco con su copia para el control."""
    docente, datos_docente = registrar("docente", "docente")
    niveles = ["basico", "equilibrado", "avanzado"]
    referencias = []
    for nivel, pregunta in zip(niveles, preguntas("q")):
        id_origen = crear_cuestionario(datos_docente["id"], nivel, preguntas=ex_normalizadas([pregunta]))
        cuestionario = db.get(Cuestionario, id_origen)
        cuestionario.complejidad = nivel
        referencias.append({"cuestionario_id": id_origen, "pregunta_id": cuestionario.preguntas_json[0]["id"]})
    db.commit()
    experimental = cliente.post("/api/banco/examen", headers=docente, json={"nombre_examen": "S1", "preguntas": referencias}).json()["id"]
    control = cliente.post(f"/api/cuestionarios/{experimental}/clonar", headers=docente).json()["id"]
    alumnos, codigos = {}, []
    for nombre, clase in (("ana", "3A"), ("beto", "3B")):
        encabezados, usuario = registrar(nombre)
        codigo = cliente.post("/api/clases", headers=docente, json={"nombre": clase}).json()["clase"]["codigo"]
        cliente.post("/api/clases/unirse", headers=encabezados, json={"codigo": codigo})
        alumnos[nombre] = usuario["id"]
        codigos.append(codigo)
    e = types.SimpleNamespace(experimental=experimental, control=control, docente_id=datos_docente["id"], codigos=codigos, **alumnos)
    e.config = {"clases": {codigos[0]: "experimental", codigos[1]: "control"},
                "semanas": {"1": {"experimental": experimental, "control": control}}}
    e.carpeta = tmp_path / "datos"
    e.carpeta.mkdir()
    e.clave = tmp_path / "clave.csv"

    def entregar(estudiante, examen, letras, seguridad=None, dia=0, **campos):
        ps = db.get(Cuestionario, examen).preguntas_json
        respuestas = {str(i): ps[i]["ids_opciones"]["ABCD".index(x)] for i, x in enumerate(letras) if x != "-"}
        aciertos = sum(respuestas.get(str(i)) == p["id_correcta"] for i, p in enumerate(ps))
        db.add(Intento(cuestionario_id=examen, estudiante_id=estudiante, respuestas=respuestas, seguridad=seguridad or {},
                       puntos_obtenidos=aciertos, puntos_totales=len(ps), calificacion=aciertos / len(ps) * 10,
                       fecha=FECHA + datetime.timedelta(days=dia), **campos))
        db.commit()
    e.entregar = entregar

    def exportar():
        ruta = tmp_path / "estudio2.json"
        ruta.write_text(json.dumps(e.config), encoding="utf-8")
        ex.main([str(ruta), str(e.carpeta), "--clave", str(e.clave)])
        ids = {int(f["usuario_id"]): f["estudiante_id"] for f in leer(e.clave)}
        return ids, leer(e.carpeta / ex.PREGUNTAS), leer(e.carpeta / ex.RESPUESTAS), {f["estudiante_id"]: f for f in leer(e.carpeta / ex.ESTUDIANTES)}
    e.exportar = exportar
    return e


def ex_normalizadas(lista):
    from identificadores import normalizar_preguntas
    return normalizar_preguntas(lista)


def test_exporta_respuestas_niveles_y_seguridad(estudio):
    estudio.entregar(estudio.ana, estudio.experimental, "BD-", {"0": True, "1": False})
    estudio.entregar(estudio.ana, estudio.experimental, "BCA", dia=1)  # un reintento no cuenta
    estudio.entregar(estudio.beto, estudio.control, "ACA")
    ids, pregs, resp, est = estudio.exportar()
    assert [(p["pregunta_id"], p["semana"], p["complejidad"], p["opcion_correcta"]) for p in pregs] == [
        ("S1-1", "1", "basico", "B"), ("S1-2", "1", "equilibrado", "C"), ("S1-3", "1", "avanzado", "A")]
    de = lambda u: [(r["opcion_elegida"], r["correcta"], r["seguridad"]) for r in resp if r["estudiante_id"] == ids[u]]
    assert de(estudio.ana) == [("B", "1", "seguro"), ("D", "0", "adivinando"), ("", "0", "")]
    assert de(estudio.beto) == [("A", "0", ""), ("C", "1", ""), ("A", "1", "")]
    ana, beto = est[ids[estudio.ana]], est[ids[estudio.beto]]
    assert (ana["grupo"], ana["grupo_escolar"], ana["semanales_completadas"]) == ("experimental", "G1", "1")
    assert (beto["grupo"], beto["grupo_escolar"]) == ("control", "G2")


def test_sin_datos_personales_y_sin_cambiar_la_base(estudio, db):
    estudio.entregar(estudio.ana, estudio.experimental, "BCA")
    contar = lambda: [[(c.name, getattr(x, c.name)) for x in db.query(m).order_by(m.id) for c in m.__table__.columns]
                      for m in (Intento, Cuestionario, Usuario, ClaseEstudiante)]
    antes = contar()
    estudio.exportar()
    db.expire_all()
    assert contar() == antes
    celdas = {v for r in estudio.carpeta.glob("*.csv") for f in leer(r) for v in f.values()}
    assert not celdas & {"ana", "beto", "ana@correo.com", "beto@correo.com", "3A", "3B"}
    assert "ana" in estudio.clave.read_text(encoding="utf-8-sig")


def test_control_reordenado_y_opciones_barajadas(estudio, db):
    """La letra es la del examen experimental aunque la copia tenga otro orden y otros ids."""
    copia = db.get(Cuestionario, estudio.control)
    nuevas = [{**{k: v for k, v in p.items() if k not in ("id", "ids_opciones")}, "opciones": p["opciones"][::-1]} for p in copia.preguntas_json[::-1]]
    copia.preguntas_json = ex_normalizadas(nuevas)
    db.commit()
    estudio.entregar(estudio.beto, estudio.control, "DBA", {"0": True}, orden={"preguntas": [2, 0, 1], "opciones": {}})
    ids, _, resp, _ = estudio.exportar()
    assert [(r["pregunta_id"], r["opcion_elegida"], r["correcta"], r["seguridad"]) for r in resp] == [
        ("S1-1", "D", "0", ""), ("S1-2", "C", "1", ""), ("S1-3", "A", "1", "seguro")]


def test_repetir_conserva_lo_llenado_a_mano_y_los_identificadores(estudio, registrar, cliente, db):
    ids, *_ = estudio.exportar()
    filas = leer(estudio.carpeta / ex.ESTUDIANTES)
    for f in filas:
        f.update(edad="21", sexo="F", preprueba="40")
    guardar(estudio.carpeta / ex.ESTUDIANTES, filas)
    # Ana deja la clase (abandono) y entra alguien nuevo
    db.query(ClaseEstudiante).filter(ClaseEstudiante.estudiante_id == estudio.ana).delete()
    db.commit()
    encabezados, nuevo = registrar("carla")
    cliente.post("/api/clases/unirse", headers=encabezados, json={"codigo": estudio.codigos[0]})
    otra_vez, _, _, est = estudio.exportar()
    assert ids.items() <= otra_vez.items() and len(est) == 3
    assert (est[ids[estudio.ana]]["edad"], est[ids[estudio.ana]]["preprueba"]) == ("21", "40")
    assert est[otra_vez[nuevo["id"]]]["edad"] == ""
    assert [f["edad"] for f in leer(next((estudio.carpeta / "respaldo").glob("s2_estudiantes*")))] == ["21", "21"]


def test_practicas_reportes_y_corte(estudio, db):
    estudio.config["corte"] = "2027-02-10"
    estudio.entregar(estudio.ana, estudio.experimental, "BCA")
    estudio.entregar(estudio.beto, estudio.control, "BCA", dia=20)  # después de la posprueba
    base = dict(estudiante_id=estudio.ana, intento_id=1, cuestionario_id=estudio.experimental, preguntas_origen=[0])
    for n, aciertos, fecha in ((4, 3, FECHA), (4, 4, FECHA), (3, None, None), (3, 0, datetime.datetime(2027, 2, 10, 7))):
        db.add(Practica(**base, preguntas_json=[{}] * n, aciertos=aciertos, fecha_terminada=fecha))
    db.add(Reporte(cuestionario_id=estudio.experimental, estudiante_id=estudio.ana, intento_id=1, pregunta=0, texto_pregunta="q",
                   motivo="otro", fecha=FECHA))
    db.commit()
    ids, _, _, est = estudio.exportar()
    ana, beto = est[ids[estudio.ana]], est[ids[estudio.beto]]
    assert (ana["practicas_terminadas"], ana["aciertos_practica"], ana["preguntas_reportadas"]) == ("2", "87.5", "1")
    assert (beto["semanales_completadas"], beto["practicas_terminadas"], beto["aciertos_practica"]) == ("0", "0", "")


def test_pruebas_en_papel(estudio, crear_cuestionario, capsys):
    examen = crear_cuestionario(estudio.docente_id, "Pre", preguntas=ex_normalizadas(preguntas("t")))
    estudio.config["preprueba"] = [examen]
    estudio.entregar(estudio.ana, examen, "AAA", en_papel=True)
    estudio.entregar(estudio.ana, examen, "BCB", dia=1, en_papel=True)  # se volvió a registrar la hoja
    ids, _, _, est = estudio.exportar()
    assert est[ids[estudio.ana]]["preprueba"] == "66.7" and est[ids[estudio.beto]]["preprueba"] == ""
    assert "último en papel" in capsys.readouterr().out


def test_excluir_y_avisos(estudio, db, capsys):
    estudio.config["excluir"] = [estudio.beto]
    estudio.entregar(estudio.ana, estudio.control, "BCA")  # el examen de la otra condición
    db.add(InicioIntento(cuestionario_id=estudio.experimental, estudiante_id=estudio.ana, borrador_respuestas={"0": "x"}))
    db.commit()
    ids, _, resp, est = estudio.exportar()
    salida = capsys.readouterr().out
    assert list(ids) == [estudio.ana] and len(est) == 1 and resp == []
    assert "la otra condición" in salida and "sin entregar" in salida


def test_nivel_desconocido_se_llena_a_mano(estudio, db, capsys):
    for c in db.query(Cuestionario).filter(Cuestionario.complejidad == "avanzado"):
        db.delete(c)
    db.commit()
    guardar(estudio.carpeta / ex.PREGUNTAS, [{"pregunta_id": "S1-3", "semana": "1", "complejidad": "basico", "opcion_correcta": ""}])
    _, pregs, *_ = estudio.exportar()
    assert pregs[2]["complejidad"] == "" and "S1-3" in capsys.readouterr().out  # la plantilla no decide el nivel
    pregs[2]["complejidad"] = "avanzado"
    guardar(estudio.carpeta / ex.PREGUNTAS, pregs)
    assert estudio.exportar()[1][2]["complejidad"] == "avanzado"


def _otra_clave(e, db):
    p = [dict(x) for x in db.get(Cuestionario, e.control).preguntas_json]
    p[1]["respuesta_correcta"] = p[1]["opciones"][0]
    db.get(Cuestionario, e.control).preguntas_json = ex_normalizadas(p)
    db.commit()


def _fila_ajena(e, db):
    guardar(e.carpeta / ex.ESTUDIANTES, [{**dict.fromkeys(ex.COLUMNAS[ex.ESTUDIANTES], ""), "estudiante_id": "E900"}])


@pytest.mark.parametrize("preparar, mensaje", [
    (_otra_clave, "su clave son distintas"),
    (_fila_ajena, "no están en la clave"),
    (lambda e, db: e.config["semanas"].update({"2": {"experimental": 99999, "control": e.ana}}), "no existen los exámenes"),
    (lambda e, db: e.config.update(clases={"NOHAY": "control"}), "código NOHAY"),
    (lambda e, db: e.config.update(exluir=[1]), "claves desconocidas"),
    (lambda e, db: (db.add(ClaseEstudiante(clase_id=db.query(Clase).filter(Clase.codigo == e.codigos[1]).one().id,
                                           estudiante_id=e.ana)), db.commit()), "clases del estudio"),
])
def test_errores_no_escriben_nada(estudio, db, preparar, mensaje):
    preparar(estudio, db)
    antes = {r.name: r.read_bytes() for r in estudio.carpeta.iterdir()}
    with pytest.raises(SystemExit) as error:
        estudio.exportar()
    assert mensaje in str(error.value)
    assert {r.name: r.read_bytes() for r in estudio.carpeta.iterdir()} == antes and not estudio.clave.exists()


def test_la_clave_no_va_con_los_datos(estudio):
    estudio.clave = estudio.carpeta / "clave.csv"
    with pytest.raises(SystemExit):
        estudio.exportar()
    assert list(estudio.carpeta.iterdir()) == []
