"""Generaciones del estudio 1: usa el código de la página, respeta los créditos y se puede continuar otro día."""
import csv
import datetime

import pytest

import generacion
import generar_estudio1 as g
import main
from database import Cuestionario, Usuario
from tests.pdf_prueba import pdf_con_paginas

NIVELES = ("basico", "equilibrado", "avanzado")


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


class Cuota(Exception):
    code = 429


@pytest.fixture
def estudio(registrar, tmp_path, monkeypatch):
    """Dos documentos (12 generaciones), una cuenta de docente y Gemini simulado: `e.fallas` son los próximos errores."""
    class E:
        pdfs, datos = tmp_path / "pdfs", tmp_path / "datos"
    e = E()
    e.llamadas, e.fallas, e.esperas = [], [], []
    e.pdfs.mkdir(), e.datos.mkdir()
    for n in (1, 2):
        (e.pdfs / f"{n} tema.pdf").write_bytes(pdf_con_paginas([f"Documento {n}: las clases definen atributos y metodos. " * 5] * 2))
    e.csv = e.datos / g.GENERACIONES
    with open(e.csv, "w", encoding="utf-8-sig", newline="") as archivo:
        csv.writer(archivo).writerows([g.COLUMNAS, *[["", d, nivel, r, 10, "", ""] for d in (1, 2) for nivel in NIVELES for r in (1, 2)]])

    def generar_preguntas(contexto, num_preguntas, complejidad, tipos=None, tema=None):
        e.llamadas.append((1 if "Documento 1" in contexto else 2, complejidad, tuple(tipos)))
        if e.fallas:
            raise e.fallas.pop(0)
        return [{"pregunta": f"p{i}", "opciones": ["a", "b", "c", "d"], "respuesta_correcta": "a", "justificacion_pedagogica": "j",
                 "puntuacion": 1, "fragmento": 1, "cita": ""} for i in range(num_preguntas - 1)]
    monkeypatch.setattr(main, "generar_preguntas", generar_preguntas)
    monkeypatch.setattr(g.time, "sleep", e.esperas.append)
    registrar("profe", "docente")
    registrar("otra", "docente")
    e.correr = lambda *extra, docentes=("profe",): g.main(
        [str(e.pdfs), str(e.datos), *[x for d in docentes for x in ("--docente", f"{d}@correo.com")], *extra])
    e.hechas = lambda: [f for f in leer(e.csv) if f["generacion_id"]]
    return e


def dar_creditos(db, cuantos):
    db.query(Usuario).update({"creditos_disponibles": cuantos, "fecha_ultimo_uso": datetime.date.today()})
    db.commit()


def test_todas_las_generaciones(estudio, db, capsys):
    dar_creditos(db, 20)
    estudio.correr()
    filas = leer(estudio.csv)
    assert all(f["validas"] == "9" and float(f["segundos"]) >= 0.1 for f in filas)
    for n, f in enumerate(filas):
        examen = db.get(Cuestionario, int(f["generacion_id"]))
        assert (examen.nombre_examen, examen.complejidad, examen.publicado) == (g.nombre_de(n), f["complejidad"], False)
        assert examen.nombre_documento == f"{f['documento']} tema.pdf" and f["complejidad"] not in examen.nombre_examen
    assert sorted(estudio.llamadas) == sorted((int(f["documento"]), f["complejidad"], ("opcion_multiple",)) for f in filas)
    assert [c[:2] for c in estudio.llamadas] != [(int(f["documento"]), f["complejidad"]) for f in filas]  # al azar
    assert db.query(Usuario.creditos_disponibles).filter(Usuario.correo == "profe@correo.com").scalar() == 8
    assert "--examenes " + ",".join(f["generacion_id"] for f in filas) in capsys.readouterr().out


def test_creditos_y_continuar_otro_dia(estudio, db, capsys):
    estudio.correr(docentes=("profe", "otra"))
    primeras = estudio.hechas()
    assert len(primeras) == 10 and "créditos" in capsys.readouterr().out  # 5 por cuenta
    assert {c.usuario_id for c in db.query(Cuestionario)} == {1, 2}
    db.query(Usuario).update({"fecha_ultimo_uso": datetime.date.today() - datetime.timedelta(days=1)})
    db.commit()
    estudio.correr()
    assert len(estudio.hechas()) == 12 and all(f in leer(estudio.csv) for f in primeras)
    assert len(leer(estudio.datos / g.REGISTRO)) == len(estudio.llamadas) == 12


def test_un_fallo_se_registra_y_se_repite(estudio, db):
    estudio.fallas = [generacion.RespuestaInvalida("mala"), RuntimeError("503")]
    estudio.correr("--maximo", "1")
    registro = leer(estudio.datos / g.REGISTRO)
    assert [f["resultado"] for f in registro] == ["respuesta_invalida", "error_servicio", "ok"]
    assert len({f["fila"] for f in registro}) == 1 and len(estudio.hechas()) == 1
    assert estudio.esperas == [g.ESPERA_FALLO] * 2
    assert db.query(Usuario.creditos_disponibles).filter(Usuario.correo == "profe@correo.com").scalar() == 4  # los fallos no cobran


@pytest.mark.parametrize("fallas, resultados", [([Cuota()], ["cuota"]), ([RuntimeError("x")] * 5, ["error_servicio"] * 3)])
def test_se_detiene(estudio, fallas, resultados, capsys):
    estudio.fallas = list(fallas)
    estudio.correr()
    assert [f["resultado"] for f in leer(estudio.datos / g.REGISTRO)] == resultados
    assert estudio.hechas() == [] and "se detuvo" in capsys.readouterr().out


def test_revisar_no_genera_ni_escribe(estudio, db, capsys):
    antes = estudio.csv.read_bytes()
    estudio.correr("--revisar")
    assert "Faltan 12 de 12" in capsys.readouterr().out
    assert estudio.llamadas == [] and db.query(Cuestionario).count() == 0
    assert estudio.csv.read_bytes() == antes and len(list(estudio.datos.iterdir())) == 1


def test_csv_abierto_en_excel_espera(estudio, monkeypatch):
    real, veces = g.escribir_csvs, []

    def ocupado(archivos):
        veces.append(1)
        if len(veces) in (2, 3):
            raise g.ErrorExportacion("abierto.")
        return real(archivos)
    monkeypatch.setattr(g, "escribir_csvs", ocupado)
    estudio.correr("--maximo", "1")
    assert len(estudio.hechas()) == 1 and len(estudio.llamadas) == 1


def test_examen_sin_anotar(estudio, crear_cuestionario, capsys):
    crear_cuestionario(1, g.nombre_de(3))
    estudio.correr("--revisar")
    assert "no se anotó" in capsys.readouterr().out


def _cambiar_pdf(e, monkeypatch):
    e.correr()
    for n in (1, 2):
        (e.pdfs / f"{n} tema.pdf").write_bytes(pdf_con_paginas(["Otro material distinto sobre listas y pilas. " * 5]))


def _cambiar_modelo(e, monkeypatch):
    e.correr("--maximo", "1")
    monkeypatch.setattr(generacion, "MODELO", "otro-modelo")


@pytest.mark.parametrize("preparar, docente, mensaje", [
    (_cambiar_pdf, "profe", "no es el PDF"),
    (_cambiar_modelo, "profe", "otro-modelo"),
    (lambda e, m: (e.pdfs / "2 tema.pdf").unlink(), "profe", "falta el PDF del documento 2"),
    (lambda e, m: (e.pdfs / "2 tema.pdf").write_bytes(b"no es un pdf"), "profe", "no se pudo leer"),
    (lambda e, m: (e.pdfs / "2 tema.pdf").write_bytes(pdf_con_paginas(["", ""])), "profe", "escaneo"),
    (lambda e, m: (e.pdfs / "2 otro.pdf").write_bytes(b""), "profe", "dos PDF"),
    (lambda e, m: e.csv.unlink(), "profe", "crear_plantillas"),
    (lambda e, m: None, "nadie", "no hay una cuenta"),
])
def test_errores_antes_de_generar(estudio, monkeypatch, preparar, docente, mensaje):
    preparar(estudio, monkeypatch)
    llamadas = len(estudio.llamadas)
    with pytest.raises(SystemExit) as error:
        estudio.correr(docentes=(docente,))
    assert mensaje in str(error.value) and len(estudio.llamadas) == llamadas
