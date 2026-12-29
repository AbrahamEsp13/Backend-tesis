"""Lectura de las hojas del estudio 4: anota lo leído sin corregir, y solo de las hojas que faltan."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

import leer_hojas_estudio4 as h
from test_lectura_hojas import dibujar_hoja, fotografiar

# Lo que se debía marcar en cada hoja (10 preguntas)
REALES = {1: ["A", "B", "C", "D", "blanco", "doble", "A", "A", "B", "C"], 2: list("DDDDCCCCBB"), 3: list("ABABABABAB")}


def leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as archivo:
        return list(csv.DictReader(archivo))


def foto(marcas, numero=None, **toma):
    marcadas = {i: "ABCD".index(m) for i, m in enumerate(marcas) if m in "ABCD"}
    dobles = {(i, j) for i, m in enumerate(marcas) if m == "doble" for j in (0, 2)}
    return fotografiar(dibujar_hoja([4] * len(marcas), marcadas, multiple=dobles, numero=numero), **toma)


@pytest.fixture
def estudio(tmp_path):
    class E:
        fotos, datos = tmp_path / "fotos", tmp_path / "datos"
    e = E()
    e.fotos.mkdir(), e.datos.mkdir()
    e.csv = e.datos / h.LECTURA
    with open(e.csv, "w", encoding="utf-8-sig", newline="") as archivo:
        csv.writer(archivo).writerows([h.COLUMNAS, *[[hoja, i, "lapiz", "natural", "frente", "gama_baja", real, ""]
                                                     for hoja, reales in REALES.items() for i, real in enumerate(reales, 1)]])
    e.poner = lambda nombre, contenido: (e.fotos / nombre).write_bytes(contenido)
    e.correr = lambda *extra: h.main([str(e.fotos), str(e.datos), *extra])
    e.leido = lambda hoja: [f["leido"] for f in leer(e.csv) if f["hoja"] == str(hoja)]
    e.registro = lambda: [(f["hoja"], f["resultado"]) for f in leer(e.datos / h.REGISTRO)]
    return e


def test_anota_lo_leido_y_continua(estudio, capsys):
    estudio.poner("01 lapiz.jpg", foto(REALES[1], numero=1, angulo=4, perspectiva=0.03))
    estudio.correr()
    assert estudio.leido(1) == REALES[1] and estudio.leido(2) == [""] * 10
    assert "Falta la foto de 2 hojas: 2, 3" in capsys.readouterr().out
    estudio.poner("2.png", foto(REALES[2]))
    estudio.correr()
    assert estudio.leido(2) == REALES[2] and estudio.registro() == [("1", "leida"), ("2", "leida")]  # la 1 no se repite
    assert all(f["real"] == r for f, r in zip(leer(estudio.csv), sum(REALES.values(), [])))


def test_un_error_de_lectura_no_se_corrige(estudio):
    marcas = ["B", *REALES[1][1:]]  # el alumno marcó otra cosa: queda lo que se ve en la foto
    estudio.poner("1.jpg", foto(marcas))
    estudio.correr()
    assert estudio.leido(1) == marcas


def test_ilegible_queda_vacia_y_registrada(estudio, capsys):
    estudio.poner("1.jpg", b"no es una foto")
    estudio.correr()
    assert estudio.leido(1) == [""] * 10 and "ilegible" in capsys.readouterr().out
    estudio.poner("1.jpg", foto(REALES[1]))
    estudio.correr()
    assert estudio.leido(1) == REALES[1] and estudio.registro() == [("1", "ilegible"), ("1", "leida")]


def test_foto_de_otra_hoja(estudio, capsys):
    estudio.poner("2.jpg", foto(REALES[3], numero=3))
    estudio.correr()
    salida = capsys.readouterr().out
    assert "rellenado el número 3" in salida and "Se parece a la hoja 3" in salida
    estudio.poner("2.jpg", foto(REALES[2], numero=2))
    estudio.correr("--repetir", "2")
    assert estudio.leido(2) == REALES[2] and "AVISO" not in capsys.readouterr().out
    assert len(list((estudio.datos / "respaldo").iterdir())) >= 1


def test_vistas_y_revisar(estudio, tmp_path):
    estudio.poner("1.jpg", foto(REALES[1]))
    antes = estudio.csv.read_bytes()
    estudio.correr("--revisar")
    assert estudio.csv.read_bytes() == antes and not (estudio.datos / h.REGISTRO).exists()
    estudio.correr("--vistas", str(tmp_path / "vistas"))
    assert (tmp_path / "vistas" / "hoja_01.jpg").read_bytes()[:2] == b"\xff\xd8"


@pytest.mark.parametrize("nombres, extra, mensaje", [
    (["1.jpg", "01 otra.jpg"], [], "dos fotos de la hoja 1"),
    (["foto.jpg"], [], "no empieza con el número"),
    (["1.HEIC"], [], "HEIC"),
    (["99.jpg"], [], "99 no están"),
    (["1.jpg"], ["--repetir", "2"], "2 no tienen foto"),
])
def test_errores(estudio, nombres, extra, mensaje):
    for nombre in nombres:
        estudio.poner(nombre, b"x")
    antes = estudio.csv.read_bytes()
    with pytest.raises(SystemExit) as error:
        estudio.correr(*extra)
    assert mensaje in str(error.value) and estudio.csv.read_bytes() == antes


def test_no_usa_la_base_de_datos():
    codigo = "import sys, leer_hojas_estudio4; sys.exit('database' in sys.modules or 'generacion' in sys.modules)"
    entorno = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
    assert subprocess.run([sys.executable, "-c", codigo], cwd=Path(h.__file__).parent, env=entorno).returncode == 0
