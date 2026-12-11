"""Documentos largos, fase 1: generar solo con un rango de páginas del PDF."""
import numpy as np
import pytest

import main
import rag

PDF = ("libro.pdf", b"%PDF-1.4 contenido de prueba", "application/pdf")


def pdf_con_paginas(textos: list[str]) -> bytes:
    """Un PDF mínimo y válido con una línea de texto por página (Helvetica), para pypdf."""
    objetos = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    hijos = []
    for texto in textos:
        flujo = f"BT /F1 12 Tf 72 720 Td ({texto}) Tj ET".encode("latin-1")
        objetos.append(f"<< /Length {len(flujo)} >>\nstream\n{flujo.decode('latin-1')}\nendstream")
        contenido = len(objetos)
        objetos.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {contenido} 0 R "
                       f"/Resources << /Font << /F1 3 0 R >> >> >>")
        hijos.append(f"{len(objetos)} 0 R")
    objetos[1] = f"<< /Type /Pages /Kids [{' '.join(hijos)}] /Count {len(textos)} >>"
    salida, posiciones = b"%PDF-1.4\n", []
    for numero, objeto in enumerate(objetos, 1):
        posiciones.append(len(salida))
        salida += f"{numero} 0 obj\n{objeto}\nendobj\n".encode("latin-1")
    xref = len(salida)
    salida += f"xref\n0 {len(objetos) + 1}\n0000000000 65535 f \n".encode()
    salida += "".join(f"{p:010d} 00000 n \n" for p in posiciones).encode()
    salida += f"trailer\n<< /Size {len(objetos) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return salida


TEXTOS = [f"Pagina {n}: tema numero {n} con suficiente texto para formar un fragmento del capitulo {n}." for n in range(1, 11)]


# ---------- rag ----------

def test_extraer_rango_solo_lee_esas_paginas():
    paginas, inicio, fin, total = rag.extraer_rango(pdf_con_paginas(TEXTOS), 4, 6)
    assert (inicio, fin, total) == (4, 6, 10)
    assert len(paginas) == 3 and paginas[0].startswith("Pagina 4") and paginas[-1].startswith("Pagina 6")


def test_extraer_rango_completa_los_extremos():
    contenido = pdf_con_paginas(TEXTOS)
    assert rag.extraer_rango(contenido)[1:] == (1, 10, 10)
    assert rag.extraer_rango(contenido, 8)[1:] == (8, 10, 10)
    assert rag.extraer_rango(contenido, None, 3)[1:] == (1, 3, 10)
    assert rag.extraer_rango(contenido, 9, 50)[1:] == (9, 10, 10)  # un final de más se recorta


def test_rango_invalido():
    contenido = pdf_con_paginas(TEXTOS)
    with pytest.raises(rag.RangoInvalido, match="tiene 10 páginas"):
        rag.extraer_rango(contenido, 11, 12)
    with pytest.raises(rag.RangoInvalido):
        rag.extraer_rango(contenido, 5, 3)


class _ColeccionFalsa:
    """Sustituye a Chroma (sin descargar el modelo de embeddings): vectores al azar."""
    def add(self, ids, documents, metadatas):
        self.metadatas = metadatas

    def get(self, include):
        generador = np.random.default_rng(0)
        return {"metadatas": self.metadatas, "embeddings": generador.normal(size=(len(self.metadatas), 8))}


class _ChromaFalso:
    def create_collection(self, name, metadata):
        return _ColeccionFalsa()

    def delete_collection(self, name):
        pass


def test_contexto_del_rango_conserva_las_paginas_del_pdf(monkeypatch):
    monkeypatch.setattr(rag, "_chroma", _ChromaFalso())
    recuperado = rag.construir_contexto(pdf_con_paginas(TEXTOS), 4, 6)
    assert (recuperado["pagina_inicio"], recuperado["pagina_fin"], recuperado["paginas_totales"]) == (4, 6, 10)
    paginas = {f["pagina"] for f in recuperado["fragmentos"]} | {f["pagina_fin"] for f in recuperado["fragmentos"]}
    assert paginas <= {4, 5, 6}
    assert "Pagina 4" in recuperado["contexto"] and "Pagina 3" not in recuperado["contexto"] and "Pagina 7" not in recuperado["contexto"]
    # El fragmento que dice "Pagina 5" quedó en la página 5 del PDF (no en la 2 del rango)
    for fragmento in recuperado["fragmentos"]:
        if fragmento["texto"].startswith("Pagina 5"):
            assert fragmento["pagina"] == 5


def test_rango_sin_texto(monkeypatch):
    monkeypatch.setattr(rag, "_chroma", _ChromaFalso())
    contenido = pdf_con_paginas(TEXTOS[:2] + [" ", " "])
    with pytest.raises(rag.DocumentoSinTexto, match="páginas 3 a 4"):
        rag.construir_contexto(contenido, 3, 4)


# ---------- endpoint ----------

def generar(cliente, encabezados, **datos):
    formulario = {"num_preguntas": 3, "nombre_examen": "Capítulo 2", "materia": "Programación", **datos}
    return cliente.post("/api/generar-cuestionario", headers=encabezados, files={"archivo": PDF}, data=formulario)


def test_endpoint_pasa_el_rango_y_lo_devuelve(cliente, registrar, ia_simulada):
    docente, _ = registrar("docente", "docente")
    respuesta = generar(cliente, docente, pagina_inicio=4, pagina_fin=5)
    assert respuesta.status_code == 200, respuesta.text
    assert {"rango": (4, 5)} in ia_simulada
    datos = respuesta.json()
    assert (datos["pagina_inicio"], datos["pagina_fin"], datos["paginas_totales"]) == (4, 5, 5)


def test_endpoint_sin_rango_usa_todo(cliente, registrar, ia_simulada):
    docente, _ = registrar("docente", "docente")
    assert generar(cliente, docente).status_code == 200
    assert {"rango": (None, None)} in ia_simulada


def test_endpoint_rechaza_rangos_invalidos_sin_cobrar(cliente, registrar, ia_simulada):
    docente, _ = registrar("docente", "docente")
    assert generar(cliente, docente, pagina_inicio=6, pagina_fin=2).status_code == 422
    assert generar(cliente, docente, pagina_inicio=0).status_code == 422
    assert ia_simulada == []


def test_endpoint_pagina_que_no_existe(cliente, registrar, monkeypatch):
    docente, _ = registrar("docente", "docente")

    def contexto(contenido, pagina_inicio=None, pagina_fin=None):
        raise rag.RangoInvalido("El PDF tiene 10 páginas: la página 40 no existe.")
    monkeypatch.setattr(main, "construir_contexto", contexto)
    respuesta = generar(cliente, docente, pagina_inicio=40)
    assert respuesta.status_code == 422
    assert "10 páginas" in respuesta.json()["detail"]
    assert respuesta.json()["detail"] and cliente.get("/api/cuestionarios", headers=docente).json()["data"] == []


def test_se_descartan_preguntas_fuera_del_rango():
    preguntas = [
        {"pregunta": "dentro", "fuente": {"pagina": 4, "pagina_fin": 5}},
        {"pregunta": "fuera", "fuente": {"pagina": 2, "pagina_fin": 2}},
        {"pregunta": "se sale", "fuente": {"pagina": 5, "pagina_fin": 7}},
        {"pregunta": "sin fuente"},
    ]
    assert [p["pregunta"] for p in main.dentro_del_rango(preguntas, 4, 6)] == ["dentro", "sin fuente"]
