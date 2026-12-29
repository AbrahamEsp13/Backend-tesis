"""Documentos largos, fase 4: páginas de ruido (4.5) y contexto completo cuando cabe (4.2)."""
import rag

PARRAFO = ("La fotosintesis es el proceso por el cual las plantas convierten la energia de la luz en energia quimica. "
           "Ocurre en los cloroplastos y produce glucosa y oxigeno a partir de agua y dioxido de carbono.\n")

INDICE = """Índice
Prólogo .......... 7
1. La célula .......... 11
2. La fotosíntesis .......... 35
3. La respiración celular .......... 58
4. La mitosis .......... 80
Bibliografía .......... 120"""

INDICE_ALFABETICO = """Adenina, 45
Cloroplasto, 34, 36-38
Fotosíntesis, 35, 41
Glucosa, 37
Mitocondria, 58, 60
Ribosoma, 14"""

BIBLIOGRAFIA = """Bibliografía
Campbell, N. y Reece, J. (2007). Biología. Madrid: Editorial Médica Panamericana.
Alberts, B. et al. (2015). Molecular Biology of the Cell. Garland Science.
Curtis, H. (2008). Biología. 7a ed. Buenos Aires: Panamericana, pp. 120-145.
Lehninger, A. (2005). Principios de bioquímica. Barcelona: Omega.
Solomon, E. (2013). Biología. México: Cengage Learning."""

HISTORIA = """La Revolución mexicana comenzó en 1910 con el Plan de San Luis, redactado por Francisco I. Madero
contra la reelección de Porfirio Díaz. En 1911 Díaz renunció y partió al exilio; Madero fue electo
presidente ese mismo año. En 1913, durante la Decena Trágica, Victoriano Huerta tomó el poder y Madero
fue asesinado. La Constitución se promulgó en 1917 en Querétaro y recogió demandas agrarias y obreras."""


# ---------- 4.5 Páginas de ruido ----------

def test_detecta_paginas_de_ruido():
    assert rag.es_pagina_de_ruido(INDICE)
    assert rag.es_pagina_de_ruido(INDICE_ALFABETICO + "\nTilacoide, 39\nVacuola, 22")
    assert rag.es_pagina_de_ruido(BIBLIOGRAFIA)
    assert rag.es_pagina_de_ruido("Capítulo 2\nLa fotosíntesis")  # separador casi vacío
    assert rag.es_pagina_de_ruido("")


def test_no_confunde_texto_con_fechas_ni_contenido_normal():
    assert not rag.es_pagina_de_ruido(PARRAFO * 4)
    assert not rag.es_pagina_de_ruido(HISTORIA)


def test_los_fragmentos_de_ruido_no_se_eligen():
    paginas = [INDICE, PARRAFO * 6, PARRAFO * 6, BIBLIOGRAFIA]
    fragmentos = rag.fragmentos_de_paginas(paginas)
    assert any(f.get("ruido") for f in fragmentos) and not all(f.get("ruido") for f in fragmentos)
    resultado = rag.seleccionar_contexto(fragmentos)
    assert resultado["fragmentos_ruido"] == sum(bool(f.get("ruido")) for f in fragmentos)
    assert "Prólogo" not in resultado["contexto"] and "Campbell" not in resultado["contexto"]
    assert {f["pagina"] for f in resultado["fragmentos"]} <= {2, 3}


def test_si_solo_hay_ruido_se_usa_igual():
    """El docente eligió justo la bibliografía: mejor eso que no generar nada."""
    fragmentos = rag.fragmentos_de_paginas([BIBLIOGRAFIA], primera=120)
    assert all(f.get("ruido") for f in fragmentos)
    resultado = rag.seleccionar_contexto(fragmentos)
    assert resultado["fragmentos_usados"] == len(fragmentos) and "Campbell" in resultado["contexto"]


def test_pagina_corta_al_final_de_un_capitulo_no_se_pierde():
    """Una página con pocas líneas va en el mismo fragmento que la anterior: no lo vuelve ruido."""
    fragmentos = rag.fragmentos_de_paginas([PARRAFO * 6, "Fin del capítulo."])
    assert not any(f.get("ruido") for f in fragmentos)
    assert "Fin del capítulo." in rag.seleccionar_contexto(fragmentos)["contexto"]


# ---------- 4.2 Contexto completo si cabe ----------

def _fragmentos(n: int) -> list[dict]:
    return [{"texto": f"Fragmento {i}. " + "x" * 980, "pagina": i + 1, "pagina_fin": i + 1} for i in range(n)]


def test_un_capitulo_que_cabe_va_completo(monkeypatch):
    monkeypatch.setattr(rag, "_indices_por_cobertura", lambda textos: pytest_fail("no debe recortar"))
    fragmentos = _fragmentos(60)  # ~60 000 caracteres: más que MAX_FRAGMENTOS, menos que el presupuesto amplio
    resultado = rag.seleccionar_contexto(fragmentos)
    assert resultado["seleccion"] == "completo" and resultado["fragmentos_usados"] == 60
    assert "[Fragmento 60]" in resultado["contexto"]


def test_si_no_cabe_se_elige_por_cobertura(monkeypatch):
    llamadas = []

    def cobertura(textos):
        llamadas.append(len(textos))
        return list(range(rag.MAX_FRAGMENTOS))
    monkeypatch.setattr(rag, "_indices_por_cobertura", cobertura)
    resultado = rag.seleccionar_contexto(_fragmentos(rag.MAX_CARACTERES_CONTEXTO_AMPLIO // 1000 + 5))
    assert resultado["seleccion"] == "cobertura" and resultado["fragmentos_usados"] == rag.MAX_FRAGMENTOS
    assert llamadas == [rag.MAX_CARACTERES_CONTEXTO_AMPLIO // 1000 + 5]


def pytest_fail(mensaje):
    raise AssertionError(mensaje)


# ---------- Encabezados repetidos y índices sin números (fase 5, con PDFs reales) ----------

ENCABEZADO = ["Teoría de la comunicación y cultura digital", "ISBN: 978-84-10349-95-7", "Guillermo Sanahuja Peris"]


PALABRAS = ["fotosíntesis", "mitosis", "revolución", "ley de Ohm", "célula", "energía", "ecosistema", "átomo",
            "molécula", "genética", "evolución", "clima"]


def _cuerpo(n: int) -> str:
    """Texto distinto en cada página (como en un libro real), no solo con otro número."""
    return f"En esta página se explica la {PALABRAS[n % len(PALABRAS)]}.\nY luego su relación con la {PALABRAS[(n + 5) % len(PALABRAS)]}."


def _pagina(n: int, cuerpo: str) -> str:
    return "\n".join([f"{n}{ENCABEZADO[0]}", *ENCABEZADO[1:], cuerpo, f"Página {n}"])


def test_quita_encabezados_de_varias_lineas_y_numeros_de_pagina():
    paginas = [_pagina(n, _cuerpo(n)) for n in range(1, 9)]
    limpias = rag.quitar_encabezados(paginas)
    assert limpias == [_cuerpo(n) for n in range(1, 9)]


def test_encabezados_alternos_de_paginas_pares_e_impares():
    paginas = [("Autores del libro\n" if n % 2 else "Título del libro\n") + _cuerpo(n) for n in range(1, 11)]
    assert rag.quitar_encabezados(paginas) == [_cuerpo(n) for n in range(1, 11)]


def test_no_toca_el_texto_del_medio_ni_los_parrafos_ni_documentos_cortos():
    repetida = "Esta frase se repite en todas las páginas."
    paginas = [f"{_cuerpo(n)}\n{repetida}\nFin de la {PALABRAS[n]}." for n in range(1, 9)]
    assert rag.quitar_encabezados(paginas) == paginas  # no está en el borde: hay texto propio antes y después
    # Un párrafo largo que solo cambia en sus números no es un encabezado
    largas = [f"Pagina {n}: " + "la fotosintesis convierte la luz en energia quimica " * 4 for n in range(1, 9)]
    assert rag.quitar_encabezados(largas) == largas
    cortas = [_pagina(n, "texto") for n in range(1, 4)]
    assert rag.quitar_encabezados(cortas) == cortas


def test_indice_con_puntos_guia_sin_numeros():
    """pypdf a veces pierde los números de página del índice y deja solo los puntos guía."""
    indice = "ÍNDICE\n" + "\n".join(f"{n}.1. Sección número {n} del libro . . . . . . . . . . . . . . ." for n in range(1, 9))
    assert rag.es_pagina_de_ruido(indice)


def test_bibliografias_en_otros_estilos():
    """Estilos vistos en libros reales: autor-fecha ("Apellido, Nombre. 2004. Título.") y año al final."""
    autor_fecha = """Bibliografía
Aguado-Terrón, Juan Miguel. 2004. Introducción a las teorías de la comunica-
ción y la información. Murcia: Universidad de Murcia, ICE.
—. 2023. «Hipercomunicación digital, posverdad y complejidad social». En La
mirada mediática. Madrid: Fragua, 155-179.
Lévy, Pierre. 2007. Cibercultura. La cultura de la sociedad digital. Barcelona:
Anthropos."""
    anio_al_final = """Atkinson, Bernard, Reactores bioquímicos, Barcelona, Reverte, 1986.
Aris, Rutherford, Elementary chemical reactor analysis, Boston, Butter-
worths, 1989.
Lee, H. H., Heterogeneous reactor design, Boston, Butteworth, 1984.
Levenspiel, Octave, The chemical reactor minibook, Corvallis, Oregon,
OSU Bookstores, 1979.
Missen, Ronald W., Introduction to chemical reaction engineering, Nueva York, 1999."""
    assert rag.es_pagina_de_ruido(autor_fecha)
    assert rag.es_pagina_de_ruido(anio_al_final)
    assert not rag.es_pagina_de_ruido(HISTORIA)
