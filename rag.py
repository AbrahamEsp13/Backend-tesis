"""Recuperación (la "R" de RAG): del PDF al contexto que recibe el modelo.

Flujo:
  1. Extraer el texto del PDF (en memoria, sin archivos temporales).
  2. Fragmentar en trozos de ~TAMANO_FRAGMENTO caracteres con SOLAPAMIENTO, sin cortar palabras.
  3. Indexar los fragmentos en una colección de ChromaDB exclusiva de este documento
     (se elimina al terminar: no se mezclan PDFs de distintos usuarios ni crece la memoria).
  4. Seleccionar por COBERTURA: muestreo del punto más lejano sobre los embeddings.
     Se empieza por el fragmento más representativo (el más cercano al centroide) y se agrega,
     uno a uno, el fragmento más distinto de los ya elegidos, hasta llenar el presupuesto.
     Así el contexto abarca los distintos temas del documento en lugar de solo una parte.
  5. Ordenar los fragmentos elegidos como aparecen en el documento y unirlos en el contexto,
     numerados ([Fragmento 1], [Fragmento 2], ...). Cada fragmento conserva sus páginas para
     que cada pregunta pueda citar de dónde salió (ver generacion.agregar_fuentes).

Con un TEMA o enfoque (documentos largos, fase 2) el paso 4 cambia: se buscan los fragmentos que hablan
del tema con embeddings multilingües de Gemini (más una coincidencia de palabras para términos exactos
como "Ley de Ohm"), se eligen con MMR (relevantes pero no repetidos) y se agregan sus vecinos para no
cortar explicaciones. Si nada se parece al tema, TemaNoEncontrado: mejor avisar que dejar que la IA invente.

Robustez (fase 4): los fragmentos que salen sobre todo de páginas de ruido (índice, índice alfabético,
bibliografía, páginas casi vacías) no se eligen, salvo que no quede otra cosa; y sin tema, si todo lo
elegido cabe en MAX_CARACTERES_CONTEXTO_AMPLIO, se manda completo.
"""
import bisect
import io
import math
import re
import unicodedata
import uuid

import chromadb
import numpy as np
from pypdf import PdfReader

TAMANO_FRAGMENTO = 1000          # caracteres por fragmento
SOLAPAMIENTO = 200               # caracteres compartidos entre fragmentos consecutivos
MAX_CARACTERES_CONTEXTO = 24000  # presupuesto de contexto para el modelo (~6k tokens)
MAX_FRAGMENTOS = MAX_CARACTERES_CONTEXTO // TAMANO_FRAGMENTO
# Documentos largos 4.2: si lo elegido (un capítulo, un rango o un documento corto) cabe en este
# presupuesto, se manda completo en lugar de solo MAX_FRAGMENTOS (~25k tokens: unas 30 a 40 páginas).
MAX_CARACTERES_CONTEXTO_AMPLIO = 100000

# Cliente en memoria. Cada documento usa su propia colección temporal.
_chroma = chromadb.Client()


class DocumentoSinTexto(ValueError):
    """El PDF no tiene texto extraíble (p. ej. un escaneo sin OCR)."""


class TemaNoEncontrado(ValueError):
    """Ningún fragmento del documento (o del rango) habla del tema pedido."""


class RangoInvalido(ValueError):
    """El rango de páginas pedido no existe en el PDF (el mensaje es para el docente)."""


def validar_rango(total: int, inicio: int | None, fin: int | None) -> tuple[int, int]:
    """El rango (inicio, fin), ambos incluidos y desde 1, completando el extremo que falte."""
    inicio = inicio or 1
    fin = fin or total
    if inicio > total:
        raise RangoInvalido(f"El PDF tiene {total} página{'s' if total != 1 else ''}: la página {inicio} no existe.")
    if fin < inicio:
        raise RangoInvalido("La página final debe ser igual o mayor que la inicial.")
    return inicio, min(fin, total)


def _normalizar(texto: str) -> str:
    # Los PDF suelen traer saltos y espacios de más
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", texto)).strip()


# ---------- Encabezados y pies de página repetidos (fase 5) ----------

LINEAS_BORDE = 5              # un encabezado puede tener varias líneas (título, ISBN, autores, DOI)
MIN_PAGINAS_ENCABEZADO = 4    # con menos páginas no se puede saber qué se repite
PROPORCION_ENCABEZADO = 0.3   # repetida en al menos el 30 % de las páginas (pares e impares pueden ser distintos)
MAX_LARGO_ENCABEZADO = 150    # un encabezado es una línea corta; un párrafo parecido en varias páginas no lo es


def _clave_borde(linea: str) -> str:
    """La línea sin mayúsculas, espacios ni números (el número de página cambia en cada una). Vacía si es larga."""
    if len(linea) > MAX_LARGO_ENCABEZADO:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", linea.lower())).strip()


def quitar_encabezados(paginas: list[str]) -> list[str]:
    """
    Quita los encabezados y pies que se repiten en muchas páginas ("Autor - ISBN - DOI", "Página 12"): ocupan
    espacio en cada fragmento y, al detectar capítulos con las primeras letras de cada página, todas
    parecerían iguales. De cada página se quitan, desde arriba y desde abajo, las líneas repetidas hasta llegar
    a una que no lo sea (como mucho LINEAS_BORDE por lado): el texto del medio nunca se toca.
    """
    if len(paginas) < MIN_PAGINAS_ENCABEZADO:
        return paginas
    lineas = [[r for r in p.split("\n") if r.strip()] for p in paginas]
    conteo: dict[str, int] = {}
    for renglones in lineas:
        for clave in {_clave_borde(r) for r in renglones[:LINEAS_BORDE] + renglones[-LINEAS_BORDE:]}:
            conteo[clave] = conteo.get(clave, 0) + 1
    repetidas = {c for c, n in conteo.items() if c and n >= max(3, PROPORCION_ENCABEZADO * len(paginas))}
    if not repetidas:
        return paginas
    resultado = []
    for pagina, renglones in zip(paginas, lineas):
        inicio, fin = 0, len(renglones)
        while inicio < min(fin, LINEAS_BORDE) and _clave_borde(renglones[inicio]) in repetidas:
            inicio += 1
        while fin > inicio and len(renglones) - fin < LINEAS_BORDE and _clave_borde(renglones[fin - 1]) in repetidas:
            fin -= 1
        resultado.append(pagina if (inicio, fin) == (0, len(renglones)) else "\n".join(renglones[inicio:fin]))
    return resultado


def extraer_paginas(contenido_pdf: bytes) -> list[str]:
    """Texto normalizado de cada página (la página N está en la posición N-1)."""
    lector = PdfReader(io.BytesIO(contenido_pdf))
    return quitar_encabezados([_normalizar(pagina.extract_text() or "") for pagina in lector.pages])


def extraer_rango(contenido_pdf: bytes, inicio: int | None = None, fin: int | None = None) -> tuple[list[str], int, int, int]:
    """
    Fase 1 de documentos largos: solo el texto de las páginas inicio..fin (incluidas, desde 1).
    Devuelve (textos de esas páginas, inicio, fin, total de páginas del PDF). Solo se extrae el texto
    de las páginas pedidas: con un libro de cientos de páginas es mucho más rápido.
    """
    lector = PdfReader(io.BytesIO(contenido_pdf))
    total = len(lector.pages)
    inicio, fin = validar_rango(total, inicio, fin)
    textos = quitar_encabezados([_normalizar(lector.pages[i].extract_text() or "") for i in range(inicio - 1, fin)])
    return textos, inicio, fin, total


def unir_paginas(paginas: list[str]) -> tuple[str, list[int]]:
    """El texto completo y la posición (carácter) donde empieza cada página."""
    inicios, posicion = [], 0
    for pagina in paginas:
        inicios.append(posicion)
        posicion += len(pagina) + 1  # +1 por el salto de línea que las une
    return "\n".join(paginas), inicios


def extraer_texto(contenido_pdf: bytes) -> str:
    return unir_paginas(extraer_paginas(contenido_pdf))[0].strip()


def fragmentar(texto: str, tamano: int = TAMANO_FRAGMENTO, solapamiento: int = SOLAPAMIENTO) -> list[str]:
    """Divide el texto en fragmentos de ~`tamano` caracteres que se solapan, cortando en espacios."""
    return [fragmento for _, _, fragmento in fragmentar_con_posiciones(texto, tamano, solapamiento)]


def fragmentar_con_posiciones(texto: str, tamano: int = TAMANO_FRAGMENTO, solapamiento: int = SOLAPAMIENTO) -> list[tuple[int, int, str]]:
    """Como `fragmentar`, pero cada fragmento va con su posición en el texto: (inicio, fin, texto)."""
    fragmentos = []
    inicio = 0
    while inicio < len(texto):
        fin = min(inicio + tamano, len(texto))
        if fin < len(texto):
            espacio = texto.rfind(" ", inicio + tamano // 2, fin)
            if espacio != -1:
                fin = espacio
        crudo = texto[inicio:fin]
        fragmento = crudo.strip()
        if fragmento:
            desde = inicio + len(crudo) - len(crudo.lstrip())
            fragmentos.append((desde, desde + len(fragmento), fragmento))
        if fin >= len(texto):
            break
        siguiente = fin - solapamiento
        espacio = texto.find(" ", siguiente, fin)
        inicio = espacio + 1 if espacio != -1 else max(fin, inicio + 1)
    return fragmentos


def seleccionar_por_cobertura(embeddings: np.ndarray, k: int) -> list[int]:
    """Índices de k fragmentos que cubren el espacio semántico (muestreo del punto más lejano).

    Usa distancia coseno. Devuelve los índices ordenados por posición en el documento.
    """
    n = len(embeddings)
    if k >= n:
        return list(range(n))

    normalizados = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12, None)
    centroide = normalizados.mean(axis=0)
    primero = int(np.argmax(normalizados @ centroide))  # el más representativo del documento

    elegidos = [primero]
    # distancia de cada fragmento al elegido más cercano
    distancia_minima = 1.0 - normalizados @ normalizados[primero]
    distancia_minima[primero] = -np.inf
    while len(elegidos) < k:
        siguiente = int(np.argmax(distancia_minima))
        elegidos.append(siguiente)
        distancia_minima = np.minimum(distancia_minima, 1.0 - normalizados @ normalizados[siguiente])
        distancia_minima[elegidos] = -np.inf
    return sorted(elegidos)


# ---------- Tema o enfoque (documentos largos, fase 2) ----------

MAX_TEMA = 200               # caracteres del tema que se aceptan
UMBRAL_TEMA = 0.67           # similitud mínima (coseno, embeddings de Gemini) para dar el tema por encontrado
VENTANA_RELEVANCIA = 0.10    # candidatos: los que quedan a esta distancia del fragmento más parecido...
PISO_CANDIDATOS = 0.64       # ...y por encima de esto (lo que no trata del tema ronda 0.5 a 0.63)
PESO_LEXICO = 0.08           # cuánto suma que las palabras del tema aparezcan tal cual
LAMBDA_MMR = 0.7             # 1 = solo relevancia; menos = más variedad entre los elegidos
# Tope de fragmentos que se embeben por búsqueda. El nivel gratuito de Gemini da 30 000 tokens por minuto y
# 1 000 textos por día: 80 fragmentos (unos 22 000 tokens) caben en un minuto y dejan unas 12 búsquedas al día.
MAX_FRAGMENTOS_TEMA = 80
MUESTRA_TEMA = 0.25          # parte del tope reservada para fragmentos que no mencionan el tema (sinónimos)
LOTE_TEMA = 20               # se embebe en lotes: si la cuota corta a la mitad, sirven los que ya respondieron

_PALABRAS_VACIAS = set("""
a al algo ante como con contra cual cuando de del desde donde e el ella ellas ellos en entre era es esa ese eso
esta este esto fue ha hay la las le les lo los mas me mi muy no o os para pero por que se ser si sin sobre su sus
tambien te tema temas tiene todo tu un una uno unos unas y ya capitulo unidad
""".split())


def limpiar_tema(tema: str | None) -> str:
    """El tema sin espacios de más ni signos que puedan confundirse con las marcas del prompt."""
    tema = re.sub(r"[<>{}\[\]`]", " ", tema or "")
    return re.sub(r"\s+", " ", tema).strip()[:MAX_TEMA]


def _raices(texto: str) -> set[str]:
    """Palabras significativas sin acentos ni mayúsculas, recortadas a 6 letras (raíz aproximada)."""
    sin_acentos = "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")
    return {p[:6] for p in re.findall(r"[a-z0-9]+", sin_acentos) if len(p) >= 3 and p not in _PALABRAS_VACIAS}


def puntaje_lexico(tema: str, fragmentos: list[str]) -> np.ndarray:
    """De 0 a 1: qué parte de las palabras del tema aparece en cada fragmento (las raras pesan más)."""
    terminos = _raices(tema)
    if not terminos or not fragmentos:
        return np.zeros(len(fragmentos))
    conjuntos = [_raices(f) for f in fragmentos]
    pesos = {t: math.log((len(fragmentos) + 1) / (1 + sum(t in c for c in conjuntos))) + 1 for t in terminos}
    total = sum(pesos.values())
    return np.array([sum(p for t, p in pesos.items() if t in c) / total for c in conjuntos])


def _repartidos(elementos: list[int], cuantos: int) -> list[int]:
    """`cuantos` elementos tomados a intervalos parejos (todos, si no hay más)."""
    if cuantos >= len(elementos):
        return list(elementos)
    return [elementos[int(j * len(elementos) / cuantos)] for j in range(cuantos)]


def preseleccionar(lexico: np.ndarray, maximo: int = MAX_FRAGMENTOS_TEMA) -> list[int]:
    """
    Si hay demasiados fragmentos para embeber: los que más mencionan el tema y una muestra pareja del resto
    (al menos MUESTRA_TEMA del tope). Los empates de puntaje se reparten por todo el documento: una palabra
    muy común no debe llenar el cupo solo con las primeras páginas.
    """
    n = len(lexico)
    if n <= maximo:
        return list(range(n))
    cupo = maximo - int(maximo * MUESTRA_TEMA)
    con_palabras = []
    for valor in sorted({float(v) for v in lexico if v > 0}, reverse=True):
        con_palabras += _repartidos([i for i in range(n) if lexico[i] == valor], cupo - len(con_palabras))
        if len(con_palabras) >= cupo:
            break
    elegidos = set(con_palabras)
    muestra = _repartidos([i for i in range(n) if i not in elegidos], maximo - len(con_palabras))
    return sorted(con_palabras + muestra)


def orden_de_envio(pool: list[int], lexico: np.ndarray) -> list[int]:
    """
    El pool en el orden en que conviene embeberlo, por si la cuota corta a la mitad: primero los que más
    mencionan el tema; luego el resto intercalado, para que cualquier parte cubra todo el documento.
    """
    con_palabras = sorted((i for i in pool if lexico[i] > 0), key=lambda i: -lexico[i])
    resto = [i for i in pool if lexico[i] <= 0]
    return con_palabras + [i for salto in range(4) for i in resto[salto::4]]


def embeber_por_lotes(textos: list[str], al_recibir=None) -> list[np.ndarray]:
    """
    Embeddings de `textos` en lotes de LOTE_TEMA. Si un lote falla, se detiene y devuelve los anteriores
    (puede ser una lista más corta que `textos`, o vacía). `al_recibir(inicio, vectores)` se llama con cada
    lote que responde, para guardarlo.
    """
    from generacion import embeber  # aquí: generacion crea el cliente de Gemini al importarse

    vectores = []
    for inicio in range(0, len(textos), LOTE_TEMA):
        try:
            lote = embeber(textos[inicio:inicio + LOTE_TEMA])
        except Exception as e:
            print(f"AVISO tema: Gemini respondió por {inicio} de {len(textos)} fragmentos ({e})")
            break
        if al_recibir:
            al_recibir(inicio, lote)
        vectores.extend(lote)
    return vectores


def seleccionar_por_tema(puntaje: np.ndarray, embeddings: np.ndarray | None, k: int, piso: float = 0.0,
                         posiciones: list[int] | None = None, total: int | None = None) -> list[int]:
    """
    Posiciones en el documento (ordenadas) de hasta k fragmentos sobre el tema:
      1. candidatos: los que quedan a VENTANA_RELEVANCIA del mejor puntaje y no debajo de `piso`
         (el mejor siempre entra);
      2. MMR: se elige el más relevante y luego el que equilibre relevancia y diferencia con los ya elegidos
         (sin embeddings, solo por relevancia);
      3. cada elegido trae a sus vecinos (N-1 y N+1) para no cortar una explicación a la mitad.
    Si `puntaje` es solo de una parte de los fragmentos, `posiciones` dice cuál es cada uno en el documento y
    `total` cuántos hay: los vecinos son los del documento, aunque no tengan puntaje.
    """
    if posiciones is None:
        posiciones, total = list(range(len(puntaje))), len(puntaje)
    mejor = float(puntaje.max())
    corte = max(mejor - VENTANA_RELEVANCIA, min(piso, mejor))
    candidatos = [int(i) for i in np.argsort(-puntaje, kind="stable") if puntaje[i] >= corte]
    semillas, incluidos = [], set()
    while candidatos and len(incluidos) < k:
        if semillas and embeddings is not None:
            parecido = (embeddings[candidatos] @ embeddings[semillas].T).max(axis=1)
            valor = LAMBDA_MMR * puntaje[candidatos] - (1 - LAMBDA_MMR) * parecido
            elegido = candidatos[int(np.argmax(valor))]
        else:
            elegido = candidatos[0]
        candidatos.remove(elegido)
        semillas.append(elegido)
        posicion = posiciones[elegido]
        for j in (posicion, posicion - 1, posicion + 1):
            if 0 <= j < total and len(incluidos) < k:
                incluidos.add(j)
    return sorted(incluidos)


def indices_por_tema(tema: str, fragmentos: list[str], k: int = MAX_FRAGMENTOS, embeber_pool=None) -> tuple[list[int], dict]:
    """
    Los fragmentos sobre `tema` (índices ordenados) y datos para el registro. Lanza TemaNoEncontrado.
    `embeber_pool(indices)` da los embeddings de esos fragmentos (normalizados y en ese orden); por omisión se
    piden a Gemini (los documentos analizados pasan uno con caché). Puede devolver solo los primeros si la
    cuota se acaba: con al menos un lote se sigue con esos. Si no, o si Gemini no responde, solo palabras.
    """
    from generacion import embeber  # aquí: generacion crea el cliente de Gemini al importarse

    lexico = puntaje_lexico(tema, fragmentos)
    pool = orden_de_envio(preseleccionar(lexico), lexico)
    embeddings = similitud = None
    try:
        # Primero el tema: si no hay cuota ni para él, no se gasta en los fragmentos
        consulta = embeber([tema], consulta=True)[0]
        recibidos = embeber_pool(pool) if embeber_pool else embeber_por_lotes([fragmentos[i] for i in pool])
        if len(recibidos) >= min(LOTE_TEMA, len(pool)):
            embeddings = np.asarray(recibidos, dtype=float)
            similitud = embeddings @ consulta
    except Exception as e:
        print(f"AVISO tema: sin embeddings de Gemini ({e})")
        embeddings = similitud = None
    if similitud is not None and len(similitud) < len(pool):
        pool = pool[:len(similitud)]
        if similitud.max() < UMBRAL_TEMA:
            similitud = None  # el tema puede estar en los que faltaron: que decidan las palabras
    if similitud is None:
        print("AVISO tema: se usa solo la coincidencia de palabras")
        # Las palabras no cuestan: se buscan en todo el documento, no solo en el pool
        embeddings, pool = None, list(range(len(fragmentos)))
        puntaje = lexico
        encontrado = lexico.max() > 0
    else:
        lexico_pool = lexico[pool]
        # Encontrado si algo se parece lo suficiente, o si todas sus palabras aparecen tal cual en un fragmento
        encontrado = similitud.max() >= UMBRAL_TEMA or lexico_pool.max() >= 0.999
        puntaje = similitud + PESO_LEXICO * lexico_pool
    if not encontrado:
        raise TemaNoEncontrado("El tema no parece estar en el documento"
                               " (o en las páginas elegidas). Revisa cómo lo escribiste o elige otras páginas.")
    elegidos = seleccionar_por_tema(puntaje, embeddings, k, piso=0.0 if similitud is None else PISO_CANDIDATOS,
                                    posiciones=pool, total=len(fragmentos))
    datos = {"similitud_maxima": None if similitud is None else round(float(similitud.max()), 3),
             "embebidos": len(pool) if similitud is not None else 0}
    return elegidos, datos


def pagina_de(posicion: int, inicios: list[int]) -> int:
    """Número de página (desde 1) que contiene el carácter `posicion` del texto unido."""
    return max(1, bisect.bisect_right(inicios, posicion))


# ---------- Páginas de ruido (documentos largos, 4.5) ----------

MIN_TEXTO_UTIL = 150  # menos caracteres que esto: portada, página en blanco, separador de capítulo

# Línea que termina en número de página: "Capítulo 3 ........ 45", "Fotosíntesis, 34, 56-58"
_FIN_CON_PAGINA = re.compile(r"(\.{2,}|…|\s|,)\s*\d{1,4}(\s*[,–-]\s*\d{1,4})*\s*$")
# Puntos guía de un índice ("1.2. Balances . . . . . . ."): a veces pypdf pierde el número de página
_PUNTOS_GUIA = re.compile(r"(\.\s?){5,}\s*\d{0,4}\s*$")
_ENCABEZADO_INDICE = re.compile(r"^(indice|contenido|tabla de contenidos?|sumario|contents|table of contents|index)\b")
_ENCABEZADO_BIBLIOGRAFIA = re.compile(
    r"^(bibliografia|referencias|obras citadas|fuentes consultadas|literatura citada|bibliography|references|works cited)\b")
_ANIO_ENTRE_PARENTESIS = re.compile(r"\((1[5-9]|20)\d{2}[a-z]?\)")
_ANIO = re.compile(r"\b(1[5-9]|20)\d{2}\b")
# Estilo autor-fecha: "Apellido, Nombre. 2004. Título." o "—. 2023. «Título»"
_ANIO_AUTOR_FECHA = re.compile(r"(\.|—)\s(1[5-9]|20)\d{2}[a-z]?\.(\s|$)")
# Año al final de la referencia: "Barcelona, Reverte, 1986."
_ANIO_AL_FINAL = re.compile(r",\s(1[5-9]|20)\d{2}[a-z]?\.\s*$")
_MARCA_DE_REFERENCIA = re.compile(r"\b(et al|pp?\.|eds?\.|editorial|vol\.|doi|isbn|press|universidad|university)|https?://")


def _sin_acentos(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto.lower()) if unicodedata.category(c) != "Mn")


def _parece_referencia(linea: str) -> bool:
    return bool(_ANIO_ENTRE_PARENTESIS.search(linea) or _ANIO_AUTOR_FECHA.search(linea) or _ANIO_AL_FINAL.search(linea)
                or (_ANIO.search(linea) and _MARCA_DE_REFERENCIA.search(linea)))


def es_pagina_de_ruido(texto: str) -> bool:
    """
    Páginas que no sirven para hacer preguntas: casi vacías, índice o tabla de contenido (muchas líneas que
    terminan en número de página), índice alfabético y bibliografía (muchas líneas con año y editorial,
    "et al.", "pp.", etc.). Con el encabezado ("Índice", "Bibliografía"...) basta con una proporción menor.
    """
    if len(texto.strip()) < MIN_TEXTO_UTIL:
        return True
    lineas = [_sin_acentos(linea.strip()) for linea in texto.split("\n") if linea.strip()]
    encabezado = " ".join(lineas[:3])
    con_pagina = sum(bool(_FIN_CON_PAGINA.search(linea) or _PUNTOS_GUIA.search(linea)) for linea in lineas) / len(lineas)
    referencias = sum(_parece_referencia(linea) for linea in lineas) / len(lineas)
    # Cada referencia ocupa 2 o 3 líneas: con que una de cada cuatro lo parezca basta
    if len(lineas) >= 5 and (con_pagina >= 0.5 or referencias >= 0.25):
        return True
    return bool(_ENCABEZADO_INDICE.match(encabezado) and con_pagina >= 0.3
                or _ENCABEZADO_BIBLIOGRAFIA.match(encabezado) and referencias >= 0.15)


def _paginas_de_ruido(paginas: list[str]) -> list[bool]:
    """
    Qué páginas son ruido. Una página casi vacía sigue a la anterior: el final corto de un capítulo o un
    separador van con su contenido, y una portada o páginas en blanco junto al índice quedan como ruido.
    """
    ruido = []
    for pagina in paginas:
        corta = len(pagina.strip()) < MIN_TEXTO_UTIL
        ruido.append((ruido[-1] if ruido else True) if corta else es_pagina_de_ruido(pagina))
    return ruido


def _fragmentos_de_tramo(paginas: list[str], primera: int) -> list[dict]:
    texto, inicios = unir_paginas(paginas)
    desplazamiento = primera - 1  # pagina_de cuenta desde la primera página recibida
    return [
        {"texto": fragmento, "pagina": pagina_de(desde, inicios) + desplazamiento,
         "pagina_fin": pagina_de(hasta - 1, inicios) + desplazamiento}
        for desde, hasta, fragmento in fragmentar_con_posiciones(texto)
    ]


def fragmentos_de_paginas(paginas: list[str], primera: int = 1) -> list[dict]:
    """
    Fragmentos [{texto, pagina, pagina_fin}] del texto de `paginas`, la primera con el número `primera`.
    Los tramos de páginas de ruido se fragmentan aparte (así un fragmento no mezcla el índice con el
    primer capítulo) y sus fragmentos llevan además "ruido": True.
    """
    ruido = _paginas_de_ruido(paginas)
    resultado, inicio = [], 0
    for k in range(1, len(paginas) + 1):
        if k == len(paginas) or ruido[k] != ruido[inicio]:
            tramo = _fragmentos_de_tramo(paginas[inicio:k], primera + inicio)
            resultado += [{**f, "ruido": True} for f in tramo] if ruido[inicio] else tramo
            inicio = k
    return resultado


def indices_utiles(fragmentos: list[dict]) -> list[int]:
    """Los fragmentos que no son de ruido; si todos lo son (el docente eligió justo esas páginas), todos."""
    utiles = [i for i, f in enumerate(fragmentos) if not f.get("ruido")]
    return utiles or list(range(len(fragmentos)))


def seleccionar_contexto(fragmentos: list[dict], tema: str | None = None, embeber_pool=None, cobertura=None) -> dict:
    """
    Elige los fragmentos para el prompt (por tema si hay, si no por cobertura) y arma el contexto:
      - "contexto": los fragmentos elegidos, numerados como [Fragmento N];
      - "fragmentos": [{"numero", "texto", "pagina", "pagina_fin"}] de esos mismos fragmentos;
      - "fragmentos_totales", "fragmentos_usados" y "tema" (el usado, o None).
    `embeber_pool(indices)`: embeddings de esos fragmentos (ver indices_por_tema).
    `cobertura(textos)`: reemplaza a _indices_por_cobertura (documentos.py guarda su resultado).
    Los fragmentos de ruido (4.5) no se eligen. Sin tema, si los demás caben en MAX_CARACTERES_CONTEXTO_AMPLIO
    van todos (4.2); "seleccion" dice cómo se eligieron: "tema", "completo" o "cobertura".
    """
    utiles = indices_utiles(fragmentos)
    textos = [fragmentos[i]["texto"] for i in utiles]
    tema = limpiar_tema(tema) or None
    if tema:
        pool_utiles = (lambda pool: embeber_pool([utiles[i] for i in pool])) if embeber_pool else None
        indices, datos = indices_por_tema(tema, textos, embeber_pool=pool_utiles)
        seleccion = "tema"
        print(f"INFO tema: {len(indices)} fragmentos sobre el tema (similitud máxima {datos['similitud_maxima']},"
              f" {datos['embebidos']} embebidos)")
    elif sum(len(t) for t in textos) <= MAX_CARACTERES_CONTEXTO_AMPLIO:
        indices, seleccion = list(range(len(textos))), "completo"
    else:
        indices, seleccion = (cobertura or _indices_por_cobertura)(textos), "cobertura"
    elegidos = [{"numero": n, "texto": fragmentos[utiles[i]]["texto"], "pagina": fragmentos[utiles[i]]["pagina"],
                 "pagina_fin": fragmentos[utiles[i]]["pagina_fin"]} for n, i in enumerate(indices, 1)]
    return {
        "contexto": "\n\n".join(f"[Fragmento {f['numero']}]\n{f['texto']}" for f in elegidos),
        "fragmentos": elegidos,
        "fragmentos_totales": len(fragmentos),
        "fragmentos_usados": len(indices),
        "fragmentos_ruido": len(fragmentos) - len(utiles),
        "seleccion": seleccion,
        "tema": tema,
    }


def construir_contexto(contenido_pdf: bytes, pagina_inicio: int | None = None, pagina_fin: int | None = None,
                       tema: str | None = None) -> dict:
    """
    El contexto (ver seleccionar_contexto) de un PDF recién subido, o solo de sus páginas
    pagina_inicio..pagina_fin. Los fragmentos llevan el número de página del PDF completo. Agrega
    "pagina_inicio", "pagina_fin" y "paginas_totales". Lanza RangoInvalido si el rango no existe,
    DocumentoSinTexto si no hay texto que leer y TemaNoEncontrado si el tema no aparece.
    """
    paginas, inicio, fin, total = extraer_rango(contenido_pdf, pagina_inicio, pagina_fin)
    if len("".join(paginas).strip()) < 50:
        if (inicio, fin) != (1, total):
            raise DocumentoSinTexto(f"Las páginas {inicio} a {fin} no contienen texto que se pueda leer (¿son imágenes o un escaneo?).")
        raise DocumentoSinTexto("El PDF no contiene texto que se pueda leer (¿es un escaneo o una imagen?).")
    resultado = seleccionar_contexto(fragmentos_de_paginas(paginas, inicio), tema)
    resultado.update(pagina_inicio=inicio, pagina_fin=fin, paginas_totales=total)
    return resultado


def _indices_por_cobertura(fragmentos: list[str]) -> list[int]:
    """Sin tema: fragmentos que cubren todo el documento (embeddings locales de Chroma)."""
    if len(fragmentos) <= MAX_FRAGMENTOS:
        return list(range(len(fragmentos)))  # caben todos: no hace falta calcular nada
    nombre = f"doc_{uuid.uuid4().hex}"
    coleccion = _chroma.create_collection(name=nombre, metadata={"hnsw:space": "cosine"})
    try:
        coleccion.add(
            ids=[f"f{i}" for i in range(len(fragmentos))],
            documents=fragmentos,
            metadatas=[{"posicion": i} for i in range(len(fragmentos))],
        )
        datos = coleccion.get(include=["embeddings", "metadatas"])
        # Chroma no garantiza el orden: reordenamos por posición en el documento
        orden = np.argsort([m["posicion"] for m in datos["metadatas"]])
        embeddings = np.asarray(datos["embeddings"])[orden]
    finally:
        _chroma.delete_collection(nombre)

    return seleccionar_por_cobertura(embeddings, MAX_FRAGMENTOS)
