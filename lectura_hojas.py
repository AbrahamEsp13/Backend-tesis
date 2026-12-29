"""4.10 Calificar con foto: lectura de la hoja de respuestas impresa (visión por computadora, OpenCV).

La hoja (components/impresion/DocumentoExamen.jsx, utils/hojaRespuestas.js) tiene un recuadro con
cuatro marcas negras cuadradas en las esquinas; la de arriba a la izquierda es más grande y sirve para
saber la orientación. Dentro del recuadro, cada pregunta es un renglón de círculos en posiciones fijas
en milímetros. Como la foto se endereza con las marcas, la escala de impresión no importa.

Pasos:
  1. Buscar las cuatro marcas: contornos cuadrados, rellenos y oscuros. Si hay más candidatos (logos),
     se elige el cuadrilátero cuya proporción se parece más a la del recuadro esperado.
  2. Enderezar (transformación de perspectiva) a un rectángulo de ESCALA px por mm.
  3. Medir qué tan relleno está el interior de cada círculo (sin el contorno impreso; las letras van en
     gris claro y quedan como fondo).
  4. Decidir por pregunta: una opción, vacía, más de una (multiple) o dudosa. El docente revisa todo
     antes de registrar: la lectura nunca se guarda sola.

5.13 Número de lista: arriba del recuadro, dos renglones de círculos 0 a 9 (decenas y unidades) que
rellena el alumno; con él la calificación reconoce al estudiante sola. Para que quepa, los renglones de
preguntas empiezan más abajo (MARGEN_ARRIBA) y la fila "Versión" pasa a la derecha. Las hojas impresas
antes siguen valiendo: las nuevas llevan una barra negra delgada (FIRMA) bajo la marca grande; si la foto
no la tiene, se lee con la disposición anterior (DISENOS["anterior"]).

IMPORTANTE: la disposición (constantes de abajo) debe coincidir con utils/hojaRespuestas.js.
"""
import base64
import itertools
import math

import cv2
import numpy as np

# ---------- Disposición de la hoja (mm) — igual que utils/hojaRespuestas.js ----------
ANCHO = 180.0           # ancho del recuadro
FILAS_POR_COLUMNA = 20
MAX_COLUMNAS = 4
MAX_OPCIONES = 6
MARCA_GRANDE = 9.0      # marca de arriba a la izquierda (orientación)
MARCA = 7.0             # las otras tres
MARGEN_ARRIBA = 20.0    # de la orilla del recuadro al primer renglón (14 en las hojas de antes de 5.13)
MARGEN_ABAJO = 14.0
ALTO_FILA = 8.0
X_PRIMER_CIRCULO = 12.0  # dentro de cada columna (antes va el número de la pregunta)
PASO_CIRCULO = 7.0
DIAMETRO = 5.0

# 2.6 versiones impresas: fila "Versión" en el margen de arriba, con el círculo de la letra ya relleno
VERSION_Y = 7.0
VERSION_X = 134.0       # centro del círculo de la A; los demás, cada VERSION_PASO (82.5 antes de 5.13)
VERSION_PASO = 8.0
LETRAS_VERSION = "ABCD"

# 5.13 número de lista: renglón de decenas y de unidades, círculos 0 a 9
NUMERO_X = 38.0         # centro del círculo del 0
NUMERO_PASO = 7.0
NUMERO_Y = (7.0, 14.0)  # decenas, unidades
# Firma de la disposición con número de lista: barra negra (x0, y0, x1, y1) bajo la marca grande
FIRMA = (0.0, 11.0, 2.5, 19.0)

# Disposiciones de hoja que se saben leer: la actual y la de antes de 5.13 (sin número de lista)
DISENOS = {
    "actual": {"margen_arriba": MARGEN_ARRIBA, "version_x": VERSION_X, "numero": True},
    "anterior": {"margen_arriba": 14.0, "version_x": 82.5, "numero": False},
}

ESCALA = 6.0            # px por mm de la imagen enderezada

# ---------- Decisión ----------
UMBRAL_MARCADA = 0.45   # fracción oscura del interior del círculo
UMBRAL_DUDOSA = 0.22

# ---------- Marcas de las esquinas ----------
# Un círculo rellenado con lápiz puede parecer un cuadrado: sin estas comprobaciones, cuatro candidatos equivocados
# con las proporciones correctas enderezaban mal la hoja y se leían respuestas falsas.
MIN_AREA_PEQUENA = 0.33  # área de una marca pequeña entre la de la grande (0.6 de frente; un círculo, 0.24)
MAX_DIFERENCIA_PEQUENAS = 1.7  # entre las áreas de las tres pequeñas, por la perspectiva
LADO_RELATIVO = MARCA_GRANDE / (ANCHO - (MARCA_GRANDE + MARCA) / 2)  # lado de la grande entre el ancho del recuadro
TOLERANCIA_LADO = 1.45   # margen por la perspectiva


class HojaIlegible(ValueError):
    """No se pudo leer la hoja (mensaje para el docente)."""


def disposicion(opciones_por_pregunta: list[int], diseno: str = "actual") -> dict | None:
    """
    Geometría del recuadro para un examen: {columnas, filas, alto, ancho_columna, centros, diseno}.
    centros[i][j] = (x, y) en mm del círculo j de la pregunta i. None si no cabe (muchas preguntas u opciones).
    diseno: "actual" o "anterior" (hojas impresas antes de 5.13).
    """
    margen_arriba = DISENOS[diseno]["margen_arriba"]
    n = len(opciones_por_pregunta)
    if n == 0 or max(opciones_por_pregunta) > MAX_OPCIONES:
        return None
    columnas = math.ceil(n / FILAS_POR_COLUMNA)
    if columnas > MAX_COLUMNAS:
        return None
    ancho_columna = ANCHO / columnas
    if X_PRIMER_CIRCULO + max(opciones_por_pregunta) * PASO_CIRCULO > ancho_columna:
        return None
    filas = min(n, FILAS_POR_COLUMNA)
    centros = []
    for i, opciones in enumerate(opciones_por_pregunta):
        columna, fila = divmod(i, FILAS_POR_COLUMNA)
        x0 = columna * ancho_columna + X_PRIMER_CIRCULO + DIAMETRO / 2
        y = margen_arriba + fila * ALTO_FILA + ALTO_FILA / 2
        centros.append([(x0 + j * PASO_CIRCULO, y) for j in range(opciones)])
    return {
        "columnas": columnas,
        "filas": filas,
        "alto": margen_arriba + filas * ALTO_FILA + MARGEN_ABAJO,
        "ancho_columna": ancho_columna,
        "centros": centros,
        "diseno": diseno,
    }


def centros_de_marcas(alto: float) -> np.ndarray:
    """Centros (mm) de las marcas: arriba-izq, arriba-der, abajo-der, abajo-izq."""
    g, m = MARCA_GRANDE / 2, MARCA / 2
    return np.float32([[g, g], [ANCHO - m, m], [ANCHO - m, alto - m], [m, alto - m]])


# ---------- 1. Marcas ----------

def _candidatos(binaria: np.ndarray) -> list[dict]:
    """Cuadrados rellenos y oscuros (posibles marcas)."""
    area_imagen = binaria.shape[0] * binaria.shape[1]
    contornos, _ = cv2.findContours(binaria, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidatos = []
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        if not area_imagen * 0.00015 < area < area_imagen * 0.02:
            continue
        aproximado = cv2.approxPolyDP(contorno, 0.05 * cv2.arcLength(contorno, True), True)
        if len(aproximado) != 4 or not cv2.isContourConvex(aproximado):
            continue
        x, y, w, h = cv2.boundingRect(aproximado)
        if not 0.7 < w / h < 1.4 or area / (w * h) < 0.75:
            continue
        mascara = np.zeros_like(binaria)
        cv2.drawContours(mascara, [contorno], -1, 255, -1)
        if cv2.mean(binaria, mask=mascara)[0] < 0.85 * 255:
            continue  # contorno de un cuadro vacío, no una marca rellena
        momento = cv2.moments(contorno)
        candidatos.append({"centro": (momento["m10"] / momento["m00"], momento["m01"] / momento["m00"]), "area": area})
    # Si hay muchos (logos, texturas), las marcas suelen estar entre los más grandes
    return sorted(candidatos, key=lambda c: -c["area"])[:14]


def _ordenar_esquinas(puntos: list[dict]) -> list[dict]:
    """Ordena 4 puntos alrededor de su centro (sentido horario en la imagen) empezando por arriba-izq."""
    cx = sum(p["centro"][0] for p in puntos) / 4
    cy = sum(p["centro"][1] for p in puntos) / 4
    ordenados = sorted(puntos, key=lambda p: math.atan2(p["centro"][1] - cy, p["centro"][0] - cx))
    inicio = min(range(4), key=lambda i: ordenados[i]["centro"][0] + ordenados[i]["centro"][1])
    return ordenados[inicio:] + ordenados[:inicio]


def _distancia(a, b) -> float:
    return math.dist(a["centro"], b["centro"])


def buscar_marcas(binaria: np.ndarray, proporcion: float) -> np.ndarray:
    """
    Las cuatro marcas en orden arriba-izq, arriba-der, abajo-der, abajo-izq de la HOJA (no de la foto):
    la marca más grande es la de arriba a la izquierda, así una foto girada se lee igual.
    `proporcion` = ancho / alto esperado entre centros de marcas.
    """
    candidatos = _candidatos(binaria)
    if len(candidatos) < 4:
        raise HojaIlegible(
            "No se encontraron las cuatro marcas negras de las esquinas. Toma la foto de frente, con buena luz "
            "y con toda la hoja de respuestas a la vista."
        )
    mejor, mejor_error = None, None
    for combinacion in itertools.combinations(candidatos, 4):
        esquinas = _ordenar_esquinas(list(combinacion))
        # Girar para que la marca más grande quede primero (arriba a la izquierda de la hoja)
        grande = max(range(4), key=lambda i: esquinas[i]["area"])
        esquinas = esquinas[grande:] + esquinas[:grande]
        areas = sorted(e["area"] for e in esquinas)
        if areas[-1] < 1.2 * areas[-2]:
            continue  # ninguna marca es claramente la grande
        if areas[2] > MAX_DIFERENCIA_PEQUENAS * areas[0]:
            continue  # las tres pequeñas deben parecerse
        if areas[0] < MIN_AREA_PEQUENA * areas[-1]:
            continue  # demasiado pequeñas junto a la grande: son círculos rellenos, no marcas
        if not cv2.isContourConvex(np.float32([e["centro"] for e in esquinas])):
            continue
        arriba, derecha = _distancia(esquinas[0], esquinas[1]), _distancia(esquinas[1], esquinas[2])
        abajo, izquierda = _distancia(esquinas[3], esquinas[2]), _distancia(esquinas[0], esquinas[3])
        if min(arriba, derecha, abajo, izquierda) < 50:
            continue
        lado_relativo = math.sqrt(esquinas[0]["area"]) / ((arriba + abajo) / 2)
        if not 1 / TOLERANCIA_LADO < lado_relativo / LADO_RELATIVO < TOLERANCIA_LADO:
            continue  # la marca grande no mide lo que debe para un recuadro de ese ancho
        error = abs(math.log(((arriba + abajo) / (derecha + izquierda)) / proporcion))
        error += abs(math.log(arriba / abajo)) + abs(math.log(izquierda / derecha))  # paralelismo aproximado
        if mejor_error is None or error < mejor_error:
            mejor, mejor_error = esquinas, error
    if mejor is None or mejor_error > 0.45:
        raise HojaIlegible(
            "Las marcas de la foto no corresponden a la hoja de respuestas de este examen. Revisa que sea la hoja "
            "correcta (el número de preguntas debe coincidir) y que se vean las cuatro esquinas."
        )
    return np.float32([e["centro"] for e in mejor])


# ---------- 2 a 4. Enderezar, medir y decidir ----------

def _abrir(imagen_bytes: bytes) -> np.ndarray:
    datos = np.frombuffer(imagen_bytes, np.uint8)
    imagen = cv2.imdecode(datos, cv2.IMREAD_COLOR)  # respeta la orientación EXIF del celular
    if imagen is None:
        raise HojaIlegible("No se pudo abrir la imagen. Usa una foto JPG o PNG.")
    lado = max(imagen.shape[:2])
    if lado > 2000:
        imagen = cv2.resize(imagen, None, fx=2000 / lado, fy=2000 / lado, interpolation=cv2.INTER_AREA)
    if min(imagen.shape[:2]) < 400:
        raise HojaIlegible("La foto tiene muy poca resolución. Tómala más de cerca.")
    return imagen


def _binarizar(gris: np.ndarray) -> np.ndarray:
    """Tinta = 255. Umbral adaptativo con ventana grande: tolera sombras suaves sin vaciar las marcas."""
    bloque = (max(gris.shape) // 8) | 1
    return cv2.adaptiveThreshold(cv2.GaussianBlur(gris, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, bloque, 15)


def _relleno(binaria: np.ndarray, x_mm: float, y_mm: float) -> float:
    """Fracción oscura del interior del círculo (radio 70%: deja fuera el contorno impreso)."""
    radio = int(DIAMETRO / 2 * 0.7 * ESCALA)
    cx, cy = int(round(x_mm * ESCALA)), int(round(y_mm * ESCALA))
    mascara = np.zeros_like(binaria)
    cv2.circle(mascara, (cx, cy), radio, 255, -1)
    return cv2.mean(binaria, mask=mascara)[0] / 255


def decidir(rellenos: list[float]) -> tuple[int | None, str]:
    """(índice elegido o None, estado): 'ok', 'vacia', 'multiple' o 'dudosa'."""
    if not rellenos:
        return None, "vacia"
    orden = sorted(range(len(rellenos)), key=lambda j: -rellenos[j])
    primero = orden[0]
    segundo = rellenos[orden[1]] if len(orden) > 1 else 0.0
    if rellenos[primero] >= UMBRAL_MARCADA:
        if segundo >= UMBRAL_MARCADA:
            return None, "multiple"
        if segundo >= UMBRAL_DUDOSA and rellenos[primero] - segundo < 0.25:
            return primero, "dudosa"
        return primero, "ok"
    if rellenos[primero] >= UMBRAL_DUDOSA:
        return primero, "dudosa"
    return None, "vacia"


def _vista_de_control(gris: np.ndarray, centros: list, lectura: list[dict]) -> str:
    """La hoja enderezada con lo que se leyó, como data URL JPEG (para que el docente la revise)."""
    imagen = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    radio = int(DIAMETRO / 2 * ESCALA) + 2
    colores = {"ok": (60, 160, 40), "dudosa": (0, 160, 230), "multiple": (40, 40, 220)}
    for circulos, resultado in zip(centros, lectura):
        for j, (x, y) in enumerate(circulos):
            centro = (int(x * ESCALA), int(y * ESCALA))
            if resultado["estado"] == "multiple" and resultado["rellenos"][j] >= UMBRAL_MARCADA:
                cv2.circle(imagen, centro, radio, colores["multiple"], 3)
            elif j == resultado["indice"]:
                cv2.circle(imagen, centro, radio, colores[resultado["estado"]], 3)
    ancho = imagen.shape[1]
    if ancho > 900:
        imagen = cv2.resize(imagen, None, fx=900 / ancho, fy=900 / ancho, interpolation=cv2.INTER_AREA)
    _, jpg = cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def centros_version(diseno: str = "actual") -> list[tuple[float, float]]:
    x = DISENOS[diseno]["version_x"]
    return [(x + j * VERSION_PASO, VERSION_Y) for j in range(len(LETRAS_VERSION))]


def centros_numero() -> list[list[tuple[float, float]]]:
    """5.13: [renglón de decenas, renglón de unidades], cada uno con los círculos 0 a 9."""
    return [[(NUMERO_X + d * NUMERO_PASO, y) for d in range(10)] for y in NUMERO_Y]


def _tiene_firma(binaria: np.ndarray) -> bool:
    """¿La hoja enderezada tiene la barra de la disposición con número de lista?"""
    x0, y0, x1, y1 = FIRMA
    recorte = binaria[int((y0 + 1) * ESCALA):int((y1 - 1) * ESCALA), int((x0 + 0.5) * ESCALA):int((x1 - 0.5) * ESCALA)]
    return recorte.size > 0 and float(recorte.mean()) / 255 >= 0.6


def decidir_numero(decenas: list[float], unidades: list[float]) -> dict:
    """
    5.13: {numero (1 a 99) o None, estado}. Sin decenas rellenas se toman como 0 (el 7 se puede marcar
    solo en las unidades). estado: 'ok', 'vacia' (no lo marcó), 'multiple' o 'dudosa'.
    """
    d, estado_d = decidir(decenas)
    u, estado_u = decidir(unidades)
    if "multiple" in (estado_d, estado_u):
        return {"numero": None, "estado": "multiple"}
    if estado_u == "vacia":
        return {"numero": None, "estado": "vacia" if estado_d == "vacia" else "dudosa"}
    numero = (d or 0) * 10 + u
    if numero == 0:
        return {"numero": None, "estado": "dudosa"}
    return {"numero": numero, "estado": "ok" if estado_u == "ok" and estado_d in ("ok", "vacia") else "dudosa"}


def leer_hoja(imagen_bytes: bytes, opciones_por_pregunta: list[int], con_vista: bool = True,
              versiones: dict[str, list[int]] | None = None, version: str | None = None) -> dict:
    """
    Lee una foto de la hoja de respuestas.
    Devuelve {lectura: [{indice, estado, rellenos}], vista: data URL | None, version, version_leida}.
    Lanza HojaIlegible.

    2.6: `versiones` = {letra: opciones por pregunta de esa versión} si el examen tiene versiones impresas.
    Primero se lee la fila "Versión" y luego los círculos con la disposición de esa versión. `version`
    obliga a usar una (el docente la corrige). Sin fila marcada (hojas de antes), la A.
    """
    versiones = versiones or {"A": opciones_por_pregunta}
    if disposicion(opciones_por_pregunta) is None:
        raise HojaIlegible("Este examen tiene demasiadas preguntas u opciones para calificarse con foto.")
    imagen = _abrir(imagen_bytes)
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    binaria_foto = _binarizar(gris)

    # 5.13: primero la disposición actual; si la hoja no tiene su firma, es una impresa antes (sin número de lista)
    error = None
    for diseno in DISENOS:
        geometria = disposicion(opciones_por_pregunta, diseno)
        destino = centros_de_marcas(geometria["alto"])
        proporcion = (destino[1][0] - destino[0][0]) / (destino[3][1] - destino[0][1])
        try:
            origen = buscar_marcas(binaria_foto, proporcion)
        except HojaIlegible as e:
            error = error or e
            continue
        transformacion = cv2.getPerspectiveTransform(origen, destino * ESCALA)
        tamano = (int(ANCHO * ESCALA), int(geometria["alto"] * ESCALA))
        enderezada = cv2.warpPerspective(gris, transformacion, tamano, flags=cv2.INTER_LINEAR, borderValue=255)
        # Otsu sobre la hoja enderezada: tinta oscura contra papel; el gris claro de las letras queda como papel
        _, binaria = cv2.threshold(cv2.GaussianBlur(enderezada, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if not DISENOS[diseno]["numero"] or _tiene_firma(binaria):
            break
    else:
        raise error or HojaIlegible("No se reconoció la hoja de respuestas. Toma otra foto con las cuatro esquinas a la vista.")

    # 5.13: el número de lista (solo en las hojas que lo tienen)
    numero_lista = None
    if DISENOS[diseno]["numero"]:
        renglones = [[round(_relleno(binaria, x, y), 3) for x, y in circulos] for circulos in centros_numero()]
        numero_lista = {**decidir_numero(*renglones), "rellenos": renglones}

    # 2.6: la versión (el número de preguntas es el mismo en todas: el recuadro mide lo mismo)
    rellenos_version = [round(_relleno(binaria, x, y), 3) for x, y in centros_version(diseno)]
    indice_version, estado_version = decidir(rellenos_version)
    leida = LETRAS_VERSION[indice_version] if estado_version == "ok" else None
    elegida = version if version in versiones else leida if leida in versiones else "A"
    if elegida != "A" or "A" not in versiones:
        geometria = disposicion(versiones[elegida], diseno)
        if geometria is None:
            raise HojaIlegible("Esta versión tiene demasiadas preguntas u opciones para calificarse con foto.")

    lectura = []
    for circulos in geometria["centros"]:
        rellenos = [round(_relleno(binaria, x, y), 3) for x, y in circulos]
        indice, estado = decidir(rellenos)
        lectura.append({"indice": indice, "estado": estado, "rellenos": rellenos})
    vista = None
    if con_vista:
        centros, leidos = list(geometria["centros"]), list(lectura)
        if len(versiones) > 1:
            centros.append(centros_version(diseno))
            leidos.append({"indice": LETRAS_VERSION.index(elegida), "estado": "ok" if leida == elegida else "dudosa", "rellenos": rellenos_version})
        if numero_lista is not None:
            for circulos, renglon in zip(centros_numero(), numero_lista["rellenos"]):
                indice, estado = decidir(renglon)
                centros.append(circulos)
                leidos.append({"indice": indice, "estado": estado, "rellenos": renglon})
        vista = _vista_de_control(enderezada, centros, leidos)
    return {"lectura": lectura, "vista": vista, "version": elegida, "version_leida": leida,
            "numero_lista": numero_lista, "diseno": diseno}
