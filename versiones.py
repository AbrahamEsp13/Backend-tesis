"""2.6 Versiones del examen por estudiante: preguntas y opciones en otro orden en cada intento y,
si el docente lo activa, preguntas equivalentes (al final del módulo).

- El docente lo activa en la configuración del examen (`barajar_preguntas`, `barajar_opciones`).
- El orden se decide en el servidor al iniciar y se guarda en el InicioIntento (si recarga la página,
  ve el mismo) y luego en el Intento (la revisión lo muestra igual que lo vio).
  orden = {"preguntas": [índices originales en el orden mostrado],
           "opciones": {"<índice original>": [posiciones originales de las opciones en el orden mostrado]}}
- Todo lo demás (calificación por id de opción, estadísticas, reportes, práctica) sigue usando el índice
  original: cada pregunta que recibe el estudiante lleva su `indice_original` y el navegador entrega con él.
- Si el docente edita el examen después de iniciar, `normalizar_orden` descarta lo que ya no aplica.
- 5.7: un orden con `parcial: true` es una selección (examen impreso con algunas preguntas): sus
  `preguntas` son las únicas que recibió el alumno, y `normalizar_orden` no le agrega las demás.
  `presentadas` da esos índices; la calificación y la práctica ignoran el resto.
"""
import hashlib
import json
import random

from calificacion import OPCION_MULTIPLE, RESPUESTA_CORTA, ocultar_respuestas, tipo_de


def generar_orden(preguntas: list, barajar_preguntas: bool, barajar_opciones: bool, rng: random.Random | None = None,
                  equivalentes: bool = False) -> dict | None:
    """Un orden nuevo, o None si el examen no baraja nada ni usa preguntas equivalentes."""
    versiones = elegir_versiones(preguntas, rng) if equivalentes else {}
    if not (barajar_preguntas or barajar_opciones or versiones):
        return None
    rng = rng or random.SystemRandom()
    indices = list(range(len(preguntas)))
    if barajar_preguntas:
        rng.shuffle(indices)
    opciones = {}
    if barajar_opciones:
        for i, pregunta in enumerate(preguntas):
            if tipo_de(pregunta) != OPCION_MULTIPLE:
                continue  # 4.2: "Verdadero / Falso" no se baraja; las cortas no tienen opciones
            posiciones = list(range(len(pregunta.get("opciones") or [])))
            rng.shuffle(posiciones)
            opciones[str(i)] = posiciones
    # Ids por posición original: si el docente reordena o borra preguntas, el orden se puede reacomodar
    orden = {"preguntas": indices, "opciones": opciones, "ids": [p.get("id") for p in preguntas]}
    if versiones:
        orden["versiones"] = versiones  # preguntas equivalentes que le tocaron (ver abajo)
    return orden


def _reacomodar_por_ids(orden: dict, preguntas: list) -> dict:
    """Traduce las posiciones guardadas a las actuales usando los ids de pregunta (si el orden los tiene)."""
    ids = orden.get("ids")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return orden  # orden antiguo o generado antes de que las preguntas tuvieran id
    actuales = {p.get("id"): i for i, p in enumerate(preguntas) if p.get("id")}
    nueva = {}
    for i, id_pregunta in enumerate(ids):
        if id_pregunta in actuales:
            nueva[i] = actuales[id_pregunta]
    return {
        "preguntas": [nueva[i] for i in orden.get("preguntas") or [] if isinstance(i, int) and i in nueva],
        "opciones": {str(nueva[int(k)]): v for k, v in (orden.get("opciones") or {}).items()
                     if str(k).isdigit() and int(k) in nueva},
    }


def normalizar_orden(orden: dict | None, preguntas: list) -> dict:
    """
    Un orden válido para las preguntas actuales: quita índices que ya no existen, agrega al final las
    preguntas nuevas (salvo en una selección, 5.7) y usa el orden original de las opciones si su número cambió.
    """
    n = len(preguntas)
    parcial = bool((orden or {}).get("parcial"))
    orden = _reacomodar_por_ids(orden or {}, preguntas)
    vistos, indices = set(), []
    for i in (orden or {}).get("preguntas") or []:
        if isinstance(i, int) and 0 <= i < n and i not in vistos:
            vistos.add(i)
            indices.append(i)
    if not parcial:
        indices += [i for i in range(n) if i not in vistos]
    opciones = {}
    for clave, posiciones in ((orden or {}).get("opciones") or {}).items():
        if not str(clave).isdigit() or int(clave) >= n:
            continue
        total = len(preguntas[int(clave)].get("opciones") or [])
        if isinstance(posiciones, list) and sorted(posiciones) == list(range(total)):
            opciones[str(clave)] = posiciones
    resultado = {"preguntas": indices, "opciones": opciones}
    if parcial:
        resultado["parcial"] = True
    return resultado


def presentadas(orden: dict | None, preguntas: list) -> set[int] | None:
    """5.7: índices actuales de las preguntas que recibió el alumno si fue una selección; None = todas."""
    if not (orden or {}).get("parcial"):
        return None
    return set(normalizar_orden(orden, preguntas)["preguntas"])


def preguntas_en_orden(preguntas: list, orden: dict | None, con_clave: bool = False) -> list:
    """
    La copia del examen que ve el estudiante en este intento: sin la clave, en el orden del intento,
    cada pregunta con su `indice_original` y, si se barajaron, las opciones (y sus ids) reordenadas con
    `opciones_barajadas: true` (la interfaz oculta entonces la letra "a) ..." que puso la IA).
    con_clave=True: para el docente (versiones impresas): conserva la clave y solo quita las variantes.
    """
    efectivas = preguntas_efectivas(preguntas, orden)  # con sus versiones equivalentes
    if con_clave:
        sin_clave = [{k: v for k, v in p.items() if k != "variantes"} for p in efectivas]
    else:
        sin_clave = ocultar_respuestas(efectivas)
    orden = normalizar_orden(orden, preguntas)
    resultado = []
    for i in orden["preguntas"]:
        pregunta = {**sin_clave[i], "indice_original": i}
        posiciones = orden["opciones"].get(str(i))
        if posiciones:
            pregunta["opciones"] = [pregunta["opciones"][j] for j in posiciones]
            if isinstance(pregunta.get("ids_opciones"), list) and len(pregunta["ids_opciones"]) == len(posiciones):
                pregunta["ids_opciones"] = [pregunta["ids_opciones"][j] for j in posiciones]
            pregunta["opciones_barajadas"] = True
        resultado.append(pregunta)
    return resultado


# ---------- Preguntas equivalentes (2.6) ----------
#
# Cada pregunta puede guardar en `variantes` una versión equivalente (mismo concepto y mismo fragmento,
# otra redacción y otros datos), generada por la IA (variantes.py). Si el examen tiene activadas las
# preguntas equivalentes, al iniciar cada intento se elige al azar, por pregunta, la original o la
# equivalente; la elección va en el orden del intento: orden["versiones"] = {id de pregunta: id de variante}.
#
# Las opciones de la variante REUTILIZAN los ids de las opciones originales según su papel: la correcta
# lleva el `id_correcta` y los distractores, los ids de los distractores originales en orden. Así el
# intento guarda los mismos ids que con la original: la calificación por id (4.6), las estadísticas, los
# reportes y el análisis de distractores no cambian (cuentan "la opción correcta" y "el distractor N").
#
# Una variante guarda la huella de la pregunta de la que salió (`base`): si el docente edita la
# pregunta (texto, opciones o clave), la variante queda desactualizada y ya no se usa.
PREFIJO_VARIANTE = "va_"


def huella(pregunta: dict) -> str:
    datos = [tipo_de(pregunta), pregunta.get("pregunta"), pregunta.get("opciones") or [], pregunta.get("respuesta_correcta")]
    return hashlib.sha1(json.dumps(datos, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]


def variante_valida(pregunta: dict, variante) -> bool:
    if not isinstance(variante, dict) or variante.get("base") != huella(pregunta) or not variante.get("pregunta"):
        return False
    if tipo_de(pregunta) == RESPUESTA_CORTA:
        return bool(variante.get("respuesta_correcta"))
    opciones, ids = variante.get("opciones") or [], pregunta.get("ids_opciones") or []
    correcta = variante.get("correcta")
    return (len(opciones) == len(pregunta.get("opciones") or []) == len(ids) and isinstance(correcta, int)
            and 0 <= correcta < len(opciones) and pregunta.get("id_correcta") in ids)


def variantes_validas(pregunta: dict) -> list[dict]:
    return [v for v in pregunta.get("variantes") or [] if variante_valida(pregunta, v)]


def aplicar_variante(pregunta: dict, variante: dict) -> dict:
    """La pregunta tal como la ve quien recibió la variante (con los ids de opción originales por papel)."""
    efectiva = {k: v for k, v in pregunta.items() if k != "variantes"}
    efectiva.update({
        "pregunta": variante["pregunta"],
        "justificacion_pedagogica": variante.get("justificacion_pedagogica") or pregunta.get("justificacion_pedagogica"),
        "version_equivalente": True,
        "variante_id": variante.get("id"),
    })
    if variante.get("fuente"):
        efectiva["fuente"] = variante["fuente"]
    if tipo_de(pregunta) == RESPUESTA_CORTA:
        efectiva["respuesta_correcta"] = variante["respuesta_correcta"]
        return efectiva
    ids = pregunta["ids_opciones"]
    distractores = iter(i for i in ids if i != pregunta["id_correcta"])
    opciones = list(variante["opciones"])
    efectiva["opciones"] = opciones
    efectiva["ids_opciones"] = [pregunta["id_correcta"] if j == variante["correcta"] else next(distractores) for j in range(len(opciones))]
    efectiva["respuesta_correcta"] = opciones[variante["correcta"]]
    return efectiva


def elegir_versiones(preguntas: list, rng: random.Random | None = None) -> dict:
    """{id de pregunta: id de variante} para las preguntas en que tocó la versión equivalente."""
    rng = rng or random.SystemRandom()
    elegidas = {}
    for pregunta in preguntas:
        candidatas = variantes_validas(pregunta)
        if pregunta.get("id") and candidatas:
            opcion = rng.choice([None] + candidatas)  # la original también es una de las versiones
            if opcion is not None:
                elegidas[pregunta["id"]] = opcion["id"]
    return elegidas


def preguntas_efectivas(preguntas: list, orden: dict | None) -> list:
    """
    Las preguntas del intento con las versiones que le tocaron (en las posiciones originales). Una variante
    que ya no existe o quedó desactualizada se reemplaza por la original. Sin versiones: las mismas preguntas.
    """
    versiones = (orden or {}).get("versiones") or {}
    if not versiones:
        return preguntas or []
    resultado = []
    for pregunta in preguntas or []:
        id_variante = versiones.get(pregunta.get("id")) if isinstance(pregunta, dict) else None
        variante = next((v for v in variantes_validas(pregunta) if v.get("id") == id_variante), None) if id_variante else None
        resultado.append(aplicar_variante(pregunta, variante) if variante else pregunta)
    return resultado


# ---------- Versiones impresas (2.6, versiones_impresas.py) ----------
LETRAS_IMPRESAS = "ABCD"


def todas_las_variantes(preguntas: list) -> dict:
    """{id de pregunta: id de variante} con la versión equivalente de cada pregunta que la tenga."""
    return {p["id"]: variantes_validas(p)[0]["id"] for p in preguntas if p.get("id") and variantes_validas(p)}


def orden_de_seleccion(preguntas: list, seleccion: list[int] | None) -> dict | None:
    """5.7: la versión A de una selección (esas preguntas en ese orden, sin barajar). None = el examen completo."""
    if seleccion is None:
        return None
    return {"preguntas": list(seleccion), "opciones": {}, "ids": [p.get("id") for p in preguntas], "parcial": True}


def generar_versiones_impresas(preguntas: list, cantidad: int, barajar_preguntas: bool, barajar_opciones: bool,
                               equivalentes: bool, rng: random.Random | None = None, seleccion: list[int] | None = None) -> dict:
    """
    {letra: orden} de las versiones B, C, D... (A es el examen original, o la selección). Con preguntas
    equivalentes, la B lleva todas las equivalentes (la más distinta de la A) y las demás, una mezcla al azar.
    5.7: con `seleccion` (índices originales en el orden impreso) cada versión baraja solo esas preguntas.
    """
    rng = rng or random.SystemRandom()
    elegibles = list(seleccion) if seleccion is not None else list(range(len(preguntas)))
    subconjunto = [preguntas[i] for i in elegibles]
    ids = [p.get("id") for p in preguntas]
    ordenes = {}
    for n, letra in enumerate(LETRAS_IMPRESAS[1:cantidad]):
        # El orden se genera sobre las preguntas elegidas y se traduce a sus índices originales
        propio = generar_orden(subconjunto, barajar_preguntas, barajar_opciones, rng)
        orden = {
            "preguntas": [elegibles[j] for j in propio["preguntas"]] if propio else list(elegibles),
            "opciones": {str(elegibles[int(k)]): v for k, v in (propio or {}).get("opciones", {}).items()},
            "ids": ids,
        }
        if seleccion is not None:
            orden["parcial"] = True
        elegidas = (todas_las_variantes(subconjunto) if n == 0 else elegir_versiones(subconjunto, rng)) if equivalentes else {}
        if elegidas:
            orden["versiones"] = elegidas
        ordenes[letra] = orden
    return ordenes
