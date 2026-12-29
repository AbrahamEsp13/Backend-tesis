"""Exporta los datos del estudio 2 de la tesis (efecto en el aprendizaje) con identificadores anónimos.

Uso (con la DATABASE_URL del .env):
    python exportar_estudio2.py ../estudio2.json ../analisis/datos_reales --clave ../clave_estudio2.csv

El primer archivo dice qué grupos y exámenes son del estudio:
    {
      "clases": {"ABC234": "experimental", "XYZ789": "control"},
      "semanas": {
        "1": {"experimental": 20, "control": 21},
        "2": {"experimental": 22, "control": 23},
        "3": {"experimental": 24, "control": 25},
        "4": {"experimental": 26, "control": 27}
      },
      "preprueba": [30], "posprueba": [31], "retencion": [32],
      "corte": "2027-03-01",
      "excluir": [45]
    }
- clases: el código de acceso de cada clase y su condición. semanas: el examen de cada condición (el número de su
  dirección, /app/resultados/20). El de control debe ser una copia del experimental ("Clonar"). Pueden ir solo las
  semanas ya aplicadas.
- Opcionales: preprueba, posprueba y retencion (si se calificaron en QuizAI), corte (día de la posprueba: desde ese
  día ya no cuentan entregas semanales, prácticas ni reportes) y excluir (usuario_id de quien no dio su
  consentimiento o de cuentas de prueba; está en la clave).

Escribe s2_preguntas_semanales.csv, s2_respuestas_semanales.csv y s2_estudiantes.csv. Se puede repetir: conserva
edad, sexo, promedio y lo demás que se llenó a mano, y guarda la versión anterior en respaldo/. Las letras A a D son
las del examen original aunque las opciones se hayan barajado. De varios intentos cuenta el primero.

--clave guarda qué estudiante es cada identificador (con su nombre). No la comparta ni la ponga con los datos; sin
ella no se pueden actualizar. No modifica respuestas ni exámenes de la base.
"""
import argparse
import csv
import datetime
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

from avisos_correo import zona_horaria
from comunidad import normalizar
from database import (Clase, ClaseEstudiante, Cuestionario, InicioIntento, Intento, Practica, Reporte, SessionLocal,
                      Usuario)
from calificacion import es_respuesta_corta

CONDICIONES = ("experimental", "control")
PRUEBAS = ("preprueba", "posprueba", "retencion")
LETRAS = "ABCD"
PREGUNTAS, RESPUESTAS, ESTUDIANTES = "s2_preguntas_semanales.csv", "s2_respuestas_semanales.csv", "s2_estudiantes.csv"
COLUMNAS = {
    PREGUNTAS: ["pregunta_id", "semana", "complejidad", "opcion_correcta"],
    RESPUESTAS: ["estudiante_id", "pregunta_id", "opcion_elegida", "correcta", "seguridad"],
    ESTUDIANTES: ["estudiante_id", "grupo_escolar", "grupo", "edad", "sexo", "promedio_previo", "usa_ia_semanal",
                  "semanales_completadas", "practicas_terminadas", "aciertos_practica", *PRUEBAS, "preguntas_reportadas"],
}
A_MANO = ("edad", "sexo", "promedio_previo", "usa_ia_semanal", *PRUEBAS)
COLUMNAS_CLAVE = ["estudiante_id", "usuario_id", "clase_id", "clase", "nombre"]


class ErrorExportacion(Exception):
    """Algo impide exportar: se avisa y no se escribe ningún archivo."""


# ---------- Archivos ----------

def leer_csv(ruta: Path, columnas: list[str]) -> list[dict]:
    if not ruta.exists():
        return []
    try:
        with open(ruta, encoding="utf-8-sig", newline="") as archivo:
            lector = csv.DictReader(archivo)
            filas = list(lector)
    except UnicodeDecodeError:
        raise ErrorExportacion(f"{ruta} no está en UTF-8. En Excel: Guardar como > CSV UTF-8 (delimitado por comas).")
    if set(columnas) - set(lector.fieldnames or []):
        raise ErrorExportacion(f"{ruta} no tiene las columnas esperadas o no está separado por comas.")
    if any(None in f or None in f.values() for f in filas):
        raise ErrorExportacion(f"{ruta} tiene filas con más o menos columnas que los títulos (¿una coma decimal?).")
    return [f for f in filas if any(v.strip() for v in f.values())]


def escribir_csvs(archivos: dict[Path, tuple[list[str], list[dict]]], respaldo: Path | None = None):
    """Todos o ninguno: primero a temporales. Con `respaldo`, lo que cambia se copia antes a esa carpeta."""
    temporales = {}
    try:
        for ruta, (columnas, filas) in archivos.items():
            temporal = ruta.with_name(ruta.name + ".tmp")
            temporales[ruta] = temporal
            with open(temporal, "w", newline="", encoding="utf-8-sig") as archivo:
                escritor = csv.DictWriter(archivo, columnas)
                escritor.writeheader()
                escritor.writerows(filas)
        for ruta in archivos:  # en Windows, un archivo abierto en Excel no se puede reemplazar
            if ruta.exists():
                with open(ruta, "r+b"):
                    pass
        marca = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        for ruta, temporal in temporales.items():
            if respaldo and ruta.exists() and ruta.parent == respaldo.parent and ruta.read_bytes() != temporal.read_bytes():
                respaldo.mkdir(exist_ok=True)
                (respaldo / f"{ruta.stem}_{marca}.csv").write_bytes(ruta.read_bytes())
            os.replace(temporal, ruta)
    except PermissionError as error:
        raise ErrorExportacion(f"no se pudo escribir {error.filename}: ciérrelo si está abierto en Excel y repita.")
    finally:
        for temporal in temporales.values():
            temporal.unlink(missing_ok=True)


# ---------- Configuración ----------

def _es_id(valor) -> bool:
    return isinstance(valor, int) and not isinstance(valor, bool)


def leer_configuracion(ruta: Path) -> dict:
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ErrorExportacion(f"no existe {ruta}.")
    except ValueError as error:
        raise ErrorExportacion(f"{ruta} no es un JSON válido: {error}")
    if not isinstance(datos, dict):
        raise ErrorExportacion(f"{ruta} debe tener la forma del ejemplo (python exportar_estudio2.py --help).")
    sobran = set(datos) - {"clases", "semanas", *PRUEBAS, "corte", "excluir"}
    if sobran:
        raise ErrorExportacion(f"claves desconocidas en {ruta}: {', '.join(sorted(sobran))}.")
    clases, semanas = datos.get("clases"), datos.get("semanas")
    if not isinstance(clases, dict) or not clases or any(c not in CONDICIONES for c in clases.values()):
        raise ErrorExportacion('"clases" debe dar "experimental" o "control" a cada código de clase.')
    if not isinstance(semanas, dict) or not semanas or set(semanas) - set("1234"):
        raise ErrorExportacion('"semanas" debe tener las semanas "1" a "4".')
    for semana, examenes in semanas.items():
        if not isinstance(examenes, dict) or set(examenes) != set(CONDICIONES) or not all(map(_es_id, examenes.values())):
            raise ErrorExportacion(f"la semana {semana} necesita el número del examen experimental y el del control.")
    for campo in (*PRUEBAS, "excluir"):
        lista = datos.setdefault(campo, [])
        if not isinstance(lista, list) or not all(map(_es_id, lista)):
            raise ErrorExportacion(f'"{campo}" debe ser una lista de números, por ejemplo [30].')
    usados = [e for examenes in semanas.values() for e in set(examenes.values())] + [e for p in PRUEBAS for e in set(datos[p])]
    repetidos = [str(e) for e, veces in Counter(usados).items() if veces > 1]
    if repetidos:
        raise ErrorExportacion(f"exámenes usados en más de una semana o prueba: {', '.join(repetidos)}.")
    corte = None
    if datos.get("corte"):
        try:
            dia = datetime.date.fromisoformat(datos["corte"])
        except (TypeError, ValueError):
            raise ErrorExportacion('"corte" debe ser una fecha como "2027-03-01".')
        # El inicio de ese día en la escuela, en UTC sin zona (como se guardan las fechas)
        corte = datetime.datetime.combine(dia, datetime.time(), zona_horaria()).astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return {**datos, "corte": corte}


# ---------- Preguntas ----------

def nivel_de(pregunta: dict, cuestionario: Cuestionario, db) -> str | None:
    """El nivel con que se generó: el del examen de donde salió, si viene del banco; si no, el de su examen."""
    vistos = set()
    while isinstance(pregunta.get("banco_de"), dict):
        origen = pregunta["banco_de"]
        paso = (origen.get("cuestionario_id"), origen.get("pregunta_id"))
        anterior = db.get(Cuestionario, paso[0]) if paso[0] and paso not in vistos else None
        if anterior is None:
            break
        vistos.add(paso)
        cuestionario = anterior
        pregunta = next((p for p in anterior.preguntas_json or [] if p.get("id") == paso[1]), {})
    return cuestionario.complejidad


def preguntas_de_semana(semana: str, examenes: dict[str, Cuestionario], db, avisos: list) -> tuple[list[dict], dict]:
    """
    Las filas de la semana y, por examen, cómo leer sus respuestas: { id de examen: [(pregunta_id, {opción: letra})] },
    donde la opción es su id o su texto. Las letras son las del examen experimental, también para el de control.
    """
    referencia, copia = examenes["experimental"], examenes["control"]
    filas, lectura = [], {referencia.id: [], copia.id: [None] * len(copia.preguntas_json or [])}
    if len(referencia.preguntas_json or []) != len(copia.preguntas_json or []):
        raise ErrorExportacion(f"semana {semana}: los exámenes {referencia.id} y {copia.id} no tienen el mismo número de preguntas.")
    for i, p in enumerate(referencia.preguntas_json or []):
        lugar = f"semana {semana}, pregunta {i + 1} del examen {referencia.id}"
        opciones = p.get("opciones") or []
        if es_respuesta_corta(p) or not 2 <= len(opciones) <= len(LETRAS) or p.get("respuesta_correcta") not in opciones:
            raise ErrorExportacion(f"{lugar}: debe ser de opción múltiple, con 2 a 4 opciones y su respuesta correcta.")
        if len(set(opciones)) != len(opciones):
            raise ErrorExportacion(f"{lugar}: tiene opciones repetidas.")
        pregunta_id = f"S{semana}-{i + 1}"
        nivel = nivel_de(p, referencia, db)
        filas.append({"pregunta_id": pregunta_id, "semana": semana, "complejidad": nivel or "",
                      "opcion_correcta": LETRAS[opciones.index(p["respuesta_correcta"])]})
        lectura[referencia.id].append((pregunta_id, _letras(p, opciones)))
        if copia.id == referencia.id:
            continue

        # La misma pregunta en la copia: por id (al clonar se conserva) o por su texto
        otras = copia.preguntas_json
        j = next((k for k, o in enumerate(otras) if p.get("id") and o.get("id") == p["id"]), None)
        if j is None:
            j = next((k for k, o in enumerate(otras) if normalizar(o.get("pregunta")) == normalizar(p.get("pregunta"))), None)
        if j is None or lectura[copia.id][j] is not None:
            raise ErrorExportacion(f"{lugar}: no está en el examen de control ({copia.id}).")
        otra = otras[j]
        if sorted(otra.get("opciones") or []) != sorted(opciones) or otra.get("respuesta_correcta") != p["respuesta_correcta"]:
            raise ErrorExportacion(f"{lugar}: sus opciones o su clave son distintas en el examen de control ({copia.id}).")
        if otra.get("pregunta") != p.get("pregunta"):
            avisos.append(f"{lugar}: su texto es distinto en el examen de control ({copia.id}).")
        lectura[copia.id][j] = (pregunta_id, _letras(otra, opciones))
    return filas, lectura


def _letras(pregunta: dict, opciones: list[str]) -> dict[str, str]:
    letras = {texto: LETRAS[k] for k, texto in enumerate(opciones)}
    for id_opcion, texto in zip(pregunta.get("ids_opciones") or [], pregunta["opciones"]):
        letras[id_opcion] = letras[texto]
    return letras


def elegidas(intento: Intento, lectura: list[tuple[str, dict]]) -> dict[str, tuple[str, str]]:
    """
    { pregunta_id: (letra, seguridad) } de lo que contestó. El id de la opción dice de qué pregunta es, aunque el
    examen se haya reordenado después; en intentos antiguos (texto en vez de id) lo dice la posición.
    """
    por_id = {opcion: (pregunta_id, letra) for pregunta_id, letras in lectura for opcion, letra in letras.items()
              if opcion.startswith("op_")}
    resultado = {}
    for clave, valor in (intento.respuestas or {}).items():
        if valor in por_id:
            pregunta_id, letra = por_id[valor]
        elif str(clave).isdigit() and int(clave) < len(lectura) and valor in lectura[int(clave)][1]:
            pregunta_id, letra = lectura[int(clave)][0], lectura[int(clave)][1][valor]
        else:
            continue
        seguro = (intento.seguridad or {}).get(clave)
        resultado[pregunta_id] = (letra, "" if seguro is None else "seguro" if seguro else "adivinando")
    return resultado


# ---------- Estudiantes ----------

def actualizar_clave(clave: list[dict], clases: list[Clase], excluidos: set[int], db, avisos: list) -> list[dict]:
    """
    La clave con los estudiantes nuevos. Quien ya estaba conserva su identificador y su clase aunque haya salido
    de ella (los abandonos también se reportan). Los números de los nuevos se reparten al azar.
    """
    nombres = {c.id: c.nombre for c in clases}
    inscritos: dict[int, list[int]] = {}
    for m in db.query(ClaseEstudiante).filter(ClaseEstudiante.clase_id.in_(nombres)).order_by(ClaseEstudiante.id):
        inscritos.setdefault(m.estudiante_id, []).append(m.clase_id)
    registrados = {}
    for fila in clave:
        if not fila["usuario_id"].isdigit() or not fila["clase_id"].isdigit() or int(fila["usuario_id"]) in registrados:
            raise ErrorExportacion("la clave tiene filas dañadas o repetidas.")
        registrados[int(fila["usuario_id"])] = fila
    if len({f["estudiante_id"] for f in clave}) != len(clave):
        raise ErrorExportacion("la clave tiene identificadores repetidos.")
    for usuario_id, ids in inscritos.items():
        fila = registrados.get(usuario_id)
        if usuario_id in excluidos:
            continue
        if fila and int(fila["clase_id"]) not in ids:
            avisos.append(f"{fila['estudiante_id']} cambió de clase: se conserva la primera ({fila['clase']}).")
        elif not fila and len(ids) > 1:
            raise ErrorExportacion(f"el usuario {usuario_id} está en {len(ids)} clases del estudio: déjelo solo en la suya o exclúyalo.")
    nuevos = [u for u in inscritos if u not in registrados and u not in excluidos]
    random.SystemRandom().shuffle(nuevos)
    usuarios = {u.id: u.nombre for u in db.query(Usuario).filter(Usuario.id.in_(nuevos))} if nuevos else {}
    ultimo = max((int(f["estudiante_id"][1:]) for f in clave if f["estudiante_id"][1:].isdigit()), default=0)
    agregados = [{"estudiante_id": f"E{ultimo + n:03d}", "usuario_id": str(u), "clase_id": str(inscritos[u][0]),
                  "clase": nombres[inscritos[u][0]], "nombre": usuarios.get(u, "")} for n, u in enumerate(nuevos, 1)]
    return clave + agregados


def intento_que_cuenta(intentos: list[Intento]) -> Intento | None:
    """El primero; en papel, el último (volver a registrar una hoja es corregir su lectura)."""
    if not intentos:
        return None
    ordenados = sorted(intentos, key=lambda i: (i.fecha, i.id))
    en_papel = [i for i in ordenados if i.en_papel]
    return en_papel[-1] if en_papel else ordenados[0]


def exportar(config: dict, clave: list[dict], previas: list[dict], db) -> tuple[dict, list[dict], list[str]]:
    """({archivo: filas}, clave actualizada, avisos). Solo lee la base."""
    avisos: list[str] = []
    clases = []
    for codigo in config["clases"]:
        clase = db.query(Clase).filter(Clase.codigo == codigo.strip().upper()).first()
        if clase is None:
            raise ErrorExportacion(f"no existe una clase con el código {codigo}.")
        clases.append(clase)
    condicion = {c.id: cond for c, cond in zip(clases, config["clases"].values())}
    grupo_escolar = {c.id: f"G{n}" for n, c in enumerate(clases, 1)}
    if len(condicion) != len(clases):
        raise ErrorExportacion("hay una clase repetida.")

    semanas = config["semanas"]
    ids_semanales = {e for examenes in semanas.values() for e in examenes.values()}
    ids_examenes = ids_semanales | {e for p in PRUEBAS for e in config[p]}
    examenes = {c.id: c for c in db.query(Cuestionario).filter(Cuestionario.id.in_(ids_examenes))}
    if ids_examenes - set(examenes):
        raise ErrorExportacion(f"no existen los exámenes {', '.join(map(str, sorted(ids_examenes - set(examenes))))}.")

    filas_preguntas, lecturas = [], {}
    for semana in sorted(semanas):
        par = {c: examenes[semanas[semana][c]] for c in CONDICIONES}
        filas, lectura = preguntas_de_semana(semana, par, db, avisos)
        filas_preguntas += filas
        lecturas.update(lectura)
        if par["experimental"].id == par["control"].id:
            avisos.append(f"semana {semana}: los dos grupos usan el mismo examen, así que ven lo mismo al entregar.")
        elif (par["experimental"].mostrar_respuestas or "al_entregar") != "al_entregar":
            avisos.append(f"semana {semana}: el examen experimental ({par['experimental'].id}) no muestra las respuestas al entregar.")
    correctas = {f["pregunta_id"]: f["opcion_correcta"] for f in filas_preguntas}

    excluidos = set(config["excluir"])
    clave = actualizar_clave(clave, clases, excluidos, db, avisos)
    ajenas = {f["estudiante_id"] for f in previas} - {f["estudiante_id"] for f in clave}
    if ajenas:
        raise ErrorExportacion(f"{ESTUDIANTES} tiene estudiantes que no están en la clave ({', '.join(sorted(ajenas)[:10])}): "
                               "use la misma --clave de la exportación anterior.")
    existentes = {u for (u,) in db.query(Usuario.id).filter(Usuario.id.in_([int(f["usuario_id"]) for f in clave]))}
    participantes = []
    for fila in clave:
        usuario_id = int(fila["usuario_id"])
        if int(fila["clase_id"]) not in condicion:
            raise ErrorExportacion(f"{fila['estudiante_id']} es de la clase {fila['clase']}, que no está en la configuración.")
        if usuario_id in excluidos:
            continue
        if usuario_id not in existentes:
            avisos.append(f"{fila['estudiante_id']} borró su cuenta: no se incluye.")
            continue
        participantes.append((fila["estudiante_id"], usuario_id, int(fila["clase_id"])))
    if not participantes:
        raise ErrorExportacion("las clases no tienen estudiantes que exportar.")

    def agrupar(modelo, ids, *filtros):
        grupos: dict[tuple[int, int], list] = {}
        for x in db.query(modelo).filter(modelo.cuestionario_id.in_(ids), *filtros):
            grupos.setdefault((x.estudiante_id, x.cuestionario_id), []).append(x)
        return grupos

    corte = config["corte"]
    antes = (lambda columna: [columna < corte]) if corte else (lambda columna: [])
    intentos = agrupar(Intento, ids_semanales, *antes(Intento.fecha))
    practicas = agrupar(Practica, ids_semanales, Practica.fecha_terminada.isnot(None), *antes(Practica.fecha_terminada))
    reportes = agrupar(Reporte, ids_semanales, *antes(Reporte.fecha))
    inicios = agrupar(InicioIntento, ids_semanales, InicioIntento.entregado == False)  # noqa: E712
    pruebas = agrupar(Intento, ids_examenes - ids_semanales)

    a_mano = {f["estudiante_id"]: f for f in previas}
    filas_respuestas, filas_estudiantes = [], []
    for estudiante_id, usuario_id, clase_id in sorted(participantes):
        cond = condicion[clase_id]
        completadas, hechas, aciertos, total, reportadas = 0, 0, 0, 0, 0
        for semana in sorted(semanas):
            examen_id = semanas[semana][cond]
            for otro in set(semanas[semana].values()) - {examen_id}:
                if (usuario_id, otro) in intentos:
                    avisos.append(f"{estudiante_id} ({cond}) entregó en la semana {semana} el examen de la otra condición ({otro}): no se cuenta.")
            mios = (usuario_id, examen_id)
            for practica in practicas.get(mios, []):
                hechas += 1
                aciertos += practica.aciertos or 0
                total += len(practica.preguntas_json or [])
            reportadas += len(reportes.get(mios, []))
            intento = intento_que_cuenta(intentos.get(mios, []))
            if intento is None:
                if any(i.borrador_respuestas for i in inicios.get(mios, [])):
                    avisos.append(f"{estudiante_id} dejó sin entregar el examen {examen_id} con respuestas guardadas. Si ya venció, "
                                  "abra sus Resultados en QuizAI (se entrega solo) y repita.")
                continue
            completadas += 1
            if intento.ajustes:
                avisos.append(f"{estudiante_id}, semana {semana}: tiene una revisión aceptada; 'correcta' sigue la clave del examen.")
            contestadas = elegidas(intento, lecturas[examen_id])
            for pregunta_id in [f["pregunta_id"] for f in filas_preguntas if f["semana"] == semana]:
                letra, seguridad = contestadas.get(pregunta_id, ("", ""))
                filas_respuestas.append({"estudiante_id": estudiante_id, "pregunta_id": pregunta_id, "opcion_elegida": letra,
                                         "correcta": int(letra == correctas[pregunta_id]), "seguridad": seguridad})
        anterior = a_mano.get(estudiante_id, {})
        fila = {
            **{c: (anterior.get(c) or "").strip() for c in A_MANO},
            "estudiante_id": estudiante_id, "grupo_escolar": grupo_escolar[clase_id], "grupo": cond,
            "semanales_completadas": completadas, "practicas_terminadas": hechas,
            "aciertos_practica": round(aciertos / total * 100, 1) if total else "", "preguntas_reportadas": reportadas,
        }
        for prueba in PRUEBAS:
            suyos = [i for e in config[prueba] for i in pruebas.get((usuario_id, e), [])]
            intento = intento_que_cuenta(suyos)
            if intento is None or not intento.puntos_totales:
                continue
            if len(suyos) > 1:
                avisos.append(f"{estudiante_id}: tiene {len(suyos)} intentos de {prueba}; se usó el {'último en papel' if intento.en_papel else 'primero'}.")
            puntaje = str(round(intento.puntos_obtenidos / intento.puntos_totales * 100, 1))
            if fila[prueba] and fila[prueba] not in (puntaje, puntaje.removesuffix(".0")):
                avisos.append(f"{estudiante_id}: {prueba} decía {fila[prueba]} y en QuizAI es {puntaje}; quedó el de QuizAI.")
            fila[prueba] = puntaje
        filas_estudiantes.append(fila)
    return {PREGUNTAS: filas_preguntas, RESPUESTAS: filas_respuestas, ESTUDIANTES: filas_estudiantes}, clave, avisos


def conservar_niveles(filas: list[dict], previas: list[dict]):
    """El nivel que se llenó a mano, solo donde la base no lo sabe (y si ya se había exportado esa pregunta)."""
    niveles = {f["pregunta_id"]: f["complejidad"].strip() for f in previas if f["opcion_correcta"].strip()}
    for fila in filas:
        fila["complejidad"] = fila["complejidad"] or niveles.get(fila["pregunta_id"], "")


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configuracion", type=Path, help="JSON con las clases y los exámenes del estudio")
    parser.add_argument("carpeta", type=Path, help="donde están los CSV, por ejemplo ../analisis/datos_reales")
    parser.add_argument("--clave", type=Path, required=True, help="CSV privado: qué estudiante es cada identificador")
    args = parser.parse_args(argumentos)
    carpeta = args.carpeta.resolve()
    clave_ruta = args.clave.resolve()
    if not carpeta.is_dir():
        parser.error(f"no existe la carpeta {args.carpeta}")
    if clave_ruta.is_relative_to(carpeta):
        parser.error("la clave tiene nombres: guárdela fuera de la carpeta de los datos")
    if not clave_ruta.parent.is_dir():
        parser.error(f"no existe la carpeta {clave_ruta.parent}")
    sesion = SessionLocal()
    try:
        config = leer_configuracion(args.configuracion)
        previas = leer_csv(carpeta / ESTUDIANTES, COLUMNAS[ESTUDIANTES])
        preguntas_previas = leer_csv(carpeta / PREGUNTAS, COLUMNAS[PREGUNTAS])
        tablas, clave, avisos = exportar(config, leer_csv(clave_ruta, COLUMNAS_CLAVE), previas, sesion)
        conservar_niveles(tablas[PREGUNTAS], preguntas_previas)
        sin_nivel = [f["pregunta_id"] for f in tablas[PREGUNTAS] if not f["complejidad"]]
        if sin_nivel:
            avisos.append(f"no se sabe el nivel de {', '.join(sin_nivel)}: llene la columna complejidad de {PREGUNTAS}.")
        # Primero la clave: sin ella, los identificadores de los CSV no servirían
        escribir_csvs({clave_ruta: (COLUMNAS_CLAVE, clave), **{carpeta / n: (COLUMNAS[n], filas) for n, filas in tablas.items()}},
                      carpeta / "respaldo")
    except ErrorExportacion as error:
        sys.exit(f"ERROR: {error}\nNo se cambió ningún archivo.")
    finally:
        sesion.close()
    for aviso in avisos:
        print(f"AVISO {aviso}")
    grupos = Counter(f["grupo"] for f in tablas[ESTUDIANTES])
    print(f"\n{len(tablas[ESTUDIANTES])} estudiantes ({grupos['experimental']} experimental, {grupos['control']} control), "
          f"{len(tablas[PREGUNTAS])} preguntas y {len(tablas[RESPUESTAS])} respuestas en {args.carpeta}")
    print(f"Clave de los identificadores en {args.clave}: tiene nombres, no la comparta.")
    print("Falta llenar a mano lo que no está en QuizAI (edad, sexo, promedio, uso de IA) y revisar con analisis/validar.py --estudio 2.")


if __name__ == "__main__":
    main()
