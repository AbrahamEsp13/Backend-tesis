"""Hace las 36 generaciones del estudio 1 de la tesis (calidad del generador) y anota sus resultados.

Uso (con la DATABASE_URL y la GEMINI_API_KEY del .env):
    python generar_estudio1.py ../documentos_estudio1 ../analisis/datos_reales --docente correo@escuela.mx --revisar
    python generar_estudio1.py ../documentos_estudio1 ../analisis/datos_reales --docente correo@escuela.mx

La primera carpeta tiene los PDF, con el número de documento al inicio del nombre: "1 Herencia.pdf", "2 Listas.pdf"...
Con --revisar solo comprueba los PDF, las cuentas y lo que falta: no usa Gemini ni crea exámenes.

Llena s1_generaciones.csv (crear_plantillas.py lo deja con las 36 filas): id del examen, preguntas válidas y segundos.
Cada examen queda como borrador en la cuenta del docente, igual que si lo generara en la página: usa el mismo
código y gasta un crédito. Con 5 créditos al día se hacen 5 por cuenta; repita --docente para usar varias.

Se guarda al terminar cada generación. Si se acaban los créditos o la cuota de Gemini, vuelva a ejecutar el mismo
comando otro día: sigue con las filas vacías. El orden es al azar (siempre el mismo) para que ningún nivel quede
todo en el mismo día. Para repetir una generación, vacíe generacion_id en su fila.

- segundos: lo que espera el docente después de pulsar "Generar" (sin subir ni leer el PDF). Depende también del
  equipo donde se ejecuta: haga todas las generaciones en el mismo.
- s1_registro.csv guarda todos los intentos, también los que fallaron, con el modelo y la huella del PDF.
"""
import argparse
import datetime
import hashlib
import io
import random
import re
import sys
import time
from pathlib import Path

from fastapi import BackgroundTasks, HTTPException, UploadFile
from pypdf import PdfReader

import documentos
import generacion
import main as app
import rag
from database import Cuestionario, SessionLocal, Usuario
from exportar_estudio2 import ErrorExportacion, escribir_csvs, leer_csv

GENERACIONES, REGISTRO = "s1_generaciones.csv", "s1_registro.csv"
COLUMNAS = ["generacion_id", "documento", "complejidad", "repeticion", "solicitadas", "validas", "segundos"]
COLUMNAS_REGISTRO = ["fecha", "fila", "documento", "complejidad", "repeticion", "resultado", "generacion_id", "validas",
                     "segundos", "modelo", "pdf"]
SEMILLA = 2026
MAX_FALLOS = 3        # seguidos: después se detiene
ESPERA_FALLO = 30     # segundos antes de repetir una generación que falló
ESPERA_ARCHIVO = 10   # si el CSV está abierto en Excel, cada cuánto se intenta guardar
INTENTOS_ARCHIVO = 30


class SinCreditos(Exception):
    pass


class Detener(Exception):
    """No tiene caso seguir por ahora; lo hecho ya está guardado."""


def nombre_de(n: int) -> str:
    """Nombre del examen de la fila n. Sin el nivel: quien valore las preguntas no debe verlo ahí."""
    return f"Estudio 1, generación {n + 1:02d}"


# ---------- Preparación ----------

def pdfs_de(carpeta: Path) -> dict[int, Path]:
    resultado = {}
    for ruta in sorted(carpeta.glob("*.pdf")):
        numero = re.match(r"\d+", ruta.name)
        if not numero:
            raise ErrorExportacion(f"{ruta.name} no empieza con el número de documento.")
        if int(numero[0]) in resultado:
            raise ErrorExportacion(f"hay dos PDF para el documento {int(numero[0])}.")
        resultado[int(numero[0])] = ruta
    return resultado


def leer_filas(ruta: Path) -> list[dict]:
    filas = leer_csv(ruta, COLUMNAS)
    if not filas:
        raise ErrorExportacion(f"{ruta} no existe o está vacío: créelo con analisis/crear_plantillas.py.")
    vistas = set()
    for n, f in enumerate(filas, 1):
        try:
            clave = (int(f["documento"]), f["complejidad"].strip(), int(f["repeticion"]))
            solicitadas = int(f["solicitadas"])
        except ValueError:
            raise ErrorExportacion(f"{GENERACIONES}, generación {n}: documento, repeticion y solicitadas deben ser números.")
        if clave[1] not in generacion.COMPLEJIDADES or not 1 <= solicitadas <= 15:
            raise ErrorExportacion(f"{GENERACIONES}, generación {n}: nivel desconocido o más de 15 preguntas.")
        if clave in vistas:
            raise ErrorExportacion(f"{GENERACIONES}, generación {n}: está repetida.")
        vistas.add(clave)
    return filas


def tiene_texto(contenido: bytes) -> bool:
    """Lee solo las páginas necesarias para saberlo: un libro completo tarda bastante."""
    letras = 0
    for pagina in PdfReader(io.BytesIO(contenido)).pages:
        letras += len((pagina.extract_text() or "").strip())
        if letras >= 50:
            return True
    return False


def revisar_pdfs(pdfs: dict[int, Path], filas: list[dict], registro: list[dict]) -> dict[int, tuple[bytes, str]]:
    """{ documento: (contenido, huella) }. El PDF de un documento no puede cambiar a mitad del estudio."""
    usados = {f["documento"]: f["pdf"] for f in registro if f["resultado"] == "ok"}
    resultado = {}
    for documento in sorted({int(f["documento"]) for f in filas}):
        if documento not in pdfs:
            raise ErrorExportacion(f"falta el PDF del documento {documento}.")
        ruta = pdfs[documento]
        contenido = ruta.read_bytes()
        huella = hashlib.sha256(contenido).hexdigest()[:12]
        if usados.get(str(documento), huella) != huella:
            raise ErrorExportacion(f"{ruta.name} no es el PDF con que se hicieron las generaciones anteriores del documento {documento}.")
        if len(contenido) > documentos.MAX_TAMANO_PDF:
            raise ErrorExportacion(f"{ruta.name} supera el límite de 25 MB.")
        try:
            paginas = documentos.contar_paginas(contenido)
            con_texto = tiene_texto(contenido)
        except documentos.DocumentoMuyLargo as error:
            raise ErrorExportacion(f"{ruta.name}: {error}")
        except Exception as error:
            raise ErrorExportacion(f"no se pudo leer {ruta.name}: {error}")
        if not con_texto:
            raise ErrorExportacion(f"{ruta.name} no tiene texto que se pueda leer (¿es un escaneo?).")
        print(f"  Documento {documento}: {ruta.name}, {paginas} páginas")
        resultado[documento] = (contenido, huella)
    return resultado


def docentes_de(correos: list[str], db) -> list[int]:
    ids = []
    for correo in dict.fromkeys(c.strip().lower() for c in correos):
        usuario = db.query(Usuario).filter(app.func.lower(Usuario.correo) == correo).first()
        if usuario is None or usuario.rol != "docente":
            raise ErrorExportacion(f"no hay una cuenta de docente con el correo {correo}.")
        ids.append(usuario.id)
    return ids


def avisar_sin_anotar(filas: list[dict], registro: list[dict], docentes: list[int], db):
    """Exámenes que se crearon pero no llegaron al CSV (se cortó la luz, se cerró la ventana): se van a repetir."""
    anotados = {f["generacion_id"] for f in registro} | {f["generacion_id"].strip() for f in filas}
    vacias = [nombre_de(n) for n, f in enumerate(filas) if not f["generacion_id"].strip()]
    for c in db.query(Cuestionario.id, Cuestionario.nombre_examen).filter(
            Cuestionario.usuario_id.in_(docentes), Cuestionario.nombre_examen.in_(vacias)).order_by(Cuestionario.id):
        if str(c.id) not in anotados:
            print(f"AVISO el examen {c.id} ({c.nombre_examen}) existe pero no se anotó. Se hará otro; puede borrar ese.")


# ---------- Generar ----------

def analizar(db, usuario: Usuario, nombre: str, contenido: bytes) -> str:
    """El documento analizado de esa cuenta (se guarda 24 horas): lo mismo que al elegir el PDF en la página."""
    archivo = UploadFile(io.BytesIO(contenido), filename=nombre)
    datos = documentos.analizar_documento(None, BackgroundTasks(), archivo, usuario, db)
    if datos["estado"] == documentos.PROCESANDO:
        documentos.procesar_documento(datos["documento_id"], contenido)  # aquí, y no en segundo plano
        db.expire_all()
    return documentos.documento_de(db, datos["documento_id"], usuario, listo=True).id


def cargar_modelo_local():
    """La primera selección de fragmentos carga el modelo de embeddings: que no cuente en el tiempo de una generación."""
    parrafos = [f"Texto de prueba número {n}." for n in range(rag.MAX_FRAGMENTOS + 1)]
    rag.seleccionar_contexto([{"texto": t.ljust(rag.MAX_CARACTERES_CONTEXTO_AMPLIO // rag.MAX_FRAGMENTOS, "."), "pagina": 1, "pagina_fin": 1}
                              for t in parrafos])


def generar(usuario_id: int, nombre_pdf: str, contenido: bytes, fila: dict, nombre_examen: str, materia: str) -> tuple[int, int, float]:
    """(id del examen, preguntas válidas, segundos), con la misma función que atiende a la página."""
    db = SessionLocal()
    try:
        usuario = db.get(Usuario, usuario_id)
        app.regenerar_creditos(usuario, db)
        if usuario.creditos_disponibles <= 0:
            raise SinCreditos
        documento_id = analizar(db, usuario, nombre_pdf, contenido)
        inicio = time.perf_counter()
        respuesta = app.generar_cuestionario(
            archivo=None, documento_id=documento_id, capitulos=None, num_preguntas=int(fila["solicitadas"]),
            nombre_examen=nombre_examen, materia=materia, complejidad=fila["complejidad"].strip(), tipos="opcion_multiple",
            pagina_inicio=None, pagina_fin=None, tema=None, usuario=usuario, db=db)
        segundos = time.perf_counter() - inicio
        examen_id = db.query(Cuestionario.id).filter(
            Cuestionario.usuario_id == usuario_id, Cuestionario.nombre_examen == nombre_examen).order_by(Cuestionario.id.desc()).first()[0]
        return examen_id, respuesta["preguntas_generadas"], max(0.1, round(segundos, 1))
    finally:
        db.close()


def causa_de(error: HTTPException) -> str:
    """'cuota', 'respuesta_invalida' o 'error_servicio'. La página responde 502 a las tres; la original va en __context__."""
    original = error.__context__
    if getattr(original, "code", None) == 429:
        return "cuota"
    return "respuesta_invalida" if isinstance(original, generacion.RespuestaInvalida) else "error_servicio"


def guardar(archivos: dict, resumen: str):
    """Si un CSV está abierto en Excel, espera a que lo cierren: la generación ya se hizo y no debe perderse."""
    for intento in range(INTENTOS_ARCHIVO):
        try:
            return escribir_csvs(archivos)
        except ErrorExportacion as error:
            if intento == 0:
                print(f"AVISO {error} Se seguirá intentando.")
            time.sleep(ESPERA_ARCHIVO)
    raise Detener(f"no se pudo guardar. Anote a mano: {resumen}")


def ejecutar(carpeta: Path, filas: list[dict], registro: list[dict], pdfs: dict[int, Path], contenidos: dict, docentes: list[int],
             materia: str, pausa: float, maximo: int | None) -> int:
    """Hace las generaciones que faltan y devuelve cuántas hizo. Lanza Detener si no puede seguir."""
    pendientes = [n for n, f in enumerate(filas) if not f["generacion_id"].strip()]
    orden = list(range(len(filas)))
    random.Random(SEMILLA).shuffle(orden)
    cola = [n for n in orden if n in pendientes][:maximo]
    archivos = {carpeta / GENERACIONES: (list(filas[0]), filas), carpeta / REGISTRO: (COLUMNAS_REGISTRO, registro)}
    escribir_csvs(archivos)  # si no se puede escribir, mejor saberlo antes de gastar un crédito
    cargar_modelo_local()
    con_creditos = list(docentes)
    hechas, fallos = 0, 0
    while cola:
        n = cola[0]
        fila = filas[n]
        documento = int(fila["documento"])
        contenido, huella = contenidos[documento]
        nombre = nombre_de(n)
        entrada = {"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "fila": n + 1, "documento": documento,
                   "complejidad": fila["complejidad"], "repeticion": fila["repeticion"], "generacion_id": "", "validas": "",
                   "segundos": "", "modelo": generacion.MODELO, "pdf": huella}
        try:
            examen_id, validas, segundos = generar(con_creditos[0], pdfs[documento].name, contenido, fila, nombre, materia)
        except SinCreditos:
            con_creditos.pop(0)
            if not con_creditos:
                raise Detener("se acabaron los créditos de hoy de las cuentas indicadas.")
            continue
        except HTTPException as error:
            if error.status_code != 502:
                raise Detener(f"{nombre} (documento {documento}): {error.detail}")
            causa = causa_de(error)
            registro.append({**entrada, "resultado": causa})
            guardar(archivos, f"{nombre} falló ({causa})")
            if causa == "cuota":
                raise Detener("Gemini respondió que se agotó la cuota.")
            fallos += 1
            if fallos >= MAX_FALLOS:
                raise Detener(f"{MAX_FALLOS} fallos seguidos ({causa}): {error.detail}")
            print(f"AVISO {nombre}: {error.detail} Se repite en {ESPERA_FALLO} segundos.")
            time.sleep(ESPERA_FALLO)
            continue
        fallos = 0
        resultado = {"generacion_id": examen_id, "validas": validas, "segundos": segundos}
        fila.update({k: str(v) for k, v in resultado.items()})
        registro.append({**entrada, **resultado, "resultado": "ok"})
        guardar(archivos, f"{nombre}: generacion_id {examen_id}, validas {validas}, segundos {segundos}")
        hechas += 1
        cola.pop(0)
        print(f"{nombre}: documento {documento}, {fila['complejidad']}, {validas} de {fila['solicitadas']} válidas, "
              f"{segundos} s (examen {examen_id}). Faltan {len(pendientes) - hechas}.")
        if cola:
            time.sleep(pausa)
    return hechas


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdfs", type=Path, help="carpeta con los PDF numerados")
    parser.add_argument("carpeta", type=Path, help="donde está s1_generaciones.csv, por ejemplo ../analisis/datos_reales")
    parser.add_argument("--docente", action="append", required=True, help="correo de la cuenta de docente (se puede repetir)")
    parser.add_argument("--materia", default="Estudio 1", help="materia de los exámenes")
    parser.add_argument("--maximo", type=int, help="cuántas generaciones hacer como máximo esta vez")
    parser.add_argument("--pausa", type=float, default=10, help="segundos entre generaciones (10)")
    parser.add_argument("--revisar", action="store_true", help="solo comprobar; no genera nada")
    args = parser.parse_args(argumentos)
    for carpeta in (args.pdfs, args.carpeta):
        if not carpeta.is_dir():
            parser.error(f"no existe la carpeta {carpeta}")
    if args.maximo is not None and args.maximo < 1:
        parser.error("--maximo debe ser al menos 1")
    filas = []
    try:
        filas = leer_filas(args.carpeta / GENERACIONES)
        registro = leer_csv(args.carpeta / REGISTRO, COLUMNAS_REGISTRO)
        pdfs = pdfs_de(args.pdfs)
        contenidos = revisar_pdfs(pdfs, filas, registro)
        modelos = {f["modelo"] for f in registro if f["resultado"] == "ok"} - {generacion.MODELO}
        if modelos:
            raise ErrorExportacion(f"las generaciones anteriores se hicieron con {', '.join(sorted(modelos))} y ahora el modelo es {generacion.MODELO}.")
        with SessionLocal() as db:
            docentes = docentes_de(args.docente, db)
            avisar_sin_anotar(filas, registro, docentes, db)
        incompletas = [str(n) for n, f in enumerate(filas, 1) if f["generacion_id"].strip() and not (f["validas"].strip() and f["segundos"].strip())]
        if incompletas:
            print(f"AVISO con id pero sin preguntas válidas o segundos: generaciones {', '.join(incompletas)}. Llénelas a mano o vacíe el id para repetirlas.")
        faltan = sum(not f["generacion_id"].strip() for f in filas)
        print(f"Faltan {faltan} de {len(filas)} generaciones. Cuentas de docente: {len(docentes)}. Modelo: {generacion.MODELO}.")
        if args.revisar:
            return
        ejecutar(args.carpeta, filas, registro, pdfs, contenidos, docentes, args.materia, args.pausa, args.maximo)
    except ErrorExportacion as error:
        sys.exit(f"ERROR: {error}")
    except Detener as motivo:
        print(f"\nAVISO se detuvo: {motivo}")
    except KeyboardInterrupt:
        print("\nAVISO interrumpido. Lo terminado está guardado.")
    faltan = sum(not f["generacion_id"].strip() for f in filas)
    if faltan:
        print(f"Faltan {faltan} generaciones: repita el mismo comando para seguir.")
    else:
        print("Están todas. Siga con:\n  python exportar_valoraciones.py ../analisis/datos_reales/s1_preguntas.csv --examenes "
              f"{','.join(f['generacion_id'].strip() for f in filas)} --textos ../analisis/textos.csv")


if __name__ == "__main__":
    main()
