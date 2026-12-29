"""Lee las fotos de las hojas de respuestas del estudio 4 de la tesis y anota lo leído, sin corregir nada.

Uso (no necesita internet, Gemini ni la base de datos):
    python leer_hojas_estudio4.py ../fotos_estudio4 ../analisis/datos_reales --revisar
    python leer_hojas_estudio4.py ../fotos_estudio4 ../analisis/datos_reales [--vistas ../vistas_estudio4]

La primera carpeta tiene una foto por hoja, con el número de la hoja al inicio del nombre: "1.jpg", "02 lapiz.jpg"...
Con --revisar solo dice qué fotos hay y cuáles faltan.

Llena la columna leido de s4_lectura_hojas.csv (A a D, blanco, doble o dudosa) con el mismo lector de la página y la
foto reducida igual que en ella. Se puede repetir al agregar fotos: solo lee las hojas que faltan. Guarda la versión
anterior en respaldo/.

- Hoja ilegible: queda vacía. Tome otra foto, reemplace la anterior y repita. s4_registro.csv guarda cada lectura,
  también las ilegibles: cuántas fotos se repitieron es un resultado del estudio.
- --repetir 12,15 vuelve a leer hojas ya leídas. Úselo solo si la foto era de otra hoja, no para mejorar el resultado.
- --vistas guarda la hoja enderezada con lo que se leyó, para revisar los errores.
- Si en cada hoja se rellenó su número como número de lista (1 a 60), avisa cuando no es el del archivo.

No llena s4_tiempos_hojas.csv: segundos_foto es lo que tarda una persona en fotografiar y revisar cada hoja en la
página, y se mide con cronómetro. El tiempo de la computadora queda aparte, en s4_registro.csv.
"""
import argparse
import base64
import datetime
import hashlib
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from archivos_csv import ErrorExportacion, escribir_csvs, leer_csv
from lectura_hojas import HojaIlegible, leer_hoja

LECTURA, REGISTRO = "s4_lectura_hojas.csv", "s4_registro.csv"
COLUMNAS = ["hoja", "pregunta", "instrumento", "iluminacion", "toma", "celular", "real", "leido"]
COLUMNAS_REGISTRO = ["fecha", "hoja", "archivo", "foto", "resultado", "segundos_computadora", "dudosas", "detalle"]
FORMATOS = (".jpg", ".jpeg", ".png", ".webp")
OPCIONES = 4
LADO_FOTO = 2000        # igual que reducirFoto (Frontend-tesis/src/utils/imagen.js)
CALIDAD_FOTO = 90
COINCIDENCIA_BAJA = 0.5  # menos que esto: quizá la foto es de otra hoja


def fotos_de(carpeta: Path) -> dict[int, Path]:
    resultado = {}
    for ruta in sorted(carpeta.iterdir()):
        if not ruta.is_file():
            continue
        extension = ruta.suffix.lower()
        if extension in (".heic", ".heif"):
            raise ErrorExportacion(f"{ruta.name} es HEIC: conviértala a JPG (en iPhone: Ajustes > Cámara > Formatos > Más compatible).")
        if extension not in FORMATOS:
            continue
        numero = re.match(r"\d+", ruta.name)
        if not numero:
            raise ErrorExportacion(f"{ruta.name} no empieza con el número de la hoja.")
        hoja = int(numero[0])
        if hoja in resultado:
            raise ErrorExportacion(f"hay dos fotos de la hoja {hoja}: {resultado[hoja].name} y {ruta.name}.")
        resultado[hoja] = ruta
    return resultado


def hojas_de(filas: list[dict]) -> dict[int, list[dict]]:
    """{ hoja: sus filas en el orden de las preguntas }."""
    hojas: dict[int, list[dict]] = {}
    try:
        for fila in filas:
            hojas.setdefault(int(fila["hoja"]), []).append(fila)
        for hoja, suyas in hojas.items():
            suyas.sort(key=lambda f: int(f["pregunta"]))
            if [int(f["pregunta"]) for f in suyas] != list(range(1, len(suyas) + 1)):
                raise ErrorExportacion(f"{LECTURA}: a la hoja {hoja} le faltan preguntas o están repetidas.")
    except ValueError:
        raise ErrorExportacion(f"{LECTURA}: hoja y pregunta deben ser números.")
    return hojas


def como_la_pagina(contenido: bytes) -> bytes:
    """La foto como la envía el navegador: lado mayor de 2000 px, JPG. Si no se puede abrir, tal cual."""
    imagen = cv2.imdecode(np.frombuffer(contenido, np.uint8), cv2.IMREAD_COLOR) if contenido else None
    if imagen is None:
        return contenido
    escala = min(1, LADO_FOTO / max(imagen.shape[:2]))
    if escala < 1:
        imagen = cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", imagen, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_FOTO])[1].tobytes()


def valor_leido(respuesta: dict) -> str:
    if respuesta["estado"] == "ok":
        return "ABCD"[respuesta["indice"]]
    return {"vacia": "blanco", "multiple": "doble", "dudosa": "dudosa"}[respuesta["estado"]]


def coincidencia(leidos: list[str], filas: list[dict]) -> float:
    return sum(l == f["real"].strip() for l, f in zip(leidos, filas)) / len(filas)


def leer_foto(hoja: int, ruta: Path, hojas: dict[int, list[dict]], vistas: Path | None) -> tuple[dict, list[str]]:
    """Llena `leido` en las filas de la hoja y devuelve (entrada del registro, avisos)."""
    contenido = ruta.read_bytes()
    filas = hojas[hoja]
    entrada = {"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "hoja": hoja, "archivo": ruta.name,
               "foto": hashlib.sha256(contenido).hexdigest()[:12], "dudosas": "", "detalle": ""}
    inicio = time.perf_counter()
    try:
        resultado = leer_hoja(como_la_pagina(contenido), [OPCIONES] * len(filas), con_vista=vistas is not None)
    except (HojaIlegible, cv2.error) as error:
        detalle = str(error) if isinstance(error, HojaIlegible) else "No se pudo procesar la foto."
        return ({**entrada, "resultado": "ilegible", "segundos_computadora": round(time.perf_counter() - inicio, 2), "detalle": detalle},
                [f"hoja {hoja}: ilegible. {detalle}"])
    segundos = round(time.perf_counter() - inicio, 2)
    leidos = [valor_leido(r) for r in resultado["lectura"]]
    for fila, leido in zip(filas, leidos):
        fila["leido"] = leido
    if vistas is not None:
        (vistas / f"hoja_{hoja:02d}.jpg").write_bytes(base64.b64decode(resultado["vista"].split(",", 1)[1]))

    avisos = []
    numero = (resultado["numero_lista"] or {}).get("numero")
    if numero and numero != hoja:
        avisos.append(f"hoja {hoja}: tiene rellenado el número {numero}. Confirme que {ruta.name} es la foto de la hoja {hoja}.")
    if coincidencia(leidos, filas) < COINCIDENCIA_BAJA:
        parecida = max((h for h in hojas if len(hojas[h]) == len(filas)), key=lambda h: coincidencia(leidos, hojas[h]))
        pista = f" Se parece a la hoja {parecida}." if parecida != hoja and coincidencia(leidos, hojas[parecida]) >= 0.8 else ""
        avisos.append(f"hoja {hoja}: lo leído casi no coincide con lo que se debía marcar. Compare la foto con la hoja.{pista}")
    return {**entrada, "resultado": "leida", "segundos_computadora": segundos, "dudosas": leidos.count("dudosa")}, avisos


def numeros(texto: str) -> list[int]:
    try:
        return [int(x) for x in texto.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("deben ser números separados por comas, por ejemplo 12,15")


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fotos", type=Path, help="carpeta con una foto por hoja")
    parser.add_argument("carpeta", type=Path, help="donde está s4_lectura_hojas.csv, por ejemplo ../analisis/datos_reales")
    parser.add_argument("--repetir", type=numeros, default=[], help="hojas ya leídas que se leen de nuevo")
    parser.add_argument("--vistas", type=Path, help="carpeta donde guardar las hojas enderezadas con lo leído")
    parser.add_argument("--revisar", action="store_true", help="solo decir qué fotos hay; no lee nada")
    args = parser.parse_args(argumentos)
    for carpeta in (args.fotos, args.carpeta):
        if not carpeta.is_dir():
            parser.error(f"no existe la carpeta {carpeta}")
    try:
        filas = leer_csv(args.carpeta / LECTURA, COLUMNAS)
        if not filas:
            raise ErrorExportacion(f"{args.carpeta / LECTURA} no existe o está vacío: créelo con analisis/crear_plantillas.py.")
        registro = leer_csv(args.carpeta / REGISTRO, COLUMNAS_REGISTRO)
        hojas, fotos = hojas_de(filas), fotos_de(args.fotos)
        for nombre, sobran in (("fotos", set(fotos) - set(hojas)), ("--repetir", set(args.repetir) - set(fotos))):
            if sobran:
                raise ErrorExportacion(f"{nombre}: {', '.join(map(str, sorted(sobran)))} no {'están en ' + LECTURA if nombre == 'fotos' else 'tienen foto'}.")
        pendientes = [h for h in sorted(hojas) if h in args.repetir or any(not f["leido"].strip() for f in hojas[h])]
        por_leer = [h for h in pendientes if h in fotos]
        print(f"{len(hojas)} hojas: {len(hojas) - len(pendientes)} ya leídas, {len(por_leer)} por leer.")
        if args.revisar:
            informar_faltantes(hojas, fotos)
            return
        if args.vistas:
            args.vistas.mkdir(parents=True, exist_ok=True)
        avisos, legibles = [], 0
        for hoja in por_leer:
            entrada, suyos = leer_foto(hoja, fotos[hoja], hojas, args.vistas)
            registro.append(entrada)
            avisos += suyos
            legibles += entrada["resultado"] == "leida"
        if por_leer:
            escribir_csvs({args.carpeta / LECTURA: (list(filas[0]), filas), args.carpeta / REGISTRO: (COLUMNAS_REGISTRO, registro)},
                          args.carpeta / "respaldo")
    except ErrorExportacion as error:
        sys.exit(f"ERROR: {error}\nNo se cambió ningún CSV.")
    for aviso in avisos:
        print(f"AVISO {aviso}")
    print(f"Se leyeron {legibles} de {len(por_leer)} fotos.")
    leidas = [f for f in filas if f["leido"].strip()]
    if leidas:
        bien = sum(f["leido"].strip() == f["real"].strip() for f in leidas)
        print(f"En total, {bien} de {len(leidas)} respuestas coinciden con lo marcado ({bien / len(leidas) * 100:.1f}%).")
    informar_faltantes(hojas, fotos)
    print("Los tiempos de s4_tiempos_hojas.csv se miden con cronómetro. Revise con analisis/validar.py --estudio 4.")


def informar_faltantes(hojas: dict, fotos: dict):
    faltan = [str(h) for h in sorted(hojas) if h not in fotos and any(not f["leido"].strip() for f in hojas[h])]
    if faltan:
        print(f"Falta la foto de {len(faltan)} hojas: {', '.join(faltan)}.")


if __name__ == "__main__":
    main()
