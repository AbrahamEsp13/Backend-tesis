"""CSV de los estudios de la tesis: leerlos con mensajes claros y escribirlos sin dejar ninguno a medias.

Sin base de datos: lo usan exportar_estudio2.py, generar_estudio1.py y leer_hojas_estudio4.py.
"""
import csv
import datetime
import os
from pathlib import Path


class ErrorExportacion(Exception):
    """Algo impide exportar: se avisa y no se escribe ningún archivo."""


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
